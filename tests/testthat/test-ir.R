# Tests for the expression IR (R/ir.R): node constructors, the parser
# (ir_parse_quo()), type inference, binding and the desugars. Pure R: no GPU
# anywhere in this file. The values the ops give are tested against dplyr in the
# test-dplyr-*.R files.

schema_xyz <- list(names = c("x", "y", "z"), types = c("FLOAT64", "FLOAT64", "FLOAT64"))
schema_xyb <- list(names = c("x", "y", "b"), types = c("FLOAT64", "FLOAT64", "BOOL8"))

schema_of <- function(...) {
  types <- c(...)
  list(names = names(types), types = unname(types))
}

parse_ir <- function(expr, schema = schema_xyz, env = rlang::caller_env()) {
  ir_parse_quo(rlang::new_quosure(expr, env), schema)
}

# An IR tree as the R expression it stands for: a column is its symbol, a
# literal its value (NA when `na`), a call its op and arguments.
ir_expr <- function(ir) {
  switch(ir$kind,
    col = as.name(ir$name),
    lit = if (ir$na) NA else ir$value,
    call = as.call(c(list(as.name(ir$op)), lapply(ir$args, ir_expr)))
  )
}

# `expr` as ir_expr() writes it: without parentheses, a c() call as its value.
plain_expr <- function(expr) {
  if (!is.call(expr)) return(expr)
  if (identical(expr[[1L]], as.name("("))) return(plain_expr(expr[[2L]]))
  if (identical(expr[[1L]], as.name("c"))) return(eval(expr, baseenv()))
  as.call(c(expr[[1L]], lapply(as.list(expr)[-1L], plain_expr)))
}

# The IR of an R expression built node by node, without the parser.
build_ir <- function(expr, meta = list()) {
  if (is.name(expr)) return(ir_col(as.character(expr)))
  if (!is.call(expr)) return(ir_lit_from_r(expr))
  ir_call(as.character(expr[[1L]]), lapply(as.list(expr)[-1L], build_ir), meta = meta)
}

# `call` parses into the tree of `tree` (both quoted by the function); returns
# the IR, invisibly.
expect_parses <- function(call, tree, schema = schema_xyz) {
  call <- substitute(call)
  ir <- parse_ir(call, schema, rlang::caller_env())
  expect_equal(ir_expr(ir), plain_expr(substitute(tree)), info = deparse1(call))
  invisible(ir)
}

# None of the calls has a native parse (NULL: the verb falls back to dplyr).
expect_falls_back <- function(..., .schema = schema_xyz) {
  for (call in rlang::exprs(...)) {
    expect_null(parse_ir(call, .schema), info = deparse1(call))
  }
}

# -----------------------------------------------------------------------------
# Node constructors and literals
# -----------------------------------------------------------------------------

test_that("the node constructors produce the documented shapes", {
  node <- ir_col("mpg")
  expect_s3_class(node, c("cuplyr_ir_col", "cuplyr_ir"), exact = TRUE)
  expect_equal(node$kind, "col")
  expect_equal(node$name, "mpg")

  node <- ir_lit(5, "FLOAT64")
  expect_s3_class(node, c("cuplyr_ir_lit", "cuplyr_ir"), exact = TRUE)
  expect_equal(node$kind, "lit")
  expect_equal(node$value, 5)
  expect_equal(node$type, "FLOAT64")
  expect_false(node$na)

  args <- list(ir_col("x"), ir_lit(1, "FLOAT64"))
  node <- ir_call("+", args)
  expect_s3_class(node, c("cuplyr_ir_call", "cuplyr_ir"), exact = TRUE)
  expect_equal(node$kind, "call")
  expect_equal(node$op, "+")
  expect_identical(node$args, args)
  expect_equal(node$meta, list())
})

test_that("ir_lit_from_r() types a scalar by its R type", {
  scalars <- list(FLOAT64 = 3.5, INT32 = 3L, BOOL8 = TRUE, STRING = "a")
  for (type in names(scalars)) {
    node <- ir_lit_from_r(scalars[[type]])
    expect_equal(node$type, type)
    expect_equal(node$value, scalars[[type]])
    expect_false(node$na)
  }
  # a bare NA has no type yet
  node <- ir_lit_from_r(NA)
  expect_true(node$na)
  expect_null(node$type)
  expect_null(node$value)
})

test_that("ir_lit_from_r() takes a length other than 1 only with allow_vector = TRUE", {
  # length 0 too: `x %in% numeric(0)` is ordinary R, always FALSE
  for (value in list(c(4, 6), numeric(0))) {
    expect_error(ir_lit_from_r(value), "length")
    node <- ir_lit_from_r(value, allow_vector = TRUE)
    expect_equal(node$value, value)
    expect_equal(node$type, "FLOAT64")
  }
})

# -----------------------------------------------------------------------------
# ir_parse_quo(): symbols, pronouns, literals
# -----------------------------------------------------------------------------

test_that("a symbol is a column when there is one, else the environment's value", {
  x <- 999
  threshold <- 42
  expect_parses(x, x)
  expect_parses(threshold, 42)
  expect_error(parse_ir(quote(totally_undefined_symbol)), "object 'totally_undefined_symbol' not found")
})

test_that(".data forces a column reference, .env an environment lookup", {
  x <- 123
  expect_parses(.data[["x"]], x)
  expect_parses(.data$x, x)
  expect_error(
    parse_ir(quote(.data[["nonexistent"]])),
    "Column `nonexistent` not found in `.data`.",
    class = "rlang_error_data_pronoun_not_found"
  )
  expect_parses(.env$x, 123)
  expect_parses(.env[["x"]], 123)
})

test_that("literals parse to their value", {
  expect_parses(3.5, 3.5)
  expect_parses("a", "a")
  expect_parses(TRUE, TRUE)
  expect_null(expect_parses(NA, NA)$type)
  # a negative number is unary minus of the positive literal
  expect_parses(-3, -3)
})

# -----------------------------------------------------------------------------
# ir_parse_quo(): operators
# -----------------------------------------------------------------------------

test_that("arithmetic, comparisons and logic ops parse to matching call nodes", {
  expect_parses((x + y) * z - 3, (x + y) * z - 3)
  for (op in c("==", "!=", "<", "<=", ">", ">=")) {
    call <- rlang::call2(op, quote(x), quote(y))
    expect_equal(ir_expr(parse_ir(call)), call, info = op)
  }
  logicals <- schema_of(x = "BOOL8", y = "BOOL8")
  expect_parses(x & y, x & y, logicals)
  expect_parses(x | y, x | y, logicals)
  expect_parses(!x, !x, logicals)
  expect_parses(xor(x, y), xor(x, y), logicals)
  expect_parses(is.na(x), is.na(x))
})

test_that("between(x, l, r) desugars to (x >= l) & (x <= r), with or without its namespace", {
  expect_parses(between(x, 1, 5), x >= 1 & x <= 5)
  expect_parses(dplyr::between(x, 1, 5), x >= 1 & x <= 5)
  expect_parses(base::sqrt(x), sqrt(x))
})

test_that("a vector literal is a set on the right of %in%, and an error elsewhere", {
  expect_parses(x %in% c(4, 6), x %in% c(4, 6))
  expect_error(parse_ir(quote(x + c(1, 2, 3))), "length")
})

test_that("an unregistered call falls back when it reads a column, and is a constant otherwise", {
  expect_falls_back(sprintf("%s-y", x), .schema = schema_of(x = "STRING"))
  expect_parses(prod(c(1, 2)), 2)
})

test_that("&& and || error, naming the operator to use", {
  logicals <- schema_of(x = "BOOL8", y = "BOOL8")
  expect_error(parse_ir(quote(x && y), logicals), "'&&' is not supported in filter(); use '&'", fixed = TRUE)
  expect_error(parse_ir(quote(x || y), logicals), "'||' is not supported in filter(); use '|'", fixed = TRUE)
})

# -----------------------------------------------------------------------------
# Walks over a tree: columns, types, cost, constness, binding, deparse
# -----------------------------------------------------------------------------

test_that("ir_cols() collects the unique columns of a tree", {
  expect_equal(sort(ir_cols(parse_ir(quote((x + y) * z - x)))), c("x", "y", "z"))
  expect_equal(ir_cols(build_ir(quote(1 + 2))), character())
})

test_that("ir_infer_type() gives the output type of each op", {
  schema <- schema_of(a = "INT32", b = "INT32", x = "FLOAT64", s = "STRING", l = "BOOL8")
  expect_type_of <- function(type, ...) {
    for (expr in rlang::exprs(...)) {
      meta <- if (identical(expr[[1L]], as.name("case_when"))) list(n_when = 1) else list()
      expect_equal(ir_infer_type(build_ir(expr, meta), schema), type, info = deparse1(expr))
    }
  }
  expect_type_of("INT32", a + b, abs(a), -a)
  expect_type_of("FLOAT64", a^b, sqrt(a))
  expect_type_of("BOOL8", x > 5)
  # value types unify as dplyr's do
  expect_type_of("FLOAT64", if_else(l, 1L, 2.5), case_when(l, 1L, 2.5), coalesce(1L, 2.5))
  expect_type_of("INT32", if_else(l, 1L, 2L))
  # na_if() and replace_when() keep x's own type, never promoted by a value
  expect_type_of("INT32", na_if(a, 2.5), replace_when(a, a %in% 2, 99.5))
  # typeof(NA) is "logical": mutate(y = NA) is a logical column
  expect_equal(ir_infer_type(ir_lit_from_r(NA), schema), "BOOL8")
})

test_that("ir_infer_type() rejects a STRING operand next to a number", {
  schema <- schema_of(s = "STRING", l = "BOOL8")
  expect_error(ir_infer_type(build_ir(quote(s + 1)), schema), class = "cuplyr_type_needs_cpu")
  expect_error(ir_infer_type(build_ir(quote(if_else(l, "a", 1))), schema), "if_else")
  expect_error(ir_infer_type(build_ir(quote(case_when(l, "a", 1)), list(n_when = 1)), schema), "case_when")
  expect_error(ir_infer_type(build_ir(quote(coalesce("a", 1))), schema), "coalesce")
})

test_that("ir_cost() orders literal < column, scalar compare < col-col compare < nested", {
  expect_equal(ir_cost(ir_lit_from_r(1)), 1L)
  expect_equal(ir_cost(ir_col("x")), 2L)
  cost <- function(expr) ir_cost(build_ir(expr))
  expect_lt(cost(quote(x > 5)), cost(quote(x > y)))
  expect_lt(cost(quote(x > y)), ir_cost(parse_ir(quote((x + y) * z - 3))))
})

test_that("ir_is_const() is TRUE for literal-only trees, FALSE otherwise", {
  expect_true(ir_is_const(build_ir(quote(1 + 2))))
  expect_true(ir_is_const(ir_lit_from_r(1)))
  expect_false(ir_is_const(build_ir(quote(x + 2))))
  expect_false(ir_is_const(ir_col("x")))
})

test_that("ir_bind() fills 0-based indices on every col node and leaves literals alone", {
  bound <- ir_bind(parse_ir(quote(y + z)), schema_xyz)
  expect_equal(bound$args[[1]]$index, 1L)
  expect_equal(bound$args[[2]]$index, 2L)
  expect_equal(ir_bind(parse_ir(quote(x + y * 2)), schema_xyz)$args[[1]]$index, 0L)
  expect_equal(ir_bind(ir_lit_from_r(5), schema_xyz), ir_lit_from_r(5))
  expect_error(ir_bind(ir_col("nonexistent"), schema_xyz), "Column 'nonexistent' not found")
})

test_that("ir_deparse() renders a readable expression", {
  text <- ir_deparse(build_ir(quote(x + 5)))
  expect_true(is.character(text))
  for (part in c("x", "5", "+")) expect_match(text, part, fixed = TRUE)
  expect_equal(ir_deparse(ir_lit_from_r(NA)), "NA")
})

# -----------------------------------------------------------------------------
# Conditionals: if_else(), case_when(), coalesce(), na_if()
# -----------------------------------------------------------------------------

test_that("if_else() parses to cond/yes/no and an optional missing", {
  expect_parses(if_else(x > 1, x, y), if_else(x > 1, x, y))
  expect_parses(if_else(x > 1, x, y, missing = 0), if_else(x > 1, x, y, 0))
  expect_falls_back(if_else(x > 1, x))
  # a bare NA value takes its sibling's type when it is parsed
  ir <- expect_parses(if_else(x > 1, x, NA), if_else(x > 1, x, NA))
  expect_equal(ir$args[[3]]$type, "FLOAT64")
})

test_that("case_when() parses to interleaved conditions and values, then the default", {
  ir <- expect_parses(case_when(x < 2 ~ "a", x < 4 ~ "b"), case_when(x < 2, "a", x < 4, "b", NA))
  expect_equal(ir$meta$n_when, 2)
  expect_parses(case_when(x < 2 ~ "a", .default = "z"), case_when(x < 2, "a", "z"))
  # an argument other than .default, a one-sided formula
  expect_falls_back(case_when(x < 2 ~ 1, .ptype = double()), case_when(~"a"))
})

test_that("coalesce() and na_if() parse their arguments as given", {
  expect_parses(coalesce(x, y, 0), coalesce(x, y, 0))
  expect_parses(na_if(x, 2), na_if(x, 2))
  expect_falls_back(coalesce(), na_if(x))
})

test_that("na_if() errors at parse time on a STRING y against a numeric x, not on a bare NA", {
  schema <- schema_of(x = "FLOAT64", s = "STRING")
  expect_error(parse_ir(quote(na_if(x, s)), schema), "na_if")
  expect_error(parse_ir(quote(na_if(x, NA_character_)), schema), "na_if")
  ir <- expect_parses(na_if(x, NA), na_if(x, NA))
  expect_equal(ir$args[[2]]$type, "FLOAT64")
})

# -----------------------------------------------------------------------------
# Desugars: near(), case_match(), recode_values(), replace_*(), when_*()
# -----------------------------------------------------------------------------

test_that("near() desugars to abs(x - y) < tol", {
  eps <- sqrt(.Machine$double.eps)
  expect_equal(ir_expr(parse_ir(quote(near(x, y)))), bquote(abs(x - y) < .(eps)))
  expect_parses(near(x, y, tol = 0.5), abs(x - y) < 0.5)
  expect_falls_back(near(x))
})

test_that("case_match() and recode_values() desugar to case_when() with %in% conditions", {
  ir <- expect_parses(case_match(x, c(1, 3) ~ "a", .default = "z"), case_when(x %in% c(1, 3), "a", "z"))
  expect_equal(ir$meta$n_when, 1)
  expect_parses(recode_values(x, c(1, 3) ~ "a", default = "z"), case_when(x %in% c(1, 3), "a", "z"))
  # a column on a formula's left, an unsupported argument
  expect_falls_back(case_match(x, y ~ "a"), case_match(x, 1 ~ "a", .ptype = character()),
                    recode_values(x, 1 ~ "a", unmatched = "error"))
  expect_error(parse_ir(quote(case_match(x, "a" ~ 1))), "case_match")
})

test_that("replace_values() and replace_when() desugar to replace_when() with x first", {
  expect_parses(replace_values(x, c(1, 3) ~ 0), replace_when(x, x %in% c(1, 3), 0))
  expect_parses(replace_when(x, x > 1 ~ 99), replace_when(x, x > 1, 99))
  expect_falls_back(replace_values(x, from = 1, to = 2))
  expect_error(parse_ir(quote(replace_when(x, x > 1 ~ "a"))), "replace_when")
})

test_that("when_any()/when_all() desugar to a folded chain of |/&", {
  expect_parses(when_any(x > 1, y > 1, z > 1), (x > 1 | y > 1) | z > 1)
  expect_parses(when_all(x > 1, y > 1, z > 1), (x > 1 & y > 1) & z > 1)
  expect_parses(when_any(x > 1, y > 1, na_rm = TRUE), coalesce(x > 1, FALSE) | coalesce(y > 1, FALSE))
  expect_parses(when_all(x > 1, y > 1, na_rm = TRUE), coalesce(x > 1, TRUE) & coalesce(y > 1, TRUE))
  expect_falls_back(when_any(), when_any(x > 1, size = 3))
})

# -----------------------------------------------------------------------------
# Window calls: the registry, ir_has_window(), ir_bind()'s guard, and the
# desugars that produce window IR (see test-window-plan.R for the plans)
# -----------------------------------------------------------------------------

test_that("window-class registry entries have a window of the right kind and no lowering", {
  kinds <- list(
    shift = c("lag", "lead"),
    rank = c("row_number", "min_rank", "dense_rank", "percent_rank", "cume_dist"),
    scan = c("cumsum", "cummax", "cummin", "cumprod"),
    agg = c("mean", "sum", "min", "max", "n", "sd", "var", "first", "last", "nth")
  )
  for (kind in names(kinds)) {
    for (op in kinds[[kind]]) {
      entry <- ir_call_registry[[op]]
      expect_equal(entry$window$kind, kind, info = op)
      expect_null(entry$lower, info = op)
    }
  }
  # the desugar-only ones have neither
  for (op in c("cummean", "cumall", "cumany", "consecutive_id")) {
    entry <- ir_call_registry[[op]]
    expect_false(is.null(entry), info = op)
    expect_null(entry$window, info = op)
    expect_null(entry$lower, info = op)
  }
  # ntile() is dispatched from ir_parse_expr(), without the registry
  expect_null(ir_call_registry[["ntile"]])
})

test_that("bare window calls parse to their op and argument", {
  expect_parses(mean(x), mean(x))
  expect_parses(row_number(), row_number())
  expect_parses(row_number(x), row_number(x))
  expect_parses(n(), n())
  expect_parses(first(x), first(x))
  expect_parses(last(x), last(x))
  expect_falls_back(row_number(x, y))
})

test_that("lag()/lead()/nth() keep n and default in the node's meta", {
  expect_meta <- function(call, n, default = NULL) {
    call <- substitute(call)
    ir <- parse_ir(call)
    expect_equal(ir_expr(ir), as.call(list(call[[1L]], quote(x))), info = deparse1(call))
    expect_equal(ir$meta$n, n, info = deparse1(call))
    expect_equal(ir$meta$default$value, default, info = deparse1(call))
  }
  expect_meta(lag(x), 1L)
  expect_meta(lag(x, 2), 2L)
  expect_meta(lag(x, n = 2), 2L)
  expect_meta(lag(x, default = 0), 1L, 0)
  expect_meta(lead(x, n = 3, default = -1), 3L, -1)
  expect_meta(nth(x, 2), 2L)
  expect_meta(nth(x, -1), -1L)
  # a fractional n, a column as default, no n
  expect_falls_back(lag(x, n = 2.5), lag(x, default = y), nth(x))
})

test_that("order_by = a column (or desc() of one) is an order_override, anything else falls back", {
  expect_equal(expect_parses(lag(x, order_by = y), lag(x))$meta$order_override, list(col = "y", desc = FALSE))
  expect_equal(expect_parses(lag(x, order_by = desc(y)), lag(x))$meta$order_override,
               list(col = "y", desc = TRUE))
  expect_equal(expect_parses(first(x, order_by = y), first(x))$meta$order_override,
               list(col = "y", desc = FALSE))
  expect_falls_back(lag(x, order_by = x + y), first(x, order_by = x + y))
})

test_that("ir_has_window() finds a window call at any depth, in a tree or a list of nodes", {
  expect_true(ir_has_window(build_ir(quote(mean(x)))))
  expect_true(ir_has_window(parse_ir(quote(x - mean(x) * 2))))
  expect_true(ir_has_window(parse_ir(quote(lag(cumsum(x))))))
  expect_true(ir_has_window(list(ir_col("x"), build_ir(quote(mean(y))))))
  expect_false(ir_has_window(build_ir(quote(x + y))))
  expect_false(ir_has_window(list(ir_col("x"), ir_lit_from_r(1))))
  expect_false(ir_has_window(NULL))
  expect_false(ir_has_window(list()))
})

test_that("ir_bind() stops with an internal error on a window call, bare or nested", {
  expect_error(ir_bind(build_ir(quote(mean(x))), schema_xyz), "internal: window op 'mean' reached lowering")
  expect_error(ir_bind(parse_ir(quote(x - cumsum(x))), schema_xyz),
               "internal: window op 'cumsum' reached lowering")
})

test_that("cummean(x) desugars to cumsum(x) / row_number()", {
  expect_parses(cummean(x), cumsum(x) / row_number())
})

test_that("cumall()/cumany() desugar to a tri-state cummin/cummax encoding, for a logical only", {
  ir <- parse_ir(quote(cumall(b)), schema_xyb)
  expect_equal(ir$op, "if_else")
  # s == 1L, where s = cummin(encoded)
  cond <- ir$args[[1]]
  expect_equal(cond$op, "==")
  s <- cond$args[[1]]
  expect_equal(s$op, "cummin")
  encoded <- s$args[[1]]
  expect_equal(encoded$op, "if_else")
  expect_equal(encoded$args[[1]]$op, "is.na")
  # yes: a bare NA literal with its sibling's type; no: s == 2L
  expect_true(ir$args[[2]]$na)
  expect_equal(ir$args[[2]]$type, "BOOL8")
  expect_equal(ir$args[[3]]$op, "==")

  expect_equal(parse_ir(quote(cumany(b)), schema_xyb)$args[[1]]$args[[1]]$op, "cummax")
  expect_falls_back(cumall(x), cumany(x), .schema = schema_xyb)
})

test_that("consecutive_id(x) desugars to cumsum() of an increment that has window calls", {
  ir <- parse_ir(quote(consecutive_id(x)))
  expect_equal(ir$op, "cumsum")
  expect_true(ir_has_window(ir))
  expect_true(ir_has_window(ir$args[[1]]))
  expect_falls_back(consecutive_id(x, y))
})

test_that("ntile() desugars to cast_int32(if_else(len == 0, NA, bins))", {
  ir <- parse_ir(quote(ntile(x, 3)))
  expect_true(ir_has_window(ir))
  expect_equal(ir$op, "cast_int32")
  expect_equal(unname(ir_infer_type(ir, schema_xyz)), "INT32")
  expect_equal(ir$args[[1]]$op, "if_else")
  expect_equal(ir$args[[1]]$args[[1]]$op, "==")
  # len: the non-missing rows, or n() when x is omitted
  expect_equal(ir$args[[1]]$args[[1]]$args[[1]]$op, "sum")

  ir <- parse_ir(quote(ntile(n = 3)))
  expect_true(ir_has_window(ir))
  expect_equal(ir$op, "cast_int32")
  expect_equal(ir_expr(ir$args[[1]]$args[[1]]$args[[1]]), quote(n()))

  expect_falls_back(ntile(x), ntile(x, 0))
})

test_that("sum(x, na.rm = TRUE) desugars x to coalesce(x, 0); other second arguments fall back", {
  expect_parses(sum(x), sum(x))
  expect_parses(sum(x, na.rm = FALSE), sum(x))
  expect_parses(sum(x, na.rm = TRUE), sum(coalesce(x, 0L)))
  expect_falls_back(sum(), sum(x, TRUE), sum(x, foo = TRUE), sum(x, na.rm = y > 0),
                    sum(x, na.rm = TRUE, extra = 1))
})

# -----------------------------------------------------------------------------
# A quosure inside the expression, as rlang::expr(fn(!!quo)) makes (dplyr's own
# tally_n() does for add_tally(wt = ))
# -----------------------------------------------------------------------------

test_that("a quosure embedded as a call argument is unwrapped", {
  wt <- rlang::quo(x)
  ir <- parse_ir(rlang::expr(base::sum(!!wt, na.rm = TRUE)))
  expect_equal(ir_expr(ir), quote(sum(coalesce(x, 0L))))
})

test_that("an embedded quosure resolves against its own environment, not the outer call's", {
  wt <- rlang::new_quosure(quote(outer_var), rlang::new_environment(list(outer_var = 42)))
  # max(), not sum(): a sum() of a literal is folded into the literal
  ir <- parse_ir(rlang::expr(base::max(!!wt)), env = rlang::empty_env())
  expect_equal(ir_expr(ir), quote(max(42)))
})
