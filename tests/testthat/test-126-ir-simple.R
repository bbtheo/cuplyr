# #126: ir_parse_quo() answers a plain arithmetic/comparison dot through
# ir_parse_simple() (R/ir.R). It must give the IR, the type and the fallback
# state the general parse (ir_parse_expr() + ir_infer_type() + the checks) gives,
# and only answer what it can prove that for.

simple_schema <- function(extra = NULL) {
  names <- c("i", "f", "j", "g", "b", "s", "d", "l", "p")
  types <- c(i = "INT32", f = "FLOAT64", j = "INT32", g = "FLOAT64", b = "BOOL8", s = "STRING",
             d = "TIMESTAMP_DAYS", l = "INT64", p = "TIMESTAMP_MICROSECONDS")
  keep <- !names %in% extra
  list(names = names[keep], types = types[keep])
}

# `plain`: only the leaves and ops the plain path takes (so a good share of the
# trees do reach it); otherwise the odd ones too
random_tree <- function(depth, leaves, ops, plain = FALSE) {
  pick <- function(x) x[[sample.int(length(x), 1L)]]
  if (depth <= 0L || runif(1) < 0.3) {
    if (plain) {
      return(if (runif(1) < 0.65) as.name(pick(leaves)) else pick(list(2, 0.5, 3L, 1e3, 100L, 0)))
    }
    return(switch(pick(c("col", "col", "col", "lit", "lit", "odd")),
      col = as.name(pick(leaves)),
      lit = pick(list(2, 0.5, 3L, 1e3, 100L, 0, -1, NA_real_, NA_integer_, Inf, NaN, TRUE, "a", 2L:3L, NULL)),
      odd = pick(list(quote(k), quote(.data$f), quote(.env$k), as.Date("2020-01-01")))
    ))
  }
  op <- pick(ops)
  if (identical(op, "(")) {
    return(call("(", random_tree(depth - 1L, leaves, ops, plain)))
  }
  if (identical(op, "u-")) {
    return(call("-", random_tree(depth - 1L, leaves, ops, plain)))
  }
  call(op, random_tree(depth - 1L, leaves, ops, plain), random_tree(depth - 1L, leaves, ops, plain))
}

# what a parse gives, as comparable values: the IR (or NULL), the type of a
# non-NULL IR, or the condition it raised
parse_outcome <- function(quo, schema) {
  col <- fallback_reasons_open()
  on.exit(fallback_reasons_close(col))
  ir <- tryCatch(ir_parse_quo(quo, schema), error = function(e) e)
  if (inherits(ir, "error")) {
    return(list(error = c(class(ir), conditionMessage(ir))))
  }
  list(ir = ir,
       type = if (!is.null(ir)) tryCatch(ir_infer_type_memo(ir, schema), error = function(e) conditionMessage(e)),
       fresh_type = if (!is.null(ir)) tryCatch(ir_infer_type(ir, schema), error = function(e) conditionMessage(e)))
}

test_that("the plain-dot parse is the general parse on random trees", {
  set.seed(126)
  env <- new.env()
  env$k <- 5
  ops <- c("+", "-", "*", "/", "==", "!=", "<", "<=", ">", ">=", "(", "u-", "^", "%%", "&", "%/%")
  schemas <- list(
    simple_schema(),
    simple_schema(extra = "p"),
    simple_schema(extra = c("p", "d", "l", "b", "s")),
    schema_hash_new(simple_schema(extra = "p"))
  )
  hits <- 0L
  total <- 0L
  for (schema in schemas) {
    leaves <- c("i", "f", "j", "g", "b", "s", "d", "l", "p", "zz")
    for (n in 1:250) {
      plain <- n %% 2L == 0L
      expr <- if (plain) {
        random_tree(sample.int(4L, 1L), c("i", "f", "j", "g"), c("+", "-", "*", "/", "==", "<", ">=", "("), TRUE)
      } else {
        random_tree(sample.int(4L, 1L), leaves, ops)
      }
      if (!is.call(expr)) next
      quo <- rlang::new_quosure(expr, env)
      fast <- parse_outcome(quo, schema)
      shown <- paste(deparse(expr), collapse = " ")
      if (!is.null(ir_parse_simple(expr, schema))) hits <- hits + 1L
      total <- total + 1L
      general <- testthat::with_mocked_bindings(
        parse_outcome(quo, schema),
        ir_parse_simple = function(expr, schema) NULL
      )
      expect_identical(fast$error, general$error, info = shown)
      expect_identical(fast$ir, general$ir, info = shown)
      expect_identical(fast$type, general$type, info = shown)
      expect_identical(fast$fresh_type, general$fresh_type, info = shown)
    }
  }
  # the property has teeth: a good share of the trees take the plain path
  expect_gt(hits, 40L)
  expect_lt(hits, total)
})

test_that("the plain-dot parse answers the common shapes and gives up on the rest", {
  schema <- simple_schema(extra = "p")
  yes <- list(quote(i * 2L), quote(f * 2 + g), quote((i + j) / 2), quote(f > 0.5), quote(i == 3L),
              quote(f - g * 0.1), quote((f > 1)), quote(i <= j))
  for (e in yes) {
    expect_false(is.null(ir_parse_simple(e, schema)), info = deparse(e))
    expect_identical(.ir_simple_state$type, ir_infer_type(ir_parse_simple(e, schema), schema), info = deparse(e))
  }
  no <- list(quote(b + 1), quote(s == "a"), quote(l + 1L), quote(d + 1), quote(2 * 3), quote(-f), quote(f^2),
             quote(f %% 2), quote(zz + 1), quote(f + NA_real_), quote(f * Inf), quote(base::`+`(f, 1)),
             quote(f(1, 2)), quote((f > 1) + 1), quote(.data$f + 1), quote(f), quote((f)), 2,
             quote(`+`(e1 = f, e2 = 1)))
  for (e in no) {
    expect_null(ir_parse_simple(e, schema), info = deparse(e))
  }
  # a POSIXct column in the schema, or a hashed schema, is the general path's
  expect_null(ir_parse_simple(quote(f * 2), simple_schema()))
  expect_null(ir_parse_simple(quote(f * 2), schema_hash_new(schema)))
  # none of its ops is judged by ir_check_type_operands() for numeric operands only
  expect_false(any(ir_simple_ops %in% ir_native_arg_op_names))
})

test_that("a column of a table with a POSIXct, factor or integer64 column still parses the same", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 2, 3), y = c(4, 5, 6))
  df$when <- as.POSIXct("2024-01-01", tz = "UTC") + 1:3
  df$fac <- factor(c("a", "b", "a"))
  for (lazy in c(FALSE, TRUE)) {
    check <- if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr
    check(df, function(d) d |> mutate(z = x * 2 + y, w = (x + y) / 2) |> filter(z > 5))
  }
})
