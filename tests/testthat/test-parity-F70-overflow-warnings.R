# The integer-overflow warning in lazy plans.
#
# dplyr evaluates every expression of a verb on the rows that verb receives: a
# row whose integer `+`, `-` or `*` leaves +-.Machine$integer.max gives NA with
# the warning "NAs produced by integer overflow", whether or not a later verb
# drops that row or column. The optimizer must not change that: no filter
# pushdown below such a mutate, no pruning of its column, no merging of filter()
# calls, no pushdown into a join input whose rows don't all reach the output.

F70_M <- .Machine$integer.max

f70_df <- function() {
  data.frame(
    a = c(F70_M, 1L, 5L, 2L),
    b = c(1L, 2L, 3L, 4L),
    keep = c(FALSE, TRUE, TRUE, TRUE),
    x = c(1, 2, 3, 4),
    g = c("p", "p", "q", "q")
  )
}

# `pipeline(d, src)` gives dplyr's values and column classes, lazy and eager, and
# warns about integer overflow exactly when dplyr does (`warns`, checked on dplyr
# first). `src(df)` turns a second data.frame into the same kind of table as `d`.
f70_check <- function(pipeline, warns, arrange_by = NULL) {
  srcs <- list(
    dplyr = tibble::as_tibble,
    lazy = function(x) as_lazy(tbl_gpu(x)),
    eager = function(x) tbl_gpu(x, lazy = FALSE)
  )
  run <- function(kind) {
    src <- srcs[[kind]]
    out <- outcome_of(src(f70_df()), function(d) pipeline(d, src))
    if (inherits(out$value, "error")) stop(out$value)
    messages <- vapply(out$warnings, `[[`, "", "message")
    expect_identical(any(grepl("integer overflow", messages, fixed = TRUE)), warns,
                     label = sprintf("%s: integer-overflow warning", kind))
    oracle_normalize(out$value, arrange_by)
  }
  want <- run("dplyr")
  for (mode in c("lazy", "eager")) {
    got <- run(mode)
    expect_equal(got, want, label = sprintf("%s cuplyr values", mode))
    expect_identical(lapply(got, class), lapply(want, class),
                     label = sprintf("%s cuplyr column classes", mode))
  }
}

f70_expect_overflow <- function(pipeline, arrange_by = NULL) {
  f70_check(pipeline, warns = TRUE, arrange_by)
}

f70_expect_no_overflow <- function(pipeline, arrange_by = NULL) {
  f70_check(pipeline, warns = FALSE, arrange_by)
}

# --- pushdown below a mutate ----------------------------------------------------
#
# dplyr computes the mutate on every row, so the overflowing row warns even
# though the filter drops it.

test_that("pushdown: a filter after an overflowing mutate keeps the warning (settled chain)", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) d |> mutate(y = a + b) |> filter(keep))
})

test_that("pushdown: a filter after an overflowing mutate keeps the warning (with a select)", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) d |> mutate(y = a + b) |> filter(keep) |> select(b, y))
})

test_that("pushdown: explicit compute() of the plan keeps the warning", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) {
    r <- d |> mutate(y = a * 2L) |> filter(keep)
    if (is_tbl_gpu(r)) compute(r) else r
  })
})

test_that("pushdown: checked arithmetic next to a double expression, or nested in if_else()", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) d |> mutate(w = x * 2, y = a - (-1L)) |> filter(keep))
  f70_expect_overflow(function(d, src) {
    d |> mutate(y = dplyr::if_else(keep, a * 2L, 0L)) |> filter(keep)
  })
})

test_that("pushdown: a logical operand of integer arithmetic", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) d |> mutate(y = a + !keep) |> filter(b > 1L))
})

test_that("pushdown: two fused mutate() calls", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) d |> mutate(y = a + b) |> mutate(z = x * 2) |> filter(keep))
})

test_that("pushdown: grouped mutate and filter", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) {
    d |> group_by(g) |> mutate(y = a + b) |> filter(b > 1L) |> ungroup()
  })
})

# --- dead-column pruning --------------------------------------------------------
#
# dplyr computes a mutate column even when no later verb reads it.

test_that("pruning: an overflowing column dropped by select() still warns", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) d |> mutate(y = a + b) |> select(a, b))
  f70_expect_overflow(function(d, src) d |> mutate(y = a + b, w = x * 2) |> select(w))
})

test_that("pruning: transmute() and fused mutate() calls", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) d |> transmute(y = a + b, w = x) |> select(w))
  f70_expect_overflow(function(d, src) d |> mutate(y = a + b) |> mutate(w = x) |> select(w))
})

test_that("pruning: an overflowing column dropped after a join still warns", {
  skip_if_no_gpu()
  yy <- data.frame(b = c(2L, 3L, 4L), z = c(10, 20, 30))
  f70_expect_overflow(function(d, src) {
    d |>
      mutate(y = a + b) |>
      left_join(src(yy), by = "b", relationship = "many-to-many") |>
      select(a, z)
  })
})

# --- filter merging -------------------------------------------------------------
#
# A later filter() call sees only the rows the earlier ones kept, so arithmetic
# that would overflow on a dropped row does not warn.

test_that("merging: a later filter() does not see rows an earlier one dropped (settled chain)", {
  skip_if_no_gpu()
  f70_expect_no_overflow(function(d, src) d |> filter(a < 100L) |> filter(a + b > 0L))
})

test_that("merging: a filter pushed next to another filter is not merged with it", {
  skip_if_no_gpu()
  f70_expect_no_overflow(function(d, src) {
    d |> filter(a < 100L) |> mutate(w = x * 2) |> filter(a + b > 0L)
  })
})

test_that("merging: three filters, the checked one in the middle", {
  skip_if_no_gpu()
  f70_expect_no_overflow(function(d, src) {
    d |> filter(b > 1L) |> filter(a + b > 0L) |> filter(a < 100L)
  })
})

test_that("merging: an earlier filter that keeps no rows", {
  skip_if_no_gpu()
  f70_expect_no_overflow(function(d, src) d |> filter(b > 100L) |> filter(a + b > 0L))
})

test_that("merging: grouped filters", {
  skip_if_no_gpu()
  f70_expect_no_overflow(function(d, src) {
    d |> group_by(g) |> filter(a < 100L) |> filter(a + b > 0L) |> ungroup()
  })
})

test_that("merging: the checked predicate in the first filter, or in one call, still warns", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) d |> filter(a + b > 0L) |> filter(a < 100L))
  f70_expect_overflow(function(d, src) d |> filter(a < 100L, a + b > 0L))
})

# --- joins ----------------------------------------------------------------------
#
# A predicate after a join sees only the rows the join outputs.

test_that("joins: semi_join() and anti_join() drop the overflowing row first", {
  skip_if_no_gpu()
  yy <- data.frame(b = c(2L, 3L, 4L), z = c(10, 20, 30))
  y1 <- data.frame(b = 1L, z = 0)
  f70_expect_no_overflow(function(d, src) d |> semi_join(src(yy), by = "b") |> filter(a + b > 0L))
  f70_expect_no_overflow(function(d, src) d |> anti_join(src(y1), by = "b") |> filter(a + b > 0L))
})

test_that("joins: inner_join() drops the unmatched overflowing row (left and right inputs)", {
  skip_if_no_gpu()
  yy <- data.frame(b = c(2L, 3L, 4L), z = c(10, 20, 30))
  f70_expect_no_overflow(function(d, src) {
    d |> inner_join(src(yy), by = "b", relationship = "many-to-many") |> filter(a + b > 0L)
  }, arrange_by = "b")
  f70_expect_no_overflow(function(d, src) {
    src(yy) |> inner_join(d, by = "b", relationship = "many-to-many") |> filter(a * 2L > 0L)
  }, arrange_by = "b")
})

test_that("joins: cross_join() with an empty table", {
  skip_if_no_gpu()
  y0 <- data.frame(q = numeric())
  f70_expect_no_overflow(function(d, src) d |> cross_join(src(y0)) |> filter(a + b > 0L))
})

test_that("joins: every left row of a left join, and right row of a right join, is seen", {
  skip_if_no_gpu()
  yy <- data.frame(b = c(2L, 3L, 4L), z = c(10, 20, 30))
  f70_expect_overflow(function(d, src) {
    d |> left_join(src(yy), by = "b", relationship = "many-to-many") |> filter(a + b > 0L)
  }, arrange_by = "b")
  yr <- data.frame(b = c(2L, 99L), c = c(5L, F70_M))
  f70_expect_overflow(function(d, src) {
    d |> right_join(src(yr), by = "b", relationship = "many-to-many") |> filter(c + 1L > 0L)
  }, arrange_by = "b")
})

# --- plans ----------------------------------------------------------------------
#
# A pipeline without checked integer arithmetic is optimized fully. A checked
# predicate may still move into a left join's left input: every left row reaches
# the output.

f70_plan <- function(q) {
  capture.output(print(optimize_ast(q$lazy_ops)))
}

test_that("plans without checked integer arithmetic are unchanged", {
  skip_if_no_gpu()
  d <- data.frame(a = 1:4, b = 4:1, x = c(1, 2, 3, 4), keep = c(TRUE, FALSE, TRUE, TRUE))
  lz <- tbl_gpu(d, lazy = TRUE)
  y <- tbl_gpu(data.frame(b = 1:3, z = c(1, 2, 3)), lazy = TRUE)

  expect_identical(f70_plan(lz |> mutate(y = x + 1) |> filter(keep)), c(
    "ast_mutate [1 expressions]",
    "| ast_filter [1 predicates]",
    "| | ast_source [4 cols]"
  ))
  expect_identical(f70_plan(lz |> mutate(y = a %/% 2L, m = a %% 3L, n = -a) |> filter(b > 1L)), c(
    "ast_mutate [3 expressions]",
    "| ast_filter [1 predicates]",
    "| | ast_source [4 cols]"
  ))
  expect_identical(f70_plan(lz |> mutate(y = x * 2, w = x + 1) |> select(a, w)), c(
    "ast_select [2 cols]",
    "| ast_mutate [1 expressions]",
    "| | ast_select [2 cols]",
    "| | | ast_source [4 cols]"
  ))
  expect_identical(f70_plan(lz |> filter(a > 1L) |> filter(b < 4L, x > 1)), c(
    "ast_filter [3 predicates]",
    "| ast_source [4 cols]"
  ))
  expect_identical(f70_plan(lz |> filter(x > 1) |> filter(x * 2 > 3)), c(
    "ast_filter [2 predicates]",
    "| ast_source [4 cols]"
  ))
  expect_identical(f70_plan(lz |> inner_join(y, by = "b", relationship = "many-to-many") |>
                              filter(x > 1, z > 1)), c(
    "ast_join [inner join; on b == b]",
    "| ast_filter [1 predicates]",
    "| | ast_source [4 cols]",
    "| ast_filter [1 predicates]",
    "| | ast_source [2 cols]"
  ))
  expect_identical(f70_plan(lz |> semi_join(y, by = "b") |> filter(x > 2)), c(
    "ast_join [semi join; on b == b]",
    "| ast_filter [1 predicates]",
    "| | ast_source [4 cols]",
    "| ast_select [1 cols]",
    "| | ast_source [2 cols]"
  ))
})

test_that("a checked predicate still moves into a left join's left input", {
  skip_if_no_gpu()
  d <- data.frame(a = 1:4, b = 4:1, x = c(1, 2, 3, 4))
  lz <- tbl_gpu(d, lazy = TRUE)
  y <- tbl_gpu(data.frame(b = 1:3, z = c(1, 2, 3)), lazy = TRUE)
  expect_identical(f70_plan(lz |> left_join(y, by = "b", relationship = "many-to-many") |>
                              filter(a + b > 0L)), c(
    "ast_join [left join; on b == b]",
    "| ast_filter [1 predicates]",
    "| | ast_source [3 cols]",
    "| ast_source [2 cols]"
  ))
})

# --- siblings in one filter() call ----------------------------------------------
#
# All predicates of one filter() call are evaluated on the same rows, so when a
# checked predicate cannot move into a join input, its siblings must not either:
# they would drop rows before it is evaluated.

test_that("joins: a checked predicate's siblings stay with it (semi/anti)", {
  skip_if_no_gpu()
  y1 <- data.frame(b = c(1L, 2L, 3L), z = c(10, 20, 30))
  y2 <- data.frame(b = c(2L, 3L), z = c(20, 30))
  f70_expect_overflow(function(d, src) {
    d |> semi_join(src(y1), by = "b") |> filter(keep, a + b > 0L)
  })
  f70_expect_overflow(function(d, src) {
    d |> anti_join(src(y2), by = "b") |> filter(keep, a + b > 0L)
  })
})

test_that("joins: a checked predicate's siblings stay with it (inner/cross/left)", {
  skip_if_no_gpu()
  y1 <- data.frame(b = c(1L, 2L, 3L), z = c(10, 20, 30))
  yq <- data.frame(q = c(1, 2))
  f70_expect_overflow(function(d, src) {
    d |> inner_join(src(y1), by = "b", relationship = "many-to-many") |> filter(z > 10, a + b > 0L)
  }, arrange_by = "b")
  f70_expect_overflow(function(d, src) {
    d |> inner_join(src(y1), by = "b", relationship = "many-to-many") |> filter(keep, a + b > 0L)
  }, arrange_by = "b")
  f70_expect_overflow(function(d, src) d |> cross_join(src(yq)) |> filter(q > 100, a + b > 0L))
  f70_expect_overflow(function(d, src) {
    d |> left_join(src(y1), by = "b", relationship = "many-to-many") |> filter(keep, (a + b) > z)
  }, arrange_by = "b")
})

test_that("joins: a checked predicate that moves into a left join's left input", {
  skip_if_no_gpu()
  y1 <- data.frame(b = c(1L, 2L, 3L), z = c(10, 20, 30))
  # its right-only sibling stays above; every left row is still seen
  f70_expect_overflow(function(d, src) {
    d |> left_join(src(y1), by = "b", relationship = "many-to-many") |> filter(a + b > 0L, z > 10)
  }, arrange_by = "b")
  # it lands on a filter already in the left input and is not merged with it
  f70_expect_no_overflow(function(d, src) {
    d |>
      filter(a < 100L) |>
      left_join(src(y1), by = "b", relationship = "many-to-many") |>
      filter(a + b > 0L)
  }, arrange_by = "b")
})

test_that("a filter node whose checked predicate stays above a join stays whole", {
  skip_if_no_gpu()
  d <- data.frame(a = 1:4, b = 4:1, x = c(1, 2, 3, 4), keep = c(TRUE, FALSE, TRUE, TRUE))
  lz <- tbl_gpu(d, lazy = TRUE)
  y <- tbl_gpu(data.frame(b = 1:3, z = c(1, 2, 3)), lazy = TRUE)
  expect_identical(f70_plan(lz |> inner_join(y, by = "b", relationship = "many-to-many") |>
                              filter(x > 1, a + b > 0L)), c(
    "ast_filter [2 predicates]",
    "| ast_join [inner join; on b == b]",
    "| | ast_source [4 cols]",
    "| | ast_source [2 cols]"
  ))
  expect_identical(f70_plan(lz |> semi_join(y, by = "b") |> filter(x > 2, a + b > 0L)), c(
    "ast_filter [2 predicates]",
    "| ast_join [semi join; on b == b]",
    "| | ast_source [4 cols]",
    "| | ast_select [1 cols]",
    "| | | ast_source [2 cols]"
  ))
})

test_that("a window mutate with checked arithmetic, then a filter", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) d |> mutate(y = a + dplyr::lead(a)) |> filter(keep))
})

test_that("pruning keeps a checked expression in a join's right input", {
  skip_if_no_gpu()
  yc <- data.frame(b = c(1L, 2L, 3L), c = c(F70_M, 1L, 2L))
  f70_expect_overflow(function(d, src) d |> semi_join(src(yc) |> mutate(w = c * 2L), by = "b"))
  f70_expect_overflow(function(d, src) {
    d |>
      left_join(src(yc) |> mutate(w = c * 2L), by = "b", relationship = "many-to-many") |>
      select(a, c)
  }, arrange_by = "a")
})

test_that("pruning keeps a checked expression below a barrier in a join input", {
  skip_if_no_gpu()
  yy <- data.frame(b = c(2L, 3L, 4L), z = c(10, 20, 30))
  f70_expect_overflow(function(d, src) {
    d |>
      mutate(y = a + b) |>
      arrange(x) |>
      left_join(src(yy), by = "b", relationship = "many-to-many") |>
      select(a, z)
  }, arrange_by = "a")
})

test_that("filter_out() and if_any() after a filter are not merged with it", {
  skip_if_no_gpu()
  f70_expect_no_overflow(function(d, src) d |> filter(a < 100L) |> filter_out(a + b > 0L))
  f70_expect_no_overflow(function(d, src) {
    d |> filter(a < 100L) |> filter(dplyr::if_any(c(a, b), ~ .x + b > 0L))
  })
})

test_that("a null literal over a checked node, and checked nodes over call operands", {
  skip_if_no_gpu()
  f70_expect_overflow(function(d, src) d |> mutate(z = (a + b) - NA) |> filter(keep))
  f70_expect_overflow(function(d, src) d |> mutate(y = abs(a) * 2L) |> filter(keep))
  f70_expect_overflow(function(d, src) {
    d |> mutate(y = dplyr::if_else(b > 0L, a, NA) * 2L) |> filter(keep)
  })
})

# --- ir_has_checked_int() -------------------------------------------------------
#
# It mirrors checked_int_kind() kind 1 of inst/binding/src/expr_eval.hpp, minus
# the nodes C++ never reports overflow for.

f70_flag <- function(expr, types = c(a = "INT32", b = "INT32", x = "FLOAT64", l = "BOOL8")) {
  schema <- list(names = names(types), types = unname(types))
  ir <- ir_parse_quo(rlang::new_quosure(expr, globalenv()), schema)
  ir_has_checked_int(ir, schema)
}

test_that("ir_has_checked_int() flags integer +, -, * only", {
  expect_true(f70_flag(quote(a + b)))
  expect_true(f70_flag(quote(a - 1L)))
  expect_true(f70_flag(quote(a * b > 3L)))
  expect_true(f70_flag(quote(l + l)))
  expect_true(f70_flag(quote((a * b) + x)))
  expect_false(f70_flag(quote(x + 1)))
  expect_false(f70_flag(quote(a + x)))
  expect_false(f70_flag(quote(a + 1)))
  expect_false(f70_flag(quote(a %/% b)))
  expect_false(f70_flag(quote(a %% 2L)))
  expect_false(f70_flag(quote(a > b)))
  expect_false(f70_flag(quote(a)))
})

test_that("ir_has_checked_int() skips a node with a null literal operand but walks below it", {
  expect_false(f70_flag(quote(a + NA)))
  expect_false(f70_flag(quote(a * NA_integer_)))
  expect_false(f70_flag(quote(NA_integer_ - b)))
  expect_true(f70_flag(quote((a * b) + NA)))
  expect_true(f70_flag(quote(NA + (a - b))))
})

test_that("a null-literal node does not block pushdown", {
  skip_if_no_gpu()
  d <- data.frame(a = 1:4, b = 4:1, keep = c(TRUE, FALSE, TRUE, TRUE))
  lz <- as_lazy(tbl_gpu(d))
  q <- lz |> mutate(y = a + NA) |> filter(keep)
  p <- f70_plan(q)
  expect_match(p[1], "ast_mutate")
  expect_match(p[2], "ast_filter")
  expect_equal(
    tibble::as_tibble(collect(q)),
    tibble::as_tibble(d |> dplyr::mutate(y = a + NA) |> dplyr::filter(keep))
  )
})

# ir_has_checked_int() types each subtree once. This reference re-infers every
# call operand with ir_infer_type(): the two must agree on every tree.
f70_naive <- function(ir, schema) {
  if (is.null(ir) || !identical(ir$kind, "call")) return(FALSE)
  args <- ir$args
  if (length(args) == 2L && ir$op %in% c("+", "-", "*") &&
        !ir_lit_is_null(args[[1]]) && !ir_lit_is_null(args[[2]])) {
    leaf_type <- function(a) {
      if (a$kind == "col") {
        idx <- match(a$name, schema$names)
        if (is.na(idx)) "missing" else schema$types[idx]
      } else a$type
    }
    is_call <- vapply(args, function(a) a$kind == "call", logical(1))
    verdict <- NA
    known <- 0L
    for (a in args[!is_call]) {
      t <- leaf_type(a)
      if (is.null(t)) next
      if (t == "missing") { verdict <- TRUE; break }
      known <- known + 1L
      if (!t %in% c("INT32", "BOOL8")) { verdict <- FALSE; break }
    }
    if (is.na(verdict)) {
      for (a in args[is_call]) {
        t <- tryCatch(ir_infer_type(a, schema), error = function(e) NA_character_)
        if (is.na(t)) { verdict <- TRUE; break }
        known <- known + 1L
        if (!t %in% c("INT32", "BOOL8")) { verdict <- FALSE; break }
      }
      if (is.na(verdict)) verdict <- known > 0L
    }
    if (verdict) return(TRUE)
  }
  any(vapply(args, f70_naive, logical(1), schema = schema))
}

f70_chain <- function(n, bottom, leaf) {
  nm <- c("x0", paste0("v", seq_len(n)))
  schema <- list(names = nm, types = c(bottom, rep(leaf, n)))
  e <- as.name("x0")
  for (v in nm[-1]) e <- call("+", e, as.name(v))
  list(ir = ir_parse_quo(rlang::new_quosure(e, globalenv()), schema), schema = schema)
}

test_that("ir_has_checked_int() on long + chains", {
  # a double at the bottom makes every node of the chain double
  ch <- f70_chain(16, "FLOAT64", "INT32")
  expect_false(ir_has_checked_int(ch$ir, ch$schema))
  ch <- f70_chain(16, "FLOAT64", "FLOAT64")
  expect_false(ir_has_checked_int(ch$ir, ch$schema))
  ch <- f70_chain(16, "INT32", "INT32")
  expect_true(ir_has_checked_int(ch$ir, ch$schema))
  # an integer pair at the bottom, a double leaf above it
  ch <- f70_chain(16, "INT32", "INT32")
  ch$schema$types[17] <- "FLOAT64"
  expect_true(ir_has_checked_int(ch$ir, ch$schema))
  # a double bottom, an integer pair as a call operand higher up
  types <- c(a = "INT32", b = "INT32", x = "FLOAT64")
  expect_true(f70_flag(quote(x + a + (a + b) + a), types))
  expect_false(f70_flag(quote(x + a + (a + 1) + a), types))
})

test_that("ir_has_checked_int() agrees with re-inferring every call operand", {
  withr::local_seed(70)
  sch <- list(names = c("a", "b", "x", "l", "s"),
              types = c("INT32", "INT32", "FLOAT64", "BOOL8", "STRING"))
  # the same IR typed against other schemas, so that some subtrees fail to type
  # (STRING arithmetic) or name a missing column
  schemas <- list(
    sch,
    list(names = sch$names, types = c("FLOAT64", "INT32", "INT32", "BOOL8", "STRING")),
    list(names = sch$names, types = c("STRING", "INT32", "FLOAT64", "INT32", "INT32")),
    list(names = c("b", "x"), types = c("INT32", "FLOAT64"))
  )
  leaves <- list(quote(a), quote(b), quote(x), quote(l), quote(s), 1L, 2.5, NA,
                 NA_integer_, NA_real_, TRUE)
  ops <- c("+", "-", "*", "+", "-", "*", "%/%", ">", "&", "/")
  gen <- function(depth) {
    if (depth == 0 || stats::runif(1) < 0.25) return(leaves[[sample(length(leaves), 1)]])
    r <- stats::runif(1)
    if (r < 0.75) return(call(sample(ops, 1), gen(depth - 1), gen(depth - 1)))
    if (r < 0.85) return(call("abs", gen(depth - 1)))
    if (r < 0.9) return(call("-", gen(depth - 1)))
    call("if_else", call(">", gen(depth - 1), 0L), gen(depth - 1), gen(depth - 1))
  }
  n <- 0L
  checked <- 0L
  mismatches <- list()
  while (n < 600L) {
    e <- gen(sample(1:6, 1))
    ir <- tryCatch(ir_parse_quo(rlang::new_quosure(e, globalenv()), sch),
                   error = function(err) NULL)
    if (is.null(ir)) next
    n <- n + 1L
    for (s in schemas) {
      flag <- ir_has_checked_int(ir, s)
      checked <- checked + flag
      if (!identical(flag, f70_naive(ir, s))) {
        mismatches[[length(mismatches) + 1L]] <- list(expr = e, types = s$types)
      }
    }
  }
  expect_identical(mismatches, list())
  # (the trees reach both answers)
  expect_gt(checked, 100L)
  expect_lt(checked, 600L * 4L - 100L)
})
