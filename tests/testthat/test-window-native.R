# The C++ window kernel (inst/binding/src/ops_window.cpp) driven through
# hand-built ast_window nodes, without R/window.R's planning. mutate()'s window
# functions are compared with dplyr in test-dplyr-window-mutate.R,
# test-dplyr-rank.R and test-dplyr-order-by.R.

run_window <- function(df, specs, group_cols = character(), lazy = FALSE) {
  tbl <- tbl_gpu(df, lazy = lazy)
  node <- ast_window(input_node(tbl), specs, group_cols)
  collect(push_op(tbl, node))
}

cum_spec <- function(name, fn = "cumsum") {
  window_spec(name, fn, value_col = "x", output_type = "FLOAT64")
}
shift_spec <- function(name, fn = "lag", type = "FLOAT64", n = 1L, ...) {
  window_spec(name, fn, value_col = "x", output_type = type, n = n, ...)
}
row_number_spec <- window_spec("rn", "row_number", output_type = "INT32")

# Rows in random order: a grouped input would hide a wrong gather/scatter
# permutation.
test_that("grouped cumsum() and lag() on shuffled rows match dplyr", {
  skip_if_no_gpu()
  set.seed(101)
  n <- 100000L
  df <- data.frame(grp = sample(1:200, n, replace = TRUE), x = rnorm(n))
  expected <- dplyr::mutate(dplyr::group_by(df, grp), cs = cumsum(x), lg = dplyr::lag(x))

  result <- run_window(df, list(cum_spec("cs"), shift_spec("lg")), group_cols = "grp")
  expect_equal(result$cs, expected$cs, tolerance = 1e-9)
  expect_equal(result$lg, expected$lg)
  expect_equal(result[c("grp", "x")], df)
})

test_that("grouped row_number() handles duplicate + NA group keys", {
  skip_if_no_gpu()
  for (grp in list(c(1, 1, NA, 2, 2, NA, 1, 2, NA), c(2, 1, 2, 1, 1, 2, 2, 1, 1))) {
    df <- data.frame(grp = grp, x = 1:9)
    expected <- dplyr::mutate(dplyr::group_by(df, grp), rn = dplyr::row_number())$rn
    expect_equal(run_window(df, list(row_number_spec), group_cols = "grp")$rn, expected,
                 info = paste("grp:", toString(grp)))
  }
})

# cudf's group scans skip nulls; the kernel makes an NA sticky, as in R.
test_that("cumulative functions keep R's sticky NA, ungrouped and grouped", {
  skip_if_no_gpu()
  df <- data.frame(x = c(3, 1, NA, 5, 2))
  result <- run_window(df, list(cum_spec("cs"), cum_spec("mx", "cummax"),
                                cum_spec("mn", "cummin"), cum_spec("pr", "cumprod")))
  expect_equal(result$cs, c(3, 4, NA, NA, NA))
  expect_equal(result$mx, cummax(df$x))
  expect_equal(result$mn, cummin(df$x))
  expect_equal(result$pr, cumprod(df$x))

  df <- data.frame(grp = c(1, 1, 1, 1, 2, 2, 2), x = c(1, 2, NA, 4, 5, NA, 1))
  expected <- dplyr::mutate(dplyr::group_by(df, grp), cs = cumsum(x))$cs
  expect_equal(run_window(df, list(cum_spec("cs")), group_cols = "grp")$cs, expected)
})

test_that("lag()/lead() fill with NA or `default`, in the value column's type", {
  skip_if_no_gpu()
  df <- data.frame(x = 1:10)
  result <- run_window(df, list(
    shift_spec("lg", type = "INT32"),
    shift_spec("lg2", type = "INT32", n = 2L),
    shift_spec("lg0", type = "INT32", default = ir_lit_from_r(0L)),
    shift_spec("ld", "lead", type = "INT32", default = ir_lit_from_r(-1L))
  ))
  expect_identical(result$lg, dplyr::lag(df$x))
  expect_identical(result$lg2, dplyr::lag(df$x, n = 2))
  expect_identical(result$lg0, c(0L, 1:9))
  expect_identical(result$ld, dplyr::lead(df$x, default = -1L))

  # default = NA is no default
  result <- run_window(data.frame(x = c(10.5, 20.5, 30.5, 40.5)), list(
    shift_spec("ld_na", "lead", default = ir_lit(value = NULL, type = NULL, na = TRUE)),
    shift_spec("ld", "lead")
  ))
  expect_equal(result$ld_na, c(20.5, 30.5, 40.5, NA))
  expect_equal(result$ld, c(20.5, 30.5, 40.5, NA))
})

test_that("specs of different families share one node, ungrouped, one group and single-row groups", {
  skip_if_no_gpu()
  specs <- list(row_number_spec, cum_spec("cs"), shift_spec("lg"))
  x <- c(5, 3, 8, 1, 9, 2)

  for (group_cols in list(character(), "grp")) {
    result <- run_window(data.frame(grp = 1, x = x), specs, group_cols = group_cols)
    expect_equal(result$rn, 1:6)
    expect_equal(result$cs, cumsum(x))
    expect_equal(result$lg, dplyr::lag(x))
  }

  result <- run_window(data.frame(grp = 1:6, x = x), specs, group_cols = "grp")
  expect_equal(result$rn, rep(1L, 6))
  expect_equal(result$cs, x)
  expect_equal(result$lg, rep(NA_real_, 6))
})

test_that("0-row table: window node returns 0 rows with the appended columns", {
  skip_if_no_gpu()
  df <- data.frame(grp = integer(0), x = numeric(0))
  result <- run_window(df, list(cum_spec("cs")), group_cols = "grp")
  expect_equal(nrow(result), 0)
  expect_true("cs" %in% names(result))
})

test_that("lazy exec mode produces the same result as eager", {
  skip_if_no_gpu()
  df <- data.frame(grp = c(1, 1, 2, 2, 1), x = c(1, 2, 3, 4, 5))
  eager <- run_window(df, list(cum_spec("cs")), group_cols = "grp", lazy = FALSE)
  lazy <- run_window(df, list(cum_spec("cs")), group_cols = "grp", lazy = TRUE)
  expect_equal(tibble::as_tibble(eager), tibble::as_tibble(lazy))
})

test_that("lower_window() accepts a ranked row_number(x) and an aggregate spec", {
  skip_if_no_gpu()
  df <- data.frame(x = c(3, 1, 2))
  ranked <- window_spec("rn", "row_number", value_col = "x", order_cols = "x",
                        order_desc = FALSE, output_type = "INT32")
  result <- run_window(df, list(ranked, cum_spec("m", "mean")))
  expect_equal(result$rn, c(3L, 1L, 2L))
  expect_equal(result$m, rep(2, 3))
})

# cudf's null_order is a physical placement: AFTER puts nulls first in a
# descending sort, and the rank scan then counts them in its running position.
# The kernel flips the null order with the direction.
test_that("min_rank() with a DESCENDING frame and NA values ranks correctly", {
  skip_if_no_gpu()
  spec <- window_spec("mr", "min_rank", value_col = "x", order_cols = "x",
                      order_desc = TRUE, output_type = "INT32")
  expect_equal(run_window(data.frame(x = c(3, 2, 1, NA, NA)), list(spec))$mr,
               c(1L, 2L, 3L, NA, NA))

  df <- data.frame(g = c(1, 1, 1, 1, 1, 2, 2, 2), x = c(3, NA, 1, NA, 2, 5, NA, 1))
  expected <- dplyr::mutate(dplyr::group_by(df, g), mr = dplyr::min_rank(dplyr::desc(x)))$mr
  expect_equal(run_window(df, list(spec), group_cols = "g")$mr, expected)
})

test_that("lower_window() rejects a spec with an unrecognized window fn", {
  skip_if_no_gpu()
  expect_error(
    run_window(data.frame(x = c(3, 1, 2)), list(cum_spec("z", "not_a_real_window_fn"))),
    "unrecognized"
  )
})

test_that("ast_window() is a barrier that appends one column per spec", {
  source <- ast_source(list(names = c("x", "grp"), types = c("FLOAT64", "INT32")))
  node <- ast_window(source, list(cum_spec("cs")), group_cols = "grp")
  expect_s3_class(node, "ast_window")
  expect_equal(node$type, "window")
  expect_true(is_barrier(node))

  schema <- node_schema(node)
  expect_equal(schema$names, c("x", "grp", "cs"))
  expect_equal(unname(schema$types), c("FLOAT64", "INT32", "FLOAT64"))
})
