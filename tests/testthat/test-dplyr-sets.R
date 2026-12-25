# Set operations: union(), union_all(), intersect(), setdiff(), symdiff(), setequal().
# The first part follows dplyr's own test-sets.R section by section.

# `op` on two tables, eager and lazy, against dplyr.
compare_set_op <- function(x_df, y_df, op, arrange_by = NULL) {
  expect_dplyr_both(x_df, function(x) op(x, table_like(x, y_df)), arrange_by = arrange_by)
}

set_op_fns <- list(
  union = dplyr::union, union_all = dplyr::union_all,
  intersect = dplyr::intersect, setdiff = dplyr::setdiff,
  symdiff = dplyr::symdiff
)

compare_set_ops <- function(x_df, y_df) {
  for (op in set_op_fns) compare_set_op(x_df, y_df, op)
}

# --- dplyr's test-sets.R --------------------------------------------------------

test_that("x used as basis of output (dplyr #3839)", {
  skip_if_no_gpu()
  df1 <- tibble::tibble(x = 1:4, y = 1)
  df2 <- tibble::tibble(y = 1, x = c(4, 2))

  compare_set_ops(df1, df2)
})

test_that("set operations (apart from union_all) remove duplicates", {
  skip_if_no_gpu()
  df1 <- tibble::tibble(x = c(1, 1, 2))
  df2 <- tibble::tibble(x = 2)

  compare_set_ops(df1, df2)
})

test_that("standard coercion rules are used (dplyr #799)", {
  skip_if_no_gpu()
  compare_set_ops(tibble::tibble(x = 1:2, y = c(1, 1)), tibble::tibble(x = 1:2, y = 1:2))
})

test_that("grouping metadata is reconstructed (dplyr #3587)", {
  skip_if_no_gpu()
  df1 <- tibble::tibble(x = 1:4, g = rep(1:2, each = 2))
  df2 <- tibble::tibble(x = 3:6, g = rep(2:3, each = 2))
  for (op in set_op_fns) compare_set_op(df1, df2, function(x, y) op(dplyr::group_by(x, g), y))
})

test_that("extra arguments in ... error", {
  skip_if_no_gpu()
  gx <- tbl_gpu(tibble::tibble(var = 1:3))
  gy <- tbl_gpu(tibble::tibble(var = 2:4))

  for (nm in names(set_op_fns)) {
    fn <- set_op_fns[[nm]]
    expect_error(fn(gx, gy, z = 3), "must be empty", info = nm)
  }
})

test_that("incompatible data frames error (dplyr #903): different column count", {
  skip_if_no_gpu()
  gx <- tbl_gpu(tibble::tibble(x = 1))
  gy <- tbl_gpu(tibble::tibble(x = 1, y = 1))

  for (nm in names(set_op_fns)) {
    fn <- set_op_fns[[nm]]
    expect_error(fn(gx, gy), "not compatible", info = nm)
    expect_error(fn(gx, gy), "Different number of columns: 1 vs 2", info = nm)
  }
})

# --- setequal -------------------------------------------------------------------

test_that("setequal ignores column and row order", {
  skip_if_no_gpu()
  df1 <- tibble::tibble(x = 1:2, y = 3:4)
  df2 <- df1[2:1, 2:1]

  expect_true(dplyr::setequal(tbl_gpu(df1), tbl_gpu(df2)))
  expect_true(dplyr::setequal(tbl_gpu(df2), tbl_gpu(df1)))
})

test_that("setequal ignores duplicated rows (dplyr #6057)", {
  skip_if_no_gpu()
  df1 <- tibble::tibble(x = 1)
  df2 <- df1[c(1, 1, 1), ]

  expect_true(dplyr::setequal(tbl_gpu(df1), tbl_gpu(df2)))
  expect_true(dplyr::setequal(tbl_gpu(df2), tbl_gpu(df1)))
})

test_that("setequal uses coercion rules (dplyr #6114)", {
  skip_if_no_gpu()
  df1 <- tibble::tibble(x = 1)
  df2 <- tibble::tibble(x = 1L)

  expect_true(dplyr::setequal(tbl_gpu(df1), tbl_gpu(df2)))
  expect_true(dplyr::setequal(tbl_gpu(df2), tbl_gpu(df1)))
})

test_that("setequal tibbles must have same rows and columns", {
  skip_if_no_gpu()
  # Different rows are the definition of not equal -- not an error.
  expect_false(dplyr::setequal(tbl_gpu(tibble::tibble(x = 1:2)), tbl_gpu(tibble::tibble(x = 2:3))))

  # Different or incompatible columns are an error, like the other set ops.
  expect_error(
    dplyr::setequal(tbl_gpu(tibble::tibble(x = 1:2)), tbl_gpu(tibble::tibble(y = 1:2))),
    "not compatible"
  )
  expect_error(
    dplyr::setequal(tbl_gpu(tibble::tibble(x = 1:2)), tbl_gpu(tibble::tibble(x = c("a", "b")))),
    "not compatible"
  )
})

test_that("setequal checks y is a data frame", {
  skip_if_no_gpu()
  expect_error(
    dplyr::setequal(tbl_gpu(mtcars), 1),
    "must be a data frame"
  )
})

test_that("setequal checks for extra arguments", {
  skip_if_no_gpu()
  gt <- tbl_gpu(mtcars)
  expect_error(dplyr::setequal(gt, gt, z = 2), "must be empty")
})

# --- types, names and rows ------------------------------------------------------

test_that("y may be a plain data.frame (auto-uploaded, no copy= needed)", {
  skip_if_no_gpu()
  gx <- tbl_gpu(tibble::tibble(x = 1:3))
  y_df <- tibble::tibble(x = c(2, 4))

  result <- dplyr::union(gx, y_df) |> collect()
  expect_equal(sort(result$x), c(1, 2, 3, 4))
})

test_that("column order may differ between x and y (matched by name)", {
  skip_if_no_gpu()
  df1 <- tibble::tibble(a = 1:3, b = c("x", "y", "z"))
  df2 <- tibble::tibble(b = c("y", "w"), a = c(2L, 4L))

  compare_set_ops(df1, df2)
})

test_that("missing/extra column names error, naming the offending columns", {
  skip_if_no_gpu()
  gx <- tbl_gpu(tibble::tibble(a = 1, b = 2))
  gy <- tbl_gpu(tibble::tibble(a = 1, c = 2))

  expect_error(
    dplyr::union(gx, gy),
    "Cols in `y` but not `x`: `c`", fixed = TRUE
  )
  expect_error(
    dplyr::union(gx, gy),
    "Cols in `x` but not `y`: `b`", fixed = TRUE
  )
})

test_that("incompatible column types error, naming the column and both types", {
  skip_if_no_gpu()
  gx <- tbl_gpu(tibble::tibble(a = 1L))
  gy <- tbl_gpu(tibble::tibble(a = "1"))

  expect_error(
    dplyr::union(gx, gy),
    "Incompatible types for column `a`: integer vs character",
    fixed = TRUE
  )
})

test_that("numeric type promotion: logical < integer < double", {
  skip_if_no_gpu()
  gx <- tbl_gpu(tibble::tibble(a = TRUE, b = 1L))
  gy <- tbl_gpu(tibble::tibble(a = 1L, b = 1.5))

  result <- dplyr::union(gx, gy) |> collect()
  expect_type(result$a, "integer")
  expect_type(result$b, "double")
})

test_that("Date vs. POSIXct promotes to POSIXct natively (Phase 11 L3, no fallback)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  compare_set_op(
    tibble::tibble(a = as.Date("2020-01-01")), tibble::tibble(a = as.POSIXct("2020-01-02", tz = "UTC")),
    dplyr::union
  )
})

test_that("NA rows count as matching for intersect()/setdiff()", {
  skip_if_no_gpu()
  df1 <- tibble::tibble(a = c(1, NA, 3))
  df2 <- tibble::tibble(a = c(NA, 3))

  compare_set_op(df1, df2, dplyr::intersect, arrange_by = "a")
  compare_set_op(df1, df2, dplyr::setdiff)
})

test_that("0-row inputs work for every set op", {
  skip_if_no_gpu()
  df0 <- tibble::tibble(a = integer(), b = character())
  df1 <- tibble::tibble(a = 1L, b = "x")

  compare_set_op(df0, df1, dplyr::union)
  compare_set_op(df1, df0, dplyr::union)
  compare_set_op(df0, df0, dplyr::union)
  compare_set_op(df0, df1, dplyr::union_all)
  compare_set_op(df0, df1, dplyr::intersect)
  compare_set_op(df0, df1, dplyr::setdiff)
  compare_set_op(df1, df0, dplyr::setdiff)
  compare_set_op(df0, df1, dplyr::symdiff)

  expect_true(dplyr::setequal(tbl_gpu(df0), tbl_gpu(df0)))
  expect_false(dplyr::setequal(tbl_gpu(df0), tbl_gpu(df1)))
})

test_that("factor columns with identical levels are GPU-native (no fallback)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")

  df1 <- tibble::tibble(a = factor(c("a", "b"), levels = c("a", "b", "c")))
  df2 <- tibble::tibble(a = factor(c("b", "c"), levels = c("a", "b", "c")))
  compare_set_ops(df1, df2)
  expect_no_error(dplyr::setequal(tbl_gpu(df1), tbl_gpu(df2)))
})

test_that("factor columns with different levels are GPU-native as of Phase 11 L2 (level union)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  compare_set_op(
    tibble::tibble(a = factor(c("a", "b"))), tibble::tibble(a = factor(c("b", "c"))), dplyr::union
  )
})

test_that("factor vs. character columns are GPU-native as of Phase 11 L2 (decode to character)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  compare_set_op(tibble::tibble(a = factor(c("a", "b"))), tibble::tibble(a = c("b", "c")), dplyr::union)
})

test_that("factor vs. numeric columns is a genuine incompatible-type error", {
  skip_if_no_gpu()
  x <- tibble::tibble(a = factor(c("a", "b")))
  y <- tibble::tibble(a = 1:2)

  # dplyr labels the factor `factor<hash>` (vctrs::vec_ptype_full())
  oracle_err <- error_of(dplyr::union(x, y))
  gpu_err <- error_of(dplyr::union(tbl_gpu(x), tbl_gpu(y)))
  expect_match(conditionMessage(gpu_err), "Incompatible types for column `a`: factor<", fixed = TRUE)
  expect_identical(conditionMessage(gpu_err), conditionMessage(oracle_err))
})

test_that("set ops are GPU-native and never trigger a fallback notification (happy path)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  x_df <- tibble::tibble(a = 1:3, b = c("x", "y", "z"))
  y_df <- tibble::tibble(a = c(2L, 4L), b = c("y", "w"))
  compare_set_ops(x_df, y_df)

  gx <- tbl_gpu(x_df)
  gy <- tbl_gpu(y_df)
  expect_no_error(dplyr::setequal(gx, gy))
  # a plain data.frame `y` is uploaded
  expect_no_error(dplyr::union(gx, y_df))
  # one lazy input
  expect_no_error(dplyr::union(as_lazy(gx), gy) |> collect())
})
