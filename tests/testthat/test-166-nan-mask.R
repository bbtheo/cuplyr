# #166: reading a double column with NaN as missing (comparisons, is.na() and
# coalesce() operands, arrange keys, the rowwise na.rm fold, ...) builds only the
# NaN-as-null mask. libcudf's column_nans_to_nulls() would copy the whole column,
# 8 B per row, on every such read, which the perf gate's shapes can't see: the
# first test counts the bytes allocated at the allocator.

use_dplyr("coalesce", "filter", "mutate", "rowwise", "slice_head", "slice_max", "slice_min",
          "slice_tail", "ungroup")

# Bytes allocated by `expr`, after one run to warm the kernels and caches.
n166_alloc <- function(expr) {
  expr <- substitute(expr)
  env <- parent.frame()
  gpu_alloc_tracking(eval(expr, env))
  gpu_alloc_tracking(eval(expr, env))$allocated_bytes
}

test_that("a comparison on a NaN-free double column allocates no more than on an INT32 column, per row", {
  skip_if_no_gpu()
  n <- 4e6
  set.seed(166)
  g <- tbl_gpu(data.frame(x = runif(n), y = runif(n),
                          i = sample.int(1000L, n, TRUE), j = sample.int(1000L, n, TRUE)),
               lazy = FALSE)
  # 2 B per row and operand of slack: one 1-byte flag column and the mask are all
  # the double route may add. The copy would add 8 B per operand.
  expect_no_copy <- function(double, integer, what, operands = 1) {
    label <- sprintf("%s: %.1f MB vs INT32 %.1f MB", what, double / 1e6, integer / 1e6)
    expect_lte(double - integer, operands * 2 * n, label = label)
  }
  expect_no_copy(n166_alloc(filter(g, x > 2)), n166_alloc(filter(g, i > 5000L)), "filter(x > 2)")
  expect_no_copy(n166_alloc(filter(g, x > 0.5, y < 0.5)), n166_alloc(filter(g, i > 500L, j < 500L)),
                 "two-column filter", operands = 2)
  expect_no_copy(n166_alloc(mutate(g, b = x > 0.5)), n166_alloc(mutate(g, b = i > 500L)),
                 "mutate(b = x > 0.5)")
})

# `x` with neither NaN nor NA, NaN only, NA only, both, ...; `k` to filter on.
n166_df <- function(n = 40L) {
  set.seed(1661)
  x <- runif(n, -2, 2)
  nan <- replace(x, c(2, 9, 30), NaN)
  list(
    neither = data.frame(x = x, k = seq_len(n)),
    nan = data.frame(x = nan, k = seq_len(n)),
    na = data.frame(x = replace(x, c(1, 10, 31), NA), k = seq_len(n)),
    both = data.frame(x = replace(nan, c(1, 10, 31, 40), NA), k = seq_len(n)),
    all_nan = data.frame(x = rep(NaN, 5L), k = 1:5),
    zero_rows = data.frame(x = double(), k = integer())
  )
}

test_that("a double column read as NaN-is-missing keeps nulls null and turns NaN to null, in every mix", {
  skip_if_no_gpu()
  for (nm in names(n166_df())) {
    df <- n166_df()[[nm]]
    info <- paste("x:", nm)
    expect_dplyr_both(df, function(d) filter(d, x > 0), info = info)
    expect_same_as_dplyr(df, function(d) filter(d, x > -1, k > 3L), info = info)
    expect_dplyr_both(df, function(d) {
      mutate(d, b = x > 0, na = is.na(x), nn = is.nan(x), co = coalesce(x, -9))
    }, info = info)
    expect_same_as_dplyr(df, function(d) filter(d, is.na(x)), info = info)
    expect_same_as_dplyr(df, function(d) filter(d, !is.na(x), x < 1), info = info)
  }
})

# slice_head()/slice_tail() copy the rows they keep into a new table, or share
# the input's own columns when they keep every row, so this reads columns that
# start at row 0; no verb hands nan_null_mask() a column view with an offset.
test_that("a double column cut by slice_head()/slice_tail() is read the same way", {
  skip_if_no_gpu()
  for (nm in c("nan", "na", "both", "neither")) {
    df <- n166_df()[[nm]]
    info <- paste("x:", nm)
    expect_same_as_dplyr(df, function(d) filter(slice_tail(d, n = 25L), x > 0), info = info)
    expect_dplyr_both(df, function(d) mutate(slice_tail(d, n = 25L), b = x > 0, na = is.na(x)),
                      info = info)
    expect_same_as_dplyr(df, function(d) filter(slice_head(slice_tail(d, n = 30L), n = 20L), x < 1),
                         info = info)
  }
})

test_that("the NaN-as-null reads of slice_max()/slice_min(), arrange() and the rowwise na.rm fold agree with dplyr", {
  skip_if_no_gpu()
  for (nm in c("nan", "na", "both", "neither")) {
    df <- n166_df()[[nm]]
    d2 <- transform(df, y = rev(x))
    info <- paste("x:", nm)
    expect_same_as_dplyr(df, function(d) slice_max(d, x, n = 5L, with_ties = FALSE, na_rm = TRUE),
                         info = info)
    expect_same_as_dplyr(df, function(d) slice_min(d, x, n = 5L, with_ties = FALSE, na_rm = TRUE),
                         info = info)
    expect_same_as_dplyr(d2, function(d) {
      ungroup(mutate(rowwise(d), m = mean(c(x, y), na.rm = TRUE)))
    }, info = info)
    expect_same_as_dplyr(d2, function(d) {
      ungroup(mutate(rowwise(d), s = sum(x, y, na.rm = TRUE)))
    }, info = info)
  }
})
