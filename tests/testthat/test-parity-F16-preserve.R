# filter(.preserve = TRUE) and filter_out(.preserve = TRUE).
#
# On a group_by() table, `.preserve = TRUE` keeps the input's full group-keys
# table (emptied groups get `.rows = integer()`), the way dplyr's grouped_df
# does; `$fixed_keys` carries them. `.preserve = FALSE` (the default,
# including the no-op `filter(TRUE)` and zero-dot `filter()`) recomputes the
# groups from the rows, dropping empty ones.

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

f16p_df <- function() {
  tibble::tibble(
    g = c(1, 2, 2, 3, NA, 3),
    h = c("a", "a", "b", "b", "a", "b"),
    x = c(1, NA, 3, 4, 5, 6)
  )
}

my_gt3 <- function(v) v > 3

# ---------------------------------------------------------------------------
# .preserve = TRUE keeps emptied groups
# ---------------------------------------------------------------------------

test_that("filter(.preserve = TRUE) keeps emptied groups (single key, NA key)", {
  skip_if_no_gpu()
  df <- f16p_df()
  oracle_grouping(df, function(d) filter(group_by(d, g), x > 3, .preserve = TRUE))
  oracle_grouping(df, function(d) filter(group_by(d, g), x > 100, .preserve = TRUE))
  oracle_grouping(df, function(d) filter(group_by(d, h), x < 4, .preserve = TRUE))
})

test_that("filter_out(.preserve = TRUE) keeps emptied groups", {
  skip_if_no_gpu()
  df <- f16p_df()
  oracle_grouping(df, function(d) dplyr::filter_out(group_by(d, g), x > 3, .preserve = TRUE))
  oracle_grouping(df, function(d) dplyr::filter_out(group_by(d, g), g == 2, .preserve = TRUE))
  oracle_grouping(df, function(d) dplyr::filter_out(group_by(d, h), h == "a", .preserve = TRUE))
})

test_that(".preserve = TRUE with multiple keys", {
  skip_if_no_gpu()
  df <- f16p_df()
  oracle_grouping(df, function(d) filter(group_by(d, g, h), x > 3, .preserve = TRUE))
  oracle_grouping(df, function(d) dplyr::filter_out(group_by(d, g, h), x > 3, .preserve = TRUE))
})

test_that(".preserve = TRUE on the window-predicate path", {
  skip_if_no_gpu()
  df <- f16p_df()
  oracle_grouping(df, function(d) {
    filter(group_by(d, g), x > mean(x, na.rm = TRUE), .preserve = TRUE)
  })
  oracle_grouping(df, function(d) {
    dplyr::filter_out(group_by(d, g), dplyr::n() > 1, .preserve = TRUE)
  })
})

test_that(".preserve = TRUE on the CPU-fallback path", {
  skip_if_no_gpu()
  df <- f16p_df()
  oracle_grouping(df, function(d) filter(group_by(d, g), my_gt3(x), .preserve = TRUE))
  oracle_grouping(df, function(d) dplyr::filter_out(group_by(d, g), my_gt3(x), .preserve = TRUE))
})

test_that(".preserve = TRUE with constant and empty conditions", {
  skip_if_no_gpu()
  df <- f16p_df()
  oracle_grouping(df, function(d) filter(group_by(d, g), FALSE, .preserve = TRUE))
  oracle_grouping(df, function(d) filter(group_by(d, g), NA, .preserve = TRUE))
  oracle_grouping(df, function(d) filter(group_by(d, g), TRUE, .preserve = TRUE))
  oracle_grouping(df, function(d) dplyr::filter_out(group_by(d, g), TRUE, .preserve = TRUE))
  oracle_grouping(df, function(d) dplyr::filter_out(group_by(d, g), FALSE, .preserve = TRUE))
  oracle_grouping(df, function(d) dplyr::filter_out(group_by(d, g), .preserve = TRUE))
})

test_that("filter(FALSE) and filter_out(TRUE) keep or drop every group of mtcars", {
  skip_if_no_gpu()
  oracle_grouping(mtcars, function(d) filter(group_by(d, cyl), FALSE, .preserve = TRUE))
  oracle_grouping(mtcars, function(d) dplyr::filter_out(group_by(d, cyl), TRUE, .preserve = TRUE))
  oracle_grouping(mtcars, function(d) filter(group_by(d, cyl), FALSE, .preserve = FALSE))
  oracle_grouping(mtcars, function(d) dplyr::filter_out(group_by(d, cyl), TRUE, .preserve = FALSE))
})

# ---------------------------------------------------------------------------
# What carries the preserved keys on, and what drops them
# ---------------------------------------------------------------------------

test_that("preserved keys survive column verbs and chained .preserve = TRUE filters", {
  skip_if_no_gpu()
  df <- f16p_df()
  pf <- function(d) filter(group_by(d, g), x > 3, .preserve = TRUE)
  oracle_grouping(df, function(d) mutate(pf(d), z = x * 2))
  oracle_grouping(df, function(d) select(pf(d), g, x))
  oracle_grouping(df, function(d) filter(pf(d), x > 4, .preserve = TRUE))
  oracle_grouping(df, function(d) dplyr::filter_out(pf(d), x > 5, .preserve = TRUE))
  # keys fixed by slice(.preserve = TRUE) are kept by a preserving filter
  oracle_grouping(df, function(d) {
    filter(slice(group_by(d, g), 0, .preserve = TRUE), TRUE, .preserve = TRUE)
  })
})

test_that(".preserve = FALSE drops empty groups, also after an earlier .preserve = TRUE", {
  skip_if_no_gpu()
  df <- f16p_df()
  pf <- function(d) filter(group_by(d, g), x > 3, .preserve = TRUE)
  oracle_grouping(df, function(d) filter(group_by(d, g), x > 3))
  oracle_grouping(df, function(d) dplyr::filter_out(group_by(d, g), x > 3))
  oracle_grouping(df, function(d) filter(pf(d), x > 0))
  oracle_grouping(df, function(d) dplyr::filter_out(pf(d), x > 100))
  # the no-op forms still recompute the groups
  oracle_grouping(df, function(d) filter(pf(d), TRUE))
  oracle_grouping(df, function(d) filter(pf(d)))
  oracle_grouping(df, function(d) dplyr::filter_out(pf(d), FALSE))
  oracle_grouping(df, function(d) filter(slice(group_by(d, g), 1, .preserve = TRUE), TRUE))
})

test_that("summarise() after filter(.preserve = TRUE) returns the empty groups", {
  skip_if_no_gpu()
  df <- f16p_df()
  expect_dplyr_both(df, function(d) {
    summarise(filter(group_by(d, g), x > 3, .preserve = TRUE), n = dplyr::n(), s = sum(x))
  }, arrange_by = "g")
  expect_dplyr_both(df, function(d) {
    summarise(dplyr::filter_out(group_by(d, g), x > 2, .preserve = TRUE), n = dplyr::n())
  }, arrange_by = "g")
})

test_that(".preserve = TRUE is a plain filter on ungrouped input", {
  skip_if_no_gpu()
  df <- f16p_df()
  expect_dplyr_both(df, function(d) filter(d, x > 3, .preserve = TRUE))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, x > 3, .preserve = TRUE))
})

test_that(".drop = FALSE factor groups keep their unobserved levels either way", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    e = 1,
    f = factor(c(1, 1, 2, 2), levels = 1:3),
    g = c(1, 1, 2, 2),
    x = c(1, 2, 1, 4)
  )
  gd <- function(d) group_by(d, e, f, g, .drop = FALSE)
  oracle_grouping(df, function(d) filter(gd(d), f == 1))
  oracle_grouping(df, function(d) dplyr::filter_out(gd(d), f == 1))
  oracle_grouping(df, function(d) dplyr::filter_out(gd(d), f == 1, .preserve = TRUE))
  expect_dplyr_both(df, function(d) dplyr::ungroup(dplyr::count(dplyr::filter_out(gd(d), f == 1))))
})
