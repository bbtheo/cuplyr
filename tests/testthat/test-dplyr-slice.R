# slice() and its variants against dplyr: ungrouped, group_by() and by=/.by=.
# test-dplyr-slice-sample.R has slice_sample().
#
# Row order of a grouped slice, for every variant:
# - group_by(): ascending group keys, the NA key last;
# - by=/.by=: the groups' first appearance in the input. That is neither the key
#   order nor the input order of the rows kept (the by= cases below tell the
#   three apart).
# Within a group the rows keep their input order; slice_min()/slice_max() use
# the order_by order, NA last in both directions.

oracle_slice_df <- function() {
  tibble::tibble(x = c(10, 20, 30, 40, 50))
}

oracle_slice_rank_df <- function() {
  tibble::tibble(
    x = c(1, 2, 2, 3, NA, NA, 1),
    id = 1:7
  )
}

oracle_slice_grouped_df <- function() {
  # interleaved, unsorted groups with an NA key, so a wrong group order shows
  tibble::tibble(
    g = c(3, 1, NA, 2, 1, 3, NA, 2),
    x = c(10, 20, 30, 40, 50, 60, 70, 80)
  )
}

oracle_slice_rank_grouped_df <- function() {
  tibble::tibble(
    g = c(1, 1, 1, 1, 2, 2, 2),
    x = c(5, 3, 3, 1, 2, 2, 9),
    id = 1:7
  )
}

# --- ungrouped --------------------------------------------------------------------

test_dplyr_cases(oracle_slice_df(),
  "slice(1:3) keeps the first three rows in order" = function(d) dplyr::slice(d, 1:3),
  "slice(c(3,1,1)) allows duplicates and reordering" = function(d) dplyr::slice(d, c(3, 1, 1)),
  "slice(-(1:2)) drops the first two rows, keeps the rest in order" =
    function(d) dplyr::slice(d, -(1:2)),
  "slice(0) returns an empty table" = function(d) dplyr::slice(d, 0),
  "slice() silently drops out-of-range positive indices" = function(d) dplyr::slice(d, c(1, 100)),
  "slice() drops NA indices" = function(d) dplyr::slice(d, c(1, NA, 2)),
  "slice() with no dots returns 0 rows, matching dplyr" = function(d) dplyr::slice(d),
  "slice() with negative indices beyond nrow drops everything" =
    function(d) dplyr::slice(d, -(1:10)),
  "slice() composes correctly with a preceding mutate (lazy barrier)" =
    function(d) dplyr::mutate(d, y = x * 2) |> dplyr::slice(c(2, 1)),
  "a filter() after slice() only sees the sliced rows (barrier correctness)" =
    function(d) dplyr::slice_head(d, n = 3) |> dplyr::filter(x > 15),

  "slice_head() default (no n/prop) keeps 1 row" = function(d) dplyr::slice_head(d),
  "slice_head(n=2) keeps the first two rows" = function(d) dplyr::slice_head(d, n = 2),
  "slice_head(prop=) floors the row count" = function(d) dplyr::slice_head(d, prop = 0.41),
  "slice_head(n=) larger than nrow clamps to all rows" = function(d) dplyr::slice_head(d, n = 100),
  "slice_head(n=negative) keeps nrow - abs(n) rows from the front" =
    function(d) dplyr::slice_head(d, n = -2),
  "slice_head(n=very negative) clamps to 0 rows" = function(d) dplyr::slice_head(d, n = -100),
  "slice_head(n=0) returns 0 rows" = function(d) dplyr::slice_head(d, n = 0),
  "slice_tail(n=2) keeps the last two rows" = function(d) dplyr::slice_tail(d, n = 2),
  "slice_tail(n=negative) keeps nrow - abs(n) rows from the back" =
    function(d) dplyr::slice_tail(d, n = -2)
)

test_dplyr_cases(oracle_slice_df()[0, ],
  "slice() on a 0-row table returns 0 rows" = function(d) dplyr::slice(d, 1:3),
  "slice_head() on a 0-row table returns 0 rows" = function(d) dplyr::slice_head(d, n = 2),
  "slice_tail() on a 0-row table returns 0 rows" = function(d) dplyr::slice_tail(d, n = 2)
)

test_that("slice() errors when mixing positive and negative indices", {
  skip_if_no_gpu()
  expect_error(collect(dplyr::slice(tbl_gpu(oracle_slice_df()), c(1, -2))))
})

test_that("slice() errors on fractional indices", {
  skip_if_no_gpu()
  expect_error(collect(dplyr::slice(tbl_gpu(oracle_slice_df()), 1.5)))
})

test_that("head()/tail() base generics match slice_head()/slice_tail()", {
  skip_if_no_gpu()
  df <- oracle_slice_df()
  gt <- tbl_gpu(df)

  expect_equal(tibble::as_tibble(collect(head(gt))), head(df))
  expect_equal(tibble::as_tibble(collect(head(gt, 2))), head(df, 2))
  expect_equal(tibble::as_tibble(collect(tail(gt, 2))), tail(df, 2))
  expect_equal(tibble::as_tibble(collect(head(gt, -2))), head(df, -2))
  expect_equal(tibble::as_tibble(collect(tail(gt, -2))), tail(df, -2))
})

test_dplyr_cases(oracle_slice_rank_df(),
  "slice_min() default (with_ties=TRUE) can return more than n rows on a tie" =
    function(d) dplyr::slice_min(d, x, n = 2),
  "slice_min(with_ties=FALSE) returns exactly n rows, tie-broken by position" =
    function(d) dplyr::slice_min(d, x, n = 2, with_ties = FALSE),
  "slice_min(na_rm=TRUE) excludes NA order_by rows" =
    function(d) dplyr::slice_min(d, x, n = 2, na_rm = TRUE),
  "slice_min(na_rm=FALSE) includes NA rows once n exceeds the non-NA count" =
    function(d) dplyr::slice_min(d, x, n = 6, na_rm = FALSE),
  "slice_min(prop=) floors the row count like slice_head()" =
    function(d) dplyr::slice_min(d, x, prop = 0.3),
  "slice_min(n=negative) is accepted, same clamp rule as slice_head()" =
    function(d) dplyr::slice_min(d, x, n = -1),
  "slice_max() with na_rm=FALSE never includes NA before the non-NA rows are exhausted" =
    function(d) dplyr::slice_max(d, x, n = 2, na_rm = FALSE),
  "slice_max(prop=) matches dplyr" = function(d) dplyr::slice_max(d, x, prop = 0.3),
  "slice_min() result order follows order_by, not original row order" =
    function(d) dplyr::slice_min(d, x, n = 3)
)

test_dplyr_cases(tibble::tibble(x = c(1, 2, 3), y = c(3, 2, 1)),
  "slice_min() with a computed order_by does not add it to the output" =
    function(d) dplyr::slice_min(d, x + y, n = 1)
)

test_dplyr_cases(oracle_slice_rank_df()[0, ],
  "slice_min() on a 0-row table returns 0 rows" = function(d) dplyr::slice_min(d, x, n = 2),
  "slice_max() on a 0-row table returns 0 rows" = function(d) dplyr::slice_max(d, x, n = 2)
)

# --- group_by() -------------------------------------------------------------------

test_dplyr_cases(oracle_slice_grouped_df(),
  "grouped slice_head(n=1) reorders into ascending group-key order, NA-key group last" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_head(n = 1),
  "grouped slice_head(n=2) preserves each group's own original row order" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_head(n = 2),
  "grouped slice_tail(n=1) matches dplyr" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_tail(n = 1)
)

test_dplyr_cases(tibble::tibble(g = c(1, 1, 1, 2, 2), x = 1:5),
  "grouped slice_head(n=negative) drops the last abs(n) rows PER GROUP" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_head(n = -1),
  "grouped slice_tail(n=negative) drops the first abs(n) rows PER GROUP" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_tail(n = -1),
  "grouped slice_head(prop=) floors PER-GROUP row count" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_head(prop = 0.5),
  "grouped slice_head(n=) larger than a group's size clamps to that group's own size" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_head(n = 10)
)

test_dplyr_cases(tibble::tibble(g = c(2, 2, 1, 1, 1), x = 1:5),
  "grouped slice(1:2) is per-group positional and still reorders into group-key order" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice(1:2),
  "grouped slice(-1) drops the first row of each group" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice(-1)
)

test_dplyr_cases(oracle_slice_rank_grouped_df(),
  "grouped slice_min(with_ties=TRUE) orders within-group by x ascending, ties by original position" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_min(x, n = 2, with_ties = TRUE),
  "grouped slice_max(with_ties=TRUE) orders within-group by x descending, ties by original position" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_max(x, n = 2, with_ties = TRUE),
  "grouped slice_min(with_ties=FALSE) returns exactly n rows per group, tie-broken by position" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_min(x, n = 2, with_ties = FALSE),
  "grouped slice_min(n=negative) applies the same per-group clamp rule as slice_head()" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_min(x, n = -1),
  "grouped slice_min(prop=) floors PER-GROUP row count" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_min(x, prop = 0.5)
)

test_dplyr_cases(tibble::tibble(g = c(1, 1, 1, 1, 1), x = c(3, NA, 1, NA, 2)),
  "grouped slice_min(na_rm=FALSE, with_ties=TRUE) includes every NA row once n reaches the non-NA count" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_min(x, n = 4, with_ties = TRUE),
  "grouped slice_min(na_rm=FALSE, with_ties=FALSE) keeps exactly n rows, only the first-position NA" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_min(x, n = 4, with_ties = FALSE),
  "grouped slice_min(na_rm=TRUE) excludes NA order_by rows" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_min(x, n = 4, na_rm = TRUE),
  "grouped slice_max(na_rm=FALSE) never includes NA before the non-NA rows are exhausted" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_max(x, n = 4, with_ties = TRUE)
)

test_dplyr_cases(tibble::tibble(g = c(1, 1, 2, 2), x = c(1, 2, 3, 4), y = c(4, 3, 2, 1)),
  "grouped slice_min() with a computed order_by does not add it to the output" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_min(x + y, n = 1)
)

test_dplyr_cases(oracle_slice_rank_grouped_df()[0, ],
  "grouped slice_min() on a 0-row table returns 0 rows" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_min(x, n = 2),
  "grouped slice_max() on a 0-row table returns 0 rows" =
    function(d) dplyr::group_by(d, g) |> dplyr::slice_max(x, n = 2)
)

# --- by= and .by= -----------------------------------------------------------------

test_dplyr_cases(oracle_slice_grouped_df(),
  "by= slice_head(n=1) orders by group FIRST-APPEARANCE position, not ascending group-key" =
    function(d) dplyr::slice_head(d, n = 1, by = g)
)

test_dplyr_cases(tibble::tibble(g = c(2, 2, 1, 1, 1), x = 1:5),
  ".by= slice(1:2) orders by group first-appearance position" =
    function(d) dplyr::slice(d, 1:2, .by = g)
)

test_dplyr_cases(tibble::tibble(g = c(3, 1, 2, 1, 3, 2), x = 1:6),
  # the rows kept are 4 (g = 1), 5 (g = 3) and 6 (g = 2); the groups first
  # appear as 3, 1, 2
  "by= slice_tail(n=1) orders by group first-appearance, not the surviving row's own physical position" =
    function(d) dplyr::slice_tail(d, n = 1, by = g)
)

test_dplyr_cases(tibble::tibble(g = c(2, 1, 2, 1), x = c(100, 5, 1, 50)),
  # g = 2 comes first by its first row (1), though its minimum is in row 3,
  # after g = 1's in row 2
  "by= slice_min() orders by group first-appearance, not the surviving (min) row's own position" =
    function(d) dplyr::slice_min(d, x, n = 1, by = g),
  "by= slice_max() also uses group first-appearance order" =
    function(d) dplyr::slice_max(d, x, n = 1, by = g)
)

test_that("by= slice_head()/slice_min() results are always ungrouped", {
  skip_if_no_gpu()
  gt <- tbl_gpu(oracle_slice_grouped_df())
  expect_identical(dplyr::slice_head(gt, n = 1, by = g)$groups, character())
  expect_identical(dplyr::slice_min(gt, x, n = 1, by = g)$groups, character())
})

# --- which calls run on the CPU ---------------------------------------------------

test_that("slice() family never triggers a fallback notification, ungrouped, grouped or with by=/.by=", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2, 2), x = c(10, 20, 30, 40))
  native <- list(
    function(d) dplyr::slice(d, 1:2),
    function(d) dplyr::slice_head(d, n = 2),
    function(d) dplyr::slice_tail(d, n = 2),
    function(d) dplyr::slice_min(d, x, n = 1),
    function(d) dplyr::slice_max(d, x, n = 1),
    function(d) dplyr::group_by(d, g) |> dplyr::slice(1),
    function(d) dplyr::group_by(d, g) |> dplyr::slice_head(n = 1),
    function(d) dplyr::group_by(d, g) |> dplyr::slice_tail(n = 1),
    function(d) dplyr::group_by(d, g) |> dplyr::slice_min(x, n = 1),
    function(d) dplyr::group_by(d, g) |> dplyr::slice_max(x, n = 1),
    function(d) dplyr::slice(d, 1, .by = g),
    function(d) dplyr::slice_head(d, n = 1, by = g),
    function(d) dplyr::slice_min(d, x, n = 1, by = g)
  )
  for (pipeline in native) expect_dplyr_native(df, pipeline)
})

# The grouped plan tests membership of each row number, so it can't repeat or
# reorder a group's rows.
test_that("grouped slice() with a duplicated/reordered index vector falls back to CPU and notifies", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 1, 2, 2), x = 1:5)
  warning <- "slice.*fell back to CPU evaluation"
  expect_dplyr_fallback(df, function(d) dplyr::group_by(d, g) |> dplyr::slice(c(2, 1)), warning)
  expect_dplyr_fallback(df, function(d) dplyr::slice(d, c(2, 1), .by = g), warning)
})

test_that("slice() indices referencing a column or n() fall back to CPU and still match dplyr", {
  skip_if_no_gpu()
  warning <- "slice.*fell back to CPU evaluation"
  expect_dplyr_fallback(oracle_slice_df(), function(d) dplyr::slice(d, which(x > 20)), warning)
  expect_dplyr_fallback(oracle_slice_df(), function(d) dplyr::slice(d, 1:(dplyr::n() - 1)), warning)
})

test_that("slice_min() with an order_by expression the IR can't parse falls back", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2, 2), x = c(3, 1, 2, 5), s = c("c", "a", "b", "d"))
  warning <- "slice_min.*fell back to CPU evaluation"
  expect_dplyr_fallback(df, function(d) dplyr::slice_min(d, sprintf("%s", s), n = 1), warning)
  expect_dplyr_fallback(
    df, function(d) dplyr::group_by(d, g) |> dplyr::slice_min(sprintf("%s", s), n = 1), warning
  )
})

test_dplyr_cases(tibble::tibble(x = c(3, 1, 2), s = c("c", "a", "b")), .native = TRUE,
  "slice_min() with a NATIVE string order_by expression (toupper()) works and never falls back" =
    function(d) dplyr::slice_min(d, toupper(s), n = 1)
)
