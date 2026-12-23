# count()/tally()/add_count()/add_tally() against dplyr, tbl_vars(), and the
# grouped n()/sum() mutate() that add_count()/add_tally() are built on.
#
# dplyr's rules under test: count(x, ...) restores all of x's grouping, while
# tally(x) drops the last level (the oracle compares group_vars()). The default
# name "n" is bumped to "nn" when it is a GROUP column for count()/tally(), but
# when it is ANY column for add_count()/add_tally().
#
# cudf's hash groupby gives its groups in another order than dplyr, so most
# checks sort both sides (`arrange_by`).

count_df <- tibble::tibble(
  g = c(1, 1, 2, 2, 3),
  s = c("a", "b", "a", "b", "a"),
  x = c(10, 20, 30, 40, 50)
)
count_ab_df <- tibble::tibble(a = c(1, 1, 2, 2), b = c(1, 2, 1, 2), g = c(1, 1, 2, 2), x = 1:4)
count_expr_df <- tibble::tibble(x = c(5, 15, 25, 35))
count_na_df <- tibble::tibble(g = c(1, NA, NA, 2, NA), x = 1:5)
count_n_col_df <- tibble::tibble(g = c(1, 1, 2), n = c(10, 20, 30))
count_ties_free_df <- tibble::tibble(g = c("a", "b", "b", "c", "c", "c"))

# =============================================================================
# count()
# =============================================================================

test_dplyr_both("count(df, x) on an ungrouped table matches dplyr",
                count_df, function(d) dplyr::count(d, g), arrange_by = "g")

test_dplyr_both("count(df, x, y) with multiple grouping columns matches dplyr",
                count_df, function(d) dplyr::count(d, g, s), arrange_by = c("g", "s"))

test_dplyr_both("count(df) with no dots on an ungrouped table matches dplyr",
                count_df, function(d) dplyr::count(d))

test_dplyr_both("count(gdf) with no dots on a grouped table matches dplyr",
                count_df, function(d) dplyr::group_by(d, g) |> dplyr::count(), arrange_by = "g")

test_dplyr_both("count() restores the ORIGINAL grouping (single group column) matches dplyr",
                count_df, function(d) dplyr::group_by(d, s) |> dplyr::count(g),
                arrange_by = c("s", "g"))

test_dplyr_both("count() restores the FULL original grouping, not drop-last, matches dplyr",
                count_ab_df, function(d) dplyr::group_by(d, a, b) |> dplyr::count(g),
                arrange_by = c("a", "b", "g"))

test_dplyr_both("count() with no dots on a multiply-grouped table restores full grouping",
                count_ab_df, function(d) dplyr::group_by(d, a, b) |> dplyr::count(),
                arrange_by = c("a", "b"))

test_dplyr_both("count(df, x, wt = w) matches dplyr",
                count_df, function(d) dplyr::count(d, g, wt = x), arrange_by = "g")

test_dplyr_both("count(wt = ) excludes NA weights (sum(wt, na.rm = TRUE)) matches dplyr",
                tibble::tibble(g = c(1, 1, 2), w = c(1, NA, 3)),
                function(d) dplyr::count(d, g, wt = w), arrange_by = "g")

test_dplyr_both("count(sort = TRUE) sorts descending by count, rows in dplyr's order",
                count_ties_free_df, function(d) dplyr::count(d, g, sort = TRUE))

# the order of the tied rows is not dplyr's contract, only that n never increases
test_that("count(sort = TRUE) with tied counts: values match dplyr, n is non-increasing", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(3, 1, 1, 2, 2, 2, 4, 4))
  pipeline <- function(d) dplyr::count(d, g, sort = TRUE)
  expect_dplyr_both(df, pipeline, arrange_by = "g")
  expect_true(all(diff(collect(pipeline(tbl_gpu(df)))$n) <= 0))
})

test_dplyr_both("count(name = ) uses the custom name matches dplyr",
                count_df, function(d) dplyr::count(d, g, name = "total"), arrange_by = "g")

test_dplyr_both("count() default name bumps to 'nn' only when 'n' collides with a GROUP column",
                tibble::tibble(n = c(1, 1, 2), x = 1:3),
                function(d) suppressMessages(dplyr::count(d, n)), arrange_by = "n")

test_dplyr_both("count() default name does NOT bump when 'n' is an ordinary (non-group) column",
                count_n_col_df, function(d) dplyr::count(d, g), arrange_by = "g")

test_dplyr_both("count() with a computed expression dot matches dplyr",
                count_expr_df, function(d) dplyr::count(d, grp = x %/% 10), arrange_by = "grp")

test_dplyr_both("count() with an unnamed computed expression dot names itself like dplyr",
                count_expr_df, function(d) dplyr::count(d, x %/% 10), arrange_by = "x%/%10")

# cudf's groupby drops null keys by default (null_policy::EXCLUDE)
test_dplyr_both("count() keeps an NA group key as its own group, matching dplyr",
                count_na_df, function(d) dplyr::count(d, g), arrange_by = "g")

# =============================================================================
# tally()
# =============================================================================

test_dplyr_both("tally() on an ungrouped table matches dplyr",
                count_df, function(d) dplyr::tally(d))

test_dplyr_both("tally() on a singly-grouped table matches dplyr and drops to ungrouped",
                count_df, function(d) dplyr::group_by(d, g) |> dplyr::tally(), arrange_by = "g")

test_dplyr_both("tally() on a multiply-grouped table drops only the LAST grouping level",
                count_ab_df, function(d) dplyr::group_by(d, a, b) |> dplyr::tally(),
                arrange_by = c("a", "b"))

test_dplyr_both("tally(wt = ) matches dplyr",
                count_df, function(d) dplyr::group_by(d, g) |> dplyr::tally(wt = x), arrange_by = "g")

test_dplyr_both("tally(sort = TRUE) matches dplyr",
                count_ties_free_df, function(d) dplyr::group_by(d, g) |> dplyr::tally(sort = TRUE))

test_dplyr_both("tally(name = ) matches dplyr",
                count_df, function(d) dplyr::group_by(d, g) |> dplyr::tally(name = "total"),
                arrange_by = "g")

test_dplyr_both("tally()'s default name does NOT bump for a non-group column named 'n'",
                count_n_col_df, function(d) dplyr::group_by(d, g) |> dplyr::tally(), arrange_by = "g")

test_dplyr_both("tally() keeps an NA group key as its own group, matching dplyr",
                count_na_df, function(d) dplyr::group_by(d, g) |> dplyr::tally(), arrange_by = "g")

# =============================================================================
# add_count(): keeps every row in its original order, so nothing is sorted
# =============================================================================

test_dplyr_both("add_count(df, x) keeps all rows/columns, in order, and matches dplyr",
                count_df, function(d) dplyr::add_count(d, g))

test_dplyr_both("add_count() with wt = matches dplyr",
                count_df, function(d) dplyr::add_count(d, g, wt = x))

test_dplyr_both("add_count(wt = ) with NA in the weight column excludes NA, matching dplyr",
                tibble::tibble(g = c(1, 1, 2, 2), w = c(1, NA, 3, 4)),
                function(d) dplyr::add_count(d, g, wt = w))

test_dplyr_both("add_count() restores the ORIGINAL grouping (not the temporary .add'd dots)",
                count_df, function(d) dplyr::group_by(d, s) |> dplyr::add_count(g))

test_dplyr_both("add_count() name collision bumps to 'nn' for ANY existing column named 'n'",
                count_n_col_df, function(d) suppressMessages(dplyr::add_count(d, g)))

test_dplyr_both("add_count() with a computed expression dot matches dplyr",
                count_expr_df, function(d) dplyr::add_count(d, grp = x %/% 10))

test_dplyr_both("add_count() on an ungrouped table with no dots broadcasts total row count",
                count_df, function(d) dplyr::add_count(d))

test_that("add_count(.drop = ) errors like the deprecated dplyr argument", {
  skip_if_no_gpu()
  expect_error(dplyr::add_count(tbl_gpu(count_df), g, .drop = TRUE), "deprecated")
})

test_dplyr_both("add_count() counts NA keys together",
                count_na_df, function(d) dplyr::add_count(d, g))

test_dplyr_both("add_count() with multiple grouping columns incl. NA matches dplyr",
                tibble::tibble(a = c(1, 1, NA, NA, 2), b = c("x", "x", "y", "y", "x"), v = 1:5),
                function(d) dplyr::add_count(d, a, b))

# =============================================================================
# add_tally(): a plain dplyr function without a tbl_gpu method. It works through
# tbl_vars.tbl_gpu() and mutate()'s grouped aggregates.
# =============================================================================

test_dplyr_both("dplyr::add_tally() works transparently on a grouped tbl_gpu and keeps its grouping",
                count_df, function(d) dplyr::group_by(d, g) |> dplyr::add_tally())

test_dplyr_both("dplyr::add_tally() works transparently on an ungrouped tbl_gpu",
                count_df, function(d) dplyr::add_tally(d))

test_dplyr_both("dplyr::add_tally() matches NA keys together",
                count_na_df, function(d) dplyr::group_by(d, g) |> dplyr::add_tally())

test_dplyr_both("dplyr::add_tally(wt = ) works transparently",
                count_df, function(d) dplyr::group_by(d, g) |> dplyr::add_tally(wt = x))

test_that("tbl_vars() and tbl_nongroup_vars() match dplyr, ungrouped and grouped", {
  skip_if_no_gpu()
  gt <- tbl_gpu(count_df)
  expect_equal(dplyr::tbl_vars(gt), dplyr::tbl_vars(count_df))
  expect_equal(as.character(dplyr::tbl_vars(gt)), names(count_df))

  gt <- dplyr::group_by(gt, g)
  gdf <- dplyr::group_by(count_df, g)
  expect_equal(dplyr::tbl_vars(gt), dplyr::tbl_vars(gdf))
  expect_equal(dplyr::tbl_nongroup_vars(gt), dplyr::tbl_nongroup_vars(gdf))
})

# =============================================================================
# mutate() with a grouped aggregate
# =============================================================================

test_dplyr_both("mutate(gdf, name = n()) broadcasts the per-group count, matching dplyr",
                count_df, function(d) dplyr::group_by(d, g) |> dplyr::mutate(cnt = dplyr::n()))

test_dplyr_both("mutate(gdf, name = sum(x)) broadcasts the per-group sum, matching dplyr",
                count_df, function(d) dplyr::group_by(d, g) |> dplyr::mutate(total = sum(x)))

test_dplyr_both("mutate(df, name = n()) on an ungrouped table broadcasts the total row count",
                count_df, function(d) dplyr::mutate(d, cnt = dplyr::n()))

test_dplyr_both("mutate(gdf, x = sum(x)) replacing an existing column matches dplyr",
                count_df, function(d) dplyr::group_by(d, g) |> dplyr::mutate(x = sum(x)))

test_that("mutate() combining an aggregate with another op matches dplyr", {
  skip_if_no_gpu()
  expect_dplyr_both(count_df, function(d) d |> dplyr::group_by(g) |> dplyr::mutate(y = dplyr::n() + 1))
  expect_dplyr_both(count_df, function(d) d |> dplyr::group_by(g) |> dplyr::mutate(y = mean(x)))
})
