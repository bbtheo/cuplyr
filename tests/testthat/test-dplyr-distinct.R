# distinct() against dplyr, eager and lazy: keys, .keep_all, computed keys,
# groups, NA/NaN and factor keys.

oracle_distinct_df <- function() {
  tibble::tibble(
    x = c(1, 2, 1, 3, 2, 1),
    y = c("a", "b", "a", "c", "b", "a"),
    z = c(10, 20, 30, 40, 50, 60)
  )
}

test_dplyr_cases(oracle_distinct_df(),
  "distinct() with no args uses all columns as key and preserves row order" =
    function(d) dplyr::distinct(d),
  "distinct() with no args + .keep_all is a no-op (already equivalent)" =
    function(d) dplyr::distinct(d, .keep_all = TRUE),
  "distinct(x, y) keeps only key columns, first occurrence, row order preserved" =
    function(d) dplyr::distinct(d, x, y),
  "distinct(y, x) returns columns in the order given (y, x), not schema order" =
    function(d) dplyr::distinct(d, y, x),
  "distinct(x) on a single column" = function(d) dplyr::distinct(d, x),
  "distinct(x, x) duplicate dot names collapse to one key column" =
    function(d) dplyr::distinct(d, x, x),
  "distinct(x, .keep_all = TRUE) keeps all columns, first row per key" =
    function(d) dplyr::distinct(d, x, .keep_all = TRUE),

  # computed keys
  "distinct() on a computed expression matches dplyr" = function(d) dplyr::distinct(d, w = x + 1),
  "distinct() on a computed expression + .keep_all appends the new column" =
    function(d) dplyr::distinct(d, w = x + 1, .keep_all = TRUE),
  "distinct() on an expression that replaces an existing column in-place" =
    function(d) dplyr::distinct(d, x = y, .keep_all = TRUE),
  "distinct() unnamed computed expression uses deparsed text as column name" =
    function(d) dplyr::distinct(d, x + 1),

  # group columns are always in the key and in the result
  "distinct() on a grouped table prepends a missing group column" =
    function(d) d |> dplyr::group_by(y) |> dplyr::distinct(x),
  "distinct() on a grouped table keeps the given position when the group column is named" =
    function(d) d |> dplyr::group_by(y) |> dplyr::distinct(x, y),
  "distinct() on a grouped table with .keep_all preserves group_vars" =
    function(d) d |> dplyr::group_by(y) |> dplyr::distinct(x, .keep_all = TRUE),
  "distinct() on a grouped table with no dots dedups per-group and keeps groups" =
    function(d) d |> dplyr::group_by(y) |> dplyr::distinct(),
  "distinct() with a computed key on a grouped table still prepends the group" =
    function(d) d |> dplyr::group_by(x) |> dplyr::distinct(w = x + 1)
)

test_that("distinct() does not warn for an unnamed computed expression", {
  skip_if_no_gpu()
  expect_no_warning(tbl_gpu(oracle_distinct_df()) |> dplyr::distinct(x + 1))
})

test_that("distinct() never triggers cuplyr_fallback_notify()", {
  skip_if_no_gpu()
  native <- list(
    function(d) dplyr::distinct(d),
    function(d) dplyr::distinct(d, x, y),
    function(d) dplyr::distinct(d, x, .keep_all = TRUE),
    function(d) dplyr::distinct(d, w = x + 1),
    function(d) dplyr::group_by(d, y) |> dplyr::distinct(x)
  )
  for (pipeline in native) expect_dplyr_native(oracle_distinct_df(), pipeline)
})

# --- NA and NaN keys are one value each -------------------------------------------

test_dplyr_cases(tibble::tibble(x = c(NA_real_, NA_real_, 1, 2), y = c(1, 2, 3, 4)),
  "distinct() collapses duplicate NA key rows to one" = function(d) dplyr::distinct(d, x)
)

test_dplyr_cases(tibble::tibble(x = c(0, 0, 1, 2)),
  "distinct() collapses duplicate computed NaN key rows to one" =
    function(d) dplyr::distinct(d, w = x / x - 1)
)

# --- other inputs -----------------------------------------------------------------

test_dplyr_cases(oracle_distinct_df()[0, ],
  "distinct() on a 0-row table returns 0 rows with the right schema" =
    function(d) dplyr::distinct(d, x, y)
)

test_dplyr_cases(tibble::tibble(x = rep(1, 5), y = rep("a", 5)),
  "distinct() collapses an all-duplicate table to a single row" = function(d) dplyr::distinct(d)
)

test_dplyr_cases(
  tibble::tibble(s = c("apple", "banana", "apple", "cherry", "banana"), v = 1:5),
  "distinct() on string keys matches dplyr" = function(d) dplyr::distinct(d, s)
)

test_dplyr_cases(
  tibble::tibble(
    g = factor(c("a", "b", "a", "c", "b", "a"), levels = c("a", "b", "c")),
    v = c(10, 20, 30, 40, 50, 60)
  ),
  "distinct() on a factor key column matches dplyr and preserves levels" =
    function(d) dplyr::distinct(d, g),
  "distinct(.keep_all = TRUE) keeps a non-key factor column with its levels" =
    function(d) dplyr::distinct(d, v = v %% 2, .keep_all = TRUE),
  "distinct() on a grouped table with a factor group column preserves levels" =
    function(d) d |> dplyr::group_by(g) |> dplyr::distinct()
)
