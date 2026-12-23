# slice_sample() draws the same rows as dplyr from the same seed. Each pipeline
# seeds the RNG itself, so the dplyr run and the GPU runs start from one state.
#
# Draws and output rows go by group: in ascending key order (NA last) for
# group_by(), in order of first appearance for by=.

test_dplyr_cases(tibble::tibble(x = 1:10),
  "ungrouped slice_sample(n=) matches dplyr's RNG stream exactly" =
    function(d) withr::with_seed(101, dplyr::slice_sample(d, n = 4)),
  "ungrouped slice_sample(prop=) matches dplyr's RNG stream exactly" =
    function(d) withr::with_seed(202, dplyr::slice_sample(d, prop = 0.3)),
  "ungrouped slice_sample(replace = TRUE) matches, including oversampling past nrow" =
    function(d) withr::with_seed(303, dplyr::slice_sample(d, n = 24, replace = TRUE)),
  "ungrouped slice_sample(n > nrow, replace = FALSE) clamps (no error) and matches" =
    function(d) withr::with_seed(404, dplyr::slice_sample(d, n = 100)),
  "slice_sample(n = 0) returns 0 rows and matches" =
    function(d) withr::with_seed(1, dplyr::slice_sample(d, n = 0)),
  "slice_sample() default (no n/prop) draws exactly 1 row and matches" =
    function(d) withr::with_seed(55, dplyr::slice_sample(d)),
  "negative n clamps like slice_head()/slice_tail() and matches" =
    function(d) withr::with_seed(7, dplyr::slice_sample(d, n = -2))
)

test_dplyr_cases(tibble::tibble(x = integer(0)),
  "slice_sample() on a 0-row table matches (default n)" =
    function(d) withr::with_seed(1, dplyr::slice_sample(d)),
  "slice_sample() on a 0-row table matches (n = 3 no-replace clamp)" =
    function(d) withr::with_seed(1, dplyr::slice_sample(d, n = 3))
)

# --- group_by() -------------------------------------------------------------------

test_dplyr_cases(
  tibble::tibble(g = c(3, 1, 1, 2, 3, 2, 1), x = c(10, 20, 30, 40, 50, 60, 70)),
  "group_by()-grouped slice_sample(n=) draws/orders by ascending group key and matches" =
    function(d) withr::with_seed(11, dplyr::group_by(d, g) |> dplyr::slice_sample(n = 1))
)

test_dplyr_cases(tibble::tibble(g = c(1, 1, 2, 2, 2), x = c(10, 20, 30, 40, 50)),
  "group_by()-grouped slice_sample(replace = TRUE) oversampling per group matches" = function(d) {
    withr::with_seed(22, dplyr::group_by(d, g) |> dplyr::slice_sample(n = 4, replace = TRUE))
  },
  "slice_sample() on a tbl_gpu with pending ops still matches dplyr exactly" = function(d) {
    withr::with_seed(5, {
      d |> dplyr::filter(x > 0) |> dplyr::group_by(g) |> dplyr::slice_sample(n = 1)
    })
  }
)

test_dplyr_cases(tibble::tibble(g = c(1, 2, 2, 3), x = c(10, 20, 30, 40)),
  "group_by()-grouped slice_sample() with single-row groups matches" =
    function(d) withr::with_seed(33, dplyr::group_by(d, g) |> dplyr::slice_sample(n = 1)),
  "group_by()-grouped slice_sample(replace = TRUE) oversampling a single-row group matches" =
    function(d) {
      withr::with_seed(44, dplyr::group_by(d, g) |> dplyr::slice_sample(n = 3, replace = TRUE))
    }
)

test_dplyr_cases(tibble::tibble(g = c(2, NA, 1, 2, NA, 1), x = 1:6),
  "group_by()-grouped slice_sample() with an NA group key matches (NA group last)" =
    function(d) withr::with_seed(66, dplyr::group_by(d, g) |> dplyr::slice_sample(n = 1))
)

test_that("slice_sample() of a lazy tbl_gpu is lazy", {
  skip_if_no_gpu()
  gt <- tbl_gpu(tibble::tibble(x = 1:5), lazy = TRUE) |> dplyr::filter(x > 0)
  expect_equal(dplyr::slice_sample(gt, n = 1)$exec_mode, "lazy")
})

# --- by= --------------------------------------------------------------------------

# groups first appear as c, a, which is not the key order
test_dplyr_cases(tibble::tibble(g = c("c", "a", "a", "c", "c"), x = 1:5),
  "by= slice_sample(n=) draws/orders by first-appearance group order and matches" =
    function(d) withr::with_seed(7, dplyr::slice_sample(d, n = 1, by = g)),
  "by= slice_sample(n=, replace = TRUE) with differing group sizes matches" =
    function(d) withr::with_seed(11, dplyr::slice_sample(d, n = 2, replace = TRUE, by = g))
)

test_dplyr_cases(tibble::tibble(g = c("b", "b", "a", "a", "a", "c", "a", "b"), x = 1:8 + 0),
  "by= slice_sample() on a table with a longer, more realistic group layout matches" =
    function(d) withr::with_seed(42, dplyr::slice_sample(d, n = 2, replace = TRUE, by = g))
)

test_that("supplying by= on an already-grouped tbl_gpu errors, matching dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2, 2), x = c(10, 20, 30, 40))
  for (d in list(tbl_gpu(df), df)) {
    expect_error(
      dplyr::slice_sample(dplyr::group_by(d, g), n = 1, by = g),
      "Can't supply `by`"
    )
  }
})

# --- which calls run on the CPU ----------------------------------------------------

test_that("slice_sample() never triggers a fallback notification for native shapes", {
  skip_if_no_gpu()
  native <- list(
    function(d) dplyr::slice_sample(d, n = 2),
    function(d) dplyr::slice_sample(d, prop = 0.5),
    function(d) dplyr::slice_sample(d, n = 5, replace = TRUE),
    function(d) dplyr::slice_sample(dplyr::group_by(d, g), n = 1),
    function(d) dplyr::slice_sample(d, n = 1, by = g)
  )
  df <- tibble::tibble(g = c(1, 1, 2, 2), x = c(10, 20, 30, 40))
  for (sample in native) {
    expect_dplyr_native(df, function(d) withr::with_seed(1, sample(d)))
  }
})

test_that("slice_sample(weight_by=) falls back to CPU, notifies, and still matches dplyr", {
  skip_if_no_gpu()
  warning <- "slice_sample.*fell back to CPU evaluation"
  expect_dplyr_fallback(
    tibble::tibble(x = 1:10, w = c(rep(1, 5), rep(10, 5))),
    function(d) withr::with_seed(9, dplyr::slice_sample(d, n = 3, weight_by = w)),
    warning
  )
  expect_dplyr_fallback(
    tibble::tibble(g = c(1, 1, 1, 2, 2), x = 1:5, w = c(1, 1, 10, 1, 5)),
    function(d) {
      withr::with_seed(13, dplyr::group_by(d, g) |> dplyr::slice_sample(n = 1, weight_by = w))
    },
    warning
  )
})
