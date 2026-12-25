# Tests for pull(). It returns a plain R vector, not a table, so its results
# are compared with dplyr::pull() on the same tibble directly.

pull_df <- function() {
  tibble::tibble(
    x = c(1, 2, 3, 4, 5),
    y = c(10, 20, 30, 40, 50),
    g = c(1, 1, 2, 2, 3),
    s = c("a", "b", "c", "d", "e")
  )
}

# `fn`, which ends in pull(), on an eager and a lazy table against dplyr.
expect_same_pull <- function(fn) {
  df <- pull_df()
  for (lazy in c(FALSE, TRUE)) {
    expect_equal(fn(tbl_gpu(df, lazy = lazy)), fn(df), info = paste("lazy =", lazy))
  }
}

test_that("pull() by name, by position and by default matches dplyr", {
  skip_if_no_gpu()
  expect_same_pull(function(d) dplyr::pull(d, x))
  expect_same_pull(function(d) dplyr::pull(d))
  expect_same_pull(function(d) dplyr::pull(d, 1))
  expect_same_pull(function(d) dplyr::pull(d, 2))
  expect_same_pull(function(d) dplyr::pull(d, -1))
  expect_same_pull(function(d) dplyr::pull(d, -2))
})

test_that("pull() with name= returns a named vector matching dplyr", {
  skip_if_no_gpu()
  expect_same_pull(function(d) dplyr::pull(d, y, name = s))
  expect_same_pull(function(d) dplyr::pull(d, x, name = g))
})

test_that("pull() on a grouped table ignores grouping, matches dplyr", {
  skip_if_no_gpu()
  expect_same_pull(function(d) dplyr::pull(dplyr::group_by(d, g), x))
})

test_that("pull() materializes a lazy pipeline before pulling", {
  skip_if_no_gpu()
  expect_same_pull(function(d) d |> dplyr::filter(x > 2) |> dplyr::mutate(z = x * 2) |> dplyr::pull(z))
})
