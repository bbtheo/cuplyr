# Smoke tests for the oracle helpers (helper-oracle.R) on one pipeline per core verb.

test_that("filter() + select() pipeline matches dplyr", {
  skip_if_no_gpu()

  df <- data.frame(
    x = c(1, 5, 3, 8, 2, 9, 4),
    y = c(10, 20, 30, 40, 50, 60, 70),
    z = c("a", "b", "c", "d", "e", "f", "g"),
    stringsAsFactors = FALSE
  )

  pipeline <- function(tbl) {
    tbl |>
      dplyr::filter(x > 2) |>
      dplyr::select(x, y)
  }

  expect_dplyr_both(df, pipeline)
})

test_that("mutate() pipeline matches dplyr", {
  skip_if_no_gpu()

  df <- data.frame(
    a = c(1, 2, 3, 4, 5),
    b = c(10, 20, 30, 40, 50)
  )

  pipeline <- function(tbl) {
    tbl |>
      dplyr::mutate(c = a + b, d = a * 2)
  }

  # column types are compared exactly (double + double must stay double).
  expect_dplyr_both(df, pipeline)
})

test_that("arrange() pipeline matches dplyr", {
  skip_if_no_gpu()

  df <- data.frame(
    x = c(3, 1, 4, 1, 5, 9, 2, 6),
    y = c("i", "h", "g", "f", "e", "d", "c", "b")
  )

  pipeline <- function(tbl) {
    tbl |>
      dplyr::arrange(x, y)
  }

  expect_dplyr_both(df, pipeline)
})

test_that("group_by() + summarise() pipeline matches dplyr", {
  skip_if_no_gpu()

  df <- data.frame(
    grp = c("a", "a", "b", "b", "b", "c"),
    val = c(1, 2, 3, 4, 5, 6)
  )

  # `n` is bound locally: the tests do not attach dplyr.
  pipeline <- function(tbl) {
    n <- dplyr::n
    tbl |>
      dplyr::group_by(grp) |>
      dplyr::summarise(total = sum(val), n = n())
  }

  # Group-by aggregation order is not guaranteed, so arrange before compare.
  expect_dplyr_both(df, pipeline, arrange_by = "grp")
})

test_that("join pipeline matches dplyr", {
  skip_if_no_gpu()

  left_df <- data.frame(
    id = c(1, 2, 3, 4),
    x = c(10, 20, 30, 40)
  )
  right_df <- data.frame(
    id = c(2, 3, 4, 5),
    y = c(200, 300, 400, 500)
  )

  pipeline <- function(left) dplyr::left_join(left, table_like(left, right_df), by = "id")

  # cuDF join output order is not guaranteed to match dplyr's, so arrange.
  expect_dplyr_both(left_df, pipeline, arrange_by = "id")
})
