# coalesce(): the first non-NA value of each row, left to right, with the
# arguments' common type and scalars recycled.

coalesce_df <- function() {
  data.frame(
    x = c(1, NA, 3, NA, 5, NA, 7, 8, NA, 10),
    y = c(NA, 2, NA, 4, NA, 6, 7, NA, 9, 10),
    z = c(NA, NA, NA, 4, 5, 6, NA, 8, NA, NA),
    s = c(NA, "b", NA, "d", NA, "f", "g", NA, "i", "j"),
    t = c("a", NA, "c", NA, "e", NA, NA, "h", NA, "j")
  )
}

test_that("coalesce() of columns matches dplyr", {
  skip_if_no_gpu()
  df <- coalesce_df()
  expect_dplyr_both(df, function(d) dplyr::mutate(d, w = dplyr::coalesce(x, y)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, w = dplyr::coalesce(x, y, z)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, w = dplyr::coalesce(s, t)))
  # every argument NA in row 2
  all_na <- data.frame(a = c(1, NA, NA), b = c(NA, NA, NA), c = c(NA, NA, 3))
  expect_dplyr_both(all_na, function(d) dplyr::mutate(d, w = dplyr::coalesce(a, b, c)))
})

test_that("coalesce() with a scalar argument matches dplyr", {
  skip_if_no_gpu()
  df <- coalesce_df()
  expect_dplyr_both(df, function(d) dplyr::mutate(d, w = dplyr::coalesce(x, y, z, 0)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, w = dplyr::coalesce(x, 99)))
  # an integer among doubles gives a double
  expect_dplyr_both(df, function(d) dplyr::mutate(d, w = dplyr::coalesce(x, 5L)))
})

test_that("coalesce() errors on STRING vs numeric arg mix, matching dplyr's own error", {
  skip_if_no_gpu()
  oracle_both_error(coalesce_df(), function(d) dplyr::mutate(d, w = dplyr::coalesce(x, s)), "coalesce",
                    at_verb = TRUE)
})

test_that("coalesce() with a nested if_else() and inside filter() matches dplyr", {
  skip_if_no_gpu()
  df <- coalesce_df()
  expect_dplyr_both(df, function(d) dplyr::mutate(d, w = dplyr::coalesce(x, dplyr::if_else(is.na(y), 0, y))))
  expect_dplyr_both(df, function(d) dplyr::filter(d, dplyr::coalesce(x, y, z, 0) > 5))
})
