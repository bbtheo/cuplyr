# transmute() keeps only the columns its dots name or create, in dot order
# (mutate(.keep = "none") instead leaves existing columns in their place and
# appends the new ones). Group columns the dots don't name come first, in
# group_vars() order; one that is named takes its dot's place. transmute() is
# superseded, not deprecated: it never warns, not even for an unnamed column.

transmute_df <- function() {
  tibble::tibble(
    g = c(1, 1, 2, 2, 3),
    x = c(10, 20, 30, 40, 50),
    y = c(1, 2, 3, 4, 5),
    z = c(100, 200, 300, 400, 500)
  )
}

test_that("transmute() keeps the columns of its dots, in dot order", {
  skip_if_no_gpu()
  df <- transmute_df()
  expect_dplyr_both(df, function(d) dplyr::transmute(d, a = x + 1, b = y * 2))
  expect_dplyr_native(df, function(d) dplyr::transmute(d, a = x + 1, y))
  expect_dplyr_both(df, function(d) dplyr::transmute(d, x = x * 2))
  expect_dplyr_both(df, function(d) dplyr::transmute(d, z, y, w = x + y))
  # a dot that reads an earlier dot's column
  expect_dplyr_both(df, function(d) dplyr::transmute(d, a = x + 1, b = a * 2))
})

test_that("transmute() on a grouped table prepends the group columns the dots don't name", {
  skip_if_no_gpu()
  df <- transmute_df()
  expect_dplyr_native(df, function(d) d |> dplyr::group_by(g) |> dplyr::transmute(a = x + 1))
  expect_dplyr_both(df, function(d) d |> dplyr::group_by(g) |> dplyr::transmute(a = x + 1, b = y + 1, g = g * 2))
  df <- tibble::tibble(g1 = c(1, 1, 2), g2 = c(9, 9, 8), x = c(1, 2, 3))
  expect_dplyr_both(df, function(d) d |> dplyr::group_by(g2, g1) |> dplyr::transmute(a = x + 1))
})

test_that("transmute() with an unnamed dot does not warn", {
  skip_if_no_gpu()
  gt <- tbl_gpu(transmute_df())
  expect_no_warning(dplyr::transmute(gt, y))
  expect_no_warning(dplyr::transmute(gt, x + 1))
})
