# #286 round 2: edges of collect(n = ) and print(n = ) beyond the acceptance file

test_that("collect(n = ) takes an n past the row range and keeps every row", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:5, b = letters[1:5])
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(df, lazy = lazy)
    expect_identical(collect(gt, n = 1e300), df, info = paste("lazy =", lazy))
    expect_identical(collect(gt, n = 2^40), df, info = paste("lazy =", lazy))
  }
})

test_that("collect(n = ) of a lazy plan limits after the verbs, and a top-k keeps the order", {
  skip_if_no_gpu()
  df <- tibble::tibble(k = c(5, 3, 9, 1, 7), v = 1:5)
  gt <- dplyr::arrange(dplyr::mutate(tbl_gpu(df, lazy = TRUE), w = v * 2L), k)
  expect_identical(collect(gt, n = 2), utils::head(dplyr::arrange(dplyr::mutate(df, w = v * 2L), k), 2))
  # the table is still lazy and unchanged
  expect_true(is_lazy(gt))
  expect_identical(nrow(collect(gt)), 5L)
})

test_that("collect(n = ) of a grouped table regroups the rows it keeps", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c("a", "a", "b", "c"), x = 1:4)
  gt <- dplyr::group_by(tbl_gpu(df, lazy = FALSE), g)
  got <- collect(gt, n = 3)
  expect_identical(got, utils::head(dplyr::group_by(df, g), 3))
  expect_identical(dplyr::n_groups(collect(gt, n = 2)), 1L)
})

test_that("print(n = ) falls back to the default for any n that is not one number >= 0", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(mtcars[1:3], lazy = FALSE)
  plain <- utils::capture.output(print(gpu, width = 60))
  for (bad in list(NA, NA_real_, "5", c(1, 2), -3, TRUE, numeric(0))) {
    expect_identical(utils::capture.output(print(gpu, n = bad, width = 60)), plain,
                     info = deparse(bad))
  }
})
