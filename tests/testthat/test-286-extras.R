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

# #286 round 3

test_that("head() and tail() of a grouped table keep an unspecified column unspecified", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), u = vctrs::unspecified(3))
  gdf <- dplyr::group_by(df, g)
  for (lazy in c(FALSE, TRUE)) {
    gt <- dplyr::group_by(tbl_gpu(df, lazy = lazy), g)
    expect_identical(collect(utils::head(gt, 2)), utils::head(gdf, 2), info = paste("lazy =", lazy))
    expect_identical(collect(utils::tail(gt, 2)), utils::tail(gdf, 2), info = paste("lazy =", lazy))
  }
})

test_that("collect(n = ) cuts a table with element names on the GPU and keeps the names", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- tibble::tibble(x = c(a = 1, b = 2, c = 3), y = c(1L, 1L, 2L), z = c(p = "u", q = "v", r = "w"))
  for (lazy in c(FALSE, TRUE)) {
    info <- paste("lazy =", lazy)
    gt <- tbl_gpu(df, lazy = lazy)
    expect_identical(collect(gt, n = 2), utils::head(df, 2), info = info)
    expect_identical(collect(gt, n = 0), utils::head(df, 0), info = info)
    expect_identical(collect(gt, n = 10), df, info = info)
    expect_identical(collect(dplyr::group_by(gt, y), n = 2), utils::head(dplyr::group_by(df, y), 2),
                     info = info)
    expect_identical(collect(dplyr::rowwise(gt), n = 2), utils::head(dplyr::rowwise(df), 2), info = info)
    # the table itself keeps every name
    expect_identical(collect(gt), df, info = info)
  }
})

test_that("a head or slice that keeps every row allocates nothing on the GPU", {
  skip_if_no_gpu()
  gt <- tbl_gpu(data.frame(x = as.double(1:1000), y = 1:1000), lazy = FALSE)
  peak <- function(expr) gpu_alloc_tracking(expr)$peak_bytes
  expect_identical(peak(utils::head(gt, 5000)), 0)
  expect_identical(peak(utils::tail(gt, 5000)), 0)
  expect_identical(peak(dplyr::slice_head(gt, n = 1000)), 0)
  expect_identical(peak(dplyr::slice_tail(gt, prop = 1)), 0)
  expect_identical(peak(collect(gt, n = 1e9)), 0)
  # and the shared result is the same data
  expect_identical(collect(utils::head(gt, 5000)), collect(gt))
  expect_gt(peak(utils::head(gt, 10)), 0)
})
