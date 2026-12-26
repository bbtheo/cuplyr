# Further uses of a restored tbl_gpu (#285): the error names the user's call.

restored_285 <- function(lazy = FALSE) {
  df <- tibble::tibble(k = c(1L, 2L, 1L), x = c(1.5, 2, 3))
  unserialize(serialize(tbl_gpu(df, lazy = lazy), NULL))
}

test_that("a restored table's error names the user's call", {
  skip_if_no_gpu()
  h <- restored_285()
  live <- tbl_gpu(tibble::tibble(k = 1:2, z = c(1, 2)), lazy = FALSE)
  err <- tryCatch(nrow(h), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_table_invalid")
  expect_identical(conditionCall(err)[[1L]], quote(nrow))
  err <- tryCatch(bind_cols(live, h), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_table_invalid")
  expect_identical(conditionCall(err)[[1L]], quote(bind_cols))
  err <- tryCatch(bind_rows(live, h), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_table_invalid")
  expect_identical(conditionCall(err)[[1L]], quote(bind_rows))
})

test_that("a restored table passes through a GPU step's return value", {
  skip_if_no_gpu()
  h <- restored_285()
  # (the release scope walks values that hold a pointer with a NULL address)
  out <- wrap_gpu_call("probe", list(h, 1L))
  expect_s3_class(out[[1L]], "tbl_gpu")
  expect_s3_class(tryCatch(collect(out[[1L]]), error = function(e) e), "cuplyr_error_table_invalid")
})

test_that("gpu_table_usable() tells a live table from a NULL address", {
  skip_if_no_gpu()
  expect_false(gpu_table_usable(new("externalptr")))
  expect_true(gpu_table_usable(tbl_gpu(tibble::tibble(x = 1:2), lazy = FALSE)$ptr))
})
