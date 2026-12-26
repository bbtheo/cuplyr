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

test_that("a released table keeps its own error, and is not a restored one", {
  skip_if_no_gpu()
  a <- tbl_gpu(tibble::tibble(x = 1:5), lazy = FALSE)
  # (a step scope frees what a raw GPU op made inside it)
  id <- gpu_scope_open()
  p <- gpu_select(a$ptr, 0L)
  gpu_scope_close(id, NULL)
  expect_false(gpu_table_usable(p))
  t <- new_tbl_gpu(ptr = p, schema = a$schema)
  err <- tryCatch(collect(t), error = function(e) e)
  expect_false(inherits(err, "cuplyr_error_table_invalid"))
  expect_match(conditionMessage(err), "released")
  err <- tryCatch(nrow(t), error = function(e) e)
  expect_false(inherits(err, "cuplyr_error_table_invalid"))
  expect_s3_class(t, "tbl_gpu")
  expect_false(gpu_object_info(t)$pointer_valid)
})

test_that("uses that read the size first and the min()/max() planners name the user's call", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    h <- restored_285(lazy)
    for (f in list(
      function(d) summarise(d, m = min(x)),
      function(d) mutate(d, m = max(x)),
      function(d) filter(d, x == max(x)),
      function(d) mutate(d, y = 1:3),
      function(d) d[1:2, ],
      function(d) d[[1, "x"]],
      function(d) vctrs::vec_slice(d, 1:2),
      function(d) slice_sample(d, n = 1)
    )) {
      err <- tryCatch(collect(f(h)), error = function(e) e)
      expect_s3_class(err, "cuplyr_error_table_invalid")
      expect_false(is.null(conditionCall(err)))
    }
  }
  # the call is the user's
  expect_identical(conditionCall(tryCatch(summarise(restored_285(), m = min(x)), error = function(e) e))[[1L]],
                   quote(summarise))
  expect_identical(conditionCall(tryCatch(vctrs::vec_slice(restored_285(), 1:2), error = function(e) e))[[1L]],
                   quote(vctrs::vec_slice))
})

test_that("rowwise() of a restored table raises its error, with no CPU rerun", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  h <- restored_285()
  expect_no_warning(
    err <- tryCatch(mutate(rowwise(h), t = x + 1), error = function(e) e)
  )
  expect_s3_class(err, "cuplyr_error_table_invalid")
})

test_that("the binding's own restored-table error is never a reason to rerun on the CPU", {
  skip_if_no_gpu()
  # (what a native call outside wrap_gpu_call() raises for a NULL address)
  raw <- tryCatch(gpu_dim(unserialize(serialize(tbl_gpu(tibble::tibble(x = 1), lazy = FALSE), NULL))$ptr),
                  error = function(e) e)
  expect_true(is_table_gone_error(raw))
  expect_true(inherits(raw, mutate_error_passthrough))
  err <- tryCatch(rowwise_attempt(function() stop(raw)), error = function(e) e)
  expect_true(is_table_gone(err))
  local_mocked_bindings(rowwise_rewrite_dots_ = function(...) stop(raw))
  live <- tbl_gpu(tibble::tibble(x = c(1, 2)), lazy = FALSE)
  err <- tryCatch(rowwise_rewrite_dots(rowwise(live), list()), error = function(e) e)
  expect_true(is_table_gone(err))
})

test_that("nrow() of a restored lazy plan names nrow()", {
  skip_if_no_gpu()
  plan <- unserialize(serialize(
    filter(tbl_gpu(tibble::tibble(k = 1:3, x = c(1, 2, 3)), lazy = TRUE), x > 1), NULL))
  err <- tryCatch(nrow(plan), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_table_invalid")
  expect_identical(conditionCall(err)[[1L]], quote(nrow))
})

test_that("printing a restored lazy plan does not suggest collect() to get the data", {
  skip_if_no_gpu()
  plan <- unserialize(serialize(
    filter(tbl_gpu(tibble::tibble(k = 1:3, x = c(1, 2, 3)), lazy = TRUE), x > 1), NULL))
  out <- paste(capture.output(print(plan)), collapse = "\n")
  expect_no_match(out, "Use collect() to get the data", fixed = TRUE)
})

test_that("gpu_object_info() of a restored table knows its column count; a zero-column one is not gone", {
  skip_if_no_gpu()
  info <- gpu_object_info(restored_285())
  expect_identical(info$ncol, 2L)
  expect_true(is.na(info$nrow))
  z <- unserialize(serialize(select(tbl_gpu(tibble::tibble(k = 1:3), lazy = FALSE), !everything()), NULL))
  zi <- gpu_object_info(z)
  expect_identical(zi$ncol, 0L)
  expect_identical(zi$nrow, 3L)
  expect_true(zi$valid)
})

test_that("write_parquet_gpu() of a restored table names write_parquet_gpu()", {
  skip_if_no_gpu()
  path <- withr::local_tempfile(fileext = ".parquet")
  err <- tryCatch(write_parquet_gpu(restored_285(), path), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_table_invalid")
  expect_identical(conditionCall(err)[[1L]], quote(write_parquet_gpu))
  expect_false(file.exists(path))
})

test_that("a restored table raises its error before any fallback notice", {
  skip_if_no_gpu()
  f2 <- function(v) v * 2
  g2 <- function(v) sum(v)
  for (mode in c("error", "warn")) {
    withr::local_options(cuplyr.fallback = mode)
    for (lazy in c(FALSE, TRUE)) {
      h <- restored_285(lazy)
      for (f in list(
        function(d) mutate(d, y = f2(x)),
        function(d) filter(d, f2(x) > 1),
        function(d) summarise(d, m = g2(x))
      )) {
        expect_no_warning(err <- tryCatch(collect(f(h)), error = function(e) e))
        expect_s3_class(err, "cuplyr_error_table_invalid")
        expect_false(inherits(err, "cuplyr_error_fallback"))
        expect_false(is.null(conditionCall(err)))
      }
    }
  }
  withr::local_options(cuplyr.fallback = "error")
  err <- tryCatch(mutate(restored_285(), y = f2(x)), error = function(e) e)
  expect_identical(conditionCall(err)[[1L]], quote(mutate))
})

test_that("vec_slice() of a restored lazy plan with steps names vec_slice()", {
  skip_if_no_gpu()
  plan <- unserialize(serialize(
    arrange(tbl_gpu(tibble::tibble(k = 1:3, x = c(3, 1, 2)), lazy = TRUE), x), NULL))
  err <- tryCatch(vctrs::vec_slice(plan, 1:2), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_table_invalid")
  expect_identical(conditionCall(err)[[1L]], quote(vctrs::vec_slice))
  # a live plan still slices
  live <- arrange(tbl_gpu(tibble::tibble(k = 1:3, x = c(3, 1, 2)), lazy = TRUE), x)
  expect_identical(collect(vctrs::vec_slice(live, 1:2))$k, c(2L, 3L))
})

test_that("dim() of a restored table names dim() when called at top level", {
  skip_if_no_gpu()
  h <- restored_285()
  l2 <- unserialize(serialize(arrange(tbl_gpu(tibble::tibble(x = c(2, 1)), lazy = TRUE), x), NULL))
  for (t in list(h, l2)) {
    err <- tryCatch(dim(t), error = function(e) e)
    expect_s3_class(err, "cuplyr_error_table_invalid")
    expect_identical(conditionCall(err)[[1L]], quote(dim))
  }
  err <- tryCatch(ncol(h), error = function(e) e)
  expect_identical(conditionCall(err)[[1L]], quote(ncol))
})

test_that("gpu_object_info() of a lazy plan is valid only while every table it reads is there", {
  skip_if_no_gpu()
  df <- tibble::tibble(k = c(1L, 2L), x = c(1, 2))
  other <- tibble::tibble(k = 1:2, z = c(10, 20))
  j <- left_join(tbl_gpu(df, lazy = TRUE), tbl_gpu(other, lazy = TRUE), by = "k")
  expect_true(gpu_object_info(j)$valid)
  info <- gpu_object_info(unserialize(serialize(j, NULL)))
  expect_false(info$valid)
  expect_false(info$pointer_valid)
  expect_false(info$data_on_gpu)
  # one restored side is enough
  half <- left_join(tbl_gpu(df, lazy = TRUE), unserialize(serialize(tbl_gpu(other, lazy = TRUE), NULL)), by = "k")
  expect_false(gpu_object_info(half)$valid)
  # a plan over a file holds no GPU data: it stays valid
  path <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(df, lazy = FALSE), path)
  scan <- unserialize(serialize(filter(read_parquet_gpu(path, lazy = TRUE), x > 1), NULL))
  expect_true(gpu_object_info(scan)$valid)
})

test_that("dplyr's own bind_rows() of a restored table names dplyr's call", {
  skip_if_no_gpu()
  h <- restored_285()
  live <- tbl_gpu(tibble::tibble(k = 1:2, x = c(1, 2)), lazy = FALSE)
  # (vctrs hands the bind to cuplyr from inside vec_proxy())
  errs <- list(
    tryCatch(dplyr::bind_rows(live, h), error = function(e) e),
    tryCatch(dplyr::bind_rows(h, live), error = function(e) e)
  )
  for (err in errs) {
    expect_s3_class(err, "cuplyr_error_table_invalid")
    expect_identical(conditionCall(err)[[1L]], quote(dplyr::bind_rows))
  }
})

test_that("a set operation that checks a restored all-NA logical column names the set operation", {
  skip_if_no_gpu()
  gone <- unserialize(serialize(tbl_gpu(tibble::tibble(u = c(NA, NA), k = 1:2), lazy = FALSE), NULL))
  live <- tbl_gpu(tibble::tibble(u = c("a", "b"), k = 3:4), lazy = FALSE)
  err <- tryCatch(union_all(gone, live), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_table_invalid")
  expect_identical(conditionCall(err)[[1L]], quote(union_all))
  err <- tryCatch(setdiff(live, gone), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_table_invalid")
  expect_identical(conditionCall(err)[[1L]], quote(setdiff))
  # a live all-NA logical column still takes the other side's type
  ok <- union_all(tbl_gpu(tibble::tibble(u = c(NA, NA), k = 1:2), lazy = FALSE), live)
  expect_identical(collect(ok)$u, c(NA, NA, "a", "b"))
})
