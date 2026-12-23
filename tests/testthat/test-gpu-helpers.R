# gpu_memory_usage(), gpu_object_info(), verify_gpu_data(), gpu_size_comparison()
# and gpu_memory_state().

test_that("gpu_memory_usage() returns numeric for valid tbl_gpu", {
  skip_if_no_gpu()

  size <- gpu_memory_usage(tbl_gpu(mtcars))

  expect_type(size, "double")
  expect_gt(size, 0)
})

test_that("gpu_memory_usage() returns NA for non-tbl_gpu", {
  expect_true(is.na(gpu_memory_usage(mtcars)))
  expect_true(is.na(gpu_memory_usage(NULL)))
  expect_true(is.na(gpu_memory_usage(list(a = 1))))
})

# gpu_memory_usage() of `large` over that of `small`, both data frames.
usage_ratio <- function(large, small) {
  gpu_memory_usage(tbl_gpu(large)) / gpu_memory_usage(tbl_gpu(small))
}

test_that("gpu_memory_usage() scales with data size", {
  skip_if_no_gpu()
  ratio <- usage_ratio(data.frame(x = runif(10000)), data.frame(x = runif(100)))
  expect_true(ratio > 50 && ratio < 150)
})

test_that("gpu_memory_usage() accounts for column count", {
  skip_if_no_gpu()
  ratio <- usage_ratio(data.frame(matrix(runif(5000), ncol = 5)), data.frame(a = runif(1000)))
  expect_true(ratio > 3 && ratio < 7)
})

test_that("gpu_memory_usage() accounts for column types", {
  skip_if_no_gpu()
  # FLOAT64 against INT32
  ratio <- usage_ratio(data.frame(x = as.double(1:1000)), data.frame(x = 1:1000))
  expect_true(ratio > 1.5 && ratio < 2.5)
})

test_that("gpu_object_info() returns complete info for valid tbl_gpu", {
  skip_if_no_gpu()

  info <- gpu_object_info(tbl_gpu(mtcars))

  expect_type(info, "list")
  expect_true(info$valid)
  expect_equal(info$nrow, 32L)
  expect_equal(info$ncol, 11L)
  expect_equal(info$column_names, names(mtcars))
  expect_equal(length(info$column_types), 11)
  expect_true(!is.na(info$estimated_gpu_bytes))
  expect_true(!is.na(info$estimated_gpu_mb))
  expect_true(info$r_object_bytes > 0)
  expect_true(info$data_on_gpu)
  expect_true(info$pointer_valid)
})

test_that("gpu_object_info() handles non-tbl_gpu gracefully", {
  info <- gpu_object_info(mtcars)

  expect_false(info$valid)
  expect_true(is.na(info$nrow))
  expect_false(info$data_on_gpu)
})

test_that("gpu_object_info() shows small R object size", {
  skip_if_no_gpu()

  info <- gpu_object_info(tbl_gpu(data.frame(matrix(runif(50000), ncol = 10))))

  expect_lt(info$r_object_bytes, 50000)
  expect_gt(info$estimated_gpu_bytes, info$r_object_bytes)
})

test_that("verify_gpu_data() returns TRUE for valid tbl_gpu", {
  skip_if_no_gpu()
  expect_true(verify_gpu_data(tbl_gpu(mtcars)))
})

test_that("verify_gpu_data() returns FALSE for non-tbl_gpu", {
  expect_false(verify_gpu_data(mtcars))
  expect_false(verify_gpu_data(iris))
  expect_false(verify_gpu_data(NULL))
  expect_false(verify_gpu_data(list(a = 1)))
})

test_that("verify_gpu_data() returns FALSE for tbl_gpu with NULL pointer", {
  fake <- structure(
    list(
      ptr = NULL,
      schema = list(names = "x", types = "FLOAT64"),
      lazy_ops = list(),
      groups = character()
    ),
    class = c("tbl_gpu", "tbl_lazy", "tbl")
  )

  expect_false(verify_gpu_data(fake))
})

test_that("verify_gpu_data() works after operations", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path

  gpu_df <- tbl_gpu(mtcars)

  expect_true(verify_gpu_data(dplyr::filter(gpu_df, mpg > 20)))
  expect_true(verify_gpu_data(dplyr::mutate(gpu_df, new = mpg + 1)))
  expect_true(verify_gpu_data(dplyr::select(gpu_df, mpg, cyl)))
})

test_that("gpu_size_comparison() returns expected structure", {
  skip_if_no_gpu()

  comp <- gpu_size_comparison(tbl_gpu(mtcars))

  expect_type(comp, "list")
  expect_true(all(c("r_bytes", "gpu_bytes", "ratio") %in% names(comp)))
})

test_that("gpu_size_comparison() shows GPU is larger than R object", {
  skip_if_no_gpu()

  comp <- gpu_size_comparison(tbl_gpu(data.frame(matrix(runif(10000), ncol = 10))))

  expect_true(comp$gpu_bytes > comp$r_bytes)
  expect_true(comp$ratio > 1)
})

test_that("gpu_size_comparison() ratio increases with data size", {
  skip_if_no_gpu()

  small <- gpu_size_comparison(tbl_gpu(data.frame(x = runif(100))))
  large <- gpu_size_comparison(tbl_gpu(data.frame(x = runif(100000))))

  expect_gt(large$ratio, small$ratio)
})

test_that("gpu_size_comparison() handles non-tbl_gpu", {
  comp <- gpu_size_comparison(mtcars)

  expect_true(comp$r_bytes > 0)  # R size still computed
  expect_true(is.na(comp$gpu_bytes))
  expect_true(is.na(comp$ratio))
})

test_that("gpu_memory_state() returns expected structure with GPU", {
  skip_if_no_gpu()

  state <- gpu_memory_state()

  expect_type(state, "list")
  expect_true(state$available)
  expect_true(!is.na(state$total_bytes))
  expect_true(!is.na(state$free_bytes))
  expect_true(!is.na(state$used_bytes))
  expect_true(!is.na(state$total_gb))
  expect_true(!is.na(state$free_gb))
  expect_true(!is.na(state$used_gb))
})

test_that("gpu_memory_state() values are consistent", {
  skip_if_no_gpu()

  state <- gpu_memory_state()

  expect_equal(state$used_bytes, state$total_bytes - state$free_bytes)

  expect_equal(state$total_gb, state$total_bytes / 1e9)
  expect_equal(state$free_gb, state$free_bytes / 1e9)
})

test_that("gpu_memory_state() reflects allocations", {
  skip_if_no_gpu()

  gc_gpu()
  # at the allocator: other processes on the GPU don't move it
  before <- gpu_alloc_used_bytes()
  gpu_df <- tbl_gpu(data.frame(matrix(runif(100000), ncol = 10)))
  after <- gpu_alloc_used_bytes()

  expect_gte(after - before, 0.95 * 100000 * 8)
})

test_that("gpu_memory_state() returns NA values without GPU", {
  skip_if(has_gpu(), "GPU is available, skipping no-GPU test")

  state <- gpu_memory_state()

  expect_false(state$available)
  expect_true(is.na(state$total_bytes))
  expect_true(is.na(state$free_bytes))
})

test_that("helper functions work on operation results", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path

  result <- mtcars |>
    tbl_gpu() |>
    dplyr::filter(mpg > 20) |>
    dplyr::mutate(kpl = mpg * 0.425) |>
    dplyr::select(mpg, kpl)

  expect_true(verify_gpu_data(result))

  info <- gpu_object_info(result)
  expect_equal(info$ncol, 2L)
  expect_true(info$nrow < 32)  # Filtered

  size <- gpu_memory_usage(result)
  expect_true(size > 0)
})
