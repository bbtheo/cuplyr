# A tbl_gpu's data is on the GPU and not in the session: what an upload allocates,
# what is freed again, and that no verb copies data back. Amounts are read at
# cuplyr's allocator, which sees every byte of this process and nothing of others.

test_that("tbl_gpu data is on GPU, not in R memory", {
  skip_if_no_gpu()

  gpu_df <- tbl_gpu(data.frame(a = runif(10000), b = runif(10000), c = runif(10000)))

  expect_true(verify_data_on_gpu(gpu_df))
  expect_true(verify_no_r_copy(gpu_df))
})

test_that("GPU pointer is valid and accessible", {
  skip_if_no_gpu()

  gpu_df <- tbl_gpu(mtcars)

  validation <- validate_gpu_pointer(gpu_df$ptr)

  expect_true(validation$is_externalptr)
  expect_false(validation$is_null_ptr)
  expect_true(validation$can_get_dims)
  expect_true(validation$can_get_types)
  expect_true(validation$can_get_head)

  expect_equal(validation$dims[1], nrow(mtcars))
  expect_equal(validation$dims[2], ncol(mtcars))
})

test_that("R object size is much smaller than GPU data", {
  skip_if_no_gpu()

  gpu_df <- tbl_gpu(data.frame(matrix(runif(100000), ncol = 10)))
  sizes <- compare_r_vs_gpu_size(gpu_df)

  expect_true(sizes$ratio > 10,
              info = sprintf("Expected GPU size (%s) to be much larger than R size (%s)",
                             sizes$gpu_size_formatted, sizes$r_size_formatted))
  expect_true(sizes$r_size < 50000,
              info = sprintf("R object size (%s) unexpectedly large",
                             sizes$r_size_formatted))
})

test_that("tbl_gpu stores only external pointer, not data", {
  skip_if_no_gpu()

  gpu_df <- tbl_gpu(create_large_test_data(nrow = 50000, ncol = 5))

  # unclass(): names() of a tbl_gpu are its column names
  expect_true("ptr" %in% names(unclass(gpu_df)))
  expect_true(inherits(gpu_df$ptr, "externalptr"))

  expect_true(is.character(gpu_df$schema$names))
  expect_true(is.character(gpu_df$schema$types))
  expect_equal(length(gpu_df$schema$names), 5)
  expect_equal(length(gpu_df$schema$types), 5)

  expect_true(is.null(gpu_df$lazy_ops) || is.list(gpu_df$lazy_ops))
  if (is.list(gpu_df$lazy_ops)) {
    expect_length(gpu_df$lazy_ops, 0)
  }
  expect_type(gpu_df$groups, "character")
})

test_that("tbl_gpu() allocates GPU memory", {
  skip_if_no_gpu()

  gc_gpu()

  # Not read from the device: the driver serves allocations of up to 1 MiB (a
  # column here is 781 KiB) from pages the process may already hold, and then
  # device-level usage does not move.
  df <- create_large_test_data(nrow = 100000, ncol = 5)
  tracked <- gpu_alloc_tracking(tbl_gpu(df))
  gpu_df <- tracked$value
  expect_s3_class(gpu_df, "tbl_gpu")
  expect_equal(dim(gpu_df), c(100000L, 5L))

  # 100000 rows * 5 cols * 8 bytes = 4 MB of column data, still held by the
  # table when tbl_gpu() returns (no NAs, so no null masks).
  expected_min <- 100000 * 5 * 8
  expect_true(tracked$held_bytes >= expected_min,
              info = sprintf("Upload holds %s on the GPU, expected at least %s",
                             format_bytes(tracked$held_bytes),
                             format_bytes(expected_min)))
  expect_true(tracked$held_bytes < 2 * expected_min,
              info = sprintf("Upload holds %s on the GPU, expected about %s",
                             format_bytes(tracked$held_bytes),
                             format_bytes(expected_min)))
  expect_true(tracked$allocated_bytes >= tracked$held_bytes)
})

test_that("tbl_gpu() raises device-level GPU memory use", {
  skip_if_no_gpu()

  # This process's own device memory, so other GPU users don't move it. The
  # driver maps fresh pages for every allocation above 1 MiB (a column here is
  # 7.6 MiB). A memory pool keeps its pages, so the pool is off in this process;
  # the next test is the allocator-level equivalent under the pool.
  out <- run_with_pool_off(function() {
    df <- as.data.frame(matrix(runif(1e6 * 5), ncol = 5))
    gc(full = TRUE)
    own0 <- gpu_own_device_used_bytes()
    gpu_df <- tbl_gpu(df)
    own1 <- gpu_own_device_used_bytes()
    list(diff = gpu_own_delta(own0, own1), dim = dim(gpu_df))
  })

  expected_min <- 1000000 * 5 * 8
  expect_true(out$diff >= expected_min * 0.5,
              info = sprintf("Memory increase (%s) less than expected (%s)",
                             format_bytes(out$diff), format_bytes(expected_min)))
  expect_equal(out$dim, c(1000000L, 5L))
})

test_that("tbl_gpu() raises allocator-level GPU memory use under the pool", {
  skip_if_no_gpu()

  gc_gpu()

  df <- create_large_test_data(nrow = 1000000, ncol = 5)
  before <- gpu_alloc_snapshot()
  gpu_df <- tbl_gpu(df)
  after <- gpu_alloc_snapshot()

  diff <- gpu_memory_diff(before, after)
  expected_min <- 1000000 * 5 * 8
  expect_true(diff >= expected_min * 0.95,
              info = sprintf("Memory increase (%s) less than expected (%s)",
                             format_bytes(diff), format_bytes(expected_min)))
  expect_true(diff < 2 * expected_min,
              info = sprintf("Memory increase (%s) more than expected (%s)",
                             format_bytes(diff), format_bytes(expected_min)))
  expect_equal(dim(gpu_df), c(1000000L, 5L))
})

test_that("GPU memory is freed on garbage collection", {
  skip_if_no_gpu()

  gc_gpu()
  before <- gpu_alloc_snapshot()

  local({
    expect_data_on_gpu(tbl_gpu(create_large_test_data(nrow = 100000, ncol = 10)))
  })

  gc_gpu()
  after <- gpu_alloc_snapshot()

  # less than half of the 8 MB table may remain
  expect_lt(after$used_memory - before$used_memory, 100000 * 10 * 8 * 0.5)
})

test_that("Multiple GPU tables can coexist with separate memory", {
  skip_if_no_gpu()

  gc_gpu()
  baseline <- gpu_alloc_snapshot()

  gpu_df1 <- tbl_gpu(create_large_test_data(nrow = 10000, ncol = 5))
  after_first <- gpu_alloc_snapshot()
  gpu_df2 <- tbl_gpu(create_large_test_data(nrow = 10000, ncol = 5))
  after_second <- gpu_alloc_snapshot()

  one_table <- 10000 * 5 * 8
  expect_gpu_memory_allocated(baseline, after_first, one_table * 0.95)
  expect_gpu_memory_allocated(baseline, after_second, 2 * one_table * 0.95)

  expect_data_on_gpu(gpu_df1)
  expect_data_on_gpu(gpu_df2)
  expect_equal(dim(gpu_df1), c(10000L, 5L))
  expect_equal(dim(gpu_df2), c(10000L, 5L))
})

gmem_verbs <- list(
  filter = function(d) dplyr::filter(d, col1 > 0.5),
  mutate = function(d) dplyr::mutate(d, new_col = col1 + col2),
  select = function(d) dplyr::select(d, col1, col2)
)
gmem_ncol <- c(filter = 10, mutate = 11, select = 2)

for (verb in names(gmem_verbs)) {
  test_that(paste0(verb, "() creates new GPU allocation"), {
    skip_if_no_gpu()

    gpu_df <- tbl_gpu(create_large_test_data(nrow = 10000, ncol = 10), lazy = FALSE)
    res <- gmem_verbs[[verb]](gpu_df)

    expect_false(identical(gpu_df$ptr, res$ptr))
    expect_data_on_gpu(gpu_df)
    expect_data_on_gpu(res)
    expect_equal(ncol(gpu_df), 10)
    expect_equal(ncol(res), gmem_ncol[[verb]])
  })

  test_that(paste0(verb, "() does not copy data to R"), {
    skip_if_no_gpu()

    gpu_df <- tbl_gpu(create_large_test_data(nrow = 50000, ncol = 10), lazy = FALSE)
    res <- gmem_verbs[[verb]](gpu_df)

    expect_lt(as.numeric(object.size(res)), 50000)
    expect_true(verify_no_r_copy(res))
  })
}

test_that("chained operations maintain GPU residency", {
  skip_if_no_gpu()

  gpu_df <- tbl_gpu(mtcars, lazy = FALSE)

  result <- gpu_df |>
    dplyr::filter(mpg > 15) |>
    dplyr::mutate(kpl = mpg * 0.425) |>
    dplyr::select(mpg, kpl, cyl)

  expect_data_on_gpu(result)
  expect_true(verify_no_r_copy(result))
  expect_lightweight_r_object(result)
})

test_that("estimate_gpu_table_size() returns reasonable estimates", {
  skip_if_no_gpu()

  # Known size: 100 rows, 3 double columns = 100 * 3 * 8 = 2400 bytes + overhead
  gpu_df <- tbl_gpu(data.frame(a = runif(100), b = runif(100), c = runif(100)))
  size <- estimate_gpu_table_size(gpu_df)

  expect_gt(size, 2400)
  expect_lt(size, 10000)
})

test_that("estimate_gpu_table_size() scales with data", {
  skip_if_no_gpu()

  size1 <- estimate_gpu_table_size(tbl_gpu(data.frame(a = runif(1000))))
  size2 <- estimate_gpu_table_size(tbl_gpu(data.frame(a = runif(10000))))

  expect_gt(size2, size1 * 5)
  expect_lt(size2, size1 * 15)
})

test_that("estimate_gpu_table_size() accounts for column types", {
  skip_if_no_gpu()

  # 8 bytes a value against 4
  size_double <- estimate_gpu_table_size(tbl_gpu(data.frame(a = runif(1000))))
  size_int <- estimate_gpu_table_size(tbl_gpu(data.frame(a = 1:1000)))
  ratio <- size_double / size_int
  expect_true(ratio > 1.5 && ratio < 2.5,
              info = sprintf("Expected ratio ~2, got %.2f", ratio))
})

test_that("measure_gpu_object_size() works", {
  skip_if_no_gpu()

  expect_gt(measure_gpu_object_size(tbl_gpu(mtcars)), 0)
})

test_that("compare_r_vs_gpu_size() provides useful comparison", {
  skip_if_no_gpu()

  comparison <- compare_r_vs_gpu_size(tbl_gpu(create_large_test_data(nrow = 10000, ncol = 10)))

  expect_gt(comparison$r_size, 0)
  expect_gt(comparison$gpu_size, 0)
  expect_gt(comparison$ratio, 1)
  expect_type(comparison$r_size_formatted, "character")
  expect_type(comparison$gpu_size_formatted, "character")
})

test_that("GPU operations fail gracefully on invalid pointer", {
  skip_if_no_gpu()

  expect_error(gpu_dim(new("externalptr")))
})

test_that("GPU pointer remains valid through operations", {
  skip_if_no_gpu()

  gpu_df <- tbl_gpu(mtcars, lazy = FALSE)

  for (i in 1:5) {
    current <- gpu_df |>
      dplyr::filter(mpg > 10) |>
      dplyr::filter(mpg > 11) |>
      dplyr::filter(mpg > 12)
    expect_data_on_gpu(current)
  }
  expect_data_on_gpu(gpu_df)
})

test_that("GPU pointer is unique per allocation", {
  skip_if_no_gpu()

  gpu_df1 <- tbl_gpu(mtcars)
  gpu_df2 <- tbl_gpu(mtcars)
  gpu_df3 <- tbl_gpu(iris[, 1:4])

  expect_false(identical(gpu_df1$ptr, gpu_df2$ptr))
  expect_false(identical(gpu_df1$ptr, gpu_df3$ptr))
  expect_false(identical(gpu_df2$ptr, gpu_df3$ptr))

  expect_data_on_gpu(gpu_df1)
  expect_data_on_gpu(gpu_df2)
  expect_data_on_gpu(gpu_df3)
})

test_that("tbl_gpu creation does not keep data in R", {
  skip_if_no_gpu()

  df <- create_large_test_data(nrow = 50000, ncol = 10)
  original_size <- as.numeric(object.size(df))

  gpu_df <- tbl_gpu(df)
  gpu_size <- as.numeric(object.size(gpu_df))

  expect_true(gpu_size < original_size / 10,
              info = sprintf("GPU object (%s) should be much smaller than data (%s)",
                             format_bytes(gpu_size), format_bytes(original_size)))
})

test_that("Many small allocations don't leak memory", {
  skip_if_no_gpu()

  gc_gpu()
  before <- gpu_alloc_snapshot()

  for (i in 1:50) {
    local({
      expect_data_on_gpu(tbl_gpu(data.frame(x = runif(1000))))
    })
    if (i %% 10 == 0) gc_gpu()
  }

  gc_gpu()
  after <- gpu_alloc_snapshot()

  # the 50 tables hold 400 KB in all; less than half of that may remain
  expect_lt(after$used_memory - before$used_memory, 50 * 1000 * 8 * 0.5)
})

test_that("Large allocation followed by GC frees memory", {
  skip_if_no_gpu()
  skip_if_insufficient_gpu_memory(2 * 1024 * 1024 * 1024)  # Need 2GB free

  gc_gpu()
  before <- gpu_alloc_snapshot()

  local({
    gpu_df <- tbl_gpu(create_large_test_data(nrow = 1000000, ncol = 10))  # 80 MB
    expect_data_on_gpu(gpu_df)
    expect_gpu_memory_allocated(before, gpu_alloc_snapshot(), 50 * 1024 * 1024)
  })

  gc_gpu()
  after <- gpu_alloc_snapshot()

  expect_lt(after$used_memory - before$used_memory, 0.1 * 1000000 * 10 * 8)
})
