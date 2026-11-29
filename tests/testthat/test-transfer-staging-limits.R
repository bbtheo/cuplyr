# The staging pool when it cannot have its usual four buffers (#8). A host short
# of pinned memory must still transfer: a strings upload holds two buffers at
# once (characters and offsets) and a download holds up to four, so a pool
# capped at one buffer is the harshest case. gpu_transfer_set_max_buffers(n) is
# the internal test hook that caps it (it frees the pool and returns the old cap).

p8l_df <- function(n, seed = 1L) {
  set.seed(seed)
  data.frame(
    i = replace(sample.int(1e6, n, replace = TRUE), sample.int(n, 10), NA),
    x = replace(runif(n), sample.int(n, 10), NA),
    l = sample(c(TRUE, FALSE, NA), n, replace = TRUE),
    s = replace(paste0("k", sample.int(3000L, n, replace = TRUE)), sample.int(n, 50), NA),
    long = replace(strrep("abcdefghij", sample.int(8L, n, replace = TRUE)), sample.int(n, 20), NA),
    stringsAsFactors = FALSE
  )
}

test_that("the buffer cap hook validates its argument and restores", {
  skip_if_no_gpu()
  old <- gpu_transfer_set_max_buffers(2)
  on.exit(gpu_transfer_set_max_buffers(old), add = TRUE)
  expect_equal(gpu_transfer_set_max_buffers(1), 2)
  expect_equal(gpu_transfer_set_max_buffers(old), 1)
  expect_error(gpu_transfer_set_max_buffers(0))
  expect_error(gpu_transfer_set_max_buffers(5))
  expect_error(gpu_transfer_set_max_buffers(NA_real_))
  expect_error(gpu_transfer_set_max_buffers("one"))
})

test_that("a pool capped at one buffer still uploads and collects every type", {
  skip_if_no_gpu()
  df <- p8l_df(60000L)
  old_cap <- gpu_transfer_set_max_buffers(1)
  old_chunk <- gpu_transfer_set_chunk_bytes(4096)
  on.exit({
    gpu_transfer_set_chunk_bytes(old_chunk)
    gpu_transfer_set_max_buffers(old_cap)
  }, add = TRUE)

  gt <- tbl_gpu(df, lazy = FALSE)
  info <- gpu_transfer_staging_info()
  expect_lte(info$buffers, 1)
  expect_identical(as.data.frame(collect(gt)), df)
  expect_lte(gpu_transfer_staging_info()$buffers, 1)

  # the default chunk size too
  gpu_transfer_set_chunk_bytes(old_chunk)
  gt <- tbl_gpu(df, lazy = FALSE)
  expect_lte(gpu_transfer_staging_info()$buffers, 1)
  expect_identical(as.data.frame(collect(gt)), df)
})

test_that("a pool capped at two buffers matches the full pool", {
  skip_if_no_gpu()
  df <- p8l_df(60000L, seed = 2L)
  old_cap <- gpu_transfer_set_max_buffers(2)
  old_chunk <- gpu_transfer_set_chunk_bytes(8192)
  on.exit({
    gpu_transfer_set_chunk_bytes(old_chunk)
    gpu_transfer_set_max_buffers(old_cap)
  }, add = TRUE)
  expect_identical(as.data.frame(collect(tbl_gpu(df, lazy = FALSE))), df)
  expect_lte(gpu_transfer_staging_info()$buffers, 2)
})

test_that("pinned_bytes counts the slack of every buffer", {
  skip_if_no_gpu()
  df <- p8l_df(60000L, seed = 3L)
  old_chunk <- gpu_transfer_set_chunk_bytes(16384)
  on.exit(gpu_transfer_set_chunk_bytes(old_chunk), add = TRUE)
  gt <- tbl_gpu(df, lazy = FALSE)
  info <- gpu_transfer_staging_info()
  expect_gt(info$buffers, 0)
  expect_equal(info$pinned_bytes, info$buffers * (16384 + 16))
})
