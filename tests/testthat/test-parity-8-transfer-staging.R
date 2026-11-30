# Faster transfers between R and the GPU (#8): the pinned staging pool.
#
# Uploads and downloads go through a small, bounded pool of pinned host
# buffers. Internal hooks (not exported):
#   gpu_transfer_staging_info()      list(chunk_bytes, buffers, pinned_bytes):
#                                    the chunk size in use and the pinned host
#                                    memory the transfer layer holds right now
#   gpu_transfer_set_chunk_bytes(b)  set the chunk size (bytes) for later
#                                    transfers; returns the previous size
#   gpu_transfer_release_staging()   free every pinned buffer now; returns the
#                                    bytes freed (invisibly)
# The pool never pins a whole column or data frame: whatever the table size,
# the pinned memory held stays under a fixed bound.

p8s_bound <- 256 * 2^20

p8s_df <- function(n, seed = 1L) {
  set.seed(seed)
  data.frame(
    i = replace(sample.int(1e6, n, replace = TRUE), sample.int(n, 10), NA),
    x = replace(runif(n), sample.int(n, 10), NA),
    l = sample(c(TRUE, FALSE, NA), n, replace = TRUE),
    d = as.Date("2000-01-01") + sample.int(9000L, n, replace = TRUE),
    s = sample(c("a", "bb", "", NA), n, replace = TRUE),
    stringsAsFactors = FALSE
  )
}

test_that("the staging hooks report and set the chunk size", {
  skip_if_no_gpu()
  info <- gpu_transfer_staging_info()
  expect_type(info, "list")
  expect_true(all(c("chunk_bytes", "buffers", "pinned_bytes") %in% names(info)))
  expect_true(is.numeric(info$chunk_bytes) && info$chunk_bytes >= 4096)
  expect_true(info$pinned_bytes >= 0 && info$pinned_bytes <= p8s_bound)

  old <- gpu_transfer_set_chunk_bytes(8192)
  on.exit(gpu_transfer_set_chunk_bytes(old), add = TRUE)
  expect_equal(old, info$chunk_bytes)
  expect_equal(gpu_transfer_staging_info()$chunk_bytes, 8192)
  expect_equal(gpu_transfer_set_chunk_bytes(old), 8192)
  expect_equal(gpu_transfer_staging_info()$chunk_bytes, old)
})

test_that("a chunk size below the minimum or not a number is refused", {
  skip_if_no_gpu()
  before <- gpu_transfer_staging_info()$chunk_bytes
  expect_error(gpu_transfer_set_chunk_bytes(16))
  expect_error(gpu_transfer_set_chunk_bytes(NA_real_))
  expect_error(gpu_transfer_set_chunk_bytes("big"))
  expect_equal(gpu_transfer_staging_info()$chunk_bytes, before)
})

test_that("pinned staging memory stays bounded for a large table", {
  skip_if_no_gpu()
  df <- p8s_df(2000003L, seed = 2L)
  gt <- tbl_gpu(df, lazy = FALSE)
  expect_lte(gpu_transfer_staging_info()$pinned_bytes, p8s_bound)
  out <- collect(gt)
  expect_lte(gpu_transfer_staging_info()$pinned_bytes, p8s_bound)
  expect_identical(as.data.frame(out), df)

  # With a small chunk, a few chunks' worth is all that is ever pinned, never a
  # whole column (the double column alone is 16 MB).
  old <- gpu_transfer_set_chunk_bytes(65536)
  on.exit(gpu_transfer_set_chunk_bytes(old), add = TRUE)
  gt <- tbl_gpu(df, lazy = FALSE)
  info <- gpu_transfer_staging_info()
  expect_gt(info$buffers, 0)
  expect_lte(info$pinned_bytes, 8 * 65536 + 4096)
  out <- collect(gt)
  expect_lte(gpu_transfer_staging_info()$pinned_bytes, 8 * 65536 + 4096)
  expect_identical(as.data.frame(out), df)
})

test_that("small transfers do not allocate the staging pool", {
  skip_if_no_gpu()
  gpu_transfer_release_staging()
  small <- data.frame(x = c(1.5, NA, 3), i = c(1L, NA, 3L), s = c("a", NA, "c"),
                      d = as.Date(c("2020-01-01", NA, "2021-06-30")),
                      f = factor(c("u", "v", NA)), stringsAsFactors = FALSE)
  gt <- tbl_gpu(small, lazy = FALSE)
  out <- collect(gt)
  expect_identical(as.data.frame(out), small)
  invisible(collect(dplyr::filter(gt, i %in% c(1L, 3L), s %in% c("a", "z"))))
  info <- gpu_transfer_staging_info()
  expect_equal(info$buffers, 0)
  expect_equal(info$pinned_bytes, 0)
})

test_that("releasing the staging pool frees it and later transfers rebuild it", {
  skip_if_no_gpu()
  df <- p8s_df(300001L, seed = 3L)
  invisible(collect(tbl_gpu(df, lazy = FALSE)))
  gpu_transfer_release_staging()
  info <- gpu_transfer_staging_info()
  expect_equal(info$pinned_bytes, 0)
  expect_equal(info$buffers, 0)
  # a second release is a no-op
  expect_equal(gpu_transfer_release_staging(), 0)

  out <- collect(tbl_gpu(df, lazy = FALSE))
  expect_identical(as.data.frame(out), df)
  expect_lte(gpu_transfer_staging_info()$pinned_bytes, p8s_bound)
})

test_that("changing the chunk size between transfers keeps results exact", {
  skip_if_no_gpu()
  df <- p8s_df(100001L, seed = 4L)
  old <- gpu_transfer_staging_info()$chunk_bytes
  on.exit(gpu_transfer_set_chunk_bytes(old), add = TRUE)
  gt <- NULL
  for (b in c(4096, 1e6, 12288, old)) {
    gpu_transfer_set_chunk_bytes(b)
    # upload with one size, collect with the next
    if (!is.null(gt)) expect_identical(as.data.frame(collect(gt)), df)
    gt <- tbl_gpu(df, lazy = FALSE)
  }
  expect_identical(as.data.frame(collect(gt)), df)
})

test_that("an upload that fails part-way leaves the transfer layer usable", {
  skip_if_no_gpu()
  n <- 200001L
  df <- p8s_df(n, seed = 5L)
  bad <- "\xff\xfe"
  Encoding(bad) <- "bytes"
  df$s[n] <- bad
  old <- gpu_transfer_set_chunk_bytes(4096)
  on.exit(gpu_transfer_set_chunk_bytes(old), add = TRUE)
  expect_error(tbl_gpu(df, lazy = FALSE), "bytes")
  expect_lte(gpu_transfer_staging_info()$pinned_bytes, p8s_bound)

  df$s[n] <- "ok"
  out <- collect(tbl_gpu(df, lazy = FALSE))
  expect_identical(as.data.frame(out), df)
})

test_that("transfers are exact under the pool and plain cuda memory resources", {
  skip_if_no_gpu()
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = TRUE)
  for (res in c("pool", "cuda")) {
    got <- gpu_child_r(
      function(root, load, res) {
        load(root)
        stopifnot(identical(gpu_memory_state()$resource, res))
        set.seed(9)
        n <- 250007L
        df <- data.frame(
          i = replace(sample.int(1e6, n, replace = TRUE), c(1L, n), NA),
          x = replace(runif(n), 77L, NA),
          l = sample(c(TRUE, FALSE, NA), n, replace = TRUE),
          d = as.Date("2000-01-01") + sample.int(9000L, n, replace = TRUE),
          p = as.POSIXct("2010-01-01", tz = "UTC") + sample.int(1e8, n, replace = TRUE),
          s = sample(c("a", "bb", "", NA), n, replace = TRUE),
          stringsAsFactors = FALSE
        )
        out <- list()
        for (bytes in c(4096, NA)) {
          if (!is.na(bytes)) old <- gpu_transfer_set_chunk_bytes(bytes)
          gt <- tbl_gpu(df, lazy = FALSE)
          back <- as.data.frame(dplyr::collect(gt))
          s <- dplyr::collect(dplyr::summarise(gt, sx = sum(x, na.rm = TRUE),
                                               si = sum(as.double(i), na.rm = TRUE)))
          m <- as.data.frame(dplyr::collect(dplyr::mutate(gt, y = x + i)))
          out[[length(out) + 1L]] <- list(
            same = identical(back, df),
            sum_ok = isTRUE(all.equal(s$sx, sum(df$x, na.rm = TRUE))) &&
              isTRUE(all.equal(s$si, sum(as.double(df$i), na.rm = TRUE))),
            mut_ok = identical(m$y, df$x + df$i),
            pinned = gpu_transfer_staging_info()$pinned_bytes
          )
          if (!is.na(bytes)) gpu_transfer_set_chunk_bytes(old)
        }
        out
      },
      args = list(root = root, load = cuplyr_child_loader(), res = res),
      env = c(CUPLYR_MEMORY_RESOURCE = res)
    )
    for (g in got) {
      expect_true(g$same, info = res)
      expect_true(g$sum_ok, info = res)
      expect_true(g$mut_ok, info = res)
      expect_lte(g$pinned, p8s_bound)
    }
  }
})
