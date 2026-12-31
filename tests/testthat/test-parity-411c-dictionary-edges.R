# #411 (item 5): what test-parity-411c-factor-codes.R leaves out: footers that say the wrong
# thing about dictionaries, a damaged index, and factors without a value beside others.
# parquet_last_read()$dictionaries is described there.

fe_new <- function() package_version(cuplyr_build_versions()[["libcudf"]]) >= "26.10"

fe_read <- function(path) {
  invisible(parquet_last_read(reset = TRUE))
  x <- as.list(collect(read_parquet_gpu(path, lazy = FALSE)))
  list(data = x, dictionaries = parquet_last_read()$dictionaries)
}

# Replaces the one place where `from` is in the footer of a file.
fe_patch <- function(path, from, to) {
  b <- readBin(path, "raw", file.size(path))
  footer <- length(b) - 7L - sum(as.integer(b[length(b) - 7:4]) * 256^(0:3))
  at <- which(b == from[[1L]])
  at <- at[at >= footer]
  at <- at[at + length(from) - 1L <= length(b)]
  at <- at[vapply(at, function(i) identical(b[i + seq_along(from) - 1L], from), NA)]
  expect_length(at, 1L)
  b[at + seq_along(to) - 1L] <- to
  writeBin(b, path)
}

test_that("#411: a footer that is wrong about the encodings changes the route, not the values", {
  skip_if_no_gpu()
  # `encoding_stats` in the footer: page type 0 (a data page) and its encoding
  encoding <- function(e) as.raw(c(0x15, 0x00, 0x15, 2L * e))
  path <- withr::local_tempfile(fileext = ".parquet")

  # a dictionary that the footer calls PLAIN
  few <- data.frame(f = factor(rep_len(c("b", NA, "a"), 5000L), levels = c("a", "b")))
  write_parquet_gpu(tbl_gpu(few), path)
  expect_identical(fe_read(path)$dictionaries, as.integer(fe_new()))
  fe_patch(path, encoding(2L), encoding(0L))
  expect_identical(fe_read(path), list(data = as.list(few), dictionaries = 0L))

  # PLAIN values that the footer calls a dictionary: libcudf makes one
  many <- data.frame(f = factor(sprintf("%s%06d", strrep("long", 12), seq_len(30000L))))
  write_parquet_gpu(tbl_gpu(many), path)
  expect_identical(fe_read(path)$dictionaries, 0L)
  fe_patch(path, encoding(0L), encoding(2L))
  expect_identical(fe_read(path), list(data = as.list(many), dictionaries = as.integer(fe_new())))
})

test_that("#411: an index past the dictionary is an error", {
  skip_if_no_gpu()
  # three values in turn, two bits each, not compressed: the same three bytes over and over,
  # in runs of about a hundred bytes
  path <- withr::local_tempfile(fileext = ".parquet")
  d <- data.frame(f = factor(rep_len(c("a", "b", "c"), 3000L)))
  write_parquet_gpu(tbl_gpu(d), path, compression = "none")
  expect_identical(fe_read(path)$data, as.list(d))
  b <- readBin(path, "raw", file.size(path))
  n <- length(b)
  same <- rle(b[seq_len(n - 3L)] == b[4:n] & b[seq_len(n - 3L)] != b[2:(n - 2L)])
  run <- which(same$values & same$lengths > 50L)
  expect_gt(length(run), 0L)
  b[sum(same$lengths[seq_len(run[[1L]] - 1L)]) + 30L] <- as.raw(0xff)  # four times the index 3
  writeBin(b, path)
  for (lazy in c(FALSE, TRUE)) {
    expect_error(collect(read_parquet_gpu(path, lazy = lazy)), class = "cuplyr_error_parquet_invalid")
  }
  # and the session goes on
  write_parquet_gpu(tbl_gpu(d), path, compression = "none")
  expect_identical(fe_read(path)$data, as.list(d))
})

test_that("#411: a factor without a value in some row group keeps the whole read on strings", {
  skip_if_no_gpu()
  d <- data.frame(f = factor(rep_len(c("x", "y", NA), 4000L)), none = factor(rep(NA, 4000L), levels = c("u", "v")),
                  g = factor(rep(c("p", NA), each = 2000L), levels = c("q", "p")))
  path <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), path, row_group_size = 1000L)
  expect_identical(fe_read(path), list(data = as.list(d), dictionaries = 0L))
  # `g` is all NA in the last two of four row groups
  write_parquet_gpu(tbl_gpu(d[c("f", "g")]), path, row_group_size = 1000L)
  expect_identical(fe_read(path), list(data = as.list(d[c("f", "g")]), dictionaries = 0L))
  write_parquet_gpu(tbl_gpu(d["f"]), path, row_group_size = 1000L)
  expect_identical(fe_read(path), list(data = as.list(d["f"]), dictionaries = as.integer(fe_new())))
  write_parquet_gpu(tbl_gpu(d["none"]), path)
  expect_identical(fe_read(path), list(data = as.list(d["none"]), dictionaries = 0L))
})
