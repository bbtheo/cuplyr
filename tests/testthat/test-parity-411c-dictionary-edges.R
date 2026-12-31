# #411 (item 5): what test-parity-411c-factor-codes.R leaves out: footers that say the wrong
# thing about dictionaries, a damaged index, factors without a value in a row group, and version 2 pages.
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
  expect_identical(fe_read(path), list(data = as.list(d), dictionaries = as.integer(fe_new())))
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

test_that("#411: a factor in version 2 data pages is read as strings", {
  skip_if_no_gpu()
  # (their header can name fewer values than rows, which libcudf doesn't check before it follows the indices)
  # arrow's file with the levels of its text column `f`, a dictionary, put in the footer: field 5 of it, which is
  # missing, in front of field 6, the string that names the writer
  b <- readBin(pq_fixture("arrow_layout_zstd_v2.parquet"), "raw", 1e6)
  text <- collect(read_parquet_gpu(pq_fixture("arrow_layout_zstd_v2.parquet"), columns = "f"))$f
  lv <- unique(text[!is.na(text)])
  n <- length(b)
  footer <- n - 8L - sum(as.integer(b[n - 7:4]) * 256^(0:3))
  f <- b[(footer + 1L):(n - 8L)]
  writer <- which(f == as.raw(0x28))
  writer <- writer[vapply(writer, function(i) identical(f[i + 2:8], charToRaw("parquet")), NA)]
  expect_length(writer, 1L)
  string <- function(x) c(as.raw(c(0x18, length(x))), x)  # (shorter than 128 bytes)
  kv <- c(as.raw(c(0x19, 0x1c)), string(charToRaw("cuplyr.levels.f")),
          string(charToRaw(enc2utf8(parquet_encode_netstrings(lv)))), as.raw(0))
  f <- c(f[seq_len(writer - 1L)], kv, as.raw(0x18), f[(writer + 1L):length(f)])
  path <- withr::local_tempfile(fileext = ".parquet")
  writeBin(c(b[seq_len(footer)], f, writeBin(length(f), raw(), endian = "little"), charToRaw("PAR1")), path)
  invisible(parquet_last_read(reset = TRUE))
  expect_identical(collect(read_parquet_gpu(path, columns = "f", lazy = FALSE))$f, factor(text, levels = lv))
  expect_identical(parquet_last_read()$dictionaries, 0L)
})
