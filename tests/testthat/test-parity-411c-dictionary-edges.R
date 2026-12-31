# #411 (item 5): what test-parity-411c-factor-codes.R leaves out: footers that say the wrong
# thing about dictionaries, a damaged index, factors without a value in a row group, files of other
# writers, version 2 pages, a page index, and a file that changed after it was opened.
# parquet_last_read()$dictionaries and parquet_dictionary_rows() are described there.

fe_new <- function() package_version(cuplyr_build_versions()[["libcudf"]]) >= "26.10"

# Small tables take the route as well.
fe_always <- function(envir = parent.frame()) {
  old <- parquet_dictionary_rows(0)
  withr::defer(parquet_dictionary_rows(old), envir = envir)
}

fe_read <- function(path, ...) {
  invisible(parquet_last_read(reset = TRUE))
  x <- as.list(collect(read_parquet_gpu(path, ..., lazy = FALSE)))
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

# The bytes `b` of a file whose footer has no key-values, with the levels `lv` of its text column `col` put
# into it. That is field 5, and goes in front of field 6, the string that names the writer.
fe_levels <- function(b, col, lv, writer) {
  n <- length(b)
  footer <- n - 8L - sum(as.integer(b[n - 7:4]) * 256^(0:3))
  f <- b[(footer + 1L):(n - 8L)]
  at <- grepRaw(writer, f, fixed = TRUE, all = TRUE) - 2L  # (its field header and its length)
  stopifnot(length(at) == 1L, f[at] == as.raw(0x28))
  string <- function(x) c(as.raw(c(0x18, length(x))), x)  # (shorter than 128 bytes)
  kv <- c(as.raw(c(0x19, 0x1c)), string(charToRaw(paste0("cuplyr.levels.", col))),
          string(charToRaw(enc2utf8(parquet_encode_netstrings(lv)))), as.raw(0))
  f <- c(f[seq_len(at - 1L)], kv, as.raw(0x18), f[(at + 1L):length(f)])
  c(b[seq_len(footer)], f, writeBin(length(f), raw(), endian = "little"), charToRaw("PAR1"))
}

test_that("#411: a footer that is wrong about the encodings changes the route, not the values", {
  skip_if_no_gpu()
  fe_always()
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

  # a chunk that has fewer or more values than its row group has rows, by the footer
  write_parquet_gpu(tbl_gpu(few), path, row_group_size = 5000L)
  b <- readBin(path, "raw", file.size(path))
  for (values in c(4999, 5000, 5001)) {
    writeBin(ph_set(b, ph_places(b)[["num_values"]], values), path)
    expect_identical(fe_read(path), list(data = as.list(few), dictionaries = if (values == 5000) as.integer(fe_new()) else 0L),
                     info = values)
  }
})

test_that("#411: an index past the dictionary is an error", {
  skip_if_no_gpu()
  fe_always()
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
  fe_always()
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

test_that("#411: a factor in a file that libcudf didn't write, or in version 2 pages, is read as strings", {
  skip_if_no_gpu()
  fe_always()
  # (the header of a version 2 page can name fewer values than rows, which libcudf doesn't check before it follows
  # the indices)
  # arrow's version 2 pages. When arrow writes a cuplyr file anew it keeps the levels in the footer, and it calls every
  # data page version 1 (page type 0) in `encoding_stats`; the fixture says 3
  b <- readBin(pq_fixture("arrow_layout_zstd_v2.parquet"), "raw", 1e6)
  text <- collect(read_parquet_gpu(pq_fixture("arrow_layout_zstd_v2.parquet"), columns = "f"))$f
  lv <- unique(text[!is.na(text)])
  b <- fe_levels(b, "f", lv, "parquet-cpp-arrow version")
  want <- list(data = list(f = factor(text, levels = lv)), dictionaries = 0L)
  path <- withr::local_tempfile(fileext = ".parquet")
  arrow <- b
  for (e in c(0L, 8L)) {  # PLAIN, RLE_DICTIONARY
    for (at in grepRaw(as.raw(c(0x15, 0x06, 0x15, 2L * e)), b, fixed = TRUE, all = TRUE)) arrow[at + 1L] <- as.raw(0)
  }
  expect_gt(sum(arrow != b), 0L)
  writeBin(arrow, path)
  expect_identical(fe_read(path, columns = "f"), want)
  # the same pages under libcudf's name, by their type
  name <- charToRaw("cudf version 26.10.02    ")
  at <- grepRaw("parquet-cpp-arrow version", b, fixed = TRUE)
  b[at + seq_along(name) - 1L] <- name
  writeBin(b, path)
  expect_identical(fe_read(path, columns = "f"), want)

  # a file of cuplyr under another name; one such file among several is enough
  d <- data.frame(f = factor(rep_len(c("b", NA, "a"), 3000L), levels = c("a", "b")))
  own <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), own)
  file.copy(own, path, overwrite = TRUE)
  fe_patch(path, charToRaw("cudf version"), charToRaw("cuDF version"))
  expect_identical(fe_read(own), list(data = as.list(d), dictionaries = as.integer(fe_new())))
  expect_identical(fe_read(path), list(data = as.list(d), dictionaries = 0L))
  expect_identical(fe_read(c(own, path)), list(data = as.list(d[c(1:3000, 1:3000), , drop = FALSE]), dictionaries = 0L))
})

test_that("#411: factors come as dictionaries from a file with a page index", {
  skip_if_no_gpu()
  fe_always()
  # libcudf's file with an index, and the levels of its text column put in the footer
  fixture <- pq_fixture("page_index_full.parquet")
  text <- collect(read_parquet_gpu(fixture, columns = "s"))$s
  lv <- rev(sort(unique(text[!is.na(text)])))
  path <- withr::local_tempfile(fileext = ".parquet")
  writeBin(fe_levels(readBin(fixture, "raw", 1e6), "s", lv, "cudf version"), path)
  expect_identical(fe_read(path, columns = "s"),
                   list(data = list(s = factor(text, levels = lv)), dictionaries = as.integer(fe_new())))
})

test_that("#411: levels that change after a lazy open are the same error", {
  skip_if_no_gpu()
  fe_always()
  d <- data.frame(f = factor(rep_len(c("b", NA, "a"), 3000L), levels = c("a", "b")))
  path <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), path)
  lazy <- read_parquet_gpu(path, lazy = TRUE)
  expect_identical(as.list(collect(lazy)), as.list(d))
  expect_identical(parquet_last_read()$dictionaries, as.integer(fe_new()))
  levels(d$f) <- c("a", "c")
  write_parquet_gpu(tbl_gpu(d), path)
  err <- expect_error(collect(lazy), class = "cuplyr_error_parquet_schema_changed")
  expect_match(conditionMessage(err), "the factor levels or time zones stored in the footer changed")
  expect_identical(fe_read(path)$data, as.list(d))
})

test_that("#411: text that the host doesn't rewrite after all comes as dictionaries", {
  skip_if_no_gpu()
  fe_always()
  withr::local_options(cuplyr.parquet_host_threads = 4)
  old <- parquet_host_pages("rewrite")
  on.exit(parquet_host_pages(old), add = TRUE)
  # a few bytes that stand for 100 MB of text: the rewriting is given up, and the file's dictionary stays
  n <- 300000L
  long <- factor(rep_len(c("a", "b", NA), n), labels = paste0(strrep("long", 125), 1:2))
  short <- factor(rep_len(c("x", NA, "y"), n))
  path <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(data.frame(long = long, short = short)), path)
  expect_identical(fe_read(path, columns = "long"), list(data = list(long = long), dictionaries = as.integer(fe_new())))
  expect_identical(parquet_last_read()$host_text, 0L)
  # one column that is rewritten is enough for strings
  expect_identical(fe_read(path), list(data = list(long = long, short = short), dictionaries = 0L))
  expect_identical(parquet_last_read()$host_text, 1L)
})

test_that("#411: a read that starts again without the host decides anew", {
  skip_if_no_gpu()
  fe_always()
  withr::local_options(cuplyr.parquet_host_threads = 4)
  old <- parquet_host_pages("rewrite")
  on.exit(parquet_host_pages(old), add = TRUE)
  on.exit(gpu_oom_inject(0L), add = TRUE)
  d <- data.frame(f = factor(rep_len(c("b", NA, "a"), 30000L), levels = c("a", "b")))
  path <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(d), path)
  expect_identical(fe_read(path), list(data = as.list(d), dictionaries = 0L))
  # an allocation that fails while the host has text to rewrite
  gpu_oom_inject(1L)
  got <- fe_read(path)
  gpu_oom_inject(0L)
  expect_identical(got, list(data = as.list(d), dictionaries = as.integer(fe_new())))
  expect_identical(parquet_last_read()$host_text, 0L)
})
