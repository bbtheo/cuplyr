# #414: parquet pages of the encoding BYTE_STREAM_SPLIT in which every value is missing.
#
# DuckDB writes doubles and floats that way with PARQUET_VERSION V2, and one page per column and row group; arrow
# does when it is asked to, for numbers, decimals, dates and times, and with many pages per row group. libcudf 26.06 to
# 26.12 take such a page for a damaged one (NVIDIA/cudf#25372, mended in 27.02), and the whole read failed.
#
# Fixtures:
#   duckdb_v2_no_doubles   DuckDB 2.0.1: a double `x` and a float `y`, ten rows, all missing
#   duckdb_v2_empty_group  three row groups of 2,048, 2,048 and 904 rows: `x` has no value in the second, `y` none in the
#                          first, `z` has all
#   split_empty_pages_*    arrow 24, every column but `id` in BYTE_STREAM_SPLIT: 180 rows in three row groups, pages of 10
#                          rows (_none: 7); rows 21 to 40 are missing, all of the second row group, and 3, 125 and 180.
#                          _v1 and _v2 are the versions of the data pages
# Damaged files are in test-parity-414-damage.R.

ep_arrow <- c("split_empty_pages_v1_none", "split_empty_pages_v1_snappy", "split_empty_pages_v1_gzip",
              "split_empty_pages_v2_snappy", "split_empty_pages_v2_zstd")

ep_known <- function() {
  i <- 1:180
  x <- list(f64 = i / 4, f32 = i / 4, i32 = i * 7L, i64 = i * 7, dec = i / 4, day = as.Date("2020-01-01") + i,
            ts = as.POSIXct("2020-01-01", tz = "UTC") + i)
  lapply(x, function(v) replace(v, c(3, 21:40, 61:120, 125, 180), NA))
}
ep_groups <- function() {
  i <- 0:4999
  v <- (i %% 50) / 4
  list(x = ifelse(i %in% 2048:4095, NA, v), y = ifelse(i < 2048 | i %% 7 == 0, NA, v), z = i %% 50)
}
# (the time zone a file says is not what these tests are about)
ep_plain <- function(data) {
  lapply(data, function(v) {
    if (!inherits(v, "POSIXct")) return(v)
    attr(v, "tzone") <- NULL
    as.numeric(v)
  })
}
ep_expect <- function(got, want, info = NULL) {
  if (!is.null(got$message)) return(fail(paste(info, got$message)))
  expect_equal(ep_plain(got$data), ep_plain(want), tolerance = 1e-12, info = info)
  # (an NA that came out as NaN would pass above)
  expect_identical(lapply(got$data, is.nan), lapply(want, is.nan), info = info)
}

test_that("a DuckDB file of doubles and floats that are all missing is read", {
  skip_if_no_gpu()
  f <- ph_file("duckdb_v2_no_doubles")
  none <- rep(NA_real_, 10)
  for (lazy in c(FALSE, TRUE)) {
    for (threads in c(0, 1, 4)) {
      got <- ph_read(f, threads = threads, lazy = lazy)
      expect_identical(got$data, list(x = none, y = none), info = paste(lazy, threads))
    }
  }
  expect_identical(ph_read(f, columns = "y")$data, list(y = none))
  expect_identical(ph_read(c(f, f), lazy = TRUE)$data, list(x = c(none, none), y = c(none, none)))
})

test_that("the files of the issue are read, whatever DuckDB compresses them with", {
  skip_if_no_gpu()
  for (codec in c("snappy", "uncompressed", "gzip", "zstd")) {
    how <- sprintf(", PARQUET_VERSION V2, COMPRESSION %s", codec)
    for (type in c("DOUBLE", "FLOAT")) {
      f <- ph_duck(sprintf("SELECT CAST(NULL AS %s) AS x FROM range(10)", type), how)
      expect_identical(ph_read(f)$data, list(x = rep(NA_real_, 10)), info = paste(codec, type))
    }
    # the first of three row groups has none
    f <- ph_duck("SELECT CASE WHEN i >= 122880 THEN i / 4 END AS x FROM range(250000) r(i)", how)
    for (threads in c(0, 4)) {
      expect_identical(ph_read(f, threads = threads)$data, list(x = c(rep(NA_real_, 122880), 122880:249999 / 4)), info = codec)
    }
  }
})

test_that("a row group without a value leaves the others what they are", {
  skip_if_no_gpu()
  f <- ph_file("duckdb_v2_empty_group")
  want <- ep_groups()
  for (mode in c("rule", "all", "rewrite")) {
    for (threads in c(0, 1, 4)) {
      for (lazy in c(FALSE, TRUE)) ep_expect(ph_read(f, mode, threads, lazy = lazy), want, paste(mode, threads, lazy))
    }
  }
  ep_expect(ph_read(f, columns = c("z", "x")), want[c("z", "x")])
  ep_expect(ph_read(c(f, ph_file("duckdb_v2_empty_group"))), lapply(want, rep, 2))
})

test_that("single pages without a value are read, for every type, codec and page version", {
  skip_if_no_gpu()
  want <- c(list(id = 1:180), ep_known())
  for (name in ep_arrow) {
    for (mode in c("rule", "all", "rewrite")) {
      for (threads in c(0, 4)) ep_expect(ph_read(ph_file(name), mode, threads), want, paste(name, mode, threads))
    }
    # alone, so that no other column brings the page's row group to the host
    for (col in names(want)) ep_expect(ph_read(ph_file(name), threads = 0, columns = col), want[col], paste(name, col))
  }
  ep_expect(ph_read(ph_file(ep_arrow), lazy = TRUE), lapply(want, rep, length(ep_arrow)))
})

test_that("rows by position, previews and filters read such files", {
  skip_if_no_gpu()
  files <- c(ph_file("split_empty_pages_v1_snappy"), ph_file("split_empty_pages_v2_zstd"))
  want <- as.data.frame(lapply(c(list(id = 1:180), ep_known()), rep, 2))
  rows_are <- function(query, rows, paths = files, from = want, info = NULL) {
    at <- as.list(from[rows, , drop = FALSE])
    for (threads in c(0, 4)) ep_expect(ph_read(paths, threads = threads, lazy = TRUE, query = query), at, paste(info, threads))
  }
  withr::defer(parquet_rows_route("rule"))
  for (route in c("rule", "pages", "groups")) {
    parquet_rows_route(route)
    rows_are(function(t) head(t, 30), 1:30, info = route)
    rows_are(function(t) tail(t, 70), 291:360, info = route)
    rows_are(function(t) slice(t, 65:70), 65:70, info = route)
    rows_are(function(t) slice(t, c(2, 22, 100, 126, 260, 359)), c(2, 22, 100, 126, 260, 359), info = route)
  }
  parquet_rows_route("rule")
  # a condition that the reader gets, on another column and on the one with the pages
  rows_are(function(t) filter(t, id > 50L, id <= 125L), which(want$id > 50 & want$id <= 125))
  rows_are(function(t) filter(t, id <= 60L), which(want$id <= 60))
  rows_are(function(t) filter(t, i32 > 200L), which(want$i32 > 200))
  rows_are(function(t) filter(t, day >= as.Date("2020-05-01")), which(want$day >= as.Date("2020-05-01")))
  rows_are(function(t) filter(t, is.na(f64)), which(is.na(want$f64)))
  rows_are(function(t) filter(t, f64 > 10), which(want$f64 > 10))

  f <- ph_file("duckdb_v2_empty_group")
  groups <- as.data.frame(ep_groups())
  rows_are(function(t) slice(t, 2040:2060), 2040:2060, f, groups)
  rows_are(function(t) filter(t, is.na(x), z == 3), which(is.na(groups$x) & groups$z == 3), f, groups)
  expect_output(print(read_parquet_gpu(f, lazy = TRUE)), "NA")
  expect_output(print(read_parquet_gpu(files, lazy = TRUE)), "f64")
  expect_identical(
    as.data.frame(collect(summarise(read_parquet_gpu(f, lazy = TRUE), n = n(), x = sum(x, na.rm = TRUE), none = sum(is.na(y))))),
    data.frame(n = 5000L, x = sum(groups$x, na.rm = TRUE), none = sum(is.na(groups$y)))
  )
})

test_that("a filter that can't leave row groups out reads the pages in all of them", {
  skip_if_no_gpu()
  # No statistics for `id` in the first row group, as in a file put together by two writers: libcudf then uses those of no
  # row group. (Their field gets an id that no reader knows.)
  want <- as.data.frame(c(list(id = 1:180), ep_known()))
  for (name in c("split_empty_pages_v2_snappy", "split_empty_pages_v1_none")) {
    b <- ph_bytes(name)
    n <- length(b)
    foot <- ph_struct(b, n - 7 - sum(as.integer(b[n - 7:4]) * 256^(0:3)))$fields
    group <- ph_struct(b, ph_list(b, foot[["4"]][["from"]])$items[1])$fields
    chunk <- ph_struct(b, ph_list(b, group[["1"]][["from"]])$items[1])$fields
    at <- ph_struct(b, chunk[["3"]][["from"]])$fields[["12"]][["from"]] - 1
    expect_identical(as.integer(b[at]) %% 16L, 12L)
    b[at] <- as.raw(0xFC)
    f <- withr::local_tempfile(fileext = ".parquet")
    writeBin(b, f)
    for (threads in c(0, 4)) {
      info <- paste(name, threads)
      ep_expect(ph_read(f, threads = threads, lazy = TRUE, query = function(t) filter(t, id <= 10L)), as.list(want[1:10, ]), info)
      ep_expect(ph_read(f, threads = threads, lazy = TRUE, query = function(t) filter(t, id > 125L)), as.list(want[126:180, ]), info)
      ep_expect(ph_read(c(ph_file(name), f), threads = threads, lazy = TRUE, query = function(t) filter(t, id > 125L)),
                as.list(want[rep(126:180, 2), ]), info)
    }
  }
})

test_that("only column chunks with such a page go through the host for it", {
  skip_if_no_gpu()
  skip_if(!grepl("^26[.](06|08|10|12)[.]", cuplyr_build_versions()[["libcudf"]]), "this libcudf reads such pages itself")
  # with the option at 0 the host takes what it has to
  chunks <- function(name, ...) ph_read(ph_file(name), threads = 0, ...)$chunks
  expect_identical(chunks("duckdb_v2_empty_group", columns = "z"), 0L)
  expect_identical(chunks("duckdb_v2_empty_group"), 2L)
  expect_identical(chunks("split_empty_pages_v2_snappy", columns = "f64"), 2L)  # (not the third row group)
  expect_identical(chunks("split_empty_pages_v2_snappy", columns = "id"), 0L)
  expect_identical(chunks("split_empty_pages_v2_snappy", columns = c("id", "f64"), lazy = TRUE, query = function(t) filter(t, id > 120L)), 0L)
})

test_that("with a codec that the host doesn't have the error names the column and a way around it", {
  skip_if_no_gpu()
  f <- ph_file("split_empty_pages_v1_lz4")
  for (threads in c(0, 4)) {
    got <- ph_read(f, threads = threads, columns = c("id", "f64"))
    if (is.null(got$message)) {  # (a libcudf that reads such pages)
      ep_expect(got, c(list(id = 1:180), ep_known()["f64"]))
      next
    }
    expect_identical(got$class, "cuplyr_error_parquet_invalid")
    expect_match(got$message, "f64", fixed = TRUE)
    expect_match(got$message, "BYTE_STREAM_SPLIT", fixed = TRUE)
    expect_match(got$message, "columns", fixed = TRUE)
    expect_match(got$message, "snappy", ignore.case = TRUE)
  }
  expect_identical(ph_read(f, columns = "id")$data, list(id = 1:180))
})
