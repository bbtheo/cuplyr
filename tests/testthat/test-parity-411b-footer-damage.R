# #411 (items 3 and 4): the host route rewrites a column chunk's footer entry, so an entry that
# makes no sense must reach libcudf as it is: the same error or the same rows as with the option
# at 0. Every numeric field of the entry, of its row group and of its page counts is set to
# values it can't have.
#
# The footer is parsed and written here, so that a value may take more bytes than it had.

# The fields of the thrift struct (compact protocol) at byte `at` (1-based) of `b`: `id`, `type`,
# and where the value begins and ends. The value of a list or struct is parsed on request.
fd_varint <- function(b, at) {
  v <- 0
  k <- 0
  repeat {
    x <- as.integer(b[at + k])
    v <- v + (x %% 128) * 2^(7 * k)
    k <- k + 1
    if (x < 128) break
  }
  c(v, at + k)
}
fd_end <- function(b, at, type) {
  switch(as.character(type),
    `1` = , `2` = at, `3` = at + 1, `4` = , `5` = , `6` = fd_varint(b, at)[2], `7` = at + 8,
    `8` = sum(fd_varint(b, at)), `9` = , `10` = {
      l <- fd_list(b, at)
      l$end
    },
    `12` = {
      s <- fd_struct(b, at)
      s$end
    }, stop("type ", type)
  )
}
fd_struct <- function(b, at) {
  id <- 0
  fields <- list()
  while (b[at] != as.raw(0)) {
    h <- as.integer(b[at])
    at <- at + 1
    if (h %/% 16 > 0) {
      id <- id + h %/% 16
    } else {
      v <- fd_varint(b, at)
      id <- v[1] / 2
      at <- v[2]
    }
    end <- fd_end(b, at, h %% 16)
    fields[[as.character(id)]] <- c(type = h %% 16, from = at, to = end)
    at <- end
  }
  list(fields = fields, end = at + 1)
}
fd_list <- function(b, at) {
  h <- as.integer(b[at])
  n <- h %/% 16
  at <- at + 1
  if (n == 15) {
    v <- fd_varint(b, at)
    n <- v[1]
    at <- v[2]
  }
  items <- numeric()
  for (i in seq_len(n)) {
    items[i] <- at
    at <- fd_end(b, at, if (h %% 16 <= 2) 3 else h %% 16)
  }
  list(items = items, end = at)
}
# An i32 or i64 as a zigzag varint, for whole numbers up to 2^52.
fd_number <- function(v) {
  z <- if (v < 0) -2 * v - 1 else 2 * v
  out <- raw()
  repeat {
    out <- c(out, as.raw(z %% 128 + if (z >= 128) 128 else 0))
    z <- z %/% 128
    if (z == 0) return(out)
  }
}

# The numbers of a file's footer that a read may go by: for column `col` of row group `rg`, a
# named list of the places of their values.
fd_places <- function(b, rg = 1L, col = 1L) {
  n <- length(b)
  foot <- fd_struct(b, n - 7 - sum(as.integer(b[n - 7:4]) * 256^(0:3)))$fields
  group <- fd_struct(b, fd_list(b, foot[["4"]][["from"]])$items[rg])$fields
  chunk <- fd_struct(b, fd_list(b, group[["1"]][["from"]])$items[col])$fields
  meta <- fd_struct(b, chunk[["3"]][["from"]])$fields
  out <- list(
    num_values = meta[["5"]], total_uncompressed_size = meta[["6"]], total_compressed_size = meta[["7"]],
    data_page_offset = meta[["9"]], index_page_offset = meta[["10"]], dictionary_page_offset = meta[["11"]],
    codec = meta[["4"]], file_offset = chunk[["2"]], offset_index_offset = chunk[["4"]],
    offset_index_length = chunk[["5"]], column_index_offset = chunk[["6"]], column_index_length = chunk[["7"]],
    group_rows = group[["3"]], group_bytes = group[["2"]], group_offset = group[["5"]], group_compressed = group[["6"]]
  )
  if (!is.null(meta[["13"]])) {
    for (i in fd_list(b, meta[["13"]][["from"]])$items) {
      out[[paste0("page_count_", i)]] <- fd_struct(b, i)$fields[["3"]]
    }
  }
  Filter(Negate(is.null), out)
}
# `b` with the number at `place` replaced, and the footer's length with it.
fd_set <- function(b, place, value) {
  new <- fd_number(value)
  n <- length(b)
  size <- sum(as.integer(b[n - 7:4]) * 256^(0:3)) + length(new) - (place[["to"]] - place[["from"]])
  c(b[seq_len(place[["from"]] - 1)], new, b[place[["to"]]:(n - 8)], as.raw(size %/% 256^(0:3) %% 256), b[n - 3:0])
}
fd_values <- function(field, size) {
  if (field == "codec") c(3, 7, 99, -1) else c(-5, 0, 1, size + 1000, 2^31, 2^45)
}

fd_read <- function(path, mode, threads, lazy = FALSE) {
  withr::local_options(cuplyr.parquet_host_threads = threads)
  old <- parquet_host_pages(mode)
  on.exit(parquet_host_pages(old), add = TRUE)
  tryCatch({
    x <- as.data.frame(collect(read_parquet_gpu(path, lazy = lazy)))
    x[] <- lapply(x, function(v) if (inherits(v, "integer64")) as.numeric(as.character(v)) else v)
    x
  }, error = function(e) list(class = class(e)[[1L]], message = conditionMessage(e)))
}

# Left out, because libcudf alone breaks the GPU or never returns on them, some only depending on
# what lies in memory: no dictionary page where the pages need one (its offset 0 or past the data
# pages), a codec that takes the bytes for LZ4, and bytes that are no page header where one should
# begin (an offset of 0 or 1, a chunk of one byte).
fd_skip <- function(field, value, data_at) {
  (field == "dictionary_page_offset" && (value %in% 0:1 || value >= data_at)) ||
    (field == "data_page_offset" && value %in% 0:1) || (field == "total_compressed_size" && value == 1) ||
    (field == "codec" && value == 7)
}

test_that("a footer that makes no sense gives what libcudf alone gives, on every route", {
  skip_if_no_gpu()
  f <- withr::local_tempfile(fileext = ".parquet")
  for (name in c("arrow_layout_snappy", "arrow_layout_none", "arrow_layout_gzip_v2", "arrow_layout_zstd_v2")) {
    b <- readBin(pq_fixture(paste0(name, ".parquet")), "raw", 1e6)
    refused <- 0L
    # a number, text with a dictionary that was given up, and one in the second row group
    for (at in list(c(1, 1), c(1, 4), c(2, 3))) {
      places <- fd_places(b, at[1], at[2])
      expect_true(all(c("num_values", "dictionary_page_offset", "group_rows") %in% names(places)))
      first <- places[["data_page_offset"]]
      data_at <- fd_varint(b, first[["from"]])[1] / 2
      for (field in names(places)) {
        for (value in fd_values(field, length(b))) {
          if (fd_skip(field, value, data_at)) next
          writeBin(fd_set(b, places[[field]], value), f)
          want <- fd_read(f, "rule", 0)
          if (!is.data.frame(want)) {
            refused <- refused + 1L
            # (libcudf 26.02 asks for the memory of a size past the file)
            expect_true(want$class %in% c("cuplyr_error_parquet_invalid", "cuplyr_error_gpu_oom"), info = paste(name, field, value))
          }
          for (mode in c("rule", "all", "rewrite")) {
            expect_identical(fd_read(f, mode, 4), want, info = paste(name, at[2], field, value, mode))
          }
        }
      }
    }
    expect_gt(refused, 30L)
  }
  # the GPU works afterwards
  good <- pq_fixture("arrow_layout_snappy.parquet")
  expect_identical(fd_read(good, "all", 4), fd_read(good, "rule", 0))
})

test_that("one bit of a dictionary's offset is a clean error, eager and lazy", {
  skip_if_no_gpu()
  b <- readBin(pq_fixture("arrow_layout_snappy.parquet"), "raw", 1e6)
  expect_identical(b[47477L], as.raw(0x08))
  b[47477L] <- as.raw(0x09)  # 4 becomes -5
  f <- withr::local_tempfile(fileext = ".parquet")
  writeBin(b, f)
  want <- fd_read(f, "rule", 0)
  for (mode in c("rule", "all", "rewrite")) {
    for (lazy in c(FALSE, TRUE)) {
      got <- fd_read(f, mode, 4, lazy)
      expect_identical(got$class, "cuplyr_error_parquet_invalid", info = paste(mode, lazy))
      expect_identical(got, want)
    }
  }
  expect_identical(collect(tbl_gpu(data.frame(a = 1:3)))$a, 1:3)
})

test_that("a text page's header that makes no sense gives what libcudf alone gives", {
  skip_if_no_gpu()
  f <- withr::local_tempfile(fileext = ".parquet")
  for (name in c("arrow_layout_snappy", "arrow_layout_none", "arrow_layout_zstd_v2")) {
    b <- readBin(pq_fixture(paste0(name, ".parquet")), "raw", 1e6)
    # the first data page of `s`: its indices follow the dictionary that was given up
    at <- fd_varint(b, fd_places(b, 1, 4)[["data_page_offset"]][["from"]])[1] / 2 + 1
    page <- fd_struct(b, at)$fields
    v2 <- !is.null(page[["8"]])
    sub <- fd_struct(b, page[[if (v2) "8" else "5"]][["from"]])$fields
    # an encoding there is none of; and for version 2 other numbers of nulls and rows than the page has
    # (the levels' encodings are left out: libcudf alone breaks the GPU on them)
    changes <- c(list(c(if (v2) 4 else 2, 1), c(if (v2) 4 else 2, 50), c(if (v2) 4 else 2, -1)),
                 if (v2) list(c(2, 100), c(2, 500), c(3, 100), c(3, 500)))
    values <- 0L
    for (change in changes) {
      place <- sub[[as.character(change[1])]]
      new <- fd_number(change[2])
      stopifnot(length(new) == place[["to"]] - place[["from"]])
      bad <- b
      bad[seq(place[["from"]], length.out = length(new))] <- new
      writeBin(bad, f)
      want <- fd_read(f, "rule", 0)
      values <- values + is.data.frame(want)
      for (mode in c("rule", "all", "rewrite")) {
        expect_identical(fd_read(f, mode, 4), want, info = paste(name, change[1], change[2], mode))
      }
    }
    # libcudf doesn't need the number of nulls, so such a file has its values
    expect_identical(values, if (v2) 2L else 0L)
  }
})

test_that("a page of several members in a file with such a footer is an error, never half its values", {
  skip_if_no_gpu()
  b <- readBin(pq_fixture("gzip_members_two.parquet"), "raw", 1e6)
  f <- withr::local_tempfile(fileext = ".parquet")
  place <- fd_places(b)[["total_uncompressed_size"]]
  for (value in c(0, -5, 2^45)) {
    writeBin(fd_set(b, place, value), f)
    for (threads in c(4, 0)) {
      got <- fd_read(f, "rule", threads)
      expect_identical(got$class, "cuplyr_error_parquet_invalid", info = paste(value, threads))
      expect_match(got$message, basename(f), fixed = TRUE)
    }
  }
})
