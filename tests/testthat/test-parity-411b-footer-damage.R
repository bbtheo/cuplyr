# #411 (items 3 and 4): the host route rewrites a column chunk's footer entry, so an entry that
# makes no sense must reach libcudf as it is: the same error or the same rows as with the option
# at 0. Every numeric field of the entry, of its row group and of its page counts is set to
# values it can't have.
#
# The footer is parsed and written by helper-parquet-host.R, so that a value may take more bytes than it had.
# On tools/test-serial.txt, because libcudf alone reads damaged files here, which can cost the process its GPU.

fd_values <- function(field, size) {
  if (field == "codec") c(3, 7, 99, -1) else c(-5, 0, 1, size + 1000, 2^31, 2^45)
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
  skip_if(startsWith(as.character(cuplyr_build_versions()[["libcudf"]]), "26.02"),
          "libcudf 26.02 ends the session now and then, by itself")
  f <- withr::local_tempfile(fileext = ".parquet")
  for (name in c("arrow_layout_snappy", "arrow_layout_none", "arrow_layout_gzip_v2", "arrow_layout_zstd_v2")) {
    b <- ph_bytes(name)
    refused <- 0L
    # a number, text with a dictionary that was given up, and one in the second row group
    for (at in list(c(1, 1), c(1, 4), c(2, 3))) {
      places <- ph_places(b, at[1], at[2])
      expect_true(all(c("num_values", "dictionary_page_offset", "group_rows") %in% names(places)))
      first <- places[["data_page_offset"]]
      data_at <- ph_varint(b, first[["from"]])[1] / 2
      for (field in names(places)) {
        for (value in fd_values(field, length(b))) {
          if (fd_skip(field, value, data_at)) next
          writeBin(ph_set(b, places[[field]], value), f)
          want <- ph_answer(f, "rule", 0)
          if (is.null(want$data)) {
            refused <- refused + 1L
            expect_identical(want$class, "cuplyr_error_parquet_invalid", info = paste(name, field, value))
          }
          for (mode in c("rule", "all", "rewrite")) {
            expect_identical(ph_answer(f, mode, 4), want, info = paste(name, at[2], field, value, mode))
          }
        }
      }
    }
    expect_gt(refused, 30L)
  }
  # the GPU works afterwards
  good <- ph_file("arrow_layout_snappy")
  expect_identical(ph_answer(good, "all", 4), ph_answer(good, "rule", 0))
})

test_that("one bit of a dictionary's offset is a clean error, eager and lazy", {
  skip_if_no_gpu()
  b <- ph_bytes("arrow_layout_snappy")
  expect_identical(b[47477L], as.raw(0x08))
  b[47477L] <- as.raw(0x09)  # 4 becomes -5
  f <- withr::local_tempfile(fileext = ".parquet")
  writeBin(b, f)
  want <- ph_answer(f, "rule", 0)
  for (mode in c("rule", "all", "rewrite")) {
    for (lazy in c(FALSE, TRUE)) {
      got <- ph_answer(f, mode, 4, lazy = lazy)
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
    b <- ph_bytes(name)
    # the first data page of `s`: its indices follow the dictionary that was given up
    at <- ph_varint(b, ph_places(b, 1, 4)[["data_page_offset"]][["from"]])[1] / 2 + 1
    page <- ph_struct(b, at)$fields
    v2 <- !is.null(page[["8"]])
    sub <- ph_struct(b, page[[if (v2) "8" else "5"]][["from"]])$fields
    # an encoding there is none of; and for version 2 other numbers of nulls and rows than the page has
    # (the levels' encodings are left out: libcudf alone breaks the GPU on them)
    changes <- c(list(c(if (v2) 4 else 2, 1), c(if (v2) 4 else 2, 50), c(if (v2) 4 else 2, -1)),
                 if (v2) list(c(2, 100), c(2, 500), c(3, 100), c(3, 500)))
    values <- 0L
    for (change in changes) {
      place <- sub[[as.character(change[1])]]
      new <- ph_number(change[2])
      stopifnot(length(new) == place[["to"]] - place[["from"]])
      bad <- b
      bad[seq(place[["from"]], length.out = length(new))] <- new
      writeBin(bad, f)
      want <- ph_answer(f, "rule", 0)
      values <- values + !is.null(want$data)
      for (mode in c("rule", "all", "rewrite")) {
        expect_identical(ph_answer(f, mode, 4), want, info = paste(name, change[1], change[2], mode))
      }
    }
    # libcudf doesn't need the number of nulls, so such a file has its values
    expect_identical(values, if (v2) 2L else 0L)
  }
})

test_that("a page of several members in a file with such a footer is an error, never half its values", {
  skip_if_no_gpu()
  b <- ph_bytes("gzip_members_two")
  f <- withr::local_tempfile(fileext = ".parquet")
  place <- ph_places(b)[["total_uncompressed_size"]]
  for (value in c(0, -5, 2^45)) {
    writeBin(ph_set(b, place, value), f)
    for (threads in c(4, 0)) {
      got <- ph_answer(f, "rule", threads)
      expect_identical(got$class, "cuplyr_error_parquet_invalid", info = paste(value, threads))
      expect_match(got$message, basename(f), fixed = TRUE)
    }
  }
})
