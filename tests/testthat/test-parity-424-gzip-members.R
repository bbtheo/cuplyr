# #424: a gzip page may be made of several gzip members, one after the other, and a zstd page
# of several frames. libcudf decompresses only the first on the GPU and says nothing, so the
# rest of the page is memory that was never written. The values must be right, whatever
# `cuplyr.parquet_host_threads` says; a page that can't be decompressed to the size its header
# gives is an error that names the file.
#
# The fixtures (made for these tests):
#   gzip_members_two, _long     one INT64 column, 1 to 513, one page of 2 and of 100 members
#   gzip_members, _v2           the table of hp_known() below, every page of 3 members
#   gzip_members_some           the same, every ninth page of 3 members among ordinary ones
#   gzip_members_empty_first    every page an empty member and then the data, so that the size at
#                               the end of the page is the page's
#   zstd_frames_some            every ninth page of 3 zstd frames

gm_file <- function(name) normalizePath(pq_fixture(paste0(name, ".parquet")))

gm_known <- function(n = 2000L) {
  i <- seq_len(n) - 1L
  x <- data.frame(
    i = i + 1L, l = as.numeric(i + 1L), d = (i + 1) / 4, s = paste("value", i + 1L),
    f = c("", "a", "\u00e9\u4e2d", "NA", "two\nlines")[i %% 5L + 1L], b = i %% 3L == 0L,
    day = as.Date("2020-01-01") + i %% 900L
  )
  x[i %% 7L == 3L, ] <- NA
  x
}

gm_plain <- function(x) {
  x <- as.data.frame(x)
  x[] <- lapply(x, function(v) if (inherits(v, "integer64")) as.numeric(as.character(v)) else v)
  x
}

test_that("one page of several gzip members gives every value, eager and lazy", {
  skip_if_no_gpu()
  for (f in c("gzip_members_two", "gzip_members_long")) {
    for (threads in c(4, 0)) {
      withr::local_options(cuplyr.parquet_host_threads = threads)
      for (lazy in c(FALSE, TRUE)) {
        expect_identical(gm_plain(collect(read_parquet_gpu(gm_file(f), lazy = lazy)))$long_col, as.numeric(1:513),
                         info = paste(f, threads, lazy))
      }
      got <- read_parquet_gpu(gm_file(f), lazy = TRUE) |> summarise(n = n(), s = sum(long_col)) |> collect() |> gm_plain()
      expect_equal(c(got$n, got$s), c(513, 131841))
    }
  }
})

test_that("a printed lazy table and head() show the values of such a page", {
  skip_if_no_gpu()
  g <- read_parquet_gpu(gm_file("gzip_members_long"), lazy = TRUE)
  expect_identical(gm_plain(collect(head(g, 20L)))$long_col, as.numeric(1:20))
  own <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(read_parquet_gpu(gm_file("gzip_members_long"), lazy = FALSE), own)
  rows <- function(x) grep("^ *[0-9]+ ", utils::capture.output(print(x)), value = TRUE)
  expect_identical(rows(g), rows(read_parquet_gpu(own, lazy = TRUE)))
})

test_that("many pages of several members, all or some, versions 1 and 2, dictionaries too", {
  skip_if_no_gpu()
  want <- gm_known()
  for (f in c("gzip_members", "gzip_members_v2", "gzip_members_some", "gzip_members_empty_first", "zstd_frames_some")) {
    for (threads in c(4, 0)) {
      withr::local_options(cuplyr.parquet_host_threads = threads)
      for (lazy in c(FALSE, TRUE)) {
        expect_identical(gm_plain(collect(read_parquet_gpu(gm_file(f), lazy = lazy))), want, info = paste(f, threads, lazy))
      }
    }
  }
  # with an ordinary file, by column, and under a pushed filter
  both <- c(gm_file("arrow_layout_gzip_v2"), gm_file("gzip_members_some"))
  expect_identical(gm_plain(collect(read_parquet_gpu(both))), rbind(want, want), ignore_attr = "row.names")
  expect_identical(gm_plain(collect(read_parquet_gpu(gm_file("gzip_members_some"), columns = c("s", "d")))), want[c("s", "d")])
  got <- read_parquet_gpu(gm_file("gzip_members_some")) |> filter(i > 1200L) |> select(s, l) |> collect() |> gm_plain()
  expect_identical(got, want[which(want$i > 1200L), c("s", "l")], ignore_attr = "row.names")
})

test_that("a page whose members don't add up to its size is an error that names the file", {
  skip_if_no_gpu()
  # the header of the only page begins at byte 5; bytes 8 and 9 are the page's uncompressed
  # size, 4,111 bytes, twice that as a varint
  src <- gm_file("gzip_members_two")
  b <- readBin(src, "raw", file.size(src))
  expect_identical(b[5:9], as.raw(c(0x15, 0x00, 0x15, 0x9e, 0x40)))
  for (size in 4111 + c(-8, 8)) {
    bad <- b
    bad[8:9] <- as.raw(c((2 * size) %% 128 + 128, (2 * size) %/% 128))
    f <- withr::local_tempfile(fileext = ".parquet")
    writeBin(bad, f)
    for (threads in c(4, 0)) {
      withr::local_options(cuplyr.parquet_host_threads = threads)
      e <- expect_error(collect(read_parquet_gpu(f)), class = "cuplyr_error_parquet_invalid")
      expect_match(conditionMessage(e), basename(f), fixed = TRUE)
    }
  }
  # the session goes on
  expect_identical(gm_plain(collect(read_parquet_gpu(src)))$long_col, as.numeric(1:513))
})
