# #411 (item 2), round 2: what the check of a page index holds a read to.
#
# The fixtures are one file of 50,000 rows with `i` (INTEGER) and `s` (text), NAs in both and
# 3 data pages of each (20,000, 20,000 and 10,000 rows), given an offset index and a column
# index, and copies of it with one thing wrong. libcudf goes by the pages, byte sizes, null
# counts and histograms of a page index without a check, those of columns that aren't read too.
# So a damaged one is an error at the read, naming the file, when its column is read, and is
# kept from libcudf when it isn't. Byte sizes are the exception: a list of the wrong length is an
# error, but one that doesn't add up to the footer's total is only left out, and the read goes on.
# The column index's null pages, minimums and maximums are not used by libcudf's reader, and a
# list of those that is too short stops nothing.

pi_file <- function(name) normalizePath(pq_fixture(paste0("page_index_", name, ".parquet")))
pi_rows <- function() {
  r <- 0:49999
  data.frame(i = ifelse(r %% 13L == 0L, NA_integer_, r %/% 5000L),
             s = ifelse(r %% 17L == 0L, NA_character_, paste0("v", r %/% 5000L)))
}
pi_read <- function(f, columns = NULL, lazy = FALSE) {
  as.data.frame(collect(read_parquet_gpu(f, columns = columns, lazy = lazy)))
}

# Where the bytes `what` start in `b`; they have to be there once.
pi_find <- function(b, what) {
  at <- which(b == what[[1L]])
  for (k in seq_along(what)[-1L]) at <- at[b[at + k - 1L] == what[[k]]]
  stopifnot(length(at) == 1L)
  at
}

test_that("a page index with a column index and per-page sizes reads, whole or by column", {
  skip_if_no_gpu()
  f <- pi_file("full")
  want <- pi_rows()
  expect_identical(pi_read(f), want)
  expect_identical(pi_read(f, lazy = TRUE), want)
  expect_identical(pi_read(f, columns = "s"), want["s"])
  expect_identical(pi_read(f, columns = "i"), want["i"])
  expect_identical(as.data.frame(collect(filter(read_parquet_gpu(f), i > 8L))),
                   want[!is.na(want$i) & want$i > 8L, , drop = FALSE], ignore_attr = "row.names")
})

test_that("a list of the page index that libcudf uses and is not one entry per page is an error at the read", {
  skip_if_no_gpu()
  # (name, the column it damages)
  damaged <- c(null_counts_short = "i", null_counts_over = "i", histogram_short = "i",
               page_rows_zero = "i", unencoded_bytes_short = "s")
  for (nm in names(damaged)) {
    f <- pi_file(nm)
    # the open succeeds: the walk does not read the index
    g <- read_parquet_gpu(f, lazy = TRUE)
    expect_identical(.subset2(g, "schema")$names, c("i", "s"), info = nm)
    expect_error(collect(g), "does not fit its column chunks", class = "cuplyr_error_parquet_invalid", info = nm)
    expect_error(read_parquet_gpu(f, lazy = FALSE), "does not fit its column chunks",
                 class = "cuplyr_error_parquet_invalid", info = nm)
    expect_error(pi_read(f, columns = damaged[[nm]]), "does not fit its column chunks",
                 class = "cuplyr_error_parquet_invalid", info = nm)
    # the other column's index is intact; the damaged one does not reach libcudf
    other <- setdiff(c("i", "s"), damaged[[nm]])
    expect_identical(pi_read(f, columns = other), pi_rows()[other], info = nm)
    expect_identical(collect(tbl_gpu(data.frame(a = 1:3)))$a, 1:3, info = nm)
  }
})

test_that("lists of the column index that libcudf's reader never uses don't stop a read, filtered or not", {
  skip_if_no_gpu()
  want <- pi_rows()
  for (nm in c("null_pages_short", "min_values_short")) {
    f <- pi_file(nm)
    expect_identical(pi_read(f), want, info = nm)
    parquet_last_read(reset = TRUE)
    got <- as.data.frame(collect(filter(read_parquet_gpu(f, lazy = TRUE), i > 8L)))
    expect_length(parquet_last_read()$predicates, 1L)
    expect_identical(got, want[!is.na(want$i) & want$i > 8L, , drop = FALSE], ignore_attr = "row.names", info = nm)
  }
})

test_that("a column index without an offset index is not used", {
  skip_if_no_gpu()
  f <- withr::local_tempfile(fileext = ".parquet")
  for (nm in c("full", "histogram_short")) {
    b <- readBin(pi_file(nm), "raw", file.size(pi_file(nm)))
    # the length the footer gives for the offset index of `i`: 33 (in zigzag) becomes 0
    at <- pi_find(b, as.raw(c(0x17, 0x15, 0x42, 0x16)))
    b[at + 2L] <- as.raw(0L)
    writeBin(b, f)
    expect_identical(pi_read(f), pi_rows(), info = nm)
    expect_identical(pi_read(f, columns = "s"), pi_rows()["s"], info = nm)
    expect_identical(pi_read(f, columns = "i"), pi_rows()["i"], info = nm)
  }
})

test_that("a page index of a column chunk that names no column ends in an error, not a crash", {
  skip_if_no_gpu()
  b <- readBin(pi_file("full"), "raw", file.size(pi_file("full")))
  # the path of the chunk of `i`, list("i"), becomes an empty list: libcudf gives it column -1
  at <- pi_find(b, as.raw(c(0x19, 0x18, 0x01, 0x69)))
  b <- b[-(at + 2:3)]
  b[at + 1L] <- as.raw(0x08)
  n <- length(b)
  len <- readBin(b[n - 7:4], "integer", size = 4L, endian = "little") - 2L
  b[n - 7:4] <- writeBin(len, raw(), size = 4L, endian = "little")
  f <- withr::local_tempfile(fileext = ".parquet")
  writeBin(b, f)
  for (cols in list(NULL, "i", "s")) {
    expect_error(pi_read(f, columns = cols), class = "cuplyr_error_parquet_invalid")
  }
  expect_identical(collect(tbl_gpu(data.frame(a = 1:3)))$a, 1:3)
})

test_that("a page count far too large in a list column that isn't read doesn't stop the read", {
  skip_if_no_gpu()
  src <- normalizePath(pq_fixture("arrow_nested.parquet"))
  b <- readBin(src, "raw", file.size(src))
  # the offset index of the list `l` (11 bytes): 20,000,000 empty page locations instead of 1
  expect_identical(b[464:467], as.raw(c(0x19, 0x1c, 0x16, 0xb2)))
  b[464:474] <- as.raw(c(0x19, 0xfc, 0x80, 0xda, 0xc4, 0x09, rep(0L, 5L)))
  f <- withr::local_tempfile(fileext = ".parquet")
  writeBin(b, f)
  want <- pi_read(src, columns = "x")
  expect_identical(nrow(want), 3L)
  expect_identical(pi_read(f, columns = "x"), want)
})

test_that("the index of a chunk without pages in a row group without rows is dropped, not an error", {
  skip_if_no_gpu()
  # the full file and a second row group: no rows, a dictionary page per column, empty page lists
  f <- pi_file("empty_group")
  want <- pi_rows()
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(pi_read(f, lazy = lazy), want)
    expect_identical(pi_read(f, columns = "s", lazy = lazy), want["s"])
    expect_identical(pi_read(f, columns = "i", lazy = lazy), want["i"])
  }
  expect_identical(as.data.frame(collect(filter(read_parquet_gpu(f, lazy = TRUE), i > 8L))),
                   want[!is.na(want$i) & want$i > 8L, , drop = FALSE], ignore_attr = "row.names")
  two <- pi_read(c(f, pi_file("full")))
  expect_identical(two, rbind(want, want), ignore_attr = "row.names")
})

test_that("page sizes of a text column that don't add up to the footer's total are not used", {
  skip_if_no_gpu()
  # the fixture has the total too (94,116); its sizes are 37,646, 37,648 and 18,822 bytes, three
  # bytes each in the file (zigzag varints), so each can be changed in place
  b <- readBin(pi_file("text_total"), "raw", file.size(pi_file("text_total")))
  at <- pi_find(b, as.raw(c(0x9c, 0xcc, 0x04, 0xa0, 0xcc, 0x04, 0x8c, 0xa6, 0x02)))
  total <- pi_find(b, as.raw(c(0xc8, 0xbe, 0x0b)))
  num <- function(x) as.raw(c(x %% 128 + 128, x %/% 128 %% 128 + 128, x %/% 16384))
  size <- function(v) num(if (v < 0) -2 * v - 1 else 2 * v)
  expect_identical(b[at + 0:8], c(size(37646), size(37648), size(18822)))
  expect_identical(b[total + 0:2], size(94116))
  want <- pi_rows()
  f <- withr::local_tempfile(fileext = ".parquet")
  # (sizes, total)
  cases <- list(intact = list(c(37646, 37648, 18822), 94116), zero = list(c(0, 0, 0), 94116),
                one_more = list(c(37647, 37648, 18822), 94116), one_less = list(c(37646, 37648, 18821), 94116),
                negative = list(c(-2, 75296, 18822), 94116), other_total = list(c(37646, 37648, 18822), 5),
                negative_total = list(c(37646, 37648, 18822), -5))
  for (nm in names(cases)) {
    x <- b
    x[at + 0:8] <- unlist(lapply(cases[[nm]][[1L]], size))
    x[total + 0:2] <- size(cases[[nm]][[2L]])
    writeBin(x, f)
    expect_identical(pi_read(f), want, info = nm)
    expect_identical(pi_read(f, columns = "s"), want["s"], info = nm)
    expect_identical(pi_read(f, columns = "i"), want["i"], info = nm)
  }
  # pages with sizes and pages without in one read
  expect_identical(pi_read(c(pi_file("text_total"), pi_file("full"))), rbind(want, want),
                   ignore_attr = "row.names")
  expect_identical(collect(tbl_gpu(data.frame(a = 1:3)))$a, 1:3)
})
