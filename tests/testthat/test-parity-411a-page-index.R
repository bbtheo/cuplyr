# #411 (item 2), round 2: what the check of a page index holds a read to.
#
# The fixtures are one file of 50,000 rows with `i` (INTEGER) and `s` (text), NAs in both and
# 3 data pages of each (20,000, 20,000 and 10,000 rows), given an offset index and a column
# index, and copies of it with one thing wrong. libcudf goes by every per-page list of a page
# index without a check, so each of these has to be an error at the read, naming the file, and
# not a read past a list's end. Only the columns that are read are looked at.

pi_file <- function(name) normalizePath(pq_fixture(paste0("page_index_", name, ".parquet")))
pi_rows <- function() {
  r <- 0:49999
  data.frame(i = ifelse(r %% 13L == 0L, NA_integer_, r %/% 5000L),
             s = ifelse(r %% 17L == 0L, NA_character_, paste0("v", r %/% 5000L)))
}
pi_read <- function(f, columns = NULL, lazy = FALSE) {
  as.data.frame(collect(read_parquet_gpu(f, columns = columns, lazy = lazy)))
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

test_that("a list of the page index that is not one entry per page is an error at the read", {
  skip_if_no_gpu()
  # (name, the column it damages)
  damaged <- c(null_pages_short = "i", min_values_short = "i", null_counts_short = "i",
               null_counts_over = "i", histogram_short = "i", page_rows_zero = "i",
               unencoded_bytes_short = "s")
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
    # the other column's index is intact and is all a read of it looks at
    other <- setdiff(c("i", "s"), damaged[[nm]])
    expect_identical(pi_read(f, columns = other), pi_rows()[other], info = nm)
    expect_identical(collect(tbl_gpu(data.frame(a = 1:3)))$a, 1:3, info = nm)
  }
})
