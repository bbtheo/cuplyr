# #412: what a read of a few rows says of a damaged file. Where the whole read gives an error, the rows
# come back only when the damage lies outside the pages (or row groups) that hold them.
#
# Only damage that libcudf refuses in so many words is used: a field of the wrong type in a page header,
# and a changed byte in a gzip page of several members, which has checksums. Other damage (a wrong length in
# front of a string) breaks the GPU for the session when the whole file is read. On tools/test-serial.txt all
# the same, because damaged files are given to libcudf. The hooks are described in test-parity-412-rows.R.

pd_routes <- c("rule", "groups", "pages")

pd_try <- function(f, query, route) {
  old <- parquet_rows_route(route)
  on.exit(parquet_rows_route(old))
  tryCatch(as.list(collect(query(read_parquet_gpu(f, lazy = TRUE)))), error = function(e) class(e)[[1L]])
}

# arrow_layout_snappy (2,000 rows in two row groups of 1,000, row i has `i` == i unless it is NA) with the
# type of the first field changed in the header of the first page of column `col` in row group `rg`.
pd_header <- function(rg, col, envir = parent.frame()) {
  f <- withr::local_tempfile(fileext = ".parquet", .local_envir = envir)
  b <- ph_bytes("arrow_layout_snappy")
  p <- ph_places(b, rg, col)
  first <- p$dictionary_page_offset %||% p$data_page_offset
  at <- ph_varint(b, first[["from"]])[[1L]] / 2 + 1
  stopifnot(identical(b[at], as.raw(0x15)))
  b[at] <- as.raw(0x18)
  writeBin(b, f)
  f
}

test_that("a damaged page is an error for the rows in it, and goes unnoticed for the others", {
  skip_if_no_gpu()
  invalid <- "cuplyr_error_parquet_invalid"
  for (rg in 1:2) {
    # (`d`, the third column, in one row group)
    f <- pd_header(rg, 3L)
    expect_identical(pd_try(f, identity, "file"), invalid)
    for (route in c("file", pd_routes)) {
      first <- pd_try(f, function(x) head(x, 1), route)
      last <- pd_try(f, function(x) tail(x, 1), route)
      both <- pd_try(f, function(x) slice(x, c(1, 2000)), route)
      if (route == "file" || rg == 1L) expect_identical(first, invalid, info = route) else expect_identical(first$d, 0.25, info = route)
      if (route == "file" || rg == 2L) expect_identical(last, invalid, info = route) else expect_identical(last$d, 500, info = route)
      expect_identical(both, invalid, info = route)
      # a column that isn't read doesn't matter, as before
      expect_identical(pd_try(f, function(x) x |> select(i) |> slice(c(1, 2000)), route)$i, c(1L, 2000L), info = route)
    }
  }
})

test_that("damage in a page is an error wherever in the page it is", {
  skip_if_no_gpu()
  # one gzip page of 100 members, one INT64 column, 1 to 513: the damage is near its end, the row at its start
  b <- ph_bytes("gzip_members_long")
  footer <- sum(as.integer(b[length(b) - 7:4]) * 256^(0:3)) + 8
  f <- withr::local_tempfile(fileext = ".parquet")
  refused <- 0L
  for (back in seq(30, 330, by = 60)) {
    x <- b
    at <- length(b) - footer - back
    x[at] <- xor(x[at], as.raw(0xff))
    writeBin(x, f)
    whole <- pd_try(f, identity, "file")
    if (!is.character(whole)) next
    refused <- refused + 1L
    expect_identical(whole, "cuplyr_error_parquet_invalid")
    for (route in pd_routes) {
      expect_identical(pd_try(f, function(x) head(x, 1), route), whole, info = paste(back, route))
      expect_identical(pd_try(f, function(x) tail(x, 1), route), whole, info = paste(back, route))
    }
  }
  expect_gt(refused, 3L)
  writeBin(b, f)
  for (route in pd_routes) expect_identical(as.numeric(pd_try(f, function(x) tail(x, 1), route)[[1L]]), 513)
})

test_that("a file cut short is the error it was", {
  skip_if_no_gpu()
  f <- withr::local_tempfile(fileext = ".parquet")
  b <- ph_bytes("arrow_layout_snappy")
  writeBin(b[seq_len(length(b) - 200)], f)  # (no footer at all)
  for (route in c("file", pd_routes)) {
    expect_identical(pd_try(f, function(x) head(x, 1), route), pd_try(f, identity, "file"), info = route)
  }
})
