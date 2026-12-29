# #401, round 2: a date-time column whose first text has no shape (not a date-time, or a
# fraction of over nine digits) starts its shape rounds from the first text that has one, and
# a text over 35 characters is no shape; the values are readr's either way.

p401r2_read <- function(x) {
  f <- withr::local_tempfile(fileext = ".csv")
  writeLines(c("i,t", paste0(seq_along(x), ",", x)), f)
  got <- suppressWarnings(collect(read_csv_gpu(f, col_types = c(i = "integer", t = "POSIXct"), lazy = FALSE))$t)
  want <- suppressWarnings(readr::read_csv(f, col_types = "iT", progress = FALSE, lazy = FALSE))$t
  list(got = got, want = want)
}

test_that("date-times after a first text with no shape read like readr's", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  good <- c("2020-03-09T10:30:15", "2021-12-31T23:59:59", "1999-01-01T00:00:00", "2020-02-30T10:00:00")
  long <- paste0("2020-03-09T10:30:15.", strrep("1", 10))
  first <- list("oops", long, strrep("x", 300), "2020-03-09T10:30:15 +01:00")
  for (f in first) {
    for (x in list(c(f, good), c(f, f, good, "NA", rev(good)), c(f, "2020-03-09 10:30", good, "2020-03-09"))) {
      r <- p401r2_read(x)
      expect_identical(round(as.numeric(r$got) * 1e6), round(as.numeric(r$want) * 1e6), info = substr(f, 1, 30))
    }
  }
  # a column with no text of any shape
  r <- p401r2_read(c("oops", long, "NA"))
  expect_identical(is.na(r$got), is.na(r$want))
})

test_that("a long written exponent reads like readr's in a column whose first rows are slow", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  z <- function(k) strrep("0", k)
  txt <- c("1.5e300x", paste0("1E-", z(17), "5"), paste0("1E+", z(17), "5"), paste0("1E", z(18), "5"),
           paste0("1e-", z(20), "40"), paste0("2D-", z(40), "7"), "4E+", "5E", paste0("6E-", z(25)))
  f <- withr::local_tempfile(fileext = ".csv")
  writeLines(c("x", txt), f)
  got <- suppressWarnings(collect(read_csv_gpu(f, col_types = c(x = "double"), lazy = FALSE))$x)
  want <- suppressWarnings(readr::read_csv(f, col_types = "d", progress = FALSE, lazy = FALSE))$x
  expect_identical(got, want)
})

test_that("a written exponent of 2^31 or more reads as one past 307, as documented", {
  skip_if_no_gpu()
  # (readr is not asked: its exponent is a 32-bit int, which overflows from 2^31 on)
  z <- function(k) strrep("0", k)
  big <- c("3e4294967296", "3e-4294967296", "55e17591458947326880999", paste0("3E", z(3), "1234567890123456789"),
           paste0("3E-", z(3), "1234567890123456789"), "-3e2147483648")
  want <- c(3e307, 3 / 1e307, Inf, 3e307, 3 / 1e307, -3e307)
  for (first in c("1.5e300x", "2.5")) {
    f <- withr::local_tempfile(fileext = ".csv")
    writeLines(c("x", first, big), f)
    for (lazy in c(FALSE, TRUE)) {
      got <- suppressWarnings(collect(read_csv_gpu(f, col_types = c(x = "double"), lazy = lazy))$x)
      expect_identical(got[-1], want, info = paste(first, lazy))
    }
  }
})

test_that("a date-time column with no date-time in it is NA, each text counted once", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  for (x in list(c("oops", "NA", "nope"), c("NA", "NA"), c("2020-03-09T10:30:15", "oops", "x", "2020-03-09"))) {
    r <- p401r2_read(x)
    expect_identical(round(as.numeric(r$got) * 1e6), round(as.numeric(r$want) * 1e6), info = x[[1]])
  }
  f <- withr::local_tempfile(fileext = ".csv")
  writeLines(c("t", "oops", "NA", "nope"), f)
  expect_warning(got <- collect(read_csv_gpu(f, col_types = c(t = "POSIXct"), lazy = FALSE))$t,
                 "`t` \\(2\\)", class = "cuplyr_warning_csv_parse")
  expect_true(all(is.na(got)))
  expect_s3_class(got, "POSIXct")
})
