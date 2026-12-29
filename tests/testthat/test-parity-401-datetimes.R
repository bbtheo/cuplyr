# #401: date-time columns of read_csv_gpu(). A column of one shape, or of a few, is parsed
# by a libcudf format per shape (a row is accepted when its text comes back unchanged); the
# rest by a general path. Both must read what readr reads. These pass on the code before
# #401 too (they guard values that must not change), except the one that sets the slices.

p401t_column <- function(x) {
  f <- withr::local_tempfile(fileext = ".csv")
  writeLines(c("i,t", paste0(seq_along(x), ",", x)), f)
  warned <- 0L
  msg <- NULL
  got <- withCallingHandlers(
    collect(read_csv_gpu(f, col_types = c(i = "integer", t = "POSIXct"), lazy = FALSE))$t,
    cuplyr_warning_csv_parse = function(w) {
      warned <<- warned + 1L
      msg <<- conditionMessage(w)
      invokeRestart("muffleWarning")
    }
  )
  want <- suppressWarnings(readr::read_csv(f, col_types = "iT", progress = FALSE, lazy = FALSE))$t
  list(got = got, want = want, warned = warned, msg = msg)
}

# Compared as whole microseconds: near 1970 readr's own sum of seconds and fraction is a few
# 1e-12 s off (1969-12-31T23:59:59.123Z), and a GPU date-time is an exact count of them.
p401t_micros <- function(x) round(as.numeric(x) * 1e6)

expect_datetimes_like_readr <- function(x, bad = 0L) {
  r <- p401t_column(x)
  info <- paste(utils::head(x, 3), collapse = ", ")
  expect_identical(p401t_micros(r$got), p401t_micros(r$want), info = info)
  expect_identical(attr(r$got, "tzone"), "UTC", info = info)
  expect_identical(sum(is.na(r$got)) - sum(x == "NA"), bad, info = info)
  expect_identical(r$warned, as.integer(bad > 0L), info = info)
  if (bad > 0L) expect_match(r$msg, sprintf("`t` (%d)", bad), fixed = TRUE, info = info)
}

p401t_days <- c("2020-02-29", "1969-12-31", "0001-01-01", "9999-12-31", "2000-02-29", "1900-02-28")

test_that("a date-time column of one shape reads like readr's", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  ends <- c("", " 07", "T07:08", " 07:08:09", "T23:59:59Z", "T07Z", " 07:08Z", "T07:08:09.5", "T23:59:59.123Z",
            " 07:08:09.123456Z", "T07:08:09+02:00", " 07:08:09-11:45", "T07:08:09+0230", " 07:08+05", "T07:08:09.25-01:00",
            "T00:00:00", "T07:08:09.000000Z", "T07:08:09-00:00")
  for (end in ends) {
    # (with a fraction, collect() gives the year 9999 a double one bit from readr's)
    x <- paste0(if (grepl(".", end, fixed = TRUE)) setdiff(p401t_days, "9999-12-31") else p401t_days, end)
    expect_datetimes_like_readr(x)
    expect_datetimes_like_readr(c("NA", x, "NA"))
  }
})

test_that("a date-time column that mixes shapes reads like readr's, in row order", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  days <- p401t_days
  two <- paste0(rep(days, 2), "T07:08:09", c("+01:00", "+02:00"))
  three <- paste0(rep(days, 2), "T07:08:09", c("Z", ".250Z", ".123456Z"))
  four <- paste0(rep(days, 2), "T07:08:09", c("Z", ".250Z", ".123456Z", "+05:30"))
  many <- paste0(rep(days, 4), rep(c("T", " "), 12),
                 c("07:08:09", "07", "07:08", "07:08:09.5", "07:08:09.123456", "07:08:09Z", "07:08:09.1-03",
                   "07:08:09+0330", "07+01:00", "07:08Z", "07:08-0545"))
  for (x in list(two, three, four, many)) {
    expect_datetimes_like_readr(x)
    expect_datetimes_like_readr(rev(x))
    expect_datetimes_like_readr(replace(x, c(1, 5), "NA"))
  }
})

test_that("rows left after the shapes, with a clock cut short, read like readr's", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  # Four shapes, one row each, come first: whatever the number of shape rounds, the rows
  # after them that stop at the hour or the minute, or carry an offset, take the general path.
  first <- c("2020-01-01T07:08:09Z", "2020-01-02 07:08:09.5", "2020-01-03T07:08:09+01:00", "2020-01-04T07:08:09.123-0230",
             "2020-01-05 07:08:09.25Z")
  short <- c("2020-03-01T07", "2020-03-02 23", "2020-03-03T07:08", "2020-03-04 00:00", "2020-03-05T07Z",
             "2020-03-06 07:08+02:00", "2020-03-07T07+0530", "2020-03-08 07:08:09-11", "1969-12-31T23:59",
             "0001-01-01T00", "9999-12-31 23:59Z", "2020-03-09", "0001-01-01", "9999-12-31")
  expect_datetimes_like_readr(c(first, short))
  expect_datetimes_like_readr(c(first, rev(short), "NA", short))
  # and a bad one among them
  expect_datetimes_like_readr(c(first, short, "2020-03-01T24", "2020-03-01T07:61"), 2L)
})

test_that("a text that is no date-time is NA wherever it is in the column, and a second of 60 carries", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  ok <- paste0(p401t_days, "T07:08:09Z")
  bad <- c("2021-02-29T07:08:09Z", "1900-02-29T07:08:09Z", "2020-13-01T07:08:09Z", "2020-00-01T07:08:09Z",
           "2020-01-00T07:08:09Z", "2020-04-31T07:08:09Z", "2020-01-01T24:08:09Z", "2020-01-01T07:60:09Z",
           "2020-01-01T07:08:61Z", "2020-01-01T07:08:09Zx", "2020-1-01T07:08:09ZZ", "x2020-01-01T07:08:09Z", "unknown",
           "2020-01-01T7:08:09Z", "2020-01-01T07:08:09 Z", "2020-01-01T07:08:09+2")
  for (b in bad) {
    expect_datetimes_like_readr(c(ok, b), 1L)
    expect_datetimes_like_readr(c(b, ok), 1L)
  }
  expect_datetimes_like_readr(bad, length(bad))
  expect_datetimes_like_readr(c(ok, "2020-12-31T23:59:60Z", "2020-12-31T23:59:60.5+01:00", ok))
  expect_datetimes_like_readr(rep("NA", 3))
})

test_that("a fraction is cut at microseconds, never rounded, in every year", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  digits <- c(".1234569", ".12345699", ".123456999", ".1234569999", ".12345699999999999999")
  base <- c("2020-01-01T07:08:09", "1960-01-01T07:08:09", "1600-01-01T07:08:09", "2300-01-01T07:08:09")
  cut <- p401t_column(paste0(base, ".123456"))$got
  for (d in digits) expect_identical(p401t_column(paste0(base, d))$got, cut, info = d)
  expect_identical(p401t_column(paste0(rep(base, 5), rep(digits, each = 4)))$got, rep(cut, 5))
})

test_that("a date-time column converted in slices joins up, and its bad rows are counted once", {
  skip_if_no_gpu()
  skip_if_not_installed("readr")
  old <- csv_slice_rows(16)
  withr::defer(csv_slice_rows(old))
  withr::local_seed(3)
  t0 <- as.POSIXct("2020-01-01", tz = "UTC") + sample.int(1e8, 60)
  one <- format(t0, "%Y-%m-%dT%H:%M:%SZ")
  shapes <- c(format(t0[1:20], "%Y-%m-%d %H:%M"), format(t0[21:40], "%Y-%m-%dT%H:%M:%S+01:00"),
              format(t0[41:60], "%Y-%m-%dT%H"))
  # a slice of one shape, slices of several, a slice of NAs, a slice whose first row is NA
  x <- c(one[1:16], sample(shapes, 32), rep("NA", 16), "NA", one[17:40], shapes[1:7], "2020-02-30T07:08:09Z")
  expect_datetimes_like_readr(x, 1L)
})
