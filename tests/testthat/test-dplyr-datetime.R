# Date/POSIXct literals in filter() and mutate(), as.Date()/as.POSIXct() of a
# timestamp column, and lubridate's accessors (year(), month(), ...), against dplyr.

dates_df <- data.frame(d = as.Date(c("2010-01-01", "2010-01-10", "2010-01-05")), x = c(1, 2, 3))

test_dplyr_both("filter() with a Date column vs. an as.Date() literal matches dplyr",
  dates_df, function(tbl) dplyr::filter(tbl, d < as.Date("2010-01-05")))

test_that("filter() with every comparison operator against a Date literal matches dplyr", {
  skip_if_no_gpu()
  df <- data.frame(d = as.Date(c("2010-01-01", "2010-01-05", "2010-01-10", NA)))
  for (name in c("<", "<=", ">", ">=", "==", "!=")) {
    op <- get(name)
    expect_dplyr_both(df, function(tbl) dplyr::filter(tbl, op(d, as.Date("2010-01-05"))), info = name)
  }
})

test_that("filter() with a POSIXct column vs. an as.POSIXct() literal matches dplyr", {
  skip_if_no_gpu()
  df <- data.frame(dt = as.POSIXct(
    c("2020-01-01 10:00:00", "2020-01-02 10:00:00", "2020-01-02 23:00:00"),
    tz = "UTC"
  ))
  expect_dplyr_both(df, function(tbl) {
    dplyr::filter(tbl, dt < as.POSIXct("2020-01-02 00:00:00", tz = "UTC"))
  })
  expect_dplyr_both(df, function(tbl) {
    dplyr::filter(tbl, dt >= as.POSIXct("2020-01-02 00:00:00", tz = "UTC"))
  })
})

test_dplyr_both("POSIXct literal comparisons preserve sub-second precision",
  data.frame(dt = as.POSIXct(c("2020-01-01 00:00:00.5", "2020-01-01 00:00:01.5"), tz = "UTC")),
  function(tbl) dplyr::filter(tbl, dt < as.POSIXct("2020-01-01 00:00:01.0", tz = "UTC")))

test_dplyr_both("filter() with NA in an as.Date() literal comparison matches dplyr",
  data.frame(d = as.Date(c("2010-01-01", NA, "2010-01-10"))),
  function(tbl) dplyr::filter(tbl, d < as.Date(NA)))

test_dplyr_both("filter() combining a Date comparison with a plain numeric predicate matches dplyr",
  dates_df, function(tbl) dplyr::filter(tbl, d < as.Date("2010-01-08"), x > 1))

# A timestamp compared with anything but its own type goes to the CPU
# (ir_check_ts_operands(), R/ir.R).

test_that("filter() Date column vs. numeric literal matches dplyr (CPU route)", {
  skip_if_no_gpu()
  expect_dplyr_both(dates_df, function(tbl) dplyr::filter(tbl, d < 5))
  expect_dplyr_both(dates_df, function(tbl) dplyr::filter(tbl, d > 14610.5))
})

test_dplyr_both("filter() POSIXct column vs. logical literal matches dplyr (CPU route)",
  data.frame(dt = as.POSIXct(c("2020-01-01", "1970-01-01 00:00:01"), tz = "UTC")),
  function(tbl) dplyr::filter(tbl, dt == TRUE))

# dplyr compares the raw numbers, with an "Incompatible methods" warning
test_that("filter() Date column vs. a POSIXct literal, with and without tz=, matches dplyr (CPU route)", {
  skip_if_no_gpu()
  expect_dplyr_on_cpu(dates_df, function(tbl) dplyr::filter(tbl, d < as.POSIXct("2010-01-05")))
  expect_dplyr_on_cpu(dates_df, function(tbl) {
    dplyr::filter(tbl, d < as.POSIXct("2020-01-02 00:00:00", tz = "UTC"))
  })
})

# -----------------------------------------------------------------------------
# as.Date()/as.POSIXct() in mutate()
# -----------------------------------------------------------------------------

test_that("as.Date() on a POSIXct column casts natively and matches dplyr (UTC truncation)", {
  skip_if_no_gpu()
  # as.Date.POSIXct() defaults to tz = "UTC" whatever the column's own time zone.
  # Only `d` is compared: collect() gives every POSIXct in UTC.
  df <- data.frame(dt = as.POSIXct(
    c("2020-01-01 23:30:00", "2020-01-02 04:30:00", NA),
    tz = "America/New_York"
  ))
  result <- tbl_gpu(df) |> dplyr::mutate(d = as.Date(dt)) |> collect()
  expect_equal(result$d, dplyr::mutate(df, d = as.Date(dt))$d)
})

test_dplyr_both("as.POSIXct() on a Date column matches dplyr",
  data.frame(d = as.Date(c("2020-01-01", "2020-06-15", NA))),
  function(tbl) dplyr::mutate(tbl, dt = as.POSIXct(d)))

test_dplyr_both("as.Date() on an already-Date column matches dplyr",
  dates_df, function(tbl) dplyr::mutate(tbl, d2 = as.Date(d)))

test_that("as.Date() on a STRING column falls back to CPU", {
  skip_if_no_gpu()
  expect_dplyr_on_cpu(tibble::tibble(s = c("2020-01-01", "2020-06-15")),
                        function(tbl) dplyr::mutate(tbl, d = as.Date(s)))
})

test_dplyr_native("as.Date() on a literal string constant still constant-folds (no fallback)",
  tibble::tibble(x = 1:3), function(tbl) dplyr::mutate(tbl, d = as.Date("2020-01-01")))

# -----------------------------------------------------------------------------
# lubridate accessors. Without lubridate (a Suggests dependency) they go to dplyr
# (ir_require_lubridate_fn(), R/ir.R), so there is nothing to test here.
# -----------------------------------------------------------------------------

test_that("year()/month()/day()/quarter()/yday() match lubridate on a Date column", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- tibble::tibble(d = as.Date(c("2024-01-01", "2024-01-02", "2024-06-15", "2024-12-31", NA)))
  expect_dplyr_both(df, function(tbl) {
    dplyr::mutate(
      tbl,
      y = lubridate::year(d),
      m = lubridate::month(d),
      da = lubridate::day(d),
      q = lubridate::quarter(d),
      yd = lubridate::yday(d)
    )
  })
})

test_that("hour()/minute()/second() match lubridate on a POSIXct column", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- tibble::tibble(dt = as.POSIXct(
    c("2024-01-01 13:45:30", "2024-06-15 23:59:59", "2024-12-31 00:00:01", NA),
    tz = "UTC"
  ))
  expect_dplyr_both(df, function(tbl) {
    dplyr::mutate(tbl, h = lubridate::hour(dt), mi = lubridate::minute(dt),
                  se = lubridate::second(dt))
  })
})

# lubridate counts from Sunday = 1 by default, cuDF from Monday = 1 (ISO)
test_that("wday() matches lubridate's default (Sun=1..Sat=7)", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- tibble::tibble(d = as.Date("2024-01-01") + 0:6)
  expect_equal(lubridate::wday(df$d), c(2, 3, 4, 5, 6, 7, 1))
  expect_dplyr_both(df, function(tbl) dplyr::mutate(tbl, w = lubridate::wday(d)))
})

test_that("accessor calls with no GPU form fall back to CPU and match dplyr", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- tibble::tibble(d = as.Date(c("2024-01-15", "2024-06-15")), s = c("2024-01-01", "2024-06-15"))
  expect_dplyr_on_cpu(df, function(tbl) dplyr::mutate(tbl, w = lubridate::wday(d, week_start = 1)))
  expect_dplyr_on_cpu(df, function(tbl) dplyr::mutate(tbl, m = lubridate::month(d, label = TRUE)))
  expect_dplyr_on_cpu(df, function(tbl) dplyr::mutate(tbl, q = lubridate::quarter(d, with_year = TRUE)))
  # a STRING column
  expect_dplyr_on_cpu(df, function(tbl) dplyr::mutate(tbl, y = lubridate::year(s)))
})

test_that("wday() falls back when the global lubridate.week.start option is non-default", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  withr::local_options(lubridate.week.start = 1)
  expect_dplyr_on_cpu(tibble::tibble(d = as.Date("2024-01-01") + 0:2),
                        function(tbl) dplyr::mutate(tbl, w = lubridate::wday(d)))
})

test_that("a user-defined function shadowing a lubridate accessor name is honored, not misinterpreted", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  year <- function(x) "shadowed"
  res <- expect_dplyr_both(dates_df, function(tbl) dplyr::mutate(tbl, y2 = year(d)))
  expect_equal(unique(res$gpu$y2), "shadowed")
})

test_that("year()/month()/etc. nest correctly inside a larger filter() AST", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- tibble::tibble(d = as.Date(c("2024-01-01", "2024-03-15", "2024-06-15", "2024-12-31")))
  expect_dplyr_both(df, function(tbl) {
    dplyr::filter(tbl, lubridate::year(d) == 2024 & lubridate::month(d) > 3)
  })
})

test_that("second() keeps the fractional seconds, as a double (#197)", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- tibble::tibble(dt = as.POSIXct("2024-01-01 13:45:30.75", tz = "UTC"))
  result <- collect(tbl_gpu(df) |> dplyr::mutate(se = lubridate::second(dt)))
  expect_identical(result$se, 30.75)
  expect_identical(result$se, lubridate::second(df$dt))
})
