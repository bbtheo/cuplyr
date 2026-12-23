# Date arithmetic in mutate()/filter()/summarise().
#
# Base R semantics (dplyr adds nothing):
#   - Date +/- number and number + Date give a Date (double storage, a
#     fractional number is kept: as.Date("2024-01-01") + 0.5 is 19723.5).
#   - number - Date, Date + Date, Date * number, unary -Date are errors;
#     unary +Date is the Date.
#   - Date - Date (and POSIXct - POSIXct) give a difftime.
#
# cuplyr:
#   - Date +/- a whole number of days (an integer column or a whole numeric
#     literal) runs natively on the GPU, with no CPU fallback.
#   - Other Date shifts, and any expression with a fractional Date literal
#     (ir_check_ts_lit()), go through the CPU route. A GPU Date holds whole days,
#     so a fractional Date is floored at upload (the calendar day R prints) with a
#     `cuplyr_warning_fractional_date`.
#   - A difftime result can't be uploaded: Date - Date gives dplyr's answer when
#     the difftime doesn't survive into the result, and otherwise the
#     `cuplyr_error_unsupported_class` error naming the difftime and suggesting
#     as.numeric().

f37_df <- function() {
  tibble::tibble(
    g  = c(1L, 1L, 2L, 2L, 2L),
    d  = as.Date(c("2024-01-01", NA, "2024-02-29", "2023-12-31", "1969-12-30")),
    d2 = as.Date(c("2024-01-10", "2024-01-05", NA, "2024-01-01", "1970-01-02")),
    n  = c(1L, 2L, NA, -3L, 40L),
    x  = c(1, 2, 3, NA, -2)
  )
}

f37_pct <- function() {
  tibble::tibble(
    t1 = as.POSIXct(c("2024-01-01 00:00:00", "2024-01-02 12:00:00", NA), tz = "UTC"),
    t2 = as.POSIXct(c("2024-01-01 01:00:00", "2024-01-01 00:00:00", "2024-01-01 00:00:00"), tz = "UTC")
  )
}

# Every mean/median of these Dates, bare or shifted, is a whole number of days
f37_whole_df <- function() {
  tibble::tibble(
    g = c(1L, 1L, 2L, 2L),
    d = as.Date(c("2024-01-01", "2024-01-03", "2024-02-01", "2024-02-05")),
    n = c(1L, 1L, 2L, 2L)
  )
}

f37_two_dates_df <- function() {
  tibble::tibble(
    g = c(1L, 1L, 2L, 2L, 2L),
    d = as.Date(c("2024-01-01", "2024-01-03", "2024-02-01", "2024-02-05", NA)),
    d2 = as.Date(c("2024-01-05", "2024-01-03", "2024-03-01", "2024-01-05", "2024-01-09")),
    n = c(1L, 1L, 2L, 2L, 2L),
    b = c(TRUE, FALSE, TRUE, NA, FALSE)
  )
}

f37_na_df <- function() {
  tibble::tibble(
    g = c(1L, 1L, 2L, 2L),
    d = as.Date(c("2024-01-01", "2024-01-02", "2024-01-03", NA)),
    d2 = as.Date(c("2024-01-02", NA, "2024-01-01", "2024-01-05")),
    n = c(1L, 2L, 3L, NA),
    b = c(TRUE, FALSE, NA, TRUE)
  )
}

# 19724.5: prints as 2024-01-02, compares as a half day
f37_mid <- function() seq(as.Date("2024-01-01"), as.Date("2024-01-04"), length.out = 3)[2]

# --- native whole-day shifts --------------------------------------------------

test_that("Date +/- whole-number literal is native and matches dplyr", {
  skip_if_no_gpu()
  df <- f37_df()
  expect_dplyr_native(df, function(t) mutate(t, y = d + 1L))
  expect_dplyr_native(df, function(t) mutate(t, y = d + 7))
  expect_dplyr_native(df, function(t) mutate(t, y = d - 30))
  expect_dplyr_native(df, function(t) mutate(t, y = d - 1L))
  expect_dplyr_native(df, function(t) mutate(t, y = 3L + d))
  expect_dplyr_native(df, function(t) mutate(t, y = 365 + d))
  expect_dplyr_native(df, function(t) transmute(t, y = d + 100))
})

test_that("Date +/- integer column is native, NAs propagate", {
  skip_if_no_gpu()
  df <- f37_df()
  expect_dplyr_native(df, function(t) mutate(t, y = d + n))
  expect_dplyr_native(df, function(t) mutate(t, y = n + d))
  expect_dplyr_native(df, function(t) mutate(t, y = d - n))
  expect_dplyr_native(df, function(t) mutate(t, y = d2 - n + 2L))
})

test_that("native Date shifts work grouped, chained lazily and on 0 rows", {
  skip_if_no_gpu()
  df <- f37_df()
  expect_dplyr_native(df, function(t) t |> group_by(g) |> mutate(y = d + 1L))
  expect_dplyr_native(df, function(t) {
    t |>
      mutate(y = d + 1L) |>
      filter(y > as.Date("2024-01-01")) |>
      mutate(z = y - 1, w = z == d)
  })
  expect_dplyr_native(df[0, ], function(t) mutate(t, y = d + 1L, z = d - n))
})

test_that("comparisons against shifted Dates are native in filter() and mutate()", {
  skip_if_no_gpu()
  df <- f37_df()
  expect_dplyr_native(df, function(t) filter(t, d > d2 - 7))
  expect_dplyr_native(df, function(t) filter(t, d + 1L <= d2))
  expect_dplyr_native(df, function(t) filter(t, d + n >= as.Date("2024-01-01")))
  expect_dplyr_native(df, function(t) mutate(t, y = d > d2 + 7))
})

test_that("whole-day Date literals stay native in every slot", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f37_na_df()
  lo <- as.Date("2024-01-01")
  expect_dplyr_both(df, function(t) filter(t, d >= as.Date("2024-01-02")))
  expect_dplyr_both(df, function(t) filter(t, d < Sys.Date() - 30))
  expect_dplyr_both(df, function(t) filter(t, d + 1L >= lo, dplyr::between(d, lo, lo + 2)))
  expect_dplyr_both(df, function(t) {
    mutate(t,
      a = dplyr::if_else(b, d, lo), c = dplyr::coalesce(d, as.Date(NA)),
      e = dplyr::lag(d, default = lo), f = lo + n, h = dplyr::na_if(d, lo), k = lo
    )
  })
  expect_dplyr_both(df, function(t) filter(t, d == as.Date(NA)))
})

test_that("ops that take a Date correctly stay native", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f37_two_dates_df()
  expect_dplyr_both(df, function(t) {
    mutate(t,
      a = d + 1L == d2, c = dplyr::if_else(b, d + 1L, d), e = dplyr::coalesce(d + 1L, d2),
      f = dplyr::lag(d + 1L), h = dplyr::min_rank(d + n), i = dplyr::n_distinct(d + 1L),
      j = is.na(d - 1L), k = d > NaN, l = d == NA_real_
    )
  })
  expect_dplyr_both(df, function(t) filter(t, dplyr::between(d + 1L, d2 - 3L, d2)))
  expect_dplyr_both(df, function(t) group_by(t, g) |> summarise(lo = min(d + n), k = dplyr::n_distinct(d - 1L)))
})

# --- aggregates, comparisons and other shapes through the CPU route ------------

test_that("Date comparisons, casts and aggregates of shifted Dates match dplyr", {
  skip_if_no_gpu()
  df <- f37_df()
  expect_dplyr_both(df, function(t) filter(t, d == as.Date("2024-01-01")))
  expect_dplyr_both(df, function(t) mutate(t, y = as.integer(d), z = as.numeric(d)))
  expect_dplyr_both(df, function(t) mutate(t, y = as.integer(d + 1L)))
  expect_dplyr_both(df, function(t) {
    t |> group_by(g) |> summarise(y = max(d + 1L, na.rm = TRUE), z = min(d - 1, na.rm = TRUE))
  })
})

test_that("mean/median/sd of a shifted Date match dplyr", {
  skip_if_no_gpu()
  # Days chosen so every mean/median below is a whole day
  df <- tibble::tibble(
    g = c(1L, 1L, 1L, 2L, 2L, 2L),
    d = as.Date("2024-01-01") + c(0, 2, NA, 9, 11, 13),
    d2 = as.Date("2024-01-01") + c(1, NA, 3, 10, 20, 30),
    n = c(1L, 3L, 5L, 2L, NA, 4L)
  )
  expect_dplyr_both(df, function(t) summarise(t, m = mean(d + 1L, na.rm = TRUE)))
  expect_dplyr_both(df, function(t) {
    t |> group_by(g) |> summarise(m = median(d + n, na.rm = TRUE), s = sd(d + 1L, na.rm = TRUE))
  })
  expect_dplyr_both(df, function(t) t |> group_by(g) |> mutate(m = mean(d + 1L, na.rm = TRUE)))
  expect_dplyr_both(df, function(t) filter(t, d + 1L > mean(d2 - 1L, na.rm = TRUE)))
})

test_that("mean/median/sd/var of a Date go to the CPU, bare or shifted", {
  skip_if_no_gpu()
  df <- f37_whole_df()
  expect_dplyr_both(df, function(t) summarise(t, m = mean(d)))
  expect_dplyr_both(df, function(t) summarise(t, m = mean(d + 1L), s = sd(d + 1L), v = var(d - n)))
  expect_dplyr_both(df, function(t) t |> group_by(g) |> summarise(m = median(d + n)))
  expect_dplyr_both(df, function(t) t |> group_by(g) |> mutate(m = mean(d + 1L), s = sd(d)))
  expect_dplyr_both(df, function(t) filter(t, d + 1L > mean(d)))
  expect_dplyr_both(df, function(t) summarise(t, lo = min(d + 1L), hi = max(d - n)))
})

test_that("mean of a POSIXct goes to the CPU", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    t = as.POSIXct(c("2024-01-01 00:00:00", "2024-01-01 02:00:00"), tz = "UTC")
  )
  expect_dplyr_both(df, function(t) summarise(t, m = mean(t)))
})

test_that("a shifted Date compared with a number or a date string matches dplyr", {
  skip_if_no_gpu()
  df <- f37_df()
  expect_dplyr_both(df, function(t) filter(t, d + 1L >= 19724.5))
  expect_dplyr_both(df, function(t) mutate(t, y = d + 1L >= 19724.5))
  expect_dplyr_both(df, function(t) filter(t, 19724 < d + 1L))
  expect_dplyr_both(df, function(t) filter(t, d + 1L == "2024-01-02"))
  expect_dplyr_both(df, function(t) filter(t, d - 7 >= "2023-12-26"))
})

test_that("a shifted Date against a number or string, every comparison operator", {
  skip_if_no_gpu()
  df <- f37_whole_df()
  for (op in c("==", "!=", "<", "<=", ">", ">=")) {
    expect_dplyr_both(df, function(t) rlang::inject(filter(t, !!rlang::call2(op, quote(d + n), 19725))))
    expect_dplyr_both(df, function(t) rlang::inject(filter(t, !!rlang::call2(op, 19725L, quote(d - 1L)))))
    expect_dplyr_both(df, function(t) rlang::inject(mutate(t, y = !!rlang::call2(op, quote(d + 1L), "2024-01-04"))))
  }
  # a shifted Date against a Date stays native
  withr::local_options(cuplyr.fallback = "error")
  expect_dplyr_both(df, function(t) filter(t, d + 1L > as.Date("2024-01-03")))
})

test_that("a Date column, bare or shifted, against a number or string matches dplyr", {
  skip_if_no_gpu()
  df <- f37_two_dates_df()
  expect_dplyr_both(df, function(t) filter(t, d < 5))
  expect_dplyr_both(df, function(t) filter(t, d == "2024-01-03"))
  expect_dplyr_both(df, function(t) mutate(t, y = d >= 19724.5, z = d2 < 19727L))
  # the shifted Date reaches the comparison as a plain column of the same call
  expect_dplyr_both(df, function(t) mutate(t, y = d + 1L, z = y >= 19724.5))
  expect_dplyr_both(df, function(t) mutate(t, y = d + 1L, z = y > "2024-01-03"))
})

test_that("a Date shifted inside an expression is still compared like dplyr", {
  skip_if_no_gpu()
  # No Date column in the schema: the Date comes from a literal one level down.
  dn <- tibble::tibble(n = c(1L, 40L, 70L, NA))
  expect_dplyr_both(dn, function(t) filter(t, as.Date("2024-01-01") + n >= 19763.5))
  expect_dplyr_both(dn, function(t) mutate(t, y = as.Date("2024-01-01") + n >= 19763.5))
  expect_dplyr_both(dn, function(t) filter(t, as.Date("2024-01-01") + n > "2024-02-01"))
})

test_that("%in% on a shifted Date matches dplyr", {
  skip_if_no_gpu()
  df <- f37_two_dates_df()
  hol <- as.Date(c("2024-01-02", "2024-02-06"))
  expect_dplyr_both(df, function(t) filter(t, (d + 1L) %in% hol))
  expect_dplyr_both(df, function(t) mutate(t, y = (d - 1L) %in% hol))
  expect_dplyr_both(df, function(t) mutate(t, z = d + 1L, w = z %in% hol))
  expect_dplyr_both(df, function(t) group_by(t, g) |> filter((d + n) %in% hol))
})

test_that("%in% with a Date on either side matches dplyr, bare or shifted", {
  skip_if_no_gpu()
  df <- f37_two_dates_df()
  hol <- as.Date(c("2024-01-02", "2024-02-06", "2024-01-03"))
  expect_dplyr_both(df, function(t) filter(t, d %in% hol))
  expect_dplyr_both(df, function(t) mutate(t, y = d %in% "2024-01-03", z = n %in% hol))
  expect_dplyr_both(df, function(t) mutate(t, y = dplyr::case_match(d + 1L, hol ~ 1L, .default = 0L)))
})

test_that("between() of a shifted Date matches dplyr (dplyr::between)", {
  skip_if_no_gpu()
  df <- f37_two_dates_df()
  expect_dplyr_both(df, function(t) {
    filter(t, dplyr::between(d + 1L, as.Date("2024-01-02"), as.Date("2024-02-02")))
  })
  for (pipeline in list(
    function(t) filter(t, dplyr::between(d + 1L, 19724.5, 19730)),
    function(t) mutate(t, y = dplyr::between(d + 1L, 19724, 19730)),
    function(t) mutate(t, y = dplyr::between(d, 19724, 19730)),
    function(t) mutate(t, y = d + 1L, z = dplyr::between(y, 19724, 19730))
  )) {
    oracle_both_error(df, pipeline, class = "vctrs_error_incompatible_type")
  }
})

test_that("Date + double column with whole values matches dplyr without a warning", {
  skip_if_no_gpu()
  df <- f37_df()
  expect_no_warning(expect_dplyr_both(df, function(t) mutate(t, y = d + x)))
  expect_no_warning(expect_dplyr_both(df, function(t) mutate(t, y = x + d, z = d - x)))
})

test_that("Date + NA gives an NA Date like dplyr", {
  skip_if_no_gpu()
  df <- f37_df()
  expect_dplyr_both(df, function(t) mutate(t, y = d + NA))
})

test_that("a Date nested below + or - (no Date column) matches dplyr", {
  skip_if_no_gpu()
  dn <- tibble::tibble(n = c(1L, 40L, 70L, NA))
  expect_dplyr_both(dn, function(t) mutate(t, y = (as.Date("2024-01-01") + n) + NA))
  expect_dplyr_both(dn, function(t) mutate(t, y = NA + (as.Date("2024-01-01") + n)))
  expect_dplyr_both(dn, function(t) mutate(t, y = (as.Date("2024-01-01") + n) - NA))
  expect_dplyr_both(dn, function(t) mutate(t, y = (as.Date("2024-01-01") + n) + 1L, z = y + n))
  expect_dplyr_both(dn, function(t) {
    mutate(t, y = as.numeric((as.Date("2024-01-01") + n) - (as.Date("2024-01-01") + 1L)))
  })
  expect_dplyr_both(dn, function(t) filter(t, (as.Date("2024-01-01") + n) > 19800))
  oracle_both_error(dn, function(t) mutate(t, y = 1L - (as.Date("2024-01-01") + n)))
})

# --- fractional days -----------------------------------------------------------

test_that("fractional Date results are floored with a classed warning", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    d = as.Date(c("2024-01-01", "1969-12-31", NA, "2024-03-01")),
    xf = c(0.5, 0.5, 1.5, 2)
  )
  for (lazy in c(FALSE, TRUE)) {
    for (pipeline in list(function(t) mutate(t, y = d + xf), function(t) mutate(t, y = d + 0.5))) {
      expected <- pipeline(df)
      expect_warning(
        res <- collect(pipeline(tbl_gpu(df, lazy = lazy))),
        class = "cuplyr_warning_fractional_date"
      )
      # the calendar day R prints
      expect_equal(format(res$y), format(expected$y))
      expected$y <- as.Date(floor(unclass(expected$y)))
      expect_equal(tibble::as_tibble(res), expected)
    }
  }
})

test_that("uploading a fractional Date floors it with a classed warning", {
  skip_if_no_gpu()
  frac <- tibble::tibble(d = as.Date(c(19723.5, -0.5, NA, -1.25)))
  expect_warning(g <- tbl_gpu(frac), class = "cuplyr_warning_fractional_date")
  expect_equal(collect(g)$d, as.Date(c(19723, -1, NA, -2)))

  whole <- tibble::tibble(d = as.Date(c(19723, -1, NA)))
  expect_no_warning(g2 <- tbl_gpu(whole))
  expect_equal(collect(g2)$d, whole$d)
})

test_that("whole Dates upload without a warning; fractional columns warn once, by name", {
  skip_if_no_gpu()
  whole <- tibble::tibble(a = as.Date("2024-01-01") + 0:2, b = as.Date(c(NA, 5, -3)))
  expect_no_warning(g <- tbl_gpu(whole))
  expect_equal(tibble::as_tibble(collect(g)), whole)

  frac <- tibble::tibble(
    a = as.Date(c(1.5, 2)), b = as.Date(c(3, 4)), c = as.Date(c(NA, -0.25)), x = c(1.5, 2)
  )
  warns <- list()
  g <- withCallingHandlers(
    tbl_gpu(frac),
    warning = function(w) {
      warns[[length(warns) + 1L]] <<- w
      invokeRestart("muffleWarning")
    }
  )
  expect_length(warns, 1L)
  expect_s3_class(warns[[1L]], "cuplyr_warning_fractional_date")
  expect_match(conditionMessage(warns[[1L]]), "`a`, `c`", fixed = TRUE)
  expect_false(grepl("`b`", conditionMessage(warns[[1L]]), fixed = TRUE))
  res <- collect(g)
  expect_equal(res$a, as.Date(c(1, 2)))
  expect_equal(res$c, as.Date(c(NA, -1)))
  expect_equal(res$x, frac$x)
})

test_that("assigning a fractional Date column with $<- floors it with the warning", {
  skip_if_no_gpu()
  g <- tbl_gpu(tibble::tibble(k = 1:2))
  expect_warning(g$d <- as.Date(c(10.5, 11)), class = "cuplyr_warning_fractional_date")
  expect_equal(collect(g)$d, as.Date(c(10, 11)))
})

test_that("a Date column, bare or shifted, compared with a fractional Date matches dplyr", {
  skip_if_no_gpu()
  df <- f37_na_df()
  mid <- f37_mid()
  neg <- as.Date(-0.5)
  hi <- as.Date("2024-01-03")
  for (op in c("==", "!=", "<", "<=", ">", ">=")) {
    expect_dplyr_both(df, function(t) rlang::inject(filter(t, !!rlang::call2(op, quote(d), mid))))
    expect_dplyr_both(df, function(t) rlang::inject(filter(t, !!rlang::call2(op, mid, quote(d + 1L)))))
    expect_dplyr_both(df, function(t) rlang::inject(mutate(t, y = !!rlang::call2(op, quote(d - n), mid))))
  }
  expect_dplyr_both(df, function(t) filter(t, d > neg))
  expect_dplyr_both(df, function(t) filter(t, d >= mid, n > 1L))
  expect_dplyr_both(df, function(t) filter(t, d >= mid | n > 2L))
  expect_dplyr_both(df, function(t) filter(t, d >= .env$mid))
  expect_dplyr_both(df, function(t) filter(t, mid + n > d))
  expect_dplyr_both(df, function(t) filter(t, dplyr::between(d, mid, hi)))
  expect_dplyr_both(df, function(t) filter(t, dplyr::between(d + 1L, as.Date("2024-01-01"), mid)))
  expect_dplyr_both(df, function(t) filter(t, d %in% c(mid, hi)))
  expect_dplyr_both(df, function(t) mutate(t, dplyr::across(c(d, d2), ~ .x > mid)))
  expect_dplyr_both(df, function(t) summarise(t, k = sum(d > mid, na.rm = TRUE)))
  expect_dplyr_both(df, function(t) group_by(t, g) |> summarise(k = sum(d + 1L > mid, na.rm = TRUE)))
  expect_dplyr_both(df, function(t) mutate(t, z = dplyr::na_if(d, mid)))
  expect_dplyr_both(df, function(t) filter(t, d + 1L >= mid))
  expect_dplyr_both(df, function(t) mutate(t, y = d + 1L == mid, z = dplyr::na_if(d + 1L, mid)))
  expect_dplyr_both(df, function(t) filter(t, as.Date("2024-01-01") + n > mid))
  dn <- tibble::tibble(n = c(1L, 40L, 70L, NA))
  expect_dplyr_both(dn, function(t) mutate(t, y = as.Date("2024-01-01") + n > as.Date(19763.5)))
})

test_that("a fractional Date value in a result is floored with the warning, eager and lazy", {
  skip_if_no_gpu()
  df <- f37_na_df()
  mid <- f37_mid()
  neg <- as.Date(-0.5)
  floor_dates <- function(x) {
    x[] <- lapply(x, function(v) if (inherits(v, "Date")) as.Date(floor(unclass(v))) else v)
    x
  }
  for (pipeline in list(
    function(t) mutate(t, z = dplyr::if_else(b, d, mid)),
    function(t) mutate(t, z = dplyr::if_else(b, mid, d + 1L, missing = neg)),
    function(t) mutate(t, z = dplyr::case_when(b ~ mid, .default = d)),
    function(t) mutate(t, z = dplyr::coalesce(d + 1L, mid)),
    function(t) mutate(t, z = dplyr::replace_when(d, b ~ mid)),
    function(t) mutate(t, z = dplyr::lag(d, default = mid)),
    function(t) group_by(t, g) |> mutate(z = dplyr::lead(d + 1L, default = mid)),
    function(t) mutate(t, z = mid + n, w = n + mid, v = mid - n),
    function(t) mutate(t, y = neg),
    function(t) mutate(t, y = mid, z = y > d),
    function(t) transmute(t, y = c(mid, neg, mid, neg)),
    function(t) group_by(t, g) |> summarise(y = mid, m = max(d, na.rm = TRUE))
  )) {
    expected <- floor_dates(pipeline(df))
    for (lazy in c(FALSE, TRUE)) {
      expect_warning(
        got <- collect(pipeline(tbl_gpu(df, lazy = lazy))),
        class = "cuplyr_warning_fractional_date"
      )
      expect_equal(tibble::as_tibble(got), tibble::as_tibble(expected), ignore_attr = TRUE)
    }
  }
})

# --- Date - Date (difftime) ----------------------------------------------------

f37_expect_difftime_error <- function(expr) {
  err <- expect_error(expr, class = "cuplyr_error_unsupported_class")
  msg <- rlang::cnd_message(err)
  expect_match(msg, "difftime", fixed = TRUE)
  expect_match(msg, "as.numeric", fixed = TRUE)
}

test_that("a difftime result column gives the classed error with an as.numeric() hint", {
  skip_if_no_gpu()
  df <- f37_df()
  for (lazy in c(FALSE, TRUE)) {
    gdf <- function() tbl_gpu(df, lazy = lazy)
    f37_expect_difftime_error(gdf() |> mutate(y = d2 - d) |> collect())
    f37_expect_difftime_error(gdf() |> group_by(g) |> mutate(y = d2 - d) |> collect())
    f37_expect_difftime_error(gdf() |> transmute(y = d2 - d) |> collect())
    f37_expect_difftime_error(gdf() |> mutate(y = as.Date("2024-03-01") - d) |> collect())
    f37_expect_difftime_error(
      gdf() |> summarise(m = mean(d2 - d, na.rm = TRUE)) |> collect()
    )
    f37_expect_difftime_error(
      tbl_gpu(f37_pct(), lazy = lazy) |> mutate(y = t2 - t1) |> collect()
    )
  }
})

test_that("Date - Date matches dplyr when no difftime reaches the result", {
  skip_if_no_gpu()
  df <- f37_df()
  expect_dplyr_both(df, function(t) mutate(t, y = as.numeric(d2 - d)))
  expect_dplyr_both(df, function(t) mutate(t, y = d2 - d, y = as.numeric(y)))
  expect_dplyr_both(df, function(t) mutate(t, big = d2 - d > 3))
  expect_dplyr_both(df, function(t) filter(t, d2 - d > 3))
  expect_dplyr_both(df, function(t) group_by(t, g) |> mutate(y = as.numeric(d2 - d)))
  expect_dplyr_both(f37_pct(), function(t) mutate(t, y = as.numeric(t2 - t1, units = "mins")))
})

# --- errors ----------------------------------------------------------------------

test_that("invalid Date arithmetic errors like dplyr", {
  skip_if_no_gpu()
  df <- f37_df()
  oracle_both_error(df, function(t) mutate(t, y = n - d))
  oracle_both_error(df, function(t) mutate(t, y = d * 2))
  oracle_both_error(df, function(t) mutate(t, y = d + d2))
})

test_that("unary minus on a Date errors like dplyr and unary plus matches it, bare, shifted or nested", {
  skip_if_no_gpu()
  df <- f37_na_df()
  dn <- tibble::tibble(n = c(1L, 40L, 70L))
  minus <- list(
    list(df, function(t) mutate(t, y = -d)),
    list(df, function(t) mutate(t, y = -(d + 1L))),
    list(df, function(t) mutate(t, y = -(d2 - n))),
    list(dn, function(t) mutate(t, y = -(as.Date("2024-01-01") + n))),
    list(dn, function(t) mutate(t, y = -(-(as.Date("2024-01-01") + n)))),
    list(dn, function(t) mutate(t, y = +(-(as.Date("2024-01-01") + n)))),
    list(dn, function(t) filter(t, -(as.Date("2024-01-01") + n) > as.Date("1900-01-01")))
  )
  for (cs in minus) {
    oracle_both_error(cs[[1]], cs[[2]], "unary - is not defined")
  }
  expect_dplyr_both(df, function(t) mutate(t, y = +d, z = +(d - n)))
  expect_dplyr_both(dn, function(t) mutate(t, y = +(as.Date("2024-01-01") + n)))
  expect_dplyr_both(dn, function(t) filter(t, +(as.Date("2024-01-01") + n) > as.Date("2024-02-01")))
})

test_that("a Date mixed with a number in if_else()/coalesce()/na_if() errors like dplyr", {
  skip_if_no_gpu()
  df <- f37_two_dates_df()
  for (pipeline in list(
    function(t) mutate(t, y = dplyr::if_else(b, d + 1L, 1)),
    function(t) mutate(t, y = dplyr::coalesce(d, 0)),
    function(t) mutate(t, y = dplyr::na_if(d + 1L, 19725))
  )) {
    oracle_both_error(df, pipeline, class = "vctrs_error_incompatible_type")
  }
})

test_that("ops R doesn't define (or defines differently) on a Date match dplyr", {
  skip_if_no_gpu()
  df <- f37_two_dates_df()
  for (pipeline in list(
    function(t) mutate(t, y = cummax(d + 1L)),
    function(t) mutate(t, y = cummin(d)),
    function(t) mutate(t, y = abs(d + 1L)),
    function(t) mutate(t, y = (d + 1L) / 2),
    function(t) mutate(t, y = b & d),
    function(t) mutate(t, y = sum(d + 1L)),
    function(t) summarise(t, y = sum(d + 1L)),
    function(t) summarise(t, y = quantile(d, 0.5))
  )) {
    oracle_both_error(df, pipeline, class = "rlang_error")
  }
  expect_dplyr_both(df, function(t) mutate(t, y = round(d + 1L), z = dplyr::cumall(d)))
})
