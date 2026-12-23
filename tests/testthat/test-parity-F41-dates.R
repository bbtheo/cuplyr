# Date/POSIXct in expressions.
#
# Base R semantics (dplyr adds nothing):
#   - `%in%` compares the raw numbers: POSIXct vs POSIXct instants whatever the
#     tzone, Date vs Date days, NA matches NA. Date vs POSIXct, number or string
#     compares raw values too (the CPU route is fine there).
#   - as.Date(<Date>) is the identity, as.Date(<POSIXct>) the UTC day,
#     as.POSIXct(<Date>) UTC midnight.
#   - mean()/median() of a POSIXct keep its tzone; of a Date they give a Date,
#     possibly fractional: cuplyr floors it with `cuplyr_warning_fractional_date`.
#
# Same-type timestamp `%in%`/replace_values(), as.Date()/as.POSIXct() inside
# comparisons, and mean()/median() of Date/POSIXct in summarise() and window
# mutate() run natively.

f41_df <- function() {
  w <- c("2024-01-01 00:00:00", "2024-01-01 12:00:01", NA,
         "2024-03-10 03:30:00", "2024-12-31 23:59:59", "1969-12-31 23:00:00")
  tibble::tibble(
    g  = c(1L, 1L, 2L, 2L, 3L, 3L),
    d  = as.Date(c("2024-01-01", "2024-01-03", NA, "2024-03-10", "2024-12-31", "1969-12-30")),
    t  = as.POSIXct(w, tz = "UTC"),
    tn = as.POSIXct(w, tz = "America/New_York"),
    x  = c(1, 2, 3, 4, 5, 6)
  )
}

f41_dset <- as.Date(c("2024-01-03", "2024-12-31", "2030-01-01"))
f41_sset <- as.POSIXct(c("2024-01-01 12:00:01", "2024-03-10 03:30:00"), tz = "UTC")
# 2024-01-01 00:00 in New York is 05:00 UTC: matches tn[1] (same instant), not t[1].
f41_sset_shift <- as.POSIXct("2024-01-01 05:00:00", tz = "UTC")
f41_nyset <- as.POSIXct(c("2024-01-01 00:00:00", "2024-12-31 23:59:59"), tz = "America/New_York")

f41_dates <- function() {
  tibble::tibble(
    g = c(1L, 1L, 2L, 2L, 2L),
    x = c(1, 2, 3, 4, 5),
    d = as.Date(c("2024-01-01", "2024-01-02", "2024-03-01", "2024-03-02", "2024-03-02"))
  )
}

# dplyr's answer, eager and lazy, except for the Date columns `floored`: their
# fraction is dropped, with the warning.
f41_check_floored <- function(data, pipeline, floored = "m") {
  want <- tibble::as_tibble(dplyr::ungroup(pipeline(data)))
  rest <- setdiff(names(want), floored)
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(data, lazy = lazy)
    expect_warning(got <- collect(pipeline(g)), class = "cuplyr_warning_fractional_date")
    got <- tibble::as_tibble(dplyr::ungroup(got))
    expect_equal(names(got), names(want))
    for (nm in floored) {
      expect_s3_class(got[[nm]], "Date")
      expect_equal(as.numeric(got[[nm]]), floor(as.numeric(want[[nm]])))
    }
    expect_equal(got[rest], want[rest], tolerance = 0)
  }
}

# --- %in% / replace_values() against timestamp sets --------------------

test_that("%in% against a Date set is native and matches dplyr", {
  skip_if_no_gpu()
  df <- f41_df()
  dset <- f41_dset
  expect_dplyr_native(df, function(t) filter(t, d %in% dset))
  expect_dplyr_native(df, function(t) filter(t, !(d %in% dset)))
  expect_dplyr_native(df, function(t) mutate(t, y = d %in% dset))
  expect_dplyr_native(df, function(t) mutate(t, y = d %in% c(dset, NA)))
  expect_dplyr_native(df, function(t) filter(t, d %in% as.Date(c("2024-03-10", NA))))
  expect_dplyr_native(df, function(t) filter(t, d %in% as.Date("1969-12-30")))
  expect_dplyr_native(df, function(t) t |> group_by(g) |> filter(d %in% dset))
  expect_dplyr_native(df, function(t) mutate(t, y = (d + 1L) %in% dset))
})

test_that("%in% against a POSIXct set is native and compares instants", {
  skip_if_no_gpu()
  df <- f41_df()
  sset <- f41_sset
  shift <- f41_sset_shift
  nyset <- f41_nyset
  expect_dplyr_native(df, function(t) filter(t, t %in% sset))
  expect_dplyr_native(df, function(t) filter(t, tn %in% sset))
  expect_dplyr_native(df, function(t) filter(t, tn %in% shift))
  expect_dplyr_native(df, function(t) filter(t, t %in% shift))
  expect_dplyr_native(df, function(t) filter(t, t %in% nyset))
  expect_dplyr_native(df, function(t) filter(t, tn %in% nyset))
  expect_dplyr_native(df, function(t) mutate(t, y = t %in% c(sset, NA), z = tn %in% nyset))
  expect_dplyr_native(df, function(t) t |> group_by(g) |> mutate(y = tn %in% sset))
})

test_that("timestamp %in% on 0-row data and with an empty set matches dplyr", {
  skip_if_no_gpu()
  df <- f41_df()
  dset <- f41_dset
  sset <- f41_sset
  expect_dplyr_both(df[0, ], function(t) filter(t, d %in% dset))
  expect_dplyr_both(df[0, ], function(t) mutate(t, y = tn %in% sset))
  expect_dplyr_both(df, function(t) mutate(t, y = d %in% as.Date(character())))
})

test_that("mixed-type and fractional %in% sets still match dplyr", {
  skip_if_no_gpu()
  df <- f41_df()
  dset <- f41_dset
  sset <- f41_sset
  frac <- structure(c(19723.5, 19725), class = "Date")
  expect_dplyr_both(df, function(t) filter(t, d %in% sset))
  expect_dplyr_both(df, function(t) filter(t, t %in% dset))
  expect_dplyr_both(df, function(t) filter(t, tn %in% dset))
  expect_dplyr_both(df, function(t) mutate(t, y = d %in% frac))
  expect_dplyr_both(df, function(t) filter(t, d %in% c(19723, 19792)))
  # a set that is a column, and a number against a Date set
  raw <- tibble::tibble(d = as.Date(c("2024-01-01", NA)), x = c(19723, 1))
  expect_same_as_dplyr(raw, function(t) mutate(t, y = d %in% x))
  expect_same_as_dplyr(raw, function(t) mutate(t, y = x %in% as.Date("2024-01-01")))
})

test_that("replace_values() over timestamps is native and keeps x's type and zone", {
  skip_if_no_gpu()
  df <- f41_df()
  expect_dplyr_native(df, function(t) {
    mutate(t, y = dplyr::replace_values(d, as.Date("2024-01-01") ~ as.Date("2030-06-01")))
  })
  expect_dplyr_native(df, function(t) {
    mutate(t, y = dplyr::replace_values(
      d, as.Date(c("2024-01-03", "2024-12-31")) ~ as.Date("2030-06-01")
    ))
  })
  expect_dplyr_native(df, function(t) {
    mutate(t, y = dplyr::replace_values(tn, f41_sset_shift ~ as.POSIXct("2030-01-01", tz = "UTC")))
  })
  expect_dplyr_native(df, function(t) {
    mutate(t, y = dplyr::replace_values(
      t, f41_sset ~ as.POSIXct("2030-01-01 08:00:00", tz = "America/New_York")
    ))
  })
})

# --- as.Date()/as.POSIXct() inside predicates ----------------------------

test_that("as.Date() of a Date or POSIXct inside a comparison is native", {
  skip_if_no_gpu()
  df <- f41_df()
  expect_dplyr_native(df, function(t) filter(t, as.Date(d) > as.Date("2024-01-02")))
  expect_dplyr_native(df, function(t) filter(t, as.Date(d) >= d))
  expect_dplyr_native(df, function(t) mutate(t, y = as.Date(d) > as.Date("2024-01-02")))
  expect_dplyr_native(df, function(t) filter(t, as.Date(t) == d))
  expect_dplyr_native(df, function(t) filter(t, as.Date(t) == as.Date("2024-01-01")))
  expect_dplyr_native(df, function(t) filter(t, as.Date(tn) == as.Date("2024-01-01")))
  expect_dplyr_native(df, function(t) filter(t, as.Date(tn) < as.Date("1970-01-01")))
  expect_dplyr_native(df, function(t) mutate(t, y = as.Date(tn) == d, z = as.Date(t) != as.Date(d)))
  expect_dplyr_native(df, function(t) t |> group_by(g) |> filter(as.Date(d) > as.Date("2024-01-02")))
})

test_that("as.POSIXct() of a Date inside a comparison is native", {
  skip_if_no_gpu()
  df <- f41_df()
  expect_dplyr_native(df, function(t) filter(t, as.POSIXct(d) > as.POSIXct("2024-01-02", tz = "UTC")))
  expect_dplyr_native(df, function(t) filter(t, as.POSIXct(d) <= t))
  expect_dplyr_native(df, function(t) mutate(t, y = as.POSIXct(d) == t))
  expect_dplyr_both(df, function(t) filter(t, as.POSIXct(d) <= tn))
})

test_that("date class remains on filter (dplyr #273)", {
  skip_if_no_gpu()
  x1 <- data.frame(
    date = seq.Date(as.Date("2013-01-01"), by = "1 days", length.out = 2),
    var = c(5, 8)
  )
  x2 <- x1
  x2$date <- x2$date + 1
  expect_dplyr_native(x1, function(t) filter(t, as.Date(date) > as.Date("2013-01-01")))
  expect_dplyr_native(x2, function(t) filter(t, as.Date(date) > as.Date("2013-01-01")))
  res <- collect(filter(tbl_gpu(x2), as.Date(date) > as.Date("2013-01-01")))
  expect_equal(class(res$date), "Date")
})

# --- mean()/median() of Date/POSIXct --------------------------------------

test_that("mean()/median() of a POSIXct in summarise() is native and keeps the zone", {
  skip_if_no_gpu()
  df <- f41_df()
  expect_dplyr_native(df, function(t) {
    summarise(t, m = mean(t, na.rm = TRUE), md = median(tn, na.rm = TRUE))
  })
  expect_dplyr_native(df, function(t) summarise(t, m = mean(tn), md = median(t)))
  expect_dplyr_native(df, function(t) {
    t |> group_by(g) |> summarise(m = mean(tn), md = median(t), mr = mean(t, na.rm = TRUE))
  })
  expect_dplyr_native(df, function(t) {
    summarise(t, m = mean(tn, na.rm = TRUE), md = median(tn, na.rm = TRUE), .by = g)
  })
  expect_dplyr_native(df, function(t) {
    t |> group_by(g) |> summarise(m = mean(tn, na.rm = TRUE)) |>
      filter(m > as.POSIXct("2024-02-01", tz = "UTC"))
  })
})

test_that("mean()/median() of a tz-less POSIXct keeps an empty tzone", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    g = c(1L, 1L, 2L),
    t = as.POSIXct(c("2024-01-01 00:00:00", "2024-01-02 00:00:00", "2024-06-01 10:00:00"))
  )
  expect_dplyr_native(df, function(t) t |> group_by(g) |> summarise(m = mean(t), md = median(t)))
  expect_dplyr_native(df, function(t) t |> group_by(g) |> mutate(m = mean(t)))
})

test_that("mean()/median() of a Date in summarise() is native", {
  skip_if_no_gpu()
  df <- f41_df()
  expect_no_warning(expect_dplyr_native(df, function(t) {
    t |> group_by(g) |> summarise(m = mean(d), md = median(d), mr = mean(d, na.rm = TRUE))
  }))
  expect_no_warning(expect_dplyr_native(df, function(t) summarise(t, md = median(d, na.rm = TRUE))))
  expect_no_warning(expect_dplyr_native(df, function(t) {
    summarise(t, m = median(d, na.rm = TRUE), .by = g)
  }))
  # The mean is a Date in the schema too: a whole-day shift of it stays native.
  expect_dplyr_native(df, function(t) {
    t |> group_by(g) |> summarise(m = mean(d, na.rm = TRUE)) |> mutate(y = m + 1L)
  })
})

test_that("a fractional Date mean/median is floored natively with the warning", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  # mean of the 5 non-NA days is 15865.2; dplyr keeps the fraction.
  f41_check_floored(f41_df(), function(t) summarise(t, m = mean(d, na.rm = TRUE)))
  df <- tibble::tibble(
    g = c(1L, 1L, 2L, 2L, 2L),
    d = as.Date(c("2024-01-01", "2024-01-02", "2023-12-30", "1969-12-31", "1969-12-31"))
  )
  f41_check_floored(df, function(t) t |> group_by(g) |> summarise(md = median(d), m = mean(d)),
                    floored = c("md", "m"))
  f41_check_floored(df, function(t) t |> group_by(g) |> mutate(m = mean(d)))
})

test_that("a fractional Date window mean names the user's output column", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    g = c(1L, 1L, 2L, 2L),
    d = as.Date(c("2024-01-01", "2024-01-02", "2023-12-30", "1969-12-31"))
  )
  expect_warning(
    got <- collect(mutate(tbl_gpu(df), mm = mean(d), .by = g)),
    "`mm`",
    class = "cuplyr_warning_fractional_date"
  )
  want <- mutate(df, mm = mean(d), .by = g)
  expect_equal(as.numeric(got$mm), floor(as.numeric(want$mm)))
})

test_that("window mean()/median() of Date/POSIXct in mutate() is native", {
  skip_if_no_gpu()
  df <- f41_df()
  expect_dplyr_native(df, function(t) t |> group_by(g) |> mutate(m = mean(tn), md = median(t)))
  expect_dplyr_native(df, function(t) mutate(t, m = median(tn, na.rm = TRUE), .by = g))
  expect_dplyr_native(df, function(t) mutate(t, m = mean(t, na.rm = TRUE), md = median(tn)))
  expect_no_warning(expect_dplyr_native(df, function(t) {
    t |> group_by(g) |> mutate(m = mean(d), md = median(d, na.rm = TRUE))
  }))
  expect_no_warning(expect_dplyr_native(df, function(t) mutate(t, md = median(d, na.rm = TRUE))))
})

test_that("mean()/median() of timestamps on empty input match dplyr", {
  skip_if_no_gpu()
  df <- f41_df()[0, ]
  expect_dplyr_both(df, function(t) t |> group_by(g) |> summarise(m = mean(tn), md = median(d)))
  expect_dplyr_both(df, function(t) t |> group_by(g) |> mutate(m = mean(tn), md = median(d)))

  # Ungrouped: one row. dplyr's mean is NaN with the class (NA in a GPU
  # timestamp column), its median NA.
  want <- summarise(df, m = mean(tn), md = median(t), dm = mean(d), dmd = median(d))
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(df, lazy = lazy)
    got <- collect(summarise(g, m = mean(tn), md = median(t), dm = mean(d), dmd = median(d)))
    expect_equal(nrow(got), 1L)
    for (col in names(want)) {
      expect_equal(class(got[[col]]), class(want[[col]]), info = col)
      expect_equal(attr(got[[col]], "tzone"), attr(want[[col]], "tzone"), info = col)
      expect_true(is.na(got[[col]]), info = col)
    }
  }
})

test_that("timestamp aggregates inside larger expressions still match dplyr", {
  skip_if_no_gpu()
  df <- f41_df()
  expect_dplyr_both(df, function(t) filter(t, t >= mean(t, na.rm = TRUE)))
  expect_dplyr_both(df, function(t) t |> group_by(g) |> filter(d <= median(d, na.rm = TRUE)))
  fractional <- df[!is.na(df$d), ]
  expect_same_as_dplyr(fractional, function(t) filter(t, d >= mean(d)))
  expect_dplyr_both(df, function(t) summarise(t, n = sum(d %in% f41_dset), m = max(tn, na.rm = TRUE)))
})

# --- a later dot reads the unrounded mean/median ----------------------------------

test_that("a later dot compares against dplyr's unfloored Date mean/median", {
  skip_if_no_gpu()
  df <- f41_dates()
  df2 <- df[1:2, ]
  f41_check_floored(df2, function(t) mutate(t, m = mean(d), early = d < m, on_mean = d == m))
  f41_check_floored(df, function(t) mutate(t, m = mean(d), early = d < m, .by = g))
  f41_check_floored(df, function(t) t |> group_by(g) |> mutate(m = median(d), late = d >= m))
  f41_check_floored(df2, function(t) transmute(t, d, m = mean(d), early = d < m))
})

test_that("a later dot never reads the floored column, whatever the spelling", {
  skip_if_no_gpu()
  df <- f41_dates()
  f41_check_floored(df, function(t) mutate(t, m = mean(d), early = .data$m > d))
  f41_check_floored(df, function(t) mutate(t, m = median(d), early = d < m, .by = g))
  f41_check_floored(df, function(t) mutate(t, m = mean(d, na.rm = TRUE), early = d < m, on = d == m))
  f41_check_floored(df, function(t) mutate(t, m = mean(d), early = dplyr::if_else(d < m, 1L, 0L)))
  # the reader comes after an unrelated dot, and feeds a third one
  f41_check_floored(df, function(t) mutate(t, m = mean(d), y = x + 1, early = d < m, z = early & y > 2))
  # a column the mean overwrites
  want <- mutate(df, d = mean(d), early = d == as.Date(19759))
  expect_warning(got <- collect(mutate(tbl_gpu(df), d = mean(d), early = d == as.Date(19759))),
                 class = "cuplyr_warning_fractional_date")
  expect_equal(got$early, want$early)
})

test_that("a native timestamp mean/median stays native when nothing reads it", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  f41_check_floored(f41_dates(), function(t) mutate(t, m = mean(d), y = x + 1, m2 = m, .by = g),
                    floored = c("m", "m2"))
})

test_that("a later dot compares against the unrounded POSIXct mean", {
  skip_if_no_gpu()
  df <- tibble::tibble(t = as.POSIXct(c(0, 1e-6), origin = "1970-01-01", tz = "UTC"))
  want <- tibble::as_tibble(mutate(df, m = mean(t), early = t < m))
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(df, lazy = lazy)
    got <- collect(mutate(g, m = mean(t), early = t < m))
    expect_identical(got$early, want$early)
    expect_lte(abs(as.numeric(got$m[1]) - as.numeric(want$m[1])), 1e-6)
  }
})

test_that("transmute() with a window call matches dplyr", {
  skip_if_no_gpu()
  df <- f41_dates()
  expect_dplyr_both(df, function(t) transmute(t, m = mean(x)))
  expect_same_as_dplyr(df, function(t) transmute(t, x, m = cumsum(x), e = x < m))
  expect_same_as_dplyr(df, function(t) t |> group_by(g) |> transmute(m = mean(x), y = x - m))
  # a mean that is a whole day
  whole <- tibble::tibble(d = as.Date(c("2024-01-01", "2024-01-03")))
  expect_same_as_dplyr(whole, function(t) transmute(t, m = mean(d)))
  expect_same_as_dplyr(whole, function(t) transmute(t, d, m = mean(d), early = d < m))
})

test_that("transmute() reads dplyr's fractional Date mean in a later dot", {
  skip_if_no_gpu()
  df <- f41_dates()
  f41_check_floored(df, function(t) transmute(t, d, m = mean(d), early = d < m))
  f41_check_floored(df, function(t) t |> group_by(g) |> transmute(d, m = median(d), late = d >= m))
  f41_check_floored(df, function(t) transmute(t, m = mean(d)))
})

test_that("a POSIXct mean rounds half away from zero, also past 2^52 microseconds", {
  skip_if_no_gpu()
  # half-microsecond means, either side of the epoch
  ties <- tibble::tibble(
    g = rep(1:4, each = 2),
    t = .POSIXct(c(0, 1e-6, -1e-6, 0, 2e-6, 3e-6, -3e-6, -2e-6), tz = "UTC")
  )
  got <- collect(summarise(tbl_gpu(ties), m = mean(t), .by = g))
  expect_equal(as.numeric(got$m), c(1e-6, -1e-6, 3e-6, -3e-6))
  # a one-row group: its mean is its value, odd microsecond counts included
  big <- tibble::tibble(
    k = 1:12,
    t = .POSIXct(7.2e9 + (0:11) * 1.000001e-6 + 1e-3, tz = "UTC")
  )
  gt <- tbl_gpu(big)
  stored <- collect(gt)$t
  got <- collect(summarise(gt, m = mean(t), .by = k))
  expect_identical(as.numeric(got$m), as.numeric(stored))
  got <- collect(mutate(gt, m = mean(t), .by = k))
  expect_identical(as.numeric(got$m), as.numeric(stored))
})

test_that("POSIXct mean/median round to microseconds, before and after 1970", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    g = c(1L, 1L, 2L, 2L, 2L),
    t = as.POSIXct(c("1969-12-31 23:59:59.5", "1970-01-01 00:00:00.000003",
                     "2024-01-01 00:00:01", "2024-01-01 00:00:02", NA), tz = "UTC")
  )
  withr::local_options(cuplyr.fallback = "error")
  pipeline <- function(d) {
    summarise(d, m = mean(t, na.rm = TRUE), md = median(t, na.rm = TRUE), .by = g)
  }
  want <- pipeline(df)
  got <- collect(pipeline(tbl_gpu(df)))
  # dplyr keeps sub-microsecond fractions of its double; the GPU rounds to the
  # microsecond like an upload does.
  expect_lte(max(abs(as.numeric(got$m) - as.numeric(want$m))), 1e-6)
  expect_lte(max(abs(as.numeric(got$md) - as.numeric(want$md))), 1e-6)
  expect_identical(got$g, want$g)
})
