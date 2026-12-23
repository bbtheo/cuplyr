# POSIXct time zone preservation.
#
# cuplyr keeps each POSIXct instant as UTC microseconds on the GPU; the
# column's `tzone` is R-side metadata that must survive upload, every verb
# and collect, and the datetime accessors must use it (wall clock in the
# column's zone, exact across DST switches).
#
# dplyr 1.2.1 / vctrs 0.7.3 / lubridate 1.9.5 behaviour:
#   - vec_ptype2(x, y) of two POSIXct keeps x's tzone, unless x is local
#     (""), then y's. Date + POSIXct -> POSIXct in the POSIXct's tzone.
#     bind_rows(), if_else(), coalesce(), case_when(), joins follow it.
#   - A Date cast to POSIXct(tz) is local midnight in tz (DST-dependent).
#   - t + 3600, lag(), min()/max()/first()/last() keep the tzone.
#   - as.Date(<POSIXct>) defaults to tz = "UTC" (R 4.6), so it gives the UTC
#     calendar day; lubridate::as_date() uses the column's tzone.
#   - A tz-less POSIXct (tzone "" or absent) is local time.
#
# The instants below sit on both sides of both 2024 US DST switches,
# including the repeated 01:30 hour of 3 November:
#   2024-03-10 06:59:59 UTC = 01:59:59 EST   2024-03-10 07:00:00 UTC = 03:00:00 EDT
#   2024-11-03 05:30:00 UTC = 01:30:00 EDT   2024-11-03 06:30:00 UTC = 01:30:00 EST
#   2024-11-04 03:00:00 UTC = 2024-11-03 22:00:00 EST

f32_instants <- function(tz) {
  x <- as.POSIXct(c("2024-03-10 06:59:59", "2024-03-10 07:00:00",
                    "2024-11-03 05:30:00", "2024-11-03 06:30:00",
                    "2024-11-04 03:00:00", NA), tz = "UTC")
  attr(x, "tzone") <- tz
  x
}

f32_df <- function(tz) {
  data.frame(t = f32_instants(tz), g = c(1, 1, 2, 2, 2, 2), v = 1:6)
}

# UTC, two fixed offsets (one with a half-hour offset), a DST zone.
f32_zones <- c("UTC", "Etc/GMT+5", "Asia/Kolkata", "America/New_York")

f32_accessors <- function(d) {
  dplyr::mutate(d,
    h = lubridate::hour(t), mi = lubridate::minute(t), s = lubridate::second(t),
    dd = lubridate::day(t), mo = lubridate::month(t), y = lubridate::year(t),
    wd = lubridate::wday(t), yd = lubridate::yday(t), q = lubridate::quarter(t)
  )
}

# -----------------------------------------------------------------------------
# 1. Upload / collect round trip
# -----------------------------------------------------------------------------

test_that("collect() keeps each POSIXct column's tzone", {
  skip_if_no_gpu()
  for (tz in c(f32_zones, "")) {
    expect_dplyr_both(f32_df(tz), function(d) d)
  }
  # two columns in different zones in one table
  df <- data.frame(a = f32_instants("America/New_York"), b = f32_instants("Asia/Kolkata"))
  expect_dplyr_both(df, function(d) d)
  out <- collect(tbl_gpu(df))
  expect_identical(attr(out$a, "tzone"), "America/New_York")
  expect_identical(attr(out$b, "tzone"), "Asia/Kolkata")
})

test_that("a POSIXct without a tzone attribute round-trips without one", {
  skip_if_no_gpu()
  df <- data.frame(g = 1:3)
  df$t <- .POSIXct(c(0, 3600, NA))
  expect_null(attr(df$t, "tzone"))
  out <- collect(tbl_gpu(df))
  expect_null(attr(out$t, "tzone"))
  expect_equal(unclass(out$t), unclass(df$t))
  out_lazy <- collect(dplyr::select(tbl_gpu(df, lazy = TRUE), t))
  expect_null(attr(out_lazy$t, "tzone"))
})

test_that("zero-row and all-NA POSIXct columns keep their tzone", {
  skip_if_no_gpu()
  df0 <- data.frame(t = f32_instants("America/New_York")[0], v = integer())
  expect_dplyr_both(df0, function(d) d)
  expect_dplyr_both(df0, function(d) dplyr::filter(d, v > 0L))
  dfna <- data.frame(t = f32_instants("Asia/Kolkata")[c(6, 6)], v = 1:2)
  expect_dplyr_both(dfna, function(d) d)
})

test_that("pull(), $, head() and print() see the column's zone", {
  skip_if_no_gpu()
  df <- f32_df("America/New_York")
  gt <- tbl_gpu(df)
  expect_identical(dplyr::pull(gt, t), df$t)
  expect_identical(gt$t, df$t)
  expect_identical(attr(collect(head(gt, 2))$t, "tzone"), "America/New_York")
  printed <- paste(utils::capture.output(print(gt)), collapse = "\n")
  expect_match(printed, "2024-03-10 01:59:59", fixed = TRUE)
  expect_no_match(printed, "2024-03-10 06:59:59", fixed = TRUE)
})

# -----------------------------------------------------------------------------
# 2. Verbs carry the tzone
# -----------------------------------------------------------------------------

test_that("row and column verbs keep the tzone", {
  skip_if_no_gpu()
  for (tz in c("America/New_York", "Etc/GMT+5", "")) {
    df <- f32_df(tz)
    expect_dplyr_both(df, function(d) dplyr::filter(d, v > 2L))
    expect_dplyr_both(df, function(d) dplyr::arrange(d, dplyr::desc(t)))
    expect_dplyr_both(df, function(d) dplyr::select(d, when = t, v))
    expect_dplyr_both(df, function(d) dplyr::rename(d, when = t))
    expect_dplyr_both(df, function(d) dplyr::slice(d, 2:4))
    expect_dplyr_both(df, function(d) dplyr::distinct(d, t))
    expect_dplyr_both(df, function(d) dplyr::relocate(d, v))
  }
})

test_that("mutate() copies and arithmetic keep the tzone", {
  skip_if_no_gpu()
  for (tz in c("America/New_York", "Asia/Kolkata", "")) {
    df <- f32_df(tz)
    expect_dplyr_both(df, function(d) dplyr::mutate(d, t2 = t, t3 = t + 3600, t4 = t - 60))
    expect_dplyr_both(df, function(d) dplyr::transmute(d, later = t + v))
    expect_dplyr_both(df, function(d) dplyr::mutate(d, prev = dplyr::lag(t), nxt = dplyr::lead(t)))
    expect_dplyr_both(df, function(d) {
      d |> dplyr::group_by(g) |> dplyr::mutate(prev = dplyr::lag(t))
    })
  }
})

test_that("summarise() min/max/first/last keep the tzone", {
  skip_if_no_gpu()
  for (tz in c("America/New_York", "Etc/GMT+5", "")) {
    df <- f32_df(tz)
    expect_dplyr_both(df, function(d) {
      dplyr::summarise(d, lo = min(t, na.rm = TRUE), hi = max(t, na.rm = TRUE),
                       f = dplyr::first(t), l = dplyr::last(t))
    })
    expect_dplyr_both(df, function(d) {
      d |> dplyr::group_by(g) |>
        dplyr::summarise(lo = min(t, na.rm = TRUE), hi = max(t, na.rm = TRUE))
    })
    # grouping by the POSIXct column keeps its tzone on the key
    expect_dplyr_both(df, function(d) d |> dplyr::group_by(t) |> dplyr::summarise(n = dplyr::n()))
    expect_dplyr_both(df, function(d) dplyr::count(d, t))
  }
})

test_that("a POSIXct literal compares as an instant", {
  skip_if_no_gpu()
  df <- f32_df("America/New_York")
  lit <- as.POSIXct("2024-03-10 03:00:00", tz = "America/New_York")
  expect_dplyr_both(df, function(d) dplyr::filter(d, t >= lit))
  expect_dplyr_both(df, function(d) dplyr::filter(d, t < as.POSIXct("2024-11-03 01:30:00", tz = "UTC")))
})

# -----------------------------------------------------------------------------
# 3. Datetime accessors use the column's zone
# -----------------------------------------------------------------------------

test_that("lubridate accessors give wall-clock values in the column's zone", {
  skip_if_no_gpu()
  for (tz in f32_zones) {
    expect_dplyr_both(f32_df(tz), f32_accessors)
  }
})

test_that("accessors on a tz-less column use the session's local zone", {
  skip_if_no_gpu()
  withr::local_timezone("America/Chicago")
  expect_dplyr_both(f32_df(""), f32_accessors)
  withr::local_timezone("UTC")
  expect_dplyr_both(f32_df(""), f32_accessors)
})

test_that("accessors respect the zone in grouped mutate, filter and summarise", {
  skip_if_no_gpu()
  df <- f32_df("America/New_York")
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(h = lubridate::hour(t))
  })
  expect_dplyr_both(df, function(d) dplyr::filter(d, lubridate::hour(t) == 1L))
  expect_dplyr_both(df, function(d) dplyr::filter(d, lubridate::day(t) == 3L))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |>
      dplyr::summarise(hmax = max(lubridate::hour(t), na.rm = TRUE))
  })
  # accessor on a derived POSIXct keeps using the zone
  expect_dplyr_both(df, function(d) dplyr::mutate(d, h = lubridate::hour(t + 3600)))
})

test_that("as_date() uses the column's zone, as.Date() uses UTC", {
  skip_if_no_gpu()
  for (tz in c("America/New_York", "Asia/Kolkata")) {
    df <- f32_df(tz)
    expect_dplyr_both(df, function(d) dplyr::mutate(d, D = lubridate::as_date(t)))
    expect_dplyr_both(df, function(d) dplyr::mutate(d, D = as.Date(t)))
  }
})

# -----------------------------------------------------------------------------
# 4. Combining zones follows vctrs
# -----------------------------------------------------------------------------

test_that("if_else(), coalesce() and case_when() take vctrs' common tzone", {
  skip_if_no_gpu()
  df <- f32_df("America/New_York")
  df$u <- f32_instants("UTC")[c(2, 1, 6, 4, 3, 5)]
  df$l <- f32_instants("")[c(3, 4, 5, 6, 1, 2)]
  expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::if_else(v > 3L, t, u)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::if_else(v > 3L, u, t)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::if_else(v > 3L, l, t)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::coalesce(t, u)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::coalesce(u, t)))
  expect_dplyr_both(df, function(d) {
    dplyr::mutate(d, z = dplyr::case_when(v > 4L ~ u, .default = t))
  })
})

test_that("bind_rows() and union() take vctrs' common tzone", {
  skip_if_no_gpu()
  ny <- data.frame(t = f32_instants("America/New_York"), v = 1:6)
  utc <- data.frame(t = f32_instants("UTC")[1:3], v = 7:9)
  loc <- data.frame(t = f32_instants("")[4:5], v = 10:11)
  expect_dplyr_both(ny, function(d) cuplyr::bind_rows(d, table_like(d, utc)))
  expect_dplyr_both(utc, function(d) cuplyr::bind_rows(d, table_like(d, ny)))
  expect_dplyr_both(loc, function(d) cuplyr::bind_rows(d, table_like(d, ny)))
  expect_dplyr_both(ny, function(d) dplyr::union(d, table_like(d, utc)), arrange_by = c("t", "v"))
})

test_that("bind_rows() of a Date and a zoned POSIXct casts to local midnight", {
  skip_if_no_gpu()
  dates <- data.frame(t = as.Date(c("2024-03-10", "2024-11-03", "2024-06-01")), v = 1:3)
  ny <- data.frame(t = f32_instants("America/New_York")[1:2], v = 4:5)
  expect_dplyr_both(dates, function(d) cuplyr::bind_rows(d, table_like(d, ny)))
  expect_dplyr_both(ny, function(d) cuplyr::bind_rows(d, table_like(d, dates)))
})

# -----------------------------------------------------------------------------
# 5. Joins
# -----------------------------------------------------------------------------

# NY midnight of 2024-03-10 (EST) is 05:00 UTC, of 2024-11-03 and 2024-06-01
# (EDT) 04:00 UTC. The 00:00 UTC rows would match if the Date were cast to
# UTC midnight instead.
f32_x_date <- data.frame(k = as.Date(c("2024-03-10", "2024-11-03", "2024-06-01", NA)), a = 1:4)
f32_y_ny <- local({
  k <- as.POSIXct(c("2024-03-10 05:00:00", "2024-11-03 04:00:00", "2024-06-01 04:00:00",
                    "2024-03-10 00:00:00", "2024-06-01 00:00:00"), tz = "UTC")
  attr(k, "tzone") <- "America/New_York"
  data.frame(k = k, b = 1:5)
})

test_that("Date x zoned POSIXct keys cast the Date to midnight in that zone", {
  skip_if_no_gpu()
  for (join in list(dplyr::left_join, dplyr::inner_join, dplyr::full_join)) {
    expect_dplyr_both(f32_x_date, function(d) join(d, table_like(d, f32_y_ny), by = "k"),
                arrange_by = c("k", "a", "b"))
    expect_dplyr_both(f32_y_ny, function(d) join(d, table_like(d, f32_x_date), by = "k"),
                arrange_by = c("k", "a", "b"))
  }
  expect_dplyr_both(f32_x_date, function(d) dplyr::semi_join(d, table_like(d, f32_y_ny), by = "k"))
  expect_dplyr_both(f32_x_date, function(d) {
    dplyr::left_join(d, table_like(d, f32_y_ny), by = "k", keep = TRUE)
  }, arrange_by = c("a", "b"))
})

test_that("Date x tz-less POSIXct keys use local midnight", {
  skip_if_no_gpu()
  withr::local_timezone("America/Chicago")
  y <- data.frame(k = as.POSIXct(c("2024-03-10 00:00:00", "2024-03-10 06:00:00")), b = 1:2)
  expect_dplyr_both(f32_x_date, function(d) dplyr::left_join(d, table_like(d, y), by = "k"),
              arrange_by = c("a", "b"))
})

test_that("POSIXct keys and columns keep their zones through joins", {
  skip_if_no_gpu()
  x <- data.frame(t = f32_instants("America/New_York")[1:5], a = 1:5)
  y_utc <- data.frame(t = f32_instants("UTC")[c(1, 3, 5)], b = 1:3,
                      seen = f32_instants("Asia/Kolkata")[1:3])
  for (join in list(dplyr::left_join, dplyr::inner_join, dplyr::right_join, dplyr::full_join)) {
    # merged key takes x's zone; y's non-key POSIXct keeps its own
    expect_dplyr_both(x, function(d) join(d, table_like(d, y_utc), by = "t"), arrange_by = c("a", "b"))
    expect_dplyr_both(y_utc, function(d) join(d, table_like(d, x), by = "t"), arrange_by = c("a", "b"))
  }
  # keep = TRUE: each side's key keeps its own zone
  expect_dplyr_both(x, function(d) {
    dplyr::left_join(d, table_like(d, y_utc), by = "t", keep = TRUE)
  }, arrange_by = c("a", "b"))
})

test_that("lazy pipelines keep zones through the optimizer", {
  skip_if_no_gpu()
  df <- f32_df("America/New_York")
  y <- data.frame(v = c(2L, 4L, 6L), seen = f32_instants("Asia/Kolkata")[1:3])
  expect_dplyr_both(df, function(d) {
    d |>
      dplyr::mutate(t2 = t + 60, h = lubridate::hour(t)) |>
      dplyr::filter(v > 1L) |>
      dplyr::left_join(table_like(d, y), by = "v") |>
      dplyr::select(t2, h, seen, v)
  })
  out <- tbl_gpu(df, lazy = TRUE) |> dplyr::mutate(t2 = t + 1) |> compute() |> collect()
  expect_identical(attr(out$t2, "tzone"), "America/New_York")
})

# -----------------------------------------------------------------------------
# 6. The zone rules and metadata carriers
# -----------------------------------------------------------------------------

# The tzone of each column, "<none>" where there is none
f32_zones_of <- function(x) {
  vapply(as.list(x), function(col) {
    z <- attr(col, "tzone")
    if (is.null(z)) "<none>" else z
  }, character(1))
}

test_that("tz_is_utc() resolves local time through the session zone", {
  expect_true(tz_is_utc("UTC"))
  expect_true(tz_is_utc("Etc/GMT+0"))
  expect_true(tz_is_utc("GMT"))
  expect_false(tz_is_utc("Etc/GMT+5"))
  expect_false(tz_is_utc("Europe/London"))
  expect_false(tz_is_utc(NULL))
  withr::local_timezone("UTC")
  expect_true(tz_is_utc(""))
  expect_true(tz_is_utc(NA_character_))
  withr::local_timezone("America/Chicago")
  expect_false(tz_is_utc(""))
  expect_false(tz_is_utc(NA_character_))
})

test_that("tz_fold() is vctrs' common tzone", {
  expect_identical(tz_fold("America/New_York", "UTC"), "America/New_York")
  expect_identical(tz_fold("", "UTC"), "UTC")
  expect_identical(tz_fold(NA_character_, "Asia/Kolkata"), "Asia/Kolkata")
  expect_identical(tz_fold(NULL, "UTC"), "UTC")
  expect_null(tz_fold(NULL, NULL))
  # the same rule as vctrs
  a <- f32_instants("")
  b <- f32_instants("Asia/Kolkata")
  expect_identical(attr(vctrs::vec_ptype2(a, b), "tzone"), "Asia/Kolkata")
})

test_that("ir_infer_tz() follows the operands", {
  schema <- list(
    names = c("a", "b", "d", "n"),
    types = c("TIMESTAMP_MICROSECONDS", "TIMESTAMP_MICROSECONDS", "TIMESTAMP_DAYS", "FLOAT64"),
    tz = c(a = "America/New_York", b = "")
  )
  col <- ir_col
  expect_identical(ir_infer_tz(col("a"), schema), "America/New_York")
  expect_identical(ir_infer_tz(col("n"), schema), "UTC")
  expect_identical(ir_infer_tz(ir_call("coalesce", list(col("b"), col("a"))), schema),
                   "America/New_York")
  expect_identical(ir_infer_tz(ir_call("coalesce", list(col("a"), col("b"))), schema),
                   "America/New_York")
  expect_identical(ir_infer_tz(ir_call("as_posixct", list(col("d"))), schema), "UTC")
  lit <- ir_lit_from_r(f32_instants("Asia/Kolkata")[1])
  expect_identical(ir_infer_tz(lit, schema), "Asia/Kolkata")
})

test_that("zones follow names<-, vctrs slicing and column assignment", {
  skip_if_no_gpu()
  df <- data.frame(t = f32_instants("America/New_York"), u = f32_instants("UTC"), v = 1:6)
  gt <- tbl_gpu(df)
  renamed <- gt
  names(renamed) <- c("x", "y", "z")
  expect_identical(f32_zones_of(collect(renamed))[1:2], c(x = "America/New_York", y = "UTC"))
  expect_identical(attr(collect(vctrs::vec_slice(gt, 1:2))$t, "tzone"), "America/New_York")

  gt$s <- f32_instants("Asia/Kolkata")
  gt[["u"]] <- f32_instants("Europe/Paris")
  expect_identical(
    f32_zones_of(collect(gt)),
    c(t = "America/New_York", u = "Europe/Paris", v = "<none>", s = "Asia/Kolkata")
  )
})

test_that("zones of duplicated column names follow their position", {
  skip_if_no_gpu()
  df <- data.frame(t = f32_instants("America/New_York"), u = f32_instants("UTC"),
                   t2 = f32_instants("Asia/Kolkata"), u2 = f32_instants("Etc/GMT+5"))
  gt <- tbl_gpu(df)
  names(gt) <- c("a", "a", "b", "b")
  zones <- c("America/New_York", "UTC", "Asia/Kolkata", "Etc/GMT+5")
  expect_identical(unname(f32_zones_of(collect(gt))), zones)
  expect_identical(unname(f32_zones_of(collect(head(gt, 2)))), zones)
  expect_identical(unname(f32_zones_of(collect(dplyr::distinct(gt)))), zones)
})

test_that("UTC and UTC-equivalent paths stay on the GPU", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- data.frame(u = f32_instants("UTC"), e = f32_instants("Etc/UTC"), v = 1:6)
  gt <- tbl_gpu(df)
  expect_no_error(collect(dplyr::mutate(
    gt, h = lubridate::hour(u), h2 = lubridate::hour(e), D = as.Date(u),
    E = lubridate::as_date(u), later = dplyr::if_else(v > 2L, u, e)
  )))
  d <- data.frame(k = as.Date("2024-03-10"), a = 1L)
  y <- data.frame(k = as.POSIXct("2024-03-10", tz = "UTC"), b = 1L)
  expect_no_error(collect(dplyr::left_join(tbl_gpu(d), tbl_gpu(y), by = "k")))
  expect_no_error(collect(cuplyr::bind_rows(tbl_gpu(d), dplyr::rename(tbl_gpu(y), a = b))))
  # a non-UTC zone is a (notified) CPU fallback
  gt_ny <- tbl_gpu(data.frame(t = f32_instants("America/New_York")))
  expect_error(collect(dplyr::mutate(gt_ny, h = lubridate::hour(t))), "fell back to CPU")
})

test_that("a tz-less column is native when the session zone is UTC", {
  skip_if_no_gpu()
  withr::local_timezone("UTC")
  withr::local_options(cuplyr.fallback = "error")
  gt <- tbl_gpu(data.frame(t = f32_instants("")))
  expect_no_error(collect(dplyr::mutate(gt, h = lubridate::hour(t))))
})

test_that("non-equi Date x zoned POSIXct keys cast to local midnight", {
  skip_if_no_gpu()
  d <- data.frame(k = as.Date(c("2024-03-10", "2024-11-03")), a = 1:2)
  y <- data.frame(k = f32_instants("America/New_York")[1:5], b = 1:5)
  expect_same_as_dplyr(d, function(x) {
    dplyr::inner_join(x, table_like(x, y), by = dplyr::join_by(k <= k))
  }, arrange_by = c("a", "b"))
})

test_that("a Date set-op with a zoned POSIXct goes to the CPU and keeps the zone", {
  skip_if_no_gpu()
  d <- data.frame(t = as.Date(c("2024-03-10", "2024-11-03")), a = 1:2)
  p <- data.frame(t = f32_instants("America/New_York")[1:2], a = 7:8)
  expect_same_as_dplyr(d, function(x) {
    dplyr::union(x, table_like(x, p))
  }, arrange_by = c("t", "a"))
})

test_that("window ops over POSIXct keep the zone and feed the accessors", {
  skip_if_no_gpu()
  df <- data.frame(t = f32_instants("America/New_York"), g = c(1, 1, 2, 2, 2, 2), v = 1:6)
  expect_same_as_dplyr(df, function(d) dplyr::mutate(d, h = lubridate::hour(dplyr::lag(t))))
  expect_same_as_dplyr(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(first_t = dplyr::first(t), last_t = dplyr::last(t))
  })
  expect_same_as_dplyr(df, function(d) dplyr::mutate(d, z = dplyr::if_else(v > 2L, t, NA)))
})

test_that("t + n works with a column or a double, and as.POSIXct() of a Date is UTC", {
  skip_if_no_gpu()
  df <- data.frame(t = f32_instants("America/New_York"), v = 1:6, n = c(0.5, 1, 2, 3, 4, 5))
  expect_same_as_dplyr(df, function(d) dplyr::mutate(d, a = t + v, b = t + n, c = t - n))
  expect_same_as_dplyr(df, function(d) dplyr::mutate(d, D = as.Date(t), P = as.POSIXct(D)))
})

test_that("print() and glimpse() show NA dates and zoned times", {
  skip_if_no_gpu()
  gt <- tbl_gpu(data.frame(d = as.Date(c("2020-01-01", NA)),
                           t = f32_instants("Asia/Kolkata")[c(1, 6)]))
  printed <- paste(utils::capture.output(print(gt)), collapse = "\n")
  expect_match(printed, "2020-01-01, NA", fixed = TRUE)
  expect_match(printed, "2024-03-10 12:29:59, NA", fixed = TRUE)
  glimpsed <- paste(utils::capture.output(dplyr::glimpse(gt)), collapse = "\n")
  expect_match(glimpsed, "2024-03-10 12:29:59", fixed = TRUE)
})

test_that("only a timestamp mix signals the timestamp CPU route; other uncombinable mixes the generic type route", {
  # A timestamp next to any other value type goes to the CPU, so dplyr
  # combines it (Date + POSIXct) or raises vctrs' own error (Date + number)
  for (types in list(c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS"),
                     c("TIMESTAMP_DAYS", "INT32"),
                     c("TIMESTAMP_MICROSECONDS", "FLOAT64"),
                     c("TIMESTAMP_MICROSECONDS", "STRING"))) {
    err <- tryCatch(ir_unify_types(types, "coalesce"), error = function(e) e)
    expect_s3_class(err, "cuplyr_timestamp_needs_cpu")
    expect_s3_class(err, "cuplyr_factor_needs_cpu")
  }
  err <- tryCatch(ir_unify_types(c("FLOAT64", "STRING"), "coalesce"), error = function(e) e)
  # no timestamp: vctrs can't combine them either, but by the generic type route
  expect_s3_class(err, "cuplyr_type_needs_cpu")
  expect_false(inherits(err, "cuplyr_timestamp_needs_cpu"))
})

test_that("ir_parse_quo() sends timestamp +/- numeric to the CPU, leaves the rest alone", {
  schema <- list(names = c("t", "t2", "d", "f", "n"),
                 types = c("TIMESTAMP_MICROSECONDS", "TIMESTAMP_MICROSECONDS",
                           "TIMESTAMP_DAYS", "DICTIONARY32", "FLOAT64"))
  expect_null(ir_parse_quo(rlang::quo(t + 3600), schema))
  expect_null(ir_parse_quo(rlang::quo(n - t), schema))
  # a Date shifted by a whole number of days is native; other shifts
  # (a fractional literal, a double column) go to the CPU
  expect_identical(ir_parse_quo(rlang::quo(d + 1), schema)$op, "date_add_days")
  expect_null(ir_parse_quo(rlang::quo(d + 0.5), schema))
  expect_null(ir_parse_quo(rlang::quo(d + n), schema))
  # timestamp - timestamp is a difftime: the CPU computes it, and the re-upload
  # raises a classed error unless the result drops it
  for (q in list(rlang::quo(t - t2), rlang::quo(d - d))) {
    expect_null(ir_parse_quo(q, schema))
  }
  # a factor expression is still returned as IR for ir_factor_rule()
  ir <- ir_parse_quo(rlang::quo(is.na(f - 1)), schema)
  expect_false(is.null(ir))
  expect_identical(ir_factor_rule(ir, schema), "cpu")
})

test_that("summarise() over a window op on a POSIXct column keeps the value's zone", {
  skip_if_no_gpu()
  for (zone in c("UTC", "America/New_York")) {
    df <- data.frame(t = f32_instants(zone)[1:5], g = c(1, 1, 2, 2, 2))
    pipelines <- list(
      function(d) dplyr::summarise(d, m = max(dplyr::lag(t), na.rm = TRUE)),
      function(d) dplyr::summarise(d, m = dplyr::first(dplyr::lead(t))),
      function(d) dplyr::summarise(dplyr::group_by(d, g), m = max(dplyr::lag(t), na.rm = TRUE))
    )
    for (p in pipelines) expect_dplyr_both(df, p)
  }
})

test_that("intersect()/setdiff() keep the common zone through a type promotion", {
  skip_if_no_gpu()
  x <- data.frame(t = f32_instants("America/New_York")[1:2], v = 1:2)
  y <- x
  y$v <- as.numeric(y$v)
  xl <- x
  attr(xl$t, "tzone") <- ""
  expect_dplyr_both(x, function(d) dplyr::intersect(d, table_like(d, y)), arrange_by = "v")
  expect_dplyr_both(x, function(d) dplyr::setdiff(d, table_like(d, y[1, ])), arrange_by = "v")
  expect_dplyr_both(xl, function(d) dplyr::intersect(d, table_like(d, x)), arrange_by = "v")
  expect_dplyr_both(x, function(d) dplyr::intersect(d, table_like(d, xl)), arrange_by = "v")
  expect_dplyr_both(xl, function(d) dplyr::setdiff(d, table_like(d, x[1, ])), arrange_by = "v")
  expect_dplyr_both(x, function(d) dplyr::semi_join(d, table_like(d, y), by = "v"), arrange_by = "v")
  expect_dplyr_both(x, function(d) dplyr::anti_join(d, table_like(d, y[1, ]), by = "v"), arrange_by = "v")
})

test_that("an absent tzone becomes \"\" exactly where dplyr/vctrs make it so", {
  skip_if_no_gpu()
  t0 <- as.POSIXct(c("2024-01-01 10:00:00", "2024-01-02 11:00:00", "2024-01-03 12:00:00"),
                   tz = "UTC")
  attr(t0, "tzone") <- NULL
  df <- data.frame(t = t0, g = c("a", "b", "a"), v = 1:3)
  pipelines <- list(
    # keep the attribute absent
    select = function(d) dplyr::select(d, t, v),
    rename = function(d) dplyr::rename(d, u = t),
    relocate = function(d) dplyr::relocate(d, v),
    copy = function(d) dplyr::mutate(d, t2 = t),
    plus = function(d) dplyr::mutate(d, t2 = t + 1),
    minus = function(d) dplyr::mutate(d, t2 = t - 60),
    other_col = function(d) dplyr::mutate(d, w = v + 1L),
    # become ""
    filter = function(d) dplyr::filter(d, v > 1L),
    arrange = function(d) dplyr::arrange(d, dplyr::desc(v)),
    slice = function(d) dplyr::slice(d, 1:2),
    head = function(d) head(d, 2),
    distinct = function(d) dplyr::distinct(d, t, g),
    summarise_key = function(d) dplyr::summarise(dplyr::group_by(d, t), n = dplyr::n()),
    summarise_max = function(d) dplyr::summarise(d, m = max(t)),
    lag = function(d) dplyr::mutate(d, l = dplyr::lag(t)),
    if_else = function(d) dplyr::mutate(d, l = dplyr::if_else(v > 1L, t, t)),
    coalesce = function(d) dplyr::mutate(d, l = dplyr::coalesce(t, t)),
    window_max = function(d) dplyr::mutate(d, m = max(t)),
    left_join = function(d) dplyr::left_join(d, table_like(d, df), by = "g", relationship = "many-to-many"),
    join_key = function(d) dplyr::inner_join(d, table_like(d, df), by = "t"),
    bind_rows = function(d) {
      if (is_tbl_gpu(d)) cuplyr::bind_rows(d, table_like(d, df)) else dplyr::bind_rows(d, table_like(d, df))
    },
    union_all = function(d) dplyr::union_all(d, table_like(d, df)),
    intersect = function(d) dplyr::intersect(d, table_like(d, df)),
    semi_join = function(d) dplyr::semi_join(d, table_like(d, df), by = "v"),
    anti_join = function(d) dplyr::anti_join(d, dplyr::filter(table_like(d, df), v > 1L), by = "v")
  )
  for (nm in names(pipelines)) expect_dplyr_both(df, pipelines[[nm]], info = nm)
})

# Each POSIXct-valued op has an explicit zone rule (ir_tz_of()): ops whose
# result is `x` cast back to x's type take x's zone, vctrs-common ops fold
# their value operands in order, and an op without a rule goes to the CPU.

f32_local_instants <- function() {
  .POSIXct(c(1710054000, 1710057600, NA, 1704103200), tz = "")
}

test_that("x-typed ops take x's zone, not the other operand's", {
  skip_if_no_gpu()
  withr::local_timezone("Europe/Helsinki")
  df <- data.frame(t = f32_local_instants(), v = c(1, NA, 3, 4))
  attr(df$t, "tzone") <- ""
  absent <- df
  attr(absent$t, "tzone") <- NULL
  u0 <- .POSIXct(1710054000, tz = "UTC")
  ny0 <- .POSIXct(1710054000, tz = "America/New_York")
  ny1 <- .POSIXct(1710061200, tz = "America/New_York")
  pipelines <- list(
    na_if_utc = function(d) dplyr::mutate(d, u = dplyr::na_if(t, u0)),
    na_if_ny = function(d) dplyr::mutate(d, u = dplyr::na_if(t, ny0)),
    replace_when_ny = function(d) dplyr::mutate(d, u = dplyr::replace_when(t, is.na(v) ~ ny1)),
    replace_values_ny = function(d) dplyr::mutate(d, u = dplyr::replace_values(t, NA ~ ny1)),
    lag_default_ny = function(d) dplyr::mutate(d, u = dplyr::lag(t, default = ny1)),
    lead_ny_cond = function(d) dplyr::mutate(d, u = dplyr::lead(dplyr::na_if(t, ny0)))
  )
  for (nm in names(pipelines)) {
    for (input in list(df, absent)) expect_dplyr_both(input, pipelines[[nm]], info = nm)
  }
})

test_that("an accessor over an x-typed op on a local column uses the local wall clock", {
  skip_if_no_gpu()
  withr::local_timezone("Europe/Helsinki")
  df <- data.frame(t = .POSIXct(c(1704103200, 1704106800, 0), tz = ""), v = 1:3)
  u0 <- .POSIXct(0, tz = "UTC")
  pipelines <- list(
    function(d) dplyr::mutate(d, h = lubridate::hour(dplyr::na_if(t, u0))),
    function(d) dplyr::mutate(d, h = lubridate::hour(dplyr::replace_when(t, v > 2L ~ u0))),
    function(d) dplyr::mutate(d, h = lubridate::hour(dplyr::lag(t, default = u0))),
    function(d) dplyr::mutate(d, h = lubridate::hour(dplyr::coalesce(dplyr::na_if(t, u0), t)))
  )
  for (p in pipelines) expect_dplyr_both(df, p)
  # and it is not computed natively (the native hour() is the UTC hour)
  withr::local_options(cuplyr.fallback = "error")
  expect_error(collect(pipelines[[1]](tbl_gpu(df))), "fell back to CPU")
  expect_error(collect(pipelines[[1]](as_lazy(tbl_gpu(df)))), "fell back to CPU")
})

test_that("vctrs-common ops fold the value operands in order", {
  skip_if_no_gpu()
  withr::local_timezone("Europe/Helsinki")
  df <- data.frame(l = f32_local_instants(), v = c(1, NA, 3, 4))
  df$u <- df$l
  attr(df$u, "tzone") <- "UTC"
  df$n <- df$l
  attr(df$n, "tzone") <- "America/New_York"
  pipelines <- list(
    function(d) dplyr::mutate(d, o = dplyr::if_else(v > 1, l, n)),
    function(d) dplyr::mutate(d, o = dplyr::if_else(v > 1, l, l, missing = u)),
    function(d) dplyr::mutate(d, o = dplyr::case_when(v > 1 ~ u, .default = n)),
    function(d) dplyr::mutate(d, o = dplyr::case_when(v > 1 ~ l, v > 3 ~ n, .default = u)),
    function(d) dplyr::mutate(d, o = dplyr::coalesce(l, n, u)),
    function(d) dplyr::mutate(d, o = dplyr::coalesce(dplyr::na_if(l, u), u))
  )
  for (p in pipelines) expect_dplyr_both(df, p)
})

test_that("POSIXct ops dplyr rejects (unary -, abs, cummax, cummin) go to the CPU", {
  skip_if_no_gpu()
  df <- data.frame(t = f32_instants("America/New_York"), v = 1:6)
  for (e in c("-t", "abs(t)", "cummax(t)", "cummin(t)", "lubridate::hour(cummax(t))")) {
    ex <- rlang::parse_expr(e)
    expect_error(dplyr::mutate(df, o = !!ex), info = e)
    withr::with_options(list(cuplyr.fallback = "error"), {
      expect_error(collect(dplyr::mutate(tbl_gpu(df), o = !!ex)), "fell back to CPU", info = e)
    })
  }
})

test_that("a Date mixed into an x-typed op on a POSIXct goes to the CPU", {
  skip_if_no_gpu()
  df <- data.frame(t = .POSIXct(c(1710043200, 1710057600, NA), tz = "America/New_York"),
                   v = c(1, NA, 3))
  d0 <- as.Date("2024-03-10")
  pipelines <- list(
    function(d) dplyr::mutate(d, o = dplyr::na_if(t, d0)),
    function(d) dplyr::mutate(d, o = dplyr::replace_when(t, is.na(v) ~ d0)),
    function(d) dplyr::mutate(d, o = dplyr::lag(t, default = d0)),
    function(d) dplyr::mutate(d, o = dplyr::lead(t, default = d0))
  )
  for (p in pipelines) expect_dplyr_both(df, p)
  # a Date x with a POSIXct replacement is a vctrs error in dplyr, not garbage
  dd <- data.frame(d = as.Date(c("2024-03-10", "2024-03-11", NA)), v = c(1, NA, 3))
  p0 <- .POSIXct(1710043200, tz = "America/New_York")
  expect_error(collect(dplyr::mutate(tbl_gpu(dd), o = dplyr::replace_when(d, is.na(v) ~ p0))))
  expect_error(collect(dplyr::mutate(tbl_gpu(dd), o = dplyr::na_if(d, p0))))
})

test_that("every registry op with a POSIXct result has a zone rule", {
  withr::local_timezone("Europe/Helsinki")
  schema <- list(names = c("l", "n", "b"),
                 types = c("TIMESTAMP_MICROSECONDS", "TIMESTAMP_MICROSECONDS", "BOOL8"),
                 tz = c(l = "", n = "America/New_York"))
  x_typed <- c("na_if", "replace_when", "lag", "lead", "first", "last", "nth",
               "min", "max", "mean", "median", "roll_min", "roll_max",
               # floor/ceiling_date keep x's zone, a bare shift too
               grep("^(floor|ceiling)_date_", names(ir_call_registry), value = TRUE),
               "ts_add_us", "ts_sub_us")
  common <- c("if_else", "case_when", "coalesce")
  for (op in names(ir_call_registry)) {
    for (k in 1:3) {
      # x local, every other operand New York; a leading BOOL8 condition for
      # the ops that take one
      args <- c(list(ir_col("l")), rep(list(ir_col("n")), k - 1L))
      if (op %in% c("if_else", "case_when") && k >= 2L) {
        args <- c(list(ir_col("b")), args)
      }
      ir <- ir_call(op, args)
      type <- tryCatch(unname(ir_infer_type(ir, schema)), error = function(e) NULL)
      if (!identical(type, "TIMESTAMP_MICROSECONDS")) next
      zone <- tryCatch(ir_tz_of(ir, schema), cuplyr_timestamp_needs_cpu = function(e) "<cpu>")
      info <- paste0(op, "/", k)
      if (op %in% x_typed) {
        expect_identical(zone, "", info = info)
      } else if (op %in% common) {
        expect_identical(zone, if (k == 1L) "" else "America/New_York", info = info)
      } else if (op == "as_posixct") {
        expect_identical(zone, "", info = info)
      } else if (grepl("^round_date_", op)) {
        # a local zone comes back as the session zone's name
        expect_identical(zone, "Europe/Helsinki", info = info)
      } else {
        # no rule: never claims a zone, the expression goes to the CPU
        expect_identical(zone, "<cpu>", info = info)
      }
      # never UTC with a local x and a non-UTC other operand
      expect_false(identical(zone, "UTC"), info = info)
    }
  }
})

test_that("a zone-only difference in bind_rows() is metadata, no column copy", {
  skip_if_no_gpu()
  a <- tbl_gpu(data.frame(t = f32_instants("America/New_York"), v = 1:6))
  b <- tbl_gpu(data.frame(t = f32_instants("UTC"), v = 1:6))
  target <- a$schema
  aligned <- align_to_schema(b, target)
  expect_identical(aligned$schema$tz, target$tz)
  expect_true(identical(aligned$ptr, b$ptr))  # the same device table
  expect_same_as_dplyr(data.frame(t = f32_instants("America/New_York"), v = 1:6), function(d) {
    other <- data.frame(t = f32_instants("UTC"), v = 1:6)
    if (is_tbl_gpu(d)) cuplyr::bind_rows(d, tbl_gpu(other)) else dplyr::bind_rows(d, other)
  })
})
