# F81: a Date/POSIXct value the GPU type can't hold becomes NA with one classed
# warning per upload.
#
# Contract (see the F81 design, `?tbl_gpu`):
#   - +-Inf: `cuplyr_warning_infinite_timestamp`.
#   - Finite beyond TIMESTAMP_DAYS' int32 days / TIMESTAMP_MICROSECONDS' int64
#     microseconds: `cuplyr_warning_timestamp_out_of_range`.
#   - Both also inherit `cuplyr_warning_timestamp_unrepresentable`.
#   - One warning per class per upload, naming every affected column with its
#     count: `d` (2 values), `t` (1 value).
#   - NA and NaN are legitimate nulls: no warning.

f81_inf <- "cuplyr_warning_infinite_timestamp"
f81_oor <- "cuplyr_warning_timestamp_out_of_range"
f81_parent <- "cuplyr_warning_timestamp_unrepresentable"

f81_cap <- function(expr) {
  warnings <- list()
  value <- withCallingHandlers(
    expr,
    warning = function(w) {
      warnings[[length(warnings) + 1L]] <<- w
      invokeRestart("muffleWarning")
    }
  )
  list(value = value, warnings = warnings)
}

f81_of <- function(cap, class) {
  Filter(function(w) inherits(w, class), cap$warnings)
}

# Exactly one warning of `class`, naming each column of `counts` with its number
# of values (c(d = 2)). Returns its message.
f81_one <- function(cap, class, counts = NULL) {
  got <- f81_of(cap, class)
  expect_length(got, 1L)
  if (length(got) == 0L) return("")
  # (cli may wrap a long message on spaces)
  msg <- gsub("\\s+", " ", conditionMessage(got[[1L]]))
  for (nm in names(counts)) {
    n <- counts[[nm]]
    expect_match(msg, sprintf("`%s` (%d value%s)", nm, n, if (n == 1) "" else "s"), fixed = TRUE)
  }
  msg
}

# `expr` gives that warning and no other. Returns its value.
f81_expect <- function(expr, class, counts) {
  cap <- f81_cap(expr)
  expect_length(cap$warnings, 1L)
  f81_one(cap, class, counts)
  cap$value
}

# `expr` gives no warning. Returns its value.
f81_quiet <- function(expr) {
  cap <- f81_cap(expr)
  expect_length(cap$warnings, 0L)
  cap$value
}

f81_ct <- function(x) as.POSIXct(x, origin = "1970-01-01", tz = "UTC")
f81_vals <- function(x) as.double(unclass(x))

f81_df <- tibble::tibble(
  a = 1:3,
  t = f81_ct(c(1, 2, NA)),
  d = as.Date(c(1, 2, NA))
)

# ---- +-Inf ----------------------------------------------------------------

test_that("+-Inf in a Date column warns once and collects NA", {
  skip_if_no_gpu()
  df <- tibble::tibble(d = as.Date(c(1, Inf, -Inf, NA, NaN)))
  for (lazy in c(FALSE, TRUE)) {
    cap <- f81_cap(collect(tbl_gpu(df, lazy = lazy)))
    f81_one(cap, f81_inf, c(d = 2))
    expect_length(cap$warnings, 1L)
    expect_s3_class(cap$warnings[[1L]], f81_parent)
    expect_s3_class(cap$warnings[[1L]], "rlang_warning")
    expect_s3_class(cap$value$d, "Date")
    expect_identical(f81_vals(cap$value$d), c(1, NA, NA, NA, NA))
  }
  # a single one is counted in the singular
  f81_expect(tbl_gpu(tibble::tibble(d = as.Date(c(1, Inf)))), f81_inf, c(d = 1))
})

test_that("+-Inf in a POSIXct column warns once, collects NA, keeps the zone", {
  skip_if_no_gpu()
  df <- tibble::tibble(t = as.POSIXct(c(1.5, Inf, -Inf, NA, NaN), origin = "1970-01-01",
                                      tz = "America/New_York"))
  for (lazy in c(FALSE, TRUE)) {
    got <- f81_expect(collect(tbl_gpu(df, lazy = lazy)), f81_inf, c(t = 2))
    expect_s3_class(got$t, "POSIXct")
    expect_identical(attr(got$t, "tzone"), "America/New_York")
    expect_identical(f81_vals(got$t), c(1.5, NA, NA, NA, NA))
  }
})

test_that("the upload warns once, later verbs and collect() do not warn again", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:3, d = as.Date(c(1, Inf, 3)))
  for (lazy in c(FALSE, TRUE)) {
    got <- f81_expect({
      g <- tbl_gpu(df, lazy = lazy)
      g |>
        mutate(b = a + 1L) |>
        filter(a > 0L) |>
        arrange(a) |>
        group_by(a) |>
        summarise(m = max(d), .groups = "drop") |>
        collect()
      collect(g)
    }, f81_inf, c(d = 1))
    expect_identical(f81_vals(got$d), c(1, NA, 3))
  }
})

test_that("several affected columns give one warning naming all of them", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    ok = as.Date(c(1, 2, 3)),
    d = as.Date(c(Inf, -Inf, 3)),
    x = c(1, Inf, 3),
    t = f81_ct(c(1, 2, Inf))
  )
  for (lazy in c(FALSE, TRUE)) {
    cap <- f81_cap(collect(tbl_gpu(df, lazy = lazy)))
    msg <- f81_one(cap, f81_inf, c(d = 2, t = 1))
    expect_no_match(msg, "`ok`")
    expect_no_match(msg, "`x`")
    expect_length(cap$warnings, 1L)
    # A plain double keeps its Inf.
    expect_identical(cap$value$x, c(1, Inf, 3))
  }
})

# ---- legitimate nulls -----------------------------------------------------

test_that("NA and NaN alone do not warn", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    d = as.Date(c(1, NA, NaN)),
    t = f81_ct(c(1, NA, NaN)),
    id = structure(c(1L, NA, 3L), class = "Date"),
    it = structure(c(1L, NA, 3L), class = c("POSIXct", "POSIXt"), tzone = "UTC"),
    allna = as.Date(c(NA_real_, NA_real_, NA_real_))
  )
  for (lazy in c(FALSE, TRUE)) {
    got <- f81_quiet(collect(tbl_gpu(df, lazy = lazy)))
    expect_identical(f81_vals(got$d), c(1, NA, NA))
    expect_identical(f81_vals(got$t), c(1, NA, NA))
    expect_identical(f81_vals(got$id), c(1, NA, 3))
    expect_identical(f81_vals(got$it), c(1, NA, 3))
  }
})

test_that("zero-row uploads do not warn", {
  skip_if_no_gpu()
  got <- f81_quiet(collect(tbl_gpu(tibble::tibble(d = as.Date(double()), t = f81_ct(double())))))
  expect_identical(nrow(got), 0L)
  expect_s3_class(got$d, "Date")
  expect_s3_class(got$t, "POSIXct")
})

test_that("ordinary, far-future and edge values round-trip without a warning", {
  skip_if_no_gpu()
  for (df in list(
    tibble::tibble(
      d = as.Date(c("0001-01-01", "1969-12-31", "9999-12-31")),
      t = f81_ct(c(-1e10, 0.25, 1e10))
    ),
    # the edges of int32 days and int64 microseconds
    tibble::tibble(
      d = as.Date(c(-2147483648, -2147483647, 2147483646, 2147483647)),
      t = f81_ct(c(-9223372036854, -9.2e12, 9.2e12, 9223372036854))
    )
  )) {
    got <- f81_quiet(collect(tbl_gpu(df)))
    expect_identical(f81_vals(got$d), f81_vals(df$d))
    expect_identical(f81_vals(got$t), f81_vals(df$t))
  }
})

# ---- finite but out of range ----------------------------------------------

test_that("Date values beyond int32 days warn and collect NA, not garbage", {
  skip_if_no_gpu()
  df <- tibble::tibble(d = as.Date(c(0, 3e9, -3e9, 1e300, -1e300, 5)))
  for (lazy in c(FALSE, TRUE)) {
    cap <- f81_cap(collect(tbl_gpu(df, lazy = lazy)))
    f81_one(cap, f81_oor, c(d = 4))
    expect_length(cap$warnings, 1L)
    expect_s3_class(cap$warnings[[1L]], f81_parent)
    expect_identical(f81_vals(cap$value$d), c(0, NA, NA, NA, NA, 5))
  }
})

test_that("just past the int32 edge is out of range, on the floored value", {
  skip_if_no_gpu()
  df <- tibble::tibble(d = as.Date(c(2147483648, -2147483649, -2147483648.5)))
  # (one warning: out of range is not also reported as fractional)
  got <- f81_expect(collect(tbl_gpu(df)), f81_oor, c(d = 3))
  expect_identical(f81_vals(got$d), c(NA_real_, NA_real_, NA_real_))
})

test_that("a fraction inside the top day still floors with the fractional warning", {
  skip_if_no_gpu()
  got <- f81_expect(collect(tbl_gpu(tibble::tibble(d = as.Date(2147483647.5)))),
                    "cuplyr_warning_fractional_date", NULL)
  expect_identical(f81_vals(got$d), 2147483647)
})

test_that("POSIXct values beyond int64 microseconds warn and collect NA", {
  skip_if_no_gpu()
  df <- tibble::tibble(t = f81_ct(c(1, 1e16, -1e16, 1e300, 9223372036855, -9223372036855)))
  for (lazy in c(FALSE, TRUE)) {
    got <- f81_expect(collect(tbl_gpu(df, lazy = lazy)), f81_oor, c(t = 5))
    expect_identical(f81_vals(got$t), c(1, NA, NA, NA, NA, NA))
  }
})

test_that("each kind has its own warning in one upload, fractions too", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    inf = as.Date(c(Inf, 1, 2)),
    far = as.Date(c(3e9, 1, 2)),
    both = f81_ct(c(Inf, 1e16, 1)),
    frac = as.Date(c(1.5, 2, 3))
  )
  cap <- f81_cap(collect(tbl_gpu(df)))
  expect_length(cap$warnings, 3L)
  expect_no_match(f81_one(cap, f81_inf, c(inf = 1, both = 1)), "`far`")
  expect_no_match(f81_one(cap, f81_oor, c(far = 1, both = 1)), "`inf`")
  expect_length(f81_of(cap, "cuplyr_warning_fractional_date"), 1L)
  expect_identical(f81_vals(cap$value$both), c(NA, NA, 1))
})

# ---- re-uploads of CPU results --------------------------------------------

test_that("a CPU-fallback result holding Inf or out-of-range values re-uploads with the warning", {
  skip_if_no_gpu()
  # (a function of the data's length: no constant the GPU could fill in)
  repeated <- function(value, x) rep(value, length(x))
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(f81_df, lazy = lazy)
    inf <- f81_expect(
      g |> mutate(e = repeated(as.Date(Inf), a), s = repeated(f81_ct(Inf), a)) |> collect(),
      f81_inf, c(e = 3, s = 3)
    )
    far <- f81_expect(
      g |> mutate(e = repeated(as.Date(3e9), a), s = repeated(f81_ct(1e16), a)) |> collect(),
      f81_oor, c(e = 3, s = 3)
    )
    for (got in list(inf, far)) {
      expect_true(all(is.na(got$e)))
      expect_true(all(is.na(got$s)))
      expect_identical(f81_vals(got$d), c(1, 2, NA))
    }
  }
})

test_that("a grouped CPU result warns once for the whole re-upload", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    f81_expect(
      tbl_gpu(f81_df, lazy = lazy) |>
        group_by(a) |>
        group_modify(~ tibble::tibble(q = as.Date(Inf))) |>
        collect(),
      f81_inf, c(q = 3)
    )
  }
})

test_that("other uploads of local data warn under the column's own name", {
  skip_if_no_gpu()
  g <- tbl_gpu(f81_df)

  y <- tibble::tibble(a = 1:3, far = as.Date(c(Inf, 1, 2)))
  f81_expect(collect(left_join(g, y, by = "a", copy = TRUE)), f81_inf, c(far = 1))

  more <- tibble::tibble(a = 9L, t = f81_ct(Inf), d = as.Date(3e9))
  cap <- f81_cap(collect(bind_rows(g, more)))
  f81_one(cap, f81_inf, c(t = 1))
  f81_one(cap, f81_oor, c(d = 1))
  expect_length(cap$warnings, 2L)
  expect_true(is.na(cap$value$t[4L]))
  expect_true(is.na(cap$value$d[4L]))

  got <- f81_expect({
    g2 <- g
    g2$e <- as.Date(c(1, Inf, 3))
    collect(g2)
  }, f81_inf, c(e = 1))
  expect_identical(f81_vals(got$e), c(1, NA, 3))
})

# ---- literals -------------------------------------------------------------

f81_pinf <- f81_ct(Inf)
f81_pbig <- f81_ct(1e16)
f81_dinf <- as.Date(Inf)
f81_dbig <- as.Date(3e9)

test_that("comparing with an infinite or out-of-range literal matches dplyr", {
  skip_if_no_gpu()
  pipelines <- list(
    function(x) filter(x, t < f81_pinf),
    function(x) filter(x, t < f81_pbig),
    function(x) filter(x, t > f81_pbig),
    function(x) filter(x, d < f81_dinf),
    function(x) filter(x, d < f81_dbig),
    function(x) filter(x, d == f81_dinf),
    function(x) filter(x, t %in% c(f81_pinf, f81_pbig, f81_ct(1))),
    function(x) filter(x, d %in% c(f81_dinf, f81_dbig, as.Date(1)))
  )
  for (p in pipelines) {
    cap <- f81_cap(expect_dplyr_both(f81_df, p))
    expect_length(f81_of(cap, f81_parent), 0L)
  }
})

test_that("a constant that can't be held warns under its output name", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(f81_df, lazy = lazy)
    got <- list(
      f81_expect(collect(mutate(g, e = f81_dinf)), f81_inf, c(e = 3)),
      f81_expect(collect(mutate(g, e = f81_pinf)), f81_inf, c(e = 3)),
      f81_expect(collect(mutate(g, e = f81_dbig)), f81_oor, c(e = 3)),
      f81_expect(collect(mutate(g, e = f81_pbig)), f81_oor, c(e = 3))
    )
    for (res in got) expect_true(all(is.na(res$e)))
    expect_s3_class(got[[2L]]$e, "POSIXct")
  }
})

test_that("a literal inside an expression gives NA for that row, with the warning", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(f81_df, lazy = lazy)
    got <- f81_expect(collect(mutate(g, e = dplyr::if_else(a > 1L, t, f81_pinf))), f81_inf, c(e = 1))
    expect_identical(f81_vals(got$e), c(NA, 2, NA))
    got <- f81_expect(collect(mutate(g, e = dplyr::coalesce(t, f81_pbig))), f81_oor, c(e = 1))
    expect_identical(f81_vals(got$e), c(1, 2, NA))
    got <- f81_expect(collect(mutate(g, e = dplyr::lag(t, default = f81_pinf))), f81_inf, c(e = 1))
    expect_identical(f81_vals(got$e), c(NA, 1, 2))
    got <- f81_expect(collect(mutate(g, e = dplyr::if_else(a > 1L, d, as.Date(3e9)))), f81_oor, c(e = 1))
    expect_identical(f81_vals(got$e), c(NA, 2, NA))
  }
})

test_that("a whole-column Date constant warns under its output name", {
  skip_if_no_gpu()
  # (the third one's fractional warning shares the upload and its naming)
  cases <- list(
    list(e = as.Date(c(1, Inf, 3)), class = f81_inf, counts = c(e = 1), value = c(1, NA, 3)),
    list(e = as.Date(c(1, 3e9, 3)), class = f81_oor, counts = c(e = 1), value = c(1, NA, 3)),
    list(e = as.Date(c(1.5, 2, 3)), class = "cuplyr_warning_fractional_date", value = c(1, 2, 3))
  )
  for (lazy in c(FALSE, TRUE)) {
    for (cs in cases) {
      cap <- f81_cap(collect(mutate(tbl_gpu(f81_df, lazy = lazy), e = cs$e)))
      expect_length(cap$warnings, 1L)
      msg <- f81_one(cap, cs$class, cs$counts)
      expect_match(msg, "`e`")
      expect_no_match(msg, "\\.\\.vec")
      expect_identical(f81_vals(cap$value$e), cs$value)
    }
  }
})

# ---- bind_cols() -----------------------------------------------------------

test_that("bind_cols() warns under the result's column names", {
  skip_if_no_gpu()
  zv <- as.Date(c(1, Inf, 3))
  sv <- f81_ct(c(1, 1e16, 3))
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(tibble::tibble(a = 1:3), lazy = lazy)

    # Named vectors.
    cap <- f81_cap(collect(bind_cols(g, z = zv, s = sv)))
    expect_named(cap$value, c("a", "z", "s"))
    f81_one(cap, f81_inf, c(z = 1))
    f81_one(cap, f81_oor, c(s = 1))
    expect_length(cap$warnings, 2L)
    expect_identical(f81_vals(cap$value$z), c(1, NA, 3))
    expect_identical(f81_vals(cap$value$s), c(1, NA, 3))

    # An unnamed vector carries its repaired name; so does a name repaired
    # because it clashes, from a vector and from a data frame.
    for (bind in list(
      function() bind_cols(g, zv),
      function() bind_cols(g, a = zv),
      function() bind_cols(g, tibble::tibble(a = zv))
    )) {
      cap <- suppressMessages(f81_cap(collect(bind())))
      new_name <- names(cap$value)[2L]
      expect_false(new_name %in% c("a", "value"))
      expect_no_match(f81_one(cap, f81_inf, stats::setNames(1, new_name)), "`value`", fixed = TRUE)
    }
  }
})

test_that("a named bind_cols() argument leaves the column names plain", {
  skip_if_no_gpu()
  tb <- tibble::tibble(a = 1:2)
  named_df <- function(x) bind_cols(x, foo = tibble::tibble(p = 3:4))
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(tb, lazy = lazy)
    expect_identical(names(named_df(g)), c("a", "p"))
    expect_identical(names(bind_cols(g, z = 3:4)), c("a", "z"))
  }
  later <- list(
    function(x) dplyr::setdiff(named_df(x), named_df(x)),
    function(x) select(named_df(x), dplyr::all_of(c("a", "p"))),
    function(x) rows_update(named_df(x), tibble::tibble(a = 1L, p = 9L), by = "a", copy = TRUE)
  )
  for (p in later) {
    expect_dplyr_both(tb, p)
  }
})
