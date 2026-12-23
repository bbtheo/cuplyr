# bit64::integer64 is uploaded as an exact cudf INT64 column and collects back to
# integer64. Verbs on it either match dplyr-on-integer64 exactly or run dplyr on the CPU;
# nothing may come back silently wrong.
#
# testthat's expect_equal() compares integer64 vectors loosely (it accepts
# 2^53 + 1 vs 2^53, and an integer64 vs a double with the same value), so every
# comparison here also goes through f96_canon(): classes must be identical and
# integer64 columns are compared as exact decimal strings.

f96_canon <- function(x) {
  x <- tibble::as_tibble(dplyr::ungroup(x))
  list(
    names = names(x),
    classes = unname(vapply(x, function(col) paste(class(col), collapse = "/"), character(1))),
    values = unname(lapply(x, function(col) {
      if (inherits(col, "integer64")) as.character(col) else col
    }))
  )
}

# dplyr oracle, eager AND lazy, plus the exact integer64 check.
f96_oracle <- function(df, pipeline, arrange_by = NULL) {
  eager <- expect_same_as_dplyr(df, pipeline, arrange_by = arrange_by)
  expect_identical(f96_canon(eager$gpu), f96_canon(eager$oracle), label = "eager (exact)")
  lazy <- expect_same_as_dplyr_lazy(df, pipeline, arrange_by = arrange_by)
  expect_identical(f96_canon(lazy$gpu), f96_canon(lazy$oracle), label = "lazy (exact)")
  invisible(eager)
}

# The same, and a CPU fallback is an error.
f96_native <- function(df, pipeline) {
  withr::local_options(cuplyr.fallback = "error")
  f96_oracle(df, pipeline)
}

f96_i64 <- function(x) bit64::as.integer64(x)

f96_df <- function() {
  tibble::tibble(
    g = c(1L, 1L, 2L, 2L, 3L, 3L, 1L, 2L, 3L),
    x = f96_i64(c("0", "-1", "1", NA, "9007199254740993", "9007199254740992",
                  "-9007199254740993", "9223372036854775807", "-9223372036854775807")),
    y = f96_i64(c("0", "1", "1", "5", "9007199254740993", "9007199254740993",
                  NA, "9223372036854775807", "-1")),
    i = c(0L, -2L, 1L, 4L, NA, 7L, 3L, 2L, 1L),
    v = c(0.5, 1, 2, 3, 4, 5, 6, 7, NA)
  )
}

f96_schema_type <- function(t, col) {
  s <- unclass(t)$schema
  unname(s$types[match(col, s$names)])
}

# --- Upload / collect ---

test_that("the F91 repro: integer64 values survive tbl_gpu() |> collect()", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(x = f96_i64(c(1, NA, 3)))
  for (lazy in c(FALSE, TRUE)) {
    out <- tbl_gpu(df, lazy = lazy) |> collect()
    expect_s3_class(out$x, "integer64")
    expect_identical(as.character(out$x), c("1", NA, "3"))
    expect_identical(out, df)
  }
})

test_that("integer64 round-trips exactly as INT64, eager and lazy, with no warning", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  for (lazy in c(FALSE, TRUE)) {
    expect_no_warning(g <- tbl_gpu(df, lazy = lazy))
    expect_identical(f96_schema_type(g, "x"), "INT64")
    expect_identical(f96_schema_type(g, "y"), "INT64")
    expect_no_warning(out <- collect(g))
    expect_identical(out, df)
    expect_identical(as.character(out$x), as.character(df$x))
    # the int64 extremes (INT64_MIN is NA in bit64) and 2^53 + 1
    expect_identical(as.character(out$x[8:9]),
                     c("9223372036854775807", "-9223372036854775807"))
    expect_identical(as.character(out$x[5]), "9007199254740993")
    expect_true(is.na(out$x[4]))
  }
})

test_that("zero-row and all-NA integer64 columns round-trip", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  for (df in list(
    tibble::tibble(x = bit64::integer64(0)),
    tibble::tibble(x = f96_i64(c(NA, NA)), i = 1:2)
  )) {
    for (lazy in c(FALSE, TRUE)) {
      expect_no_warning(out <- collect(tbl_gpu(df, lazy = lazy)))
      expect_identical(out, df)
    }
  }
})

test_that("pull(), `$` and as.data.frame() give integer64", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(df, lazy = lazy)
    expect_identical(pull(g, x), df$x)
    expect_identical(g$x, df$x)
    expect_identical(as.data.frame(g)$y, df$y)
  }
})

test_that("print() and glimpse() show integer64 like a tibble does", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  g <- tbl_gpu(df, lazy = FALSE)
  expect_no_warning(out <- capture.output(print(g)))
  expect_true(any(grepl("<int64>", out, fixed = TRUE)))
  gpu_lines <- capture.output(glimpse(g))
  cpu_lines <- capture.output(glimpse(df))
  expect_identical(grep("^\\$ x ", gpu_lines, value = TRUE),
                   grep("^\\$ x ", cpu_lines, value = TRUE))
  # a lazy table with pending ops previews the same column
  gl <- tbl_gpu(df, lazy = TRUE) |> filter(g > 0L)
  expect_identical(grep("^\\$ x ", capture.output(glimpse(gl)), value = TRUE),
                   grep("^\\$ x ", cpu_lines, value = TRUE))
})

test_that("without bit64 an INT64 column collects to double, warning only past 2^53 and naming the column", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(
    small = f96_i64(c(1, NA, 3)),
    big = f96_i64(c("9007199254740993", "1", NA))
  )
  g <- tbl_gpu(df, lazy = FALSE)
  local_mocked_bindings(bit64_available = function() FALSE)
  expect_no_warning(out_small <- collect(select(g, small)))
  expect_identical(out_small$small, c(1, NA, 3))
  w <- expect_warning(out <- collect(g), class = "cuplyr_warning_int64_precision")
  expect_match(conditionMessage(w), "big", fixed = TRUE)
  expect_no_match(conditionMessage(w), "small", fixed = TRUE)
  expect_type(out$big, "double")
  expect_identical(out$big[2:3], c(1, NA))
  expect_equal(out$big[1], 9007199254740992)
})

# --- Row verbs: filter / arrange / distinct / group_by ---

test_that("filter() comparisons on integer64 match dplyr exactly", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  f96_oracle(df, function(t) filter(t, x > 0L))
  f96_oracle(df, function(t) filter(t, x <= -1))
  # a double literal next to 2^53 + 1: bit64 compares in integer64, so this is
  # FALSE for 9007199254740993 (a FLOAT64 comparison would say TRUE)
  f96_oracle(df, function(t) filter(t, x == 9007199254740992))
  f96_oracle(df, function(t) filter(t, x != 9007199254740992))
  # bit64 truncates a fractional double operand: 2 >= 2.5 is TRUE there
  f96_oracle(tibble::tibble(x = f96_i64(c(1, 2, 3, NA))), function(t) filter(t, x >= 2.5))
  f96_oracle(df, function(t) filter(t, x > i))
  f96_oracle(df, function(t) filter(t, x == y))
  f96_oracle(df, function(t) filter(t, x < y | is.na(y)))
  f96_oracle(df, function(t) filter(t, x >= v))
  f96_oracle(df, function(t) filter(t, is.na(x)))
  f96_oracle(df, function(t) filter(t, !is.na(x), g == 3L))
  f96_oracle(df, function(t) filter(group_by(t, g), x == max(x, na.rm = TRUE)))
})

test_that("integer64 values from the environment are exact in filter()/mutate()", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  k <- f96_i64("9007199254740993")
  f96_oracle(df, function(t) filter(t, x == k))
  f96_oracle(df, function(t) filter(t, x == !!k))
  f96_oracle(df, function(t) filter(t, i < bit64::as.integer64(2)))
  f96_oracle(df, function(t) filter(t, x %in% f96_i64(c("9007199254740993", "-1", NA))))
  f96_oracle(df, function(t) mutate(t, z = bit64::as.integer64(7)))
  f96_oracle(df, function(t) mutate(t, z = k))
  f96_oracle(df, function(t) mutate(t, z = i + k))
})

test_that("arrange() orders integer64 exactly (neighbours of 2^53 included)", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  f96_oracle(df, function(t) arrange(t, x))
  f96_oracle(df, function(t) arrange(t, desc(x)))
  f96_oracle(df, function(t) arrange(t, y, desc(x)))
  f96_oracle(df, function(t) arrange(group_by(t, g), x, .by_group = TRUE))
})

test_that("distinct(), count() and group_by() keep 2^53 and 2^53 + 1 apart", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  f96_oracle(df, function(t) distinct(t, y))
  f96_oracle(df, function(t) distinct(t, x, y))
  f96_oracle(df, function(t) count(t, y))
  f96_oracle(df, function(t) t |> group_by(y) |> summarise(n = n(), s = sum(i, na.rm = TRUE)))
  f96_oracle(df, function(t) t |> group_by(y, g) |> summarise(n = n(), .groups = "drop"))
  f96_oracle(df, function(t) t |> group_by(y) |> mutate(r = dplyr::row_number()))
  f96_oracle(df, function(t) select(t, where(is.numeric)))
})

# --- summarise / mutate on integer64 values ---

test_that("summarise() over integer64 matches dplyr-on-bit64", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  # group 2 holds 1 and the int64 max: sum(na.rm = TRUE) overflows to NA (with
  # bit64's warning), group 3 does not
  suppressWarnings(f96_oracle(df, function(t) t |> group_by(g) |> summarise(
    n = n(), s = sum(x), s2 = sum(x, na.rm = TRUE),
    mn = min(x), mx = max(x), nd = n_distinct(x), nd2 = n_distinct(x, na.rm = TRUE)
  )))
  f96_oracle(df, function(t) t |> group_by(g) |> summarise(m = mean(y, na.rm = TRUE), f = dplyr::first(y)))
  f96_oracle(df, function(t) summarise(t, nd = n_distinct(y), n = n()))
  f96_oracle(df, function(t) t |> filter(g == 1L) |> summarise(s = sum(x), mx = max(y, na.rm = TRUE)))
  f96_oracle(df, function(t) t |> filter(g > 5L) |> summarise(s = sum(x), n = n()))
})

test_that("mutate() arithmetic and conversions on integer64 match dplyr-on-bit64", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  suppressWarnings({
    # x + 1L overflows at the int64 max: NA with bit64's warning
    f96_oracle(df, function(t) mutate(t, a = x + 1L, b = x - y, c = x * 2L, d = -x))
    f96_oracle(df, function(t) mutate(t, a = x + 1.5, b = y / 2L, c = y %/% 2L, d = y %% 3L))
  })
  f96_oracle(df, function(t) mutate(t, z = x))
  f96_oracle(df, function(t) mutate(t, a = x > y, b = is.na(x), c = x == i))
  # as.numeric() of the int64 extremes: bit64 warns "integer precision lost"
  suppressWarnings(f96_oracle(df, function(t) mutate(t, a = as.numeric(y), b = as.character(x))))
  suppressWarnings(f96_oracle(df, function(t) mutate(t, a = as.integer(y))))
  f96_oracle(df, function(t) mutate(t, z = dplyr::if_else(x > 0L, x, f96_i64(0))))
  f96_oracle(df, function(t) mutate(t, l = dplyr::lag(x), r = dplyr::min_rank(x), rn = dplyr::row_number(y)))
  suppressWarnings(f96_oracle(df, function(t) t |> group_by(g) |> mutate(s = sum(y), r = dplyr::min_rank(x))))
})

# --- Joins ---

test_that("joins on an integer64 key match exactly", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  keys <- tibble::tibble(
    x = f96_i64(c("9007199254740992", "9007199254740993", NA, "-1", "42")),
    w = 1:5
  )
  f96_oracle(df, function(t) inner_join(t, table_like(t, keys), by = "x"))
  f96_oracle(df, function(t) left_join(t, table_like(t, keys), by = "x"))
  f96_oracle(df, function(t) inner_join(t, table_like(t, keys), by = "x", na_matches = "never"))
  f96_oracle(df, function(t) semi_join(t, table_like(t, keys), by = "x"))
  f96_oracle(df, function(t) anti_join(t, table_like(t, keys), by = "x"))
  f96_oracle(keys, function(t) right_join(t, table_like(t, select(df, x, g)), by = "x"))
  f96_oracle(df, function(t) inner_join(t, table_like(t, rename(keys, y = x)), by = "y"))
})

test_that("integer64 joined with integer gives an integer64 key, as in dplyr", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  ki <- tibble::tibble(x = c(-1L, 1L, NA, 99L), w = 1:4)
  f96_oracle(df, function(t) left_join(t, table_like(t, ki), by = "x"))
  f96_oracle(ki, function(t) inner_join(t, table_like(t, select(df, x, g)), by = "x"))
})

test_that("integer64 joined with double is dplyr's incompatible-type error", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  kd <- tibble::tibble(x = c(-1, 1.5, NA), w = 1:3)
  expect_error(left_join(df, kd, by = "x"), class = "dplyr_error_join_incompatible_type")
  for (lazy in c(FALSE, TRUE)) {
    expect_error(
      collect(left_join(tbl_gpu(df, lazy = lazy), tbl_gpu(kd, lazy = lazy), by = "x")),
      class = "dplyr_error_join_incompatible_type"
    )
  }
})

# --- bind_rows / set operations (vctrs' common type) ---

test_that("bind_rows() gives vctrs' common type for integer64", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  a <- tibble::tibble(k = f96_i64(c("9007199254740993", NA)), n = 1:2)
  b_i64 <- tibble::tibble(k = f96_i64(c("-9223372036854775807", "5")))
  b_int <- tibble::tibble(k = c(7L, NA))
  b_lgl <- tibble::tibble(k = c(NA, NA))
  for (lazy in c(FALSE, TRUE)) {
    for (pair in list(list(a, b_i64), list(a, b_int), list(b_int, a), list(a, b_lgl))) {
      want <- dplyr::bind_rows(pair[[1]], pair[[2]])
      got <- collect(bind_rows(tbl_gpu(pair[[1]], lazy = lazy), tbl_gpu(pair[[2]], lazy = lazy)))
      expect_identical(f96_canon(got), f96_canon(want))
    }
  }
})

test_that("bind_rows() of integer64 and double is vctrs' incompatible-type error", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  a <- tibble::tibble(k = f96_i64(c(1, NA)))
  b <- tibble::tibble(k = c(2.5, 3))
  expect_error(dplyr::bind_rows(a, b), class = "vctrs_error_incompatible_type")
  for (lazy in c(FALSE, TRUE)) {
    expect_error(
      collect(bind_rows(tbl_gpu(a, lazy = lazy), tbl_gpu(b, lazy = lazy))),
      class = "vctrs_error_incompatible_type"
    )
  }
})

test_that("set operations on integer64 match dplyr exactly", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  a <- tibble::tibble(k = f96_i64(c("9007199254740993", "9007199254740992", NA, "1")))
  b <- tibble::tibble(k = f96_i64(c("9007199254740992", NA, "2")))
  bi <- tibble::tibble(k = c(1L, 3L))
  f96_oracle(a, function(t) dplyr::union(t, table_like(t, b)))
  f96_oracle(a, function(t) dplyr::union_all(t, table_like(t, b)))
  f96_oracle(a, function(t) dplyr::intersect(t, table_like(t, b)))
  f96_oracle(a, function(t) dplyr::setdiff(t, table_like(t, b)))
  f96_oracle(a, function(t) dplyr::union(t, table_like(t, bi)))
})

# --- Results that are INT64 inside libcudf keep dplyr's R types ---

test_that("counts, integer sums and roll_sum() keep the types dplyr gives", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    g = c(1L, 1L, 2L, 2L, NA),
    i = c(1L, 2L, 3L, NA, 5L),
    b = c(TRUE, FALSE, NA, TRUE, TRUE),
    v = c(1.5, 2, 3, NA, 5)
  )
  f96_oracle(df, function(t) count(t, g))
  f96_oracle(df, function(t) tally(t))
  f96_oracle(df, function(t) add_count(t, g))
  f96_oracle(df, function(t) t |> group_by(g) |> summarise(
    n = n(), s = sum(i, na.rm = TRUE), sb = sum(b, na.rm = TRUE), nd = n_distinct(i)
  ))
  f96_oracle(df, function(t) t |> group_by(g) |> mutate(n = n(), s = sum(i), cs = cumsum(b)))
  f96_oracle(df, function(t) mutate(t, r = roll_sum(i, 2), rb = roll_sum(b, 2)))
  f96_oracle(df, function(t) t |> group_by(g) |> slice_min(v, n = 1, with_ties = TRUE))
  f96_oracle(df, function(t) t |> group_by(g) |> slice_max(i, n = 1))
  tz <- tibble::tibble(t = as.POSIXct(c("2020-01-01 10:00:00", NA), tz = "UTC"), i = 1:2)
  f96_oracle(tz, function(t) mutate(t, t2 = t + 1, t3 = t - 3600))
})

# --- integer64 literals and lag()/lead() defaults, tidyselect predicates ---

test_that("negative and near-max integer64 literals compare exactly (their bits are NaN doubles)", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(x = f96_i64(c(-5, -1, 0, 3, NA)), i = c(-5L, -1L, 0L, 3L, NA))
  k <- f96_i64(-1)
  m <- f96_i64("9223372036854775807")
  f96_oracle(df, function(t) filter(t, x > k))
  f96_oracle(df, function(t) filter(t, i > k))
  f96_oracle(df, function(t) filter(t, x < m))
  f96_oracle(df, function(t) filter(t, x == !!f96_i64(-5)))
  f96_oracle(df, function(t) mutate(t, b = x == k, c = i <= k, d = x != m))
  f96_oracle(df, function(t) summarise(t, n = sum(x > k, na.rm = TRUE)))
})

test_that("an integer64 lag()/lead() default on an integer or double column is cast like vctrs does", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(i = 1:3, v = c(1.5, 2.5, 3.5))
  d5 <- f96_i64(5)
  f96_oracle(df, function(t) mutate(t, li = dplyr::lag(i, default = d5), lv = dplyr::lead(v, default = d5)))
  f96_oracle(df, function(t) mutate(t, li = dplyr::lag(i, default = bit64::NA_integer64_)))
})

test_that("tidyselect predicates see an integer64 column as integer64", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(x = f96_i64(c(1, 2)), v = c(1.5, 2.5), i = 1:2)
  f96_oracle(df, function(t) select(t, where(bit64::is.integer64)))
  f96_oracle(df, function(t) select(t, where(~ inherits(.x, "integer64"))))
  f96_oracle(df, function(t) mutate(t, across(where(bit64::is.integer64), as.character)))
  f96_oracle(df, function(t) relocate(t, where(bit64::is.integer64), .after = i))
})

# --- desc(), and NA_integer64_ against a timestamp ---

# dplyr's desc() is -xtfrm(x), and bit64 has no xtfrm() method, so desc() of an
# integer64 ranks the raw bits there (NA becomes 0, a negative value is NaN).
# That is dplyr's answer and the oracle here.
test_that("desc() of an integer64 in rank functions, order_by and top_n() matches dplyr", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(
    g = c(1L, 1L, 1L, 2L, 2L, 2L), i = 1:6,
    x = f96_i64(c("5", NA, "3", "-1", "9007199254740993", "2"))
  )
  f96_oracle(df, function(t) mutate(t, r = dplyr::min_rank(dplyr::desc(x)),
                                    rn = dplyr::row_number(dplyr::desc(x)),
                                    dr = dplyr::dense_rank(dplyr::desc(x))))
  f96_oracle(df, function(t) t |> group_by(g) |> mutate(r = dplyr::min_rank(dplyr::desc(x))))
  f96_oracle(df, function(t) mutate(t, l = dplyr::lag(i, order_by = dplyr::desc(x))))
  f96_oracle(df, function(t) mutate(t, s = dplyr::order_by(dplyr::desc(x), cumsum(i))))
  f96_oracle(df, function(t) dplyr::top_n(t, 5, x))
  f96_oracle(df, function(t) filter(t, dplyr::min_rank(dplyr::desc(x)) <= 2L))
})

test_that("a Date/POSIXct compared with NA_integer64_ gives dplyr's result, not an internal error", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(
    d = as.Date("2020-01-01") + 0:4,
    p = as.POSIXct("2020-01-01", tz = "UTC") + c(0, 60, NA, 120, 180)
  )
  f96_oracle(df, function(t) filter(t, d > bit64::NA_integer64_))
  f96_oracle(df, function(t) mutate(t, z = p == bit64::NA_integer64_))
})

# --- more shapes of each operation ---

test_that("rank functions, lag/lead and window aggregates of integer64 match dplyr", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  f96_oracle(df, function(t) dplyr::mutate(
    dplyr::group_by(t, y), r = dplyr::row_number()))
  f96_oracle(df, function(t) dplyr::mutate(
    t, l = dplyr::lag(x), ld = dplyr::lead(y), r = dplyr::min_rank(x),
    d = dplyr::dense_rank(y), rn = dplyr::row_number(y)))
  suppressWarnings(f96_oracle(df, function(t) dplyr::mutate(
    dplyr::group_by(t, g), s = sum(y), r = dplyr::min_rank(x))))
  f96_oracle(df, function(t) dplyr::mutate(t, z = dplyr::if_else(x > 0L, x, f96_i64(0))))
  suppressWarnings(f96_oracle(df, function(t) dplyr::summarise(
    dplyr::group_by(t, g), m = mean(y, na.rm = TRUE), f = dplyr::first(y), l = dplyr::last(x))))
})

test_that("lag() with a default and first()/last() of integer64 take dplyr's route", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  f96_oracle(df, function(t) dplyr::mutate(t, l = dplyr::lag(x, default = f96_i64(7))))
  f96_oracle(df, function(t) dplyr::mutate(t, l = dplyr::lead(x, 2L)))
})

test_that("the native integer64 operations raise no CPU fallback notice", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  k <- f96_i64("9007199254740993")
  f96_native(df, function(t) dplyr::filter(t, x > 0L))
  f96_native(df, function(t) dplyr::filter(t, x == 9007199254740992))
  f96_native(df, function(t) dplyr::filter(t, x == k, !is.na(y)))
  f96_native(df, function(t) dplyr::arrange(t, dplyr::desc(x)))
  f96_native(df, function(t) dplyr::mutate(t, r = dplyr::min_rank(x), l = dplyr::lag(y)))
  f96_native(df, function(t) dplyr::summarise(dplyr::group_by(t, y), n = dplyr::n()))
})

test_that("a whole double literal is compared as integer64, a fractional one as bit64 does", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  f96_oracle(df, function(t) dplyr::filter(t, x < 9007199254740993))
  f96_oracle(df, function(t) dplyr::filter(t, 9007199254740992 <= x))
  f96_oracle(df, function(t) dplyr::filter(t, x > -1.5))
  f96_oracle(df, function(t) dplyr::filter(t, x != NA_real_))
  f96_oracle(df, function(t) dplyr::filter(t, x != NA_integer_))
  suppressWarnings(f96_oracle(df, function(t) dplyr::filter(t, x >= 2^63)))
})

test_that("an integer64 NA literal and a length-1 integer64 vector are exact", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  f96_oracle(df, function(t) dplyr::mutate(t, z = bit64::NA_integer64_))
  f96_oracle(df, function(t) dplyr::filter(t, x == bit64::NA_integer64_))
  f96_oracle(df, function(t) dplyr::mutate(t, z = f96_i64("9223372036854775807")))
})

test_that("integer64 keys joined with integer keys, and non-equi joins", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- f96_df()
  ki <- tibble::tibble(x = c(0L, 1L, NA), w = 1:3)
  f96_oracle(df, function(t) inner_join(t, table_like(t, ki), by = "x"))
  f96_oracle(df, function(t) inner_join(t, table_like(t, ki), by = dplyr::join_by(x >= x)))
})

test_that("INT64 is integer64 only: a schema type decides the R class", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(i = c(1L, 2L, 3L, NA), b = c(TRUE, FALSE, NA, TRUE), d = c(1, 2, 3, 4))
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(df, lazy = lazy)
    out <- collect(dplyr::mutate(g, r = roll_sum(i, 2L), rb = roll_sum(b, 2L), rd = roll_sum(d, 2L)))
    expect_type(out$r, "double")
    expect_type(out$rb, "double")
    expect_false(inherits(out$r, "integer64"))
    expect_identical(unname(unclass(g)$schema$types[1]), "INT32")
  }
  expect_identical(
    unname(unclass(dplyr::mutate(tbl_gpu(df, lazy = FALSE), r = roll_sum(i, 2L)))$schema$types[4]),
    "FLOAT64"
  )
})

test_that("integer64 with a double in a set operation is an error, with an integer it widens", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  a <- tibble::tibble(k = f96_i64(c("9007199254740993", NA)))
  b <- tibble::tibble(k = c(2.5, 3))
  expect_error(dplyr::union(a, b), "not compatible", class = "rlang_error")
  for (lazy in c(FALSE, TRUE)) {
    expect_error(
      collect(dplyr::union(tbl_gpu(a, lazy = lazy), tbl_gpu(b, lazy = lazy))),
      "not compatible", class = "rlang_error"
    )
  }
})

test_that("a long glimpse line is cut like pillar's", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(
    a = 1:9,
    b = f96_i64(c("9007199254740993", "9007199254740992", "-9007199254740993", "1", "2", "3", "4", "5", NA)),
    c = f96_i64(c("9007199254740993", "9007199254740992", "-9007199254740993", "1", "2", "3", "4", "5", NA))
  )
  gpu <- capture.output(dplyr::glimpse(tbl_gpu(df, lazy = FALSE)))
  cpu <- capture.output(dplyr::glimpse(df))
  expect_identical(gpu, cpu)
})

# --- an integer64 value is handled by its bits or goes to the CPU, never read as a double ---

# dplyr and the GPU table (eager and lazy) all fail on `pipeline`, with
# dplyr's condition class and message
f96_both_error <- function(df, pipeline) {
  want <- tryCatch(pipeline(df), error = identity)
  expect_s3_class(want, "error")
  for (lazy in c(FALSE, TRUE)) {
    got <- tryCatch(collect(pipeline(tbl_gpu(df, lazy = lazy))), error = identity)
    expect_s3_class(got, "error")
    expect_identical(class(got), class(want))
    expect_identical(conditionMessage(got), conditionMessage(want))
  }
}

test_that("integer64 literals whose bits are NaN doubles compare exactly everywhere they can sit", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(
    x = f96_i64(c("-5", "-1", "0", "3", NA, "9223372036854775807", "9223372036854775806", "-4503599627370495")),
    i = c(-5L, -1L, 0L, 3L, NA, 7L, 1L, 2L),
    v = c(1.5, -1, 2, NA, 4, 5, 6, 7)
  )
  kn <- f96_i64(-1)
  km <- f96_i64("9223372036854775807")
  kq <- f96_i64("-4503599627370495")
  f96_oracle(df, function(t) dplyr::filter(t, x >= kq))
  f96_oracle(df, function(t) dplyr::filter(t, x < km))
  f96_oracle(df, function(t) dplyr::filter(t, x == km))
  f96_oracle(df, function(t) dplyr::filter(t, i != kn))
  f96_oracle(df, function(t) dplyr::filter(t, kn < x))
  f96_oracle(df, function(t) dplyr::filter(t, x > !!f96_i64(-1)))
  f96_oracle(df, function(t) dplyr::filter(t, x > bit64::as.integer64(-1)))
  f96_oracle(df, function(t) dplyr::filter(t, x > bit64::as.integer64("-4503599627370494")))
  f96_oracle(df, function(t) dplyr::filter(t, dplyr::between(x, kn, f96_i64(3))))
  f96_oracle(df, function(t) dplyr::filter(t, dplyr::between(i, kn, f96_i64(3))))
  f96_oracle(df, function(t) dplyr::mutate(t, z = x > kn, w = i == kn, u = kn == kn, q = kn < km, r = km == km))
  f96_oracle(df, function(t) dplyr::mutate(t, z = dplyr::if_else(x > kn, 1L, 0L)))
  f96_oracle(df, function(t) {
    dplyr::mutate(t, z = dplyr::case_when(x > kn ~ "a", i == kn ~ "b", .default = "c"))
  })
  f96_oracle(df, function(t) dplyr::mutate(t, z = ifelse(x <= kq, TRUE, FALSE)))
  f96_oracle(df, function(t) dplyr::mutate(dplyr::group_by(t, i > 0L), z = sum(x > kn, na.rm = TRUE)))
  f96_oracle(df, function(t) dplyr::summarise(t, n = sum(x > kn, na.rm = TRUE), m = sum(i < km, na.rm = TRUE)))
  f96_oracle(df, function(t) dplyr::mutate(t, z = is.na(x) | x > kq))
  f96_native(df, function(t) dplyr::filter(t, x > kn))
  f96_native(df, function(t) dplyr::filter(t, i > kn))
})

test_that("an integer64 lag()/lead() default is cast to x's type, or taken as bits when x is integer64", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(
    i = 1:4, v = c(1.5, 2.5, 3.5, NA), b = c(TRUE, FALSE, NA, TRUE),
    d = as.Date("2020-01-01") + 0:3, x = f96_i64(c("1", "-1", NA, "9223372036854775807"))
  )
  k5 <- f96_i64(5)
  kn <- f96_i64(-1)
  kna <- bit64::NA_integer64_
  f96_oracle(df, function(t) dplyr::mutate(t, a = dplyr::lag(i, default = kn), b2 = dplyr::lead(i, 2, k5)))
  f96_oracle(df, function(t) {
    dplyr::mutate(t, a = dplyr::lag(v, default = kn), b2 = dplyr::lead(v, default = kna))
  })
  f96_oracle(df, function(t) dplyr::mutate(t, a = dplyr::lag(i, default = kna)))
  f96_oracle(df, function(t) {
    dplyr::mutate(t, a = dplyr::lag(x, default = kna), b2 = dplyr::lead(x, default = NA))
  })
  f96_oracle(df, function(t) dplyr::mutate(t, a = dplyr::lag(x, default = f96_i64("9223372036854775807"))))
  f96_oracle(df, function(t) dplyr::mutate(t, a = dplyr::lag(x, default = 0L)))
  f96_both_error(df, function(t) dplyr::mutate(t, a = dplyr::lag(d, default = k5)))
})

test_that("an integer64 where dplyr wants a plain number is dplyr's call (error or value), not a read of the bits", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(i = c(-1L, 2L, NA, 4L), v = c(1.5, -1, 2, NA), s = c("ab", "cd", NA, "ef"))
  k2 <- f96_i64(2)
  kn <- f96_i64(-1)
  f96_both_error(df, function(t) dplyr::mutate(t, z = dplyr::lag(i, n = k2)))
  f96_both_error(df, function(t) dplyr::mutate(t, z = dplyr::lead(v, k2)))
  f96_both_error(df, function(t) dplyr::mutate(t, z = dplyr::ntile(i, k2)))
  f96_both_error(df, function(t) dplyr::slice(t, k2))
  # a vctrs error on both sides: x and a bound have no common type
  f96_both_error(df, function(t) dplyr::filter(t, dplyr::between(i, k2, 5)))
  f96_both_error(df, function(t) dplyr::filter(t, dplyr::between(v, kn, 5)))
  f96_both_error(df, function(t) dplyr::filter(t, dplyr::between(i, 1, k2)))
  # integer64 bounds and an integer x have one: integer64
  f96_oracle(df, function(t) dplyr::filter(t, dplyr::between(i, kn, k2)))
  f96_oracle(df, function(t) dplyr::mutate(t, z = dplyr::between(i, kn, f96_i64("9223372036854775807"))))
  # the same values that are numbers for dplyr
  f96_oracle(df, function(t) dplyr::mutate(t, z = dplyr::lag(i, n = 2L), w = dplyr::ntile(i, 2L)))
})

test_that("integer64 in the other literal positions is dplyr's route", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(
    g = c(1L, 1L, 2L), i = c(-1L, 2L, NA), x = f96_i64(c("-1", "2", NA)),
    d = as.Date("2020-01-01") + 0:2, p = as.POSIXct("2020-01-01", tz = "UTC") + c(0, 60, NA)
  )
  k2 <- f96_i64(2)
  kn <- f96_i64(-1)
  kv <- f96_i64(c(-1, 2))
  f96_oracle(df, function(t) dplyr::filter(t, i %in% kv))
  f96_oracle(df, function(t) dplyr::filter(t, x %in% kv))
  f96_oracle(df, function(t) dplyr::mutate(t, z = kn, w = c(kn, k2, kn)))
  f96_oracle(df, function(t) dplyr::mutate(t, z = dplyr::coalesce(i, kn), w = dplyr::if_else(is.na(i), k2, kn)))
  f96_oracle(df, function(t) dplyr::mutate(t, z = dplyr::na_if(i, kn), w = dplyr::na_if(x, kn)))
  f96_oracle(df, function(t) dplyr::mutate(t, z = dplyr::case_when(i > 0L ~ kn, .default = k2)))
  suppressWarnings(f96_oracle(df, function(t) dplyr::mutate(t, z = dplyr::recode(i, `-1` = k2))))
  f96_oracle(df, function(t) dplyr::mutate(t, z = i + kn, w = i * k2, u = -kn))
  f96_oracle(df, function(t) dplyr::summarise(t, z = kn, w = dplyr::nth(i, 2L, default = k2)))
  suppressWarnings(f96_oracle(df, function(t) dplyr::mutate(t, z = d + k2, w = p - kn)))
  suppressWarnings(f96_oracle(df, function(t) dplyr::filter(t, d > kn)))
})

test_that("tidyselect predicates see integer64 as integer64, and a double when bit64 is missing", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = f96_i64(c(1, 2, 3)), y = f96_i64(c(3, 2, 1)), v = c(1.5, 2.5, 3.5))
  f96_oracle(df, function(t) dplyr::rename_with(t, toupper, where(bit64::is.integer64)))
  f96_oracle(df, function(t) dplyr::mutate(t, dplyr::across(where(bit64::is.integer64), ~ .x > 1L)))
  f96_oracle(df, function(t) dplyr::filter(t, dplyr::if_all(where(bit64::is.integer64), ~ .x > 1L)))
  f96_oracle(df, function(t) {
    dplyr::summarise(dplyr::group_by(t, dplyr::across(where(bit64::is.integer64))), n = dplyr::n())
  })
  f96_oracle(df, function(t) dplyr::summarise(t, n = dplyr::n(), .by = where(bit64::is.integer64)))
  f96_oracle(df, function(t) dplyr::select(t, !where(bit64::is.integer64)))
  f96_oracle(df, function(t) dplyr::select(t, where(is.numeric) & !where(bit64::is.integer64)))
  local_mocked_bindings(bit64_available = function() FALSE)
  expect_identical(
    names(collect(dplyr::select(tbl_gpu(df), where(is.double)))),
    names(dplyr::select(tibble::tibble(g = 1L, x = 1, y = 1, v = 1), where(is.double)))
  )
  # without bit64 the columns are doubles, so nothing is an integer64
  expect_identical(names(collect(dplyr::select(tbl_gpu(df), where(~ inherits(.x, "integer64"))))),
                   character())
})

test_that("an integer64 key joined with a logical key matches dplyr", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(x = f96_i64(c("0", "1", NA, "9007199254740993")), i = 1:4)
  kl <- tibble::tibble(x = c(TRUE, FALSE, NA), w = 1:3)
  # vctrs' common type of integer64 and logical is integer64
  f96_oracle(df, function(t) left_join(t, table_like(t, kl), by = "x"))
})

# --- desc() is dplyr's -xtfrm() of the bits; a classed NA literal keeps its type ---

test_that("desc() of an integer64 goes to dplyr wherever cuplyr would read it as a sort direction", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(
    g = c(1L, 1L, 1L, 2L, 2L, 2L), i = 1:6,
    x = f96_i64(c("5", NA, "3", "-1", "9007199254740993", "2"))
  )
  f96_oracle(df, function(t) {
    dplyr::mutate(t, dplyr::across(x, ~ dplyr::min_rank(dplyr::desc(.x)), .names = "r"))
  })
  f96_oracle(df, function(t) dplyr::mutate(dplyr::group_by(t, g), r = dplyr::row_number(dplyr::desc(x)),
                                          d = dplyr::dense_rank(dplyr::desc(x))))
  f96_oracle(df, function(t) dplyr::filter(dplyr::group_by(t, g), dplyr::row_number(dplyr::desc(x)) == 2L))
  f96_oracle(df, function(t) dplyr::mutate(t, l = dplyr::lead(i, order_by = dplyr::desc(x)),
                                          l2 = dplyr::lag(i, 2L, order_by = dplyr::desc(x))))
  f96_oracle(df, function(t) dplyr::mutate(t, s = dplyr::with_order(dplyr::desc(x), cumsum, i)))
  f96_oracle(df, function(t) {
    dplyr::mutate(dplyr::group_by(t, g), s = dplyr::order_by(dplyr::desc(x), cumsum(i)))
  })
  f96_oracle(df, function(t) dplyr::mutate(t, f = dplyr::first(i, order_by = dplyr::desc(x)),
                                          n2 = dplyr::nth(i, 2L, order_by = dplyr::desc(x)),
                                          l = dplyr::last(i, order_by = dplyr::desc(x))))
  f96_oracle(df, function(t) {
    dplyr::summarise(dplyr::group_by(t, g), f = dplyr::first(i, order_by = dplyr::desc(x)))
  })
  f96_oracle(df, function(t) dplyr::top_n(dplyr::group_by(t, g), 2, x))
  f96_oracle(df, function(t) dplyr::slice_max(t, dplyr::desc(x), n = 2))
  f96_oracle(df, function(t) dplyr::arrange(t, dplyr::across(x, dplyr::desc)))
})

test_that("an integer64 sort key that is not desc() stays on the GPU", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(
    g = c(1L, 1L, 1L, 2L, 2L, 2L), i = 1:6,
    x = f96_i64(c("5", NA, "3", "-1", "9007199254740993", "2"))
  )
  f96_native(df, function(t) dplyr::arrange(t, dplyr::desc(x)))
  f96_native(df, function(t) dplyr::mutate(t, r = dplyr::min_rank(x), l = dplyr::lag(i, order_by = x)))
  f96_native(df, function(t) dplyr::mutate(t, l = dplyr::lag(i, order_by = -x)))
  f96_native(df, function(t) dplyr::mutate(t, r = dplyr::min_rank(dplyr::desc(i))))
  f96_native(df, function(t) dplyr::mutate(t, s = dplyr::order_by(x, cumsum(i))))
})

test_that("a Date/POSIXct against NA_integer64_ is dplyr's in every comparison shape", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(
    d = as.Date("2020-01-01") + 0:4,
    p = as.POSIXct("2020-01-01", tz = "UTC") + c(0, 60, NA, 120, 180),
    i = 1:5
  )
  na64 <- bit64::NA_integer64_
  f96_oracle(df, function(t) dplyr::mutate(t, z = bit64::NA_integer64_ <= d, w = p != na64))
  f96_oracle(df, function(t) dplyr::filter(t, na64 == p | i > 3L))
  f96_both_error(df, function(t) dplyr::mutate(t, z = dplyr::between(d, bit64::NA_integer64_, d)))
  # a plain numeric NA and a same-type timestamp NA still compare on the GPU
  f96_native(df, function(t) dplyr::mutate(t, z = d == NA_real_, w = p != NA_integer_,
                                          u = d < as.Date(NA)))
})
