# #160 acceptance tests: the dplyr oracle helpers compare column types and
# NaN/NA exactly.
#
# testthat 3e's expect_equal() compares with a numeric tolerance, so on its
# own it treats an integer column as equal to a double one and NaN as equal to
# NA (verified with tools/r):
#   expect_equal(tibble(x = 1L), tibble(x = 1))          # passes
#   expect_equal(tibble(x = NaN), tibble(x = NA_real_))  # passes
# The oracle helpers keep that tolerant value comparison and add an exact check
# of each column's type and of where the NaNs are.
#
# Contract pinned here:
# - expect_same_as_dplyr(), expect_same_as_dplyr_lazy() and
#   expect_parquet_same_as_dplyr() fail when a column is integer on one side and
#   double on the other, or NaN on one side and NA on the other, eager and lazy,
#   grouped and ungrouped, with 0 rows too. The failure names the column.
# - Identical results still pass (all supported column types, NA, NaN).
# - The opt-outs are explicit and carry a reason: `ignore_col_types` and
#   `ignore_nan` are FALSE (default) or one non-empty string saying why the
#   test needs the looser comparison. TRUE, "" or anything else is an error.
#   Each opt-out covers only its own check.
# - Unknown arguments are an error rather than silently swallowed by `...`
#   (a misspelled opt-out must not turn into no check at all).
#
# Every test changes only the dplyr (oracle) side of a pipeline, so the GPU
# side is the plain input round trip and the tests don't depend on any GPU verb
# beyond group_by().

# Run `expr`, swallowing the expectations it signals; return their outcomes
# ("success"/"failure") and the failure messages.
p160_outcomes <- function(expr) {
  outcomes <- character()
  messages <- character()
  withCallingHandlers(
    expr,
    expectation = function(e) {
      if (inherits(e, "expectation_success")) {
        outcomes <<- c(outcomes, "success")
      } else {
        outcomes <<- c(outcomes, "failure")
        messages <<- c(messages, conditionMessage(e))
      }
      invokeRestart("continue_test")
    }
  )
  list(outcomes = outcomes, messages = paste(messages, collapse = "\n"))
}

p160_expect_pass <- function(expr, label) {
  res <- p160_outcomes(expr)
  expect_true(length(res$outcomes) > 0, label = paste(label, "ran expectations"))
  expect_identical(res$messages, "", label = paste(label, "failure messages"))
  expect_false("failure" %in% res$outcomes, label = paste(label, "has no failure"))
}

p160_expect_fail <- function(expr, label, pattern = NULL) {
  res <- p160_outcomes(expr)
  expect_true("failure" %in% res$outcomes, label = paste(label, "fails"))
  if (!is.null(pattern)) {
    expect_match(res$messages, pattern, label = paste(label, "failure message"))
  }
}

p160_df <- function() {
  tibble::tibble(
    i = c(1L, NA, 3L, 4L),
    d = c(1.5, NA, NaN, -2),
    s = c("a", NA, "c", "a"),
    l = c(TRUE, NA, FALSE, TRUE),
    f = factor(c("u", NA, "v", "u")),
    dt = as.Date(c("2020-01-01", NA, "2021-06-30", "2022-02-02")),
    ts = as.POSIXct(c("2020-01-01 10:00:00", NA, "2021-06-30 12:30:00",
                      "2022-02-02 00:00:01"), tz = "UTC")
  )
}

# Only the dplyr side runs `f`; the GPU side returns its input unchanged.
p160_oracle_only <- function(f) {
  function(tbl) if (is_tbl_gpu(tbl)) tbl else f(tbl)
}

p160_identity <- function(tbl) tbl

test_that("identical results pass, eager and lazy, with NA and NaN", {
  skip_if_no_gpu()
  df <- p160_df()
  p160_expect_pass(expect_same_as_dplyr(df, p160_identity), "eager identity")
  p160_expect_pass(expect_same_as_dplyr_lazy(df, p160_identity), "lazy identity")

  grouped <- function(tbl) dplyr::group_by(tbl, s)
  p160_expect_pass(expect_same_as_dplyr(df, grouped), "eager grouped identity")
  p160_expect_pass(expect_same_as_dplyr_lazy(df, grouped), "lazy grouped identity")

  arranged <- function(tbl) tbl
  p160_expect_pass(expect_same_as_dplyr(df, arranged, arrange_by = "i"), "eager arrange_by")

  empty <- df[0, ]
  p160_expect_pass(expect_same_as_dplyr(empty, p160_identity), "eager 0 rows")
  p160_expect_pass(expect_same_as_dplyr_lazy(empty, p160_identity), "lazy 0 rows")
})

test_that("integer64 columns pass when identical", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  # the second value's bit pattern is a NaN when read as a double: the NaN
  # check must not look inside integer64 storage
  df <- tibble::tibble(
    k = bit64::as.integer64(c("1", "9221120237041090561", NA)),
    d = c(NaN, 1, NA)
  )
  p160_expect_pass(expect_same_as_dplyr(df, p160_identity), "eager integer64")
  p160_expect_pass(expect_same_as_dplyr_lazy(df, p160_identity), "lazy integer64")
})

test_that("factor levels that differ only in declared encoding pass", {
  skip_if_no_gpu()
  # cuplyr uploads latin1 levels as UTF-8 by design; the strings are equal, so
  # the type check must not tell them apart (waldo compares the level values)
  lv <- iconv("café", "UTF-8", "latin1")
  expect_identical(Encoding(lv), "latin1")
  df <- tibble::tibble(f = factor(c(lv, "b", NA)))
  p160_expect_pass(expect_same_as_dplyr(df, p160_identity), "eager latin1 levels")
  p160_expect_pass(expect_same_as_dplyr_lazy(df, p160_identity), "lazy latin1 levels")

  # different level values still fail
  other <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, f = factor(f, levels = c(lv, "b")))
  })
  p160_expect_fail(expect_same_as_dplyr(df, other), "latin1 levels reordered")
})

test_that("integer vs double fails, eager and lazy, and names the column", {
  skip_if_no_gpu()
  df <- p160_df()

  # dplyr side double, GPU side integer
  to_double <- p160_oracle_only(function(tbl) dplyr::mutate(tbl, i = as.double(i)))
  p160_expect_fail(expect_same_as_dplyr(df, to_double), "eager int vs double",
                   pattern = "\\bi\\b")
  p160_expect_fail(expect_same_as_dplyr_lazy(df, to_double), "lazy int vs double",
                   pattern = "\\bi\\b")

  # dplyr side integer, GPU side double
  df2 <- tibble::tibble(x = c(1, 2, NA))
  to_int <- p160_oracle_only(function(tbl) dplyr::mutate(tbl, x = as.integer(x)))
  p160_expect_fail(expect_same_as_dplyr(df2, to_int), "eager double vs int",
                   pattern = "\\bx\\b")
  p160_expect_fail(expect_same_as_dplyr_lazy(df2, to_int), "lazy double vs int",
                   pattern = "\\bx\\b")
})

test_that("integer vs double fails when grouped, with arrange_by and with 0 rows", {
  skip_if_no_gpu()
  df <- p160_df()

  grouped <- function(tbl) {
    tbl <- dplyr::group_by(tbl, s)
    if (is_tbl_gpu(tbl)) tbl else dplyr::mutate(tbl, i = as.double(i))
  }
  p160_expect_fail(expect_same_as_dplyr(df, grouped), "eager grouped int vs double")
  p160_expect_fail(expect_same_as_dplyr_lazy(df, grouped), "lazy grouped int vs double")

  to_double <- p160_oracle_only(function(tbl) dplyr::mutate(tbl, i = as.double(i)))
  p160_expect_fail(expect_same_as_dplyr(df, to_double, arrange_by = "s"),
                   "eager arrange_by int vs double")

  empty <- df[0, ]
  p160_expect_fail(expect_same_as_dplyr(empty, to_double), "eager 0-row int vs double")
  p160_expect_fail(expect_same_as_dplyr_lazy(empty, to_double), "lazy 0-row int vs double")
})

test_that("NaN vs NA fails in both directions, eager and lazy, and names the column", {
  skip_if_no_gpu()
  df <- p160_df()

  # GPU side NaN, dplyr side NA
  nan_to_na <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, d = dplyr::if_else(is.nan(d), NA_real_, d))
  })
  p160_expect_fail(expect_same_as_dplyr(df, nan_to_na), "eager NaN vs NA",
                   pattern = "\\bd\\b")
  p160_expect_fail(expect_same_as_dplyr_lazy(df, nan_to_na), "lazy NaN vs NA",
                   pattern = "\\bd\\b")

  # GPU side NA, dplyr side NaN
  na_to_nan <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, d = dplyr::if_else(is.na(d) & !is.nan(d), NaN, d))
  })
  p160_expect_fail(expect_same_as_dplyr(df, na_to_nan), "eager NA vs NaN",
                   pattern = "\\bd\\b")
  p160_expect_fail(expect_same_as_dplyr_lazy(df, na_to_nan), "lazy NA vs NaN",
                   pattern = "\\bd\\b")

  # grouped, and after arrange_by sorting
  grouped <- function(tbl) {
    tbl <- dplyr::group_by(tbl, s)
    if (is_tbl_gpu(tbl)) tbl else dplyr::mutate(tbl, d = dplyr::if_else(is.nan(d), NA_real_, d))
  }
  p160_expect_fail(expect_same_as_dplyr(df, grouped), "eager grouped NaN vs NA")
  p160_expect_fail(expect_same_as_dplyr(df, nan_to_na, arrange_by = "i"),
                   "eager arrange_by NaN vs NA")
})

test_that("the existing exact checks still fail: logical vs integer, factor levels, Date vs POSIXct", {
  skip_if_no_gpu()
  df <- p160_df()

  lgl_to_int <- p160_oracle_only(function(tbl) dplyr::mutate(tbl, l = as.integer(l)))
  p160_expect_fail(expect_same_as_dplyr(df, lgl_to_int), "logical vs integer")

  relevel <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, f = factor(f, levels = c("v", "u")))
  })
  p160_expect_fail(expect_same_as_dplyr(df, relevel), "factor levels")

  date_to_ts <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, dt = as.POSIXct(dt, tz = "UTC"))
  })
  p160_expect_fail(expect_same_as_dplyr_lazy(df, date_to_ts), "Date vs POSIXct")

  tz <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, ts = lubridate::with_tz(ts, "America/New_York"))
  })
  skip_if_not_installed("lubridate")
  p160_expect_fail(expect_same_as_dplyr(df, tz), "time zone")
})

test_that("ignore_col_types takes a reason and excuses only the type check", {
  skip_if_no_gpu()
  df <- p160_df()
  to_double <- p160_oracle_only(function(tbl) dplyr::mutate(tbl, i = as.double(i)))

  why <- "the test is about values only"
  p160_expect_pass(expect_same_as_dplyr(df, to_double, ignore_col_types = why),
                   "eager ignore_col_types")
  p160_expect_pass(expect_same_as_dplyr_lazy(df, to_double, ignore_col_types = why),
                   "lazy ignore_col_types")

  # it does not excuse NaN vs NA
  both <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, i = as.double(i), d = dplyr::if_else(is.nan(d), NA_real_, d))
  })
  p160_expect_fail(expect_same_as_dplyr(df, both, ignore_col_types = why),
                   "ignore_col_types with NaN vs NA")

  # an opt-out without a reason is an error
  expect_error(expect_same_as_dplyr(df, to_double, ignore_col_types = TRUE), "reason")
  expect_error(expect_same_as_dplyr_lazy(df, to_double, ignore_col_types = TRUE), "reason")
  expect_error(expect_same_as_dplyr(df, to_double, ignore_col_types = ""), "reason")
  expect_error(expect_same_as_dplyr(df, to_double, ignore_col_types = c("a", "b")), "reason")
  expect_error(expect_same_as_dplyr(df, to_double, ignore_col_types = NA), "reason")
})

test_that("ignore_nan takes a reason and excuses only the NaN check", {
  skip_if_no_gpu()
  df <- p160_df()
  nan_to_na <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, d = dplyr::if_else(is.nan(d), NA_real_, d))
  })

  why <- "a known NaN/NA difference"
  p160_expect_pass(expect_same_as_dplyr(df, nan_to_na, ignore_nan = why),
                   "eager ignore_nan")
  p160_expect_pass(expect_same_as_dplyr_lazy(df, nan_to_na, ignore_nan = why),
                   "lazy ignore_nan")

  # it does not excuse integer vs double
  both <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, i = as.double(i), d = dplyr::if_else(is.nan(d), NA_real_, d))
  })
  p160_expect_fail(expect_same_as_dplyr(df, both, ignore_nan = why),
                   "ignore_nan with int vs double")

  # both opt-outs together
  p160_expect_pass(
    expect_same_as_dplyr(df, both, ignore_col_types = why, ignore_nan = why),
    "both opt-outs"
  )

  expect_error(expect_same_as_dplyr(df, nan_to_na, ignore_nan = TRUE), "reason")
  expect_error(expect_same_as_dplyr_lazy(df, nan_to_na, ignore_nan = ""), "reason")
})

test_that("unknown arguments are an error, not silently ignored", {
  skip_if_no_gpu()
  df <- p160_df()
  expect_error(expect_same_as_dplyr(df, p160_identity, ignore_types = "why"))
  expect_error(expect_same_as_dplyr_lazy(df, p160_identity, exact_types = FALSE))
  # a positional third argument is not taken as arrange_by
  expect_error(expect_same_as_dplyr(df, p160_identity, "i"))
})

test_that("expect_parquet_same_as_dplyr() checks types and NaN exactly too", {
  skip_if_no_gpu()
  df <- tibble::tibble(i = c(1L, NA, 3L), d = c(1.5, NaN, NA))

  p160_expect_pass(expect_parquet_same_as_dplyr(df, p160_identity), "parquet identity")

  to_double <- p160_oracle_only(function(tbl) dplyr::mutate(tbl, i = as.double(i)))
  p160_expect_fail(expect_parquet_same_as_dplyr(df, to_double), "parquet int vs double",
                   pattern = "\\bi\\b")

  nan_to_na <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, d = dplyr::if_else(is.nan(d), NA_real_, d))
  })
  p160_expect_fail(expect_parquet_same_as_dplyr(df, nan_to_na), "parquet NaN vs NA",
                   pattern = "\\bd\\b")

  why <- "values only"
  p160_expect_pass(expect_parquet_same_as_dplyr(df, to_double, ignore_col_types = why),
                   "parquet ignore_col_types")
  p160_expect_pass(expect_parquet_same_as_dplyr(df, nan_to_na, ignore_nan = why),
                   "parquet ignore_nan")
  expect_error(expect_parquet_same_as_dplyr(df, to_double, ignore_col_types = TRUE), "reason")
})

test_that("NaN positions are compared, not only the NaN count", {
  skip_if_no_gpu()
  df <- p160_df()
  # d is c(1.5, NA, NaN, -2) on the GPU and c(1.5, NaN, NA, -2) in dplyr
  swap <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, d = dplyr::case_when(
      is.nan(d) ~ NA_real_, is.na(d) ~ NaN, TRUE ~ d
    ))
  })
  p160_expect_fail(expect_same_as_dplyr(df, swap), "eager NaN/NA swapped",
                   pattern = "\\bd\\b")
  p160_expect_fail(expect_same_as_dplyr_lazy(df, swap), "lazy NaN/NA swapped",
                   pattern = "\\bd\\b")
})

test_that("the exact check looks inside data-frame columns", {
  # oracle_expect_exact() is the shared check every oracle helper calls
  inner <- function(x) tibble::tibble(k = 1:3, p = tibble::tibble(v = x))
  p160_expect_pass(oracle_expect_exact(inner(c(1, NaN, NA)), inner(c(1, NaN, NA))),
                   "nested identical")
  p160_expect_fail(oracle_expect_exact(inner(c(1, NaN, NA)), inner(c(1, NA, NA))),
                   "nested NaN vs NA")
  p160_expect_fail(oracle_expect_exact(inner(c(1L, 2L, NA)), inner(c(1, 2, NA))),
                   "nested int vs double")
})

test_that("expect_parquet_same_as_dplyr() rejects unknown arguments", {
  skip_if_no_gpu()
  df <- tibble::tibble(i = c(1L, NA, 3L))
  expect_error(expect_parquet_same_as_dplyr(df, p160_identity, ignore_types = "why"))
})

# The other shared dplyr-oracle helpers: f35_expect_parity() (several inputs,
# eager/lazy/mixed), f124_check() (also behind p74_native() and friends) and
# f26_check() (two-table verbs) must apply the same exact check.

test_that("f35_expect_parity() checks types and NaN exactly", {
  skip_if_no_gpu()
  df <- p160_df()
  p160_expect_pass(f35_expect_parity(list(df), p160_identity), "f35 identity")
  to_double <- p160_oracle_only(function(tbl) dplyr::mutate(tbl, i = as.double(i)))
  p160_expect_fail(f35_expect_parity(list(df), to_double), "f35 int vs double",
                   pattern = "\\bi\\b")
  nan_to_na <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, d = dplyr::if_else(is.nan(d), NA_real_, d))
  })
  p160_expect_fail(f35_expect_parity(list(df), nan_to_na), "f35 NaN vs NA",
                   pattern = "\\bd\\b")
})

test_that("f124_check() checks NaN exactly and takes an ignore_nan reason", {
  skip_if_no_gpu()
  df <- tibble::tibble(i = c(1L, NA, 3L), d = c(NaN, 1, NA))
  p160_expect_pass(f124_check(df, p160_identity), "f124 identity")
  to_double <- p160_oracle_only(function(tbl) dplyr::mutate(tbl, i = as.double(i)))
  p160_expect_fail(f124_check(df, to_double), "f124 int vs double")
  nan_to_na <- p160_oracle_only(function(tbl) {
    dplyr::mutate(tbl, d = dplyr::if_else(is.nan(d), NA_real_, d))
  })
  p160_expect_fail(f124_check(df, nan_to_na), "f124 NaN vs NA", pattern = "\\bd\\b")
  p160_expect_fail(p74_native(df, nan_to_na), "p74_native NaN vs NA")
  p160_expect_pass(f124_check(df, nan_to_na, ignore_nan = "a known NaN/NA difference"),
                   "f124 ignore_nan")
  expect_error(f124_check(df, nan_to_na, ignore_nan = TRUE), "reason")
})

test_that("f26_check() checks types exactly", {
  skip_if_no_gpu()
  x <- tibble::tibble(i = c(1L, NA, 3L), d = c(NaN, 1, NA))
  y <- tibble::tibble(i = 1L)
  first <- function(a, b) a
  p160_expect_pass(f26_check(x, y, first), "f26 identity")
  to_double <- function(a, b) {
    if (is_tbl_gpu(a)) a else dplyr::mutate(a, i = as.double(i))
  }
  p160_expect_fail(f26_check(x, y, to_double), "f26 int vs double", pattern = "\\bi\\b")
  nan_to_na <- function(a, b) {
    if (is_tbl_gpu(a)) a else dplyr::mutate(a, d = dplyr::if_else(is.nan(d), NA_real_, d))
  }
  p160_expect_fail(f26_check(x, y, nan_to_na), "f26 NaN vs NA")
})
