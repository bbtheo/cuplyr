# #160: the dplyr oracle helpers compare column types and NaN/NA exactly.
#
# testthat 3e's expect_equal() compares with a tolerance, so on its own it takes
# an integer column for a double one, and NaN for NA. The oracle helpers add an
# exact check of each column's type and of where the NaNs are, and name the
# column. `ignore_col_types` and `ignore_nan` opt out of one check each and take
# the reason as a non-empty string. An unknown argument is an error, so that a
# misspelled opt-out can't turn into no check at all.
#
# Every test changes only the dplyr (oracle) side of a pipeline: the GPU side is
# the plain round trip of the input, at most grouped.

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

# `column`: the failure names it.
p160_expect_fail <- function(expr, label, column = NULL) {
  res <- p160_outcomes(expr)
  expect_true("failure" %in% res$outcomes, label = paste(label, "fails"))
  if (!is.null(column)) {
    expect_match(res$messages, sprintf("\\b%s\\b", column), label = paste(label, "failure message"))
  }
}

# The same for expect_same_as_dplyr() and expect_same_as_dplyr_lazy().
p160_both_pass <- function(df, pipeline, label, ...) {
  p160_expect_pass(expect_same_as_dplyr(df, pipeline, ...), paste("eager", label))
  p160_expect_pass(expect_same_as_dplyr_lazy(df, pipeline, ...), paste("lazy", label))
}

p160_both_fail <- function(df, pipeline, label, column = NULL, ...) {
  p160_expect_fail(expect_same_as_dplyr(df, pipeline, ...), paste("eager", label), column)
  p160_expect_fail(expect_same_as_dplyr_lazy(df, pipeline, ...), paste("lazy", label), column)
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

p160_identity <- function(tbl) tbl

# mutate() on the dplyr side only, after group_by(`by`) on both sides.
p160_oracle_mutate <- function(..., by = character()) {
  dots <- rlang::enquos(...)
  function(tbl) {
    if (length(by)) tbl <- dplyr::group_by(tbl, dplyr::across(dplyr::all_of(by)))
    if (is_tbl_gpu(tbl)) tbl else dplyr::mutate(tbl, !!!dots)
  }
}

p160_to_double <- p160_oracle_mutate(i = as.double(i))
p160_nan_to_na <- p160_oracle_mutate(d = dplyr::if_else(is.nan(d), NA_real_, d))
p160_double_and_na <- p160_oracle_mutate(i = as.double(i),
                                         d = dplyr::if_else(is.nan(d), NA_real_, d))

test_that("identical results pass, eager and lazy, with NA and NaN", {
  skip_if_no_gpu()
  df <- p160_df()
  p160_both_pass(df, p160_identity, "identity")
  p160_both_pass(df, function(tbl) dplyr::group_by(tbl, s), "grouped identity")
  p160_both_pass(df, p160_identity, "arrange_by", arrange_by = "i")
  p160_both_pass(df[0, ], p160_identity, "0 rows")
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
  p160_both_pass(df, p160_identity, "integer64")
})

test_that("factor levels that differ only in declared encoding pass", {
  skip_if_no_gpu()
  # cuplyr uploads latin1 levels as UTF-8 by design; the strings are equal
  lv <- iconv("café", "UTF-8", "latin1")
  expect_identical(Encoding(lv), "latin1")
  df <- tibble::tibble(f = factor(c(lv, "b", NA)))
  p160_both_pass(df, p160_identity, "latin1 levels")
  # different level values still fail
  p160_both_fail(df, p160_oracle_mutate(f = factor(f, levels = c(lv, "b"))), "levels reordered")
})

test_that("integer vs double fails, eager and lazy, and names the column", {
  skip_if_no_gpu()
  p160_both_fail(p160_df(), p160_to_double, "int vs double", "i")
  p160_both_fail(tibble::tibble(x = c(1, 2, NA)), p160_oracle_mutate(x = as.integer(x)),
                 "double vs int", "x")
})

test_that("integer vs double fails when grouped, with arrange_by and with 0 rows", {
  skip_if_no_gpu()
  df <- p160_df()
  p160_both_fail(df, p160_oracle_mutate(i = as.double(i), by = "s"), "grouped int vs double")
  p160_both_fail(df, p160_to_double, "arrange_by int vs double", arrange_by = "s")
  p160_both_fail(df[0, ], p160_to_double, "0-row int vs double")
})

test_that("NaN vs NA fails in both directions, eager and lazy, and names the column", {
  skip_if_no_gpu()
  df <- p160_df()
  p160_both_fail(df, p160_nan_to_na, "NaN vs NA", "d")
  na_to_nan <- p160_oracle_mutate(d = dplyr::if_else(is.na(d) & !is.nan(d), NaN, d))
  p160_both_fail(df, na_to_nan, "NA vs NaN", "d")
  # grouped, and after arrange_by sorting
  grouped <- p160_oracle_mutate(d = dplyr::if_else(is.nan(d), NA_real_, d), by = "s")
  p160_both_fail(df, grouped, "grouped NaN vs NA")
  p160_both_fail(df, p160_nan_to_na, "arrange_by NaN vs NA", arrange_by = "i")
})

test_that("NaN positions are compared, not only the NaN count", {
  skip_if_no_gpu()
  # d is c(1.5, NA, NaN, -2) on the GPU and c(1.5, NaN, NA, -2) in dplyr
  swap <- p160_oracle_mutate(d = dplyr::case_when(is.nan(d) ~ NA_real_, is.na(d) ~ NaN, TRUE ~ d))
  p160_both_fail(p160_df(), swap, "NaN/NA swapped", "d")
})

test_that("logical vs integer, factor levels, Date vs POSIXct and time zones fail too", {
  skip_if_no_gpu()
  df <- p160_df()
  p160_both_fail(df, p160_oracle_mutate(l = as.integer(l)), "logical vs integer")
  p160_both_fail(df, p160_oracle_mutate(f = factor(f, levels = c("v", "u"))), "factor levels")
  p160_both_fail(df, p160_oracle_mutate(dt = as.POSIXct(dt, tz = "UTC")), "Date vs POSIXct")
  p160_both_fail(df, p160_oracle_mutate(ts = structure(ts, tzone = "America/New_York")),
                 "time zone")
})

test_that("ignore_col_types takes a reason and excuses only the type check", {
  skip_if_no_gpu()
  df <- p160_df()
  why <- "the test is about values only"
  p160_both_pass(df, p160_to_double, "ignore_col_types", ignore_col_types = why)
  p160_both_fail(df, p160_double_and_na, "ignore_col_types with NaN vs NA",
                 ignore_col_types = why)
  for (bad in list(TRUE, "", c("a", "b"), NA)) {
    expect_error(expect_same_as_dplyr(df, p160_to_double, ignore_col_types = bad), "reason")
    expect_error(expect_same_as_dplyr_lazy(df, p160_to_double, ignore_col_types = bad), "reason")
  }
})

test_that("ignore_nan takes a reason and excuses only the NaN check", {
  skip_if_no_gpu()
  df <- p160_df()
  why <- "a known NaN/NA difference"
  p160_both_pass(df, p160_nan_to_na, "ignore_nan", ignore_nan = why)
  p160_both_fail(df, p160_double_and_na, "ignore_nan with int vs double", ignore_nan = why)
  p160_both_pass(df, p160_double_and_na, "both opt-outs", ignore_col_types = why, ignore_nan = why)
  for (bad in list(TRUE, "")) {
    expect_error(expect_same_as_dplyr(df, p160_nan_to_na, ignore_nan = bad), "reason")
    expect_error(expect_same_as_dplyr_lazy(df, p160_nan_to_na, ignore_nan = bad), "reason")
  }
})

test_that("unknown arguments are an error, not silently ignored", {
  skip_if_no_gpu()
  df <- p160_df()
  expect_error(expect_same_as_dplyr(df, p160_identity, ignore_types = "why"))
  expect_error(expect_same_as_dplyr_lazy(df, p160_identity, exact_types = FALSE))
  expect_error(expect_parquet_same_as_dplyr(df["i"], p160_identity, ignore_types = "why"))
  # a positional third argument is not taken as arrange_by
  expect_error(expect_same_as_dplyr(df, p160_identity, "i"))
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

# The other shared oracle helpers apply the same exact check: Parquet input,
# f35_expect_parity() (several inputs, eager/lazy/mixed), f124_check() (also
# behind p74_native() and friends) and f26_check() (two-table verbs).
p160_other_helpers <- list(
  "expect_parquet_same_as_dplyr()" = function(df, pipeline, ...) {
    expect_parquet_same_as_dplyr(df, pipeline, ...)
  },
  "f35_expect_parity()" = function(df, pipeline) f35_expect_parity(list(df), pipeline),
  "f124_check()" = function(df, pipeline, ...) f124_check(df, pipeline, ...),
  "p74_native()" = function(df, pipeline) p74_native(df, pipeline),
  "f26_check()" = function(df, pipeline) {
    f26_check(df, tibble::tibble(i = 1L), function(a, b) pipeline(a))
  }
)
for (name in names(p160_other_helpers)) {
  test_that(paste(name, "checks types and NaN exactly"), {
    skip_if_no_gpu()
    check <- p160_other_helpers[[name]]
    df <- tibble::tibble(i = c(1L, NA, 3L), d = c(NaN, 1, NA))
    p160_expect_pass(check(df, p160_identity), paste(name, "identity"))
    p160_expect_fail(check(df, p160_to_double), paste(name, "int vs double"), "i")
    p160_expect_fail(check(df, p160_nan_to_na), paste(name, "NaN vs NA"), "d")
  })
}

test_that("expect_parquet_same_as_dplyr() and f124_check() take the opt-outs' reasons", {
  skip_if_no_gpu()
  df <- tibble::tibble(i = c(1L, NA, 3L), d = c(1.5, NaN, NA))
  why <- "values only"
  p160_expect_pass(expect_parquet_same_as_dplyr(df, p160_to_double, ignore_col_types = why),
                   "parquet ignore_col_types")
  p160_expect_pass(expect_parquet_same_as_dplyr(df, p160_nan_to_na, ignore_nan = why),
                   "parquet ignore_nan")
  expect_error(expect_parquet_same_as_dplyr(df, p160_to_double, ignore_col_types = TRUE), "reason")
  p160_expect_pass(f124_check(df, p160_nan_to_na, ignore_nan = why), "f124 ignore_nan")
  expect_error(f124_check(df, p160_nan_to_na, ignore_nan = TRUE), "reason")
})
