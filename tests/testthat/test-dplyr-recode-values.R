# recode_values(), replace_values() and replace_when() (dplyr 1.2.1):
#   - recode_values(x, ..., default =) makes a new vector: `%in%`-style value matches, the
#     common type of every clause's value and `default`, unmatched rows `default` or a
#     typed NA;
#   - replace_values(x, ...) and replace_when(x, cond ~ val, ...) keep x's type (the
#     replacement is cast to it) and the unmatched rows' values; an NA condition is FALSE;
#   - a value whose type is incompatible with x (STRING vs numeric) is an error.

oracle_recode_df <- function() {
  data.frame(
    x = c(1L, 2L, 3L, NA, 5L, 2L, 1L, 4L, NA, 3L),
    s = c("NC", "NYC", "CA", NA, "NYC", "Unknown", "CA", "NC", "NYC", NA),
    stringsAsFactors = FALSE
  )
}

# --- recode_values(): common-type unify, unmatched -> default/typed NA ---

test_that("recode_values() with vector LHS clauses and default matches dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  expect_dplyr_both(df, function(d) {
    dplyr::mutate(d, z = dplyr::recode_values(
      x, c(1, 3) ~ "odd", c(2, 4) ~ "even", default = "other"
    ))
  })
})

test_that("recode_values() with no default: unmatched rows become typed NA, matching dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  pipeline <- function(d) {
    dplyr::mutate(d, z = dplyr::recode_values(x, c(1, 3) ~ "odd", c(2, 4) ~ "even"))
  }
  result <- expect_dplyr_both(df, pipeline)
  expect_true(is.na(result$gpu$z[5]))  # x = 5, unmatched
})

test_that("recode_values() on a STRING column matches dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  expect_dplyr_both(df, function(d) {
    dplyr::mutate(d, z = dplyr::recode_values(
      s, "NC" ~ "North Carolina", "NYC" ~ "New York", "CA" ~ "California", default = "Other"
    ))
  })
})

test_that("recode_values() with NA ~ value replaces x's own NA elements, matching dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  pipeline <- function(d) dplyr::mutate(d, z = dplyr::recode_values(s, NA ~ "unknown", default = s))
  result <- expect_dplyr_both(df, pipeline)
  expect_equal(result$gpu$z[4], "unknown")
  expect_equal(result$gpu$z[9], "NYC")
})

# --- replace_values(): TYPE STABLE, no default=, unmatched keep original x ---

test_that("replace_values() is type stable (integer stays integer) even with a double RHS, matching dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  pipeline <- function(d) dplyr::mutate(d, z = dplyr::replace_values(x, c(1, 3) ~ 99))
  result <- expect_dplyr_both(df, pipeline)
  expect_type(result$gpu$z, "integer")
})

test_that("replace_values() leaves unmatched rows as the original x value, matching dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  pipeline <- function(d) dplyr::mutate(d, z = dplyr::replace_values(x, c(1, 3) ~ 0L))
  result <- expect_dplyr_both(df, pipeline)
  expect_equal(result$gpu$z[2], 2L)  # x = 2, unmatched: kept as-is
})

test_that("replace_values() with NA ~ value replaces x's own NA elements, matching dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  result <- expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::replace_values(x, NA ~ -1L)))
  expect_equal(result$gpu$z[4], -1L)
  expect_equal(result$gpu$z[9], -1L)
})

test_that("replace_values() on a STRING column matches dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  pipeline <- function(d) dplyr::mutate(d, z = dplyr::replace_values(s, "NYC" ~ "New York"))
  expect_dplyr_both(df, pipeline)
})

# --- replace_when(): boolean conditions, type stable, NA cond treated as FALSE ---

test_that("replace_when() is type stable (integer stays integer) even with a double RHS, matching dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  result <- expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::replace_when(x, x > 3 ~ 99)))
  expect_type(result$gpu$z, "integer")
})

test_that("replace_when() with a NA condition falls through (kept as original x), matching dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  result <- expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::replace_when(x, x > 3 ~ 0L)))
  expect_true(is.na(result$gpu$z[4]))  # x is NA -> condition NA -> kept as NA
})

test_that("replace_when() with is.na(x) explicitly catching NA matches dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  pipeline <- function(d) dplyr::mutate(d, z = dplyr::replace_when(x, is.na(x) ~ -1L, x > 3 ~ 99L))
  expect_dplyr_both(df, pipeline)
})

test_that("replace_when() with multiple clauses (first match wins) matches dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  expect_dplyr_both(df, function(d) {
    dplyr::mutate(d, z = dplyr::replace_when(x, x >= 1 ~ 100L, x >= 3 ~ 200L))
  })
})

# --- Type strictness: incompatible replacement/matched value errors ---

test_that("replace_values() errors on a STRING LHS against a numeric x, matching dplyr's own type-safety", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  gt <- tbl_gpu(df)
  expect_error(dplyr::mutate(df, z = dplyr::replace_values(x, "a" ~ 1L)))
  expect_error(dplyr::mutate(gt, z = dplyr::replace_values(x, "a" ~ 1L)), "replace_values")
})

test_that("replace_when() errors on a STRING replacement value against a numeric x, matching dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  gt <- tbl_gpu(df)
  expect_error(dplyr::mutate(df, z = dplyr::replace_when(x, x > 1 ~ "a")))
  expect_error(dplyr::mutate(gt, z = dplyr::replace_when(x, x > 1 ~ "a")), "replace_when")
})

# --- Chaining / usage inside filter() ---

test_that("replace_when() chained with a later mutate dot referencing its output matches dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  expect_dplyr_both(df, function(d) {
    dplyr::mutate(d, a = dplyr::replace_when(x, x > 3 ~ 0L), b = a == 0L)
  })
})

test_that("recode_values() works inside filter(), matching dplyr", {
  skip_if_no_gpu()
  df <- oracle_recode_df()
  expect_dplyr_both(df, function(d) {
    dplyr::filter(d, dplyr::recode_values(x, c(1, 3) ~ TRUE, default = FALSE))
  })
})
