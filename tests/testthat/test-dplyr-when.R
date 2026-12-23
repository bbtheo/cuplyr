# Parity tests for when_all()/when_any(), which are desugared into `&`/`|` at
# parse time (ir_parse_when_reduce(), R/ir.R). By default NA follows R's
# three-valued logic. `na_rm = TRUE` treats a missing input as the operator's
# identity, it doesn't drop NA from the result: when_any(NA, NA, na_rm = TRUE)
# is FALSE and when_all(NA, NA, na_rm = TRUE) is TRUE.

oracle_when_df <- function() {
  data.frame(
    a = c(TRUE, TRUE, TRUE, FALSE, FALSE, FALSE, NA, NA, NA),
    b = c(TRUE, FALSE, NA, TRUE, FALSE, NA, TRUE, FALSE, NA),
    x = c(1L, 5L, 10L, 15L, 20L, 3L, 8L, 12L, 25L)
  )
}

# =============================================================================
# Two-input reduction: equivalent to plain | and &
# =============================================================================

test_that("when_any(a, b) matches a | b (and dplyr) exactly, including NA propagation", {
  skip_if_no_gpu()
  df <- oracle_when_df()
  result <- expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::when_any(a, b)))
  expect_identical(result$gpu$z, df$a | df$b)
})

test_that("when_all(a, b) matches a & b (and dplyr) exactly, including NA propagation", {
  skip_if_no_gpu()
  df <- oracle_when_df()
  result <- expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::when_all(a, b)))
  expect_identical(result$gpu$z, df$a & df$b)
})

# =============================================================================
# N-ary reduction (3+ inputs), including nested expressions as inputs
# =============================================================================

test_dplyr_both("when_any() with 3 expression inputs matches dplyr",
                oracle_when_df(),
                function(d) dplyr::mutate(d, z = dplyr::when_any(x > 20, x < 5, a & b)))

test_dplyr_both("when_all() with 3 expression inputs matches dplyr",
                oracle_when_df(),
                function(d) dplyr::mutate(d, z = dplyr::when_all(x > 0, x < 30, a)))

# =============================================================================
# na_rm = TRUE: NA treated as the operator's identity element, not dropped
# from the result
# =============================================================================

test_that("when_any(na_rm = TRUE) matches dplyr, including the all-NA row (FALSE, not NA)", {
  skip_if_no_gpu()
  df <- oracle_when_df()
  result <- expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::when_any(a, b, na_rm = TRUE)))
  expect_false(result$gpu$z[9])  # a=NA, b=NA -> FALSE under na_rm=TRUE
})

test_that("when_all(na_rm = TRUE) matches dplyr, including the all-NA row (TRUE, not NA)", {
  skip_if_no_gpu()
  df <- oracle_when_df()
  result <- expect_dplyr_both(df, function(d) dplyr::mutate(d, z = dplyr::when_all(a, b, na_rm = TRUE)))
  expect_true(result$gpu$z[9])  # a=NA, b=NA -> TRUE under na_rm=TRUE
})

# =============================================================================
# Usage inside filter() -- when_any()'s documented primary use case
# =============================================================================

test_dplyr_both("when_any() inside filter() matches dplyr's equivalent OR-of-ANDs pipeline",
                oracle_when_df(),
                function(d) dplyr::filter(d, dplyr::when_any(x < 5, x > 20)))

test_dplyr_both("when_all() inside filter() matches dplyr",
                oracle_when_df(),
                function(d) dplyr::filter(d, dplyr::when_all(x > 0, x < 20)))

# =============================================================================
# size = falls back to dplyr
# =============================================================================

test_that("when_any()'s size= falls back and still errors (real dplyr's own error, not cuplyr's)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")

  # size = is not parsed for the GPU; dplyr's own mutate() then errors because
  # size = 3 doesn't match the 9 rows
  df <- oracle_when_df()
  gt <- tbl_gpu(df)

  expect_warning(
    expect_error(
      dplyr::mutate(gt, z = dplyr::when_any(x > 1, size = 3)),
      "must have size 3"
    ),
    "fell back to CPU evaluation"
  )
})
