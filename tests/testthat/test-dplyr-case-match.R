# case_match() against dplyr, eager and lazy. It is deprecated in dplyr 1.2.1
# (for recode_values(), test-dplyr-recode-values.R), so the calls sit in
# suppressWarnings(). A clause matches by value, as %in% does: NA matches NA.

oracle_case_match_df <- function() {
  data.frame(
    x = c(1L, 2L, NA, 3L, 4L, 1L, 5L, 2L, NA, 3L),
    s = c("a", "b", NA, "c", "a", "d", "b", NA, "c", "a"),
    stringsAsFactors = FALSE
  )
}

test_dplyr_cases(oracle_case_match_df(),
  "case_match() with vector LHS clauses and .default matches dplyr" = function(d) {
    suppressWarnings(dplyr::mutate(
      d, z = dplyr::case_match(x, c(1, 3) ~ "odd", c(2, 4) ~ "even", .default = "other")
    ))
  },
  "case_match() with no .default: unmatched rows become typed NA, matching dplyr" = function(d) {
    suppressWarnings(dplyr::mutate(d, z = dplyr::case_match(x, c(1, 3) ~ "odd", c(2, 4) ~ "even")))
  },
  "case_match() on a STRING column matches dplyr" = function(d) {
    suppressWarnings(dplyr::mutate(
      d, z = dplyr::case_match(s, c("a", "d") ~ "group1", "b" ~ "group2", .default = "other")
    ))
  },
  "case_match() with NA ~ value replaces x's own NA elements, matching dplyr" = function(d) {
    suppressWarnings(dplyr::mutate(d, z = dplyr::case_match(x, NA ~ 99L, .default = x)))
  },
  "case_match() with a mixed NA+value LHS vector matches dplyr" = function(d) {
    suppressWarnings(dplyr::mutate(d, z = dplyr::case_match(x, c(1, NA) ~ 0L, .default = x)))
  },
  "case_match() with .default = x (partial recode idiom) matches dplyr" = function(d) {
    suppressWarnings(dplyr::mutate(d, z = dplyr::case_match(s, "b" ~ "B", .default = s)))
  },
  "case_match() chained with a later mutate dot referencing its output matches dplyr" = function(d) {
    suppressWarnings(dplyr::mutate(
      d,
      a = dplyr::case_match(x, c(1, 3) ~ "small", .default = "big"),
      b = a == "small"
    ))
  },
  "case_match() works inside filter(), matching dplyr" = function(d) {
    suppressWarnings(dplyr::filter(d, dplyr::case_match(x, c(1, 3) ~ TRUE, .default = FALSE)))
  },
  # case_match() clauses are built on %in%
  "a bare scalar NA as the WHOLE %in% RHS matches x's own NA rows (not always FALSE)" =
    function(d) dplyr::mutate(d, z = x %in% NA)
)

test_that("case_match() errors on a STRING LHS against a numeric x, matching dplyr's own type-safety", {
  skip_if_no_gpu()
  df <- oracle_case_match_df()

  expect_error(suppressWarnings(dplyr::mutate(df, z = dplyr::case_match(x, "a" ~ 1L))))
  expect_error(dplyr::mutate(tbl_gpu(df), z = dplyr::case_match(x, "a" ~ 1L)), "case_match")
})

test_that("case_match()'s .ptype= falls back (rather than erroring) and works end-to-end", {
  skip_if_no_gpu()
  # muffle case_match()'s own deprecation warning, so expect_warning() sees
  # the fallback notice
  suppressWarnings(
    expect_dplyr_fallback(
      oracle_case_match_df(),
      function(d) {
        dplyr::mutate(d, z = dplyr::case_match(x, 1 ~ 1L, .default = 0L, .ptype = integer()))
      },
      "fell back to CPU evaluation"
    )
  )
})
