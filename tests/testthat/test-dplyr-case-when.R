# case_when() against dplyr, eager and lazy. An NA condition is no match (the
# row falls through to the next clause), unlike if_else(), where it gives NA.

oracle_case_when_df <- function() {
  data.frame(
    x = c(5, NA, 3, 8, -2, 1, 9, 4, 6, 2),
    y = c(2, 4, NA, 1, 6, 3, 20, 4, NA, 5),
    s = c("banana", "apple", NA, "cherry", "date", NA, "fig", "grape", "honeydew", "kiwi"),
    stringsAsFactors = FALSE
  )
}

test_dplyr_cases(oracle_case_when_df(),
  "case_when() first-match-wins matches dplyr" = function(d) {
    dplyr::mutate(d, z = dplyr::case_when(x < 0 ~ "neg", x < 5 ~ "small", .default = "big"))
  },
  "case_when() with .default= matches dplyr" = function(d) {
    dplyr::mutate(d, z = dplyr::case_when(x < 2 ~ "a", x < 4 ~ "b", .default = "z"))
  },
  "case_when() unmatched rows become a typed NA, matching dplyr" =
    function(d) dplyr::mutate(d, z = dplyr::case_when(x < 2 ~ 1L, x < 4 ~ 2L)),
  "case_when() with TRUE ~ ... as a catch-all, also for a NA condition, matches dplyr" =
    function(d) dplyr::mutate(d, z = dplyr::case_when(x < 2 ~ "a", TRUE ~ "b")),
  "case_when() with a NA condition and no catch-all falls through to NA-unmatched, matching dplyr" =
    function(d) dplyr::mutate(d, z = dplyr::case_when(x < 2 ~ "a")),
  "case_when() promotes int/double RHS mix to double, matching dplyr" = function(d) {
    dplyr::mutate(d, z = dplyr::case_when(x < 2 ~ 1L, x < 4 ~ 2.5, .default = 3L))
  },
  "case_when() with column-vs-column conditions matches dplyr" = function(d) {
    dplyr::mutate(
      d, z = dplyr::case_when(x > y ~ "x_bigger", x < y ~ "y_bigger", .default = "tie")
    )
  },
  "if_else() nested inside a case_when() RHS matches dplyr" = function(d) {
    dplyr::mutate(
      d,
      z = dplyr::case_when(
        x < 3 ~ dplyr::if_else(x == 1, "one", "not-one"),
        TRUE ~ "big"
      )
    )
  },
  "case_when() with a long chain of clauses matches dplyr" = function(d) {
    dplyr::mutate(
      d,
      z = dplyr::case_when(
        x < -1 ~ "very negative",
        x < 0 ~ "negative",
        x == 0 ~ "zero",
        x < 3 ~ "small",
        x < 6 ~ "medium",
        x < 9 ~ "large",
        .default = "huge"
      )
    )
  },
  "case_when() works inside filter(), matching dplyr" =
    function(d) dplyr::filter(d, dplyr::case_when(x < 3 ~ TRUE, .default = FALSE))
)

test_that("case_when() errors on incompatible value or .default types, as dplyr does", {
  skip_if_no_gpu()
  df <- oracle_case_when_df()
  gt <- tbl_gpu(df)

  expect_error(dplyr::mutate(df, z = dplyr::case_when(x < 2 ~ "a", x < 4 ~ 1)))
  expect_error(dplyr::mutate(gt, z = dplyr::case_when(x < 2 ~ "a", x < 4 ~ 1)), "case_when")
  expect_error(dplyr::mutate(df, z = dplyr::case_when(x < 2 ~ "a", .default = 5)))
  expect_error(dplyr::mutate(gt, z = dplyr::case_when(x < 2 ~ "a", .default = 5)), "case_when")
})
