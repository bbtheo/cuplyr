# na_if() against dplyr (type_na_if(), R/ir.R). `na_if(x, y)` keeps x's type, y is
# only compared against: a column or a scalar, and an NA in either never matches.
# An untyped NA for y takes x's type; a typed one of another type is an error.

na_if_df <- data.frame(
  x = c(1, 2, NA, 4, 5, 2, 7, 8, 9, 2),
  y = c(1, 99, 3, 4, 99, 2, 99, 8, 99, 99),
  s = c("a", "b", NA, "d", "b", "f", "g", "b", "i", "j")
)

na_if_cases <- list(
  "na_if() against a scalar matches dplyr" =
    function(d) dplyr::mutate(d, z = dplyr::na_if(x, 2)),
  "na_if() against another column matches dplyr" =
    function(d) dplyr::mutate(d, z = dplyr::na_if(x, y)),
  "na_if() on a STRING column matches dplyr" =
    function(d) dplyr::mutate(d, z = dplyr::na_if(s, "b")),
  "na_if() leaves a pre-existing NA in x untouched, matching dplyr" =
    function(d) dplyr::mutate(d, z = dplyr::na_if(x, 999)),
  "na_if() with a bare NA for y is a no-op matching dplyr" =
    function(d) dplyr::mutate(d, z = dplyr::na_if(x, NA)),
  "na_if() with a bare NA for y on a STRING column is a no-op matching dplyr" =
    function(d) dplyr::mutate(d, z = dplyr::na_if(s, NA)),
  "na_if() chained with a later mutate dot referencing its output matches dplyr" =
    function(d) dplyr::mutate(d, a = dplyr::na_if(x, 2), b = dplyr::coalesce(a, 0)),
  "na_if() works inside filter(), matching dplyr" =
    function(d) dplyr::filter(d, is.na(dplyr::na_if(x, 2)))
)
for (nm in names(na_if_cases)) test_dplyr_both(nm, na_if_df, na_if_cases[[nm]])

test_dplyr_both("na_if() keeps x's integer type even when y is a double literal, matching dplyr",
  data.frame(i = c(1L, 2L, 3L, 4L, 5L)), function(d) dplyr::mutate(d, z = dplyr::na_if(i, 2)))

test_that("na_if() errors on STRING y or a typed NA_character_ y against a numeric x, as dplyr does", {
  skip_if_no_gpu()
  gt <- tbl_gpu(na_if_df)
  expect_error(dplyr::mutate(na_if_df, z = dplyr::na_if(x, s)))
  expect_error(dplyr::mutate(gt, z = dplyr::na_if(x, s)), "na_if")
  expect_error(dplyr::mutate(na_if_df, z = dplyr::na_if(x, NA_character_)))
  expect_error(dplyr::mutate(gt, z = dplyr::na_if(x, NA_character_)), "na_if")
})
