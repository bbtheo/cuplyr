# #67: a double operand of `!`, `&` and `|` is read as as.logical() reads it,
# so NaN is NA, as in base R (`!NaN` is NA, `NaN & TRUE` is NA,
# `NaN | FALSE` is NA, `NaN & FALSE` is FALSE, `NaN | TRUE` is TRUE). This
# holds for a NaN in a column and for one computed in the expression
# (`x / x`), and it carries into filter(), if_else() and the summaries of a
# negated double.
#
# Every result here is logical (or a count), so expect_equal() tells NA from
# FALSE/TRUE; no NaN pattern check is needed.

p67l_df <- data.frame(
  x = c(NaN, NaN, NaN, 0, 1, NA, Inf, -2),
  l = c(TRUE, FALSE, NA, TRUE, FALSE, TRUE, TRUE, NA),
  z = c(0, 1, NaN, NaN, 2, 0, NA, 3),
  g = c(1, 1, 2, 2, 2, 3, 3, 3)
)

test_that("`!` on a double column gives NA for NaN", {
  skip_if_no_gpu()
  pipe <- function(t) dplyr::mutate(t, r = !x)
  expect_same_as_dplyr(p67l_df, pipe)
  expect_same_as_dplyr_lazy(p67l_df, pipe)
  # the issue comment's reprex
  df <- data.frame(x = c(NaN, 0, 1, NA))
  res <- tbl_gpu(df) |> dplyr::mutate(y = !x) |> collect()
  expect_identical(res$y, c(NA, TRUE, FALSE, NA))
})

test_that("`!` on a computed double gives NA for a NaN it computes", {
  skip_if_no_gpu()
  pipe <- function(t) dplyr::mutate(t, r1 = !(x / x), r2 = !(x * 1), r3 = !(z - z), r4 = !(!x))
  expect_same_as_dplyr(p67l_df, pipe)
  expect_same_as_dplyr_lazy(p67l_df, pipe)
})

test_that("`&` and `|` with a double operand read NaN as NA", {
  skip_if_no_gpu()
  pipe <- function(t) {
    dplyr::mutate(t,
      a1 = x & l, a2 = l & x, o1 = x | l, o2 = l | x,
      a3 = x & z, o3 = x | z, a4 = (x / x) & l, o4 = l | (z / z),
      a5 = x & TRUE, o5 = x | FALSE
    )
  }
  expect_same_as_dplyr(p67l_df, pipe)
  expect_same_as_dplyr_lazy(p67l_df, pipe)
})

test_that("grouped mutate() with `!` and `&` on NaN matches dplyr", {
  skip_if_no_gpu()
  pipe <- function(t) {
    t |>
      dplyr::group_by(g) |>
      dplyr::mutate(r = !x, a = x & l, k = sum(!x, na.rm = TRUE))
  }
  expect_same_as_dplyr(p67l_df, pipe)
  expect_same_as_dplyr_lazy(p67l_df, pipe)
})

test_that("filter() drops a row whose double condition is NaN", {
  skip_if_no_gpu()
  for (pipe in list(
    function(t) dplyr::filter(t, x & l),
    function(t) dplyr::filter(t, l & x),
    function(t) dplyr::filter(t, !x),
    function(t) dplyr::filter(t, !(z / z)),
    function(t) dplyr::filter(t, x | !l),
    function(t) dplyr::filter(t, !x | l)
  )) {
    expect_same_as_dplyr(p67l_df, pipe)
    expect_same_as_dplyr_lazy(p67l_df, pipe)
  }
})

test_that("if_else() and case_when() on a negated double see NA for NaN", {
  skip_if_no_gpu()
  pipe <- function(t) {
    dplyr::mutate(t,
      i = dplyr::if_else(!x, "zero", "nonzero", missing = "missing"),
      c = dplyr::case_when(x & l ~ 1, !x ~ 2, .default = 3)
    )
  }
  expect_same_as_dplyr(p67l_df, pipe)
  expect_same_as_dplyr_lazy(p67l_df, pipe)
})

test_that("summarise() of a negated double counts NaN as NA", {
  skip_if_no_gpu()
  pipe <- function(t) {
    t |>
      dplyr::group_by(g) |>
      dplyr::summarise(
        any_ = any(!x), all_ = all(!x), n = sum(!x), n_rm = sum(!x, na.rm = TRUE),
        both = sum(x & l, na.rm = TRUE)
      )
  }
  expect_same_as_dplyr(p67l_df, pipe)
  expect_same_as_dplyr_lazy(p67l_df, pipe)
  pipe_u <- function(t) dplyr::summarise(t, any_ = any(!x), n = sum(!x, na.rm = TRUE))
  expect_same_as_dplyr(p67l_df, pipe_u)
  expect_same_as_dplyr_lazy(p67l_df, pipe_u)
})

test_that("a double column without NaN keeps `!` and `&` as before", {
  skip_if_no_gpu()
  df <- data.frame(x = c(0, 1, -3.5, NA, Inf), l = c(TRUE, TRUE, FALSE, TRUE, NA))
  pipe <- function(t) dplyr::mutate(t, n = !x, a = x & l, o = x | l)
  expect_same_as_dplyr(df, pipe)
  expect_same_as_dplyr_lazy(df, pipe)
  # zero rows
  pipe0 <- function(t) dplyr::mutate(dplyr::filter(t, x > 100), n = !x, a = x & l)
  expect_same_as_dplyr(df, pipe0)
  expect_same_as_dplyr_lazy(df, pipe0)
})
