# #67: a non-equi join matches NaN keys as dplyr does.
#
# dplyr (vctrs::vec_locate_matches(nan_distinct = TRUE)) treats NaN and NA as
# two distinct missing values. Under the default na_matches = "na" each one
# matches itself for the inclusive conditions (>=, <=, and between(),
# within(), overlaps(), which expand to them), never a number or the other
# missing kind. Strict > / < never match a missing value, and
# na_matches = "never" matches none.
#
# testthat's expect_equal() treats NaN and NA as equal (#160), so every test
# also compares the NaN pattern of each double column explicitly.

p67j_nan_pattern <- function(res) {
  res <- tibble::as_tibble(res)
  dbl <- vapply(res, is.double, logical(1))
  lapply(res[dbl], is.nan)
}

# Both modes, the values via the oracle and the NaN/NA pattern explicitly.
p67j_expect <- function(df, pipeline, ...) {
  e <- expect_same_as_dplyr(df, pipeline, ...)
  expect_identical(p67j_nan_pattern(e$gpu), p67j_nan_pattern(e$oracle))
  l <- expect_same_as_dplyr_lazy(df, pipeline, ...)
  expect_identical(p67j_nan_pattern(l$gpu), p67j_nan_pattern(l$oracle))
  invisible(e)
}

# The oracle takes one data frame: `y` rides along in the pipeline's
# environment and is uploaded in the mode of `x` (tbl_gpu() keeps the mode).
p67j_y <- function(x, y) {
  if (inherits(x, "tbl_gpu")) tbl_gpu(y, lazy = identical(.subset2(x, "exec_mode"), "lazy")) else tibble::as_tibble(y)
}

p67j_x <- data.frame(a = c(NaN, 1, NA, 2, NaN), id = 1:5)
p67j_yv <- data.frame(b = c(NaN, 1, NA, 3), v = c("n", "one", "na", "three"))

test_that("inner_join() with >= and <= matches an uploaded NaN to NaN", {
  skip_if_no_gpu()
  for (by in list(dplyr::join_by(a >= b), dplyr::join_by(a <= b), dplyr::join_by(y$b <= x$a))) {
    p67j_expect(p67j_x, function(t) dplyr::inner_join(t, p67j_y(t, p67j_yv), by = by))
  }
  # the issue's reprex: 2 rows, 1/1 and NaN/NaN
  res <- dplyr::inner_join(
    tbl_gpu(data.frame(a = c(NaN, 1))), tbl_gpu(data.frame(b = c(NaN, 1))),
    by = dplyr::join_by(a >= b)
  ) |> collect()
  expect_identical(nrow(res), 2L)
  expect_identical(sum(is.nan(res$a) & is.nan(res$b)), 1L)
})

test_that("a NaN computed on the GPU (0 / 0) matches NaN in a non-equi join", {
  skip_if_no_gpu()
  x <- data.frame(n = c(0, 1, 2, 0), id = 1:4)
  y <- data.frame(m = c(0, 1, 3), v = c("p", "q", "r"))
  p67j_expect(x, function(t) {
    yy <- dplyr::mutate(p67j_y(t, y), b = m / m)
    t |>
      dplyr::mutate(a = n / n) |>
      dplyr::inner_join(yy, by = dplyr::join_by(a >= b))
  })
  p67j_expect(x, function(t) {
    yy <- dplyr::mutate(p67j_y(t, y), b = m / m)
    t |>
      dplyr::mutate(a = n / n) |>
      dplyr::left_join(yy, by = dplyr::join_by(a <= b))
  })
})

test_that("left, right, full, semi and anti joins keep NaN matches", {
  skip_if_no_gpu()
  for (by in list(dplyr::join_by(a >= b), dplyr::join_by(a <= b))) {
    p67j_expect(p67j_x, function(t) dplyr::left_join(t, p67j_y(t, p67j_yv), by = by))
    p67j_expect(p67j_x, function(t) dplyr::right_join(t, p67j_y(t, p67j_yv), by = by))
    p67j_expect(p67j_x, function(t) dplyr::full_join(t, p67j_y(t, p67j_yv), by = by))
    p67j_expect(p67j_x, function(t) dplyr::semi_join(t, p67j_y(t, p67j_yv), by = by))
    p67j_expect(p67j_x, function(t) dplyr::anti_join(t, p67j_y(t, p67j_yv), by = by))
  }
})

test_that("NaN never matches NA or a number, and strict conditions never match NaN", {
  skip_if_no_gpu()
  # NaN only in x, NA only in y: no missing pair matches
  x <- data.frame(a = c(NaN, 1, NaN))
  y <- data.frame(b = c(NA, 0, 5))
  for (by in list(dplyr::join_by(a >= b), dplyr::join_by(a <= b))) {
    p67j_expect(x, function(t) dplyr::inner_join(t, p67j_y(t, y), by = by))
    p67j_expect(x, function(t) dplyr::left_join(t, p67j_y(t, y), by = by))
  }
  for (by in list(dplyr::join_by(a > b), dplyr::join_by(a < b))) {
    p67j_expect(p67j_x, function(t) dplyr::inner_join(t, p67j_y(t, p67j_yv), by = by))
    p67j_expect(p67j_x, function(t) dplyr::full_join(t, p67j_y(t, p67j_yv), by = by))
  }
})

test_that("na_matches = 'never' matches no NaN", {
  skip_if_no_gpu()
  for (by in list(dplyr::join_by(a >= b), dplyr::join_by(a <= b))) {
    p67j_expect(p67j_x, function(t) dplyr::inner_join(t, p67j_y(t, p67j_yv), by = by, na_matches = "never"))
    p67j_expect(p67j_x, function(t) dplyr::left_join(t, p67j_y(t, p67j_yv), by = by, na_matches = "never"))
  }
})

test_that("several NaN rows on both sides give every NaN pair", {
  skip_if_no_gpu()
  x <- data.frame(a = c(NaN, NaN, 2, NaN), id = 1:4)
  y <- data.frame(b = c(1, NaN, NaN), w = 1:3)
  p67j_expect(x, function(t) dplyr::inner_join(t, p67j_y(t, y), by = dplyr::join_by(a >= b)))
  p67j_expect(x, function(t) dplyr::full_join(t, p67j_y(t, y), by = dplyr::join_by(a <= b)))
})

test_that("between(), within() and overlaps() match NaN bounds to a NaN value", {
  skip_if_no_gpu()
  x <- data.frame(a = c(NaN, 1, NA, 4))
  y <- data.frame(lo = c(NaN, 0, NA, 3), hi = c(NaN, 3, NA, 5))
  p67j_expect(x, function(t) dplyr::inner_join(t, p67j_y(t, y), by = dplyr::join_by(between(a, lo, hi))))
  p67j_expect(x, function(t) dplyr::left_join(t, p67j_y(t, y), by = dplyr::join_by(within(a, a, lo, hi))))
  p67j_expect(x, function(t) dplyr::inner_join(t, p67j_y(t, y), by = dplyr::join_by(overlaps(a, a, lo, hi))))
})

test_that("an equi key plus a non-equi NaN condition matches NaN pairs", {
  skip_if_no_gpu()
  x <- data.frame(k = c(1, 1, 2, NaN), a = c(NaN, 1, NaN, 2))
  y <- data.frame(k = c(1, 2, NaN), b = c(NaN, 0, 1))
  p67j_expect(x, function(t) dplyr::inner_join(t, p67j_y(t, y), by = dplyr::join_by(k, a >= b)))
  p67j_expect(x, function(t) dplyr::left_join(t, p67j_y(t, y), by = dplyr::join_by(k, a <= b)))
})

test_that("an integer key against a double NaN key never matches the NaN", {
  skip_if_no_gpu()
  x <- data.frame(a = c(1L, NA, 3L))
  y <- data.frame(b = c(NaN, 1, NA))
  p67j_expect(x, function(t) dplyr::inner_join(t, p67j_y(t, y), by = dplyr::join_by(a >= b)))
})

test_that("a self join with >= matches NaN rows to each other", {
  skip_if_no_gpu()
  x <- data.frame(a = c(NaN, 1, NaN))
  p67j_expect(x, function(t) dplyr::inner_join(t, t, by = dplyr::join_by(a >= a)))
})
