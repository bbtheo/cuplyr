# #67: sum() and mean() of doubles whose running sum overflows the double
# range. Base R accumulates in long double, so a sum that only overflows in
# double precision is finite when its value fits (`sum(c(1e308, 1e308,
# -1e308))` is 1e308) and a mean of finite values is always finite
# (`mean(c(1e308, 1e308))` is 1e308). A sum whose value is beyond the double
# range is still Inf, and an Inf or NaN input still gives Inf or NaN.
#
# Covered: summarise() (grouped, ungrouped, .by, na.rm, across()) and the
# window mean()/sum() of mutate() (grouped and ungrouped), eager and lazy.
# expect_equal() treats NaN and NA as equal (#160), so the NaN pattern is
# compared explicitly.

p67s_nan_pattern <- function(res) {
  res <- tibble::as_tibble(res)
  dbl <- vapply(res, is.double, logical(1))
  lapply(res[dbl], is.nan)
}

p67s_expect <- function(df, pipeline, ...) {
  e <- expect_same_as_dplyr(df, pipeline, ...)
  expect_identical(p67s_nan_pattern(e$gpu), p67s_nan_pattern(e$oracle))
  l <- expect_same_as_dplyr_lazy(df, pipeline, ...)
  expect_identical(p67s_nan_pattern(l$gpu), p67s_nan_pattern(l$oracle))
  invisible(e)
}

# g 1: the sum overflows on the way, its value fits (sum 1e308)
# g 2: the sum is beyond the range (Inf), the mean fits (1e308)
# g 3: an Inf input (Inf both)
# g 4: an NA (NA; with na.rm -1e308)
# g 5: Inf and -Inf (NaN)
# g 6: negative overflow (sum -Inf, mean -1.5e308)
# g 7: ordinary values
# g 8: a NaN input next to large values (NaN)
p67s_df <- data.frame(
  g = c(1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8),
  x = c(1e308, 1e308, -1e308, 1e308, 1e308, Inf, 1e308, -1e308, NA,
        Inf, -Inf, -1.5e308, -1.5e308, 1.5, 2.25, NaN, 1.7e308)
)

test_that("ungrouped summarise() mean() of two 1e308 is 1e308 (the issue's case)", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1e308, 1e308))
  p67s_expect(df, function(t) dplyr::summarise(t, m = mean(x), s = sum(x)))
  res <- tbl_gpu(df) |> dplyr::summarise(m = mean(x)) |> collect()
  expect_identical(res$m, 1e308)
})

test_that("ungrouped sum() that overflows on the way gives base R's value", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1e308, 1e308, -1e308, 2))
  p67s_expect(df, function(t) {
    dplyr::summarise(t, s = sum(x), m = mean(x), s_rm = sum(x, na.rm = TRUE), m_rm = mean(x, na.rm = TRUE))
  })
  df_neg <- data.frame(x = c(-1e308, -1e308, 1e308))
  p67s_expect(df_neg, function(t) dplyr::summarise(t, s = sum(x), m = mean(x)))
})

test_that("a mean of many values near the double maximum stays finite", {
  skip_if_no_gpu()
  df <- data.frame(x = rep(c(1.7e308, 1.6e308), 5000))
  p67s_expect(df, function(t) dplyr::summarise(t, m = mean(x), s = sum(x)))
  df_neg <- data.frame(x = rep(-1.7e308, 10000))
  p67s_expect(df_neg, function(t) dplyr::summarise(t, m = mean(x), s = sum(x)))
})

test_that("grouped summarise() mean()/sum() match base R per group", {
  skip_if_no_gpu()
  p67s_expect(p67s_df, function(t) {
    t |>
      dplyr::group_by(g) |>
      dplyr::summarise(
        m = mean(x), s = sum(x),
        m_rm = mean(x, na.rm = TRUE), s_rm = sum(x, na.rm = TRUE)
      )
  })
})

test_that("summarise(.by = ) and across() overflow like base R", {
  skip_if_no_gpu()
  p67s_expect(p67s_df, function(t) dplyr::summarise(t, m = mean(x), s = sum(x), .by = g))
  df <- data.frame(g = c(1, 1, 2, 2), x = c(1e308, 1e308, 1, 2), y = c(-1e308, -1e308, 1e308, -1e308))
  p67s_expect(df, function(t) {
    t |>
      dplyr::group_by(g) |>
      dplyr::summarise(dplyr::across(c(x, y), list(m = mean, s = sum)))
  })
})

test_that("mutate() window mean()/sum() overflow like base R", {
  skip_if_no_gpu()
  p67s_expect(p67s_df, function(t) {
    t |>
      dplyr::group_by(g) |>
      dplyr::mutate(m = mean(x), s = sum(x), m_rm = mean(x, na.rm = TRUE))
  })
  df <- data.frame(x = c(1e308, 1e308, -1e308))
  p67s_expect(df, function(t) dplyr::mutate(t, m = mean(x), s = sum(x)))
  p67s_expect(data.frame(x = c(1e308, 1e308)), function(t) dplyr::mutate(t, m = mean(x)))
})

test_that("ordinary sums and empty inputs are unchanged", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2), x = c(1.5, -2.25, 1e10))
  p67s_expect(df, function(t) dplyr::summarise(dplyr::group_by(t, g), m = mean(x), s = sum(x)))
  p67s_expect(df, function(t) {
    dplyr::summarise(dplyr::filter(t, x > 1e20), m = mean(x), s = sum(x))
  })
  # a mean of zeros keeps base R's +0 (the zero-sign rule)
  z <- data.frame(x = c(-0, -0))
  res <- tbl_gpu(z) |> dplyr::summarise(m = mean(x), s = sum(x)) |> collect()
  expect_identical(1 / res$m, Inf)
  expect_identical(1 / res$s, Inf)
})
