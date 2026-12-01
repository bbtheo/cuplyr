# #67: the overflow patch of a double sum()/mean() is aligned with its groups.
#
# A sum that overflows is recomputed by a second groupby call, whose groups can
# come back in another order than the first call's; the patch is then matched
# to its groups by sorting both key tables. With a handful of groups the two
# orders almost always agree, so a missing or wrong alignment would pass the
# few-group acceptance tests. Here every group has its own overflowing value
# (a, a, -a: the running sum leaves the double range, the result is `a`), so a
# patch that lands on the wrong group gives the wrong number.
#
# expect_equal() treats NaN as NA (#160); the NaN pattern is compared
# explicitly.

p67g_nan_pattern <- function(res) {
  res <- tibble::as_tibble(res)
  lapply(res[vapply(res, is.double, logical(1))], is.nan)
}

p67g_expect <- function(df, pipeline, ...) {
  e <- expect_same_as_dplyr(df, pipeline, ...)
  expect_identical(p67g_nan_pattern(e$gpu), p67g_nan_pattern(e$oracle))
  l <- expect_same_as_dplyr_lazy(df, pipeline, ...)
  expect_identical(p67g_nan_pattern(l$gpu), p67g_nan_pattern(l$oracle))
  invisible(e)
}

# k groups of three rows, a different overflowing `a` in each, shuffled
p67g_k <- 4000L
p67g_a <- 1.7e308 * (0.6 + 0.4 * seq_len(p67g_k) / p67g_k)
p67g_shuffle <- function(df) {
  df <- df[withr::with_seed(67, sample(nrow(df))), ]
  rownames(df) <- NULL
  df
}
p67g_x <- as.vector(rbind(p67g_a, p67g_a, -p67g_a))

p67g_summ <- function(t) {
  dplyr::group_by(t, g) |>
    dplyr::summarise(m = mean(x), s = sum(x), s_rm = sum(x, na.rm = TRUE),
                     m_rm = mean(x, na.rm = TRUE), .groups = "drop")
}
p67g_by <- function(t) {
  dplyr::summarise(t, m = mean(x), s = sum(x), .by = g)
}
p67g_win <- function(t) {
  dplyr::group_by(t, g) |>
    dplyr::mutate(s = sum(x, na.rm = TRUE), m = mean(x)) |>
    dplyr::ungroup()
}

test_that("a double key with NaN, NA, -0 and +0 groups gets each patch on its own group", {
  skip_if_no_gpu()
  special <- data.frame(
    g = c(NaN, NaN, NaN, NA, NA, NA, -0, -0, -0, 0, 0, 0,
          9999.25, 9999.25, 9999.75, 9999.75, 9999.75, 9999.875, 9999.875, 9999.875,
          9999.5, 9999.5, 9999.5, 9999.5),
    x = c(1.5e308, 1.5e308, -1.4e308, 1.6e308, 1.6e308, -1.5e308,
          1.2e308, 1.2e308, -1.1e308, 1.3e308, 1.3e308, -1.25e308,
          -1.7e308, -1.7e308, Inf, -1e308, -1e308, Inf, -Inf, 1,
          1e308, 1e308, -1e308, NA)
  )
  extra <- data.frame(g = c(7.5, 77.5, 777.5, 8.5), x = c(NaN, NaN, NaN, NA))
  df <- p67g_shuffle(rbind(
    data.frame(g = rep(seq_len(p67g_k) + 0.5, each = 3), x = p67g_x), special, extra
  ))
  p67g_expect(df, p67g_summ)
  p67g_expect(df, p67g_by)
  p67g_expect(df, p67g_win)
})

test_that("a string key gets each patch on its own group", {
  skip_if_no_gpu()
  df <- p67g_shuffle(data.frame(g = rep(sprintf("k%05d", seq_len(p67g_k)), each = 3),
                                x = p67g_x))
  p67g_expect(df, p67g_summ)
  p67g_expect(df, p67g_by)
  p67g_expect(df, p67g_win)

  # against the known answer, not only dplyr's: group j sums to a_j
  res <- tbl_gpu(df, lazy = FALSE) |> p67g_summ() |> collect()
  at <- match(sprintf("k%05d", seq_len(p67g_k)), res$g)
  expect_equal(res$s[at], p67g_a, tolerance = 1e-12)
  expect_equal(res$m[at], p67g_a / 3, tolerance = 1e-12)
})

test_that("two keys get each patch on its own group", {
  skip_if_no_gpu()
  j <- seq_len(p67g_k)
  df <- p67g_shuffle(data.frame(g = rep(j %% 61L, each = 3),
                                h = rep(sprintf("h%d", j %/% 61L), each = 3),
                                x = p67g_x))
  summ2 <- function(t) {
    dplyr::group_by(t, g, h) |>
      dplyr::summarise(m = mean(x), s = sum(x), .groups = "drop")
  }
  by2 <- function(t) dplyr::summarise(t, m = mean(x), s = sum(x), .by = c(g, h))
  win2 <- function(t) {
    dplyr::group_by(t, g, h) |>
      dplyr::mutate(s = sum(x, na.rm = TRUE), m = mean(x)) |>
      dplyr::ungroup()
  }
  p67g_expect(df, summ2)
  p67g_expect(df, by2)
  p67g_expect(df, win2)
})

test_that("a median() next to an overflowing sum() keeps the patch aligned", {
  skip_if_no_gpu()
  # median() makes the groupby build its sort helper, so the rescan sorts too:
  # this pins the sort path's (identity) alignment, next to the hash-path tests
  df <- p67g_shuffle(data.frame(g = rep(sprintf("k%05d", seq_len(p67g_k)), each = 3),
                                x = p67g_x))
  p67g_expect(df, function(t) {
    dplyr::group_by(t, g) |>
      dplyr::summarise(md = median(x), m = mean(x), s = sum(x), .groups = "drop")
  })
})
