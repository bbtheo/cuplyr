# #67: sum() and mean() of doubles whose running sum overflows the double
# range. Base R accumulates in long double, so a sum that only overflows in
# double precision is finite when its value fits (`sum(c(1e308, 1e308,
# -1e308))` is 1e308) and a mean of finite values is always finite
# (`mean(c(1e308, 1e308))` is 1e308). A sum whose value is beyond the double
# range is still Inf, and an Inf or NaN input still gives Inf or NaN.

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
  expect_dplyr_both(df, function(t) dplyr::summarise(t, m = mean(x), s = sum(x)))
  res <- tbl_gpu(df) |> dplyr::summarise(m = mean(x)) |> collect()
  expect_identical(res$m, 1e308)
})

test_that("ungrouped sum() that overflows on the way gives base R's value", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1e308, 1e308, -1e308, 2))
  expect_dplyr_both(df, function(t) {
    dplyr::summarise(t, s = sum(x), m = mean(x), s_rm = sum(x, na.rm = TRUE), m_rm = mean(x, na.rm = TRUE))
  })
  df_neg <- data.frame(x = c(-1e308, -1e308, 1e308))
  expect_dplyr_both(df_neg, function(t) dplyr::summarise(t, s = sum(x), m = mean(x)))
})

test_that("a mean of many values near the double maximum stays finite", {
  skip_if_no_gpu()
  df <- data.frame(x = rep(c(1.7e308, 1.6e308), 5000))
  expect_dplyr_both(df, function(t) dplyr::summarise(t, m = mean(x), s = sum(x)))
  df_neg <- data.frame(x = rep(-1.7e308, 10000))
  expect_dplyr_both(df_neg, function(t) dplyr::summarise(t, m = mean(x), s = sum(x)))
})

test_that("grouped summarise() mean()/sum() match base R per group", {
  skip_if_no_gpu()
  expect_dplyr_both(p67s_df, function(t) {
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
  expect_dplyr_both(p67s_df, function(t) dplyr::summarise(t, m = mean(x), s = sum(x), .by = g))
  df <- data.frame(g = c(1, 1, 2, 2), x = c(1e308, 1e308, 1, 2), y = c(-1e308, -1e308, 1e308, -1e308))
  expect_dplyr_both(df, function(t) {
    t |>
      dplyr::group_by(g) |>
      dplyr::summarise(dplyr::across(c(x, y), list(m = mean, s = sum)))
  })
})

test_that("mutate() window mean()/sum() overflow like base R", {
  skip_if_no_gpu()
  expect_dplyr_both(p67s_df, function(t) {
    t |>
      dplyr::group_by(g) |>
      dplyr::mutate(m = mean(x), s = sum(x), m_rm = mean(x, na.rm = TRUE))
  })
  df <- data.frame(x = c(1e308, 1e308, -1e308))
  expect_dplyr_both(df, function(t) dplyr::mutate(t, m = mean(x), s = sum(x)))
  expect_dplyr_both(data.frame(x = c(1e308, 1e308)), function(t) dplyr::mutate(t, m = mean(x)))
})

test_that("ordinary sums and empty inputs are unchanged", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2), x = c(1.5, -2.25, 1e10))
  expect_dplyr_both(df, function(t) dplyr::summarise(dplyr::group_by(t, g), m = mean(x), s = sum(x)))
  expect_dplyr_both(df, function(t) {
    dplyr::summarise(dplyr::filter(t, x > 1e20), m = mean(x), s = sum(x))
  })
  # a mean of zeros keeps base R's +0 (the zero-sign rule)
  z <- data.frame(x = c(-0, -0))
  res <- tbl_gpu(z) |> dplyr::summarise(m = mean(x), s = sum(x)) |> collect()
  expect_identical(1 / res$m, Inf)
  expect_identical(1 / res$s, Inf)
})

# --- many groups ---
#
# A sum that overflows is recomputed by a second groupby call, whose groups can come back
# in another order; the patch is matched to its groups by sorting both key tables. With a
# handful of groups the two orders almost always agree, so here every group has its own
# overflowing value (a, a, -a: the result is `a`), and a patch on the wrong group shows.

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
  expect_dplyr_both(df, p67g_summ)
  expect_dplyr_both(df, p67g_by)
  expect_dplyr_both(df, p67g_win)
})

test_that("a string key gets each patch on its own group", {
  skip_if_no_gpu()
  df <- p67g_shuffle(data.frame(g = rep(sprintf("k%05d", seq_len(p67g_k)), each = 3),
                                x = p67g_x))
  expect_dplyr_both(df, p67g_summ)
  expect_dplyr_both(df, p67g_by)
  expect_dplyr_both(df, p67g_win)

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
  expect_dplyr_both(df, summ2)
  expect_dplyr_both(df, by2)
  expect_dplyr_both(df, win2)
})

test_that("a median() next to an overflowing sum() keeps the patch aligned", {
  skip_if_no_gpu()
  # median() makes the groupby build its sort helper, so the rescan sorts too:
  # this pins the sort path's (identity) alignment, next to the hash-path tests
  df <- p67g_shuffle(data.frame(g = rep(sprintf("k%05d", seq_len(p67g_k)), each = 3),
                                x = p67g_x))
  expect_dplyr_both(df, function(t) {
    dplyr::group_by(t, g) |>
      dplyr::summarise(md = median(x), m = mean(x), s = sum(x), .groups = "drop")
  })
})
