# #263: a double sum() or mean() whose plain GPU sum leaves the double range
# (+-Inf or NaN) gives base R's value for that group. Base R adds a group's
# values from left to right in a long double (rsum() and real_mean() in R's
# src/main/summary.c), so large values that overflow a double on the way and
# then cancel give an exact 0, and a small term added next to a huge partial
# sum is dropped. The GPU used to recompute such a group as a parallel sum of
# scaled values, whose rounding left 7.66e294 where dplyr gives 0.
#
# Every group below overflows in any order the GPU could add it (thousands of
# contiguous rows of the same sign), so its value is base R's bit for bit and
# is compared with identical(). Groups whose plain sum stays finite keep the
# parallel sum (last-bit differences, see ?summarise.tbl_gpu); they are
# compared with the oracle's tolerance only.
#
# Covered: summarise() grouped, ungrouped and .by, mutate() window sum() and
# mean() grouped and ungrouped, eager and lazy; NA with and without na.rm,
# NaN and Inf inputs, a 0-row input.

p263_nan_pattern <- function(res) {
  res <- tibble::as_tibble(res)
  dbl <- vapply(res, is.double, logical(1))
  lapply(res[dbl], is.nan)
}

# expect_same_as_dplyr() eager and lazy, the NaN pattern (expect_equal() treats
# NaN and NA alike), and `exact` double columns identical to dplyr's.
p263_expect <- function(df, pipeline, exact = character(), ...) {
  for (mode in c("eager", "lazy")) {
    r <- if (mode == "eager") {
      expect_same_as_dplyr(df, pipeline, ...)
    } else {
      expect_same_as_dplyr_lazy(df, pipeline, ...)
    }
    expect_identical(p263_nan_pattern(r$gpu), p263_nan_pattern(r$oracle), info = mode)
    for (col in exact) {
      expect_identical(r$gpu[[col]], r$oracle[[col]], info = paste(mode, col))
    }
  }
  invisible(NULL)
}

p263_big <- 1e308
p263_n <- 2000L
# The issue's case: n values of 1e308, then n of -1e308. Base R: exactly 0.
p263_cancel <- c(rep(p263_big, p263_n), rep(-p263_big, p263_n))

test_that("a sum that overflows on the way and cancels is base R's 0 (the issue's case)", {
  skip_if_no_gpu()
  df <- data.frame(g = 1L, v = p263_cancel)
  p263_expect(df, function(t) dplyr::summarise(t, s = sum(v), m = mean(v)), exact = c("s", "m"))
  p263_expect(df, function(t) {
    dplyr::summarise(dplyr::group_by(t, g), s = sum(v), m = mean(v))
  }, exact = c("s", "m"))
  p263_expect(df, function(t) dplyr::summarise(t, s = sum(v), m = mean(v), .by = g),
              exact = c("s", "m"))
  res <- tbl_gpu(df) |> dplyr::summarise(s = sum(v), m = mean(v)) |> collect()
  expect_identical(res$s, 0)
  expect_identical(res$m, 0)
})

test_that("base R's left-to-right order decides which small terms survive", {
  skip_if_no_gpu()
  # g 1: the 1 comes after 2000 * 1e308 and is lost in the long double (R: 0)
  # g 2: the 1 comes after the values cancelled, so it stays (R: 1)
  # g 3: the 1 comes first and is lost (R: 0); g 4: all negative first (R: -2.5)
  # Rows of the groups are interleaved, so an order taken from the group
  # keys rather than from the rows would show.
  vals <- list(
    c(rep(p263_big, p263_n), 1, rep(-p263_big, p263_n)),
    c(rep(p263_big, p263_n), rep(-p263_big, p263_n), 1),
    c(1, rep(-p263_big, p263_n), rep(p263_big, p263_n)),
    c(rep(-p263_big, p263_n), rep(p263_big, p263_n), -2.5)
  )
  n <- length(vals[[1L]])
  df <- data.frame(
    g = rep(c(3L, 1L, 4L, 2L), times = n),
    v = as.vector(rbind(vals[[3L]], vals[[1L]], vals[[4L]], vals[[2L]]))
  )
  expect_identical(vapply(vals, sum, 0), c(0, 1, 0, -2.5))
  p263_expect(df, function(t) {
    dplyr::summarise(dplyr::group_by(t, g), s = sum(v), m = mean(v))
  }, exact = c("s", "m"))
  p263_expect(df, function(t) dplyr::summarise(t, s = sum(v), m = mean(v), .by = g),
              exact = c("s", "m"))
  for (i in seq_along(vals)) {
    one <- data.frame(v = vals[[i]])
    p263_expect(one, function(t) dplyr::summarise(t, s = sum(v), m = mean(v)),
                exact = c("s", "m"), info = paste("ungrouped", i))
  }
})

test_that("a mean whose sum overflows is base R's mean() bit for bit", {
  skip_if_no_gpu()
  # base R's real_mean(): a sum beyond the double range divides each term by n
  # first, then corrects with a second pass; a finite sum is divided, then
  # corrected
  df <- data.frame(
    g = rep(1:3, each = 3001L),
    v = c(rep(1.7e308, 3000L), 1.1e308,
          rep(c(1.7e308, -1.1e308, 1.3e308), 1000L), 3,
          rep(-1.5e308, 3000L), -1.7e308)
  )
  p263_expect(df, function(t) {
    dplyr::summarise(dplyr::group_by(t, g), s = sum(v), m = mean(v))
  }, exact = c("s", "m"))
  p263_expect(df, function(t) dplyr::summarise(t, s = sum(v), m = mean(v)), exact = c("s", "m"))
})

test_that("only the groups that overflow change; the others keep their values", {
  skip_if_no_gpu()
  df <- data.frame(
    g = c(rep(1L, 2L * p263_n), 2L, 2L, 2L, 3L),
    v = c(p263_cancel, 1.5, -2.25, 1e10, 7)
  )
  p263_expect(df, function(t) {
    dplyr::summarise(dplyr::group_by(t, g), s = sum(v), m = mean(v))
  })
  e <- tbl_gpu(df) |> dplyr::group_by(g) |> dplyr::summarise(s = sum(v), m = mean(v)) |>
    collect()
  expect_identical(e$s[[1L]], 0)
  expect_identical(e$m[[1L]], 0)
})

test_that("NA, NaN and Inf inputs next to an overflowing sum give base R's value", {
  skip_if_no_gpu()
  # g 1: an NA in the middle (NA; with na.rm the rest cancels to 0)
  # g 2: a NaN (NaN; with na.rm 0)
  # g 3: an Inf after the overflow (Inf)
  # g 4: Inf and -Inf (NaN)
  df <- data.frame(
    g = rep(1:4, each = 2L * p263_n + 1L),
    v = c(rep(p263_big, p263_n), NA, rep(-p263_big, p263_n),
          rep(p263_big, p263_n), NaN, rep(-p263_big, p263_n),
          rep(p263_big, p263_n), Inf, rep(-p263_big, p263_n),
          rep(p263_big, p263_n), Inf, -Inf, rep(-p263_big, p263_n - 1L))
  )
  p263_expect(df, function(t) {
    dplyr::summarise(dplyr::group_by(t, g),
                     s = sum(v), m = mean(v),
                     s_rm = sum(v, na.rm = TRUE), m_rm = mean(v, na.rm = TRUE))
  }, exact = c("s_rm", "m_rm"))
})

test_that("mutate() window sum() and mean() of an overflowing group are base R's", {
  skip_if_no_gpu()
  df <- data.frame(
    g = rep(c(2L, 1L), times = 2L * p263_n),
    v = as.vector(rbind(p263_cancel, rev(p263_cancel)))
  )
  p263_expect(df, function(t) {
    dplyr::mutate(dplyr::group_by(t, g), s = sum(v), m = mean(v))
  }, exact = c("s", "m"))
  p263_expect(df, function(t) dplyr::mutate(t, s = sum(v), m = mean(v), .by = g),
              exact = c("s", "m"))
  one <- data.frame(v = p263_cancel)
  p263_expect(one, function(t) dplyr::mutate(t, s = sum(v), m = mean(v)), exact = c("s", "m"))
})

test_that("a 0-row input and ordinary sums are unchanged", {
  skip_if_no_gpu()
  df <- data.frame(g = 1L, v = p263_cancel)
  p263_expect(df, function(t) {
    dplyr::summarise(dplyr::filter(t, v > 1e308 * 1.5), s = sum(v), m = mean(v))
  })
  p263_expect(df, function(t) {
    dplyr::summarise(dplyr::group_by(dplyr::filter(t, v > 1e308 * 1.5), g), s = sum(v), m = mean(v))
  })
  ord <- data.frame(g = c(1L, 1L, 2L), v = c(1.5, -2.25, 1e10))
  p263_expect(ord, function(t) dplyr::summarise(dplyr::group_by(t, g), s = sum(v), m = mean(v)))
})
