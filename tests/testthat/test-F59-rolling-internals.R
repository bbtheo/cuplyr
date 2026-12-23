# roll_*() branches test-parity-F59-rolling.R does not reach: the scan path at every width (narrow mean/sum/min/max otherwise run on
# cudf's kernel; cuplyr.roll_path = "scans" forces it), both sides of the width
# threshold, w > 4096, windows without a value, and values whose squares or sums
# overflow a double.

test_that("B1: a window part with no finite value (na.rm = TRUE) is exact, eager and lazy", {
  skip_if_no_gpu()
  df <- data.frame(x = c(0.1, 0.2, 0.3, NA, 1e17, 7))
  df2 <- data.frame(x = c(1e200, NA, NA, 0.1, 0.2, 0.3))
  expect_roll_grid(df, 3L, stats = c("mean", "sum"), na_rm = TRUE, tol = 1e-15, floor = 0)
  expect_roll_grid(df2, 3L, stats = c("mean", "sum"), na_rm = TRUE, tol = 1e-15, floor = 0)
  expect_roll_grid(df2, 3L, stats = "sd", na_rm = TRUE, tol = 1e-12, floor = 0)
  # two statistics in one mutate() share a scan
  mean_na <- roll_spec("mean", 3L, TRUE)
  for (lazy in c(FALSE, TRUE)) {
    expect_rolls(df, list(m = mean_na, s = roll_spec("sum", 3L, TRUE)), lazy = lazy,
                 tol = 1e-14, floor = 0)
    expect_rolls(df2, list(d = roll_spec("sd", 3L, TRUE), m = mean_na), lazy = lazy,
                 tol = c(1e-12, 1e-14), floor = 0)
  }
})

test_that("B1: mixed magnitudes with NA, na.rm = TRUE, every row within 1e-12 of its window", {
  skip_if_no_gpu()
  set.seed(5912)
  n <- 20000L
  x <- ifelse(stats::runif(n) < 0.5, stats::rnorm(n), 1e9 + stats::rnorm(n))
  x[sample.int(n, n / 10)] <- NA
  df <- data.frame(x = x)
  for (w in c(3L, 4L, 11L)) {
    for (stat in c("sum", "mean")) {
      got <- roll_gpu(df, list(y = roll_spec(stat, w, TRUE)), lazy = FALSE)$y
      expect_roll_rows(got, roll_ref(x, w, stat, TRUE), paste(stat, w), tol = 1e-12,
                       floor = 0, scale = roll_ref(abs(x), w, stat, TRUE))
    }
  }
  expect_rolls(df, list(y = roll_spec("sd", 3L, TRUE)), lazy = FALSE, tol = 1e-9, floor = 0)
})

test_that("windows wider than 4096 match the reference (NA-free and with NA)", {
  skip_if_no_gpu()
  set.seed(5913)
  x <- stats::rnorm(12000) + 100
  expect_roll_grid(data.frame(x = x), 5000L, na_rm = FALSE, lazy = FALSE, tol = 1e-12, floor = 0)
  x[c(10, 6000, 6001)] <- NA
  expect_roll_grid(data.frame(x = x), 5000L, stats = c("mean", "sum", "sd"), na_rm = TRUE,
                   lazy = FALSE, tol = 1e-12, floor = 0)
})

test_that("widths either side of the cudf/scan threshold agree with the reference (NA, Inf, groups)", {
  skip_if_no_gpu()
  set.seed(5914)
  n <- 3000L
  g <- sample.int(3, n, TRUE)
  x <- stats::rnorm(n) * 10^sample(-2:3, n, TRUE)
  x[sample.int(n, 100)] <- NA
  x[sample.int(n, 3)] <- Inf
  expect_roll_grid(data.frame(g = g, x = x), c(31L, 64L, 65L, 100L, 128L, 129L, 257L, 600L),
                   stats = c("mean", "sum", "min", "max"), lazy = FALSE, grouped = TRUE, floor = 0)
})

test_that("B4: the opt-in falls back to the sorted engine when data.table lacks frollmedian", {
  skip_if_no_binding()
  withr::local_envvar(CUPLYR_ROLL_MEDIAN = NA)
  withr::local_options(cuplyr.roll_median = "frollmedian")
  old <- roll_median_state$noted
  roll_median_state$noted <- TRUE # not the one-time message
  withr::defer(roll_median_state$noted <- old)
  local_mocked_bindings(
    roll_has_frollmedian = function() FALSE,
    roll_median_dt = function(...) stop("data.table path used")
  )
  expect_identical(roll_median(c(1, 2, 3), 2), c(NA, 1.5, 2.5))
  x <- c(3, NA, 1, 4, 1, NaN, 5, 9, 2, 6)
  expect_identical(roll_median(x, 3, na.rm = TRUE), roll_median_sorted(x, 3, na.rm = TRUE))
  expect_identical(roll_median(x, 3), roll_median_sorted(x, 3))
})

test_that("B4: the helper checks the installed data.table version, not just its presence", {
  expect_type(roll_has_frollmedian(), "logical")
  skip_if_not_installed("data.table", "1.18.4")
  expect_true(roll_has_frollmedian())
})

# --- the scan path at every width ------------------------------------------------

test_that("forced scans: edge values (Inf of both signs, NA, NaN, runs of NA), eager and lazy", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.roll_path = "scans")
  df <- roll_edge_df()
  nx <- nrow(df)
  expect_roll_grid(df, c(1L, 2L, 3L, 5L, nx - 1L, nx, nx + 1L))
})

test_that("forced scans: interleaved groups, NA keys, short and all-NA groups", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.roll_path = "scans")
  expect_roll_grid(roll_grouped_df(), c(1L, 2L, 3L, 7L, 25L), grouped = TRUE)
})

test_that("forced scans: several specs on one column, filter, 0 rows, integer and logical inputs", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.roll_path = "scans")
  df <- roll_mixed_df()
  expect_dplyr_both(df, roll_mixed)
  expect_same_as_dplyr(
    df, function(d) dplyr::filter(d, roll_sd(x, 3) > 0.5, roll_sum(x, 4, na.rm = TRUE) < 2)
  )

  expect_roll_grid(data.frame(x = numeric(0)), 3L, na_rm = FALSE, lazy = FALSE)
  xi <- c(3L, 1L, NA, 4L, 1L, 5L, 9L, 2L, 6L)
  expect_roll_grid(data.frame(x = xi), 3L, stats = c("mean", "sd"), lazy = FALSE)
  xl <- c(TRUE, FALSE, NA, TRUE, TRUE, FALSE, TRUE)
  expect_roll_grid(data.frame(x = xl), 2L, stats = "mean", na_rm = TRUE, lazy = FALSE)
})

test_that("forced scans: a window that is exactly the table, and the last segment short", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.roll_path = "scans")
  set.seed(5915)
  for (n in c(7L, 8L, 9L, 23L, 24L, 25L)) {
    df <- data.frame(g = rep(1:3, length.out = n), x = stats::rnorm(n, 1e6))
    expect_roll_grid(df, c(2L, 3L, 4L, 7L, 8L, n - 1L, n), stats = c("mean", "sum", "sd"),
                     na_rm = FALSE, lazy = FALSE, tol = 1e-12)
    expect_roll_grid(df, 2:3, stats = "sd", na_rm = FALSE, lazy = FALSE, grouped = TRUE)
  }
})

test_that("forced scans: random group sizes (many shorter than a window), clean and with NA", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.roll_path = "scans")
  set.seed(5916)
  for (rep in 1:4) {
    sizes <- sample(c(1:6, 15, 40), 120, TRUE)
    g <- rep(seq_along(sizes), sizes)
    n <- length(g)
    x <- stats::rnorm(n) * 10^sample(0:3, n, TRUE) + sample(c(0, 1e6), n, TRUE)
    if (rep > 2) x[sample.int(n, n / 8)] <- NA
    perm <- sample.int(n)
    expect_roll_grid(data.frame(g = g[perm], x = x[perm]), c(2L, 3L, 5L, 8L, 13L),
                     lazy = FALSE, grouped = TRUE, tol = 1e-8)
  }
})

test_that("forced scans: mean, sum and sd of one column at one width share their scans correctly", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.roll_path = "scans")
  set.seed(5917)
  n <- 1500L
  df <- data.frame(g = sample.int(5, n, TRUE), x = 1e9 + stats::rnorm(n))
  df_na <- df
  df_na$x[sample.int(n, 120)] <- NA
  for (w in c(7L, 64L)) {
    specs <- list(m = roll_spec("mean", w), s = roll_spec("sum", w), m2 = roll_spec("mean", w, TRUE),
                  d = roll_spec("sd", w), d2 = roll_spec("sd", w, TRUE))
    tol <- c(1e-12, 1e-12, 1e-12, 1e-10, 1e-10)
    for (grouped in c(FALSE, TRUE)) {
      expect_rolls(df, specs, grouped = grouped, tol = tol)
      expect_rolls(df_na, specs, "with NA:", grouped = grouped, tol = tol)
    }
  }
})

test_that("the cuplyr.roll_path switch: option first, then the environment, unknown values warn", {
  withr::local_options(cuplyr.roll_path = NULL)
  withr::local_envvar(CUPLYR_ROLL_PATH = NA)
  expect_identical(roll_path_option(), "auto")
  withr::local_envvar(CUPLYR_ROLL_PATH = "cudf")
  expect_identical(roll_path_option(), "cudf")
  withr::local_options(cuplyr.roll_path = "scans")
  expect_identical(roll_path_option(), "scans")
  withr::local_options(cuplyr.roll_path = "Scans-f59")
  expect_warning(res <- roll_path_option(), "one of \"auto\", \"scans\", \"cudf\"", fixed = TRUE,
                 class = "cuplyr_warning_invalid_option")
  expect_identical(res, "auto")
  withr::local_options(cuplyr.roll_path = NULL)
  withr::local_envvar(CUPLYR_ROLL_PATH = "gpu-f59")
  expect_warning(res <- roll_path_option(), "gpu-f59", fixed = TRUE,
                 class = "cuplyr_warning_invalid_option")
  expect_identical(res, "auto")
  skip_if_no_gpu()
  withr::local_envvar(CUPLYR_ROLL_PATH = "gpu-f59-pipe")
  expect_warning(res <- collect(dplyr::mutate(tbl_gpu(data.frame(x = 1:5 + 0.5)), y = roll_mean(x, 2))),
                 "cuplyr.roll_path", class = "cuplyr_warning_invalid_option")
  expect_equal(res$y, c(NA, 2, 3, 4, 5))
})

test_that("forcing either path gives the reference values", {
  skip_if_no_gpu()
  set.seed(5920)
  df <- data.frame(g = sample(1:3, 600, TRUE), x = stats::rnorm(600))
  df$x[c(3, 50, 51)] <- NA
  pipe <- function(d) {
    dplyr::mutate(dplyr::group_by(d, g), a = roll_mean(x, 30), b = roll_sum(x, 30, na.rm = TRUE),
                  c = roll_min(x, 30, na.rm = TRUE), d = roll_max(x, 30), e = roll_sd(x, 30))
  }
  for (path in c("auto", "scans", "cudf")) {
    withr::local_options(cuplyr.roll_path = path)
    expect_same_as_dplyr(df, pipe)
  }
})

# --- several specs share scans, in every order -----------------------------------

test_that("B5: roll_sum() before roll_mean() at a scan width, every order, eager and lazy, grouped and ungrouped", {
  skip_if_no_gpu()
  set.seed(5918)
  df <- data.frame(g = sample(1:2, 1000, TRUE), x = stats::rnorm(1000))
  pipes <- list(
    function(d) dplyr::mutate(d, s = roll_sum(x, 200), m = roll_mean(x, 200)),
    function(d) dplyr::mutate(d, m = roll_mean(x, 200), s = roll_sum(x, 200),
                              m2 = roll_mean(x, 200, na.rm = TRUE)),
    function(d) dplyr::mutate(d, s = roll_sum(x, 200), s2 = roll_sum(x, 200), d = roll_sd(x, 200),
                              m = roll_mean(x, 200))
  )
  for (p in pipes) {
    expect_dplyr_both(df, p)
    expect_dplyr_both(df, function(d) p(dplyr::group_by(d, g)))
  }
})

test_that("B5: the same orders on the forced scan path at a narrow width", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.roll_path = "scans")
  set.seed(5918)
  df <- data.frame(g = sample(1:2, 300, TRUE), x = stats::rnorm(300))
  df$x[c(5, 77)] <- NA
  pipes <- list(
    function(d) dplyr::mutate(d, s = roll_sum(x, 5), m = roll_mean(x, 5)),
    function(d) dplyr::mutate(d, m = roll_mean(x, 5), s = roll_sum(x, 5), m2 = roll_mean(x, 5, na.rm = TRUE)),
    function(d) dplyr::mutate(d, s2 = roll_sum(x, 5, na.rm = TRUE), s = roll_sum(x, 5), m = roll_mean(x, 5),
                              d = roll_sd(x, 5, na.rm = TRUE), d2 = roll_sd(x, 5))
  )
  for (p in pipes) {
    expect_dplyr_both(df, p)
    expect_same_as_dplyr(df, function(d) p(dplyr::group_by(d, g)))
  }
  expect_same_as_dplyr(df, function(d) dplyr::filter(d, roll_sum(x, 5) > 0, roll_mean(x, 5) < 1))
})

# --- overflow --------------------------------------------------------------------

test_that("B6: roll_sd() follows R when the variance overflows (Inf), every row, eager and lazy", {
  skip_if_no_gpu()
  # base R's var() accumulates in long double and returns Inf once the variance
  # passes the double range: sd(c(3, 1e200)) is Inf
  df <- data.frame(x = c(1, 2, 3, 1e200, 5, 6, 7, 8, 9, -1e200, 1, 2))
  expect_roll_grid(df, c(2L, 3L, 4L), stats = c("mean", "sd", "sum"), na_rm = FALSE, tol = 1e-12)
  expect_roll_grid(df, 3L, stats = "sd", na_rm = TRUE, tol = 1e-12)
})

test_that("B6: roll_sd() of +-1e150 over a wide window is finite (s1^2 must not overflow)", {
  skip_if_no_gpu()
  x <- rep(c(1e150, -1e150), 15000)
  expect_rolls(data.frame(x = x), list(y = roll_spec("sd", 30000L)), tol = 1e-12)
  x[2] <- NA
  expect_rolls(data.frame(x = x), list(y = roll_spec("sd", 30000L, TRUE)), tol = 1e-12)
})

test_that("B6: a large spread that overflows only in squares is finite; small windows nearby stay exact", {
  skip_if_no_gpu()
  set.seed(5919)
  # +-1e152 at w = 1000: the squared spread summed over a window overflows a
  # double, the variance (1e304) does not
  x <- c(stats::rnorm(1500), rep(c(1e152, -1e152), 1000), stats::rnorm(1500, 1e6))
  x[c(10, 2000, 4200)] <- NA
  df <- data.frame(g = rep(1:2, length.out = length(x)), x = x)
  for (grouped in c(FALSE, TRUE)) {
    expect_roll_grid(df, c(3L, 1000L), stats = "sd", lazy = FALSE, grouped = grouped, tol = 1e-10)
  }
})

# B7: a window must not read a value from outside itself and discard it by
# multiplying it by 0 (0 * Inf is NaN), so every row is compared, and an expected
# 0 must be 0.
#
# Exempt are the means and sums of windows holding a value above 1e307 in
# magnitude, except for their NA: R adds in long double from left to right and
# corrects a mean in a second pass, so any other order differs there
# (mean(c(1e308, -1e308, 1)) is 0.5556 in R, 1/3 exactly).
huge_window <- function(x, w) {
  big <- !is.na(x) & abs(x) > 1e307
  vapply(seq_along(x), function(i) any(big[max(1L, i - w + 1L):i]), logical(1))
}

expect_rolls_exact <- function(df, specs, info, lazy, grouped = FALSE, exempt = TRUE) {
  got <- roll_gpu(df, specs, lazy, grouped)
  for (nm in names(specs)) {
    spec <- specs[[nm]]
    ref <- roll_spec_ref(df, spec, grouped)
    label <- paste(info, paste(names(specs), collapse = ","), nm)
    expect_identical(is.na(got[[nm]]) & !is.nan(got[[nm]]), is.na(ref) & !is.nan(ref),
                     info = paste(label, "(NA)"))
    keep <- !(exempt && spec$stat != "sd" & huge_window(df$x, spec$n))
    expect_roll_rows(got[[nm]][keep], ref[keep], label, tol = 1e-12, floor = 0)
  }
}

b7_cases <- list(
  list(x = c(2e154, 2e154, NA, 2e154, 2e154, 2e154), w = 2L, label = "NA neighbour"),
  list(x = c(2e154, 2e154, Inf, 2e154), w = 2L, label = "Inf neighbour"),
  list(x = 1e155 + c(1, 2, NaN, 4, 5, 6) * 1e150, w = 2L, label = "NaN neighbour"),
  list(x = replace(rep(2e154, 1000), 601, NA), w = 300L, label = "wide"),
  list(x = c(1, 1 + 1e-7, -1.7e308, 5), w = 2L, label = "huge neighbour", exempt = FALSE),
  list(x = c(-1.7e308, NA, 1.7e308, 1.7e308, NA, 1, 1 + 1e-7, -1.7e308, NA, 3, 3), w = 2L,
       label = "opposite huge values around NA"),
  list(x = c(1e308, -1e308, 1, 2, -1e308, 1e308, 5, 5), w = 2L, label = "range above DBL_MAX, w = 2"),
  list(x = c(1e308, -1e308, 1, 2, -1e308, 1e308, 5, 5, 5), w = 3L, label = "range above DBL_MAX, w = 3")
)

test_that("B7: sd, mean and sum next to huge values, NA, NaN and Inf, every row, both paths, eager and lazy", {
  skip_if_no_gpu()
  for (path in c("auto", "scans")) {
    withr::local_options(cuplyr.roll_path = path)
    for (case in b7_cases) {
      specs <- list(s = roll_spec("sd", case$w), m = roll_spec("mean", case$w), t = roll_spec("sum", case$w),
                    s2 = roll_spec("sd", case$w, TRUE), m2 = roll_spec("mean", case$w, TRUE))
      df <- data.frame(x = case$x)
      exempt <- !isFALSE(case$exempt)
      for (lazy in c(FALSE, TRUE)) {
        info <- sprintf("%s path=%s lazy=%s", case$label, path, lazy)
        # all at one width (mean and sum then share roll_sd()'s scans), and each alone
        expect_rolls_exact(df, specs, info, lazy, exempt = exempt)
        for (nm in c("s", "m", "t")) {
          expect_rolls_exact(df, specs[nm], info, lazy, exempt = exempt)
        }
      }
    }
  }
})

test_that("B7: the next group's first row (NA, huge) never leaks into the last window of a group", {
  skip_if_no_gpu()
  dfs <- list(
    data.frame(g = c(1L, 1L, 2L, 2L), x = c(2e154, 2e154, NA, 2e154)),
    data.frame(g = c(1L, 1L, 2L, 2L, 2L), x = c(1, 1 + 1e-7, -1.7e308, 5, 5)),
    data.frame(g = rep(1:3, c(4L, 3L, 4L)),
               x = c(3, 3, 3 + 1e-9, 3, 1.7e308, 1.7e308, NA, -1.7e308, 7, 7, 7))
  )
  specs <- list(s = roll_spec("sd", 2L), m = roll_spec("mean", 2L), s2 = roll_spec("sd", 2L, TRUE))
  for (path in c("auto", "scans")) {
    withr::local_options(cuplyr.roll_path = path)
    for (k in seq_along(dfs)) {
      for (lazy in c(FALSE, TRUE)) {
        # windows never cross groups, so huge_window() exempts a superset here
        expect_rolls_exact(dfs[[k]], specs, sprintf("df %d path=%s lazy=%s", k, path, lazy),
                           lazy, grouped = TRUE)
      }
    }
  }
})

test_that("B7: roll_mean() beside +-1e308 is the same with and without roll_sd() at its width", {
  skip_if_no_gpu()
  df <- data.frame(x = c(rep(1, 99), 1e308, -1e308, rep(1, 99)))
  specs <- list(m = roll_spec("mean", 100L), s = roll_spec("sd", 100L))
  ref <- roll_ref(df$x, 100L, "mean")
  # Rows whose window holds both 1e308 and -1e308: whether the ones beside them
  # survive depends on the order of summation, so the mean is only within 1 of R's
  both <- seq_along(ref) %in% 101:199
  for (cols in list("m", c("m", "s"))) {
    for (lazy in c(FALSE, TRUE)) {
      got <- roll_gpu(df, specs[cols], lazy)
      info <- sprintf("%s lazy=%s", paste(cols, collapse = ","), lazy)
      expect_roll_rows(got$m[!both], ref[!both], info, tol = 1e-12, floor = 0)
      expect_equal(got$m[100], 1e306, tolerance = 1e-15, info = info)
      expect_true(all(is.finite(got$m[both])), info = info)
      expect_lte(max(abs(got$m[both] - ref[both])), 1, label = info)
      if ("s" %in% cols) {
        expect_roll_rows(got$s, roll_ref(df$x, 100L, "sd"), paste(info, "sd"), tol = 1e-12, floor = 0)
      }
    }
  }
})
