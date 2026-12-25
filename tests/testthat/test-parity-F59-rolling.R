# roll_sum()/roll_mean()/roll_sd()/roll_min()/roll_max() against base R over each
# window (roll_ref(), helper-rolling.R), against data.table's froll*() for
# accuracy, and the cost of a wide window against a narrow one.
# test-F59-rolling-internals.R covers the scan path and the overflow cases.

# =============================================================================
# Semantics against the reference
# =============================================================================

test_that("F59: roll_*() match the R reference on edge values, ungrouped, eager and lazy", {
  skip_if_no_gpu()
  df <- roll_edge_df()
  nx <- nrow(df)
  expect_roll_grid(df, c(1L, 2L, 3L, 5L, nx - 1L, nx, nx + 1L))
})

test_that("F59: roll_*() match the R reference with interleaved groups, NA keys, short and all-NA groups", {
  skip_if_no_gpu()
  expect_roll_grid(roll_grouped_df(), c(1L, 2L, 3L, 7L, 25L), grouped = TRUE)
})

test_that("F59: several roll specs in one mutate (shared column, mixed widths and na.rm, .by)", {
  skip_if_no_gpu()
  df <- roll_mixed_df()
  expect_dplyr_both(df, roll_mixed)
  expect_dplyr_both(df, function(d) {
    dplyr::mutate(d, a = roll_sd(x, 4), b = roll_sum(z, 50), c = roll_mean(x, 2, na.rm = TRUE))
  })
})

test_that("F59: roll_*() inside filter() take the same path", {
  skip_if_no_gpu()
  set.seed(5903)
  df <- data.frame(g = sample(1:3, 200, TRUE), x = rnorm(200))
  df$x[c(5, 50, 51)] <- NA
  expect_dplyr_both(df, function(d) dplyr::filter(d, roll_sd(x, 3) > 0.5, roll_sum(x, 4, na.rm = TRUE) < 2))
  expect_dplyr_both(df, function(d) dplyr::filter(dplyr::group_by(d, g), roll_mean(x, 5, na.rm = TRUE) > 0))
})

test_that("F59: 0-row input and windows wider than the table/group", {
  skip_if_no_gpu()
  df0 <- data.frame(g = integer(0), x = numeric(0))
  expect_roll_grid(df0, 3L)
  expect_roll_grid(df0, 3L, grouped = TRUE)
  df <- data.frame(g = c(1L, 1L, 2L, 2L, 2L), x = c(1, 2, 3, 4, 5))
  expect_roll_grid(df, 4L, na_rm = TRUE, lazy = FALSE, grouped = TRUE)
})

test_that("F59: input/output types are unchanged (integer, logical, Date, POSIXct)", {
  skip_if_no_gpu()
  set.seed(5904)
  roll_one <- function(x, stat, n, na_rm) {
    roll_gpu(data.frame(x = x), list(y = roll_spec(stat, n, na_rm)), lazy = FALSE)$y
  }
  # Integer sums must be exact, including values near the INT32 limits.
  xi <- sample(c(-2147483647L, 2147483647L, -5L, 0L, 7L, NA), 20000, TRUE)
  for (w in c(3L, 1000L)) {
    for (na_rm in c(FALSE, TRUE)) {
      info <- sprintf("w=%d na.rm=%s", w, na_rm)
      expect_identical(roll_one(xi, "sum", w, na_rm), roll_ref(xi, w, "sum", na_rm), info = info)
      expect_roll_equal(roll_one(xi, "mean", w, na_rm), roll_ref(xi, w, "mean", na_rm), info)
    }
  }
  small <- c(3L, 1L, NA, 4L, 2L)
  expect_identical(roll_one(small, "min", 2L, TRUE), c(NA, 1L, 1L, 4L, 2L))
  expect_identical(roll_one(small, "max", 2L, FALSE), c(NA, 3L, NA, NA, 4L))

  xl <- c(TRUE, FALSE, NA, TRUE, TRUE, FALSE, TRUE)
  for (na_rm in c(FALSE, TRUE)) {
    expect_identical(roll_one(xl, "sum", 3L, na_rm), roll_ref(xl, 3L, "sum", na_rm))
    expect_roll_equal(roll_one(xl, "mean", 2L, na_rm), roll_ref(xl, 2L, "mean", na_rm), "lgl mean")
    expect_roll_equal(roll_one(xl, "sd", 3L, na_rm), roll_ref(xl, 3L, "sd", na_rm), "lgl sd")
  }

  d <- data.frame(
    d = as.Date("2020-01-01") + c(3, 1, NA, 5),
    t = as.POSIXct("2020-01-01", tz = "UTC") + c(3, 1, NA, 5)
  )
  got <- tbl_gpu(d) |>
    dplyr::mutate(a = roll_max(d, 2), b = roll_min(t, 2, na.rm = TRUE)) |>
    collect()
  expect_identical(got$a, as.Date(c(NA, "2020-01-04", NA, NA)))
  expect_equal(got$b, as.POSIXct("2020-01-01", tz = "UTC") + c(NA, 1, 1, 5))
})

# =============================================================================
# Accuracy: all.equal(tolerance = 1e-8)
# =============================================================================

test_that("F59: benchmark data matches data.table's default froll*() at w = 11/101/1001", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  set.seed(12345)
  x <- rnorm(1e6) # bench/rolling-lib.R rw_data(1e6)
  gt <- tbl_gpu(data.frame(x = x))
  for (w in c(11L, 101L, 1001L)) {
    got <- gt |>
      dplyr::mutate(m = roll_mean(x, w), s = roll_sum(x, w), d = roll_sd(x, w),
                    lo = roll_min(x, w), hi = roll_max(x, w)) |>
      collect()
    expect_roll_equal(got$m, data.table::frollmean(x, w), sprintf("bench mean w=%d", w))
    expect_roll_equal(got$s, data.table::frollsum(x, w), sprintf("bench sum w=%d", w))
    expect_roll_equal(got$d, data.table::frollsd(x, w), sprintf("bench sd w=%d", w))
    expect_identical(got$lo, data.table::frollmin(x, w), info = sprintf("bench min w=%d", w))
    expect_identical(got$hi, data.table::frollmax(x, w), info = sprintf("bench max w=%d", w))
  }
})

# data.table's algo = "exact" with cuplyr's NA rule: under na.rm = TRUE a
# window with no non-missing value (sd: fewer than 2) is NA, where data.table
# gives 0/NaN.
f59_dt_exact <- function(x, w, stat, na_rm) {
  fn <- switch(stat, mean = data.table::frollmean, sum = data.table::frollsum,
               sd = data.table::frollsd)
  out <- fn(x, w, algo = "exact", na.rm = na_rm)
  if (na_rm) {
    cnt <- data.table::frollsum(as.double(!is.na(x)), w)
    out[!is.na(cnt) & cnt < (if (stat == "sd") 2 else 1)] <- NA_real_
  }
  out
}

# roll_mean(), roll_sum() and roll_sd() at one width, in columns of those names.
f59_specs <- function(w, na_rm = FALSE) {
  stats <- c("mean", "sum", "sd")
  setNames(lapply(stats, roll_spec, n = w, na_rm = na_rm), stats)
}

f59_adversarial <- function() {
  set.seed(5905)
  n <- 1e6
  offset_na <- 1e9 + rnorm(n)
  offset_na[sample.int(n, n * 0.02)] <- NA
  list(
    offset = 1e9 + rnorm(n),
    walk = cumsum(rnorm(n)) + 100,
    trend = seq_len(n) * 1e3 + rnorm(n),
    mixedmag = rnorm(n) * 10^sample(-3:6, n, TRUE),
    offset_na = offset_na
  )
}

test_that("F59: adversarial data (large offsets, drift, mixed magnitudes, NAs) matches data.table exact", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  data <- f59_adversarial()
  for (nm in names(data)) {
    for (w in c(2L, 11L, 1001L)) {
      x <- data[[nm]]
      if (w > 100L) x <- x[seq_len(5e5)] # keeps the O(n * w) exact reference affordable
      for (na_rm in if (nm == "offset_na") c(FALSE, TRUE) else FALSE) {
        got <- roll_gpu(data.frame(x = x), f59_specs(w, na_rm))
        for (stat in c("mean", "sum", "sd")) {
          expect_roll_equal(got[[stat]], f59_dt_exact(x, w, stat, na_rm),
                            sprintf("%s roll_%s w=%d na.rm=%s", nm, stat, w, na_rm))
        }
      }
    }
  }
})

test_that("F59: a long (1e7) random walk and 1e9 offset stay accurate at small widths", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  set.seed(5906)
  n <- 1e7
  for (nm in c("walk", "offset")) {
    x <- if (nm == "walk") cumsum(rnorm(n)) + 100 else 1e9 + rnorm(n)
    specs <- list(
      m2 = roll_spec("mean", 2L), d2 = roll_spec("sd", 2L), m = roll_spec("mean", 11L),
      s = roll_spec("sum", 11L), d = roll_spec("sd", 11L)
    )
    got <- roll_gpu(data.frame(x = x), specs)
    for (col in names(specs)) {
      spec <- specs[[col]]
      expect_roll_equal(got[[col]], f59_dt_exact(x, spec$n, spec$stat, FALSE),
                        sprintf("%s 1e7 %s w=%d", nm, spec$stat, spec$n))
    }
    rm(x, got)
    gc()
  }
})

test_that("F59: grouped adversarial data (groups at very different levels) matches data.table exact per group", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  set.seed(5907)
  n <- 1e6
  g <- sample.int(50, n, TRUE)
  level <- sample(c(1e9, -5e8, 1e3, 0, 7e5), 50, TRUE)
  x <- level[g] + rnorm(n) * sample(c(1, 1e-3, 1e3), 50, TRUE)[g]
  x[sample.int(n, 5000)] <- NA
  df <- data.frame(g = g, x = x)
  for (lazy in c(FALSE, TRUE)) {
    for (w in c(11L, 1001L)) {
      for (na_rm in c(FALSE, TRUE)) {
        got <- roll_gpu(df, f59_specs(w, na_rm), lazy, grouped = TRUE)
        for (stat in c("mean", "sum", "sd")) {
          ref <- roll_by_group(x, g, function(values) f59_dt_exact(values, w, stat, na_rm))
          expect_roll_equal(got[[stat]], ref,
                            sprintf("grouped roll_%s w=%d na.rm=%s lazy=%s", stat, w, na_rm, lazy))
        }
      }
    }
  }
})

test_that("F59: constant runs give sd 0 (never NaN or negative) and exact means", {
  skip_if_no_gpu()
  df <- data.frame(x = c(rep(1e9 + 0.1, 3000), rep(0.3, 3000), rep(-7.77e5, 3000)))
  for (w in c(2L, 11L, 1001L)) {
    got <- roll_gpu(df, f59_specs(w))
    expect_true(all(got$sd >= 0, na.rm = TRUE), info = paste("w =", w))
    expect_roll_equal(got$sd, roll_ref(df$x, w, "sd"), paste("constant sd w =", w))
    expect_roll_equal(got$mean, roll_ref(df$x, w, "mean"), paste("constant mean w =", w))
  }
})

# A mean relative difference can hide a few bad rows in a long vector, so every
# row is compared, relative to the sum of |x| over its own window.
test_that("F59: every row of roll_sum/roll_mean is accurate relative to its own window (mixed magnitudes, NA)", {
  skip_if_no_gpu()
  set.seed(5912)
  n <- 20000L
  x <- ifelse(stats::runif(n) < 0.5, stats::rnorm(n), 1e9 + stats::rnorm(n))
  x[sample.int(n, n / 10)] <- NA
  df <- data.frame(g = rep(1:4, each = n / 4)[sample.int(n)], x = x)
  for (grouped in c(FALSE, TRUE)) {
    g <- if (grouped) df$g
    for (w in c(3L, 11L, 300L, 2500L)) {
      for (na_rm in c(FALSE, TRUE)) {
        got <- roll_gpu(df, f59_specs(w, na_rm)[c("mean", "sum")], grouped = grouped)
        for (stat in c("mean", "sum")) {
          expect_roll_rows(got[[stat]], roll_ref(x, w, stat, na_rm, g),
                           sprintf("%s grouped=%s w=%d na.rm=%s", stat, grouped, w, na_rm),
                           tol = 1e-10, floor = 0, scale = roll_ref(abs(x), w, stat, na_rm, g))
        }
      }
    }
  }
})

# Narrow windows may run on cudf's kernel. The widths below are above every
# crossover, so these run on the width-independent path. The specials sit in a
# few short stretches, so most wide windows stay valid.
f59_wide_x <- function(specials = TRUE) {
  set.seed(5913)
  x <- round(stats::rnorm(4000, 10, 3), 3)
  if (specials) {
    x[c(1500, 1503)] <- NA
    x[1510] <- NaN
    x[c(2400, 2401)] <- Inf
    x[2405] <- -Inf
    x[3300] <- Inf
    x[3301:3310] <- NA
  }
  x
}

test_that("F59: wide windows (above any crossover) match the R reference, with specials, grouped and ungrouped", {
  skip_if_no_gpu()
  x <- f59_wide_x()
  df <- data.frame(g = rep(c(1L, 2L, NA), length.out = length(x)), x = x)
  for (lazy in c(FALSE, TRUE)) {
    for (w in c(300L, 1001L)) {
      for (na_rm in c(FALSE, TRUE)) {
        specs <- setNames(lapply(roll_stats, roll_spec, n = w, na_rm = na_rm), roll_stats)
        expect_rolls(df, specs, "wide", lazy, grouped = FALSE, tol = 1e-8)
        expect_rolls(df, specs, "wide", lazy, grouped = TRUE, tol = 1e-8)
      }
    }
  }
})

test_that("F59: several specs over one column at a wide width, in every order (review round 2, B5)", {
  skip_if_no_gpu()
  set.seed(5914)
  specs <- list(
    s = roll_spec("sum", 400L), m = roll_spec("mean", 400L), d = roll_spec("sd", 400L),
    s2 = roll_spec("sum", 400L, TRUE), m2 = roll_spec("mean", 400L, TRUE), d2 = roll_spec("sd", 400L, TRUE)
  )
  orders <- list(c("s", "m"), c("m", "s"), c("s", "m", "m2"), c("m", "s", "m2", "s2"),
                 c("s2", "s", "m", "m2"), c("s", "d", "m"), c("d", "s", "s2", "m"),
                 c("d2", "m2", "d", "s", "s2", "m"))
  for (specials in c(FALSE, TRUE)) {
    x <- f59_wide_x(specials)
    df <- data.frame(g = sample(1:2, length(x), TRUE), x = x)
    for (ord in orders) {
      info <- sprintf("order %s, specials=%s:", paste(ord, collapse = ","), specials)
      for (lazy in c(FALSE, TRUE)) {
        expect_rolls(df, specs[ord], info, lazy, grouped = FALSE)
        expect_rolls(df, specs[ord], info, lazy, grouped = TRUE)
      }
    }
  }
})

# =============================================================================
# Width scaling: cost independent of the window width
# =============================================================================

# Bounds are in units of a cumsum(x) timed in the same run (`tc`), so they follow
# the machine. cudf's own kernel at w = 11 costs 0.9-1.8 tc (sd 1.8-3.2 tc) and
# grows linearly with w (mean 64 tc, sd 765 tc at w = 4001). roll_sd(na.rm =
# TRUE) of a column with NAs has a wider bound: each window part needs its own
# reference and counts.
test_that("F59: narrow windows are no slower than dev, and wide windows cost about the same (ungrouped 1e7, grouped 2e6)", {
  skip_timing_under_check()
  skip_if_no_gpu()
  set.seed(5908)
  cells <- list(
    list(label = "ungrouped 1e7", n = 1e7, groups = NULL),
    list(label = "grouped 2e6/100", n = 2e6, groups = 100L),
    list(label = "ungrouped 1e7, 1% NA", n = 1e7, groups = NULL, na = 0.01)
  )
  ws <- c(11L, 101L, 1001L, 4001L)
  for (cell in cells) {
    df <- data.frame(g = sample.int(if (is.null(cell$groups)) 1L else cell$groups, cell$n, TRUE),
                     x = rnorm(cell$n))
    if (!is.null(cell$na)) df$x[sample.int(cell$n, cell$n * cell$na)] <- NA
    src <- tbl_gpu(df)
    if (!is.null(cell$groups)) src <- dplyr::group_by(src, g)
    rm(df)
    gc()
    for (stat in c("mean", "sum", "min", "max", "sd")) {
      for (na_rm in c(FALSE, TRUE)) {
        sd_cap <- if (!is.null(cell$na) && na_rm) 6.5 else 5
        # The bound of each width, in seconds, given the cumsum time `tc`.
        limit <- function(tc) {
          vapply(ws, function(w) {
            lim <- Inf
            if (w == 11L && stat != "sd") lim <- min(lim, (if (na_rm) 2.5 else 1.6) * tc + 0.0003)
            if (stat %in% c("mean", "sum")) lim <- min(lim, 3.5 * tc + 0.0005)
            if (stat == "sd") lim <- min(lim, sd_cap * tc + 0.0005)
            lim
          }, numeric(1))
        }
        fns <- c(
          list(cumsum = function() dplyr::compute(dplyr::mutate(src, r = cumsum(x)))),
          lapply(ws, function(w) {
            call <- roll_call(roll_spec(stat, w, na_rm))
            function() dplyr::compute(dplyr::mutate(src, r = !!call))
          })
        )
        names(fns)[-1] <- paste0("w", ws)
        # The cumsum is timed in interleaved rounds with the roll calls it
        # bounds, so drift in the machine's speed moves both. A near miss is
        # measured again; a real excess reads the same every time.
        runs <- timing_retry(
          function() {
            timing_medians(fns, samples = 5L, target = 0.01, warmup = 1L,
                           label = sprintf("F59 %s %s na.rm=%s", cell$label, stat, na_rm))
          },
          ok = function(t) all(t[-1] <= limit(t[["cumsum"]])),
          retry_if = function(t) all(t[-1] <= 1.5 * limit(t[["cumsum"]]))
        )
        t <- runs[[length(runs)]]
        tc <- t[["cumsum"]]
        lim <- limit(tc)
        for (k in seq_along(ws)) {
          if (is.finite(lim[[k]])) {
            lbl <- sprintf("%s roll_%s(w=%d, na.rm=%s): %.2f ms = %.2f x cumsum (%.2f ms); roll/cumsum over attempts: %s",
                           cell$label, stat, ws[[k]], na_rm, 1000 * t[[k + 1L]], t[[k + 1L]] / tc, 1000 * tc,
                           paste(sprintf("%.2f", vapply(runs, function(r) r[[k + 1L]] / r[["cumsum"]], numeric(1))),
                                 collapse = " / "))
            expect_lte(t[[k + 1L]], lim[[k]], label = lbl)
          }
        }
      }
    }
    rm(src)
    gc()
  }
})
