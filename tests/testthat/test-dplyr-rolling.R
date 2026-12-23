# roll_mean()/roll_sum()/roll_min()/roll_max()/roll_sd() (native) and
# roll_median() (CPU: cudf has no rolling median), and data.table's froll*() names
# as aliases of them.
#
# The reference is data.table::froll*() called on the plain vector, not
# expect_same_as_dplyr(): dplyr has no rolling functions, so an oracle pipeline
# would only call cuplyr's own R/roll.R again.

rolling_fns <- c("mean", "sum", "min", "max", "sd", "median")

froll_fn_for <- function(fn) get(paste0("froll", fn), envir = asNamespace("data.table"))

make_rolling_fixture <- function(n = 10000L, seed = 20260729, na_frac = 0.02) {
  set.seed(seed)
  x <- stats::rnorm(n)
  x[sample.int(n, floor(n * na_frac))] <- NA_real_
  data.frame(x = x)
}

# mutate(y = <call>) of a GPU table, as a vector
rolled <- function(tbl, call) {
  tbl |> dplyr::mutate(y = !!call) |> dplyr::ungroup() |> collect() |> dplyr::pull(y)
}

# roll_<fn>(x, w, na.rm) of each function of `fns`, against froll<fn>()
expect_rolls_like_froll <- function(df, w, na_rm = FALSE, fns = rolling_fns, lazy = FALSE,
                                    tolerance = 1e-6) {
  gpu_df <- tbl_gpu(df, lazy = lazy)
  for (fn in fns) {
    expect_equal(
      rolled(gpu_df, rlang::call2(paste0("roll_", fn), quote(x), w, na.rm = na_rm)),
      froll_fn_for(fn)(df$x, w, align = "right", na.rm = na_rm),
      tolerance = tolerance,
      info = sprintf("roll_%s(x, %d, na.rm = %s), lazy = %s", fn, w, na_rm, lazy)
    )
  }
}

for (lazy in c(FALSE, TRUE)) {
  test_that(paste("roll_*() native results match data.table::froll*() oracle, ungrouped,",
                  if (lazy) "lazy" else "eager"), {
    skip_if_no_gpu()
    skip_if_not_installed("data.table")
    df <- make_rolling_fixture()
    for (w in c(3L, 11L, 101L)) {
      for (na_rm in c(FALSE, TRUE)) expect_rolls_like_froll(df, w, na_rm, lazy = lazy)
    }
  })
}

test_that("roll_*() native results match grouped data.table::froll*() oracle, eager+lazy", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  set.seed(1)
  n <- 3000L
  df <- data.frame(g = sample(c("a", "b", "c"), n, replace = TRUE), x = stats::rnorm(n))
  df$x[sample.int(n, 60)] <- NA_real_

  # per group, back in the original row order
  grouped_froll <- function(froll, na_rm) {
    out <- rep(NA_real_, n)
    for (idx in split(seq_len(n), df$g)) {
      out[idx] <- froll(df$x[idx], 5L, align = "right", na.rm = na_rm)
    }
    out
  }
  for (fn in rolling_fns) {
    for (na_rm in c(FALSE, TRUE)) {
      expected <- grouped_froll(froll_fn_for(fn), na_rm)
      call <- rlang::call2(paste0("roll_", fn), quote(x), 5L, na.rm = na_rm)
      for (lazy in c(FALSE, TRUE)) {
        expect_equal(
          rolled(dplyr::group_by(tbl_gpu(df, lazy = lazy), g), call), expected,
          tolerance = 1e-6,
          info = sprintf("grouped roll_%s(na.rm = %s), lazy = %s", fn, na_rm, lazy)
        )
      }
    }
  }
})

test_that("data.table::froll*() alias matches roll_*() and the data.table oracle", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  df <- make_rolling_fixture(n = 2000L)
  gpu_df <- tbl_gpu(df, lazy = FALSE)
  for (fn in rolling_fns) {
    expect_equal(
      rolled(gpu_df, rlang::call2(paste0("froll", fn), quote(x), 7L, .ns = "data.table")),
      froll_fn_for(fn)(df$x, 7L, align = "right", na.rm = FALSE),
      tolerance = 1e-6, info = fn
    )
  }
  w <- 7L
  expect_equal(
    rolled(gpu_df, rlang::quo(data.table::frollmean(x, w, na.rm = TRUE))),
    data.table::frollmean(df$x, w, align = "right", na.rm = TRUE),
    tolerance = 1e-6, info = "na.rm = TRUE"
  )
})

# =============================================================================
# Edge cases
# =============================================================================

test_that("roll_mean() handles a 0-row input", {
  skip_if_no_gpu()
  got <- tbl_gpu(data.frame(x = numeric(0)), lazy = FALSE) |>
    dplyr::mutate(y = roll_mean(x, 3)) |>
    collect()
  expect_equal(nrow(got), 0L)
  expect_true("y" %in% names(got))
})

test_that("roll_*() window wider than the table (all NA) and of width 1 (identity) match data.table", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  expect_rolls_like_froll(data.frame(x = c(1, 2, 3, 4, 5)), 100L)
  expect_rolls_like_froll(data.frame(x = c(1, 2, NA, 4, 5)), 1L)
})

test_that("roll_mean() with a non-constant/invalid window width is rejected", {
  skip_if_no_gpu()
  g <- tbl_gpu(data.frame(x = c(1, 2, 3, 4, 5), w = c(1, 2, 3, 4, 5)), lazy = FALSE)
  expect_error(g |> dplyr::mutate(y = roll_mean(x, w)) |> collect())  # column, not constant
  expect_error(g |> dplyr::mutate(y = roll_mean(x, 0)) |> collect())  # non-positive
  expect_error(g |> dplyr::mutate(y = roll_mean(x, -1)) |> collect())  # negative
  expect_error(g |> dplyr::mutate(y = roll_mean(x, 1.5)) |> collect())  # non-integer
})

# =============================================================================
# CPU fallback: roll_median(), and froll*() arguments other than the defaults
# =============================================================================

test_that("roll_median() falls back to CPU and still matches the data.table oracle", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  df <- make_rolling_fixture(n = 2000L)
  for (w in c(3L, 11L, 101L)) {
    for (na_rm in c(FALSE, TRUE)) {
      expect_rolls_like_froll(df, w, na_rm, fns = "median", tolerance = 1e-8)
    }
  }
})

test_that("only roll_median() gives a fallback notice", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  g <- tbl_gpu(data.frame(x = c(1, 2, 3, 4, 5, 6, 7, 8)), lazy = FALSE)
  for (fn in setdiff(rolling_fns, "median")) {
    expect_no_warning(rolled(g, rlang::call2(paste0("roll_", fn), quote(x), 3)))
  }
  expect_warning(rolled(g, quote(roll_median(x, 3))))
})

test_that("data.table::froll*() with a non-default argument falls back and works end-to-end", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  df <- data.frame(x = c(1, 2, 3, 4, 5))
  for (args in list(list(align = "left"), list(align = "center"), list(fill = 0),
                    list(give.names = TRUE))) {
    expect_dplyr_fallback(df, function(d) {
      dplyr::mutate(d, y = data.table::frollmean(x, 3, !!!args))
    })
  }
})

# a scalar n= with adaptive = TRUE is an error of data.table's own
test_that("data.table::froll*(adaptive = TRUE) with a scalar n= still errors (data.table's own error, via fallback)", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  withr::local_options(cuplyr.fallback = "warn")
  g <- tbl_gpu(data.frame(x = c(1, 2, 3, 4, 5)), lazy = FALSE)
  expect_warning(
    expect_error(
      g |> dplyr::mutate(y = data.table::frollmean(x, 3, adaptive = TRUE)) |> collect(),
      "length of integer vector"
    ),
    "fell back to CPU evaluation"
  )
})

test_that("roll_mean() works inside filter() (shared window machinery)", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  df <- make_rolling_fixture(n = 500L)
  expected_roll <- data.table::frollmean(df$x, 5L, align = "right", na.rm = FALSE)

  got <- tbl_gpu(df, lazy = FALSE) |>
    dplyr::mutate(rn = dplyr::row_number()) |>
    dplyr::filter(roll_mean(x, 5) > 0) |>
    collect() |>
    dplyr::pull(rn)

  expect_equal(got, which(!is.na(expected_roll) & expected_roll > 0))
})
