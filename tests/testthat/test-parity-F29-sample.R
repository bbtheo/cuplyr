# sample_n()/sample_frac() run natively and draw as dplyr does: one sample.int()
# per group, in group order, on the CPU, then a gather on the GPU. From one seed
# the rows AND the RNG state left behind equal dplyr's. `weight =` and a size
# that needs the data mask stay on the CPU.

f29s_df <- function() {
  tibble::tibble(
    g = c(2, 1, 2, 1, 3, 2, 1, 2, 3, 3, 1, 2, NA, NA),
    s = c("b", "a", "b", "a", "c", "b", "a", "b", "c", "c", "a", "b", "d", "d"),
    x = 1:14,
    y = c(0.5, 1, 2, 0, 3, 1, 1, 4, 0.25, 2, 1, 1, 3, 1)
  )
}

f29s_fdf <- function() {
  df <- f29s_df()
  df$f <- factor(df$s, levels = c("a", "b", "c", "d", "e"))
  df
}

test_that("F29 B: ungrouped sample_n()/sample_frac() are native and match dplyr's RNG stream", {
  skip_if_no_gpu()
  k <- 4
  pipes <- list(
    n3 = function(d) sample_n(d, 3),
    n_all = function(d) sample_n(d, 14),
    n0 = function(d) sample_n(d, 0),
    n_replace = function(d) sample_n(d, 20, replace = TRUE),
    n_frac_size = function(d) sample_n(d, 2.7),
    n_int = function(d) sample_n(d, 5L),
    n_var = function(d) sample_n(d, k),
    frac_default = function(d) sample_frac(d),
    frac_half = function(d) sample_frac(d, 0.5),
    frac_quarter = function(d) sample_frac(d, 0.25),
    frac_zero = function(d) sample_frac(d, 0),
    frac_replace = function(d) sample_frac(d, 1.5, replace = TRUE),
    null_weight = function(d) sample_n(d, 3, weight = NULL)
  )
  for (pipe in pipes) expect_same_draws(f29s_df(), pipe)
})

test_that("F29 B: grouped sample_n()/sample_frac() are native and match dplyr's RNG stream", {
  skip_if_no_gpu()
  pipes <- list(
    n2 = function(d) d |> group_by(g) |> sample_n(2),
    n_min = function(d) d |> group_by(g) |> sample_n(2L),
    n0 = function(d) d |> group_by(g) |> sample_n(0),
    n_replace = function(d) d |> group_by(g) |> sample_n(6, replace = TRUE),
    frac = function(d) d |> group_by(g) |> sample_frac(0.5),
    frac_all = function(d) d |> group_by(g) |> sample_frac(),
    frac_replace = function(d) d |> group_by(g) |> sample_frac(2, replace = TRUE),
    string_key = function(d) d |> group_by(s) |> sample_n(2),
    two_keys = function(d) d |> group_by(s, g) |> sample_frac(0.5),
    prior_ops = function(d) d |> filter(x > 1L) |> group_by(g) |> sample_n(1),
    mutate_first = function(d) d |> mutate(z = x * 2) |> group_by(s) |> sample_frac(0.6),
    zero_rows = function(d) d |> filter(x > 100L) |> sample_n(0),
    zero_rows_frac = function(d) d |> filter(x > 100L) |> group_by(g) |> sample_frac(0.5)
  )
  for (pipe in pipes) expect_same_draws(f29s_df(), pipe)
})

test_that("F29 B: .drop = FALSE groups (empty levels) keep their structure", {
  skip_if_no_gpu()
  by_f <- function(d) group_by(d, f, .drop = FALSE)
  expect_same_draws(f29s_fdf(), function(d) by_f(d) |> sample_n(0))
  expect_same_draws(f29s_fdf(), function(d) by_f(d) |> sample_frac(0.5))
  expect_same_draws(f29s_fdf(), function(d) by_f(d) |> sample_frac(1.5, replace = TRUE))
})

test_that("F29 B: the deprecated .env argument still informs, natively", {
  skip_if_no_gpu()
  capture <- function(expr) {
    msgs <- character()
    withCallingHandlers(expr, message = function(m) {
      msgs <<- c(msgs, conditionMessage(m))
      invokeRestart("muffleMessage")
    })
    msgs
  }
  df <- f29s_df()
  e <- environment()
  want_n <- capture(sample_n(tibble::as_tibble(df), 2, .env = e))
  want_f <- capture(sample_frac(tibble::as_tibble(df), 0.5, .env = e))
  expect_length(want_n, 1L)
  expect_length(want_f, 1L)
  withr::local_options(cuplyr.fallback = "error")
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(capture(sample_n(tbl_gpu(df, lazy = lazy), 2, .env = e)), want_n)
    expect_identical(capture(sample_frac(tbl_gpu(df, lazy = lazy), 0.5, .env = e)), want_f)
  }
})

test_that("F29 B: weight and data-mask sizes stay on the CPU and match dplyr", {
  skip_if_no_gpu()
  w <- NULL
  pipes <- list(
    weight = function(d) sample_n(d, 3, weight = y),
    weight_frac = function(d) sample_frac(d, 0.5, weight = y),
    weight_grouped = function(d) d |> group_by(s) |> sample_n(1, weight = y),
    weight_null_var = function(d) sample_n(d, 3, weight = w),
    size_n = function(d) d |> group_by(g) |> sample_n(n() - 1L),
    size_n_ungrouped = function(d) sample_n(d, n()),
    size_col = function(d) d |> group_by(g) |> sample_n(min(x) %% 2 + 1),
    # the size expression draws random numbers itself: dplyr evaluates it
    # once per group, between that group's draws
    size_rng = function(d) d |> group_by(g) |> sample_n(sample(1:2, 1))
  )
  for (pipe in pipes) expect_same_draws(f29s_df(), pipe, native = FALSE)
})

test_that("F29 B: sample_n()/sample_frac() errors match dplyr", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) sample_n(d, 15),
    function(d) d |> group_by(g) |> sample_n(3),
    function(d) sample_n(d, -1),
    function(d) sample_n(d, NA),
    function(d) sample_n(d, NA, replace = TRUE),
    function(d) sample_frac(d, 2),
    function(d) d |> group_by(g) |> sample_frac(1.1),
    function(d) sample_n(d, 2, weight = x - 10L),
    function(d) d |> filter(x > 100L) |> sample_n(1),
    function(d) d |> group_by(f, .drop = FALSE) |> sample_n(1),
    function(d) d |> group_by(f, .drop = FALSE) |> sample_n(1, replace = TRUE)
  )
  for (pipe in pipes) expect_same_error_as_dplyr(f29s_fdf(), pipe)
})

test_that("F29 B: empty groups kept by filter() (.drop = FALSE, .preserve) are sampled like dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2, 2, 2), x = c(1, 2, 3, 4, 5))
  kept <- function(d) d |> group_by(g, .drop = FALSE) |> filter(x > 2)
  preserved <- function(d) d |> group_by(g) |> filter(x > 2, .preserve = TRUE)
  expect_same_error_as_dplyr(df, function(d) kept(d) |> sample_n(1))
  expect_same_error_as_dplyr(df, function(d) preserved(d) |> sample_n(1))

  pipes <- list(
    function(d) kept(d) |> sample_frac(0.5),
    function(d) kept(d) |> sample_n(0),
    function(d) preserved(d) |> sample_frac(1),
    function(d) kept(d) |> sample_frac(0.5) |> summarise(k = dplyr::n()),
    function(d) kept(d) |> dplyr::slice_sample(n = 1)
  )
  for (pipe in pipes) expect_same_draws(df, pipe, native = FALSE)
})

test_that("slice_sample(replace = TRUE) on an empty group raises dplyr's error", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c("a", "a", "b"), levels = c("a", "b", "c")), x = 1:3)
  p <- function(d) d |> dplyr::group_by(f, .drop = FALSE) |> dplyr::slice_sample(n = 1, replace = TRUE)
  set.seed(3)
  want <- tryCatch(p(df), error = identity)
  want_next <- stats::runif(1)
  expect_s3_class(want, "rlang_error")
  for (lazy in c(FALSE, TRUE)) {
    set.seed(3)
    got <- suppressWarnings(suppressMessages(
      tryCatch(collect(p(tbl_gpu(df, lazy = lazy))), error = identity)
    ))
    expect_identical(stats::runif(1), want_next)
    expect_s3_class(got, "rlang_error")
    expect_match(conditionMessage(got), "Can't compute indices", fixed = TRUE)
    expect_match(conditionMessage(got), "In group 3", fixed = TRUE)
  }
  # a size of 0 draws nothing, so it stays native
  withr::local_options(cuplyr.fallback = "error")
  p0 <- function(d) d |> dplyr::group_by(f, .drop = FALSE) |> dplyr::slice_sample(n = 0, replace = TRUE)
  expect_equal(nrow(collect(p0(tbl_gpu(df)))), 0L)
})
