# roll_median(): both engines (roll_median_sorted(), the default, and
# data.table::frollmedian(), opt-in with cuplyr.roll_median = "frollmedian") are
# identical() to stats::median() over each window (roll_ref(),
# helper-cleanup-t3.R), and fast on the CPU.

# Random vectors over every special value, some integer, some logical.
f59m_cases <- function() {
  cases <- lapply(1:60, function(seed) {
    set.seed(seed)
    len <- sample(c(0:5, 50, 400), 1)
    y <- sample(c(rnorm(5), NA, NaN, Inf, -Inf, 0, 2, 2), len, TRUE)
    if (seed %% 3 == 0) y <- suppressWarnings(as.integer(round(y * 3)))
    if (seed %% 7 == 0) y <- y > 0
    y
  })
  c(cases, list(
    c(1e308, 1.5e308, 1.7e308, -1.7e308, -1.6e308, 1e308),
    c(NA, NA, NA, 1, NaN, NaN, 2, 3)
  ))
}

f59m_widths <- c(1:6, 9L, 10L, 60L)

f59m_expect_engine <- function(engine, label) {
  for (y in f59m_cases()) {
    for (w in f59m_widths) {
      for (na_rm in c(FALSE, TRUE)) {
        expect_identical(
          engine(y, w, na_rm), roll_ref(y, w, "median", na_rm),
          info = sprintf("%s: w=%d na.rm=%s x=%s", label, w, na_rm,
                         paste(utils::head(y, 12), collapse = ","))
        )
      }
    }
  }
}

test_that("F59: roll_median() is identical to the old R reference (fuzz incl. NA/NaN/Inf/int/lgl)", {
  skip_if_no_binding()
  f59m_expect_engine(function(x, n, na.rm) roll_median(x, n, na.rm = na.rm), "roll_median")
})

test_that("F59: roll_median() midpoint of two huge values does not overflow", {
  skip_if_no_binding()
  x <- c(1e308, 1.5e308, 1.7e308, -1.7e308, -1.6e308)
  expect_identical(roll_median(x, 2), roll_ref(x, 2, "median"))
  expect_identical(roll_median(x, 2)[2:3], c(1.25e308, 1.6e308))
  expect_identical(roll_median(x, 4, na.rm = TRUE), roll_ref(x, 4, "median", na.rm = TRUE))
})

test_that("F59: the data.table-free roll_median_sorted() is identical to the old R reference", {
  skip_if_no_binding()
  sorted <- getFromNamespace("roll_median_sorted", "cuplyr")
  f59m_expect_engine(function(x, n, na.rm) sorted(x, n, na.rm), "roll_median_sorted")
})

test_that("F59: both median engines validate n like before", {
  sorted <- getFromNamespace("roll_median_sorted", "cuplyr")
  msg <- "`n` must be a single positive whole number."
  for (bad in list(0, -1, 1.5, NA, c(2, 3), "3")) {
    expect_error(roll_median(1:5, bad), msg, fixed = TRUE)
    expect_error(sorted(1:5, bad, FALSE), msg, fixed = TRUE)
  }
  expect_identical(roll_median(numeric(0), 3), numeric(0))
  expect_identical(sorted(numeric(0), 3, FALSE), numeric(0))
  expect_identical(roll_median(1:3, 5), rep(NA_real_, 3))
  expect_identical(sorted(1:3, 5, TRUE), rep(NA_real_, 3))
})

test_that("F59: roll_median() at 1e6 rows takes well under a second; the sorted engine a few seconds", {
  skip_if_no_binding()
  set.seed(5910)
  x <- rnorm(1e6)
  x[sample.int(1e6, 1e4)] <- NA
  sorted <- getFromNamespace("roll_median_sorted", "cuplyr")
  has_dt <- requireNamespace("data.table", quietly = TRUE)
  r1 <- NULL
  if (has_dt) {
    withr::local_options(cuplyr.roll_median = "frollmedian")
    r1 <- roll_median(x, 1001, na.rm = TRUE)
  }
  r2 <- sorted(x, 1001, TRUE)
  if (!is.null(r1)) expect_identical(r1, r2)
  # spot-check against the reference on a slice (the full reference takes ~30 s)
  idx <- 5000:6500
  expect_identical(r2[idx], roll_ref(x[4000:6500], 1001, "median", TRUE)[idx - 3999])
  skip_timing_under_check()
  # frollmedian() runs on data.table's threads: 0.4-0.7 s on a quiet machine, 1.3
  # s on a busy one, 7 s on one thread; an R loop takes 9.5-32 s. 2 s passes on a
  # loaded machine and still rules the loop out.
  fns <- list(sorted = function() sorted(x, 1001, TRUE))
  bounds <- c(sorted = 5)
  if (has_dt) {
    fns <- c(list(frollmedian = function() roll_median(x, 1001, na.rm = TRUE)), fns)
    bounds <- c(frollmedian = 2, bounds)
  }
  runs <- timing_retry(
    function() timing_medians(fns, samples = 5L, warmup = 1L, sync = FALSE,
                              label = "F59 roll_median 1e6 w=1001"),
    ok = function(m) all(m[names(bounds)] < bounds),
    retry_if = function(m) all(m[names(bounds)] < 1.25 * bounds),
    attempts = 3L
  )
  m <- runs[[length(runs)]]
  for (v in names(bounds)) {
    seen <- paste(sprintf("%.3f", vapply(runs, function(r) r[[v]], numeric(1))), collapse = " / ")
    expect_lt(m[[v]], bounds[[v]], label = sprintf("%s median at 1e6 rows, w = 1001 (attempts: %s s)", v, seen))
  }
})

test_that("F59: roll_median() inside tbl_gpu pipelines (grouped, NA keys, eager and lazy) matches the reference", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  set.seed(5911)
  n <- 3000
  df <- data.frame(g = sample(c(1:5, NA), n, TRUE), x = round(rnorm(n), 3))
  df$x[sample.int(n, 100)] <- NA
  df$x[sample.int(n, 30)] <- NaN
  df$x[sample.int(n, 10)] <- Inf
  for (lazy in c(FALSE, TRUE)) {
    for (na_rm in c(FALSE, TRUE)) {
      got <- withr::with_options(list(cuplyr.fallback = "silent"), {
        tbl_gpu(df, lazy = lazy) |>
          dplyr::group_by(g) |>
          dplyr::mutate(m = roll_median(x, 7, na.rm = na_rm), m2 = data.table::frollmedian(x, 4, na.rm = na_rm)) |>
          collect()
      })
      expect_identical(
        got$m, roll_ref(df$x, 7, "median", na_rm, df$g), info = sprintf("lazy=%s na.rm=%s", lazy, na_rm)
      )
      expect_identical(
        got$m2, roll_ref(df$x, 4, "median", na_rm, df$g),
        info = sprintf("frollmedian lazy=%s na.rm=%s", lazy, na_rm)
      )
    }
  }
})
