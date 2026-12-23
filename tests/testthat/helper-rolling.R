# roll_*() against base R (test-*rolling*.R, test-F59-*.R).

# The contract of roll_*(): R's own statistic over each right-aligned window of
# `n` values, per group of `g` (NA is a group). NaN counts as missing, and a
# window without values is NA. Kept apart from R/roll.R so that a change there
# can't move it.
roll_ref <- function(x, n, stat, na.rm = FALSE, g = NULL) {
  if (!is.null(g)) {
    return(roll_by_group(x, g, function(values) roll_ref(values, n, stat, na.rm)))
  }
  stat_fn <- switch(stat,
    mean = base::mean, sum = base::sum, min = base::min, max = base::max,
    sd = stats::sd, median = stats::median
  )
  out <- rep(NA_real_, length(x))
  if (n > length(x)) {
    return(out)
  }
  x <- as.double(x)
  for (i in seq.int(n, length(x))) {
    window <- x[(i - n + 1):i]
    if (na.rm) {
      window <- window[!is.na(window)]
      if (length(window) == 0) next
    } else if (anyNA(window)) {
      next
    }
    out[i] <- stat_fn(window)
  }
  out
}

roll_by_group <- function(x, g, fn) {
  out <- rep(NA_real_, length(x))
  for (rows in split(seq_along(x), factor(g, exclude = NULL))) {
    out[rows] <- fn(x[rows])
  }
  out
}

roll_stats <- c("mean", "sum", "sd", "min", "max")

# One roll_<stat>(x, n, na.rm = na_rm) column.
roll_spec <- function(stat, n, na_rm = FALSE) {
  list(stat = stat, n = n, na_rm = na_rm)
}

roll_call <- function(spec) {
  rlang::call2(paste0("roll_", spec$stat), quote(x), spec$n, na.rm = spec$na_rm)
}

# The columns of the named list `specs` in one mutate() on the GPU, grouped by
# df$g if `grouped`.
roll_gpu <- function(df, specs, lazy = FALSE, grouped = FALSE) {
  gt <- tbl_gpu(df, lazy = lazy)
  if (grouped) gt <- dplyr::group_by(gt, g)
  collect(dplyr::mutate(gt, !!!lapply(specs, roll_call)))
}

roll_spec_ref <- function(df, spec, grouped = FALSE) {
  roll_ref(df$x, spec$n, spec$stat, spec$na_rm, g = if (grouped) df$g)
}

# The same length and the same NA, NaN and Inf values; returns which are finite.
expect_roll_pattern <- function(got, ref, info) {
  expect_identical(length(got), length(ref), info = info)
  expect_identical(is.na(got), is.na(ref), info = paste(info, "(NA)"))
  expect_identical(is.nan(got), is.nan(ref), info = paste(info, "(NaN)"))
  inf <- !is.na(ref) & is.infinite(ref)
  expect_identical(got[inf], ref[inf], info = paste(info, "(Inf)"))
  !is.na(ref) & is.finite(ref)
}

# Finite values within `tol` by all.equal()'s mean relative difference.
expect_roll_equal <- function(got, ref, info, tol = 1e-8) {
  got <- as.double(got)
  finite <- expect_roll_pattern(got, ref, info)
  if (any(finite)) {
    eq <- all.equal(got[finite], ref[finite], tolerance = tol)
    expect_true(isTRUE(eq), info = paste(info, ":", paste(eq, collapse = "; ")))
  }
}

# Every finite value within `tol` of the reference, relative to the larger of
# `scale` and `floor`.
expect_roll_rows <- function(got, ref, info, tol = 1e-9, floor = 1, scale = abs(ref)) {
  got <- as.double(got)
  finite <- expect_roll_pattern(got, ref, info)
  scale <- pmax(scale, floor, .Machine$double.xmin)
  err <- abs(got[finite] - ref[finite]) / scale[finite]
  expect_lte(max(c(0, err)), tol, label = paste("max row error,", info))
}

# roll_gpu() against roll_ref(), row by row. `tol` is recycled over `specs`.
expect_rolls <- function(df, specs, info = "", lazy = FALSE, grouped = FALSE, tol = 1e-9, floor = 1) {
  got <- roll_gpu(df, specs, lazy, grouped)
  tol <- rep_len(tol, length(specs))
  for (i in seq_along(specs)) {
    spec <- specs[[i]]
    label <- sprintf("%s roll_%s(x, %d, na.rm = %s) lazy = %s grouped = %s",
                     info, spec$stat, as.integer(spec$n), spec$na_rm, lazy, grouped)
    expect_roll_rows(got[[names(specs)[i]]], roll_spec_ref(df, spec, grouped), label, tol[i], floor)
  }
}

# expect_rolls() of one column at a time, over every combination.
expect_roll_grid <- function(df, widths, stats = roll_stats, na_rm = c(FALSE, TRUE),
                             lazy = c(FALSE, TRUE), ...) {
  grid <- expand.grid(stat = stats, n = widths, na_rm = na_rm, lazy = lazy, stringsAsFactors = FALSE)
  for (i in seq_len(nrow(grid))) {
    case <- grid[i, ]
    expect_rolls(df, list(y = roll_spec(case$stat, case$n, case$na_rm)), lazy = case$lazy, ...)
  }
}

# Every special case at once: Inf of both signs, NA, NaN, runs of NA, repeated
# values, a zero.
roll_edge_df <- function() {
  data.frame(x = c(1, Inf, 3, -Inf, 5, NA, NaN, 8, Inf, Inf, -Inf, 2, 2, 2, 7,
                   NA, NA, NA, 4, 1e6, -1e6, 0))
}

# Interleaved groups: NA is one of them, 9 has one row, 8 is all NA, 7 has two.
roll_grouped_df <- function() {
  set.seed(5901)
  n <- 400L
  g <- sample(c(1:6, NA), n, replace = TRUE)
  x <- round(rnorm(n, 50, 10), 2)
  x[sample.int(n, 30)] <- NA
  x[sample.int(n, 10)] <- NaN
  x[sample.int(n, 4)] <- Inf
  x[sample.int(n, 4)] <- -Inf
  g <- c(g, 9L, 8L, 8L, 8L, 7L, 7L)
  x <- c(x, 3, NA, NaN, NA, 1, 2)
  perm <- sample.int(length(x))
  data.frame(g = g[perm], x = x[perm])
}

# Several specs in one mutate(): a shared column, mixed widths and na.rm, .by.
roll_mixed_df <- function() {
  set.seed(5902)
  df <- data.frame(g = sample(1:4, 300, TRUE), x = rnorm(300), z = rnorm(300, 1e6))
  df$x[sample.int(300, 20)] <- NA
  df
}

roll_mixed <- function(d) {
  dplyr::mutate(d,
    a = roll_mean(x, 3), b = roll_sd(x, 5, na.rm = TRUE), c = roll_sum(x, 3, na.rm = TRUE),
    d = roll_sd(z, 3), e = roll_mean(z, 40), f = roll_max(x, 4, na.rm = TRUE),
    h = roll_min(z, 6), .by = g
  )
}
