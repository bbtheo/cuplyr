# Acceptance tests for #123: `^` in mutate(), filter() and summarise() follows
# R's rules (R_pow() in R's src/main/arithmetic.c): `x^0` and `1^y` are 1 for
# any x/y (NA and NaN included), a `-0` base is a `0` base, a `-Inf` base and
# a negative base with an infinite exponent give R's values, `x^2` is `x * x`
# and `x^0.5` is `sqrt(x)` exactly.
#
# expect_equal() does not tell NaN from NA nor -0 from 0 (#160), so every
# result is also compared through pow_class(), which spells out NA, NaN, the
# sign of a zero and the exact digits of every other value.
#
# Finite results of a general power may differ from R's in the last bit (R
# computes them with powl() in extended precision; documented), so those are
# compared with a tolerance; every special value, and the results of the
# exponents the lowering computes without pow() (0, 1, 2, 0.5 as sqrt(x), -1 as
# 1/x, NA, NaN, Inf, -Inf), are compared exactly on the values used here. (On
# rare inputs R's powl() rounds x^0.5 and x^-1 differently from the correctly
# rounded sqrt(x) and 1/x; the inputs here are not among them.)

pow_vals <- c(NA, NaN, 0, -0, 1, -1, 2, 0.5, -0.5, Inf, -Inf, -2.5, 3)

pow_grid <- function(vals = pow_vals) {
  g <- expand.grid(x = vals, y = vals, KEEP.OUT.ATTRS = FALSE)
  g$id <- seq_len(nrow(g))
  g
}

# One string per element: "NA", "NaN", "+0", "-0", or all 17 digits.
pow_class <- function(z) {
  out <- sprintf("%.17g", z)
  out[!is.na(z) & z == 0] <- ifelse(1 / z[!is.na(z) & z == 0] > 0, "+0", "-0")
  out[is.na(z)] <- "NA"
  out[is.nan(z)] <- "NaN"
  out
}

# `exact`: TRUE (every element exact), or a logical vector, TRUE where the
# element must be exact. Elsewhere a finite non-zero R value must be matched
# by a finite non-zero value within 1e-14 relative.
expect_pow_match <- function(gpu, r, exact = TRUE, info = NULL) {
  expect_identical(typeof(gpu), "double", info = info)
  expect_identical(length(gpu), length(r), info = info)
  exact <- rep_len(exact, length(r))
  loose <- !exact & is.finite(r) & r != 0
  expect_identical(pow_class(gpu)[!loose], pow_class(r)[!loose], info = info)
  if (any(loose)) {
    g <- gpu[loose]
    expect_true(all(is.finite(g) & g != 0 & sign(g) == sign(r[loose])), info = info)
    expect_lte(max(abs(g - r[loose]) / abs(r[loose])), 1e-14)
  }
}

# R's special cases, decided by the inputs: a non-finite or missing operand, a
# base of 0 or 1, an exponent of 0. Every result there is NA, NaN, 0, +-Inf or
# 1, which the GPU must give exactly.
pow_special <- function(x, y) {
  !is.finite(x) | !is.finite(y) | x %in% c(0, 1) | y %in% 0
}

# Runs `pipeline` eager and lazy against dplyr, then checks `col` of both
# results with expect_pow_match(). `exact` may be a function of the oracle
# result giving the logical mask.
pow_both <- function(df, pipeline, col = "p", exact = TRUE, arrange_by = NULL, info = NULL) {
  for (lazy in c(FALSE, TRUE)) {
    res <- if (lazy) {
      expect_same_as_dplyr_lazy(df, pipeline, arrange_by = arrange_by)
    } else {
      expect_same_as_dplyr(df, pipeline, arrange_by = arrange_by)
    }
    ex <- if (is.function(exact)) exact(res$oracle) else exact
    for (cl in col) {
      expect_pow_match(res$gpu[[cl]], res$oracle[[cl]], exact = ex,
                       info = paste(info, cl, if (lazy) "lazy" else "eager"))
    }
  }
}

test_that("the issue's reprex gives R's values", {
  skip_if_no_gpu()
  d <- data.frame(a = c(NA, 1, -0), b = c(0, NA, -1), n = 9)
  for (lazy in c(FALSE, TRUE)) {
    out <- collect(mutate(tbl_gpu(d, lazy = lazy), p = a^b, r = n^0.5, f = floor(n^0.5)))
    expect_identical(out$p, c(1, 1, Inf))
    expect_identical(pow_class(out$p), pow_class(d$a^d$b))
    expect_identical(sprintf("%.17g", out$r), rep("3", 3))
    expect_identical(out$f, c(3, 3, 3))
  }
})

test_that("a column ^ a column follows R over the full grid of special values", {
  skip_if_no_gpu()
  g <- pow_grid()
  pow_both(g, function(t) mutate(t, p = x^y),
           exact = function(o) pow_special(o$x, o$y))
})

test_that("a constant exponent follows R exactly for 0, 1, 2, 0.5, -1, NA, NaN and infinities", {
  skip_if_no_gpu()
  df <- data.frame(x = c(pow_vals, 9, 16, 1e10, 0.1, 7, 1e-200, -1e-200, 1e200, -3))
  exact_k <- list(0, 1, 2, 0.5, -1, NA, NaN, Inf, -Inf, 2L, 0L, 1L, NA_integer_, NA_real_,
                  TRUE, FALSE)
  for (k in exact_k) {
    pow_both(df, function(t) mutate(t, p = x^!!k), info = deparse(k))
  }
  # x^0.5 is sqrt(x), bit for bit (except that R's (-0)^0.5 is 0, sqrt()'s -0)
  res <- collect(mutate(tbl_gpu(df), p = x^0.5, s = sqrt(x)))
  pos <- !is.na(df$x) & df$x > 0
  expect_identical(res$p[pos], res$s[pos])
  expect_identical(res$p[pos], sqrt(df$x[pos]))
})

test_that("other constant exponents follow R's special cases", {
  skip_if_no_gpu()
  df <- data.frame(x = c(pow_vals, 9, 1e-200, -1e-200, -3))
  for (k in list(3, -3, -2, 1.5, -0.5, -2.5, 1 / 3, 3L, -3L)) {
    pow_both(df, function(t) mutate(t, p = x^!!k),
             exact = function(o) pow_special(o$x, k), info = deparse(k))
  }
})

test_that("an exponent from a variable, an expression or `(` is a constant exponent", {
  skip_if_no_gpu()
  df <- data.frame(x = c(pow_vals, 9, 2, 1e10))
  half <- 0.5
  zero <- 0
  miss <- NA
  pow_both(df, function(t) mutate(t, p = x^half, q = x^zero, r = x^miss, s = x^(1 / 2),
                                  u = x^(-1), v = x^-1, w = x^(2)),
           col = c("p", "q", "r", "s", "u", "v", "w"))
})

test_that("a constant base follows R over every exponent", {
  skip_if_no_gpu()
  df <- data.frame(y = c(pow_vals, 4, 0.25, -4))
  for (b in list(NA, NaN, 0, -0, 1, -1, 2, 0.5, Inf, -Inf, -2.5, 1L, NA_integer_, TRUE)) {
    pow_both(df, function(t) mutate(t, p = (!!b)^y),
             exact = function(o) pow_special(rep(as.numeric(b), nrow(o)), o$y),
             info = deparse(b))
  }
})

test_that("integer and logical operands follow R and give a double", {
  skip_if_no_gpu()
  vi <- c(NA, 0L, 1L, -1L, 2L, 3L, -2L)
  gi <- expand.grid(i = vi, j = vi, KEEP.OUT.ATTRS = FALSE)
  gi$b <- rep_len(c(TRUE, FALSE, NA), nrow(gi))
  gi$x <- rep_len(c(NA, NaN, 0, -0, 1, -1, Inf, -Inf, 0.5), nrow(gi))
  pow_both(gi, function(t) mutate(t, p = i^j),
           exact = function(o) pow_special(o$i, o$j), info = "i^j")
  pow_both(gi, function(t) mutate(t, p = i^0L, q = i^NA, r = NA^i, s = 1L^j, u = i^2L,
                                  v = i^0.5, w = i^-1L),
           col = c("p", "q", "r", "s", "u", "v", "w"))
  pow_both(gi, function(t) mutate(t, p = b^2, q = b^0, r = 2^b, s = b^b, u = b^NA, v = x^b,
                                  w = b^x),
           col = c("p", "q", "r", "s", "u", "v", "w"))
  pow_both(gi, function(t) mutate(t, p = i^x),
           exact = function(o) pow_special(o$i, o$x), info = "i^x")
  pow_both(gi, function(t) mutate(t, q = x^i), col = "q",
           exact = function(o) pow_special(o$x, o$i), info = "x^i")
  # an integer squared past the integer range is a double, not an overflow
  big <- data.frame(i = c(46341L, -46341L, NA, .Machine$integer.max))
  pow_both(big, function(t) mutate(t, p = i^2L, q = i^2, r = i^1, s = i^0.5),
           col = c("p", "q", "r", "s"))
})

test_that("a nested power and a power of an expression follow R", {
  skip_if_no_gpu()
  g <- pow_grid(c(NA, NaN, 0, -0, 1, -1, 2, Inf, -Inf, 9))
  pow_both(g, function(t) mutate(t, p = (x^y)^0, q = -(x^0.5), r = (x + 0)^y, s = (x * 1)^2,
                                 u = abs(x)^0.5, v = (x - y)^0, w = 1 / x^-1),
           col = c("p", "q", "u", "v", "w"))
  pow_both(g, function(t) mutate(t, r = (x + 0)^y, s = (x * 1)^2),
           col = c("r", "s"), exact = function(o) pow_special(o$x, o$y))
})

test_that("filter() reads a power with R's values", {
  skip_if_no_gpu()
  g <- pow_grid()
  pipes <- list(
    function(t) filter(t, x^y == 1),
    function(t) filter(t, is.na(x^y)),
    function(t) filter(t, is.nan(x^y)),
    function(t) filter(t, x^y == Inf),
    function(t) filter(t, x^y < 0),
    function(t) filter(t, 1 / x^y < 0),
    function(t) filter(t, x^0 == 1),
    function(t) filter(t, 1^y == 1, x^NA == 1),
    function(t) filter(t, !is.na(x^0.5), x^0.5 >= 0)
  )
  for (p in pipes) {
    expect_same_as_dplyr(g, p)
    expect_same_as_dplyr_lazy(g, p)
  }
  sq <- data.frame(n = c(9, 16, 25, 2, 1e10, (1:200)^2))
  for (p in list(function(t) filter(t, n^0.5 == round(n^0.5)),
                 function(t) filter(t, floor(n^0.5) == sqrt(n)),
                 function(t) filter(t, n^0.5 == 3))) {
    expect_same_as_dplyr(sq, p)
    expect_same_as_dplyr_lazy(sq, p)
  }
})

test_that("grouped mutate(), across(), a lazy chain and 0 rows follow R", {
  skip_if_no_gpu()
  g <- pow_grid(c(NA, NaN, 0, -0, 1, -1, 2, Inf, -Inf, 9))
  g$grp <- rep_len(c("a", "b", "c"), nrow(g))
  pow_both(g, function(t) t |> group_by(grp) |> mutate(p = x^y, q = x^0.5, r = x^0),
           col = c("q", "r"))
  pow_both(g, function(t) t |> group_by(grp) |> mutate(p = x^y),
           exact = function(o) pow_special(o$x, o$y))
  pow_both(g, function(t) t |> mutate(across(c(x, y), ~ .x^0, .names = "{.col}0"),
                                      across(c(x, y), \(v) v^0.5, .names = "{.col}h")),
           col = c("x0", "y0", "xh", "yh"))
  pow_both(g, function(t) t |> mutate(z = x + 1) |> filter(!is.na(y)) |> mutate(p = z^y, q = z^0),
           col = "q")
  pow_both(g, function(t) t |> mutate(z = x + 1) |> filter(!is.na(y)) |> mutate(p = z^y),
           exact = function(o) pow_special(o$z, o$y))
  empty <- g[0, ]
  pow_both(empty, function(t) mutate(t, p = x^y, q = x^0.5, r = x^0, s = x^NA),
           col = c("p", "q", "r", "s"))
  for (p in list(function(t) filter(t, x^y > 0), function(t) filter(t, x^0 == 1))) {
    expect_same_as_dplyr(empty, p)
    expect_same_as_dplyr_lazy(empty, p)
  }
})

test_that("a grouped mutate() with a power of a window aggregate follows R", {
  skip_if_no_gpu()
  df <- data.frame(g = rep(c("a", "b", "c", "d", "e"), each = 2),
                   x = c(1, NA, -Inf, -Inf, 0, 0, 9, 9, 1, 1))
  pow_both(df, function(t) t |> group_by(g) |>
             mutate(a0 = mean(x)^0, h = mean(x)^0.5, n1 = (-mean(x))^-1,
                    na = mean(x)^NA, one = 1^mean(x)),
           col = c("a0", "h", "n1", "na", "one"))
  pow_both(df, function(t) t |> group_by(g) |> mutate(mh = max(x)^-0.5), col = "mh",
           exact = function(o) pow_special(o$x, -0.5))
})

test_that("summarise() computes a power around a reducer on the GPU with R's values", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- data.frame(g = rep(c("a", "b", "c", "d", "e"), each = 2),
                   x = c(1, NA, -Inf, -Inf, 0, 0, 9, 9, 1, 1))
  pow_both(df, function(t) t |> group_by(g) |>
             summarise(a0 = mean(x)^0, h = mean(x)^0.5, n1 = (-mean(x))^-1,
                       na = mean(x)^NA, one = 1^mean(x), s2 = sum(x)^2, hn = n()^0.5,
                       inf = mean(x)^Inf, mn = mean(x)^(n() - 2L), sx = sum(x^0)),
           col = c("a0", "h", "n1", "na", "one", "s2", "hn", "inf", "mn", "sx"),
           arrange_by = "g")
  # (a base of NA, -Inf, 0, 9 and 1: only 9's power may differ in the last bit)
  for (e in c("m3 = mean(x)^3", "mq = max(x)^1.5", "mh = max(x)^-0.5")) {
    dot <- rlang::parse_expr(e)
    nm <- sub(" .*", "", e)
    pow_both(df, function(t) t |> group_by(g) |> summarise(!!nm := !!dot[[3]]), col = nm,
             arrange_by = "g", exact = function(o) o$g != "d", info = e)
  }
  pow_both(df, function(t) summarise(t, p = mean(x, na.rm = TRUE)^0.5, q = sum(x^2, na.rm = TRUE)^0),
           col = c("p", "q"))
})

test_that("rowwise() mutate() of a power follows R", {
  skip_if_no_gpu()
  g <- pow_grid(c(NA, NaN, 0, -0, 1, -1, Inf, -Inf, 9))
  pow_both(g, function(t) t |> rowwise() |> mutate(p = x^y, q = x^0.5),
           col = "q")
  pow_both(g, function(t) t |> rowwise() |> mutate(p = x^y),
           exact = function(o) pow_special(o$x, o$y))
})

test_that("unsupported operand types keep dplyr's errors and results", {
  skip_if_no_gpu()
  df <- data.frame(s = c("a", "b"), f = factor(c("u", "v")), x = c(2, 3))
  expect_error(dplyr::mutate(df, p = s^2), "non-numeric argument")
  expect_error(collect(mutate(tbl_gpu(df), p = s^2)), "non-numeric argument")
  expect_error(collect(mutate(tbl_gpu(df, lazy = TRUE), p = x^s)), "non-numeric argument")
  expect_same_as_dplyr(df, function(t) suppressWarnings(mutate(t, p = f^2)))
  skip_if_not_installed("bit64")
  i6 <- data.frame(i = bit64::as.integer64(c(2, 3, NA)))
  expect_same_as_dplyr(i6, function(t) mutate(t, p = i^2, q = i^0, r = i^2L))
  expect_same_as_dplyr_lazy(i6, function(t) mutate(t, p = i^2, q = i^0, r = i^2L))
})

test_that("a power of two constants inside a column expression follows R", {
  skip_if_no_gpu()
  # the parser does not fold every constant pair (a NaN result, a unary minus),
  # so these reach the GPU as a power of two constants
  df <- data.frame(x = c(1, 2, NA))
  k <- -1
  b <- -Inf
  cols <- c("p", "q", "r", "s", "u", "v", "w", "z", "h", "m")
  pow_both(df, function(t) mutate(t, p = x * k^Inf, q = x + (-1)^Inf, r = x + (-0)^-1,
                                  s = x + b^0.5, u = x / (-Inf)^-3, v = x + NA^0, w = x * 1^NA,
                                  z = x + (-Inf)^-0.5, h = x * (-0)^0.5, m = x + (-2)^-Inf),
           col = cols)
  for (p in list(function(t) filter(t, x < k^Inf + 10), function(t) filter(t, x + (-0)^-1 > 0),
                 function(t) filter(t, x * NA^0 >= 1))) {
    expect_same_as_dplyr(df, p)
    expect_same_as_dplyr_lazy(df, p)
  }
  withr::local_options(cuplyr.fallback = "error")
  dg <- data.frame(g = c(1L, 1L, 2L), x = c(1, 2, 3))
  pow_both(dg, function(t) t |> group_by(g) |>
             summarise(p = mean(x) + (-1)^Inf, q = mean(x) * k^Inf, r = mean(x) + (-0)^-1,
                       s = mean(x) * NA^0, .groups = "drop"),
           col = c("p", "q", "r", "s"), arrange_by = "g")
})
