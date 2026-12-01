# #123: `^` on the many-dot mutate() path (no column types: the expansion is not
# pruned), on integer and logical operands compared directly, and nested.
# Results are compared exactly (NA vs NaN, the sign of a zero, an infinity) except
# a finite non-zero value, which may differ in the last bit (R's powl()).

pe_vals <- c(NA, NaN, 0, -0, 1, -1, 2, 0.5, -0.5, Inf, -Inf, -2.5, 3)

pe_class <- function(z) {
  out <- sprintf("%.17g", z)
  nz <- !is.na(z) & z == 0
  out[nz] <- ifelse(1 / z[nz] > 0, "+0", "-0")
  out[is.na(z)] <- "NA"
  out[is.nan(z)] <- "NaN"
  out
}

# `cols` of the GPU result against dplyr's, eager and lazy
pe_check <- function(df, pipeline, cols) {
  want <- pipeline(dplyr::as_tibble(df))
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(pipeline(tbl_gpu(df, lazy = lazy)))
    expect_identical(names(got), names(want))
    for (cl in cols) {
      g <- got[[cl]]
      r <- want[[cl]]
      info <- paste(cl, if (lazy) "lazy" else "eager")
      expect_identical(typeof(g), "double", info = info)
      loose <- is.finite(r) & r != 0
      expect_identical(pe_class(g)[!loose], pe_class(r)[!loose], info = info)
      if (any(loose)) {
        expect_true(all(is.finite(g[loose]) & sign(g[loose]) == sign(r[loose])), info = info)
        expect_lte(max(abs(g[loose] - r[loose]) / abs(r[loose])), 1e-14)
      }
    }
  }
}

test_that("a many-dot mutate() raises to the power as R does", {
  skip_if_no_gpu()
  g <- expand.grid(x = pe_vals, y = pe_vals, KEEP.OUT.ATTRS = FALSE)
  n <- nrow(g)
  df <- data.frame(x = g$x, y = g$y,
                   i = rep_len(c(NA, 0L, 1L, -1L, 2L, 3L, -3L, 46341L), n),
                   j = rep_len(c(2L, NA, 0L, 1L, -2L, 3L), n),
                   l = rep_len(c(TRUE, FALSE, NA), n))
  # 25 dots: the hashed path of lower_mutate(), which has no column types
  dots <- list(
    p01 = quote(x^y), p02 = quote(x^2), p03 = quote(x^0), p04 = quote(x^0.5),
    p05 = quote(x^-1), p06 = quote(x^NA), p07 = quote(x^-Inf), p08 = quote(x^-3),
    p09 = quote(2^y), p10 = quote(NA^y), p11 = quote((-Inf)^y), p12 = quote((-2)^y),
    p13 = quote(i^j), p14 = quote(i^y), p15 = quote(x^j), p16 = quote(i^2L),
    p17 = quote(j^i), p18 = quote(l^y), p19 = quote(x^l), p20 = quote(l^l),
    p21 = quote(i^l), p22 = quote(l^j), p23 = quote(i^0.5), p24 = quote(0.5^i),
    p25 = quote(y^x^2)
  )
  expect_length(dots, 25L)
  pe_check(df, function(t) mutate(t, !!!dots), names(dots))
  # the same dots as several mutate() calls (typed, pruned expansions): lazy too,
  # as fuse_mutates() fuses no more than 8 expressions into one mutate
  pe_check(df, function(t) {
    for (k in split(names(dots), rep(1:5, each = 5))) t <- mutate(t, !!!dots[k])
    t
  }, names(dots))
})

test_that("an integer or logical operand compared directly gives R's values", {
  skip_if_no_gpu()
  n <- 60L
  df <- data.frame(x = rep_len(pe_vals, n), y = rep_len(rev(pe_vals), n),
                   i = rep_len(c(NA, 0L, 1L, -1L, 2L, 5L, -4L), n),
                   l = rep_len(c(TRUE, FALSE, NA), n))
  pe_check(df, function(t) mutate(t, a = i^y, b = x^i, c = l^y, d = x^l, e = i^i, f = i^x^i,
                                  h = (i + 0L)^2, k = 3^i, m = (-Inf)^i, q = NA^i, r = i^-Inf),
           c("a", "b", "c", "d", "e", "f", "h", "k", "m", "q", "r"))
  # a power as a filter() predicate
  expect_same_as_dplyr(df, function(t) filter(t, i^y > 1 | l^x == 1))
  expect_same_as_dplyr_lazy(df, function(t) filter(t, i^y > 1 | l^x == 1))
})

test_that("nested powers follow R", {
  skip_if_no_gpu()
  n <- 40L
  df <- data.frame(a = rep_len(pe_vals, n), b = rep_len(rev(pe_vals), n),
                   c = rep_len(c(0, 1, 2, -1, NA, 0.5, Inf, NaN), n),
                   d = rep_len(c(-Inf, 2, 0, 1), n),
                   x = 1, y = 1)
  pe_check(df, function(t) mutate(t, p = a^b^c, q = (a^b)^c, r = a^b^c^d, s = a^(b^c)^d),
           c("p", "q", "r", "s"))
  # seven levels: each repeats its operands in the expansion
  df7 <- as.data.frame(matrix(c(1.5, 2, 0.5, 1.25, 3, 1, 2), nrow = 1,
                              dimnames = list(NULL, letters[1:7])))
  out <- collect(mutate(tbl_gpu(df7), z = a^b^c^d^e^f^g))
  expect_equal(out$z, df7$a^df7$b^df7$c^df7$d^df7$e^df7$f^df7$g, tolerance = 1e-14)
})

test_that("a power of constants is a column of the right length", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, NA, 3), y = 1)
  k <- -0
  pe_check(df, function(t) mutate(t, p = (-1)^Inf, q = k^-1, r = NA^0, s = (-Inf)^-3,
                                  u = NaN^1, v = NA^NA, w = 2^0.5),
           c("p", "q", "r", "s", "u", "v", "w"))
})

test_that("a power of two constants keeps R's NA and the sign of a zero", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  # (no NaN in x: R's `NaN + NA` is NaN, cuplyr's NA; not a matter of `^`)
  df <- data.frame(x = c(1, -2, NA, 0, -0, Inf, -Inf))
  # (-1)^NA and (-0)^NA are NA (not NaN); (-1e-200)^3 underflows to -0
  pe_check(df, function(t) mutate(t, a = x + (-1)^NA, b = x + (-0)^NA, c = x / (-1e-200)^3,
                                  d = x * (-1e-200)^3),
           c("a", "b", "c", "d"))
  expect_same_as_dplyr(df, function(t) filter(t, x > (-1)^NA | x / (-1e-200)^3 < 0))
  expect_same_as_dplyr_lazy(df, function(t) filter(t, x > (-1)^NA | x / (-1e-200)^3 < 0))
})

test_that("a power of two constants after a reducer in grouped summarise() follows R", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- data.frame(g = c(1L, 1L, 2L, 2L, 3L, 4L), x = c(1, 3, -2, NA, 0, -5))
  pe_check(df, function(t) summarise(group_by(t, g), m = mean(x), a = m + (-1)^NA,
                                     b = sum(x) + (-0)^NA, c = mean(x) / (-1e-200)^3,
                                     d = max(x)^0 + (-1)^Inf, e = m * (-2)^3),
           c("m", "a", "b", "c", "d", "e"))
})

test_that("a huge literal exponent gives R's value, and no warning when negative", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 2, NA, -Inf, 0.5, -2, -0.5, 0, -0, Inf, NaN, -1))
  # every double past 2^53 is an even whole number, and R's `%%` warns on one past
  # about 1.8e19; R's (-Inf)^k is 0 for a whole k < 0 without that `%%`
  expect_no_warning(
    pe_check(df, function(t) mutate(t, a = x^-1e20, d = x^-1e300, f = x^-2^60,
                                    h = x^-(2^53 + 2), i = x^-(2^53 - 1)),
             c("a", "d", "f", "h", "i"))
  )
  # a positive one: R's own (-Inf)^1e20 warns (its `%%` of the exponent), cuplyr doesn't
  suppressWarnings(
    pe_check(df, function(t) mutate(t, b = x^1e20, c = x^1e300, e = x^2^60), c("b", "c", "e"))
  )
})
