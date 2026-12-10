# Acceptance tests for #271: log10(), log2(), log(x, 10) and log(x, 2) on a
# tbl_gpu, and how far they may be from base R.
#
# Decision (maintainers, on #271): the GPU keeps computing these as
# log(x) / log(base), one fused expression, because it is fast. Base R calls
# the C library's log10()/log2(), which are exact at the exact powers, so the
# GPU's result can differ from R's in the last bit: on this GPU log10(10^k) is
# one unit low for k = 3, 6, 9, 12, 13, 15, 18 and 21, so log10(1000) == 3 is
# FALSE and floor(log10(1000)) is 2. ?mutate.tbl_gpu documents this and shows
# code that does not depend on the last bit.
#
# What these tests pin:
#   1. the distance from base R, in units in the last place (ulps), over the
#      exact powers across the whole double range and over ordinary values:
#      at most 3 ulps and a relative difference below 1e-15 (measured: 3 for
#      log10() on about 2 in 10^4 inputs placed where the quotient's error is
#      largest, mostly near 1; 2 for log2()), eager and lazy, on the GPU
#      (cuplyr.fallback = "error");
#   2. every workaround the help page shows, run on the GPU against base R
#      over 10^(0:22) and 2^(0:60) (and whole numbers for the digit count);
#   3. the edge cases (0, negatives, NA, NaN, Inf, subnormals, integer and
#      logical columns, integer64, other and column bases, log() and log1p()
#      untouched, every verb the expression lowers through), compared with
#      dplyr through the oracle, whose value comparison is tolerant;
#   4. the help page and NEWS text, and a perf benchmark that contains
#      log10(), so the perf gate covers these functions.

p271_modes <- c(eager = FALSE, lazy = TRUE)

p271_tens <- function() data.frame(e = 0:22, x = 10^(0:22), g = (0:22) %% 3)
p271_twos <- function() data.frame(e = 0:60, x = 2^(0:60), g = (0:60) %% 3)

# Every exact power of ten a double holds as R parses it ("1e-310" is the
# correctly rounded value), and every power of two, subnormals included.
p271_all_tens <- function() as.numeric(paste0("1e", -323:308))
p271_all_twos <- function() 2^(-1074:1023)

# The largest distance from base R the GPU may have: in ulps, and relative
# (3 ulps is a relative difference of at most 6.7e-16).
p271_max_ulps <- 3
p271_max_rel <- 1e-15

p271_native <- function(code) {
  withr::with_options(list(cuplyr.fallback = "error"), code)
}

p271_both <- function(df, pipeline, ...) {
  expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

# Distance in units in the last place of `want` (a normal double's ulp; for
# a subnormal `want` this overstates the distance, which only makes the bound
# stricter). Equal values, and NA/NaN in the same place, are 0.
p271_ulps <- function(got, want) {
  out <- abs(got - want) / 2^(floor(log2(abs(want))) - 52)
  out[(!is.na(got) & !is.na(want) & got == want) | (is.na(got) & is.na(want))] <- 0
  out
}

p271_expect_close <- function(got, want, info, max_ulps = p271_max_ulps) {
  expect_identical(typeof(got), "double", info = info)
  expect_identical(is.na(got), is.na(want), info = info)
  expect_identical(is.nan(got), is.nan(want), info = info)
  u <- p271_ulps(got, want)
  expect_true(all(!is.na(u)), info = info)
  expect_lte(max(u, 0), max_ulps, label = paste("max ulps,", info))
  diff <- !is.na(got) & !is.na(want) & got != want
  rel <- abs(got[diff] - want[diff]) / abs(want[diff])
  expect_true(all(is.finite(rel)), info = info)
  expect_lte(max(rel, 0), p271_max_rel, label = paste("max relative difference,", info))
}

# --- 1. distance from base R -------------------------------------------------

test_that("log10() and log(x, 10) of the powers of ten are within 3 ulps of base R", {
  skip_if_no_gpu()
  d <- p271_tens()
  want <- log10(d$x)
  expect_identical(want, as.double(d$e))  # base R's own contract
  ten <- c(ten = 10)
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      a = log10(x), b = log(x, 10), c = log(x, 10L), n1 = log(x, base = 10), n3 = log(x, ten)
    )))
    for (col in c("a", "b", "c", "n1", "n3")) {
      p271_expect_close(got[[col]], want, info = sprintf("%s (%s)", col, mode))
    }
    # every spelling of base 10 is the same computation
    for (col in c("b", "c", "n1", "n3")) {
      expect_identical(got[[col]], got$a, info = sprintf("%s (%s)", col, mode))
    }
    # the base named first runs in dplyr; R's value, within the bound anyway
    got2 <- suppressMessages(collect(mutate(tbl_gpu(d, lazy = p271_modes[[mode]]),
                                            n2 = log(base = 10, x = x))))
    p271_expect_close(got2$n2, want, info = mode)
  }
})

test_that("log2() and log(x, 2) of the powers of two are within 3 ulps of base R", {
  skip_if_no_gpu()
  d <- p271_twos()
  want <- log2(d$x)
  expect_identical(want, as.double(d$e))
  two <- c(two = 2L)
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      a = log2(x), b = log(x, 2), c = log(x, 2L), n1 = log(x, base = 2), n3 = log(x, base = two)
    )))
    for (col in c("a", "b", "c", "n1", "n3")) {
      p271_expect_close(got[[col]], want, info = sprintf("%s (%s)", col, mode))
    }
    for (col in c("b", "c", "n1", "n3")) {
      expect_identical(got[[col]], got$a, info = sprintf("%s (%s)", col, mode))
    }
    got2 <- suppressMessages(collect(mutate(tbl_gpu(d, lazy = p271_modes[[mode]]),
                                            n2 = log(base = 2, x = x))))
    p271_expect_close(got2$n2, want, info = mode)
  }
})

test_that("exact powers across the whole double range are within 3 ulps of base R", {
  skip_if_no_gpu()
  tens <- data.frame(x = p271_all_tens())
  twos <- data.frame(x = p271_all_twos())
  for (mode in names(p271_modes)) {
    lazy <- p271_modes[[mode]]
    got10 <- p271_native(collect(mutate(tbl_gpu(tens, lazy = lazy),
                                        a = log10(x), b = log(x, 10))))
    p271_expect_close(got10$a, log10(tens$x), info = paste("log10", mode))
    p271_expect_close(got10$b, log10(tens$x), info = paste("log(x, 10)", mode))
    got2 <- p271_native(collect(mutate(tbl_gpu(twos, lazy = lazy),
                                       a = log2(x), b = log(x, 2))))
    p271_expect_close(got2$a, log2(twos$x), info = paste("log2", mode))
    p271_expect_close(got2$b, log2(twos$x), info = paste("log(x, 2)", mode))
  }
})

test_that("ordinary values across magnitudes are within 3 ulps of base R", {
  skip_if_no_gpu()
  set.seed(271)
  x <- c(1:2000, stats::runif(4000, 1, 10) * 10^sample(-300:300, 4000, replace = TRUE),
         stats::runif(2000), 10^(1:22) - 1, 10^(1:15) + 1, 1 / 3, pi, exp(1), 0.1, 8)
  d <- data.frame(x = x)
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      a = log10(x), b = log(x, 10), c = log2(x), f = log(x, 2)
    )))
    p271_expect_close(got$a, log10(x), info = paste("log10", mode))
    p271_expect_close(got$b, log10(x), info = paste("log(x, 10)", mode))
    p271_expect_close(got$c, log2(x), info = paste("log2", mode))
    p271_expect_close(got$f, log2(x), info = paste("log(x, 2)", mode))
  }
})

test_that("values near 1, where the quotient is furthest from R, are within 3 ulps", {
  skip_if_no_gpu()
  # |log10(x)| is small there, so the quotient's relative error is the most
  # ulps; the first eight are the worst inputs found in 10^6 placed at the top
  # of each result binade (3 ulps for log10(), 2 for log2())
  set.seed(2712)
  x <- c(1.0692393868584531, 1.1486337839398164, 0.75492759962803191,
         1.0719285026439525, 0.76903519400778408, 0.70990770951685012,
         0.97879678805163495, 4.2878953418694435e+297,
         10^stats::runif(50000, -1, 1), 1 + (1:2000) * 2^-40, 1 - (1:2000) * 2^-40,
         1 + (1:500) * 2^-52, 1 - (1:500) * 2^-53)
  d <- data.frame(x = x)
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      a = log10(x), b = log(x, 10), c = log2(x), f = log(x, 2)
    )))
    p271_expect_close(got$a, log10(x), info = paste("log10", mode))
    p271_expect_close(got$b, log10(x), info = paste("log(x, 10)", mode))
    p271_expect_close(got$c, log2(x), info = paste("log2", mode), max_ulps = 2)
    p271_expect_close(got$f, log2(x), info = paste("log(x, 2)", mode), max_ulps = 2)
  }
})

test_that("powers computed with ^ or 1 / 10^k are within 3 ulps too", {
  skip_if_no_gpu()
  k <- -30:30
  x <- c(10^k, 10^as.double(k), 1 / 10^(1:30), 10^(23:308), 10^-(23:307), 2^(-60:60))
  d <- data.frame(x = x)
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(tbl_gpu(d, lazy = p271_modes[[mode]]),
                                      a = log10(x), b = log(x, 10), f = log2(x))))
    p271_expect_close(got$a, log10(x), info = mode)
    p271_expect_close(got$b, log10(x), info = mode)
    p271_expect_close(got$f, log2(x), info = mode)
  }
})

# --- 2. the help page's workarounds ------------------------------------------

test_that("round(log10(x)) and round(log2(x)) give base R's value at every power", {
  skip_if_no_gpu()
  tens <- p271_tens()
  twos <- p271_twos()
  for (mode in names(p271_modes)) {
    lazy <- p271_modes[[mode]]
    got <- p271_native(collect(mutate(tbl_gpu(tens, lazy = lazy),
                                      r = round(log10(x)), rb = round(log(x, 10)))))
    expect_identical(got$r, log10(tens$x), info = mode)
    expect_identical(got$rb, log10(tens$x), info = mode)
    got2 <- p271_native(collect(mutate(tbl_gpu(twos, lazy = lazy),
                                       r = round(log2(x)), rb = round(log(x, 2)))))
    expect_identical(got2$r, log2(twos$x), info = mode)
    expect_identical(got2$rb, log2(twos$x), info = mode)
    # comparing after round() keeps every power, as base R's == does
    p271_native({
      expect_identical(pull(filter(tbl_gpu(tens, lazy = lazy), round(log10(x)) == e), e),
                       0:22, info = mode)
      expect_identical(pull(filter(tbl_gpu(twos, lazy = lazy), round(log2(x)) == e), e),
                       0:60, info = mode)
    })
  }
  p271_both(tens, function(d) filter(d, round(log10(x)) == e))
  p271_both(twos, function(d) mutate(d, hit = round(log2(x)) == e))
})

test_that("dplyr::near() compares log10() and log2() with base R's answer at every power", {
  skip_if_no_gpu()
  tens <- p271_tens()
  twos <- p271_twos()
  for (mode in names(p271_modes)) {
    lazy <- p271_modes[[mode]]
    got <- p271_native(collect(mutate(tbl_gpu(tens, lazy = lazy),
                                      n = dplyr::near(log10(x), e))))
    expect_identical(got$n, dplyr::near(log10(tens$x), tens$e), info = mode)
    expect_true(all(got$n), info = mode)
    got2 <- p271_native(collect(mutate(tbl_gpu(twos, lazy = lazy),
                                       n = dplyr::near(log2(x), e))))
    expect_identical(got2$n, dplyr::near(log2(twos$x), twos$e), info = mode)
    expect_true(all(got2$n), info = mode)
    p271_native({
      expect_identical(pull(filter(tbl_gpu(tens, lazy = lazy), dplyr::near(log10(x), 3)), e),
                       3L, info = mode)
      expect_identical(pull(filter(tbl_gpu(tens, lazy = lazy), dplyr::near(log10(x), e)), e),
                       0:22, info = mode)
    })
  }
  p271_both(tens, function(d) filter(d, dplyr::near(log10(x), e)))
  p271_both(twos, function(d) filter(d, dplyr::near(log2(x), e)))
})

test_that("floor(log10(x) + 1e-12) + 1 counts digits like base R", {
  skip_if_no_gpu()
  # the powers of ten and of two (whole numbers of 1 to 23 digits), and whole
  # numbers of up to 11 digits: those beside every power of ten up to 10^11
  # and a sample across the magnitudes. (The margin of 1e-12 is too large from
  # 12 digits on: 999999999999 would count 13.)
  set.seed(2713)
  k <- 0:10
  whole <- c(10^(0:22), 2^(0:60), 10^(0:11) - 1, 10^k + 1, 2 * 10^k - 1, 5 * 10^k,
             .Machine$integer.max, 123456789, 99999, 99999999998,
             floor(10^stats::runif(5000, 0, 11)))
  whole <- whole[whole >= 1]
  d <- data.frame(x = whole)
  want <- floor(log10(whole)) + 1  # base R's digit count (exact below 10^15)
  expect_identical(want, as.double(nchar(format(whole, scientific = FALSE, trim = TRUE))))
  ints <- data.frame(i = c(as.integer(10^(0:9)), as.integer(10^(1:9)) - 1L,
                           as.integer(10^(1:9)) + 1L, .Machine$integer.max, 7L))
  for (mode in names(p271_modes)) {
    lazy <- p271_modes[[mode]]
    got <- p271_native(collect(mutate(tbl_gpu(d, lazy = lazy),
                                      digits = floor(log10(x) + 1e-12) + 1)))
    expect_identical(got$digits, want, info = mode)
    got_i <- p271_native(collect(mutate(tbl_gpu(ints, lazy = lazy),
                                        digits = floor(log10(i) + 1e-12) + 1)))
    expect_identical(got_i$digits, floor(log10(ints$i)) + 1, info = mode)
  }
  p271_both(d, function(t) mutate(t, digits = floor(log10(x) + 1e-12) + 1))
})

# --- 3. edge cases -----------------------------------------------------------

test_that("0, negatives, NA, NaN and Inf give base R's values; subnormals within 3 ulps", {
  skip_if_no_gpu()
  d <- data.frame(x = c(0, -0, -1, -Inf, Inf, NA, NaN, 1e-310, 2^-1074, 2^-1022, 1e-320,
                        .Machine$double.xmax, 1e-5, 0.001))
  want10 <- suppressWarnings(log10(d$x))
  want2 <- suppressWarnings(log2(d$x))
  specials <- 1:7
  for (mode in names(p271_modes)) {
    got <- suppressWarnings(p271_native(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      a = log10(x), b = log2(x), c = log(x, 10), f = log(x, 2)
    ))))
    # NA and NaN keep their places (identical() tells them apart)
    expect_identical(got$a[specials], want10[specials], info = mode)
    expect_identical(got$b[specials], want2[specials], info = mode)
    expect_identical(got$c[specials], want10[specials], info = mode)
    expect_identical(got$f[specials], want2[specials], info = mode)
    rest <- -specials
    p271_expect_close(got$a[rest], want10[rest], info = paste("log10", mode))
    p271_expect_close(got$b[rest], want2[rest], info = paste("log2", mode))
    p271_expect_close(got$c[rest], want10[rest], info = paste("log(x, 10)", mode))
    p271_expect_close(got$f[rest], want2[rest], info = paste("log(x, 2)", mode))
  }
  suppressWarnings(p271_both(d, function(t) mutate(t, a = log10(x), b = log2(x))))
})

test_that("log10() and log2() of a negative value warn exactly as log() does on the GPU", {
  skip_if_no_gpu()
  d <- data.frame(x = c(-1, 10, 100))
  warns <- function(pipeline, lazy) {
    out <- character()
    withCallingHandlers(
      collect(pipeline(tbl_gpu(d, lazy = lazy))),
      warning = function(w) {
        out <<- c(out, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    )
    out
  }
  for (mode in names(p271_modes)) {
    lazy <- p271_modes[[mode]]
    ref <- warns(function(t) mutate(t, y = log(x)), lazy)
    # the count, not the text: a warning may name the expression
    for (e in c("log10(x)", "log2(x)", "log(x, 10)", "log(x, 2)")) {
      pipeline <- function(t) mutate(t, y = !!rlang::parse_expr(e))
      expect_identical(length(warns(pipeline, lazy)), length(ref), info = paste(e, mode))
    }
  }
})

test_that("integer and logical columns are promoted to double, within 3 ulps", {
  skip_if_no_gpu()
  d <- data.frame(
    i = c(as.integer(10^(0:9)), NA, 0L),
    j = c(as.integer(2^(0:10)), NA),
    b = c(TRUE, FALSE, NA, TRUE, TRUE, FALSE, TRUE, NA, TRUE, FALSE, TRUE, TRUE)
  )
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      a = log10(i), c = log(i, 10L), f = log2(j), h = log2(b), k = log10(b)
    )))
    p271_expect_close(got$a, log10(d$i), info = mode)
    p271_expect_close(got$c, log10(d$i), info = mode)
    p271_expect_close(got$f, log2(d$j), info = mode)
    expect_identical(got$h, log2(d$b), info = mode)  # 0, -Inf and NA only
    expect_identical(got$k, log10(d$b), info = mode)
  }
  neg <- data.frame(i = c(-5L, 1000L, NA), b = c(TRUE, FALSE, NA))
  suppressWarnings(p271_both(neg, function(t) mutate(t, a = log10(i), f = log2(b), c = log(i, 2))))
})

test_that("an integer64 column keeps bit64's log10()/log2() results", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  x <- bit64::as.integer64(c("1000", "9007199254740993", "1000000000000000000", NA, "0", "1024"))
  d <- tibble::tibble(x = x)
  for (mode in names(p271_modes)) {
    got <- suppressMessages(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      a = log10(x), b = log2(x), c = log(x, 10), f = log(x, 2)
    )))
    expect_identical(got$a, log10(x), info = mode)
    expect_identical(got$b, log2(x), info = mode)
    expect_identical(got$c, log(x, 10), info = mode)
    expect_identical(got$f, log(x, 2), info = mode)
  }
})

test_that("other constant bases, a column base, log() and log1p() are unchanged", {
  skip_if_no_gpu()
  d <- data.frame(
    x = c(1, 3, 9, 27, 81, 243, 5, 25, 125, 625, 2, 7.5, 10, 100, NA),
    b = c(3, 3, 10, 2, 10, 3, 5, 10, 5, 2, 2, 10, 10, 10, 2)
  )
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      l3 = log(x, 3), l5 = log(x, base = 5), l3i = log(x, 3L)
    )))
    expect_identical(got$l3, log(d$x, 3), info = mode)
    expect_identical(got$l5, log(d$x, 5), info = mode)
    expect_identical(got$l3i, log(d$x, 3L), info = mode)
    # a column as the base runs in dplyr: R's logbase() per element
    got_b <- suppressMessages(collect(mutate(tbl_gpu(d, lazy = p271_modes[[mode]]),
                                             lb = log(x, b))))
    expect_identical(got_b$lb, log(d$x, d$b), info = mode)
  }
  p271_both(d, function(t) {
    mutate(t, l = log(x), l1 = log1p(x), le = log(x, exp(1)), lb = log(x, b), l3 = log(x, 3))
  })
})

test_that("log10() and log2() through across() and mutate_at() match the plain call", {
  skip_if_no_gpu()
  d <- p271_tens()
  twos <- p271_twos()
  for (mode in names(p271_modes)) {
    lazy <- p271_modes[[mode]]
    plain <- p271_native(collect(mutate(tbl_gpu(d, lazy = lazy), y = log10(x))))$y
    plain2 <- p271_native(collect(mutate(tbl_gpu(twos, lazy = lazy), y = log2(x))))$y
    got <- p271_native(collect(mutate(tbl_gpu(d, lazy = lazy), across(x, list(t = log10)))))
    expect_identical(got$x_t, plain, info = mode)
    got_w <- p271_native(collect(mutate(tbl_gpu(twos, lazy = lazy), across(x, list(w = log2)))))
    expect_identical(got_w$x_w, plain2, info = mode)
    got2 <- p271_native(collect(mutate_at(tbl_gpu(d, lazy = lazy), dplyr::vars(x), log, base = 10)))
    expect_identical(got2$x, plain, info = mode)
    p271_expect_close(plain, log10(d$x), info = mode)
  }
})

test_that("log10() inside summarise(), filter(), arrange(), grouped mutate() and windows matches dplyr", {
  skip_if_no_gpu()
  tens <- p271_tens()
  # the oracle compares values with a tolerance, so these check the lowering
  # path of each verb, not the last bit
  p271_native(p271_both(tens, function(d) {
    summarise(group_by(d, g), s = sum(log10(x)), top = max(log10(x)), n2 = sum(log2(x)),
              hits = sum(round(log10(x)) == e))
  }))
  p271_native(p271_both(tens, function(d) {
    summarise(d, s = sum(log10(x)), m = mean(log(x, 10)), digits = sum(round(log10(x))))
  }))
  p271_native(p271_both(tens, function(d) filter(d, log10(x) > 4.5, log2(x) < 60)))
  near <- data.frame(x = c(999, 1000.5, 1001, 1e6 + 7, 999999, 1e9 + 3, 999999999, 100.5, 99))
  p271_both(near, function(d) arrange(d, floor(log10(x)), desc(x)))
  p271_both(near, function(d) arrange(d, desc(floor(log2(x))), x))
  p271_native(p271_both(tens, function(d) {
    mutate(group_by(d, g), l = log10(x), r = round(log10(x)) == e, l2 = log(x, 2))
  }))
  p271_native(p271_both(tens, function(d) {
    mutate(group_by(d, g), prev = dplyr::lag(log10(x)), cs = cumsum(log10(x)),
           rk = dplyr::min_rank(log10(x)))
  }))
  p271_native(p271_both(tens, function(d) {
    mutate(d, cs = cumsum(log2(x)), nxt = dplyr::lead(log10(x)))
  }))
})

test_that("log10() and log2() nested in larger expressions match dplyr", {
  skip_if_no_gpu()
  tens <- p271_tens()
  p271_native(p271_both(tens, function(d) {
    mutate(d, y = e + log10(x) * 2, w = log2(x / x * 8), v = log10(log10(x) + 1),
           z = g + log(x, 10) * e)
  }))
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(tbl_gpu(tens, lazy = p271_modes[[mode]]),
                                      y = e + log10(x) * 2)))
    expect_lte(max(abs(got$y - (tens$e + log10(tens$x) * 2))), 1e-13)
  }
})

test_that("zero rows give a double column, like dplyr", {
  skip_if_no_gpu()
  d <- data.frame(x = double(), i = integer())
  p271_both(d, function(t) mutate(t, a = log10(x), b = log2(i), c = log(x, 10), f = log(i, 2)))
  p271_both(d, function(t) filter(t, log10(x) > 1))
})

test_that("a character or factor argument raises dplyr's error", {
  skip_if_no_gpu()
  d <- data.frame(s = c("a", "b"), f = factor(c("u", "v")), stringsAsFactors = FALSE)
  err_of <- function(x, pipeline) {
    tryCatch(suppressWarnings(suppressMessages({
      collect(pipeline(x))
      NULL
    })), error = function(e) e)
  }
  pipelines <- list(
    function(t) mutate(t, y = log10(s)),
    function(t) mutate(t, y = log(s, 10)),
    function(t) mutate(t, y = log2(f)),
    function(t) mutate(t, y = log(f, 2))
  )
  for (pipeline in pipelines) {
    cpu <- err_of(tibble::as_tibble(d), pipeline)
    expect_s3_class(cpu, "error")
    for (mode in names(p271_modes)) {
      gpu <- err_of(tbl_gpu(d, lazy = p271_modes[[mode]]), pipeline)
      expect_s3_class(gpu, "error")
      expect_identical(class(gpu), class(cpu), info = mode)
      expect_identical(conditionMessage(gpu$parent %||% gpu), conditionMessage(cpu$parent %||% cpu),
                       info = mode)
    }
  }
})

# --- 4. help page, NEWS and the perf benchmark --------------------------------

p271_read <- function(...) {
  skip_if_no_source_tree()
  f <- testthat::test_path("..", "..", ...)
  skip_if_not(file.exists(f), paste(file.path(...), "not available in this test context"))
  paste(readLines(f, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
}

# Rd text with markup and line breaks removed, so a check doesn't depend on
# where roxygen wraps a line.
p271_flat <- function(txt) {
  txt <- gsub("\\\\(code|emph|link)\\{", "", txt)
  txt <- gsub("[{}]", "", txt)
  txt <- gsub("\\\\%", "%", txt)
  gsub("\\s+", " ", txt)
}

test_that("?mutate.tbl_gpu documents the last-bit difference and the workarounds", {
  rd <- p271_flat(p271_read("man", "mutate.tbl_gpu.Rd"))
  # the four calls, the difference and its two visible symptoms
  for (s in c("log10()", "log2()", "log(x, 10)", "log(x, 2)", "log10(1000) == 3",
              "floor(log10(x))")) {
    expect_true(grepl(s, rd, fixed = TRUE), label = paste("help page mentions", s))
  }
  # text only the new item has: how they are computed, why, the bound, and
  # that floor() and ceiling() can be one off in either direction (floor() low
  # at 1000 and 2^-29, ceiling() high at 0.1 and 2^29)
  for (s in c("log(x) / log(base)", "deliberate choice for speed", "1e-15",
              "ceiling(log10(x))", "floor(log2(x))")) {
    expect_true(grepl(s, rd, fixed = TRUE), label = paste("help page says", s))
  }
  # the workarounds pinned by the tests above, and the digit count's limit
  for (s in c("round(log10(x))", "round(log2(x))", "near(log10(x)",
              "floor(log10(x) + 1e-12) + 1", "11 digits")) {
    expect_true(grepl(s, rd, fixed = TRUE), label = paste("help page shows", s))
  }
})

test_that("NEWS.md has a bullet for #271 under the development version", {
  news <- p271_read("NEWS.md")
  dev <- strsplit(news, "\n# ", fixed = TRUE)[[1]][1]
  expect_match(dev, "development version", fixed = TRUE)
  bullets <- regmatches(dev, gregexpr("\n\\* [^\n]*(\n  [^\n]*)*", dev))[[1]]
  hit <- bullets[grepl("(#271)", bullets, fixed = TRUE)]
  expect_length(hit, 1)
  expect_match(hit, "log10()", fixed = TRUE)
})

test_that("the perf gate has a benchmark that calls log10()", {
  src <- p271_read("tests", "testthat", "test-perf-regression.R")
  exprs <- parse(text = src, keep.source = FALSE)
  # the parts of a call, without empty arguments (`x[, 1]`)
  parts <- function(e) {
    l <- as.list(e)
    l[vapply(seq_along(l), function(i) !identical(l[[i]], quote(expr = )), logical(1))]
  }
  calls_log10 <- function(e) {
    if (is.call(e)) {
      if (identical(e[[1]], as.name("log10"))) return(TRUE)
      return(any(vapply(parts(e), calls_log10, logical(1))))
    }
    FALSE
  }
  # the ids of expect_no_perf_regression() calls whose timed function calls log10()
  ids <- character()
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1]], as.name("expect_no_perf_regression")) && length(e) >= 3 &&
        calls_log10(e[[3]])) {
      ids <<- c(ids, as.character(e[[2]]))
    }
    for (a in parts(e)[-1]) walk(a)
  }
  for (e in exprs) walk(e)
  expect_gte(length(ids), 1)
  expect_true(any(grepl("log10", ids, fixed = TRUE)), label = "a benchmark id names log10")
})
