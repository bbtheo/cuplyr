# Acceptance tests for #271: log10(), log2(), log(x, 10) and log(x, 2) on a
# tbl_gpu give base R's result for exact powers.
#
# Contract (base R 4.x, dplyr 1.2.1): log10(x) and log2(x) call the C
# library's log10()/log2(), and log(x, base) does too when `base` is 10 or 2
# (R's logbase()), so log10(1000) == 3 and floor(log10(x)) counts digits.
# Every other constant base is log(x) / log(base), as before. A negative x is
# NaN (dplyr warns "NaNs produced"; the GPU path does not warn for log(), and
# log10()/log2() behave like log() there), NA stays NA and NaN stays NaN. An
# integer64 column keeps bit64's own methods.
#
# The powers are compared with identical(), never with a tolerance, and run
# with cuplyr.fallback = "error": the answer has to come from the GPU.

p271_modes <- c(eager = FALSE, lazy = TRUE)

p271_tens <- function() data.frame(e = 0:22, x = 10^(0:22), g = (0:22) %% 3)
p271_twos <- function() data.frame(e = 0:60, x = 2^(0:60), g = (0:60) %% 3)

# Every exact power of ten a double can hold as R parses it ("1e-310" is the
# correctly rounded value), and every power of two, subnormals included.
p271_all_tens <- function() as.numeric(paste0("1e", -323:308))
p271_all_twos <- function() 2^(-1074:1023)

p271_native <- function(code) {
  withr::with_options(list(cuplyr.fallback = "error"), code)
}

p271_both <- function(df, pipeline, ...) {
  expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

# Distance in units in the last place of `want`.
p271_ulps <- function(got, want) {
  out <- abs(got - want) / 2^(floor(log2(abs(want))) - 52)
  out[got == want] <- 0
  out
}

test_that("log10() and log(x, 10) of 10^(0:22) equal base R exactly", {
  skip_if_no_gpu()
  d <- p271_tens()
  want <- log10(d$x)
  expect_identical(want, as.double(d$e))  # base R's own contract
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      a = log10(x), b = log(x, 10), c = log(x, 10L), n1 = log(x, base = 10)
    )))
    for (col in c("a", "b", "c", "n1")) {
      expect_identical(got[[col]], want, info = sprintf("%s (%s)", col, mode))
    }
    # the base named first: exact whichever route it takes
    got2 <- suppressMessages(collect(mutate(tbl_gpu(d, lazy = p271_modes[[mode]]),
                                            n2 = log(base = 10, x = x))))
    expect_identical(got2$n2, want, info = mode)
  }
})

test_that("log2() and log(x, 2) of 2^(0:60) equal base R exactly", {
  skip_if_no_gpu()
  d <- p271_twos()
  want <- log2(d$x)
  expect_identical(want, as.double(d$e))
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      a = log2(x), b = log(x, 2), c = log(x, 2L), n1 = log(x, base = 2)
    )))
    for (col in c("a", "b", "c", "n1")) {
      expect_identical(got[[col]], want, info = sprintf("%s (%s)", col, mode))
    }
    got2 <- suppressMessages(collect(mutate(tbl_gpu(d, lazy = p271_modes[[mode]]),
                                            n2 = log(base = 2, x = x))))
    expect_identical(got2$n2, want, info = mode)
  }
})

test_that("filter() on log10(x) == e and log2(x) == e keeps every power", {
  skip_if_no_gpu()
  tens <- p271_tens()
  twos <- p271_twos()
  for (mode in names(p271_modes)) {
    lazy <- p271_modes[[mode]]
    p271_native({
      expect_identical(pull(filter(tbl_gpu(tens, lazy = lazy), log10(x) == e), e), 0:22,
                       info = mode)
      expect_identical(pull(filter(tbl_gpu(tens, lazy = lazy), log(x, 10) == e), e), 0:22,
                       info = mode)
      expect_identical(pull(filter(tbl_gpu(twos, lazy = lazy), log2(x) == e), e), 0:60,
                       info = mode)
      expect_identical(pull(filter(tbl_gpu(twos, lazy = lazy), log(x, 2) != e), e), integer(),
                       info = mode)
    })
  }
  p271_both(tens, function(d) filter(d, log10(x) == e))
  p271_both(twos, function(d) filter(d, log2(x) == e))
})

test_that("floor(log10(x)) + 1 counts digits and comparisons match dplyr", {
  skip_if_no_gpu()
  tens <- p271_tens()
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(
      tbl_gpu(tens, lazy = p271_modes[[mode]]),
      digits = floor(log10(x)) + 1, fl2 = floor(log2(x))
    )))
    expect_identical(got$digits, as.double(tens$e + 1), info = mode)
    expect_identical(got$fl2, floor(log2(tens$x)), info = mode)
  }
  p271_both(tens, function(d) {
    mutate(d, is_e = log10(x) == e, digits = floor(log10(x)) + 1, b = log(x, 10) == e)
  })
  p271_both(p271_twos(), function(d) {
    mutate(d, is_e = log2(x) == e, fl = floor(log2(x)), b = log(x, 2) == e)
  })
})

test_that("exact powers across the whole double range equal base R", {
  skip_if_no_gpu()
  tens <- data.frame(x = p271_all_tens())
  twos <- data.frame(x = p271_all_twos())
  for (mode in names(p271_modes)) {
    lazy <- p271_modes[[mode]]
    got10 <- p271_native(collect(mutate(tbl_gpu(tens, lazy = lazy),
                                        a = log10(x), b = log(x, 10))))
    expect_identical(got10$a, log10(tens$x), info = mode)
    expect_identical(got10$b, log10(tens$x), info = mode)
    got2 <- p271_native(collect(mutate(tbl_gpu(twos, lazy = lazy),
                                       a = log2(x), b = log(x, 2))))
    expect_identical(got2$a, log2(twos$x), info = mode)
    expect_identical(got2$b, log2(twos$x), info = mode)
  }
})

test_that("a named base of 10 or 2 is exact too (base R ignores the name)", {
  skip_if_no_gpu()
  d <- p271_tens()
  ten <- c(ten = 10)
  cfg <- c(base = 10, other = 3)
  two <- c(two = 2L)
  twos <- p271_twos()
  for (mode in names(p271_modes)) {
    lazy <- p271_modes[[mode]]
    got <- p271_native(collect(mutate(tbl_gpu(d, lazy = lazy),
                                      a = log(x, ten), b = log(x, cfg["base"]))))
    expect_identical(got$a, log10(d$x), info = mode)
    expect_identical(got$b, log10(d$x), info = mode)
    got2 <- p271_native(collect(mutate(tbl_gpu(twos, lazy = lazy), a = log(x, base = two))))
    expect_identical(got2$a, log2(twos$x), info = mode)
  }
})

test_that("powers computed with ^ or 1 / 10^k are exact too, not only parsed ones", {
  skip_if_no_gpu()
  k <- -30:30
  x <- c(10^k, 10^as.double(k), 1 / 10^(1:30), 10^(23:308), 10^-(23:307), 2^(-60:60))
  d <- data.frame(x = x)
  want10 <- log10(x)
  want2 <- log2(x)
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(tbl_gpu(d, lazy = p271_modes[[mode]]),
                                      a = log10(x), b = log(x, 10), f = log2(x),
                                      digits = floor(log10(x)) + 1)))
    # the powers of ten for log10(), the powers of two for log2()
    pow10 <- seq_len(length(x) - 121L)
    pow2 <- x %in% 2^(-60:60)
    expect_identical(got$a[pow10], want10[pow10], info = mode)
    expect_identical(got$b[pow10], want10[pow10], info = mode)
    expect_identical(got$digits, floor(want10) + 1, info = mode)
    expect_identical(got$f[pow2], want2[pow2], info = mode)
  }
})

test_that("0, negatives, NA, NaN, Inf and subnormal powers give base R's values", {
  skip_if_no_gpu()
  d <- data.frame(x = c(0, -0, -1, -Inf, Inf, NA, NaN, 1e-310, 2^-1074, 2^-1022,
                        .Machine$double.xmax, 1e-5, 0.001))
  want10 <- suppressWarnings(log10(d$x))
  want2 <- suppressWarnings(log2(d$x))
  for (mode in names(p271_modes)) {
    got <- suppressWarnings(p271_native(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      a = log10(x), b = log2(x), c = log(x, 10), f = log(x, 2)
    ))))
    # NA and NaN keep their places (identical() tells them apart)
    specials <- 1:7
    expect_identical(got$a[specials], want10[specials], info = mode)
    expect_identical(got$b[specials], want2[specials], info = mode)
    expect_identical(got$c[specials], want10[specials], info = mode)
    expect_identical(got$f[specials], want2[specials], info = mode)
    # 1e-310 is a subnormal power of ten, 2^-1074 and 2^-1022 powers of two
    expect_identical(got$a[c(8, 12, 13)], want10[c(8, 12, 13)], info = mode)
    expect_identical(got$b[9:10], want2[9:10], info = mode)
    expect_identical(got$b[11], want2[11], info = mode)  # 1024 exactly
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
    expect_identical(length(warns(function(t) mutate(t, y = log10(x)), lazy)), length(ref),
                     info = mode)
    expect_identical(length(warns(function(t) mutate(t, y = log2(x)), lazy)), length(ref),
                     info = mode)
    expect_identical(length(warns(function(t) mutate(t, y = log(x, 10)), lazy)), length(ref),
                     info = mode)
  }
})

test_that("integer and logical columns are promoted to double, exact for powers", {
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
    expect_identical(got$a, log10(d$i), info = mode)
    expect_identical(got$c, log10(d$i), info = mode)
    expect_identical(got$f, log2(d$j), info = mode)
    expect_identical(got$h, log2(d$b), info = mode)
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
    # a column as the base: R's logbase() per element (log10 where b is 10)
    got_b <- suppressMessages(collect(mutate(tbl_gpu(d, lazy = p271_modes[[mode]]),
                                             lb = log(x, b))))
    expect_identical(got_b$lb, log(d$x, d$b), info = mode)
  }
  p271_both(d, function(t) {
    mutate(t, l = log(x), l1 = log1p(x), le = log(x, exp(1)), lb = log(x, b), l3 = log(x, 3))
  })
})

test_that("log10() and log2() through across() and mutate_at() are exact", {
  skip_if_no_gpu()
  d <- p271_tens()
  twos <- p271_twos()
  for (mode in names(p271_modes)) {
    lazy <- p271_modes[[mode]]
    got <- p271_native(collect(mutate(tbl_gpu(d, lazy = lazy), across(x, list(t = log10)))))
    expect_identical(got$x_t, log10(d$x), info = mode)
    got_w <- p271_native(collect(mutate(tbl_gpu(twos, lazy = lazy), across(x, list(w = log2)))))
    expect_identical(got_w$x_w, log2(twos$x), info = mode)
    got2 <- p271_native(collect(mutate_at(tbl_gpu(d, lazy = lazy), dplyr::vars(x), log, base = 10)))
    expect_identical(got2$x, log10(d$x), info = mode)
  }
})

test_that("log10() inside summarise(), arrange(), grouped mutate() and windows matches dplyr", {
  skip_if_no_gpu()
  tens <- p271_tens()
  # every check here but arrange() of a computed key runs on the GPU
  p271_native(p271_both(tens, function(d) {
    summarise(group_by(d, g), all_e = all(log10(x) == e), digits = sum(floor(log10(x))),
              top = max(log10(x)), n2 = sum(floor(log2(x))))
  }))
  p271_native(p271_both(tens, function(d) {
    summarise(d, digits = sum(floor(log10(x))), hits = sum(log10(x) == e))
  }))
  near <- data.frame(x = c(999, 1000, 1001, 1e6, 999999, 1e9, 999999999, 100, 99))
  p271_both(near, function(d) arrange(d, floor(log10(x)), desc(x)))
  p271_both(near, function(d) arrange(d, desc(floor(log2(x))), x))
  # arrange() of a computed key is dplyr's on the CPU; the same order from a
  # key computed on the GPU first
  want <- dplyr::arrange(near, floor(log10(x)), desc(x))$x
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(arrange(
      mutate(tbl_gpu(near, lazy = p271_modes[[mode]]), k = floor(log10(x))), k, desc(x)
    )))
    expect_identical(got$x, want, info = mode)
  }
  p271_native(p271_both(tens, function(d) {
    mutate(group_by(d, g), l = log10(x), hit = l == e, fl = floor(log10(x)))
  }))
  p271_native(p271_both(tens, function(d) {
    mutate(group_by(d, g), prev_hit = dplyr::lag(log10(x)) == dplyr::lag(e),
           cs = cumsum(floor(log10(x))), rk = dplyr::min_rank(floor(log10(x))))
  }))
  p271_native(p271_both(tens, function(d) {
    mutate(d, cs = cumsum(floor(log10(x))), nxt = dplyr::lead(log10(x)) == dplyr::lead(e))
  }))
})

test_that("log10() and log2() nested in larger expressions stay exact", {
  skip_if_no_gpu()
  tens <- p271_tens()
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(
      tbl_gpu(tens, lazy = p271_modes[[mode]]),
      y = e + log10(x) * 2, z = log10(x * 1) == e, w = log2(x / x * 8),
      v = floor(log10(log10(x) + 1))
    )))
    expect_identical(got$y, tens$e + log10(tens$x) * 2, info = mode)
    expect_identical(got$z, rep(TRUE, 23), info = mode)
    expect_identical(got$w, rep(3, 23), info = mode)
    # log10(1e9) + 1 is 10, an exact power again
    expect_identical(got$v, floor(log10(log10(tens$x) + 1)), info = mode)
  }
})

test_that("zero rows give a double column, like dplyr", {
  skip_if_no_gpu()
  d <- data.frame(x = double(), i = integer())
  p271_both(d, function(t) mutate(t, a = log10(x), b = log2(i), c = log(x, 10), f = log(i, 2)))
  p271_both(d, function(t) filter(t, log10(x) > 1))
})

test_that("non-powers are never further from base R than log(x) / log(base)", {
  skip_if_no_gpu()
  set.seed(271)
  x <- c(1:2000, stats::runif(2000, 1, 10) * 10^sample(-300:300, 2000, replace = TRUE),
         stats::runif(500))
  d <- data.frame(x = x)
  for (mode in names(p271_modes)) {
    got <- p271_native(collect(mutate(
      tbl_gpu(d, lazy = p271_modes[[mode]]),
      t = log10(x), q10 = log(x) / log(10), w = log2(x), q2 = log(x) / log(2)
    )))
    want10 <- log10(x)
    want2 <- log2(x)
    expect_true(all(p271_ulps(got$t, want10) <= p271_ulps(got$q10, want10)), info = mode)
    expect_true(all(p271_ulps(got$w, want2) <= p271_ulps(got$q2, want2)), info = mode)
    expect_lte(max(p271_ulps(got$t, want10)), 4)
    expect_lte(max(p271_ulps(got$w, want2)), 4)
  }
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

test_that("log10() and log2() hold at most four double columns of GPU memory", {
  skip_if_no_gpu()
  # The quotient alone allocated one output column. The exact route needs a few
  # temporaries, but not one live column per step: at most four FLOAT64 columns
  # of x's size at once (round()'s budget), whatever x's type and NAs.
  n <- 1e6
  slack <- 1024^2  # the power table, null masks and cudf's small scratch
  set.seed(2711)
  x_na <- runif(n, 0, 1e6)
  x_na[sample.int(n, n / 10)] <- NA
  inputs <- list(
    double = data.frame(x = runif(n, 0, 1e6)),
    double_na = data.frame(x = x_na),
    integer = data.frame(x = sample.int(1e6L, n, replace = TRUE))
  )
  measure <- function(g, pipeline) {
    run <- function() {
      res <- pipeline(g)
      if (identical(.subset2(g, "exec_mode"), "lazy")) res <- compute(res)
      gpu_sync()
      res
    }
    invisible(run())  # first-use state is not counted
    gc(verbose = FALSE)
    tr <- gpu_alloc_tracking(run())
    tr$peak_bytes
  }
  for (nm in names(inputs)) {
    for (lazy in c(FALSE, TRUE)) {
      g <- tbl_gpu(inputs[[nm]], lazy = lazy)
      for (fn in c("log10", "log2")) {
        e <- rlang::call2(fn, rlang::sym("x"))
        peak <- measure(g, function(t) mutate(t, y = !!e))
        expect_gt(peak, 0)  # the measurement saw the work
        expect_lte(peak, 4 * 8 * n + slack,
                   label = sprintf("peak bytes of %s(x), %s x, lazy = %s", fn, nm, lazy))
      }
    }
  }
})
