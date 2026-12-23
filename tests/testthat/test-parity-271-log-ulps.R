# #271: log10(), log2(), log(x, 10) and log(x, 2) on a tbl_gpu, and how far they may
# be from base R.
#
# The GPU computes them as log(x) / log(base), one fused expression, because it is
# fast. Base R calls the C library's log10()/log2(), which are exact at the exact
# powers, so the last bit can differ: log10(10^k) is one unit low for k = 3, 6, 9,
# 12, 13, 15, 18 and 21, so log10(1000) == 3 is FALSE and floor(log10(1000)) is 2.
# ?mutate.tbl_gpu documents this and shows code that does not depend on it.
#
# Pinned here: the distance from base R (at most 3 units in the last place; the
# most measured is 3 for log10(), mostly near 1, and 2 for log2()), every
# workaround of the help page, the edge cases, the help page and NEWS text, and
# that the perf gate calls log10().

p271_tens <- function() data.frame(e = 0:22, x = 10^(0:22), g = (0:22) %% 3)
p271_twos <- function() data.frame(e = 0:60, x = 2^(0:60), g = (0:60) %% 3)

p271_native <- function(code) {
  withr::with_options(list(cuplyr.fallback = "error"), code)
}

# mutate(d, ...) on the GPU and collected: list(eager =, lazy =). A CPU fallback is
# an error unless `.native` is FALSE.
p271_mutate <- function(d, ..., .native = TRUE) {
  dots <- rlang::enquos(...)
  withr::local_options(cuplyr.fallback = if (.native) "error" else "silent")
  lapply(c(eager = FALSE, lazy = TRUE), function(lazy) {
    collect(mutate(tbl_gpu(d, lazy = lazy), !!!dots))
  })
}

# Distance in units in the last place of `want` (a normal double's ulp; for
# a subnormal `want` this overstates the distance, which only makes the bound
# stricter). Equal values, and NA/NaN in the same place, are 0.
p271_ulps <- function(got, want) {
  out <- abs(got - want) / 2^(floor(log2(abs(want))) - 52)
  out[(!is.na(got) & !is.na(want) & got == want) | (is.na(got) & is.na(want))] <- 0
  out
}

# Columns `cols` of p271_mutate()'s `results` are `want`, up to `max_ulps` (3 ulps
# is a relative difference of at most 6.7e-16). `rows`: compare only these.
p271_expect_close <- function(results, cols, want, max_ulps = 3, rows = seq_along(want)) {
  want <- want[rows]
  for (mode in names(results)) {
    for (col in cols) {
      got <- results[[mode]][[col]][rows]
      info <- sprintf("%s (%s)", col, mode)
      expect_identical(typeof(got), "double", info = info)
      expect_identical(is.na(got), is.na(want), info = info)
      expect_identical(is.nan(got), is.nan(want), info = info)
      ulps <- p271_ulps(got, want)
      expect_true(all(!is.na(ulps)), info = info)
      expect_lte(max(ulps, 0), max_ulps, label = paste("max ulps,", info))
      diff <- !is.na(got) & !is.na(want) & got != want
      rel <- abs(got[diff] - want[diff]) / abs(want[diff])
      expect_true(all(is.finite(rel)), info = info)
      expect_lte(max(rel, 0), 1e-15, label = paste("max relative difference,", info))
    }
  }
}

# The same, identical.
p271_expect_exact <- function(results, cols, want, rows = seq_along(want)) {
  for (mode in names(results)) {
    for (col in cols) {
      expect_identical(results[[mode]][[col]][rows], want[rows],
                       info = sprintf("%s (%s)", col, mode))
    }
  }
}

# --- distance from base R -------------------------------------------------------

test_that("log10() and log(x, 10) of the powers of ten are within 3 ulps of base R", {
  skip_if_no_gpu()
  d <- p271_tens()
  expect_identical(log10(d$x), as.double(d$e))  # base R's own contract
  ten <- c(ten = 10)
  got <- p271_mutate(d, a = log10(x), b = log(x, 10), c = log(x, 10L), n1 = log(x, base = 10),
                     n3 = log(x, ten))
  p271_expect_close(got, "a", log10(d$x))
  # every spelling of base 10 is the same computation
  p271_expect_exact(got, c("b", "c", "n1", "n3"), got$eager$a)
  expect_identical(got$lazy$a, got$eager$a)
  # the base named first runs in dplyr; R's value, within the bound anyway
  p271_expect_close(p271_mutate(d, n2 = log(base = 10, x = x), .native = FALSE), "n2", log10(d$x))
})

test_that("log2() and log(x, 2) of the powers of two are within 3 ulps of base R", {
  skip_if_no_gpu()
  d <- p271_twos()
  expect_identical(log2(d$x), as.double(d$e))
  two <- c(two = 2L)
  got <- p271_mutate(d, a = log2(x), b = log(x, 2), c = log(x, 2L), n1 = log(x, base = 2),
                     n3 = log(x, base = two))
  p271_expect_close(got, "a", log2(d$x))
  p271_expect_exact(got, c("b", "c", "n1", "n3"), got$eager$a)
  expect_identical(got$lazy$a, got$eager$a)
  p271_expect_close(p271_mutate(d, n2 = log(base = 2, x = x), .native = FALSE), "n2", log2(d$x))
})

test_that("exact powers across the whole double range are within 3 ulps of base R", {
  skip_if_no_gpu()
  # every power of ten as R parses it ("1e-310" is the correctly rounded value),
  # and every power of two, subnormals included
  tens <- as.numeric(paste0("1e", -323:308))
  twos <- 2^(-1074:1023)
  p271_expect_close(p271_mutate(data.frame(x = tens), a = log10(x), b = log(x, 10)),
                    c("a", "b"), log10(tens))
  p271_expect_close(p271_mutate(data.frame(x = twos), a = log2(x), b = log(x, 2)),
                    c("a", "b"), log2(twos))
})

test_that("ordinary values across magnitudes are within 3 ulps of base R", {
  skip_if_no_gpu()
  set.seed(271)
  x <- c(1:2000, stats::runif(4000, 1, 10) * 10^sample(-300:300, 4000, replace = TRUE),
         stats::runif(2000), 10^(1:22) - 1, 10^(1:15) + 1, 1 / 3, pi, exp(1), 0.1, 8)
  got <- p271_mutate(data.frame(x = x), a = log10(x), b = log(x, 10), c = log2(x), f = log(x, 2))
  p271_expect_close(got, c("a", "b"), log10(x))
  p271_expect_close(got, c("c", "f"), log2(x))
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
  got <- p271_mutate(data.frame(x = x), a = log10(x), b = log(x, 10), c = log2(x), f = log(x, 2))
  p271_expect_close(got, c("a", "b"), log10(x))
  p271_expect_close(got, c("c", "f"), log2(x), max_ulps = 2)
})

test_that("powers computed with ^ or 1 / 10^k are within 3 ulps too", {
  skip_if_no_gpu()
  k <- -30:30
  x <- c(10^k, 10^as.double(k), 1 / 10^(1:30), 10^(23:308), 10^-(23:307), 2^(-60:60))
  got <- p271_mutate(data.frame(x = x), a = log10(x), b = log(x, 10), f = log2(x))
  p271_expect_close(got, c("a", "b"), log10(x))
  p271_expect_close(got, "f", log2(x))
})

# --- the help page's workarounds ------------------------------------------------

test_that("round(log10(x)) and round(log2(x)) give base R's value at every power", {
  skip_if_no_gpu()
  tens <- p271_tens()
  twos <- p271_twos()
  got <- p271_mutate(tens, r = round(log10(x)), rb = round(log(x, 10)))
  p271_expect_exact(got, c("r", "rb"), log10(tens$x))
  got <- p271_mutate(twos, r = round(log2(x)), rb = round(log(x, 2)))
  p271_expect_exact(got, c("r", "rb"), log2(twos$x))
  # comparing after round() keeps every power, as base R's == does
  expect_identical(nrow(filter(tens, round(log10(x)) == e)), 23L)
  expect_identical(nrow(filter(twos, round(log2(x)) == e)), 61L)
  expect_dplyr_native(tens, function(d) filter(d, round(log10(x)) == e))
  expect_dplyr_native(twos, function(d) filter(d, round(log2(x)) == e))
  expect_dplyr_both(twos, function(d) mutate(d, hit = round(log2(x)) == e))
})

test_that("dplyr::near() compares log10() and log2() with base R's answer at every power", {
  skip_if_no_gpu()
  tens <- p271_tens()
  twos <- p271_twos()
  p271_expect_exact(p271_mutate(tens, n = dplyr::near(log10(x), e)), "n", rep(TRUE, 23))
  p271_expect_exact(p271_mutate(twos, n = dplyr::near(log2(x), e)), "n", rep(TRUE, 61))
  expect_true(all(dplyr::near(log10(tens$x), tens$e), dplyr::near(log2(twos$x), twos$e)))
  expect_dplyr_native(tens, function(d) filter(d, dplyr::near(log10(x), 3)))
  expect_dplyr_native(tens, function(d) filter(d, dplyr::near(log10(x), e)))
  expect_dplyr_both(twos, function(d) filter(d, dplyr::near(log2(x), e)))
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
  p271_expect_exact(p271_mutate(d, digits = floor(log10(x) + 1e-12) + 1), "digits", want)
  ints <- data.frame(i = c(as.integer(10^(0:9)), as.integer(10^(1:9)) - 1L,
                           as.integer(10^(1:9)) + 1L, .Machine$integer.max, 7L))
  p271_expect_exact(p271_mutate(ints, digits = floor(log10(i) + 1e-12) + 1), "digits",
                    floor(log10(ints$i)) + 1)
  expect_dplyr_both(d, function(t) mutate(t, digits = floor(log10(x) + 1e-12) + 1))
})

# --- edge cases -----------------------------------------------------------------

test_that("0, negatives, NA, NaN and Inf give base R's values; subnormals within 3 ulps", {
  skip_if_no_gpu()
  d <- data.frame(x = c(0, -0, -1, -Inf, Inf, NA, NaN, 1e-310, 2^-1074, 2^-1022, 1e-320,
                        .Machine$double.xmax, 1e-5, 0.001))
  suppressWarnings({
    want10 <- log10(d$x)
    want2 <- log2(d$x)
    got <- p271_mutate(d, a = log10(x), b = log2(x), c = log(x, 10), f = log(x, 2))
  })
  # NA and NaN keep their places (identical() tells them apart)
  p271_expect_exact(got, c("a", "c"), want10, rows = 1:7)
  p271_expect_exact(got, c("b", "f"), want2, rows = 1:7)
  p271_expect_close(got, c("a", "c"), want10, rows = -(1:7))
  p271_expect_close(got, c("b", "f"), want2, rows = -(1:7))
  suppressWarnings(expect_dplyr_both(d, function(t) mutate(t, a = log10(x), b = log2(x))))
})

test_that("log10() and log2() of a negative value warn exactly as log() does on the GPU", {
  skip_if_no_gpu()
  d <- data.frame(x = c(-1, 10, 100))
  for (lazy in c(FALSE, TRUE)) {
    # the count, not the text: a warning may name the expression
    count <- function(e) {
      pipeline <- function(t) mutate(t, y = !!rlang::parse_expr(e))
      out <- outcome_of(tbl_gpu(d, lazy = lazy), pipeline)
      expect_s3_class(out$value, "data.frame")
      length(out$warnings)
    }
    for (e in c("log10(x)", "log2(x)", "log(x, 10)", "log(x, 2)")) {
      expect_identical(count(e), count("log(x)"), info = paste(e, "lazy:", lazy))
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
  got <- p271_mutate(d, a = log10(i), c = log(i, 10L), f = log2(j), h = log2(b), k = log10(b))
  p271_expect_close(got, c("a", "c"), log10(d$i))
  p271_expect_close(got, "f", log2(d$j))
  p271_expect_exact(got, c("h", "k"), log2(d$b))  # 0, -Inf and NA only
  neg <- data.frame(i = c(-5L, 1000L, NA), b = c(TRUE, FALSE, NA))
  suppressWarnings(expect_dplyr_both(neg, function(t) {
    mutate(t, a = log10(i), f = log2(b), c = log(i, 2))
  }))
})

test_that("an integer64 column keeps bit64's log10()/log2() results", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  x <- bit64::as.integer64(c("1000", "9007199254740993", "1000000000000000000", NA, "0", "1024"))
  got <- p271_mutate(tibble::tibble(x = x), a = log10(x), b = log2(x), c = log(x, 10),
                     f = log(x, 2), .native = FALSE)
  p271_expect_exact(got, "a", log10(x))
  p271_expect_exact(got, "b", log2(x))
  p271_expect_exact(got, "c", log(x, 10))
  p271_expect_exact(got, "f", log(x, 2))
})

test_that("other constant bases, a column base, log() and log1p() are unchanged", {
  skip_if_no_gpu()
  d <- data.frame(
    x = c(1, 3, 9, 27, 81, 243, 5, 25, 125, 625, 2, 7.5, 10, 100, NA),
    b = c(3, 3, 10, 2, 10, 3, 5, 10, 5, 2, 2, 10, 10, 10, 2)
  )
  got <- p271_mutate(d, l3 = log(x, 3), l5 = log(x, base = 5), l3i = log(x, 3L))
  p271_expect_exact(got, c("l3", "l3i"), log(d$x, 3))
  p271_expect_exact(got, "l5", log(d$x, 5))
  # a column as the base runs in dplyr: R's logbase() per element
  p271_expect_exact(p271_mutate(d, lb = log(x, b), .native = FALSE), "lb", log(d$x, d$b))
  expect_dplyr_both(d, function(t) {
    mutate(t, l = log(x), l1 = log1p(x), le = log(x, exp(1)), lb = log(x, b), l3 = log(x, 3))
  })
})

test_that("log10() and log2() through across() and mutate_at() match the plain call", {
  skip_if_no_gpu()
  tens <- p271_tens()
  twos <- p271_twos()
  plain <- p271_mutate(tens, y = log10(x))
  p271_expect_close(plain, "y", log10(tens$x))
  p271_expect_exact(p271_mutate(tens, across(x, list(t = log10))), "x_t", plain$eager$y)
  p271_expect_exact(p271_mutate(twos, across(x, list(w = log2))), "x_w",
                    p271_mutate(twos, y = log2(x))$eager$y)
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(tens, lazy = lazy)
    got <- p271_native(collect(mutate_at(gt, dplyr::vars(x), log, base = 10)))
    expect_identical(got$x, plain$eager$y, info = paste("lazy:", lazy))
  }
})

test_that("log10() inside summarise(), filter(), arrange(), grouped mutate() and windows matches dplyr", {
  skip_if_no_gpu()
  tens <- p271_tens()
  # the oracle compares values with a tolerance, so these check the lowering
  # path of each verb, not the last bit
  expect_dplyr_native(tens, function(d) {
    summarise(group_by(d, g), s = sum(log10(x)), top = max(log10(x)), n2 = sum(log2(x)),
              hits = sum(round(log10(x)) == e))
  })
  expect_dplyr_native(tens, function(d) {
    summarise(d, s = sum(log10(x)), m = mean(log(x, 10)), digits = sum(round(log10(x))))
  })
  expect_dplyr_native(tens, function(d) filter(d, log10(x) > 4.5, log2(x) < 60))
  near <- data.frame(x = c(999, 1000.5, 1001, 1e6 + 7, 999999, 1e9 + 3, 999999999, 100.5, 99))
  expect_dplyr_both(near, function(d) arrange(d, floor(log10(x)), desc(x)))
  expect_dplyr_both(near, function(d) arrange(d, desc(floor(log2(x))), x))
  expect_dplyr_native(tens, function(d) {
    mutate(group_by(d, g), l = log10(x), r = round(log10(x)) == e, l2 = log(x, 2))
  })
  expect_dplyr_native(tens, function(d) {
    mutate(group_by(d, g), prev = dplyr::lag(log10(x)), cs = cumsum(log10(x)),
           rk = dplyr::min_rank(log10(x)))
  })
  expect_dplyr_native(tens, function(d) {
    mutate(d, cs = cumsum(log2(x)), nxt = dplyr::lead(log10(x)))
  })
})

test_that("log10() and log2() nested in larger expressions match dplyr", {
  skip_if_no_gpu()
  tens <- p271_tens()
  expect_dplyr_native(tens, function(d) {
    mutate(d, y = e + log10(x) * 2, w = log2(x / x * 8), v = log10(log10(x) + 1),
           z = g + log(x, 10) * e)
  })
  for (got in p271_mutate(tens, y = e + log10(x) * 2)) {
    expect_lte(max(abs(got$y - (tens$e + log10(tens$x) * 2))), 1e-13)
  }
})

test_that("zero rows give a double column, like dplyr", {
  skip_if_no_gpu()
  d <- data.frame(x = double(), i = integer())
  expect_dplyr_both(d, function(t) {
    mutate(t, a = log10(x), b = log2(i), c = log(x, 10), f = log(i, 2))
  })
  expect_dplyr_both(d, function(t) filter(t, log10(x) > 1))
})

test_that("a character or factor argument raises dplyr's error", {
  skip_if_no_gpu()
  d <- data.frame(s = c("a", "b"), f = factor(c("u", "v")), stringsAsFactors = FALSE)
  expect_same_error_as_dplyr(d, function(t) mutate(t, y = log10(s)))
  expect_same_error_as_dplyr(d, function(t) mutate(t, y = log(s, 10)))
  expect_same_error_as_dplyr(d, function(t) mutate(t, y = log2(f)))
  expect_same_error_as_dplyr(d, function(t) mutate(t, y = log(f, 2)))
})

# --- help page, NEWS and the perf benchmark --------------------------------------

p271_read <- function(...) {
  skip_if_no_source_tree()
  f <- file.path(cuplyr_source_root(), ...)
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
  # how they are computed, why, the bound, and that floor() and ceiling() can be
  # one off in either direction (floor() low at 1000 and 2^-29, ceiling() high at
  # 0.1 and 2^29)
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
