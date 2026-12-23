# reframe(): quantile(), range() and single-value aggregations run on the GPU,
# other shapes give dplyr's result on the CPU. summarise()'s quantile() and
# median() are in test-F22-summarise-quantile.R.
#
# One documented divergence: dplyr keeps quantile()'s element names on the
# result column ("10%", "90%", ...), and the native reframe() drops them. A
# result the GPU made is compared with the oracle's names stripped; one that ran
# on the CPU, and a native summarise() (`keep_names`), keep them. Both sides
# start from a tibble: on a plain data.frame dplyr's `.by` drops the names
# itself.

f22_df <- function() {
  data.frame(
    g = c(2, 1, 2, 1, 3, 2, 1, 3),
    h = c("b", "a", "b", "b", "a", "a", "a", "a"),
    x = c(1.5, NA, 3.25, 4, 8, -2, 6.5, 0),
    i = c(7L, 3L, 1L, 9L, 4L, 2L, 5L, 8L),
    s = c("q", "b", "z", "a", "m", "c", "y", "d"),
    dt = as.Date("2024-01-01") + c(5, 2, 9, 0, 3, 7, 1, 4),
    t = as.POSIXct("2024-01-01", tz = "America/New_York") + c(5, 2, 9, 0, 3, 7, 1, 4) * 3600,
    stringsAsFactors = FALSE
  )
}

# f22_df() without the NA in `x`, where quantile(x) is an error.
f22_complete_df <- function() {
  df <- f22_df()
  df$x[2] <- 2
  df
}

# Values the allowlist of reframe()'s native plan is about: NA, a 0 / 0 in
# `x / y`, and strings that sort differently in a C collation.
f22_nan_df <- function() {
  data.frame(
    g = c(1, 1, 1, 2, 2, 2, 2, 3),
    x = c(1.5, NA, -3, 0, 2.25, 8, -1, 4),
    y = c(1, 0, 1, 0, 2, 1, 1, 2),
    i = c(7L, -3L, NA, 4L, 0L, 9L, 2L, 5L),
    b = c(TRUE, NA, FALSE, TRUE, FALSE, TRUE, NA, TRUE),
    s = c("a", "c", "B", "D", "e", "F", "g", "H"),
    stringsAsFactors = FALSE
  )
}

f22_unname <- function(df) {
  df[] <- lapply(df, unname)
  df
}

# Run `expr`, returning its value and whether it raised any warning.
f22_with_warnings <- function(expr) {
  warned <- FALSE
  value <- withCallingHandlers(expr, warning = function(w) {
    warned <<- TRUE
    invokeRestart("muffleWarning")
  })
  list(value = value, warned = warned)
}

# Compare `pipeline` on a tbl_gpu (eager and lazy) with dplyr on a tibble:
# values, types and names, an ungrouped result, and a warning exactly when dplyr
# warns. `native = TRUE` forbids the CPU fallback (also during collect()) and
# expects a lazy result to have pending ops, unless `deferred = FALSE`: a
# `.drop = FALSE` group_by() and an integer sum() that may overflow compute
# their input up front. `exact = TRUE` compares doubles without a tolerance.
f22_check <- function(df, pipeline, native = TRUE, deferred = TRUE, keep_names = FALSE,
                      exact = FALSE) {
  oracle <- f22_with_warnings(pipeline(tibble::as_tibble(df)))
  with_names <- tibble::as_tibble(oracle$value)

  for (lazy in c(FALSE, TRUE)) {
    mode <- if (native) "error" else "silent"
    cpu_ran <- FALSE
    got <- withr::with_options(list(cuplyr.fallback = mode), {
      withCallingHandlers(
        f22_with_warnings({
          res <- pipeline(tbl_gpu(tibble::as_tibble(df), lazy = lazy))
          expect_true(is_tbl_gpu(res))
          expect_identical(dplyr::group_vars(res), character(0))
          expect_identical(is_lazy(res), lazy)
          if (native && lazy && deferred) expect_true(has_pending_ops(res))
          collect(res)
        }),
        cuplyr_cpu_fallback = function(c) cpu_ran <<- TRUE
      )
    })
    expected <- if (keep_names || cpu_ran) with_names else f22_unname(with_names)
    label <- if (lazy) "lazy" else "eager"
    expect_equal(tibble::as_tibble(got$value), expected,
                 tolerance = if (exact) NULL else testthat_tolerance(),
                 info = sprintf("reframe result differs from dplyr (%s)", label))
    expect_identical(got$warned, oracle$warned,
                     info = sprintf("warning presence differs from dplyr (%s)", label))
  }
}

# The same error from dplyr, an eager and a lazy table.
f22_error <- function(df, pipeline, ...) {
  expect_error(pipeline(tibble::as_tibble(df)), ...)
  for (lazy in c(FALSE, TRUE)) {
    expect_error(collect(pipeline(tbl_gpu(df, lazy = lazy))), ...)
  }
}

test_that("quantile() with a literal probs vector is native: ungrouped, group_by, .by", {
  skip_if_no_gpu()
  df <- f22_df()
  f22_check(df, function(d) reframe(d, q = quantile(x, c(0.1, 0.5, 0.9), na.rm = TRUE)))
  f22_check(df, function(d) reframe(group_by(d, g), q = quantile(i, c(0.25, 0.75))))
  # .by keeps first-appearance group order (2, 1, 3)
  f22_check(df, function(d) reframe(d, q = quantile(i, c(0.1, 0.5, 0.9)), .by = g))
  f22_check(df, function(d) reframe(d, q = quantile(x, c(0, 1), na.rm = TRUE), .by = g))
})

test_that("quantile() argument forms: default probs, named args, env probs, stats::", {
  skip_if_no_gpu()
  df <- f22_df()
  probs <- c(0.2, 0.8)
  f22_check(df, function(d) reframe(group_by(d, g), q = quantile(i)))
  f22_check(df, function(d) reframe(d, q = quantile(i, probs = c(0.3, 0.6), na.rm = FALSE), .by = h))
  f22_check(df, function(d) reframe(d, q = quantile(i, probs), .by = g))
  f22_check(df, function(d) reframe(d, q = stats::quantile(i, c(0.5, 0.95)), .by = g))
  f22_check(df, function(d) reframe(d, q = quantile(i, c(0.1, 0.9), type = 7, names = FALSE)))
  f22_check(df, function(d) reframe(d, q = quantile(i, c(0.5, 0.5)), .by = g))
})

test_that("quantile() keeps R's type-7 values at +-Inf", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 1, 2, 2, 2), x = c(1, 2, Inf, -Inf, 3, 5))
  f22_check(df, function(d) reframe(d, q = quantile(x, c(0, 0.25, 0.5, 0.75, 1)), .by = g))
  f22_check(df, function(d) reframe(group_by(d, g), q = quantile(x)))
})

test_that("arguments that read no column, and masked function names, match dplyr", {
  skip_if_no_gpu()
  df <- f22_df()
  v <- c(1, 5, 9, 2)
  f22_check(df, function(d) reframe(d, q = quantile(v, c(0.1, 0.9)), .by = g), native = FALSE)
  f22_check(df, function(d) reframe(d, r = range(v), m = mean(i), .by = g), native = FALSE)
  f22_check(df, function(d) reframe(d, q = quantile(i, c(0.1, 0.9)), m = mean(v), .by = g),
            native = FALSE)
  range <- function(x, ...) max(x) - min(x)
  f22_check(df, function(d) reframe(d, r = range(i), .by = g), native = FALSE)
})

test_that("median() keeps R's values at +-Inf", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 1, 2, 2, 2, 3, 3, 3), x = c(1, Inf, Inf, -Inf, -Inf, 3, 2, 5, 9))
  f22_check(df, function(d) reframe(d, m = median(x), q = quantile(x, c(0.5, 1)), .by = g))
  f22_check(df, function(d) reframe(group_by(d, g), m = median(x), r = range(x)))
})

test_that("NaN computed on the GPU counts as missing", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 1, 2, 2), x = c(0, 1, 2, 3, 4), y = c(0, 1, 1, 1, 1))
  f22_check(df, function(d) reframe(d, q = quantile(x / y, c(0, 1), na.rm = TRUE), .by = g),
            native = FALSE)
  f22_check(df, function(d) {
    reframe(d, m = mean(x / y, na.rm = TRUE), q = quantile(x, c(0.5, 1)), .by = g)
  }, native = FALSE)
  f22_check(df, function(d) {
    d |> mutate(z = x / y) |> group_by(g) |> reframe(q = quantile(z, c(0, 1), na.rm = TRUE))
  }, native = FALSE)
  f22_error(df, function(d) reframe(d, q = quantile(x / y, c(0, 1)), .by = g),
            "missing values and NaN's not allowed")
  # dplyr gives NaN, NaN for group 1; a missing value (NA) is the accepted
  # NaN-as-NA divergence, a number is not.
  for (lazy in c(FALSE, TRUE)) {
    out <- collect(reframe(tbl_gpu(df, lazy = lazy), r = range(x / y), .by = g))
    expect_true(all(is.na(out$r[1:2])))
    expect_equal(out$r[3:4], c(3, 4))
  }
})

test_that("string range() follows the session collation", {
  skip_if_no_gpu()
  withr::local_collate("en_US.UTF-8")
  df <- data.frame(g = c(1, 1, 2, 2), s = c("B", "a", "c", "D"), i = 1:4)
  f22_check(df, function(d) reframe(d, r = range(s), .by = g), native = FALSE)
  f22_check(df, function(d) {
    reframe(group_by(d, g), lo = min(s), hi = max(s), q = quantile(i, c(0.5, 1)))
  }, native = FALSE)
})

test_that("a window-function argument with many probabilities gives dplyr's result", {
  skip_if_no_gpu()
  set.seed(23)
  df <- data.frame(g = sample(100, 2e5, TRUE), x = runif(2e5))
  f22_check(df, function(d) reframe(group_by(d, g), q = quantile(x - mean(x), seq(0, 1, 0.01))),
            native = FALSE)
})

test_that("integer/logical median(), string mean(), string comparisons, window NaN match dplyr", {
  skip_if_no_gpu()
  # median() of an integer keeps the integer type when every group is odd-sized
  df <- data.frame(g = c(1, 1, 1, 2, 2, 2, 2, 2), i = c(5L, 1L, 3L, 2L, 9L, 4L, 4L, 7L),
                   b = c(TRUE, FALSE, TRUE, TRUE, TRUE, FALSE, TRUE, FALSE), s = letters[1:8])
  fb <- function(data, pipeline) f22_check(data, pipeline, native = FALSE)
  fb(df, function(d) reframe(d, m = median(i), q = quantile(i, c(0, 1)), .by = g))
  fb(df[1:7, ], function(d) reframe(d, m = median(i), r = range(i)))
  fb(df, function(d) reframe(d, m = median(b), r = range(i), .by = g))
  fb(df, function(d) reframe(d, m = mean(s), q = quantile(i, c(0, 1)), .by = g))
  # string comparisons follow the session collation
  withr::with_collate("en_US.UTF-8", {
    ds <- data.frame(g = c(1, 1, 2, 2), s = c("a", "c", "B", "D"), i = 1:4)
    fb(ds, function(d) reframe(d, m = sum(s < "B"), q = quantile(i, c(0, 1)), .by = g))
    fb(ds, function(d) reframe(group_by(d, g), r = range(dplyr::if_else(s < "B", i, 0L))))
  })
  # a NaN computed on the GPU inside an order-sensitive window argument
  dn <- data.frame(g = c(1, 1, 1, 2, 2, 2), x = c(1, 0, 3, 0, 2, 1), y = c(1, 0, 1, 0, 1, 1))
  fb(dn, function(d) reframe(d, q = quantile(cummax(x / y), c(0, 1), na.rm = TRUE), .by = g))
})

test_that("quantile() of a computed expression is native", {
  skip_if_no_gpu()
  f22_check(f22_df(), function(d) reframe(d, q = quantile(i * 2, c(0.1, 0.9)), .by = g))
})

test_that("a literal companion column lines up with the quantiles", {
  skip_if_no_gpu()
  df <- f22_df()
  f22_check(df, function(d) {
    reframe(d, prob = c(0.25, 0.5, 0.75), q = quantile(i, c(0.25, 0.5, 0.75)), .by = g)
  })
  f22_check(df, function(d) {
    reframe(group_by(d, h), stat = c("lo", "hi"), v = range(i), k = 1L)
  })
})

test_that("range() is native for integer, double (NA), string, Date and POSIXct columns", {
  skip_if_no_gpu()
  df <- f22_df()
  f22_check(df, function(d) reframe(d, r = range(i), .by = g))
  f22_check(df, function(d) reframe(group_by(d, g), r = range(x)))
  f22_check(df, function(d) reframe(group_by(d, g), r = range(x, na.rm = TRUE)))
  f22_check(df, function(d) reframe(d, r = range(s), .by = h))
  f22_check(df, function(d) reframe(d, r = range(dt)))
  # the time zone is kept
  f22_check(df, function(d) reframe(group_by(d, g), r = range(t)))
})

test_that("size-1 aggregations are recycled next to multi-row ones", {
  skip_if_no_gpu()
  df <- f22_df()
  f22_check(df, function(d) {
    reframe(group_by(d, g), n = n(), m = mean(i), q = quantile(i, c(0.1, 0.9)),
            mx = max(x, na.rm = TRUE))
  })
  f22_check(df, function(d) {
    reframe(d, r = range(i), q = quantile(i, c(0.25, 0.75)), s = sum(i), .by = c(g, h))
  })
})

test_that("reframe() of size-1 aggregations only is native (one row per group)", {
  skip_if_no_gpu()
  df <- f22_df()
  f22_check(df, function(d) reframe(d, x = mean(x, na.rm = TRUE)))
  f22_check(df, function(d) reframe(group_by(d, h, g), m = mean(i), n = n()))
  f22_check(df, function(d) reframe(d, m = median(x, na.rm = TRUE), .by = g))
})

test_that("factor and multiple group keys are repeated with their types", {
  skip_if_no_gpu()
  df <- f22_df()
  df$f <- factor(df$h, levels = c("b", "a"))
  f22_check(df, function(d) reframe(group_by(d, f, g), q = quantile(i, c(0.5, 0.9))))
})

test_that("empty groups under .drop = FALSE evaluate on an empty slice", {
  skip_if_no_gpu()
  df <- data.frame(
    f = factor(c("c", "a", "c", "a"), levels = c("a", "b", "c")),
    i = c(1L, 2L, 3L, 6L)
  )
  f22_check(df, function(d) {
    reframe(group_by(d, f, .drop = FALSE), q = quantile(i, c(0.1, 0.9)), m = mean(i))
  }, deferred = FALSE)
  f22_check(df, function(d) reframe(group_by(d, f, .drop = FALSE), r = range(i)),
            deferred = FALSE)
  f22_check(df, function(d) reframe(group_by(d, f, .drop = FALSE), m = mean(i)),
            deferred = FALSE)
})

test_that("a 0-row ungrouped input is one group", {
  skip_if_no_gpu()
  df <- f22_df()[0, ]
  f22_check(df, function(d) reframe(d, q = quantile(i, c(0.1, 0.9))))
  f22_check(df, function(d) reframe(d, r = range(i)))
})

test_that("a 0-row grouped input gives 0 rows when every result has size 1", {
  skip_if_no_gpu()
  df <- f22_df()[0, ]
  f22_check(df, function(d) reframe(group_by(d, g), n = n(), m = mean(i)))
})

test_that("a 0-row grouped input with a multi-row result errors like dplyr", {
  skip_if_no_gpu()
  df <- f22_df()[0, ]
  f22_error(df, function(d) reframe(group_by(d, g), q = quantile(i, c(0.1, 0.9))),
            class = "vctrs_error_incompatible_size")
  # (range() of the empty evaluation warns first, in dplyr too)
  suppressWarnings(
    f22_error(df, function(d) reframe(d, n = n(), r = range(i), .by = g),
              "`r` \\(size 2\\) to size 0")
  )
})

test_that("the result drops attributes and keeps a bare data.frame bare", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f22_df()
  attr(df, "foo") <- "bar"
  for (lazy in c(FALSE, TRUE)) {
    out <- collect(reframe(tbl_gpu(df, lazy = lazy), q = quantile(i, c(0.5, 0.9)), .by = g))
    expect_s3_class(out, "data.frame", exact = TRUE)
    expect_null(attr(out, "foo"))
    out <- collect(reframe(group_by(tbl_gpu(tibble::as_tibble(df), lazy = lazy), g),
                           r = range(i)))
    expect_s3_class(out, class(tibble::tibble()), exact = TRUE)
    expect_null(attr(out, "foo"))
  }
})

test_that("quantile() with NA and na.rm = FALSE errors", {
  skip_if_no_gpu()
  f22_error(f22_df(), function(d) reframe(d, q = quantile(x, c(0.1, 0.9)), .by = g),
            "missing values and NaN's not allowed")
})

test_that("mismatched result sizes error like dplyr", {
  skip_if_no_gpu()
  f22_error(f22_df(), function(d) {
    reframe(group_by(d, g), r = range(i), q = quantile(i, c(0.1, 0.5, 0.9)))
  }, "Can't recycle")
  f22_error(f22_df(), function(d) {
    reframe(d, p = c(0.1, 0.9), q = quantile(i, c(0.1, 0.5, 0.9)))
  }, "Can't recycle")
})

test_that("probs outside [0, 1] error like dplyr", {
  skip_if_no_gpu()
  f22_error(f22_df(), function(d) reframe(d, q = quantile(i, c(0.1, 1.5))),
            "outside \\[0,1\\]")
})

test_that("native reframe() composes with later and earlier lazy verbs", {
  skip_if_no_gpu()
  df <- f22_df()
  f22_check(df, function(d) {
    d |>
      mutate(y = i * 3L) |>
      filter(i > 1L) |>
      group_by(g) |>
      reframe(q = quantile(y, c(0.25, 0.75)), r = range(s)) |>
      filter(q > 5) |>
      select(r, q)
  })
  f22_check(df, function(d) {
    d |>
      reframe(r = range(i), .by = h) |>
      mutate(r2 = r * 2L) |>
      arrange(desc(r2))
  })
})

test_that("shapes outside the native allowlist still give dplyr's result", {
  skip_if_no_gpu()
  df <- f22_df()
  fb <- function(pipeline) f22_check(df, pipeline, native = FALSE)
  fb(function(d) reframe(d, u = unique(h), .by = g))
  fb(function(d) reframe(group_by(d, g), w = which(i > 3)))
  fb(function(d) reframe(d, q = quantile(i, c(0.1, 0.9), type = 1), .by = g))
  fb(function(d) reframe(d, r = range(i, x, na.rm = TRUE)))
  fb(function(d) reframe(group_by(d, g), r = range(i), m = mean(r)))
  fb(function(d) reframe(d, quantile(i, c(0.1, 0.9))))
  fb(function(d) reframe(d, q = quantile(i, c(0.1, NA))))
  fb(function(d) reframe(group_by(d, g), g = range(i)))
  fb(function(d) reframe(d, id = dplyr::cur_group_id(), r = range(i), .by = g))
})

test_that("integer %/% and %% by a fractional double literal give R's values", {
  skip_if_no_gpu()
  # R corrects the floored quotient for 0.1's binary value: 1L %/% 0.1 is 9,
  # 2L %/% 0.1 is 19, 3L %/% 0.1 is 29, 1L %/% 0.2 is 4.
  df <- data.frame(g = c(1, 1, 2), i = c(1L, 2L, 3L))
  f22_check(df, function(d) reframe(d, s = sum(i %/% 0.1), q = quantile(i, c(0, 1)), .by = g),
            native = FALSE)
  f22_check(df, function(d) reframe(d, s = sum(i %/% 0.2), m = sum(i %% 0.2), .by = g),
            native = FALSE)
  f22_check(df, function(d) reframe(group_by(d, g), r = range(i %/% 0.1)), native = FALSE)
  # a whole double divisor is exact and stays native
  f22_check(df, function(d) {
    reframe(d, s = sum(i %/% 2), m = sum(i %% 2), q = quantile(i %/% 2, c(0, 1)), .by = g)
  })
})

test_that("quantile() at a whole type-7 index next to +-Inf takes that element", {
  skip_if_no_gpu()
  # seq(0, 1, 0.1)[8] is 0.7000000000000001: R's index 1 + 10 * p rounds to
  # exactly 8, so R returns x[8] = 7, not an interpolation towards Inf.
  df <- data.frame(g = rep(1:2, each = 11), x = c(0:7, Inf, Inf, Inf, 0:10))
  f22_check(df, function(d) reframe(d, q = quantile(x, seq(0, 1, 0.1)), .by = g))
  f22_check(df, function(d) {
    reframe(group_by(d, g), p = seq(0, 1, 0.1), q = quantile(x, seq(0, 1, 0.1)))
  })
  # the whole index counts only the non-missing values under na.rm = TRUE
  df_na <- data.frame(g = rep(1:2, each = 12), x = c(NA, 0:7, Inf, Inf, Inf, 0:10, NA))
  f22_check(df_na, function(d) {
    reframe(d, q = quantile(x, seq(0, 1, 0.1), na.rm = TRUE), .by = g)
  })
  # 0.99999999999999989 is 1 - 2^-53: (n - 1) * p sits just below 1, R's index
  # rounds up to 2, so R returns the upper element (5, not -Inf)
  df_hi <- data.frame(g = c(1, 1, 2, 2, 2), x = c(-Inf, 5, -Inf, 1, 2))
  f22_check(df_hi, function(d) reframe(d, q = quantile(x, c(0.99999999999999989, 0.5)), .by = g))
})

test_that("summarise() quantile() at a whole type-7 index next to Inf takes that element", {
  skip_if_no_gpu()
  df <- data.frame(g = rep(1:2, each = 11), x = c(0:7, Inf, Inf, Inf, 0:10))
  p <- seq(0, 1, 0.1)[8]
  # dplyr's summarise() keeps quantile()'s "70%" names, and so does the GPU's
  f22_check(df, function(d) summarise(d, q = quantile(x, p), m = median(x), .by = g), keep_names = TRUE)
})

test_that("lazy reframe() with an integer sum() past the integer range gives a double", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2), i = c(2147483647L, 1L, 3L))
  # the lazy result is the GPU's, without a CPU fallback
  f22_check(df, function(d) reframe(d, s = sum(i), q = quantile(i, c(0, 1)), .by = g),
            deferred = FALSE)
  f22_check(df, function(d) reframe(d, s = sum(i), q = quantile(i, c(0, 1))), deferred = FALSE)
  f22_check(df, function(d) reframe(group_by(d, g), s = sum(i), n = n(), r = range(i)),
            deferred = FALSE)
  # with pending lazy ops before it
  f22_check(df, function(d) {
    d |> mutate(j = i) |> reframe(s = sum(j), q = quantile(j, c(0, 1)), .by = g)
  }, native = FALSE)
})

test_that("quantile() at a whole type-7 index takes that element next to a far neighbour", {
  skip_if_no_gpu()
  # Same rounding as above without Inf: blending x[8] with a far x[9] by
  # cudf's 1e-16 fraction moves the result off R's exact x[8] (8, 7).
  df <- data.frame(
    g = rep(1:2, each = 11),
    x = c(1:8, 1e9, 2e9, 3e9, 0:7, 1e300, 1e300, 1e300),
    i = c(1:8, 1000000000L, 2000000000L, 2100000000L, 0:7, 2000000000L, 2000000000L, 2000000000L)
  )
  f22_check(df, function(d) {
    reframe(d, q = quantile(x, seq(0, 1, 0.1)), qi = quantile(i, seq(0, 1, 0.1)), .by = g)
  })
  p <- seq(0, 1, 0.1)[8]
  f22_check(df, function(d) summarise(d, q = quantile(x, p), qi = quantile(i, p), .by = g),
            keep_names = TRUE)
})

test_that("lazy reframe() with a computed integer sum() past the integer range gives a double", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2), i = c(1500000000L, 1000000000L, 3L))
  f22_check(df, function(d) reframe(d, s = sum(i + 1L), r = range(i), .by = g), deferred = FALSE)
})

test_that("a reframe() on a join side survives the optimizer", {
  skip_if_no_gpu()
  other <- data.frame(g = c(1, 2, 3, 4), w = c(10, 20, 30, 40))
  f22_check(f22_complete_df(), function(d) {
    quantiles <- reframe(d, q = quantile(x, c(0.25, 0.75)), .by = g)
    like_table(d, other) |>
      left_join(quantiles, by = "g") |>
      select(w, q)
  })
})

test_that("reframe() is a barrier: filters and mutates below/above keep their meaning", {
  skip_if_no_gpu()
  f22_check(f22_complete_df(), function(d) {
    d |>
      filter(i > 1L) |>
      mutate(y = x * 2) |>
      group_by(g) |>
      reframe(q = quantile(y, c(0.2, 0.8)), n = n()) |>
      mutate(z = q + n) |>
      filter(z > 5)
  })
})

test_that("wide probs vectors and a literal beside a single group", {
  skip_if_no_gpu()
  df <- f22_complete_df()
  f22_check(df, function(d) reframe(d, q = quantile(x, seq(0, 1, 0.1))))
  f22_check(df, function(d) {
    reframe(d, k = 1:3, p = c("a", "b", "c"), q = quantile(i, c(0, 0.5, 1)), b = c(TRUE, NA, FALSE))
  })
  f22_check(df, function(d) reframe(d, tag = "all", m = mean(x)))
})

test_that("reframe() with size-1 results and a literal of length 1 recycles", {
  skip_if_no_gpu()
  f22_check(f22_complete_df(), function(d) reframe(group_by(d, g), one = 1L, m = max(i)))
})

test_that("shapes the plan can't prove equal stay on the CPU and match dplyr", {
  skip_if_no_gpu()
  df <- f22_complete_df()
  fb <- function(pipeline) f22_check(df, pipeline, native = FALSE)
  # a probs vector that reads a column, a random literal, partial arg names
  fb(function(d) reframe(d, q = quantile(i, abs(x) / 10), .by = g))
  fb(function(d) reframe(d, r = runif(2) > 2, m = mean(i), .by = g))
  fb(function(d) reframe(d, q = quantile(i, prob = c(0.5, 0.9)), .by = g))
  # another namespace's quantile() is not stats' (and not ours to rewrite)
  fb(function(d) reframe(d, q = quantile(i, 0.5), r = range(x, finite = TRUE), .by = g))
})

test_that("a native reframe() result chains into group_by()", {
  skip_if_no_gpu()
  f22_check(f22_complete_df(), function(d) {
    d |>
      group_by(g) |>
      reframe(q = quantile(x, c(0.5, 0.9))) |>
      group_by(g) |>
      summarise(m = mean(q))
  })
})

test_that("a computed argument with many probabilities needs one temp column", {
  skip_if_no_gpu()
  set.seed(1)
  n <- 4e5
  df <- data.frame(g = sample(2000, n, TRUE), x = runif(n))
  f22_check(df, function(d) reframe(group_by(d, g), q = quantile(x * 2, seq(0, 1, 0.01))))
})

test_that("the reframe plan only takes the real quantile()/range() over a column argument", {
  skip_if_no_gpu()
  schema <- list(names = c("g", "x"), types = c("FLOAT64", "FLOAT64"))
  plan <- function(...) reframe_native_plan(rlang::enquos(...), schema)

  expect_false(is.null(plan(q = quantile(x, c(0.1, 0.9)))))
  expect_false(is.null(plan(r = base::range(x))))

  v <- c(1, 5, 9, 2)
  expect_null(plan(q = quantile(v, c(0.1, 0.9))))
  expect_null(plan(r = range(v)))
  expect_null(plan(q = quantile(x, c(0.1, 0.9)), m = mean(v)))

  local({
    range <- function(x, ...) max(x) - min(x)
    expect_null(plan(r = range(x)))
    expect_false(is.null(plan(r = base::range(x))))
  })
  local({
    quantile <- function(x, ...) 1
    expect_null(plan(q = quantile(x, c(0.1, 0.9))))
  })

  # a masked c() is not a constant the plan may evaluate once
  local({
    c <- function(...) 1:2
    expect_null(reframe_constant_value(quote(c(0.1, 0.2)), environment(), "x"))
  })
  expect_equal(reframe_constant_value(quote(c(0.1, 0.2)), environment(), "x"), c(0.1, 0.2))

  # an unclassed matrix/array is not a plain vector literal
  m <- matrix(1:2, 1)
  a <- array(1:2, 2)
  expect_null(reframe_constant_value(quote(m), environment(), "x"))
  expect_null(reframe_constant_value(quote(a), environment(), "x"))
  expect_equal(reframe_constant_value(quote(1:2), environment(), "x"), 1:2)
})

test_that("reframe() plan leaves string min()/max()/range() to dplyr outside a C collation", {
  skip_if_no_gpu()
  schema <- list(names = c("g", "s", "x"), types = c("FLOAT64", "STRING", "FLOAT64"))
  withr::local_collate("C")
  expect_false(is.null(reframe_native_plan(rlang::quos(r = range(s)), schema)))
  expect_false(is.null(reframe_native_plan(rlang::quos(lo = min(s), q = quantile(x, c(0, 1))), schema)))
  withr::local_collate("en_US.UTF-8")
  expect_null(reframe_native_plan(rlang::quos(r = range(s)), schema))
  expect_null(reframe_native_plan(rlang::quos(lo = min(s), q = quantile(x, c(0, 1))), schema))
  expect_null(reframe_native_plan(rlang::quos(hi = max(s, na.rm = TRUE), r = range(x)), schema))
  expect_null(reframe_native_plan(rlang::quos(r = range(toupper(s))), schema))
  # numbers keep the native path whatever the collation
  expect_false(is.null(reframe_native_plan(rlang::quos(r = range(x), lo = min(x)), schema)))
})

test_that("the plan takes only allowlisted aggregations and argument shapes", {
  skip_if_no_gpu()
  schema <- list(
    names = c("g", "x", "i", "b", "s", "dt", "f"),
    types = c("FLOAT64", "FLOAT64", "INT32", "BOOL8", "STRING", "TIMESTAMP_DAYS", "DICTIONARY32"),
    factor_levels = list(f = c("a", "b"))
  )
  native <- function(...) !is.null(reframe_native_plan(rlang::enquos(...), schema))
  withr::local_collate("C")

  # allowed
  expect_true(native(q = quantile(i * 2, c(0.1, 0.9)), n = n(), m = mean(x, na.rm = TRUE)))
  expect_true(native(m = median(x), s = sd(b), v = var(i), mx = max(b), r = range(dt)))
  expect_true(native(m = sum(i > 2L & b), e = sum(i %% 2 == 0), na = sum(is.na(i))))
  expect_true(native(m = mean(abs(x) + exp(i)), n = mean(-i), lo = min(i + 1L)))
  expect_true(native(m = median(i / 2L), a = base::mean(x), b2 = stats::sd(x), k = dplyr::n()))
  expect_true(native(r = range(s)))

  # aggregations off the list
  expect_false(native(m = dplyr::n_distinct(i)))
  expect_false(native(m = dplyr::first(i)))
  expect_false(native(m = any(b)))
  expect_false(native(m = mean(i) + 1))
  expect_false(native(m = stats::mean(x)))
  expect_false(native(n = n(x)))
  # argument shapes off the list: window/aggregate calls, if_else, strings
  expect_false(native(q = quantile(cummax(x), c(0, 1))))
  expect_false(native(q = quantile(x - mean(x), c(0, 1))))
  expect_false(native(m = max(dplyr::lag(x), na.rm = TRUE)))
  expect_false(native(r = range(dplyr::if_else(i > 2L, i, 0L))))
  expect_false(native(m = sum(s < "B")))
  expect_false(native(m = max(toupper(s))))
  # math the GPU gets wrong
  expect_false(native(m = mean(x ^ 2)))
  expect_false(native(m = mean(sqrt(x))))
  expect_false(native(m = mean(log(x))))
  expect_false(native(m = mean(x %% 2)))
  expect_false(native(m = sum(i %% 0 == 0)))
  expect_false(native(m = mean(-b)))
  expect_false(native(m = mean(+x)))
  expect_false(native(m = mean(x + NaN)))
  # NaN-prone operands of comparisons / logic / is.na()
  expect_false(native(m = sum(x > 0)))
  expect_false(native(m = sum(i / 2L > 1)))
  expect_false(native(m = sum(is.na(x))))
  expect_false(native(m = sum(!x)))
  # type rules
  expect_false(native(m = median(i)))
  expect_false(native(m = median(b)))
  expect_false(native(m = median(i * 2L)))
  expect_false(native(q = quantile(b, c(0, 1))))
  expect_false(native(q = quantile(i > 2L, c(0, 1))))
  expect_false(native(m = mean(s)))
  expect_false(native(m = mean(dt)))
  expect_false(native(r = range(f)))
  expect_false(native(r = range(dt + 1)))
  # call details
  expect_false(native(m = sum(i, na.rm = T)))
  expect_false(native(m = sum(i, x)))
  expect_false(native(m = mean(x, trim = 0.1)))
  expect_false(native(m = mean(.data$x)))
  v <- 2
  expect_false(native(m = mean(x + v)))
  local({
    `+` <- function(a, b) 1
    expect_false(native(m = mean(x + 1)))
  })
  local({
    mean <- function(x, ...) 1
    expect_false(native(m = mean(x)))
  })

  withr::local_collate("en_US.UTF-8")
  expect_false(native(r = range(s)))
  expect_true(native(r = range(x), m = sum(i > 2L)))
})

test_that("allowlisted computed arguments are native and match dplyr", {
  skip_if_no_gpu()
  df <- f22_nan_df()
  f22_check(df, function(d) {
    reframe(d, m = sum(i > 2L & b, na.rm = TRUE), e = sum(i %% 2 == 0, na.rm = TRUE),
            na = sum(is.na(i)), q = quantile(x / y, c(0, 1), na.rm = TRUE), .by = g)
  })
  f22_check(df, function(d) {
    reframe(group_by(d, g), m = mean(abs(x) + exp(i)), n = mean(-i, na.rm = TRUE),
            lo = min(i + 1L, na.rm = TRUE), r = range(i %/% 2L, na.rm = TRUE))
  })
  f22_check(df, function(d) {
    reframe(d, mx = max(b, na.rm = TRUE), s = sd(b, na.rm = TRUE), v = var(i, na.rm = TRUE),
            hi = max(i > 3L, na.rm = TRUE), md = median(i / 2L, na.rm = TRUE),
            q = quantile(i * 2, c(0.25, 0.75), na.rm = TRUE), .by = g)
  })
  f22_check(df, function(d) {
    reframe(d, k = dplyr::n(), a = base::mean(x * 2, na.rm = TRUE), r = base::range(x, na.rm = TRUE))
  })
})

test_that("integer overflow inside an argument warns and gives NA like dplyr", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2), i = c(2147483647L, 1L, 3L))
  f22_check(df, function(d) reframe(d, s = sum(i * 2L), r = range(i), .by = g))
})

test_that("shapes off the allowlist give dplyr's result through the fallback", {
  skip_if_no_gpu()
  df <- f22_nan_df()
  fb <- function(data, pipeline) f22_check(data, pipeline, native = FALSE)
  # a GPU NaN (0 / 0) inside comparisons, is.na() and !
  fb(df, function(d) {
    reframe(d, m = sum(x / y > 0), n = sum(is.na(x / y)), r = range(i, na.rm = TRUE), .by = g)
  })
  fb(df, function(d) {
    d |> mutate(z = x / y) |> reframe(m = sum(z > 0), q = quantile(i, c(0, 1), na.rm = TRUE), .by = g)
  })
  # integer median() keeps its type when every group is odd-sized
  odd <- data.frame(g = c(1, 1, 1, 2), i = c(4L, 1L, 9L, 6L), b = c(TRUE, FALSE, TRUE, FALSE))
  fb(odd, function(d) reframe(d, m = median(i), mb = median(b), r = range(i), .by = g))
  # window functions inside an argument
  fb(df, function(d) reframe(group_by(d, g), q = quantile(cumsum(y), c(0, 1)), m = max(x - mean(y))))
  fb(df, function(d) reframe(d, r = range(dplyr::lag(i), na.rm = TRUE), .by = g))
  # math the GPU gets wrong (R: NA ^ 0 is 1; sqrt(-3) warns)
  fb(df, function(d) reframe(d, p = sum(x ^ 0), q = range(sqrt(x), na.rm = TRUE), .by = g))
})

test_that("a whole type-7 index takes exactly the element next to an INT32 far neighbour", {
  skip_if_no_gpu()
  p <- seq(0, 1, 0.1)
  df <- data.frame(g = 1L, x = c(1:8, 1000000000L, 2000000000L, 2147483647L))
  f22_check(df, function(d) reframe(d, q = quantile(x, p), .by = g), exact = TRUE)
  f22_check(df, function(d) summarise(d, q = quantile(x, p[8])), keep_names = TRUE, exact = TRUE)
  df <- data.frame(g = c(1L, 1L, 2L), x = c(5L, 7L, 9L))
  f22_check(df, function(d) reframe(d, q = quantile(x, c(0, 0.5, 1)), .by = g), exact = TRUE)
})

test_that("a whole type-7 index takes exactly the element next to a far finite double", {
  skip_if_no_gpu()
  p <- seq(0, 1, 0.1)
  df <- data.frame(g = 1, x = c(0:7, 1e300, 1e300, 1e300))
  f22_check(df, function(d) reframe(d, q = quantile(x, p), .by = g), exact = TRUE)
  f22_check(df, function(d) summarise(d, q = quantile(x, p[8])), keep_names = TRUE, exact = TRUE)
  f22_check(df, function(d) summarise(d, m = median(x)), exact = TRUE)
})

test_that("the lazy integer sum() notice names only the sum outputs", {
  skip_if_no_gpu()
  lz <- tbl_gpu(data.frame(g = 1:2, i = c(2e9L, 2e9L), d = c(1, 2)), lazy = TRUE)
  lz <- mutate(lz, k = i - 1L)
  # running the plan early on the GPU is a plan break, not a CPU fallback
  msg <- withr::with_options(list(cuplyr.fallback = "warn", cuplyr.plan_break = "warn"), {
    tryCatch(
      reframe(lz, s = sum(i), m = mean(d), q = quantile(d, c(.1, .9)), .by = g),
      warning = function(w) conditionMessage(w)
    )
  })
  expect_type(msg, "character")
  expect_match(msg, "integer sum()", fixed = TRUE)
  expect_match(msg, ": s", fixed = TRUE)
  expect_no_match(msg, "reframe_")
  expect_no_match(msg, "m,")
  expect_no_match(msg, "q")
})
