# Integer arithmetic overflow and zero divisors, as in base R (?Arithmetic) and dplyr:
# - `+`, `-`, `*` of integer/logical operands give integer. A result outside
#   +-.Machine$integer.max (2^31 - 1) is NA with the warning "NAs produced by
#   integer overflow". -2^31 is R's NA_integer_, so `-M - 1L` is an overflow too.
# - The NA is an ordinary NA afterwards: `(x + 1L) * 0L` is NA, `is.na(x + 1L)`
#   is TRUE, a `case_when()` condition on it is NA (falls to .default).
# - Unary minus and abs() can't overflow (no integer is -2^31).
# - `%/%` and `%%` by 0L give NA without a warning.
# - cumsum() of integers is integer; at the first overflow it warns
#   "integer overflow in 'cumsum'; use 'cumsum(as.numeric(.))'" and every
#   later value (of that group) is NA, even if the running sum comes back in
#   range. dplyr::cummean() accumulates in double and never overflows.
#
# In-range integer arithmetic stays on the GPU, and so does the overflow detection:
# those tests run with cuplyr.fallback = "error".

M <- .Machine$integer.max

f42_df <- function() {
  data.frame(
    g = c(1, 1, 2, 2, 3),
    x = c(M, 1L, -M, NA, 7L),
    y = c(1L, 2L, -1L, 3L, 0L),
    l = c(TRUE, FALSE, TRUE, NA, TRUE)
  )
}

gpu_only <- function() withr::local_options(cuplyr.fallback = "error", .local_envir = parent.frame())

# The messages of the warnings signalled while `expr` runs.
f42_warnings <- function(expr) value_and_warnings(expr)$warnings

test_that("binary +, -, * overflow to NA (column and literal operands)", {
  skip_if_no_gpu()
  gpu_only()
  expect_dplyr_muffled(f42_df(), function(d) {
    mutate(d,
      a = x + y, s = x - 2L, m = x * 2L, mm = x * y,
      a1 = x + 1L, a2 = 1L + x, s2 = -2L - x, m2 = 3L * x
    )
  })
})

test_that("integer + logical is integer and overflows the same way", {
  skip_if_no_gpu()
  gpu_only()
  expect_dplyr_muffled(
    f42_df(), function(d) mutate(d, a = x + l, b = l * x, c = l + l, d2 = x + l + l, e = -x - l - l)
  )
})

test_that("unary minus and abs() never overflow; values at the boundary", {
  skip_if_no_gpu()
  gpu_only()
  expect_dplyr_muffled(f42_df(), function(d) {
    mutate(d,
      n = -x, b = abs(x), z = x + 0L, o = x * 1L, r = (x - 1L) + 1L,
      lo = -M - 1L + 0L * y, hi = M + y - y
    )
  })
})

test_that("an overflowed value is a real NA in the rest of the expression", {
  skip_if_no_gpu()
  gpu_only()
  expect_dplyr_muffled(f42_df(), function(d) {
    mutate(d,
      z0 = (x + 1L) * 0L,
      nn = -(x - 2L),
      na = is.na(x + 1L),
      cw = dplyr::case_when(x + y > 0L ~ 1L, .default = 0L),
      ie = dplyr::if_else(x * 2L > 0L, 1L, 0L),
      co = dplyr::coalesce(x * 2L, 0L),
      dd = (x + 1L) / 2L,
      cmp = x * 2L == 2L
    )
  })
})

test_that("nested overflow: -(-M - 1L) and chained sums", {
  skip_if_no_gpu()
  gpu_only()
  df <- data.frame(a = c(-M, 5L, 1L), b = c(1L, M, 2L))
  expect_dplyr_muffled(df, function(d) {
    mutate(d, n = -(a - 1L), c = a + b + b, k = (b * 2L) %/% 2L)
  })
})

test_that("%/% and %% by zero give NA", {
  skip_if_no_gpu()
  gpu_only()
  expect_dplyr_muffled(f42_df(), function(d) {
    mutate(d, q = x %/% y, r = x %% y, q0 = 7L %/% (y - y), r0 = 7L %% (y - y),
           qn = -5L %/% 2L, rn = -5L %% 2L)
  })
})

test_that("grouped mutate and transmute use the same checked arithmetic", {
  skip_if_no_gpu()
  gpu_only()
  expect_dplyr_muffled(f42_df(), function(d) d |> group_by(g) |> mutate(z = x + 1L, w = x * y))
  expect_dplyr_muffled(f42_df(), function(d) transmute(d, z = x + y, w = x - 2L))
})

test_that("zero-row integer arithmetic keeps integer types", {
  skip_if_no_gpu()
  gpu_only()
  expect_dplyr_overflow(
    f42_df()[0, ], function(d) mutate(d, a = x + y, m = x * 2L, q = x %/% y, w = x * 2L - y)
  )
})

test_that("overflow warns once per call with R's message; no warning otherwise (eager)", {
  skip_if_no_gpu()
  gt <- tbl_gpu(f42_df())
  expect_warning(collect(mutate(gt, a = x + 1L)), "NAs produced by integer overflow")
  expect_warning(collect(mutate(gt, m = x * y * 2L)), "NAs produced by integer overflow")
  expect_warning(collect(transmute(gt, s = x - 2L)), "NAs produced by integer overflow")
  # NA inputs, zero divisors and in-range results are not overflows
  expect_no_warning(collect(mutate(gt, a = x + 0L, q = x %/% y, r = x %% y, n = -x)))
  expect_no_warning(collect(mutate(gt, a = y * 2L - 1L)))
})

test_that("overflow warns at collect() in a lazy plan", {
  skip_if_no_gpu()
  lz <- as_lazy(tbl_gpu(f42_df()))
  q <- mutate(lz, a = x + 1L)
  expect_warning(collect(q), "NAs produced by integer overflow")
  expect_no_warning(collect(mutate(lz, a = y + 1L, q = x %/% y)))
})

test_that("filter() and summarise() see the NA, not a wrapped value", {
  skip_if_no_gpu()
  expect_dplyr_muffled(f42_df(), function(d) filter(d, x * 2L > 0L))
  expect_dplyr_muffled(f42_df(), function(d) filter(d, x + y < 5L))
  expect_dplyr_muffled(f42_df(), function(d) summarise(d, s = sum(x * 2L), t = sum(x + 1L, na.rm = TRUE)))
  expect_dplyr_muffled(f42_df(), function(d) d |> group_by(g) |> summarise(s = sum(x - 2L)),
                       arrange_by = "g")
})

test_that("cumsum() of integers is NA from the first overflow on (sticky, per group)", {
  skip_if_no_gpu()
  gpu_only()
  df <- data.frame(g = c(1, 1, 1, 2, 2, 2), x = c(M, 1L, -5L, M, -1L, 1L))
  expect_dplyr_muffled(df, function(d) mutate(d, c = cumsum(x)))
  expect_dplyr_muffled(df, function(d) d |> group_by(g) |> mutate(c = cumsum(x)))
  expect_dplyr_muffled(df, function(d) d |> group_by(g) |> mutate(c = cumsum(x) - x))
  # NA still propagates; in-range sums stay integer
  df2 <- data.frame(x = c(1L, NA, 3L), l = c(TRUE, TRUE, NA))
  expect_dplyr_muffled(df2, function(d) mutate(d, c = cumsum(x), cl = cumsum(l)))
})

test_that("cumsum() overflow warns; cummean() of large integers does not overflow", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2), x = c(M, 1L, M))
  expect_warning(collect(mutate(tbl_gpu(df), c = cumsum(x))), "integer overflow")
  expect_warning(collect(mutate(as_lazy(tbl_gpu(df)), c = cumsum(x))), "integer overflow")
  expect_dplyr_muffled(df, function(d) mutate(d, cm = dplyr::cummean(x)))
  expect_dplyr_muffled(df, function(d) d |> group_by(g) |> mutate(cm = dplyr::cummean(x)))
  expect_no_warning(collect(mutate(tbl_gpu(df), cm = dplyr::cummean(x))))
})

# --- mixed expressions, and window sums inside arithmetic -----------------------

test_that("bare NA operands keep integer arithmetic checked and integer", {
  skip_if_no_gpu()
  df <- data.frame(x = c(M, 1L, NA), y = c(1L, 2L, 3L))
  expect_dplyr_overflow(df, function(d) mutate(d, a = x + NA, b = NA + y, c = x * NA_integer_, q = y %/% NA))
})

test_that("integer %/% and %% by zero, logical operands", {
  skip_if_no_gpu()
  df <- data.frame(a = c(5L, -5L, 0L, NA), b = c(2L, 2L, 0L, 1L))
  expect_dplyr_overflow(df, function(d) mutate(d, q = a %/% b, r = a %% b, q2 = a %/% -b, r2 = a %% -b))
  dl <- data.frame(a = c(TRUE, FALSE, NA), b = c(TRUE, TRUE, FALSE))
  expect_dplyr_overflow(dl, function(d) mutate(d, q = a %/% b, r = a %% b, s = a - b, m = a * b))
})

test_that("cumsum() warns only for an overflow before any NA", {
  skip_if_no_gpu()
  expect_no_warning(collect(mutate(tbl_gpu(data.frame(x = c(1L, NA, M, M))), c = cumsum(x))))
  expect_warning(collect(mutate(tbl_gpu(data.frame(x = c(1L, M, NA))), c = cumsum(x))),
                 "integer overflow in 'cumsum'")
  expect_dplyr_overflow(data.frame(x = c(1L, NA, M, M)), function(d) mutate(d, c = cumsum(x)))
})

test_that("cummean() of logical and integer columns accumulates in double", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2), x = c(M, M, 1L), l = c(TRUE, NA, TRUE))
  expect_dplyr_overflow(
    df, function(d) d |> group_by(g) |> mutate(a = dplyr::cummean(x), b = dplyr::cummean(l))
  )
})

test_that("filter() and summarise() temp columns warn on integer overflow", {
  skip_if_no_gpu()
  gt <- tbl_gpu(data.frame(x = c(M, 1L), y = c(1L, 2L)))
  expect_warning(collect(filter(gt, x * 2L > 0L)), "NAs produced by integer overflow")
  expect_warning(collect(summarise(gt, s = sum(x + y))), "NAs produced by integer overflow")
  expect_no_warning(collect(filter(gt, y * 2L > 0L)))
})

test_that("eager window sum() overflow reruns on the CPU for .keep, .before and .by", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  big <- data.frame(g = c(1, 1, 2, 2), v = c(M, 5L, 1L, 2L), w = 1:4)
  expect_dplyr_overflow(big, function(d) mutate(d, s = sum(v), .by = g, .keep = "used"), lazy = FALSE)
  expect_dplyr_overflow(big, function(d) mutate(d, s = sum(v), t = cumsum(w), .before = w), lazy = FALSE)
  # No overflow: stays native and integer.
  withr::local_options(cuplyr.fallback = "error")
  expect_dplyr_overflow(data.frame(g = c(1, 1, 2), v = c(1L, 2L, 3L)),
                        function(d) mutate(d, s = sum(v), p = sum(v > 1L), q = v + sum(v)))
})

test_that("a fused chain of checked nodes warns once and nulls every overflowed row", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1L, M, -M, 70000L, NA), y = c(2L, 1L, -1L, 70000L, 3L),
                   z = c(5L, 5L, 5L, 5L, NA))
  expect_dplyr_overflow(df, function(d) mutate(d, a = (x + y) * 2L - x, b = x * y * z, c = -(x - y) + z))
  expect_identical(f42_warnings(collect(mutate(tbl_gpu(df), a = (x + y) * 2L - x, b = x * y * z))),
                   "NAs produced by integer overflow")
  expect_identical(f42_warnings(collect(mutate(as_lazy(tbl_gpu(df)), a = (x + y) * 2L - x))),
                   "NAs produced by integer overflow")
  # A chain longer than the fused-node cap still gives exact values.
  long <- data.frame(x = c(1L, 2L, 1000000000L))
  expect_dplyr_overflow(
    long, function(d) mutate(d, a = x + 1L + 1L + 1L + 1L + 1L + 1L + 1L + 1L + 1L + 1L + 1L)
  )
})

test_that("an overflow next to an NA in another branch is still reported", {
  skip_if_no_gpu()
  df <- data.frame(x = c(70000L, NA, 3L), z = c(NA, 5L, 6L))
  expect_dplyr_overflow(df, function(d) mutate(d, w = (x * x) + z))
  expect_identical(f42_warnings(collect(mutate(tbl_gpu(df), w = (x * x) + z))),
                   "NAs produced by integer overflow")
  # Missing values alone are not an overflow, with or without an NA literal.
  expect_length(
    f42_warnings(collect(mutate(tbl_gpu(df), w = x + z, v = x * z, u = (x + 1L) - NA_integer_))), 0
  )
  expect_length(f42_warnings(collect(mutate(as_lazy(tbl_gpu(df)), w = x - z))), 0)
  # R evaluates the other operand of an NA operation, so its overflow counts.
  expect_identical(f42_warnings(collect(mutate(tbl_gpu(df), w = (x * x) + NA_integer_))),
                   "NAs produced by integer overflow")
})

test_that("typed NA operands give NA without a warning, in every verb and mode", {
  skip_if_no_gpu()
  d <- data.frame(x = 1:3, y = c(1L, NA, 3L))
  expect_dplyr_both(d, function(t) mutate(t, z = x + NA_integer_, w = x * NA_integer_))
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(d, lazy = lazy)
    expect_no_warning(collect(mutate(gt, a = x + NA_integer_, b = NA_integer_ * y, m = x * NA_integer_)))
    expect_no_warning(collect(filter(gt, x - NA_integer_ > 0L)))
    expect_no_warning(collect(summarise(gt, s = sum(x + NA_integer_, na.rm = TRUE))))
  }
})

test_that("ancestors of a checked node still evaluate as one expression", {
  skip_if_no_gpu()
  df <- data.frame(x = c(M, 1L, 5L, NA), y = c(1L, 2L, 3L, 4L), z = c(5L, 0L, 9L, 9L))
  expect_dplyr_overflow(df, function(d) filter(d, x + y > 0L & z > 1L))
  expect_dplyr_overflow(df, function(d) filter(d, (x + y) * z > 10L | is.na(x)))
  expect_dplyr_overflow(
    df, function(d) mutate(d, a = (x + y) / 2, b = dplyr::if_else(x + y > 3L, z, 0L), c = abs(x - y) + 0.5)
  )
})

test_that("a later dot reads an earlier checked dot (scratch columns stay aligned)", {
  skip_if_no_gpu()
  df <- data.frame(x = c(M, 1L, 5L), y = c(1L, 2L, 3L), b = c(TRUE, FALSE, TRUE))
  expect_dplyr_overflow(
    df, function(d) mutate(d, a = x + y, c = a * 2L, e = (b + b) * y, f = e + a, g = c - f)
  )
  expect_dplyr_overflow(df, function(d) transmute(d, a = (x + y) %/% 2L, c = a + 1L))
})

test_that("integer arithmetic on a window sum is checked in filter() and summarise()", {
  skip_if_no_gpu()
  d <- data.frame(g = c(1, 1, 2, 2), x = c(M - 5L, 5L, 1L, 2L))
  expect_dplyr_overflow(d, function(t) filter(t, sum(x) + 1L > 0L, .by = g))
  # The ungrouped sum overflows inside mean(): both modes rerun on the CPU.
  expect_dplyr_overflow(d, function(t) filter(t, x * 1000L > mean(sum(x))))
  expect_dplyr_overflow(d, function(t) filter(t, x * 1000L > mean(sum(x)), .by = g))
  # An overflowing sum is a double, and the arithmetic on it follows.
  big <- data.frame(g = c(1, 1), x = c(M, 5L))
  expect_dplyr_overflow(big, function(t) filter(t, sum(x) + 1L > 0L))
  expect_dplyr_overflow(d, function(t) summarise(t, m = max(x * sum(x))))
  expect_dplyr_overflow(d, function(t) summarise(t, m = max(x * sum(x)), .by = g))
  expect_dplyr_overflow(d, function(t) summarise(t, m = max(sum(x) + 1L), .by = g))
  expect_identical(f42_warnings(collect(filter(tbl_gpu(d), sum(x) + 1L > 0L, .by = g))),
                   "NAs produced by integer overflow")
})

test_that("the eager window-sum fallback does not repeat a warning", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  # x + 1L overflows on one row and the remaining sum overflows too: dplyr
  # warns once, and so must the rerun.
  d <- data.frame(x = c(M, M - 1L, M - 1L))
  expect_length(f42_warnings(mutate(tbl_gpu(d), s = sum(x + 1L, na.rm = TRUE))), 1)
  expect_length(f42_warnings(mutate(d, s = sum(x + 1L, na.rm = TRUE))), 1)
  expect_dplyr_overflow(d, function(t) mutate(t, s = sum(x + 1L, na.rm = TRUE)), lazy = FALSE)
})

test_that("a checked chain longer than the fused cap is exact on both sides of every cut", {
  skip_if_no_gpu()
  # Ten left-deep nodes, bottom up: n1 x * y, n2 - y, n3 + 1L, n4 - 1L, n5 + z,
  # n6 - z, n7 + 3L, n8 - 3L, n9 * w, n10 + v. The fused groups are cut in the
  # middle of the chain; each row overflows at a different node (n1, n5, n7,
  # n9, n10), row 8 overflows at n1 and comes back in range at n5 in INT64.
  df <- data.frame(
    x = c(50000L, 2L, M, 1000L, M - 10L, 3L, 3L, 50000L),
    y = c(50000L, 1L, 1L, 1000L, 1L, 4L, 4L, 50000L),
    z = c(0L, M, 0L, 0L, 0L, 5L, 5L, -M),
    w = c(1L, 1L, 1L, 10000L, 1L, 2L, 2L, 1L),
    v = c(0L, 0L, 0L, 0L, 100L, 1L, NA, 0L)
  )
  chain <- function(d) {
    mutate(d, a = (((((((((x * y) - y) + 1L) - 1L) + z) - z) + 3L) - 3L) * w) + v,
           b = x + (y + (z + (w + (v + (x + (y + 1L)))))))
  }
  expect_dplyr_overflow(df, chain)
  expect_dplyr_overflow(
    df, function(d) filter(d, (((((((((x * y) - y) + 1L) - 1L) + z) - z) + 3L) - 3L) * w) + v > 0L)
  )
  expect_identical(f42_warnings(collect(chain(tbl_gpu(df)))), "NAs produced by integer overflow")
  expect_identical(f42_warnings(collect(chain(as_lazy(tbl_gpu(df))))), "NAs produced by integer overflow")
  ok <- df[6, ]
  expect_length(f42_warnings(collect(chain(tbl_gpu(ok)))), 0)
})

test_that("filter() keeps a top-level sum's double next to a nested in-range sum", {
  skip_if_no_gpu()
  # Both sums sit in the same window stage; only the top-level one overflows.
  # Both modes rerun on the CPU.
  e <- data.frame(x = c(1L, 2L), y = c(M, 5L), z = c(1L, 2L))
  expect_dplyr_overflow(e, function(t) filter(t, sum(y) > 0L, max(x * sum(z)) > 0L))
  # with nothing overflowing, both stay on the GPU
  ok <- data.frame(x = c(1L, 2L), y = c(7L, 5L), z = c(1L, 2L))
  withr::local_options(cuplyr.fallback = "error")
  expect_dplyr_both(ok, function(t) filter(t, sum(y) > 0L, max(x * sum(z)) > 0L))
})

test_that("filter() on an overflowing nested sum matches dplyr in both modes", {
  skip_if_no_gpu()
  e <- data.frame(x = c(1L, 2L), y = c(M, 5L))
  expect_dplyr_overflow(e, function(t) filter(t, max(x * sum(y)) > 0L))
  expect_dplyr_overflow(e, function(t) filter(t, max(x * sum(y)) > 0L, .by = x))
  # the lazy table runs the sum at the verb, so collect() has nothing to raise
  expect_no_error(collect(filter(tbl_gpu(e, lazy = TRUE), max(x * sum(y)) > 0L)))
  # y + 1L overflows (one warning in dplyr) and the remaining sum overflows too:
  # the rerun must not repeat the attempt's warning.
  d <- data.frame(x = c(1L, 2L, 3L), y = c(M, M - 1L, M - 1L))
  expect_length(f42_warnings(filter(d, max(x * sum(y + 1L, na.rm = TRUE)) > 0)), 1)
  expect_length(f42_warnings(filter(tbl_gpu(d), max(x * sum(y + 1L, na.rm = TRUE)) > 0)), 1)
  expect_dplyr_overflow(d, function(t) filter(t, max(x * sum(y + 1L, na.rm = TRUE)) > 0), lazy = FALSE)
})

test_that("summarise() reruns an overflowing nested sum on the CPU, warning once", {
  skip_if_no_gpu()
  expect_dplyr_overflow(
    data.frame(x = c(M, 5L)), function(t) summarise(t, m = dplyr::last(cumsum(x * sum(x))))
  )
  d <- data.frame(x = c(M, M - 1L, M - 1L))
  expect_dplyr_overflow(d, function(t) summarise(t, m = max(x * sum(x + 1L, na.rm = TRUE))))
  expect_length(f42_warnings(summarise(d, m = max(x * sum(x + 1L, na.rm = TRUE)))), 1)
  expect_length(f42_warnings(summarise(tbl_gpu(d), m = max(x * sum(x + 1L, na.rm = TRUE)))), 1)
})

test_that("summarise() with a mixed-overflow window sum reruns on the CPU in both modes", {
  skip_if_no_gpu()
  # Group 1's sum overflows (a double), group 2's fits, and 50000L * 100000L
  # then overflows in integer arithmetic.
  d <- data.frame(g = c(1, 1, 2, 2), h = c(1, 1, 1, 1), x = c(M, 5L, 50000L, 50000L))
  expect_dplyr_overflow(
    d, function(t) t |> group_by(h, g) |> summarise(m = max(x * sum(x)), .groups = "keep")
  )
  expect_dplyr_overflow(
    d, function(t) t |> group_by(h, g) |> summarise(n = n(), m = max(x * sum(x)), .groups = "drop_last")
  )
  lz <- as_lazy(tbl_gpu(d))
  expect_length(f42_warnings(summarise(lz, m = max(x * sum(x)), .by = g)), 1)
  expect_identical(suppressWarnings(summarise(lz, m = max(x * sum(x)), .by = g))$exec_mode, "lazy")
})

test_that("a lazy mutate() with an overflowing sum runs at the verb, then summarise() matches dplyr", {
  skip_if_no_gpu()
  # The integer sum runs at the verb, so its overflow is a double that the
  # summarise() sees next to the nested window sum of its own.
  d <- data.frame(x = c(M, 5L))
  suppressWarnings(expect_same_as_dplyr_lazy(
    d, function(t) t |> mutate(s = sum(x)) |> summarise(m = max(x * sum(x)))
  ))
})

test_that("in-range window sums stay native in eager filter() and summarise()", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  withr::local_options(cuplyr.fallback = "error")
  d <- data.frame(g = c(1, 1, 2, 2), x = c(M - 5L, 5L, 50000L, 50000L))
  expect_dplyr_overflow(d, function(t) filter(t, x * sum(x) > 0L, .by = g))
  # (A lazy summarise() materializes its window stages, with the notice.)
  expect_dplyr_overflow(d, function(t) summarise(t, m = max(x * sum(x)), .by = g), lazy = FALSE)
  expect_length(f42_warnings(filter(tbl_gpu(d), x * sum(x) > 0L, .by = g)), 1)
})
