# sum() of integer/logical in the window (broadcast) path, as in dplyr:
# - mutate(s = sum(<int or lgl>)) is integer, ungrouped and grouped, with
#   na.rm, for a comparison (sum(y > 0L)), and for 0 rows. NA without na.rm
#   gives NA_integer_.
# - When a sum leaves +-.Machine$integer.max, base R's sum() returns a double
#   (no warning); grouped, one overflowing group makes the whole column double
#   (vctrs combine), and an expression on the sum follows (sum(x) + 1L is
#   double). Sums of exactly M or -M stay integer.
# - A lazy table runs a mutate() with an INT32 sum at the verb, as an eager one
#   does, so the type comes from the data. Only a BOOL8 sum stays a pending step
#   with a static integer schema.
# - Arithmetic on an in-range sum, also one nested in another window call, is
#   checked integer arithmetic (test-parity-F42-int-arith.R).

M <- .Machine$integer.max

f42w_df <- function() {
  data.frame(
    g = c(1, 1, 2, 2, 3),
    y = c(1L, -1L, 2L, 3L, 10L),
    m = c(4L, NA, 2L, 3L, NA),
    l = c(TRUE, NA, FALSE, TRUE, TRUE)
  )
}

f42w_big <- function() {
  data.frame(g = c(1, 1, 2, 2), v = c(M, 5L, 1L, 2L))
}

test_that("ungrouped window sum() of int/logical is integer", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  expect_dplyr_muffled(f42w_df(), function(d) {
    mutate(d, s = sum(y), sm = sum(m), smr = sum(m, na.rm = TRUE),
           sl = sum(l, na.rm = TRUE), sc = sum(y > 0L))
  })
  expect_dplyr_muffled(f42w_df(), function(d) mutate(d, z = y - sum(y), w = sum(y) * 2L))
})

test_that("grouped window sum() of int/logical is integer", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  expect_dplyr_muffled(f42w_df(), function(d) {
    d |> group_by(g) |>
      mutate(s = sum(y), sm = sum(m), smr = sum(m, na.rm = TRUE),
             sl = sum(l, na.rm = TRUE), z = y - sum(y))
  })
  expect_dplyr_muffled(f42w_df(), function(d) mutate(d, s = sum(y), .by = g))
})

test_that("zero-row window sum() is integer", {
  skip_if_no_gpu()
  expect_dplyr_muffled(f42w_df()[0, ], function(d) mutate(d, s = sum(y), sl = sum(l)))
  expect_dplyr_muffled(f42w_df()[0, ], function(d) d |> group_by(g) |> mutate(s = sum(y)))
})

test_that("sums of exactly M and -M stay integer", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- data.frame(g = c(1, 1, 2, 2), v = c(M - 5L, 5L, -M + 1L, -1L))
  expect_dplyr_muffled(df, function(d) mutate(d, s = sum(v)))
  expect_dplyr_muffled(df, function(d) d |> group_by(g) |> mutate(s = sum(v)))
})

test_that("lazy: an overflowing window sum is double, like dplyr (the call runs at the verb)", {
  skip_if_no_gpu()
  big <- f42w_big()
  expect_dplyr_muffled(big, function(d) mutate(d, s = sum(v)))
  expect_dplyr_muffled(big, function(d) mutate(d, z = sum(v) + 1L))
  expect_dplyr_muffled(big, function(d) d |> group_by(g) |> mutate(s = sum(v)) |> mutate(t = s + 1L))
  expect_dplyr_muffled(big, function(d) mutate(d, s = sum(v), .by = g))
  # the result is lazy with nothing pending, and a pending plan ran first
  lz <- as_lazy(tbl_gpu(big))
  out <- mutate(filter(lz, v > 0L), s = sum(v))
  expect_true(is_lazy(out))
  expect_false(has_pending_ops(out))
})

test_that("lazy: a BOOL8 window sum stays a pending step", {
  skip_if_no_gpu()
  lz <- as_lazy(tbl_gpu(data.frame(g = c(1, 1, 2), l = c(TRUE, FALSE, TRUE))))
  expect_true(has_pending_ops(mutate(lz, s = sum(l))))
  expect_true(has_pending_ops(mutate(lz, s = sum(l), .by = g)))
})

test_that("filter() on an overflowing integer sum keeps matching dplyr", {
  skip_if_no_gpu()
  big <- f42w_big()
  expect_dplyr_muffled(big, function(d) filter(d, sum(v) > 0))
  expect_dplyr_muffled(big, function(d) d |> group_by(g) |> filter(sum(v) > 10))
})

test_that("filter() on integer arithmetic over a window sum drops overflowed rows", {
  skip_if_no_gpu()
  d <- data.frame(g = c(1, 1, 2, 2), x = c(M - 5L, 5L, 1L, 2L))
  expect_dplyr_muffled(d, function(t) t |> group_by(g) |> filter(sum(x) + 1L > 0L))
  e <- data.frame(x = c(2L, 1L), y = c(1000000000L, 1000000000L))
  expect_dplyr_overflow(e, function(t) filter(t, x * sum(y) > 0L))
})

test_that("filter() on arithmetic over a nested in-range window sum is integer arithmetic", {
  skip_if_no_gpu()
  e <- data.frame(x = c(2L, 1L), y = c(1000000000L, 1000000000L))
  expect_dplyr_overflow(e, function(t) filter(t, max(x * sum(y)) > 0L))
  d <- data.frame(g = c(1, 1, 2, 2), x = c(2L, 1L, 1L, 1L),
                  y = c(1000000000L, 1000000000L, 1L, 1L))
  expect_dplyr_muffled(d, function(t) filter(t, max(x * sum(y)) > 0L, .by = g))
})

test_that("summarise() of a row-level window over arithmetic on a nested sum is integer", {
  skip_if_no_gpu()
  expect_dplyr_muffled(
    data.frame(x = c(1L, 2L, 3L)), function(t) summarise(t, m = dplyr::last(cumsum(x * sum(x))))
  )
  expect_dplyr_muffled(
    data.frame(x = c(50000L, 50000L)), function(t) summarise(t, m = dplyr::last(cumsum(x * sum(x))))
  )
})

# When one integer window sum overflows, the sums that fit are still integers, so
# integer arithmetic on them still overflows to NA with a warning.
test_that("summarise(): an overflowing sum doesn't turn in-range sums into doubles", {
  skip_if_no_gpu()
  e <- data.frame(x = c(1L, 1L), y = c(M, 5L), z = c(50000L, 50000L))
  expect_dplyr_overflow(e, function(t) summarise(t, m = max(x * sum(y) + z * sum(z))))
  d <- data.frame(g = c(1, 1, 2, 2), x = c(M, 5L, 50000L, 50000L))
  expect_dplyr_overflow(d, function(t) summarise(t, m = max(x * sum(x)), .by = g))
  expect_dplyr_overflow(d, function(t) t |> group_by(g) |> summarise(m = max(x * sum(x))))
  expect_dplyr_overflow(d, function(t) summarise(t, m = dplyr::last(cumsum(x * sum(x))), .by = g))
})

test_that("summarise() of an overflowing window sum warns at the verb on a lazy table", {
  skip_if_no_gpu()
  e <- data.frame(x = c(1L, 1L), y = c(M, 5L), z = c(50000L, 50000L))
  d <- data.frame(g = c(1, 1, 2, 2), x = c(M, 5L, 50000L, 50000L))
  overflow <- "NAs produced by integer overflow"
  expect_warning(summarise(tbl_gpu(e), m = max(x * sum(y) + z * sum(z))), overflow)
  expect_warning(summarise(group_by(tbl_gpu(d), g), m = max(x * sum(x))), overflow)
})

test_that("filter(): an overflowing group's sum doesn't hide another group's overflow", {
  skip_if_no_gpu()
  d <- data.frame(g = c(1, 1, 2, 2), x = c(M, 5L, 50000L, 50000L))
  expect_dplyr_overflow(d, function(t) filter(t, x * sum(x) > 0L, .by = g))
  expect_dplyr_overflow(d, function(t) t |> group_by(g) |> filter(x * sum(x) > 0L))
  # a lazy table runs an integer window sum at the verb, as eager does
  for (lazy in c(FALSE, TRUE)) {
    expect_warning(filter(tbl_gpu(d, lazy = lazy), x * sum(x) > 0L, .by = g), "NAs produced by integer overflow")
  }
})
