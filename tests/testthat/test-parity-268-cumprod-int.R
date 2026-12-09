# #268: cumprod() of an integer or logical column in mutate() must not wrap.
#
# R computes cumprod() in floating point and returns a double, so a running
# product past 2^63 (about 9.22e18) keeps growing. libcudf's product scan
# accumulates an INT32 value column in int64 and wrapped there, before the
# result was cast to the declared FLOAT64. Products near 2^63 and past it,
# ungrouped, grouped (`group_by()` and `.by`), with NA, logical, an expression
# argument, eager and lazy.

h268_both <- function(df, pipeline, ...) {
  expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

test_that("cumprod() of an integer column past 2^63 matches dplyr (#268)", {
  skip_if_no_gpu()
  h268_both(data.frame(i = rep(100L, 12)), function(d) mutate(d, p = cumprod(i)))
  h268_both(data.frame(i = 1:25), function(d) mutate(d, p = cumprod(i)))
  # negative factors: the sign alternates and the magnitude passes 2^63
  h268_both(data.frame(i = rep(-1000L, 10)), function(d) mutate(d, p = cumprod(i)))
  # beside them, inputs that never overflow keep matching: logical, no rows
  h268_both(data.frame(b = c(TRUE, TRUE, NA, FALSE, TRUE)), function(d) mutate(d, p = cumprod(b)))
  h268_both(data.frame(i = integer()), function(d) mutate(d, p = cumprod(i)))
})

test_that("a wrapped product would be visibly wrong: the values stay positive and grow (#268)", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    p <- collect(mutate(tbl_gpu(data.frame(i = 1:25), lazy = lazy), p = cumprod(i)))$p
    expect_type(p, "double")
    expect_true(all(p > 0))
    expect_true(all(diff(p) > 0))
    expect_equal(p[[25]], prod(as.double(1:25)))
  }
})

test_that("grouped cumprod() of an integer column past 2^63 matches dplyr (#268)", {
  skip_if_no_gpu()
  df <- data.frame(g = rep(c(2L, 1L), each = 25), i = c(1:25, 25:1))
  h268_both(df, function(d) mutate(d, p = cumprod(i), .by = g))
  h268_both(df, function(d) d |> group_by(g) |> mutate(p = cumprod(i)))
  # groups interleaved
  df2 <- data.frame(g = rep(1:2, 25), i = rep(c(30L, 7L), 25))
  h268_both(df2, function(d) d |> group_by(g) |> mutate(p = cumprod(i)))
  # a logical column, a per-group constant (the parser rewrites
  # cumprod(max(i)) itself, R/ir.R) and no rows
  df3 <- data.frame(g = c(1L, 2L, 1L, 2L, 1L), b = c(TRUE, FALSE, TRUE, TRUE, NA))
  h268_both(df3, function(d) d |> group_by(g) |> mutate(p = cumprod(b)))
  df4 <- data.frame(g = rep(1:2, each = 25), i = c(rep(40L, 25), 1:25))
  h268_both(df4, function(d) d |> group_by(g) |> mutate(p = cumprod(max(i)), q = cumprod(i)))
  h268_both(df[0, ], function(d) d |> group_by(g) |> mutate(p = cumprod(i)))
})

test_that("cumprod() of an integer column with NA past 2^63 matches dplyr (#268)", {
  skip_if_no_gpu()
  h268_both(data.frame(i = c(1:22, NA, 2L)), function(d) mutate(d, p = cumprod(i)))
  df <- data.frame(g = rep(1:2, each = 23), i = c(1:21, NA, 3L, 1:23))
  h268_both(df, function(d) mutate(d, p = cumprod(i), .by = g))
})

test_that("cumprod() of a computed integer argument past 2^63 matches dplyr (#268)", {
  skip_if_no_gpu()
  h268_both(data.frame(i = 1:25), function(d) mutate(d, p = cumprod(i + 1L)))
  h268_both(data.frame(i = 1:25), function(d) mutate(d, p = cumprod(i * 1000L)))
})

