# Signed zeros on the GPU. R's `-0` is a call to unary minus, so the literal and
# `-x` on a zero column must both give IEEE -0; R's sum(), mean() and cumsum()
# start from +0 and so never return -0, but a mean() that underflows can.
# f67_check() (helper-parity-F67.R) compares every zero's sign.

# Tests see the package namespace, which doesn't import these; bind dplyr's
# own functions here, as library(dplyr) would for a user.
for (fn in c("if_else", "case_when", "coalesce", "recode", "replace_values", "replace_when",
             "lag", "lead", "cummean", "order_by", "first", "last")) {
  assign(fn, getExportedValue("dplyr", fn))
}

# --- a -0 literal, constant or scalar -----------------------------------------

test_that("division by a -0 literal gives dplyr's infinities", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, -1, 0, NA, Inf, -2.5))
  f67_check(df, function(d) {
    mutate(d,
      a = x / -0, b = x / -0.0, c = x / -(0), e = 1 / (x * -0),
      f = x / (-1 * 0), g = x / (0 * -1), h = x / -(-0)
    )
  })
})

test_that("unary minus of a zero column gives the opposite signed zero", {
  skip_if_no_gpu()
  df <- data.frame(x = c(0, -0, 1, -1, NA, Inf))
  f67_check(df, function(d) mutate(d, n = -x, nn = -(-x), r = 1 / -x, p = 1 / (-x + 0)))
})

test_that("a -0 constant column and -0 in value positions keep the sign", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, -1, 0, NA), y = c(NA, 2, NA, 3))
  f67_check(df, function(d) mutate(d, z = -0, w = x / z))
  f67_check(df, function(d) {
    mutate(d,
      a = if_else(x > 5, 1, -0), b = coalesce(y, -0),
      c = case_when(x > 0 ~ -0, .default = 1), e = (x - x) + -0
    )
  })
})

test_that("filter() and grouped mutate() see the -0 literal's sign", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, -1, 0, 2, -3), g = c("a", "a", "b", "b", "b"))
  f67_check(df, function(d) filter(d, x / -0 < 0))
  f67_check(df, function(d) filter(d, 1 / (-(x - x)) < 0))
  f67_check(df, function(d) d |> group_by(g) |> mutate(r = x / -0, s = 1 / (x * -0)))
})

test_that("integer -0L is plain 0", {
  skip_if_no_gpu()
  df <- data.frame(i = c(1L, -1L, 0L, NA), x = c(1, -1, 0, NA))
  f67_check(df, function(d) {
    mutate(d, a = x / -0L, b = -i, c = i * -0L, e = i / -0L, f = i - -0L)
  })
})

test_that("sign(), atan2() and recode() with signed zeros match dplyr", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, -1, 0, -0, NA))
  f67_check(df, function(d) mutate(d, s = sign(x * -0), t = sign(-x)), native = FALSE)
  f67_check(df, function(d) mutate(d, a = atan2(-0, x), b = atan2(x * -0, -1)), native = FALSE)
  f67_check(df, function(d) {
    mutate(d, r = recode(x, `0` = "zero", .default = "other"))
  }, native = FALSE)
})

test_that("a -0 that R evaluates (environment, !!, folded constant, lag default) keeps its sign", {
  skip_if_no_gpu()
  z <- -0
  k <- -1
  df <- data.frame(x = c(1, -1, 0, 2), y = c(NA, 2, NA, 3), g = c("a", "b", "a", "b"))
  f67_check(df, function(d) {
    mutate(d,
      a = x / z, b = x / (k * 0), m = x / !!(-0), c = if_else(x > 5, 1, z),
      e = case_when(x > 0 ~ z, .default = 1), w = coalesce(y, z)
    )
  })
  f67_check(df, function(d) {
    mutate(d, rv = replace_values(x, 0 ~ z), rw = replace_when(x, x == 0 ~ z))
  })
  f67_check(df, function(d) mutate(d, l = lag(x, default = z), l2 = lead(x, default = -0)))
  f67_check(df, function(d) d |> group_by(g) |> mutate(a = x / z, l = lag(x, default = z)))
  f67_check(df, function(d) filter(d, x / z < 0))
  f67_check(df, function(d) filter(d, x / (k * 0) > 0))
  f67_check(df[df$x != 0, ], function(d) summarise(d, n = sum(x / z > 0), p = sum(x / (k * 0) > 0)))
})

test_that("a product that evaluates to -0 keeps its sign in value positions", {
  skip_if_no_gpu()
  k <- -1
  df <- data.frame(x = c(1, -1, 0, NA), y = c(NA, 2, NA, 3))
  f67_check(df, function(d) {
    dplyr::mutate(d,
      a = dplyr::if_else(x > 5, 1, -1 * 0), b = dplyr::coalesce(y, -1 * 0),
      c = dplyr::case_when(x > 0 ~ -1 * 0, .default = 1), e = dplyr::na_if(y, 2) + (-1 * 0)
    )
  })
  # k * 0 is folded by the IR (ir_fold_literal_call()) to a -0 double
  f67_check(df, function(d) {
    dplyr::mutate(d,
      a = dplyr::if_else(x > 5, 1, k * 0), b = dplyr::coalesce(y, k * 0),
      c = dplyr::case_when(x > 0 ~ k * 0, .default = 1), e = x / (k * 0)
    )
  })
})

test_that("an AST literal holds a real -0 on the device", {
  skip_if_no_gpu()
  z <- -0
  k <- -1
  df <- data.frame(x = c(1, -1, 0, 2, NA))
  # every slot that takes a scalar: arithmetic, comparison, the if_else scalar
  # overloads and the missing slot, fold_clauses values, shift defaults
  f67_check(df, function(d) mutate(d, a = x / z, b = 1 / (x * z), c = x / !!(-0), e = x / (k * 0)))
  f67_check(df, function(d) mutate(d, a = if_else(x > 1, z, x), b = if_else(x > 1, x, z),
                                   c = if_else(x > 1, 1, 2, missing = z)))
  f67_check(df, function(d) mutate(d, a = case_when(x > 0 ~ z, x < 0 ~ 5, .default = z),
                                   b = replace_values(x, 2 ~ z), c = replace_when(x, x > 1 ~ z)))
  f67_check(df, function(d) mutate(d, a = lag(x, default = z), b = lead(x, default = !!(-0)),
                                   c = lag(x, 2, default = k * 0)))
  f67_check(df, function(d) filter(d, x / z < 0))
  f67_check(df, function(d) filter(d, 1 / (x * !!(-0)) > 0))
  f67_check(df, function(d) mutate(d, a = z))
})

test_that("a -0 scalar still compares equal to 0", {
  skip_if_no_gpu()
  z <- -0
  df <- data.frame(x = c(1, -1, 0, -0, NA))
  f67_check(df, function(d) mutate(d, a = x == z, b = x > z, c = x >= !!(-0)))
  f67_check(df, function(d) filter(d, x == z))
})

# --- places that deduplicate by value: identical(0, -0) is TRUE -----------------

test_that("summarise() keeps aggregates that differ only in a zero's sign apart", {
  skip_if_no_gpu()
  z <- -0
  k <- -1
  df <- data.frame(x = c(1, 2, 3), g = c("a", "a", "b"))
  f67_check(df, function(d) {
    summarise(d, a = sum(x / z), b = sum(x / 0), n = sum(x / 0 < 0), m = sum(x / (k * 0) < 0))
  })
  f67_check(df, function(d) summarise(d, b = sum(x / 0), a = sum(x / z)))
  f67_check(df, function(d) {
    d |> group_by(g) |> summarise(b = sum(x / 0), a = sum(x / z), m = sum(x / (k * 0) < 0))
  })
})

test_that("a window argument in summarise() keeps 0 and -0 apart", {
  skip_if_no_gpu()
  z <- -0
  df <- data.frame(x = c(1, 2, 3), g = c("a", "a", "b"))
  f67_check(df, function(d) summarise(d, a = sum(cumsum(x / z)), b = sum(cumsum(x / 0))))
  f67_check(df, function(d) summarise(d, b = last(cumsum(x / 0)), a = last(cumsum(x / z))))
  f67_check(df, function(d) {
    d |> group_by(g) |> summarise(a = sum(cumsum(x / 0)), b = sum(cumsum(x / z)))
  })
})

test_that("reframe() keeps aggregates that differ only in a zero's sign apart", {
  skip_if_no_gpu()
  z <- -0
  df <- data.frame(x = c(1, 2, 3), g = c("a", "a", "b"))
  # (a column-free value from the environment sends reframe() to the CPU, so
  # the -0 is spliced in)
  f67_check(df, function(d) {
    d |> group_by(g) |> reframe(a = quantile(x / !!z, c(0.25, 0.75), names = FALSE), b = quantile(x / 0, c(0.25, 0.75), names = FALSE))
  })
  f67_check(df, function(d) {
    d |> group_by(g) |> reframe(b = quantile(x / 0, c(0.25, 0.75), names = FALSE), a = quantile(x / !!z, c(0.25, 0.75), names = FALSE))
  })
})

test_that("the colwise memo keeps functions that differ only in a zero's sign apart", {
  skip_if_no_gpu()
  z <- -0
  f_neg <- eval(bquote(function(v) v / .(z)))
  f_pos <- function(v) v / 0
  df <- data.frame(x = c(1, -1, 2))
  f67_check(df, function(d) mutate_at(d, "x", list(a = f_neg, b = f_pos)))
  f67_check(df, function(d) mutate_at(d, "x", list(b = f_pos, a = f_neg)))
})

test_that("the colwise memo keeps extra arguments 0 and -0 apart", {
  # `<function />`(v, <extra>) is rewritten to the plain call `v / <extra>`
  schema <- list(names = "v", types = "FLOAT64")
  dot <- function(extra) rlang::new_quosure(as.call(list(`/`, as.name("v"), extra)), globalenv())
  for (dots in list(colwise_rewrite_dots(list(a = dot(0), b = dot(-0)), schema),
                    colwise_rewrite_dots(list(b = dot(-0), a = dot(0)), schema))) {
    expect_false(colwise_has_fn_head(rlang::quo_get_expr(dots$a)))
    expect_false(colwise_has_fn_head(rlang::quo_get_expr(dots$b)))
    expect_identical(rlang::eval_tidy(dots$a, list(v = 1)), Inf)
    expect_identical(rlang::eval_tidy(dots$b, list(v = 1)), -Inf)
  }
})

# --- sum(), mean() and cumsum() of negative zeros --------------------------------

test_that("sum(), mean() and cumsum() of negative zeros are +0, as in R", {
  skip_if_no_gpu()
  # R's sums start from +0, so they never return -0 (0 + -0 is +0).
  df <- data.frame(x = c(0, 0, 0, 0), y = c(-0, -0, -0, NA), g = c("a", "a", "b", "b"))
  f67_check(df, function(d) {
    summarise(d, s = sum(-x), m = mean(-x), sy = sum(y, na.rm = TRUE), my = mean(y, na.rm = TRUE))
  })
  f67_check(df, function(d) {
    d |> group_by(g) |> summarise(s = sum(-x), m = mean(-x), sy = sum(y, na.rm = TRUE))
  })
  f67_check(df, function(d) mutate(d, c = cumsum(-x), cy = cumsum(y), cm = cummean(-x)))
  f67_check(df, function(d) {
    d |> group_by(g) |> mutate(s = sum(-x), m = mean(-x), c = cumsum(-x))
  })
})

test_that("sum(), mean() and cumsum() of -0 are +0 in ungrouped mutate() and in filter()", {
  skip_if_no_gpu()
  df <- data.frame(x = c(0, 0, 0, 0), y = c(-0, -0, -0, NA), g = c("a", "a", "b", "b"))
  f67_check(df, function(d) {
    mutate(d, s = sum(-x), m = mean(-x), sy = sum(y, na.rm = TRUE), c = cumsum(y), cm = cummean(y))
  })
  f67_check(df, function(d) mutate(d, c = order_by(g, cumsum(y))))
  f67_check(df, function(d) d |> group_by(g) |> filter(1 / sum(-x) > 0))
  f67_check(df, function(d) d |> group_by(g) |> mutate(c = cumsum(y), m = mean(y), s = sum(y)))
})

test_that("cumsum() of a -0 prefix is +0, and later values keep their signs", {
  skip_if_no_gpu()
  # A prefix sum can only be -0 while every value so far is -0; past that, R's
  # and the GPU's running sums are the same numbers.
  df <- data.frame(x = c(-0, -0, -2, 2, -0, NaN, 1), g = c(1L, 1L, 1L, 1L, 2L, 2L, 2L))
  f67_check(df, function(d) mutate(d, c = cumsum(x), m = cummean(x)))
  f67_check(df, function(d) d |> group_by(g) |> mutate(c = cumsum(x), s = sum(x), m = mean(x)))
  f67_check(df, function(d) d |> group_by(g) |> summarise(s = sum(x), m = mean(x)))
})

test_that("an ungrouped cumsum() is decided by its first row in scan order", {
  skip_if_no_gpu()
  # Stored first rows are not what the scan sees first under order_by(): the
  # scan of y by o starts -0, -0, NA; by -o it starts 1. z starts with NA, so
  # every row is NA (R stops at the first NA), -0 rows after it included.
  df <- data.frame(y = c(1, -0, -0, NA, -0), o = c(5, 1, 2, 3, 4), z = c(NA, -0, -0, 1, -0),
                   w = c(-0, -0, 2, -0, -0))
  # (order_by(o, cummean(y)) is left out: it ignores the order, a separate gap)
  f67_check(df, function(d) mutate(d, c = order_by(o, cumsum(y))))
  f67_check(df, function(d) mutate(d, c = order_by(-o, cumsum(y)), r = order_by(-o, cumsum(w))))
  f67_check(df, function(d) mutate(d, c = cumsum(y), cz = cumsum(z), cw = cumsum(w), mw = cummean(w)))
})

test_that("rowwise sum() and mean() of -0 operands are +0", {
  skip_if_no_gpu()
  df <- data.frame(a = c(-0, -0, 1), b = c(-0, NA, -1))
  f67_check(df, function(d) {
    d |> rowwise() |> mutate(s = sum(c(a, b)), m = mean(c(a, b)), sr = sum(c(a, b), na.rm = TRUE),
                             mr = mean(c(a, b), na.rm = TRUE))
  })
})

test_that("rowwise sum() and mean() start from +0 whatever the operand types", {
  skip_if_no_gpu()
  df <- data.frame(a = c(-0, -0, -0, 1), b = c(-0, NA, -0, -1), i = c(0L, 1L, NA, 2L))
  f67_check(df, function(d) {
    d |> rowwise() |> mutate(s1 = sum(c(a)), m1 = mean(c(a)), s = sum(c(b, a)),
                             sr = sum(c(b, a), na.rm = TRUE), mr = mean(c(b, a), na.rm = TRUE))
  })
  f67_check(df, function(d) d |> rowwise() |> mutate(s = sum(c(i, a, b)), m = mean(c(i, a))))
})

test_that("long sum/mean/cumsum results with many negative zeros are +0", {
  skip_if_no_gpu()
  # Long results (> 65536 rows) are searched for a -0 first.
  set.seed(6701)
  n <- 2e5
  g <- rep(seq_len(n / 2), each = 2)
  y <- ifelse(g %% 3 == 0, -0, runif(n))
  y[seq_len(1e5)] <- -0
  df <- data.frame(y = y, g = g, h = rep(1:10, each = n / 10))
  f67_check(df, function(d) d |> group_by(g) |> summarise(s = sum(y), m = mean(y)))
  f67_check(df, function(d) mutate(d, c = cumsum(y), cm = cummean(y)))
  f67_check(df, function(d) d |> group_by(h) |> mutate(c = cumsum(y), s = sum(y)))
})

test_that("a long grouped result with -0 in one group far from the start is +0 there", {
  skip_if_no_gpu()
  set.seed(6704)
  n <- 2e5
  g <- rep(seq_len(1000), each = n / 1000)
  y <- runif(n)
  y[g == 777] <- -0
  df <- data.frame(y = y, g = g, k = rep(seq_len(n / 2), each = 2))
  f67_check(df, function(d) d |> group_by(g) |> mutate(c = cumsum(y), m = cummean(y)))
  # 1e5 groups, one of them all -0, so the per-group result is long
  df$y[df$k != 54321 & df$y == 0] <- 0.5
  f67_check(df, function(d) d |> group_by(k) |> summarise(s = sum(y), m = mean(y)))
})

# --- mean() that underflows -------------------------------------------------------
#
# R's mean() divides its sum by n, so a tiny negative sum can round to -0
# (mean(c(-5e-324, 0, 0, 0)) is -0), while a group of only -0 values has a +0
# sum and so a +0 mean. (A window mean(x, na.rm = TRUE) runs on the CPU, so
# mutate() cases use mean(x) only.)

test_that("a mean() that underflows to zero keeps R's -0 (summarise)", {
  skip_if_no_gpu()
  df <- data.frame(x = c(-5e-324, 0, 0, 0), y = c(-5e-324, NA, 0, 0))
  f67_check(df, function(d) {
    summarise(d, m = mean(x), r = mean(y, na.rm = TRUE), s = sum(x))
  })
  f67_check(df, function(d) summarise(d, m = mean(x)))
  # Half of the smallest subnormal: a tie that rounds to even, -0.
  f67_check(data.frame(x = c(-5e-324, 0)), function(d) summarise(d, m = mean(x)))
  # Positive underflow is +0; a mean that doesn't underflow is unchanged.
  f67_check(data.frame(x = c(5e-324, 0, 0, 0)), function(d) summarise(d, m = mean(x)))
  f67_check(data.frame(x = c(-1e-323, 0, 0)), function(d) summarise(d, m = mean(x)))
})

test_that("a mean() that underflows to zero keeps R's -0 (ungrouped mutate)", {
  skip_if_no_gpu()
  df <- data.frame(x = c(-5e-324, 0, 0, 0), y = c(-5e-324, NA, 0, 0))
  f67_check(df, function(d) mutate(d, m = mean(x), my = mean(y)))
})

test_that("grouped mean() gives -0 for an underflow and +0 for all -0 values", {
  skip_if_no_gpu()
  df <- data.frame(
    g = c(1L, 1L, 1L, 1L, 2L, 2L, 3L, 4L, 4L, 5L, 5L),
    x = c(-5e-324, 0, 0, 0, 1, 2, -0, -5e-324, NA, -0, NA)
  )
  f67_check(df, function(d) d |> group_by(g) |> summarise(m = mean(x)))
  f67_check(df, function(d) d |> group_by(g) |> summarise(m = mean(x, na.rm = TRUE), s = sum(x, na.rm = TRUE)))
  f67_check(df, function(d) d |> group_by(g) |> mutate(m = mean(x)))
  # first() puts the whole summarise() on cudf's sort-based groupby, whose
  # SUM of an all -0 group is -0 (the hash groupby's starts from +0).
  f67_check(df, function(d) d |> group_by(g) |> summarise(m = mean(x), s = sum(x), f = first(x)))
  f67_check(df, function(d) {
    d |> group_by(g) |> summarise(m = mean(x, na.rm = TRUE), s = sum(x, na.rm = TRUE), f = first(x))
  })
})

test_that("many groups: underflowing means stay -0, all -0 groups become +0", {
  skip_if_no_gpu()
  # More than 65536 groups: a result this long is searched for a -0 first (the
  # window mutate, and the summarise with first() on the sort-based groupby).
  n_g <- 70000L
  g <- rep(seq_len(n_g), each = 2L)
  x <- rep(c(-5e-324, 0), n_g)
  x[g %% 3L == 0L] <- -0
  x[g %% 7L == 0L] <- c(1, 2)
  df <- data.frame(g = g, x = x)
  f67_check(df, function(d) d |> group_by(g) |> summarise(m = mean(x)))
  f67_check(df, function(d) d |> group_by(g) |> summarise(m = mean(x), s = sum(x), f = first(x)))
  f67_check(df, function(d) d |> group_by(g) |> mutate(m = mean(x)))
})
