# summarise(): types and values that a GPU aggregation gives differently from R.
#
# dplyr 1.2.1 contract (verified with real dplyr on plain tibbles):
# - A factor grouping column stays a factor (levels kept) in the result,
#   whatever the dots do (temp columns, .by, .groups = "keep", key override).
# - dplyr evaluates each dot per group. An aggregate inside an aggregate
#   reduces a length-1 value: sum(mean(n)) is the mean, sum(n()) the group
#   size, sd(mean(n)) is NA. When the argument is still length n
#   (sum(n - mean(n))), recycling makes it a per-row expression.
# - sum() of an integer or logical column is integer (0L for 0 rows or an
#   all-NA group with na.rm, NA_integer_ for NA without na.rm). When a sum
#   leaves R's integer range (+-(2^31 - 1)), base R returns a double, and one
#   overflowing group makes the whole column double. A lazy table runs a
#   summarise() with an INT32 sum() at the verb, as an eager one does, so the
#   type comes from the data; only a BOOL8 sum stays a pending step, with a
#   static integer schema (`cuplyr_error_sum_overflow` past 2^31 TRUE rows).
# - min()/max() of a logical column is integer. A group that is empty after
#   na.rm, or a 0-row input, makes the column double with Inf/-Inf and a
#   warning (base R's "no non-missing arguments to min; returning Inf").
# - Non-syntactic column names work inside aggregates.
# - An unnamed data-frame result is spliced into columns, and across()
#   evaluates every column from the input (not sequentially).

f34_parity <- function(df, pipeline, ...) suppressWarnings(expect_dplyr_both(df, pipeline, ...))

f34_df <- function() {
  data.frame(
    f = factor(c("b", "a", "b", "c", NA, "a"), levels = c("b", "a", "c", "z")),
    h = c("p", "p", "q", "q", "q", "p"),
    g = c(1, 1, 2, 2, 2, 3),
    n = c(1L, 2L, 3L, 4L, 5L, 6L),
    m = c(1L, 2L, NA, NA, NA, 6L),          # group g == 2 all NA
    x = c(1.5, 2, NA, 4, 5, 6),
    l = c(TRUE, FALSE, NA, TRUE, FALSE, TRUE),
    stringsAsFactors = FALSE
  )
}

f34b_df <- function() {
  data.frame(
    g = c(1, 1, 2, 2, 2, 3),
    l = c(TRUE, FALSE, NA, TRUE, FALSE, TRUE),
    l2 = c(TRUE, FALSE, NA, NA, NA, TRUE),     # group g == 2 all NA
    n = c(1L, 2L, 3L, 4L, 5L, 6L),
    `my x` = c(1, 2, 3, 4, 5, 6),
    check.names = FALSE
  )
}

f34_big <- function() {
  data.frame(
    g = c(1, 1, 2, 2),
    v = c(.Machine$integer.max, 1L, 5L, 6L)
  )
}

# -----------------------------------------------------------------------------
# Factor group keys keep their levels
# -----------------------------------------------------------------------------

test_that("factor key stays a factor when a dot builds a temp column", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> group_by(f) |> summarise(a = sum(n > 1), b = mean(x * 2, na.rm = TRUE))
  }, arrange_by = "f")
})

test_that("factor key with a second key and .groups = 'keep'", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> group_by(f, h) |> summarise(a = sum(n > 1), .groups = "keep")
  }, arrange_by = c("f", "h"))
})

test_that("factor .by key stays a factor with a temp column", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> summarise(a = mean(n * 2), .by = f)
  })
})

test_that("factor key after pending lazy ops, with a temp column", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> filter(n > 1) |> group_by(f) |> summarise(a = sum(x > 1, na.rm = TRUE))
  }, arrange_by = "f")
})

test_that("an overridden second key with a temp column leaves the factor key intact", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> group_by(f, h) |> summarise(h = sum(n > 1))
  }, arrange_by = "f")
})

test_that("factor key with a window-in-summarise argument", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> group_by(f) |> summarise(s = sum(cumsum(x)))
  }, arrange_by = "f")
})

# -----------------------------------------------------------------------------
# Nested aggregates
# -----------------------------------------------------------------------------

test_that("aggregate of an aggregate, ungrouped", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> summarise(s = sum(mean(n)), k = sum(n()), v = sd(mean(n)),
                   p = sum(mean(n) + 1))
  })
  # an inner na.rm (a separate call, so a fallback of the dot above can't hide it)
  f34_parity(f34_df(), function(d) d |> summarise(q = sum(mean(x, na.rm = TRUE))))
})

test_that("aggregate of an aggregate, grouped", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> group_by(g) |>
      summarise(s = sum(mean(n)), k = sum(n()), v = var(mean(n)),
                p = sum(mean(n) + 1))
  }, arrange_by = "g")
  f34_parity(f34_df(), function(d) {
    d |> group_by(g) |> summarise(q = sum(max(x, na.rm = TRUE)))
  }, arrange_by = "g")
})

test_that("aggregate of an aggregate with .by", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> summarise(s = sum(mean(n)), k = sum(n()), .by = g)
  })
})

test_that("aggregate of an aggregate after pending lazy ops", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> filter(n > 1) |> group_by(g) |> summarise(s = sum(mean(n)), k = sum(n()))
  }, arrange_by = "g")
})

test_that("length-n arguments with an inner aggregate still match dplyr, eager and lazy", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> group_by(g) |>
      summarise(s = sum(n - mean(n)), t = sum(n * mean(n)), c = sum(cumsum(n)))
  }, arrange_by = "g")
  f34_parity(f34_df(), function(d) {
    d |> summarise(s = sum(n - mean(n)), t = mean(x - min(x, na.rm = TRUE), na.rm = TRUE))
  })
})

test_that("length-n window arguments stay on the GPU", {
  skip_if_no_gpu()
  expect_dplyr_native(f34_df(), function(d) {
    d |> group_by(g) |> summarise(s = sum(n - mean(n)), c = sum(cumsum(n)))
  })
})

# -----------------------------------------------------------------------------
# Sum() of integer / logical is integer
# -----------------------------------------------------------------------------

test_that("sum() of integer and logical is integer, grouped", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> group_by(g) |>
      summarise(s = sum(n), s2 = sum(m, na.rm = TRUE), s3 = sum(m),
                sl = sum(l, na.rm = TRUE), sc = sum(n > 2))
  }, arrange_by = "g")
})

test_that("sum() of integer and logical is integer, ungrouped and .by", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> summarise(s = sum(n), s3 = sum(m), sl = sum(l), sc = sum(x > 2, na.rm = TRUE))
  })
  f34_parity(f34_df(), function(d) {
    d |> summarise(s = sum(n), s2 = sum(m, na.rm = TRUE), .by = h)
  })
})

test_that("sum() of integer over 0 rows is 0L", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> filter(n > 100) |> summarise(s = sum(n), sl = sum(l))
  })
})

test_that("where(is.integer) after sum(<int>) selects the sum", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> summarise(s = sum(n), mx = mean(x)) |> select(where(is.integer))
  })
})

test_that("integer arithmetic downstream of sum(<int>) stays integer", {
  skip_if_no_gpu()
  f34_parity(f34_df(), function(d) {
    d |> group_by(g) |> summarise(s = sum(n)) |> mutate(t = s + 1L)
  }, arrange_by = "g")
})

test_that("sums at the int32 boundary stay integer", {
  skip_if_no_gpu()
  df <- data.frame(v = c(.Machine$integer.max - 1L, 1L))
  f34_parity(df, function(d) d |> summarise(s = sum(v)))
})

test_that("an overflowing integer sum is dplyr's double (a lazy summarise runs at the verb)", {
  skip_if_no_gpu()
  # -2^31 is NA_integer_ in R, so it is outside R's integer range
  neg <- data.frame(v = c(-.Machine$integer.max, -1L))
  f34_parity(neg, function(d) d |> summarise(s = sum(v)))
  f34_parity(f34_big(), function(d) d |> summarise(s = sum(v)))
  f34_parity(f34_big(), function(d) d |> group_by(g) |> summarise(s = sum(v)), arrange_by = "g")
  f34_parity(f34_big(), function(d) {
    d |> group_by(g) |> summarise(s = sum(v)) |> mutate(t = s + 1L)
  }, arrange_by = "g")
  lz <- as_lazy(tbl_gpu(f34_big()))
  out <- lz |> filter(v > 0L) |> summarise(s = sum(v))
  expect_true(is_lazy(out))
  expect_false(has_pending_ops(out))
  # a BOOL8 sum stays a pending step
  lb <- as_lazy(tbl_gpu(data.frame(g = c(1, 1, 2), l = c(TRUE, FALSE, TRUE))))
  expect_true(has_pending_ops(summarise(lb, s = sum(l))))
})

# A reducer whose length-1 result feeds another window (row-level or a
# non-idempotent reducer) inside an argument that is otherwise length n: dplyr
# runs that window over one value.
f34_nest_df <- function() {
  data.frame(g = c(1, 1, 2, 2, 2), n = c(1L, 2L, 3L, 4L, 5L))
}

test_that("a reducer feeding another window inside the argument", {
  skip_if_no_gpu()
  df <- f34_nest_df()
  f34_parity(df, function(d) d |> summarise(a = sum(dplyr::cummean(mean(n)))))
  f34_parity(df, function(d) d |> summarise(b = sum(n - sum(mean(n)))))
  f34_parity(df, function(d) d |> summarise(e = sum(n - sd(mean(n)))))
  f34_parity(df, function(d) {
    d |> group_by(g) |> summarise(c = sum(dplyr::lag(mean(n)) + n, na.rm = TRUE))
  }, arrange_by = "g")
})

test_that("common window arguments match dplyr and stay on the GPU", {
  skip_if_no_gpu()
  df <- f34_nest_df()
  expect_dplyr_native(df, function(d) {
    d |> group_by(g) |>
      summarise(a = sum(dplyr::cummean(n)), b = sum(dplyr::ntile(n, 2) == 1), c = mean(n == max(n)))
  })
})

# -----------------------------------------------------------------------------
# Min()/max() of logical
# -----------------------------------------------------------------------------

test_that("min()/max() of logical is integer", {
  skip_if_no_gpu()
  f34_parity(f34b_df(), function(d) {
    d |> group_by(g) |> summarise(mn = min(l), mx = max(l, na.rm = TRUE))
  }, arrange_by = "g")
  f34_parity(f34b_df(), function(d) d |> summarise(mn = min(l, na.rm = TRUE), mx = max(l2)))
})

test_that("logical min()/max() with an empty group is double Inf/-Inf and warns", {
  skip_if_no_gpu()
  f34_parity(f34b_df(), function(d) {
    d |> group_by(g) |> summarise(mn = min(l2, na.rm = TRUE), mx = max(l2, na.rm = TRUE))
  }, arrange_by = "g")
  expect_warning(
    tbl_gpu(f34b_df()) |> group_by(g) |> summarise(mx = max(l2, na.rm = TRUE)) |> collect(),
    "no non-missing arguments to max; returning -Inf"
  )
})

test_that("logical min()/max() over 0 rows is double Inf/-Inf and warns", {
  skip_if_no_gpu()
  f34_parity(f34b_df(), function(d) {
    d |> filter(n > 100) |> summarise(mn = min(l), mx = max(l))
  })
  expect_warning(
    tbl_gpu(f34b_df()) |> filter(n > 100) |> summarise(mn = min(l)) |> collect(),
    "no non-missing arguments to min; returning Inf"
  )
})

# -----------------------------------------------------------------------------
# Non-syntactic names
# -----------------------------------------------------------------------------

test_that("backticked column names work in summarise aggregates", {
  skip_if_no_gpu()
  f34_parity(f34b_df(), function(d) {
    d |> summarise(s = sum(`my x`), m = mean(`my x` * 2), k = n_distinct(`my x`))
  })
  f34_parity(f34b_df(), function(d) {
    d |> group_by(g) |> summarise(s = max(`my x`), m = mean(`my x` + n))
  }, arrange_by = "g")
})

test_that("backticked column names stay on the GPU", {
  skip_if_no_gpu()
  expect_dplyr_native(f34b_df(), function(d) {
    d |> group_by(g) |> summarise(s = sum(`my x`), m = mean(`my x` * 2))
  })
})

# -----------------------------------------------------------------------------
# The fallback runs the user's original dots
# -----------------------------------------------------------------------------

test_that("an unnamed data-frame result is spliced into columns", {
  skip_if_no_gpu()
  df <- data.frame(x = c(2, 3))
  f34_parity(df, function(d) d |> summarise(tibble::tibble(y = sum(x) * 2, z = 3)))
})

test_that("across() lambdas in summarise() see the input columns", {
  skip_if_no_gpu()
  df <- data.frame(x = 2, y = 4, z = 8)
  f34_parity(df, function(d) d |> summarise(across(everything(), ~ .x / y)))
  f34_parity(df, function(d) d |> summarise(a = 2, across(c(x, y, z), ~ .x / .data$y)))
})

test_that("grouped across() lambdas in summarise() see the input columns", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2), x = c(2, 4, 6), y = c(4, 4, 2))
  f34_parity(df, function(d) {
    d |> group_by(g) |> summarise(across(c(y, x), ~ sum(.x / y)))
  }, arrange_by = "g")
})
