# F123 acceptance: the silent-wrong results F118's campaign left undiagnosed.
#
# Case 1 (seeds 1252, 2046, 3121: row counts) is a fuzz-harness false
# positive, not a cuplyr bug: the generator draws the second table's join keys
# from dplyr's own intermediate result, so a key computed by a reduction
# (var/sd/sum) equals dplyr's double bit for bit and the GPU's only within the
# documented float tolerance; the exact-equality join then matches on one side
# only. The guards below pin the parts of that pipeline that are cuplyr's
# contract (exact keys join, `%in% NA_integer_` on a double).
#
# Case 2 (seed 2406): `%in%` cast the set to x's type on the GPU, so
# `TRUE %in% 4L` was TRUE and `1L %in% 1.5` was TRUE. Base R's match() compares
# in the common type of x and the set. The value-match verbs built on the same
# node (replace_values(), case_match(), recode_values()) cast the left-hand
# values to x's type with vctrs, which errors on a lossy cast.
#
# Case 3 (seed 829): a window function over an argument that has one value per
# group in dplyr (n(), cur_group_id(), an aggregate, or an expression of
# those) ran over n broadcast copies: `sum(n())` gave n^2, `lag(n())` gave n,
# `var(n())` gave 0. dplyr evaluates the call on the length-1 value and
# recycles it (R/mutate.R mutate_col(); R/rank.R; R/lead-lag.R).
#
# Case 4 (seed 847): double `%%` / `%/%` used cudf's PYMOD / FLOOR_DIV, which
# differ from R's myfmod() / myfloor() (src/main/arithmetic.c) for infinite
# divisors, NA by zero, and fractional divisors (`1 %/% 0.1` is 9 in R).

# (dplyr is not attached under tools/test-file: its helpers are called as dplyr::fn())

# The numeric columns equal dplyr's with -0 told from +0 (and NA from NaN),
# eager and lazy, on the GPU; `exact`: bit for bit.
f123_same_values <- function(df, p, exact = FALSE) {
  withr::local_options(cuplyr.fallback = "error")
  same <- if (exact) expect_identical else expect_equal
  # (base %% warns "probable complete loss of accuracy" for a huge x / y; cuplyr doesn't)
  want <- suppressWarnings(p(df))
  for (lazy in c(FALSE, TRUE)) {
    got <- dplyr::collect(p(tbl_gpu(df, lazy = lazy)))
    for (nm in names(want)[vapply(want, is.numeric, NA)]) {
      info <- sprintf("%s, lazy = %s: %s", nm, lazy, pipeline_text(p))
      expect_identical(is.nan(got[[nm]]), is.nan(want[[nm]]), info = info)
      same(got[[nm]], want[[nm]], info = info)
      same(1 / got[[nm]], 1 / want[[nm]], info = info)
    }
  }
}

# dplyr's error, eager and lazy: the same class and the same parent message.
f123_same_error <- function(df, p) {
  oracle <- tryCatch(p(df), error = identity)
  expect_s3_class(oracle, "error")
  for (lazy in c(FALSE, TRUE)) {
    info <- sprintf("lazy = %s: %s", lazy, pipeline_text(p))
    gpu <- tryCatch(dplyr::collect(p(tbl_gpu(df, lazy = lazy))), error = identity)
    expect_true(inherits(gpu, "error"), info = info)
    expect_identical(class(gpu), class(oracle), info = info)
    expect_identical(conditionMessage(gpu$parent), conditionMessage(oracle$parent), info = info)
  }
}

# ---------------------------------------------------------------------------
# Case 1: harness false positive (guards only)
# ---------------------------------------------------------------------------

test_that("F123 case 1: right_join on an exact aggregate key, then %in% NA_integer_", {
  skip_if_no_gpu()
  # var(c(1, 2, 3, 4, 5)) is exactly 2.5 in R and on the GPU.
  x <- tibble::tibble(b = c(1, 2, 3, 4, 5))
  y <- tibble::tibble(s1 = c(2.5, 2.5, 7))
  p <- function(t) {
    t |>
      summarise(s1 = var(b), s2 = dplyr::last(b), s3 = median(b)) |>
      right_join(upload_like(t, y), by = "s1") |>
      filter(.data[["s2"]] %in% NA_integer_)
  }
  expect_dplyr_both(x, p)
  p2 <- function(t) {
    t |>
      summarise(s1 = var(b), s2 = dplyr::last(b)) |>
      right_join(upload_like(t, y), by = "s1") |>
      filter(s2 %in% c(0L, NA_integer_) | s1 > 3)
  }
  expect_dplyr_both(x, p2, arrange_by = "s1")
})

# pmin() has no GPU implementation, so this mutate() runs on the CPU.
test_dplyr_both("F123 case 1: the seed-1252 aggregates agree with dplyr within tolerance",
  tibble::tibble(b = c(-0.77, 2.68, -0.31, 1.28, 8.58), c = c(1e+06, 0, -1, 0.5, -1)), function(t) {
    t |>
      mutate(a = pmin(b * c, c, na.rm = TRUE)) |>
      summarise(s1 = var(.data[["a"]], na.rm = TRUE), s2 = dplyr::last(a), s3 = median(.data[["b"]], na.rm = TRUE))
  })

# ---------------------------------------------------------------------------
# Case 2: %in% compares in the common type
# ---------------------------------------------------------------------------

f123_in_df <- tibble::tibble(
  k = c(1L, 1L, 2L, NA, 0L),
  a = c(1, 0.5, 1, 1, 3),
  l = c(TRUE, FALSE, NA, TRUE, FALSE),
  i = c(1L, 2L, NA, 4L, -3L),
  d = c(1, 2.5, NA, 4, -3),
  g = c(1L, 1L, 2L, 2L, 2L)
)

test_that("F123 case 2: the seed-2406 shape (a later dot reads the new logical k)", {
  skip_if_no_gpu()
  v1 <- 4L
  expect_dplyr_native(tibble::tibble(k = 1L, a = 1), function(t) mutate(t, k = k >= a, m1 = k %in% v1))
  expect_dplyr_native(f123_in_df, function(t) {
    mutate(t, k = dplyr::coalesce(k, 1L) >= a, m1 = k >= k & .data$k %in% .env$v1) |> ungroup()
  })
})

test_dplyr_native("F123 case 2: logical x %in% an integer or double set",
  f123_in_df, function(t) {
    mutate(t,
      m1 = l %in% 4L, m2 = l %in% c(0L, 4L), m3 = l %in% 2.5, m4 = l %in% 1L,
      m5 = l %in% c(NA, 3L), m6 = l %in% c(0, 1), m7 = l %in% c(1.5, NA),
      m8 = l %in% NA_integer_, m9 = l %in% c(-1L, 2L)
    )
  })

test_dplyr_native("F123 case 2: integer x %in% a double set with fractions",
  f123_in_df, function(t) {
    mutate(t,
      m1 = i %in% 1.5, m2 = i %in% c(2, 1.0000001), m3 = i %in% c(NA, 2.5),
      m4 = i %in% c(4, -3), m5 = i %in% 3e9, m6 = i %in% c(-2.5, 0.5),
      m7 = d %in% c(1L, 4L), m8 = i %in% TRUE, m9 = d %in% c(TRUE, NA)
    )
  })

test_that("F123 case 2: %in% in filter(), grouped mutate and conditionals", {
  skip_if_no_gpu()
  df <- f123_in_df
  expect_dplyr_native(df, function(t) filter(t, l %in% 2L))
  expect_dplyr_native(df, function(t) filter(t, i %in% 1.5 | l %in% 4L))
  expect_dplyr_native(df, function(t) filter(t, !(i %in% c(2.5, 4))))
  expect_dplyr_native(df, function(t) group_by(t, g) |> mutate(m = l %in% 4L))
  expect_dplyr_native(df, function(t) mutate(t, m = i %in% 1.5, .by = g))
  expect_dplyr_native(df, function(t) {
    mutate(t, a1 = dplyr::if_else(l %in% 4L, 1, 2), a2 = dplyr::case_when(i %in% 2.5 ~ 1, .default = 2))
  })
  expect_dplyr_native(df, function(t) summarise(t, n = sum(l %in% 4L), m = sum(i %in% c(1.5, 4))))
  expect_dplyr_native(df[0, ], function(t) mutate(t, m = l %in% 4L, m2 = i %in% 1.5))
})

test_that("F123 case 2: value-match verbs raise dplyr's lossy-cast error", {
  skip_if_no_gpu()
  df <- f123_in_df
  cases <- list(
    function(t) mutate(t, r = dplyr::replace_values(i, 1.5 ~ 9L)),
    function(t) mutate(t, r = dplyr::replace_values(l, 4L ~ NA)),
    function(t) mutate(t, r = suppressWarnings(dplyr::case_match(i, 1.5 ~ "a", .default = "b"))),
    function(t) mutate(t, r = dplyr::recode_values(l, 4L ~ "a", default = "b"))
  )
  for (p in cases) {
    f123_same_error(df, p)
  }
})

test_that("F123 case 2: value-match verbs with lossless left-hand values", {
  skip_if_no_gpu()
  df <- f123_in_df
  expect_dplyr_native(df, function(t) mutate(t, r = dplyr::replace_values(i, 2 ~ 9L, 4 ~ 0L)))
  expect_dplyr_native(df, function(t) mutate(t, r = dplyr::replace_values(l, 1L ~ FALSE)))
  expect_dplyr_native(df, function(t) mutate(t, r = dplyr::recode_values(i, c(1, 4) ~ "a", default = "b")))
  expect_dplyr_native(df, function(t) mutate(t, r = dplyr::recode_values(l, 0L ~ "no", 1L ~ "yes", default = "na")))
})

# ---------------------------------------------------------------------------
# Case 3: window functions over a one-value-per-group argument
# ---------------------------------------------------------------------------

f123_win_df <- tibble::tibble(
  k = c(3L, 2L, 1L, 5L, 4L),
  g = c(1L, 1L, 2L, 2L, 2L),
  d = c(1.5, 2, NA, NA, NA),
  f = c(0.25, 0.5, 1, 2, 4)
)

test_that("F123 case 3: the seed-829 shape (sum(n()) through count(wt =) and a join)", {
  skip_if_no_gpu()
  y <- tibble::tibble(n = numeric(0))
  p <- function(t) {
    t |> mutate(m2 = sum(dplyr::n())) |> count(wt = m2) |> left_join(upload_like(t, y), by = "n")
  }
  expect_dplyr_native(tibble::tibble(k = 2:1), p)
  expect_dplyr_native(tibble::tibble(k = 2:1), function(t) mutate(t, m2 = sum(dplyr::n())) |> count(wt = m2))
})

test_that("F123 case 3: aggregates of n() and cur_group_id() in mutate()", {
  skip_if_no_gpu()
  df <- f123_win_df
  p <- function(t) {
    mutate(t,
      a1 = sum(dplyr::n()), a2 = sum(dplyr::cur_group_id()), a3 = sum(dplyr::n() * 2), a4 = sum(dplyr::n() > 1),
      a5 = var(dplyr::n()), a6 = sd(dplyr::n() * 1), a7 = mean(dplyr::n()), a8 = max(dplyr::n()), a9 = dplyr::n_distinct(dplyr::n()),
      a10 = sum(dplyr::n()) + k, a11 = sum(k) * sum(dplyr::n()), a12 = dplyr::first(dplyr::n())
    )
  }
  expect_dplyr_native(df, p)
  expect_dplyr_native(df, function(t) p(group_by(t, g)))
  expect_dplyr_native(df, function(t) {
    mutate(t, a1 = sum(dplyr::n()), a2 = var(dplyr::n()), a3 = sum(dplyr::n()) + k, .by = g)
  })
  expect_dplyr_native(df[0, ], p)
})

test_that("F123 case 3: scans, shifts and ranks of n() in mutate()", {
  skip_if_no_gpu()
  df <- f123_win_df
  p <- function(t) {
    mutate(t,
      b1 = cumsum(dplyr::n()), b2 = dplyr::lag(dplyr::n()), b3 = dplyr::lead(dplyr::n()), b4 = dplyr::lag(dplyr::n(), default = 9L),
      b5 = dplyr::lag(dplyr::n(), 0), b6 = dplyr::row_number(dplyr::n()), b7 = cumprod(dplyr::n()), b8 = dplyr::cummean(dplyr::n()),
      b9 = cummax(dplyr::n()), b10 = dplyr::min_rank(dplyr::n()), b11 = dplyr::dense_rank(dplyr::n()), b12 = dplyr::cume_dist(dplyr::n()),
      b13 = dplyr::percent_rank(dplyr::n()), b14 = dplyr::nth(dplyr::n(), 2), b15 = dplyr::nth(dplyr::n(), 1), b16 = dplyr::nth(dplyr::n(), -1),
      b17 = cumsum(dplyr::n() > 1), b18 = dplyr::lead(dplyr::cur_group_id(), 2)
    )
  }
  expect_dplyr_native(df, p)
  expect_dplyr_native(df, function(t) p(group_by(t, g)))
  expect_dplyr_native(df, function(t) {
    mutate(t, b1 = cumsum(dplyr::n()), b2 = dplyr::lag(dplyr::n()), b3 = dplyr::row_number(dplyr::n()), .by = g)
  })
})

test_that("F123 case 3: window functions of an aggregate of a column", {
  skip_if_no_gpu()
  df <- f123_win_df
  p <- function(t) {
    mutate(t,
      c1 = sum(sum(k)), c2 = cumsum(mean(k)), c3 = dplyr::lag(max(k)), c4 = sum(sum(f)),
      c5 = dplyr::row_number(max(d)), c6 = dplyr::lag(max(d), default = 0), c7 = var(mean(f)),
      c8 = cumsum(sum(k) + dplyr::n()), c9 = dplyr::percent_rank(max(d))
    )
  }
  expect_dplyr_native(df, p)
  expect_dplyr_native(df, function(t) p(group_by(t, g)))
})

test_that("F123 case 3: filter() with a window over n()", {
  skip_if_no_gpu()
  df <- f123_win_df
  expect_dplyr_native(df, function(t) filter(t, sum(dplyr::n()) == 5))
  expect_dplyr_native(df, function(t) filter(group_by(t, g), sum(dplyr::n()) == 3))
  expect_dplyr_native(df, function(t) filter(t, is.na(dplyr::lag(dplyr::n()))))
  expect_dplyr_native(df, function(t) filter(t, dplyr::row_number(dplyr::n()) == 1, .by = g))
})

test_that("F123 case 3: a later dot reads the recycled column, not a length-1 value", {
  skip_if_no_gpu()
  df <- f123_win_df
  # In dplyr `a` is stored with n rows, so sum(a) is n * mean(k).
  expect_dplyr_native(df, function(t) mutate(t, a = mean(k), b = sum(a), c = cumsum(a)))
  expect_dplyr_native(df, function(t) mutate(group_by(t, g), a = dplyr::n(), b = sum(a), c = dplyr::lag(a)))
})

test_that("F123 case 3: ntile() and rolling windows over n()", {
  skip_if_no_gpu()
  df <- f123_win_df
  expect_dplyr_both(df, function(t) mutate(t, e1 = dplyr::ntile(dplyr::n(), 2)))
  expect_dplyr_both(df, function(t) mutate(group_by(t, g), e1 = dplyr::ntile(dplyr::n(), 2)))
  expect_dplyr_both(df, function(t) mutate(t, e2 = roll_sum(dplyr::n(), 2), e3 = roll_mean(dplyr::n() * 1, 1)))
})

test_that("F123 case 3: consecutive_id() of a one-value-per-group argument", {
  skip_if_no_gpu()
  df <- tibble::tibble(k = c(3L, 2L, 1L), j = 1:3)
  expect_dplyr_both(df, function(t) summarise(t, a = sum(dplyr::consecutive_id(max(k)))))
  expect_dplyr_native(df, function(t) mutate(t, a = dplyr::consecutive_id(max(k)), .keep = "used"))
  expect_dplyr_native(df, function(t) mutate(t, a = dplyr::consecutive_id(max(k)), .keep = "unused"))
  expect_dplyr_native(df, function(t) filter(t, dplyr::consecutive_id(dplyr::n()) == 1L))
})

test_that("F123 case 3: a POSIXct one-value-per-group argument keeps its time zone", {
  skip_if_no_gpu()
  d0 <- as.POSIXct("2024-01-01", tz = "UTC")
  df <- tibble::tibble(t = as.POSIXct(c("2024-01-01 10:00:00", "2024-01-02 11:00:00"), tz = "America/New_York"))
  p <- function(t) {
    mutate(t, a = dplyr::lag(max(t)), b = dplyr::nth(dplyr::first(t), 2),
           c = dplyr::lead(dplyr::last(t), default = d0), e = dplyr::lag(max(t), 0))
  }
  expect_dplyr_both(df, p)
  for (lazy in c(FALSE, TRUE)) {
    got <- dplyr::collect(p(tbl_gpu(df, lazy = lazy)))
    expect_identical(lapply(got, attr, "tzone"), lapply(p(df), attr, "tzone"))
  }
})

test_that("F123 case 3: a user column named like the cur_group_id() helper is a column", {
  skip_if_no_gpu()
  df <- tibble::tibble(..cur_group_id.. = 1:3, g = c(1L, 1L, 2L))
  expect_dplyr_both(df, function(t) mutate(t, s = sum(..cur_group_id..), c = cumsum(..cur_group_id..)))
  expect_dplyr_both(df, function(t) mutate(t, s = sum(..cur_group_id..), h = sum(dplyr::cur_group_id()), .by = g))
})

test_that("F123 case 3: order_by over a one-value-per-group argument errors like dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(s = c("a", "b", "c"), k = c(2L, 1L, 3L))
  cases <- list(
    function(t) mutate(t, a = dplyr::lag(dplyr::n(), order_by = k)),
    function(t) mutate(t, a = dplyr::first(dplyr::n(), order_by = k)),
    function(t) mutate(t, a = dplyr::nth(max(k), 2, order_by = k)),
    function(t) mutate(t, a = dplyr::order_by(k, cumsum(dplyr::n())))
  )
  for (p in cases) {
    f123_same_error(df, p)
  }
})

# ---------------------------------------------------------------------------
# Case 4: %% and %/% follow R for doubles
# ---------------------------------------------------------------------------

f123_mod_grid <- function(xs, ys) {
  g <- expand.grid(x = xs, y = ys, KEEP.OUT.ATTRS = FALSE)
  tibble::tibble(x = g$x, y = g$y)
}

test_that("F123 case 4: the seed-847 shape (integer %% -Inf)", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = -Inf, c = 6L)
  p <- function(t) mutate(t, d = c %% .data[["a"]])
  expect_dplyr_native(df, p)
})

test_that("F123 case 4: double %% and %/% by infinities, zeros and NA", {
  skip_if_no_gpu()
  df <- f123_mod_grid(
    c(6, -6, 0, 5.5, -5.5, Inf, -Inf, NA, 7e15, 3),
    c(Inf, -Inf, 0, 3, -3, 2.5, -2.5, NA, 1e17, -1e17, 1e300, 6)
  )
  p <- function(t) mutate(t, m = x %% y, q = x %/% y)
  expect_dplyr_native(df, p)
  # A huge dividend only where R's result is exact (no "loss of accuracy").
  big <- f123_mod_grid(c(1e300, -1e300), c(Inf, -Inf, 0, NA, 1e300, -1e300))
  expect_dplyr_native(big, p)
})

test_that("F123 case 4: mixed integer / double operands", {
  skip_if_no_gpu()
  df <- f123_mod_grid(
    c(7L, -7L, 0L, NA, 2147483647L, -2147483647L, 1L, 6L),
    c(Inf, -Inf, 0, NA, 2.5, -0.5, 3, -3)
  )
  p <- function(t) mutate(t, m = x %% y, q = x %/% y, m2 = y %% x, q2 = y %/% x)
  expect_dplyr_native(df, p)
  df2 <- f123_mod_grid(c(6, -6, Inf, NA, 0, 2.5), c(0L, NA, 3L, -3L))
  expect_dplyr_native(df2, p)
})

test_that("F123 case 4: %/% by a fractional divisor is R's floor of the exact quotient", {
  skip_if_no_gpu()
  df <- f123_mod_grid(
    c(1, 0.3, 0.7, 2.6, -1, -0.3, 5, 123456.789, 0.001, -0.5, 10, 4.5, 1e6),
    c(0.1, -0.1, 0.2, 0.3, 0.001, 1.3, -1.3, 0.5, 123456.789, 3, 7)
  )
  p <- function(t) mutate(t, m = x %% y, q = x %/% y)
  expect_dplyr_native(df, p)
})

test_that("F123 case 4: integer %% and %/% are unchanged", {
  skip_if_no_gpu()
  df <- f123_mod_grid(
    c(7L, -7L, 0L, NA, 2147483647L, -2147483647L, 1L, -1L),
    c(3L, -3L, 0L, NA, 1L, -1L, 2147483647L, 7L)
  )
  p <- function(t) mutate(t, m = x %% y, q = x %/% y)
  expect_dplyr_native(df, p)
})

test_that("F123 case 4: %% and %/% in filter(), summarise(), grouped and literal divisors", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    x = c(1, 6, -6, 0.3, NA, 7, 2.6),
    y = c(0.1, Inf, -Inf, 3, 0, 0, 0.2),
    g = c(1L, 1L, 1L, 2L, 2L, 2L, 2L)
  )
  expect_dplyr_native(df, function(t) filter(t, x %/% y == 9 | x %% y == Inf))
  expect_dplyr_native(df, function(t) filter(t, is.nan(x %% y)))
  expect_dplyr_native(df, function(t) summarise(t, s = sum(x %/% y, na.rm = TRUE), .by = g))
  expect_dplyr_native(df, function(t) mutate(group_by(t, g), m = x %% Inf, q = x %/% -Inf, r = x %/% 0.1))
  expect_dplyr_native(df, function(t) mutate(t, m = (x %% y) * 2 + 1, q = (x + 1) %/% (y - 1)))
  expect_dplyr_native(df, function(t) mutate(t, m = x %% y, q = x %/% y, m2 = x %% -Inf, q2 = 1 %/% y))
})

test_that("F123 case 4: literal divisors over columns holding NaN and infinities", {
  skip_if_no_gpu()
  cols <- list(
    c(4, 9, NaN, Inf), c(NaN, Inf, 4, 9), c(1, Inf, -Inf, 5),
    c(rep(1, 6), NaN, Inf), c(rep(1, 30), NaN, -Inf), c(-Inf, NA, 2.5, NaN, -7)
  )
  p <- function(t) {
    mutate(t,
      q1 = x %/% 2, m1 = x %% 2, q2 = x %/% -2, m2 = x %% -2, q3 = x %/% 1e300,
      m3 = x %% 1e300, q4 = x %/% -1e300, q5 = x %/% 0.1, m5 = x %% 0.1,
      q6 = x %/% Inf, m6 = x %% -Inf, q7 = x %/% 0, m7 = x %% 0, q8 = x %/% 5e307
    )
  }
  for (x in cols) {
    df <- tibble::tibble(x = x)
    expect_dplyr_native(df, p)
  }
})

test_that("F123 case 3: cur_group_id() windows inside filter()'s if_any()/if_all()", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(1, 2, 3), y = c(1, 1, 1))
  expect_dplyr_native(df, function(t) group_by(t, g) |> filter(if_any(c(x, y), ~ .x > sum(dplyr::cur_group_id()))))
  expect_dplyr_native(df, function(t) filter(t, if_all(c(x, y), ~ .x + sum(dplyr::cur_group_id()) > 2), .by = g))
  expect_dplyr_native(df, function(t) filter(t, if_any(c(x, y), ~ .x > sum(dplyr::cur_group_id())), .by = g))
  expect_dplyr_native(df, function(t) {
    group_by(t, g) |> mutate(a = dplyr::if_any(c(x, y), ~ .x > sum(dplyr::cur_group_id())))
  })
})

test_that("F123 case 4: an integer zero under unary minus is +0", {
  skip_if_no_gpu()
  k <- 0L
  df <- tibble::tibble(x = c(5, -5, 0, 2.5, NA), big = 2^64, i = c(0L, 3L, -3L, NA, 0L))
  p <- function(t) {
    mutate(t,
      a = x %/% -0L, b = x %/% -k, c = x %% -0L, g = -0L %% big, h = 1 / (-0L %% big),
      e = 1 / (i %/% -big), f = 1 / (-k %% big)
    )
  }
  expect_dplyr_native(df, p)
})

test_that("F123 case 4: %/% of large doubles is R's whole number", {
  skip_if_no_gpu()
  df <- f123_mod_grid(
    c(13510798882111490, 9007199254740994, 1e17, -13510798882111490, 4503599627370497,
      2^62 + 2048, -9007199254740994, 2^63 * 3),
    c(3, 1.5, -3, 7, 0.75, -1.5)
  )
  f123_same_values(df, function(t) mutate(t, q = x %/% y), exact = TRUE)
})

# ---------------------------------------------------------------------------
# Siblings of those cases: summarise(), transmute(), .keep, filter constants,
# desugars, types, signed zeros and rounding
# ---------------------------------------------------------------------------

f123x_df <- tibble::tibble(
  k = c(3L, 2L, 1L, 5L, 4L), g = c(1L, 1L, 2L, 2L, 2L), d = c(1.5, 2, NA, NA, NA),
  s = letters[1:5], l = c(TRUE, FALSE, NA, TRUE, TRUE)
)

test_that("F123: window calls over one value per group in transmute, summarise and .keep", {
  skip_if_no_gpu()
  df <- f123x_df
  # (a window-bearing transmute() runs on the CPU, dplyr's own result)
  expect_same_as_dplyr(df, function(t) transmute(t, a = sum(dplyr::n()), b = dplyr::lag(dplyr::first(s))))
  # (summarise() sends a reducer of a one-value argument to dplyr)
  expect_same_as_dplyr(df, function(t) summarise(t, a = sum(dplyr::n()), b = var(dplyr::n()), c = dplyr::lag(sum(k))))
  expect_same_as_dplyr(df, function(t) summarise(t, a = sum(dplyr::n()), c = max(k), .by = g))
  expect_dplyr_native(df, function(t) mutate(t, a = dplyr::lag(max(k)), .keep = "used"))
})

test_that("F123: filter() with a constant predicate that still needs the group", {
  skip_if_no_gpu()
  df <- f123x_df
  expect_dplyr_native(df, function(t) filter(t, dplyr::lag(max(k), default = 0) == 0))
  expect_dplyr_native(df, function(t) filter(t, is.na(dplyr::lag(dplyr::n()))))
  expect_dplyr_native(df, function(t) filter(t, is.na(var(dplyr::n()))))
})

test_that("F123: desugars over a one-value-per-group argument", {
  skip_if_no_gpu()
  df <- f123x_df
  expect_dplyr_native(df, function(t) {
    mutate(t,
      x1 = dplyr::cumall(dplyr::n() > 1), x2 = dplyr::cumany(dplyr::n() > 1), x3 = dplyr::consecutive_id(dplyr::n()),
      x4 = dplyr::cummean(sum(k)), x5 = dplyr::cummean(dplyr::first(l)), x6 = dplyr::cumall(dplyr::first(l))
    )
  })
  expect_dplyr_native(df, function(t) {
    mutate(group_by(t, g), x1 = dplyr::consecutive_id(dplyr::n()), x2 = cumsum(sum(k)))
  })
  # not group-scalar: the desugars are untouched
  expect_dplyr_native(df, function(t) {
    mutate(t, y1 = dplyr::cummean(k), y2 = dplyr::consecutive_id(k), y3 = dplyr::ntile(k, 2))
  })
})

test_that("F123: result types of the recycled window calls", {
  skip_if_no_gpu()
  df <- f123x_df
  expect_dplyr_native(df, function(t) {
    mutate(t,
      a = dplyr::lag(dplyr::first(s)), b = dplyr::nth(dplyr::last(s), 2), c = dplyr::lag(dplyr::n(), 2, default = 2), d = sum(dplyr::first(l)),
      e = cumsum(dplyr::first(l)), f = sum(max(d), na.rm = TRUE), g2 = dplyr::lead(dplyr::first(l), 0)
    )
  })
})

test_that("F123: double %% and %/% inside larger expressions and with NA", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(5.5, -5.5, NA, 0, 7), y = c(2, 2, 0, 0.1, NA), z = c(1L, 2L, 3L, NA, 0L))
  expect_dplyr_native(df, function(t) mutate(t, a = (x %% y) + 1, b = z %% x, c = z %/% y, d = x %/% 2L))
  expect_dplyr_native(df, function(t) filter(t, x %% 2 == 1.5))
})

test_that("F123: a type error under a recycled window call is dplyr's own error", {
  skip_if_no_gpu()
  df <- tibble::tibble(s = c("a", "b", "c"))
  f123_same_error(df, function(t) summarise(t, a = sum(dplyr::lag(dplyr::first(s) * 2))))
})

test_that("F123: cur_group_id() beside a column of a similar name", {
  skip_if_no_gpu()
  df <- tibble::tibble(..cur_group_id.. = 1:3, ..cur_group_id..1 = c(2L, 2L, 5L), g = c(1L, 1L, 2L))
  expect_dplyr_native(df, function(t) {
    mutate(t, s = sum(..cur_group_id..), h = sum(dplyr::cur_group_id()), c = cumsum(..cur_group_id..1))
  })
  expect_dplyr_native(df, function(t) {
    mutate(t, h = sum(dplyr::cur_group_id()), l = dplyr::lag(dplyr::cur_group_id(), 0), .by = g)
  })
  expect_dplyr_native(df, function(t) filter(t, sum(dplyr::cur_group_id()) == 1, .by = g))
})

test_dplyr_native("F123: an ordered window over a column stays native",
  tibble::tibble(k = c(2L, 1L, 3L)),
  function(t) mutate(t, a = dplyr::lag(k, order_by = k), b = dplyr::first(k, order_by = k)))

test_that("F123: double %% and %/% give R's zero (no -0) and R's NaN/NA", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-3, -0.5, 0.5, 0, NA, 6, 1, NaN, Inf), y = c(3, -3, -3, -3, 0, Inf, 0.1, 2, 2))
  p <- function(t) {
    mutate(t, a = x %% y, b = x %/% y, c = x %% 3, d = x %/% -3,
           e = x %% -Inf, f = x %/% Inf, g = NA_real_ %% y, h = x %% NA_real_)
  }
  f123_same_values(df, p, exact = TRUE)
})

test_that("F123: %in% of an integer or logical column against a wider set", {
  skip_if_no_gpu()
  df <- tibble::tibble(i = c(4L, 6L, NA, 7L, 0L), l = c(TRUE, FALSE, NA, TRUE, FALSE), d = c(4, 6.5, NA, 1, 0))
  expect_dplyr_native(df, function(t) mutate(t, a = i %in% c(4, 6), b = i %in% c(4.5, 6), c = i %in% c(NA, 6.5),
                                      e = i %in% c(3e9, NaN), f = i %in% 1.5))
  expect_dplyr_native(df, function(t) mutate(t, a = l %in% c(0, 1), b = l %in% 1L, c = l %in% c(NA, 2L),
                                      e = l %in% c(2.5, 4L), f = l %in% 0L))
  expect_dplyr_native(df, function(t) mutate(t, a = d %in% c(4L, 1L), b = d %in% TRUE, c = d %in% c(NA, 0L)))
  expect_dplyr_native(f123x_df, function(t) transmute(t, m = l %in% 4L, n = k %in% c(1.5, 2)))
})

test_that("F123: double %% and %/% by a NaN literal give NaN, not NA", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, -2.5, NaN, Inf, 0, NA), i = c(1L, -2L, NA, 0L, 3L, 4L))
  f123_same_values(df, function(t) {
    mutate(t, a = x %% NaN, b = x %/% NaN, c = i %% NaN, d = i %/% NaN, e = x %/% -NaN)
  })
})

test_that("F123: negative literal divisors and the finite-column gate of %/%", {
  skip_if_no_gpu()
  p <- function(t) {
    mutate(t, a = x %/% -2, b = x %% -2, c = x %/% -0.1, d = x %% -0.1, e = x %/% -1e300,
           f = x %/% -2L, g = x %/% -(3), h = x %% -0, k = x %/% -0, m = x %/% 5e307, n = x %% -Inf)
  }
  xs <- list(
    c(4, 9, NaN, Inf), c(NaN, -Inf, 4, 9), c(rep(1, 6), NaN, Inf), c(rep(-1, 40), NaN, -Inf, 3),
    c(-0, 0, -3, 3, NA), numeric(0), c(NA_real_, NA_real_)
  )
  for (x in xs) f123_same_values(tibble::tibble(x = x), p)
  f123_same_values(tibble::tibble(x = c(-3L, 4L, NA, 0L)), p)
  f123_same_values(tibble::tibble(x = c(TRUE, FALSE, NA)), p)
  # Huge dividends: `x %% -0.1` is left out where R warns "probable complete
  # loss of accuracy" (|x / y| > 1/eps, finite; its long-double value is the
  # documented limit). A finite column whose sum overflows takes the exact path.
  p_big <- function(t) select(p(t), -d)
  f123_same_values(tibble::tibble(x = c(1e300, -1e300, 1.7e308, -7.5)), p_big)
  f123_same_values(tibble::tibble(x = c(9007199254740993, -1e16, 2.5)), p_big)
  f123_same_values(tibble::tibble(x = c(1.7e308, 1.7e308, Inf, 3)), p_big)
  # R's %% is NaN where x / y overflows (no warning there)
  f123_same_values(tibble::tibble(x = c(1.7e308, -1.7e308, 3, NA), y = c(0.1, 0.5, 0.1, 0.1)),
                   function(t) mutate(t, a = x %% 0.1, b = x %% -0.5, c = x %% y, d = x %/% 0.1))
})

test_that("F123: %% keeps R's -0 where R returns x itself (|y| > 2^63)", {
  skip_if_no_gpu()
  # (R's branch for a huge divisor starts above 1 / LDBL_EPSILON: -0 %% 2^63 is
  # +0, -0 %% 2^64 is -0)
  df <- tibble::tibble(
    x = c(-0, 0, -0, 5, -5, -0, -0, -0),
    y = c(Inf, -Inf, 1e300, -1e300, 1e17, 2, 2^63, -2^64)
  )
  f123_same_values(df, function(t) {
    mutate(t, a = x %% y, b = x %% Inf, c = x %% -Inf, d = x %% 1e300, e = x %% -1e17, f = x %% 2,
           g = x %/% y, h = x %% 2^63, k = x %% -2^64)
  })
})

test_that("F123: cur_group_id() windows through if_any()/if_all()/across() in every verb", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 2L), x = c(1, 2, 3, 9, 1), y = c(1, 1, 1, 9, 9))
  expect_dplyr_native(df, function(t) {
    mutate(group_by(t, g), a = dplyr::if_any(c(x, y), ~ .x > sum(dplyr::cur_group_id())),
           b = dplyr::if_all(c(x, y), ~ .x > dplyr::lag(dplyr::cur_group_id(), 0) + 1))
  })
  expect_dplyr_native(df, function(t) mutate(t, dplyr::across(c(x, y), ~ .x + cumsum(dplyr::cur_group_id())), .by = g))
  expect_dplyr_native(df, function(t) {
    filter(group_by(t, g), dplyr::if_all(c(x, y), ~ .x >= sum(dplyr::cur_group_id())))
  })
  expect_dplyr_native(df, function(t) filter(t, dplyr::if_any(c(x, y), ~ .x > 3 * sum(dplyr::cur_group_id())), .by = g))
  expect_dplyr_native(df, function(t) {
    filter(group_by(t, g), x > 1, dplyr::if_any(c(x, y), ~ .x > dplyr::n() + sum(dplyr::cur_group_id())))
  })
  # (a window-bearing transmute() runs on the CPU; its result must still be dplyr's)
  expect_dplyr_both(df, function(t) transmute(group_by(t, g), a = sum(dplyr::cur_group_id())))
})

test_that("F123: the cur_group_id() helper is known to the parser only inside its verb", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(1, 2, 3))
  for (lazy in c(FALSE, TRUE)) {
    t <- tbl_gpu(df, lazy = lazy)
    r1 <- t |> group_by(g) |> mutate(a = sum(dplyr::cur_group_id()))
    expect_null(ir_group_scalar_state$cols)
    r2 <- t |> filter(dplyr::if_any(x, ~ .x > sum(dplyr::cur_group_id())), .by = g)
    expect_null(ir_group_scalar_state$cols)
    expect_equal(dplyr::collect(r1)$a, c(1L, 1L, 2L))
    expect_equal(nrow(dplyr::collect(r2)), 2L)
    # an error inside the verb still clears it
    expect_error(t |> group_by(g) |> mutate(a = sum(dplyr::cur_group_id()) + no_such_col))
    expect_null(ir_group_scalar_state$cols)
  }
  # a user column later named like a helper is a column again
  df2 <- tibble::tibble(..cur_group_id.. = c(1L, 2L, 3L))
  expect_dplyr_native(df2, function(t) mutate(t, s = sum(..cur_group_id..)))
})

test_that("F123: %% by a finite column divisor keeps R's -0 (|y| > 2^63, either sign)", {
  skip_if_no_gpu()
  # (a y column with no NaN/Inf takes the one-kernel form; -0 %% -2^64 is -0)
  df <- tibble::tibble(
    x = c(-0, -0, 0, 0, -0, -0, 5, -5, NA, 3, 7),
    y = c(-2^64, 2^64, -2^64, 2^64, -2, 2, -1e300, 1e300, 0, 0, NA)
  )
  f123_same_values(df, function(t) mutate(t, a = x %% y, b = x %/% y))
  f123_same_values(tibble::tibble(x = c(-0, 0, -3, 3, NA), y = c(3L, -3L, 3L, -3L, 0L)),
                   function(t) mutate(t, a = x %% y, b = x %/% y))
  f123_same_values(tibble::tibble(x = c(-0, 0, -3, 3), y = c(TRUE, TRUE, FALSE, NA)),
                   function(t) mutate(t, a = x %% y, b = x %/% y))
  # all-null and empty divisors
  f123_same_values(tibble::tibble(x = c(-0, 1), y = c(NA_real_, NA_real_)),
                   function(t) mutate(t, a = x %% y, b = x %/% y))
  f123_same_values(tibble::tibble(x = numeric(0), y = numeric(0)),
                   function(t) mutate(t, a = x %% y, b = x %/% y))
})

test_that("F123: an integer or logical zero under unary minus is +0 in every operand position", {
  skip_if_no_gpu()
  k <- 0L
  kk <- FALSE
  df <- tibble::tibble(
    x = c(5, -5, 0, -0, NA, 2.5), i = c(0L, 3L, -3L, NA, 0L, 7L),
    big = 2^64, y = c(2, -2, 0.5, 3, 1, -7)
  )
  f123_same_values(df, function(t) {
    mutate(t,
      a = x %/% -0L, b = x %/% -k, c = -0L %/% y, d = -k %% big, e = i %/% -(0L),
      f = -0L %/% -big, g = x %/% -kk, h = -(-0L) %/% y, m = x %% -0L, n = -0 %/% y,
      o = -0L %% -big, r = i %/% -0L
    )
  }, exact = TRUE)
})

test_that("F123: %/% is R's whole number for every divisor form and magnitude", {
  skip_if_no_gpu()
  xs <- c(
    2^52 + 1, 2^53 - 1, 2^53 + 2, -2^53 - 2, 2^62 + 2048, 2^63 - 1024, 2^63, 2^63 + 2048,
    2^64, 1e17 + 8, -1e17, 4503599627370497, 13510798882111490, 9007199254740994,
    3, -3, 0.3, 1, 1e-300, -1e-300, 5e-324, -5e-324, 0, -0, NA, NaN, Inf, -Inf, 1.7e308
  )
  ys <- c(
    3, -3, 7, 0.1, -0.1, 1.5, 0.75, 2, -0.5, 1e300, -1e300, 5e307, 1e-305, -1e-310,
    0, -0, Inf, -Inf, NaN
  )
  # (no NA divisor: NaN %/% NA is NaN in R and NA on the GPU, which keeps NA
  # as a null; that is the NA rule of every arithmetic op, not F123's)
  g <- expand.grid(x = xs, y = ys, KEEP.OUT.ATTRS = FALSE)
  f123_same_values(tibble::tibble(x = g$x, y = g$y), function(t) mutate(t, q = x %/% y), exact = TRUE)
  for (yv in ys) {
    f123_same_values(tibble::tibble(x = xs), function(t) mutate(t, q = x %/% yv), exact = TRUE)
  }
  # negative literals written as calls, and INT32 / BOOL8 operands
  f123_same_values(tibble::tibble(x = xs), function(t) {
    mutate(t, a = x %/% -3, b = x %/% -0.1, c = x %/% -1.5, d = x %/% -2, e = x %/% -1e300, f = x %/% -7L)
  }, exact = TRUE)
  ints <- c(7L, -7L, 0L, NA, 2147483647L, -2147483647L, 1L)
  # (a NaN dividend over an NA divisor is the NA rule above: left out)
  gi <- expand.grid(i = ints, y = ys[!is.nan(ys)], KEEP.OUT.ATTRS = FALSE)
  f123_same_values(tibble::tibble(i = gi$i, y = gi$y, b = gi$i > 0L),
                  function(t) mutate(t, q = i %/% y, r = y %/% i, s = y %/% b, u = b %/% y), exact = TRUE)
  # quotients at the floor's edges: just below and above whole numbers
  ed <- expand.grid(x = c(1, 0.3, 0.6, 0.9, 1.2, 2.4, 3.3, 9.9, -0.9, -2.4), y = c(0.1, 0.3, 0.03, -0.15),
                    KEEP.OUT.ATTRS = FALSE)
  f123_same_values(tibble::tibble(x = ed$x, y = ed$y), function(t) mutate(t, q = x %/% y), exact = TRUE)
})

test_that("F123: %/% follows R's long-double rounding where it is not the exact floor", {
  skip_if_no_gpu()
  # Each x / y lies within R's 64-bit rounding of a whole number: R's
  # floor(q) * y is rounded to 64 bits, so its result is one off the floor of
  # the exact quotient (checked with exact rationals). Below |q| = 2^53, from
  # 2^53 to 2^63, and where floor(q) * y rounds to a power of two.
  x <- c(
    1971303.2002307896, -126036.1050824451, 9.294572723387779e+22, 10663425494.813238,
    2.5145262314521254e+20, 1.7582179205850653e+17,
    1.2924765881407295e+21, 0.12499999999999999, -1.7358161887353117e+17, -7.700887612024619e+18,
    0.5000000000000001, -804601649917243.4,
    -15.999999999999998, 0.25, 0.25, -0.015624999999999998
  )
  y <- c(
    2.5696212483511876e-09, 5.98591629815459e-09, 93137942.47312754, -0.018338485375945124,
    -13748588.44832895, -53.801588925321575,
    -74195.36136113135, -1.909133130972699e-18, 13.219157653103634, 28.77509825703885,
    6.991809335164288e-18, 0.04595606097211851,
    -1.5932744456844955e-15, 3.584968256350084e-18, 5.602913320092008e-20, 1.2330124986173446e-18
  )
  # a column divisor, the same rows among ordinary ones, and literal divisors
  f123_same_values(tibble::tibble(x = x, y = y), function(t) mutate(t, q = x %/% y), exact = TRUE)
  f123_same_values(tibble::tibble(x = c(x, 7, -2.5, 1e6), y = c(y, 0.1, 3, 0.3)),
                  function(t) mutate(t, q = x %/% y), exact = TRUE)
  for (i in c(4L, 6L, 9L, 12L)) {
    yv <- y[i]
    f123_same_values(tibble::tibble(x = c(x[i], 1, -3)), function(t) mutate(t, q = x %/% yv), exact = TRUE)
  }
})
