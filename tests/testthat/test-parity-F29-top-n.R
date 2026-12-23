# top_n()/top_frac(), and rank functions with a desc() argument, run natively and
# match dplyr. top_n() is filter(top_n_rank(n, wt)), which is
# min_rank(desc(wt)) <= n for n > 0 and min_rank(wt) <= abs(n) otherwise; cuplyr
# lowers it to the window rank path when n is a constant or <constant> * n().

# the pipelines call these by their bare names, and dplyr is not attached
top_n <- dplyr::top_n
top_frac <- dplyr::top_frac
min_rank <- dplyr::min_rank
dense_rank <- dplyr::dense_rank
percent_rank <- dplyr::percent_rank
cume_dist <- dplyr::cume_dist
row_number <- dplyr::row_number
desc <- dplyr::desc

f29_df <- function() {
  tibble::tibble(
    g = c("a", "b", "a", "b", "a", "c", "b", "a", "c"),
    x = c(3, 1, 5, NA, 5, 2, 8, 0.5, 2),
    i = c(4L, 2L, 9L, 9L, 1L, NA, 3L, 7L, 2L),
    s = c("m", "z", "b", "z", NA, "q", "a", "m", "c"),
    d = as.Date("2024-01-01") + c(5, 1, NA, 3, 3, 9, 0, 2, 7)
  )
}

test_that("F29 A0: rank functions with a desc() argument are native in mutate()", {
  skip_if_no_gpu()
  expect_native_each(f29_df(),
    min_rank_x = function(d) d |> mutate(r = min_rank(desc(x))),
    dense_rank_x = function(d) d |> mutate(r = dense_rank(desc(x))),
    percent_rank_x = function(d) d |> mutate(r = percent_rank(desc(x))),
    cume_dist_x = function(d) d |> mutate(r = cume_dist(desc(x))),
    ns_desc = function(d) d |> mutate(r = min_rank(dplyr::desc(x))),
    int_col = function(d) d |> mutate(r = min_rank(desc(i))),
    string_col = function(d) d |> mutate(r = min_rank(desc(s)), q = dense_rank(desc(s))),
    date_col = function(d) d |> mutate(r = min_rank(desc(d))),
    expr_arg = function(d) d |> mutate(r = min_rank(desc(x * 2 + i))),
    mixed = function(d) d |> mutate(a = min_rank(x), b = min_rank(desc(x)), c = dense_rank(desc(i))),
    ns_both = function(d) d |> mutate(r = dplyr::min_rank(dplyr::desc(x))),
    grouped = function(d) d |> group_by(g) |> mutate(r = min_rank(desc(x)), q = dense_rank(desc(s))),
    grouped_pct = function(d) d |> group_by(g) |> mutate(r = percent_rank(desc(i)), q = cume_dist(desc(x)))
  )
})

test_that("F29 A0: rank functions with a desc() argument are native in filter()", {
  skip_if_no_gpu()
  expect_native_each(f29_df(),
    ungrouped = function(d) d |> filter(min_rank(desc(x)) <= 2),
    grouped = function(d) d |> group_by(g) |> filter(min_rank(desc(x)) <= 1),
    grouped_n = function(d) d |> group_by(g) |> filter(dense_rank(desc(i)) <= 0.5 * n()),
    string = function(d) d |> filter(min_rank(desc(s)) <= 3),
    by = function(d) d |> filter(min_rank(desc(x)) <= 1, .by = g)
  )
})

test_that("F29 A0: row_number(desc(x)) and nested desc() still match dplyr", {
  skip_if_no_gpu()
  expect_dplyr_both(f29_df(), function(d) d |> mutate(r = row_number(desc(x))))
  expect_dplyr_both(f29_df(), function(d) d |> group_by(g) |> mutate(r = row_number(desc(i))))
  expect_dplyr_both(f29_df(), function(d) d |> mutate(r = min_rank(desc(desc(x)))))
})

test_that("F29 A: top_n() with a constant n is native, ungrouped", {
  skip_if_no_gpu()
  k <- 2
  expect_native_each(f29_df(),
    top2 = function(d) top_n(d, 2, x),
    top1 = function(d) top_n(d, 1, x),
    ties = function(d) top_n(d, 3, x),
    neg = function(d) top_n(d, -2, x),
    zero = function(d) top_n(d, 0, x),
    frac_n = function(d) top_n(d, 2.5, x),
    int_n = function(d) top_n(d, 2L, x),
    int_wt = function(d) top_n(d, 2L, i),
    string_wt = function(d) top_n(d, 2, s),
    string_wt_neg = function(d) top_n(d, -2, s),
    date_wt = function(d) top_n(d, 2, d),
    expr_wt = function(d) top_n(d, 2, x * -1),
    neg_wt = function(d) top_n(d, 2, -x),
    sum_wt = function(d) top_n(d, -3, x + i),
    var_n = function(d) top_n(d, k, x),
    big_n = function(d) top_n(d, 100, x)
  )
})

test_that("F29 A: top_frac() and top_n(n() * c) are native", {
  skip_if_no_gpu()
  expect_native_each(f29_df(),
    frac = function(d) top_frac(d, 0.5, x),
    frac_neg = function(d) top_frac(d, -0.3, x),
    frac_zero = function(d) top_frac(d, 0, i),
    n_times = function(d) top_n(d, n() * .5, x),
    times_n = function(d) top_n(d, .25 * n(), i),
    grouped_frac = function(d) d |> group_by(g) |> top_frac(0.5, x),
    grouped_frac_neg = function(d) d |> group_by(g) |> top_frac(-0.5, i),
    grouped_n_times = function(d) d |> group_by(g) |> top_n(n() * .5, s)
  )
})

test_that("F29 A: grouped top_n() is native and keeps the groups", {
  skip_if_no_gpu()
  expect_native_each(f29_df(),
    top1 = function(d) d |> group_by(g) |> top_n(1, x),
    neg1 = function(d) d |> group_by(g) |> top_n(-1, x),
    string = function(d) d |> group_by(g) |> top_n(2, s),
    two_keys = function(d) d |> mutate(h = i > 3L) |> group_by(g, h) |> top_n(1, x),
    prior_ops = function(d) d |> filter(i > 1L) |> group_by(g) |> top_n(1, x),
    mutate_first = function(d) d |> mutate(y = x * 2) |> group_by(g) |> top_n(2, y),
    then_summarise = function(d) d |> group_by(g) |> top_n(2, x) |> summarise(m = sum(x))
  )
})

test_that("F29 A: top_n() on .drop = FALSE groups and on 0 rows", {
  skip_if_no_gpu()
  df <- f29_df()
  df$f <- factor(df$g, levels = c("a", "b", "c", "z"))
  expect_native_each(df,
    drop_false = function(d) d |> group_by(f, .drop = FALSE) |> top_n(1, x),
    zero_rows = function(d) d |> filter(x > 100) |> top_n(2, x),
    zero_rows_grouped = function(d) d |> filter(x > 100) |> group_by(g) |> top_frac(0.5, x)
  )
  # may fall back: summarise() after a filter() on a .drop = FALSE table
  expect_dplyr_both(df, function(d) {
    d |> group_by(f, .drop = FALSE) |> top_n(1, x) |> summarise(k = dplyr::n())
  })
})

test_that("F29 A: NA and NaN in wt get no rank, so those rows are dropped", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, NaN, 3, NA, 2, 3), y = 1:6)
  expect_dplyr_native(df, function(d) top_n(d, 2, x))
  expect_dplyr_native(df, function(d) top_n(d, -2, x))
  expect_dplyr_native(df, function(d) top_n(d, 10, x))
})

test_that("F29 A: top_n() with no wt selects by the last column, messages once, is native", {
  skip_if_no_gpu()
  df <- f29_df() |> dplyr::select(g, i, x)
  capture <- function(expr) {
    msgs <- character()
    res <- withCallingHandlers(expr, message = function(m) {
      msgs <<- c(msgs, conditionMessage(m))
      invokeRestart("muffleMessage")
    })
    list(res = res, msgs = msgs)
  }
  want <- capture(top_n(tibble::as_tibble(df), 2))
  want_g <- capture(top_n(dplyr::group_by(tibble::as_tibble(df), g), 1))
  expect_identical(want$msgs, "Selecting by x")

  withr::local_options(cuplyr.fallback = "error")
  for (lazy in c(FALSE, TRUE)) {
    got <- capture(collect(top_n(tbl_gpu(df, lazy = lazy), 2)))
    expect_identical(got$msgs, want$msgs)
    expect_equal(tibble::as_tibble(got$res), want$res)
    got_g <- capture(collect(top_n(dplyr::group_by(tbl_gpu(df, lazy = lazy), g), 1)))
    expect_identical(got_g$msgs, want_g$msgs)
    expect_equal(dplyr::ungroup(tibble::as_tibble(got_g$res)), dplyr::ungroup(want_g$res))
  }
})

test_that("F29 A: shapes outside the native allowlist still match dplyr", {
  skip_if_no_gpu()
  df <- f29_df()
  df$f <- factor(df$s, levels = c("z", "q", "m", "c", "b", "a"))
  # n that reads a column, a factor wt, an opaque wt function
  expect_dplyr_both(df, function(d) top_n(d, i[1] - 2L, x))
  expect_dplyr_both(df, function(d) top_n(d, 2, f))
  expect_dplyr_both(df, function(d) d |> group_by(g) |> top_n(-1, f))
  expect_dplyr_both(df, function(d) top_n(d, 2, nchar(s)))
})

test_that("F29 A: a user-defined top_n_rank() is not rewritten", {
  skip_if_no_gpu()
  top_n_rank <- function(n, wt) wt > n
  expect_dplyr_both(f29_df(), function(d) filter(d, top_n_rank(2, x)))
})

test_that("F29 A: top_n() errors match dplyr", {
  skip_if_no_gpu()
  expect_same_error_as_dplyr(f29_df(), function(d) top_n(d, NA, x))
  expect_same_error_as_dplyr(f29_df(), function(d) top_n(d, 2, nope))
})

test_that("F29 A0: string desc() ranks follow the session collation (R1 B1)", {
  skip_if_no_gpu()
  # dplyr's desc() is -xtfrm(x); for strings xtfrm() ranks in LC_COLLATE
  # order, while a bare min_rank(s) (vec_rank) is C-ordered.
  withr::local_collate("en_US.UTF-8")
  df <- tibble::tibble(s = c("a", "B", "c", NA, "b", "A"), x = c(1, 2, 3, 4, 5, 6))
  expect_dplyr_both(df, function(d) top_n(d, 2, s))
  expect_dplyr_both(df, function(d) top_n(d, -2, s))
  expect_dplyr_both(df, function(d) top_frac(d, 0.5, s))
  expect_dplyr_both(df, function(d) mutate(d, r = min_rank(desc(s)), q = dense_rank(desc(s))))
  expect_dplyr_both(df, function(d) filter(d, min_rank(desc(s)) <= 2))
})

test_that("F29 A: an n that draws random numbers is evaluated per group, as in dplyr (R1 B3)", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = rep(c("a", "b", "c", "d"), each = 5), x = as.numeric(1:20))
  df2 <- tibble::tibble(x = c(5, 3, 8, 1, 9), f = factor(c("a", "b", "c", "d", "e")))
  pick_n <- function(d) d |> group_by(g) |> top_n(sample(1:4, 1), x)
  expect_same_draws(df, pick_n, seed = 11, native = FALSE)
  expect_same_draws(df2, function(d) top_n(d, sample(1:4, 1), f), seed = 5, native = FALSE)
})

test_that("F29 A0: a desc() or wt forwarded with {{ }} keeps its own environment (R1 B4)", {
  skip_if_no_gpu()
  rank_by <- function(d, ord) mutate(d, r = min_rank({{ ord }}))
  outer_rank <- function(d) {
    k <- -1
    rank_by(d, desc(x * k))
  }
  expect_dplyr_both(tibble::tibble(x = c(3, 1, 2)), outer_rank)

  top_by <- function(d, w) top_n(d, 2, {{ w }})
  outer_top <- function(d) {
    k <- -1
    top_by(d, x * k)
  }
  expect_dplyr_both(tibble::tibble(x = c(3, 1, 2, 5)), outer_top)
})

test_that("F29 A: a NaN computed on the GPU gets no rank, natively (R2 B1)", {
  skip_if_no_gpu()
  # vec_rank() treats NaN as incomplete, so its rank is NA
  df <- tibble::tibble(
    g = c("a", "a", "a", "b", "b", "b"),
    a = c(0, 1, 2, 0, 5, 3),
    b = c(0, 1, 1, 0, 1, 1)
  )
  expect_native_each(df,
    top_pos = function(d) d |> mutate(r = a / b) |> top_n(2, r),
    top_neg = function(d) d |> mutate(r = a / b) |> top_n(-5, r),
    top_grouped = function(d) d |> mutate(r = a / b) |> group_by(g) |> top_n(1, r),
    top_frac = function(d) d |> mutate(r = a / b) |> top_frac(0.5, r),
    top_expr_wt = function(d) top_n(d, 2, a / b),
    ranks = function(d) d |> mutate(
      k = min_rank(desc(a / b)), j = min_rank(a / b), q = dense_rank(desc(a / b)),
      p = percent_rank(desc(a / b)), c = cume_dist(a / b)
    ),
    ranks_grouped =
      function(d) d |> group_by(g) |> mutate(k = min_rank(desc(a / b)), j = dense_rank(a / b))
  )
})

test_that("F29 A: a wt that draws random numbers is evaluated as in dplyr (R2 B2)", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(5, 3, 8, 1, 9, 2), g = c("a", "b", "a", "b", "a", "b"))
  expect_same_draws(df, function(d) top_n(d, 2, x * stats::rnorm(1)), seed = 2, native = FALSE)
  by_group <- function(d) d |> group_by(g) |> top_n(1, x * stats::rnorm(1))
  expect_same_draws(df, by_group, seed = 2, native = FALSE)
  expect_same_draws(df, function(d) top_n(d, -2, x + stats::runif(1)), seed = 7, native = FALSE)
})

test_that("string desc() ranks: native under a C collation, CPU (and right) otherwise", {
  skip_if_no_gpu()
  df <- tibble::tibble(s = c("a", "B", "c", "b"), x = c(1, 2, 3, 4))
  p <- function(d) dplyr::mutate(d, r = dplyr::min_rank(dplyr::desc(s)))

  withr::with_collate("C", {
    withr::local_options(cuplyr.fallback = "error")
    expect_same_as_dplyr(df, p)
  })

  withr::local_collate("en_US.UTF-8")
  withr::local_options(cuplyr.fallback = "error")
  # a bare min_rank(s) is vec_rank(), C-ordered, so it stays native
  expect_same_as_dplyr(df, function(d) dplyr::mutate(d, r = dplyr::min_rank(s)))
  # a numeric desc() is unaffected by the collation
  expect_same_as_dplyr(df, function(d) dplyr::mutate(d, r = dplyr::min_rank(dplyr::desc(x))))
  withr::local_options(cuplyr.fallback = "warn")
  expect_warning(expect_same_as_dplyr(df, p), "fell back")
})

test_that("top_n() with a deterministic n is evaluated no more than once", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(5, 3, 8, 1, 9), f = factor(c("a", "b", "c", "d", "e")))
  calls <- 0L
  n_fn <- function() {
    calls <<- calls + 1L
    2L
  }
  dplyr::top_n(df, n_fn(), f)
  want <- calls
  calls <- 0L
  suppressMessages(collect(dplyr::top_n(tbl_gpu(df), n_fn(), f)))
  expect_lte(calls, want)
})

test_that("top_n() with n bound to a variable named n runs natively", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(5, 3, 8, 1, 9), g = c("a", "b", "a", "b", "a"))
  n <- 2
  withr::with_options(list(cuplyr.fallback = "error"), {
    expect_same_as_dplyr(df, function(d) dplyr::top_n(d, n, x))
    expect_same_as_dplyr_lazy(df, function(d) dplyr::group_by(d, g) |> dplyr::top_n(-n, x))
  })
  # a column named n is what dplyr's data mask finds, not the variable
  dn <- tibble::tibble(x = c(5, 3, 8), n = c(1, 2, 3))
  want <- tryCatch(dplyr::top_n(dn, n, x), error = identity)
  got <- suppressWarnings(suppressMessages(
    tryCatch(collect(dplyr::top_n(tbl_gpu(dn), n, x)), error = identity)
  ))
  expect_equal(inherits(got, "error"), inherits(want, "error"))
  if (!inherits(want, "error")) expect_equal(tibble::as_tibble(got), want)
})

test_that("top_n()'s rewrite uses dplyr's min_rank()/desc(), not the caller's", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(5, 3, 8, 1, 9))
  # a wt with no column is folded to a constant in R, in wt's environment
  min_rank <- function(x) 99L
  desc <- function(x) x
  k <- 5
  want_col <- dplyr::top_n(df, 2, x)
  want_const <- dplyr::top_n(df, 2, k)
  withr::local_options(cuplyr.fallback = "error")
  expect_equal(tibble::as_tibble(collect(dplyr::top_n(tbl_gpu(df), 2, x))), want_col)
  expect_equal(tibble::as_tibble(collect(dplyr::top_n(tbl_gpu(df), 2, k))), want_const)
  expect_equal(tibble::as_tibble(collect(dplyr::top_n(tbl_gpu(df), -2, k))), dplyr::top_n(df, -2, k))
})

# --- NaN and NA in the ranked column of slice_min()/slice_max() ---------------------

# NaNs computed on the GPU (0 / 0): dplyr ties them with NA, after every value.
# Groups with an NA before or after a NaN, and with a NaN only.
f29r4_nan_dfs <- function() {
  list(
    nan_first = tibble::tibble(
      g = c("a", "a", "a", "a", "a", "b", "b", "b"),
      a = c(NA, 0, 2, 0, 1, 0, NA, 3),
      b = c(1, 0, 1, 0, 1, 0, 1, 1)
    ),
    na_first = tibble::tibble(
      g = c("a", "a", "a", "a", "b", "b", "b"),
      a = c(0, NA, 2, 1, NA, 0, 1),
      b = c(0, 1, 1, 1, 1, 0, 1)
    ),
    nan_only = tibble::tibble(
      g = c("a", "a", "a", "b", "b", "b"),
      a = c(1, 3, 0, 2, 5, 4),
      b = c(1, 1, 0, 1, 1, 1)
    )
  )
}

f29r3_nan_df <- function() {
  tibble::tibble(
    g = c("a", "a", "a", "a", "b", "b", "b"),
    a = c(3, 0, 1, NA, 2, 0, 3),
    b = c(1, 0, 1, 1, 1, 0, 1)
  )
}

test_that("grouped slice_min()/slice_max() tie a GPU NaN with NA, in row order, natively", {
  skip_if_no_gpu()
  by_g <- function(d) d |> dplyr::mutate(r = a / b) |> dplyr::group_by(g)
  for (df in f29r4_nan_dfs()) {
    expect_native_each(df,
      min_n3 = function(d) by_g(d) |> dplyr::slice_min(r, n = 3),
      min_prop = function(d) by_g(d) |> dplyr::slice_min(r, prop = 1),
      min_by = function(d) d |> dplyr::mutate(r = a / b) |> dplyr::slice_min(r, n = 3, by = g),
      max_n3 = function(d) by_g(d) |> dplyr::slice_max(r, n = 3),
      max_n5 = function(d) by_g(d) |> dplyr::slice_max(r, n = 5),
      max_n1 = function(d) by_g(d) |> dplyr::slice_max(r, n = 1),
      min_no_ties = function(d) by_g(d) |> dplyr::slice_min(r, n = 5, with_ties = FALSE),
      min_no_ties3 = function(d) by_g(d) |> dplyr::slice_min(r, n = 3, with_ties = FALSE),
      max_no_ties_by = function(d) {
        d |> dplyr::mutate(r = a / b) |> dplyr::slice_max(r, n = 4, with_ties = FALSE, by = g)
      },
      min_na_rm = function(d) by_g(d) |> dplyr::slice_min(r, n = 5, na_rm = TRUE),
      max_na_rm = function(d) by_g(d) |> dplyr::slice_max(r, prop = 1, na_rm = TRUE),
      max_na_rm_no_ties =
        function(d) by_g(d) |> dplyr::slice_max(r, n = 5, na_rm = TRUE, with_ties = FALSE),
      # a computed order_by
      min_expr = function(d) d |> dplyr::group_by(g) |> dplyr::slice_min(a / b, n = 5),
      max_expr_by = function(d) d |> dplyr::slice_max(a / b, n = 5, by = g),
      # ungrouped
      ungrouped_min = function(d) d |> dplyr::mutate(r = a / b) |> dplyr::slice_min(r, n = 8),
      ungrouped_max = function(d) d |> dplyr::mutate(r = a / b) |> dplyr::slice_max(r, n = 8)
    )
  }
})

test_that("slice_min()/slice_max() rank a GPU-computed NaN as NA, natively", {
  skip_if_no_gpu()
  df <- f29r3_nan_df()
  expect_native_each(df,
    max2 = function(d) d |> dplyr::mutate(x = a / b) |> dplyr::slice_max(x, n = 2),
    max5 = function(d) d |> dplyr::mutate(x = a / b) |> dplyr::slice_max(x, n = 5),
    min4 = function(d) d |> dplyr::mutate(x = a / b) |> dplyr::slice_min(x, n = 4),
    min_na_rm = function(d) d |> dplyr::mutate(x = a / b) |> dplyr::slice_min(x, n = 6, na_rm = TRUE),
    max_no_ties = function(d) {
      d |> dplyr::mutate(x = a / b) |> dplyr::slice_max(x, n = 6, with_ties = FALSE)
    },
    grouped_max = function(d) {
      d |> dplyr::mutate(x = a / b) |> dplyr::group_by(g) |> dplyr::slice_max(x, n = 1)
    }
  )
})

test_that("a NaN rank key leaves the other window functions' NaN values alone", {
  skip_if_no_gpu()
  expect_dplyr_native(f29r3_nan_df(), function(d) {
    d |>
      dplyr::mutate(x = a / b) |>
      dplyr::group_by(g) |>
      dplyr::mutate(
        k = dplyr::min_rank(x), cs = cumsum(x), l = dplyr::lag(x),
        r = dplyr::row_number(dplyr::desc(x))
      )
  })
})

test_that("grouped slice_min()/slice_max() on a non-float order column are unchanged", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    g = c("a", "a", "a", "b", "b", "b"),
    i = c(2L, NA, 1L, NA, 3L, 3L),
    s = c("b", NA, "a", "c", NA, "c")
  )
  expect_native_each(df,
    int_min = function(d) d |> dplyr::group_by(g) |> dplyr::slice_min(i, n = 3),
    int_max_narm = function(d) d |> dplyr::group_by(g) |> dplyr::slice_max(i, n = 3, na_rm = TRUE),
    str_max = function(d) d |> dplyr::group_by(g) |> dplyr::slice_max(s, n = 2)
  )
})

test_that("ntile() leaves a GPU NaN out of the bucket count", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    g = c("a", "a", "a", "b", "b", "b", "b"),
    a = c(1, 2, 0, 0, 3, NA, 1),
    b = c(1, 1, 0, 0, 1, 1, 1)
  )
  expect_native_each(df,
    ungrouped = function(d) d |> dplyr::mutate(x = a / b, k = dplyr::ntile(x, 2)),
    grouped = function(d) {
      d |> dplyr::mutate(x = a / b) |> dplyr::group_by(g) |> dplyr::mutate(k = dplyr::ntile(x, 2))
    }
  )
})

# slice_sample() is tested here, not in test-parity-F29-sample.R, because this
# file also runs with the sorted-route thresholds at 0.
test_that("slice_sample() on empty groups kept by filter() draws like dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2, 2, 2), x = c(1, 2, 3, 4, 5))
  expect_same_draws(df, function(d) {
    d |> dplyr::group_by(g, .drop = FALSE) |> dplyr::filter(x > 2) |> dplyr::slice_sample(n = 1)
  }, native = FALSE)
})

test_that("slice_sample(replace = TRUE) on an empty group raises dplyr's error", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c("a", "a", "b"), levels = c("a", "b", "c")), x = 1:3)
  p <- function(d) d |> dplyr::group_by(f, .drop = FALSE) |> dplyr::slice_sample(n = 1, replace = TRUE)
  set.seed(3)
  want <- tryCatch(p(df), error = identity)
  want_next <- stats::runif(1)
  expect_s3_class(want, "rlang_error")
  for (lazy in c(FALSE, TRUE)) {
    set.seed(3)
    got <- suppressWarnings(suppressMessages(
      tryCatch(collect(p(tbl_gpu(df, lazy = lazy))), error = identity)
    ))
    expect_identical(stats::runif(1), want_next)
    expect_s3_class(got, "rlang_error")
    expect_match(conditionMessage(got), "Can't compute indices", fixed = TRUE)
    expect_match(conditionMessage(got), "In group 3", fixed = TRUE)
  }
  # a size of 0 draws nothing, so it stays native
  withr::local_options(cuplyr.fallback = "error")
  p0 <- function(d) d |> dplyr::group_by(f, .drop = FALSE) |> dplyr::slice_sample(n = 0, replace = TRUE)
  expect_equal(nrow(collect(p0(tbl_gpu(df)))), 0L)
})
