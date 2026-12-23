# order_by(), with_order() and `order_by =` arguments must never drop their
# order silently.
#
# dplyr 1.2.1 (R/order-by.R): `order_by(o, f(a1, ...))` is
# `with_order(o, f, a1, ...)`, which evaluates `a1` and `...` in ROW order,
# permutes only `a1` into `o` order (vec_order_radix(): stable, NA last, also
# under desc()), calls `f(a1[perm], ...)` and permutes the result back. So:
#   - a window `f` (cumsum, cummean, lag, ...) runs in `o` order;
#   - an elementwise `f` whose other arguments are scalars gives the plain
#     row-order value (`order_by(o, cumsum(x) * 2)` == `cumsum(x) * 2`);
#   - an elementwise `f` with another row-sized argument gives dplyr's odd
#     `f(a1, b[inverse perm])` value (`cumsum(x) + lag(x)`);
#   - windows inside `a1` itself run in row order (`lag(cumsum(x))`).
# `expect_dplyr_native()` pins the shapes the GPU path must compute itself.

f72_df <- function() {
  tibble::tibble(
    g = c("a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "a", "b"),
    # not in row order, with ties and NAs, in and across groups
    o = c(3L, 1L, NA, 2L, 1L, 5L, 2L, NA, 4L, 1L, 3L, 2L),
    x = c(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
    y = c(2.5, NA, 1, 4, -3, 6, 0.5, 8, 2, -1, 7, 3),
    i = c(1L, 2L, 1L, 2L, 3L, 1L, 2L, 3L, 1L, 2L, 2L, 1L),
    b = c(TRUE, TRUE, NA, FALSE, TRUE, TRUE, FALSE, TRUE, NA, TRUE, TRUE, FALSE),
    dt = as.Date("2021-03-01") + c(5L, 3L, 9L, 1L, 2L, NA, 7L, 0L, 4L, 6L, 8L, 10L),
    s = c("b", "A", "a", "B", NA, "c", "C", "a", "b", "A", "c", "B")
  )
}

# A bigger random table: many ties and NAs in `o`, several groups.
f72_big <- function() {
  set.seed(72)
  n <- 300L
  tibble::tibble(
    g = sample(c("p", "q", "r", "s"), n, replace = TRUE),
    o = sample(c(1:20, NA), n, replace = TRUE),
    x = round(stats::rnorm(n) * 10, 1),
    i = sample(1:5, n, replace = TRUE),
    b = sample(c(TRUE, FALSE, NA), n, replace = TRUE, prob = c(0.6, 0.3, 0.1))
  )
}


# dplyr raises an error for this pipeline; the GPU table must raise an error
# of the same class (eager and lazy), not return a value.
f72_same_error <- function(df, pipeline) {
  cpu <- tryCatch(pipeline(tibble::as_tibble(df)), error = identity)
  expect_s3_class(cpu, "error")
  for (lazy in c(FALSE, TRUE)) {
    gpu <- tryCatch(collect(pipeline(tbl_gpu(df, lazy = lazy))), error = identity)
    expect_s3_class(gpu, class(cpu)[[1]])
  }
}

test_that("order_by(o, cummean(x)) runs cummean in o order (native)", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::cummean(x))))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::cummean(y))))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(dplyr::desc(o), dplyr::cummean(x))))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(-o, dplyr::cummean(x))))
  # an integer argument (cummean accumulates in double)
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::cummean(i))))
  expect_dplyr_native(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(r = dplyr::order_by(o, dplyr::cummean(x)))
  })
  expect_dplyr_native(df, function(d) {
    dplyr::mutate(d, r = dplyr::order_by(o, dplyr::cummean(y)), .by = g)
  })
})

test_that("with_order(o, cummean, x) runs cummean in o order (native)", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::with_order(o, dplyr::cummean, x)))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::with_order(dplyr::desc(o), dplyr::cummean, y)))
  expect_dplyr_native(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(r = dplyr::with_order(o, dplyr::cummean, x))
  })
})

test_that("order_by(o, cumall()/cumany()) run in o order (native)", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::cumall(b))))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::cumany(!b))))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(dplyr::desc(o), dplyr::cumall(b))))
  expect_dplyr_native(df, function(d) {
    d |> dplyr::group_by(g) |>
      dplyr::mutate(r1 = dplyr::order_by(o, dplyr::cumall(b)), r2 = dplyr::order_by(o, dplyr::cumany(b)))
  })
})

test_that("order_by(o, consecutive_id(x)) runs in o order (native)", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::consecutive_id(i))))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::consecutive_id(b))))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::consecutive_id(y))))
  expect_dplyr_native(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(r = dplyr::order_by(dplyr::desc(o), dplyr::consecutive_id(i)))
  })
})

test_that("desugared windows match dplyr on a larger table with many ties and NAs", {
  skip_if_no_gpu()
  df <- f72_big()
  expect_dplyr_native(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(
      m = dplyr::order_by(o, dplyr::cummean(x)),
      a = dplyr::order_by(o, dplyr::cumall(b)),
      y = dplyr::order_by(dplyr::desc(o), dplyr::cumany(b)),
      k = dplyr::order_by(o, dplyr::consecutive_id(i)),
      s = dplyr::order_by(o, cumsum(x)),
      l = dplyr::order_by(dplyr::desc(o), dplyr::lag(x))
    )
  })
})

test_that("directly wrapped scan and shift windows stay native and ordered", {
  skip_if_no_gpu()
  df <- f72_df()
  for (ord in list(quote(o), quote(dplyr::desc(o)), quote(-o))) {
    p <- function(d) {
      rlang::inject(dplyr::mutate(d,
        cs = dplyr::order_by(!!ord, cumsum(x)),
        cp = dplyr::order_by(!!ord, cumprod(i)),
        cmin = dplyr::order_by(!!ord, cummin(y)),
        cmax = dplyr::order_by(!!ord, cummax(y)),
        lg = dplyr::order_by(!!ord, dplyr::lag(x)),
        ld = dplyr::order_by(!!ord, dplyr::lead(y, 2, default = 0))
      ))
    }
    expect_dplyr_native(df, p)
    expect_dplyr_native(df, function(d) dplyr::group_by(d, g) |> p())
  }
})

test_that("integer cumsum under order_by keeps its integer type", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(i))))
})

test_that("rank functions under order_by match dplyr", {
  skip_if_no_gpu()
  df <- f72_df()
  # ties in `i`: row_number()/ntile() break them by position in `o` order
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::row_number(i))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(dplyr::desc(o), dplyr::row_number(i))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::ntile(i, 3))))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(r = dplyr::order_by(o, dplyr::ntile(i, 2)))
  })
  # value-only ranks: the order changes nothing, so these stay native
  expect_dplyr_native(df, function(d) {
    dplyr::mutate(d,
      r1 = dplyr::order_by(o, dplyr::min_rank(i)),
      r2 = dplyr::order_by(o, dplyr::dense_rank(i)),
      r3 = dplyr::order_by(o, dplyr::percent_rank(y)),
      r4 = dplyr::order_by(o, dplyr::cume_dist(y))
    )
  })
})

test_that("roll_*() under order_by match dplyr", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_both(df, function(d) {
    dplyr::mutate(d,
      r1 = dplyr::order_by(o, roll_sum(x, 3)),
      r2 = dplyr::order_by(o, roll_mean(x, 2)),
      r3 = dplyr::order_by(o, roll_min(y, 3, na.rm = TRUE)),
      r4 = dplyr::order_by(dplyr::desc(o), roll_max(x, 2)),
      r5 = dplyr::order_by(o, roll_sd(x, 3))
    )
  })
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, roll_median(x, 3))))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(r = dplyr::order_by(o, roll_mean(x, 2)))
  })
})

test_that("order_by(o, cumsum(x) + lag(x)) gives dplyr's value", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x) + dplyr::lag(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x) - dplyr::lag(x, default = 0))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x) + y)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(dplyr::desc(o), dplyr::cummean(x) * y)))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(r = dplyr::order_by(o, cumsum(x) + dplyr::lag(x)))
  })
})

test_that("an elementwise call with scalar arguments is the row-order value (native)", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x) * 2)))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, abs(cumsum(y)))))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, -cumsum(x))))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, x + 1)))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, round(dplyr::cummean(x), 1))))
  expect_dplyr_native(df, function(d) {
    dplyr::mutate(d, r = dplyr::order_by(o, dplyr::if_else(cumsum(x) > 10, 1, 0)))
  })
  expect_dplyr_native(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(r = dplyr::order_by(o, cumsum(x) / 2))
  })
})

test_that("windows inside the first argument run in row order", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(cumsum(x)))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::cummean(dplyr::lag(x)))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(dplyr::lead(y, default = 0)))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::consecutive_id(dplyr::lag(i)))))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(r = dplyr::order_by(dplyr::desc(o), dplyr::cumall(dplyr::lag(b))))
  })
  # cumsum(x + 1): an elementwise first argument commutes with the order
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x + 1))))
})

test_that("nested order_by() and with_order() with extra arguments match dplyr", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::order_by(x, cumsum(y)))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::order_by(i, cumsum(x)) * 2)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::with_order(o, dplyr::lag, x, 2)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::with_order(o, dplyr::lead, x, default = -1)))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::with_order(o, dplyr::cumall, b)))
})

test_that("order_by() inside filter() keeps its order", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_native(df, function(d) dplyr::filter(d, dplyr::order_by(o, dplyr::cummean(x)) > 5))
  expect_dplyr_native(df, function(d) dplyr::filter(d, dplyr::order_by(o, dplyr::cumany(!b))))
  expect_dplyr_both(df, function(d) dplyr::filter(d, dplyr::order_by(o, cumsum(x) + dplyr::lag(x)) > 10))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::filter(dplyr::order_by(dplyr::desc(o), dplyr::cummean(x)) > 5)
  })
})

test_that("order_by() inside summarise() arguments keeps its order", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_both(df, function(d) dplyr::summarise(d, s = sum(dplyr::order_by(o, dplyr::cummean(x)))))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |>
      dplyr::summarise(s = max(dplyr::order_by(o, dplyr::cummean(x))),
                       t = sum(dplyr::order_by(o, cumsum(x) + dplyr::lag(x)), na.rm = TRUE))
  }, arrange_by = "g")
  expect_dplyr_both(df, function(d) {
    # (last(cumall(b)) in summarise() is typed integer even without order_by():
    # a separate, pre-existing gap, so the logical goes through sum() here)
    d |> dplyr::group_by(g) |>
      dplyr::summarise(l = sum(dplyr::order_by(o, dplyr::cumall(b)), na.rm = TRUE),
                       m = dplyr::last(dplyr::order_by(dplyr::desc(o), dplyr::cummean(x))))
  }, arrange_by = "g")
})

test_that("order_by() shapes dplyr rejects raise dplyr's error", {
  skip_if_no_gpu()
  df <- f72_df()
  # with_order() has no `x` to bind
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::row_number())))
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::ntile(n = 2))))
  # the first argument is a scalar: `order_by` must have size 1
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, 1 + x)))
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, 2 * cumsum(x))))
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(mean(x)))))
  # an aggregate result can't be permuted back
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, mean(x))))
  # `call` must be a call
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, x)))
  # lag()'s own order_by= is taken by with_order()'s `order_by`
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(x, order_by = y))))
  # unary minus is not defined for strings and Dates
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(-s, cumsum(x))))
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(-dt, cumsum(x))))
  f72_same_error(df, function(d) dplyr::filter(d, dplyr::order_by(o, dplyr::row_number()) > 2))
})

test_that("order keys of other types match dplyr", {
  skip_if_no_gpu()
  df <- f72_df()
  df$f <- factor(c("z", "y", "x", "z", "y", "x", "z", NA, "y", "x", "z", "y"), levels = c("z", "x", "y"))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(dt, dplyr::cummean(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(dplyr::desc(dt), cumsum(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(f, dplyr::cummean(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(dplyr::desc(f), cumsum(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(b, dplyr::cummean(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(-b, cumsum(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(y, dplyr::cummean(x))))
  # a general expression as the order key
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o * -1, dplyr::cummean(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(x %% 4, cumsum(x))))
})

test_that("string order keys follow dplyr under C and non-C collations", {
  skip_if_no_gpu()
  df <- f72_df()
  # ascending: vec_order_radix() orders strings in C order in every locale
  withr::with_collate("C", {
    expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(s, dplyr::cummean(x))))
    expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(dplyr::desc(s), cumsum(x))))
  })
  withr::local_collate("en_US.UTF-8")
  skip_if_not(identical(Sys.getlocale("LC_COLLATE"), "en_US.UTF-8"), "en_US.UTF-8 collation not available")
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(s, cumsum(x))))
  # desc() is -xtfrm(): the session collation decides
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(dplyr::desc(s), cumsum(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(dplyr::desc(s), dplyr::cummean(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::lead(x, order_by = dplyr::desc(s))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::lag(x, order_by = dplyr::desc(s))))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(r = dplyr::first(x, order_by = dplyr::desc(s)))
  })
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(r = dplyr::last(x, order_by = dplyr::desc(s)))
  }, arrange_by = "g")
  expect_dplyr_both(df, function(d) dplyr::filter(d, dplyr::lag(x, order_by = dplyr::desc(s)) > 3))
})

test_that("lag/lead/first/last/nth order_by= arguments keep their order", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_native(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(
      a = dplyr::lag(x, order_by = o),
      b2 = dplyr::lead(x, 2, order_by = dplyr::desc(o)),
      c = dplyr::first(x, order_by = o),
      e = dplyr::last(x, order_by = dplyr::desc(o)),
      f = dplyr::nth(x, 2, order_by = o)
    )
  })
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(
      a = dplyr::first(x, order_by = o),
      e = dplyr::last(x, order_by = dplyr::desc(o)),
      f = dplyr::nth(y, 2, order_by = o)
    )
  }, arrange_by = "g")
  expect_dplyr_both(df, function(d) dplyr::slice_min(d, o, n = 3))
  expect_dplyr_both(df, function(d) dplyr::group_by(d, g) |> dplyr::slice_max(o, n = 2))
  expect_dplyr_both(df, function(d) dplyr::arrange(d, o) |> dplyr::mutate(r = cumsum(x), .by = g))
})

test_that("order_by() on 0-row and all-NA-order inputs matches dplyr", {
  skip_if_no_gpu()
  df <- f72_df()
  empty <- df[0, ]
  expect_dplyr_both(empty, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::cummean(x))))
  expect_dplyr_both(empty, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x) * 2)))
  expect_dplyr_both(empty, function(d) dplyr::group_by(d, g) |> dplyr::mutate(r = dplyr::order_by(o, dplyr::cumall(b))))
  all_na <- df
  all_na$o <- NA_integer_
  expect_dplyr_both(all_na, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::cummean(x))))
  expect_dplyr_both(all_na, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x) + dplyr::lag(x))))
  expect_dplyr_both(all_na, function(d) dplyr::mutate(d, r = dplyr::order_by(dplyr::desc(o), dplyr::consecutive_id(i))))
})

test_that("a lazy order_by() plan survives compute()", {
  skip_if_no_gpu()
  df <- f72_df()
  expected <- dplyr::mutate(df, r = dplyr::order_by(o, dplyr::cummean(x)), q = dplyr::order_by(o, cumsum(x) + dplyr::lag(x)))
  got <- tbl_gpu(df) |> as_lazy() |>
    dplyr::mutate(r = dplyr::order_by(o, dplyr::cummean(x)), q = dplyr::order_by(o, cumsum(x) + dplyr::lag(x))) |>
    dplyr::compute() |>
    collect()
  expect_equal(tibble::as_tibble(got), tibble::as_tibble(expected))
})

test_that("order_by() with scalar extra arguments given as expressions stays native", {
  skip_if_no_gpu()
  df <- tibble::tibble(o = c(3L, 1L, NA, 2L, 1L), x = c(1, 2, 3, 4, 5))
  k <- 2L
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lead(x, default = -1))))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(x, k))))
})

test_that("an extra argument is evaluated once on the native path", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- tibble::tibble(o = c(3L, 1L, NA, 2L, 1L), x = c(1, 2, 3, 4, 5))
  calls <- 0L
  bump <- function() {
    calls <<- calls + 1L
    1L
  }
  dplyr::mutate(tbl_gpu(df), r = dplyr::order_by(o, dplyr::lag(x, bump())))
  expect_identical(calls, 1L)
})

test_that("order_by() with a row-sized extra argument runs on the CPU, not unordered", {
  skip_if_no_gpu()
  df <- tibble::tibble(o = c(3L, 1L, NA, 2L, 1L), x = c(1, 2, 3, 4, 5))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x) / sum(x))))
})

test_that("a NULL extra argument raises dplyr's error", {
  skip_if_no_gpu()
  df <- f72_df()
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::with_order(o, dplyr::lag, x, NULL)))
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::with_order(o, dplyr::lag, x, n = NULL)))
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(x, n = NULL))))
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x) + NULL)))
})

test_that("a NULL lag() default under order_by() gives dplyr's value", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(x, default = NULL))))
})

test_that("order_by(o, rank(desc(x))) stays native", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- f72_df()
  expect_dplyr_both(df, function(d) {
    dplyr::mutate(d,
      r1 = dplyr::order_by(o, dplyr::min_rank(dplyr::desc(x))),
      r2 = dplyr::order_by(o, dplyr::dense_rank(dplyr::desc(y))),
      r3 = dplyr::order_by(o, dplyr::percent_rank(dplyr::desc(y))),
      r4 = dplyr::order_by(o, dplyr::cume_dist(dplyr::desc(x)))
    )
  })
  expect_dplyr_both(df, function(d) {
    dplyr::mutate(d, r = dplyr::with_order(o, dplyr::min_rank, dplyr::desc(x)), .by = g)
  })
  # and the value is the one without order_by()
  plain <- dplyr::mutate(df, r = dplyr::min_rank(dplyr::desc(y)))
  gpu <- collect(dplyr::mutate(tbl_gpu(df), r = dplyr::order_by(o, dplyr::min_rank(dplyr::desc(y)))))
  expect_equal(gpu$r, plain$r)
})

test_that("select()/filter() after an order_by() window mutate keep the order column alive", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_both(df, function(d) {
    d |>
      dplyr::mutate(r = dplyr::order_by(o, cumsum(x))) |>
      dplyr::select(g, r) |>
      dplyr::filter(r > 10)
  })
  expect_dplyr_both(df, function(d) {
    d |>
      dplyr::select(o, x) |>
      dplyr::mutate(r = dplyr::order_by(o, dplyr::lag(x))) |>
      dplyr::select(r)
  })
})

test_that("an order key created earlier in the same mutate() call is used", {
  skip_if_no_gpu()
  df <- f72_df()
  expect_dplyr_both(df, function(d) dplyr::mutate(d, k = o * 2L, r = dplyr::order_by(k, cumsum(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, o = -o, r = dplyr::order_by(o, cumsum(x)), .by = g))
})

test_that("wide roll_*() windows run in the order_by() order", {
  skip_if_no_gpu()
  set.seed(7201)
  n <- 1500L
  df <- tibble::tibble(
    g = sample(c("p", "q"), n, replace = TRUE),
    o = sample(c(1:50, NA), n, replace = TRUE),
    x = round(stats::rnorm(n) * 10, 1)
  )
  for (path in c("auto", "scans", "cudf")) {
    withr::local_options(cuplyr.roll_path = path)
    expect_dplyr_both(df, function(d) {
      dplyr::mutate(d,
        r1 = dplyr::order_by(o, roll_sum(x, 100)),
        r2 = dplyr::order_by(o, roll_mean(x, 300)),
        r3 = dplyr::order_by(dplyr::desc(o), roll_max(x, 150)),
        r4 = dplyr::order_by(o, roll_sd(x, 64)),
        .by = g
      )
    })
  }
})

# Run `pipeline` on a tibble and on a GPU table (eager or lazy) with a fresh
# counter each time; return both call counts and both results.
f72_count <- function(df, pipeline, lazy = FALSE) {
  calls <- 0L
  bump <- function() {
    calls <<- calls + 1L
    calls
  }
  cpu <- pipeline(df, bump)
  cpu_calls <- calls
  calls <- 0L
  t <- tbl_gpu(df, lazy = lazy)
  gpu <- tibble::as_tibble(collect(pipeline(t, bump)))
  list(cpu = tibble::as_tibble(cpu), cpu_calls = cpu_calls, gpu = gpu, gpu_calls = calls)
}

test_that("a column-free call inside the first argument runs once, natively (mutate, eager and lazy)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- tibble::tibble(o = c(3L, 1L, 2L, 1L), x = c(1, 2, 3, 4))
  pipeline <- function(d, bump) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x + bump())))
  for (lazy in c(FALSE, TRUE)) {
    res <- f72_count(df, pipeline, lazy = lazy)
    expect_identical(res$cpu_calls, 1L)
    expect_identical(res$gpu_calls, 1L)
    expect_equal(res$cpu$r, c(14, 3, 12, 8))
    expect_equal(res$gpu, res$cpu)
  }
})

test_that("a column-free call inside the first argument runs once (filter, with_order)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- tibble::tibble(o = c(3L, 1L, 2L, 1L), x = c(1, 2, 3, 4))
  res <- f72_count(df, function(d, bump) dplyr::filter(d, dplyr::order_by(o, cumsum(x + bump())) > 8))
  expect_identical(res$gpu_calls, 1L)
  expect_identical(nrow(res$cpu), 2L)
  expect_equal(res$gpu, res$cpu)
  res <- f72_count(df, function(d, bump) dplyr::mutate(d, r = dplyr::with_order(o, cumsum, x + bump())))
  expect_identical(res$gpu_calls, 1L)
  expect_equal(res$gpu, res$cpu)
  # a window inside the first argument, and a non-window head
  res <- f72_count(df, function(d, bump) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(cumsum(x) * bump()))))
  expect_identical(res$gpu_calls, 1L)
  expect_equal(res$gpu, res$cpu)
  res <- f72_count(df, function(d, bump) dplyr::mutate(d, r = dplyr::order_by(o, abs(x - bump()))))
  expect_identical(res$gpu_calls, 1L)
  expect_equal(res$gpu, res$cpu)
})

test_that("a random first argument draws once: the value is dplyr's under the same seed", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- tibble::tibble(o = c(3L, 1L, 2L, 1L), x = c(1, 2, 3, 4))
  withr::local_seed(1)
  cpu <- dplyr::mutate(df, r = dplyr::order_by(o, cumsum(x + stats::runif(1))))
  withr::local_seed(1)
  gpu <- collect(dplyr::mutate(tbl_gpu(df), r = dplyr::order_by(o, cumsum(x + stats::runif(1)))))
  expect_equal(gpu$r, cpu$r)
  expect_equal(cpu$r, c(11.062035, 2.265509, 9.796526, 6.531017), tolerance = 1e-6)
})

test_that("first argument and extras are each evaluated once, the argument first", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- tibble::tibble(o = c(3L, 1L, 2L, 1L), x = c(1, 2, 3, 4))
  seen <- character()
  note <- function(tag, value) {
    seen <<- c(seen, tag)
    value
  }
  pipeline <- function(d) {
    dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(x * note("a1", 2), note("n", 1L), default = note("def", 0))))
  }
  cpu <- pipeline(df)
  cpu_seen <- seen
  seen <- character()
  gpu <- collect(pipeline(tbl_gpu(df)))
  expect_identical(seen, cpu_seen)
  expect_equal(tibble::as_tibble(gpu), cpu)
})

test_that("an extra that reads a column is found before any extra is evaluated", {
  skip_if_no_gpu()
  df <- tibble::tibble(o = c(3L, 1L, 2L, 1L), x = c(1, 2, 3, 4), y = c(5, 6, 7, 8))
  calls <- 0L
  bump <- function() {
    calls <<- calls + 1L
    1
  }
  pipeline <- function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::if_else(cumsum(x) > 3, bump(), y)))
  cpu <- pipeline(df)
  expect_identical(calls, 1L)
  calls <- 0L
  gpu <- collect(pipeline(tbl_gpu(df)))
  expect_identical(calls, 1L)  # the CPU run only
  expect_equal(tibble::as_tibble(gpu), cpu)
})

test_that("a first argument of a classed type that is not a column stays native with dplyr's value", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- tibble::tibble(
    o = c(3L, 1L, NA, 2L, 1L),
    t = as.POSIXct(c("2020-01-01 10:00", "2020-01-02 10:00", NA, "2020-01-04 10:00", "2020-01-05 10:00"),
                   tz = "America/New_York"),
    u = as.POSIXct(c("2021-01-01 10:00", "2021-01-02 10:00", "2021-01-03 10:00", NA, "2021-01-05 10:00"),
                   tz = "Asia/Tokyo"),
    d = as.Date(c("2020-01-01", NA, "2020-01-03", "2020-01-04", NA)),
    d2 = as.Date("2021-05-05") + 0:4
  )
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(dplyr::coalesce(t, u)))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(dplyr::coalesce(u, t)))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lead(dplyr::coalesce(d, d2)))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(dplyr::desc(o), dplyr::lag(.data$t))))
  gpu <- collect(dplyr::mutate(tbl_gpu(df), r = dplyr::order_by(o, dplyr::lag(dplyr::coalesce(u, t)))))
  expect_identical(attr(gpu$r, "tzone"), "Asia/Tokyo")
})

test_that("a factor first argument gives dplyr's value", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    o = c(3L, 1L, NA, 2L, 1L),
    f = factor(c("a", "b", NA, "a", "c")),
    f2 = factor(c("b", "b", "a", "a", "c"))
  )
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(.data$f))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(dplyr::coalesce(f, f2)))))
})

test_that("Date and POSIXct extras keep their class and zone, natively", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- tibble::tibble(
    o = c(3L, 1L, NA, 2L, 1L),
    d = as.Date(c("2020-01-01", NA, "2020-01-03", "2020-01-04", "2020-01-05")),
    t = as.POSIXct(c("2020-01-01 10:00", "2020-01-02 10:00", NA, "2020-01-04 10:00", "2020-01-05 10:00"),
                   tz = "America/New_York")
  )
  dflt_d <- as.Date("1999-12-31")
  dflt_t <- as.POSIXct("1999-12-31 23:00", tz = "Asia/Tokyo")
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(d, default = dflt_d))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lead(t, default = dflt_t))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::with_order(o, dplyr::lead, t, 1L, dflt_t)))
  gpu <- collect(dplyr::mutate(tbl_gpu(df), r = dplyr::order_by(o, dplyr::lead(t, default = dflt_t))))
  expect_identical(attr(gpu$r, "tzone"), "America/New_York")
})

test_that("an extra named like both a column and an environment variable reads the column", {
  skip_if_no_gpu()
  df <- tibble::tibble(o = c(3L, 1L, NA, 2L, 1L), x = c(1, 2, 3, 4, 5), k = c(10L, 20L, 30L, 40L, 50L))
  k <- 1L
  expect_dplyr_both(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x) + k)))
  f72_same_error(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(x, k))))
})

test_that("`.env$k` extras stay native and read the environment", {
  skip_if_no_gpu()
  df <- tibble::tibble(o = c(3L, 1L, NA, 2L, 1L), x = c(1, 2, 3, 4, 5), k = c(10L, 20L, 30L, 40L, 50L))
  k <- 2L
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, cumsum(x) * .env$k)))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::order_by(o, dplyr::lag(x, .env$k))))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, r = dplyr::with_order(o, dplyr::lag, x, .env[["k"]])))
})
