# mutate(.keep = "used") keeps, and .keep = "unused" drops, a column read
# only as an order key: order_by(), with_order() and the order_by = argument
# of lag()/lead()/first()/last()/nth() (#68). dplyr counts every column the
# data mask reads, the order key included, even where the order has no
# effect on the value (an order-invariant rank, an elementwise function).

p68k_df <- function() {
  data.frame(
    x = c(1L, NA, 3L, 4L, 6L),
    o = c(4L, 3L, NA, 1L, 2L),
    w = c(2, 1, 5, 3, 4),
    z = 5:9,
    g = c(1L, 1L, 2L, 2L, 2L)
  )
}

p68k_dots <- list(
  order_by = quote(dplyr::order_by(o, cumsum(x))),
  with_order = quote(dplyr::with_order(o, cumsum, x)),
  cummean = quote(dplyr::order_by(w, dplyr::cummean(x))),
  lag = quote(dplyr::lag(x, order_by = o)),
  lead = quote(dplyr::lead(x, order_by = o)),
  lag_n_default = quote(dplyr::lag(x, n = 2L, default = 0L, order_by = o)),
  first = quote(dplyr::first(x, order_by = o)),
  last = quote(dplyr::last(x, order_by = o)),
  nth = quote(dplyr::nth(x, 2L, order_by = o)),
  desc_key = quote(dplyr::lag(x, order_by = dplyr::desc(w))),
  minus_key = quote(dplyr::lead(x, order_by = -w)),
  nested = quote(dplyr::order_by(o, cumsum(x)) + 1L),
  # the order does not change these values, but dplyr still reads `o`
  min_rank = quote(dplyr::order_by(o, dplyr::min_rank(x))),
  elementwise = quote(dplyr::order_by(o, x * 2L)),
  row_number_x = quote(dplyr::with_order(o, dplyr::row_number, x))
)

# mutate(y = <dot>, .keep = keep) on `d`, optionally grouped or with .by
p68k_pipeline <- function(dot, keep, by = c("none", "group_by", ".by")) {
  by <- match.arg(by)
  force(dot)
  force(keep)
  function(d) {
    if (identical(by, "group_by")) {
      d <- group_by(d, g)
    }
    if (identical(by, ".by")) {
      return(rlang::inject(mutate(d, y = !!dot, .keep = !!keep, .by = g)))
    }
    rlang::inject(mutate(d, y = !!dot, .keep = !!keep))
  }
}

test_that("mutate(.keep = 'used') keeps a column read only as an order key (#68)", {
  skip_if_no_gpu()
  for (nm in names(p68k_dots)) {
    pipeline <- p68k_pipeline(p68k_dots[[nm]], "used")
    expect_same_as_dplyr(p68k_df(), pipeline, info = nm)
    expect_same_as_dplyr_lazy(p68k_df(), pipeline, info = nm)
  }
})

test_that("mutate(.keep = 'unused') drops a column read only as an order key (#68)", {
  skip_if_no_gpu()
  for (nm in names(p68k_dots)) {
    pipeline <- p68k_pipeline(p68k_dots[[nm]], "unused")
    expect_same_as_dplyr(p68k_df(), pipeline, info = nm)
    expect_same_as_dplyr_lazy(p68k_df(), pipeline, info = nm)
  }
})

test_that("grouped and .by mutate() count the order key as used (#68)", {
  skip_if_no_gpu()
  for (nm in c("order_by", "lag", "first", "nth", "desc_key", "min_rank")) {
    for (by in c("group_by", ".by")) {
      for (keep in c("used", "unused")) {
        pipeline <- p68k_pipeline(p68k_dots[[nm]], keep, by)
        info <- paste(nm, by, keep)
        expect_same_as_dplyr(p68k_df(), pipeline, info = info)
        expect_same_as_dplyr_lazy(p68k_df(), pipeline, info = info)
      }
    }
  }
})

test_that("order keys over several dots and 0-row input (#68)", {
  skip_if_no_gpu()
  for (keep in c("used", "unused")) {
    two <- function(d) {
      mutate(d, y = dplyr::lag(x, order_by = o), q = dplyr::first(z, order_by = w), .keep = keep)
    }
    expect_same_as_dplyr(p68k_df(), two, info = keep)
    expect_same_as_dplyr_lazy(p68k_df(), two, info = keep)

    # a later dot reads the earlier dot's result as its order key
    chained <- function(d) {
      mutate(d, k = -o, y = dplyr::lag(x, order_by = k), .keep = keep)
    }
    expect_same_as_dplyr(p68k_df(), chained, info = keep)
    expect_same_as_dplyr_lazy(p68k_df(), chained, info = keep)

    # the dot overwrites its own order column
    overwrite <- function(d) mutate(d, o = dplyr::lag(x, order_by = o), .keep = keep)
    expect_same_as_dplyr(p68k_df(), overwrite, info = keep)
    expect_same_as_dplyr_lazy(p68k_df(), overwrite, info = keep)

    empty <- function(d) {
      mutate(filter(d, x > 100L), y = dplyr::order_by(o, cumsum(x)), .keep = keep)
    }
    expect_same_as_dplyr(p68k_df(), empty, info = keep)
    expect_same_as_dplyr_lazy(p68k_df(), empty, info = keep)
  }
})

test_that("transmute() and .keep = 'all'/'none' are unchanged by order keys (#68)", {
  skip_if_no_gpu()
  for (keep in c("all", "none")) {
    pipeline <- p68k_pipeline(p68k_dots[["lag"]], keep)
    expect_same_as_dplyr(p68k_df(), pipeline, info = keep)
    expect_same_as_dplyr_lazy(p68k_df(), pipeline, info = keep)
  }
  tr <- function(d) transmute(d, y = dplyr::order_by(o, cumsum(x)))
  expect_same_as_dplyr(p68k_df(), tr)
  expect_same_as_dplyr_lazy(p68k_df(), tr)
})

test_that("order-key mutate(.keep =) stays on the GPU (#68)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  for (nm in c("order_by", "with_order", "lag", "lead", "first", "last", "nth",
               "desc_key", "min_rank", "elementwise")) {
    for (lazy in c(FALSE, TRUE)) {
      for (keep in c("used", "unused")) {
        gt <- tbl_gpu(p68k_df(), lazy = lazy)
        res <- tryCatch({
          collect(p68k_pipeline(p68k_dots[[nm]], keep)(gt))
          "native"
        }, error = conditionMessage)
        expect_identical(res, "native", info = paste(nm, keep, if (lazy) "lazy" else "eager"))
      }
    }
  }
})
