# #267: a grouped (or `.by`) mutate() that assigns to a group column keeps the
# groups it started with for the whole call.
#
# dplyr evaluates every expression of one mutate() call over the groups of its
# input, and regroups by the new values only at the end
# (dplyr_col_modify.grouped_df()). cuplyr splits a call whose window call reads
# a column the same call made into several steps, and a window step after the
# step that overwrote a group column grouped by the new values. Covered: a
# window over an earlier output and over the reassigned column itself, every
# window family (cumulative, rank, shift, aggregate, with order_by), several
# group columns, a column reassigned twice, NA keys, factor/Date/string keys,
# no rows, `.keep`/`.before`/`.after`, the grouping of the result, the
# min()/max(na.rm = TRUE) warning's group label, eager and lazy.

h267_df <- function() {
  data.frame(
    g = c(1L, 1L, 2L, 2L, 3L, 2L),
    h = c("a", "b", "a", "a", "b", "b"),
    x = c(1, 2, 3, 4, 5, 6)
  )
}

h267_both <- function(df, pipeline, ...) {
  expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

test_that("a window over an earlier output keeps the input's groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y)))
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y), r = row_number(), m = mean(y)))
  # the issue's example
  h267_both(data.frame(g = c(1L, 1L, 2L, 2L), x = c(1, 2, 3, 4)),
            function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y)))
  # steps before the call (one plan when lazy)
  h267_both(df, function(d) {
    d |> filter(x > 1) |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y)) |> mutate(t = s * 2)
  })
  # no rows
  h267_both(df[0, ], function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y)))
  # calls that were right before stay right: the window reads only input
  # columns, or no group column is reassigned
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, s = cumsum(x)))
  h267_both(df, function(d) d |> group_by(g) |> mutate(y = x, s = cumsum(y), m = mean(y)))
})

test_that("a window over an earlier output keeps the `.by` groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  h267_both(df, function(d) mutate(d, g = 0L, y = x, s = cumsum(y), .by = g))
  h267_both(df, function(d) mutate(d, h = "z", y = x * 2, s = cumsum(y), n = n(), .by = c(g, h)))
})

test_that("a window over the reassigned group column keeps the input's groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 1L, s = cumsum(g)))
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = g * 2L, s = cumsum(g), l = dplyr::lag(g)))
  h267_both(df, function(d) mutate(d, g = 1L, s = cumsum(g), .by = g))
  # the reassignment is itself a window call
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = row_number(), s = cumsum(g)))
})

test_that("several group columns with one reassigned (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  h267_both(df, function(d) d |> group_by(g, h) |> mutate(h = "z", y = x * 2, s = cumsum(y), n = n()))
  h267_both(df, function(d) d |> group_by(h, g) |> mutate(g = 9L, y = x, m = mean(y), r = row_number()))
})

test_that("a group column reassigned twice (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = g * 10L, y = x, g = 0L, s = cumsum(y), l = dplyr::lag(y)))
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y), g = 5L, t = cumsum(s)))
})

test_that("a group column reassigned after the first window step (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  h267_both(df, function(d) d |> group_by(g) |> mutate(y = x, s = cumsum(y), g = 0L, t = cumsum(s)))
  h267_both(df, function(d) d |> group_by(g) |> mutate(y = x, g = 0L, s = cumsum(y)))
})

test_that("window functions under order_by keep the input's groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  h267_both(df, function(d) {
    d |> group_by(g) |> mutate(g = 0L, y = -x, o = dplyr::order_by(y, cumsum(x)), f = dplyr::first(x, order_by = y),
                               l = dplyr::lag(x, order_by = y))
  })
})

test_that("rank functions keep the input's groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  h267_both(df, function(d) {
    d |> group_by(g) |> mutate(g = 0L, y = x, rk = dplyr::min_rank(y), dr = dplyr::dense_rank(desc(y)),
                               pr = dplyr::percent_rank(y), cd = dplyr::cume_dist(y), rn = row_number(y))
  })
})

test_that("shift and cumulative functions keep the input's groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  h267_both(df, function(d) {
    d |> group_by(g) |> mutate(g = 0L, y = x, l = dplyr::lag(y, default = 0), ld = dplyr::lead(y), cx = cummax(y),
                               cn = cummin(y), cp = cumprod(y))
  })
  h267_both(df, function(d) {
    d |> group_by(g) |> mutate(g = 0L, y = x, cm = dplyr::cummean(y), ca = dplyr::cumany(y > 2), cl = dplyr::cumall(y < 4),
                               ci = dplyr::consecutive_id(y))
  })
})

test_that("aggregates later in the call keep the input's groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  h267_both(df, function(d) {
    d |> group_by(g) |> mutate(g = 0L, y = x, m = mean(y), mx = max(y), mn = min(y), sm = sum(y),
                               n = n(), nd = n_distinct(y), fi = dplyr::first(y), la = dplyr::last(y))
  })
  # an aggregate of an input column next to a reassignment
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, m = mean(x), s = cumsum(y)))
  # an aggregate inside a larger expression
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, z = y - mean(y)))
})

test_that("the result is regrouped by the new values, as dplyr does (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  # groups 3 and 1 merge into one
  merge <- function(d) {
    d |> group_by(g) |> mutate(g = if_else(g == 3L, 1L, g), y = x, s = cumsum(y))
  }
  h267_both(df, merge)
  h267_both(df, function(d) merge(d) |> summarise(n = n(), s = sum(s), .groups = "drop"), arrange_by = "g")
  h267_both(df, function(d) merge(d) |> mutate(t = cumsum(s)))
  for (lazy in c(FALSE, TRUE)) {
    got <- merge(tbl_gpu(df, lazy = lazy))
    expect_identical(group_vars(got), "g")
    expect_identical(n_groups(collect(got)), 2L)
  }
  # `.by`: the result is not grouped
  h267_both(df, function(d) mutate(d, g = 0L, y = x, s = cumsum(y), .by = g) |> summarise(n = n()))
})

test_that("`.keep`, `.before` and `.after` with a reassigned group column (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  for (k in c("all", "used", "unused", "none")) {
    h267_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y), .keep = k))
  }
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y), .before = 1))
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y), .after = g))
  h267_both(df, function(d) mutate(d, g = 0L, y = x, s = cumsum(y), .by = g, .keep = "none"))
  # no temporary column reaches the result or the lazy table's names
  for (lazy in c(FALSE, TRUE)) {
    got <- tbl_gpu(df, lazy = lazy) |> group_by(g, h) |> mutate(g = 0L, h = "z", y = x, s = cumsum(y))
    expect_identical(names(got), c("g", "h", "x", "y", "s"))
    expect_identical(names(collect(got)), c("g", "h", "x", "y", "s"))
  }
})

test_that("NA group keys keep their own group (#267)", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1L, NA, NA, 2L, 2L, 1L), x = c(1, 2, 3, 4, 5, 6))
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 5L, y = x, s = cumsum(y), r = row_number()))
  h267_both(df, function(d) mutate(d, g = 5L, y = x, m = mean(y), .by = g))
})

test_that("factor, Date and character group columns (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  df$f <- factor(df$h, levels = c("b", "a"))
  df$dt <- as.Date("2020-01-01") + df$g
  h267_both(df, function(d) d |> group_by(f) |> mutate(f = factor("q"), y = x, s = cumsum(y)))
  h267_both(df, function(d) d |> group_by(dt) |> mutate(dt = as.Date("2021-01-01"), y = x, s = cumsum(y)))
  h267_both(df, function(d) d |> group_by(h) |> mutate(h = "z", y = x, s = cumsum(y), r = row_number()))
  # a factor key that stays, beside a reassigned one
  h267_both(df, function(d) d |> group_by(f, g) |> mutate(g = 0L, y = x, s = cumsum(y), m = mean(y)))
  # a factor key reassigned on the GPU: to a string, to another factor, by `.by`
  df$f2 <- factor(c("u", "v", "u", "v", "v", "u"))
  h267_both(df, function(d) d |> group_by(f) |> mutate(f = "z", y = x, s = cumsum(y), m = mean(y), r = row_number()))
  h267_both(df, function(d) d |> group_by(f) |> mutate(f = f2, y = x, s = cumsum(y), r = row_number()))
  h267_both(df, function(d) mutate(d, f = "z", y = x, s = cumsum(y), n = n(), .by = f))
})

test_that("cur_group_id() and a window after a reassignment (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, id = dplyr::cur_group_id(), s = cumsum(y)))
})

test_that("min()/max(na.rm = TRUE) after a reassignment: values and dplyr's warning (#267)", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1L, 1L, 2L, 2L), x = c(1, 2, NA, NA))
  pipeline <- function(d) d |> group_by(g) |> mutate(g = 0L, y = x, m = max(y, na.rm = TRUE))
  want <- suppressWarnings(pipeline(tibble::as_tibble(df)))
  for (lazy in c(FALSE, TRUE)) {
    expect_warning(
      got <- collect(pipeline(tbl_gpu(df, lazy = lazy))),
      "In group 2: `g = 2`", fixed = TRUE
    )
    expect_equal(got$m, want$m)
    expect_identical(names(got), names(want))
  }
})

test_that("only a call that needs the original keys copies them (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  plan_text <- function(q) paste(utils::capture.output(explain(q)), collapse = "\n")
  # the copy is the internal `..wingrp<k>..` column
  copies <- function(q) grepl("..wingrp", plan_text(q), fixed = TRUE)
  lz <- tbl_gpu(df, lazy = TRUE) |> group_by(g)
  # no group column reassigned, two window steps
  expect_false(copies(lz |> mutate(y = x, s = cumsum(y))))
  # reassigned, but one window step that runs before the assignment
  expect_false(copies(lz |> mutate(g = 0L, s = cumsum(x))))
  # reassigned, and a window step after it
  expect_true(copies(lz |> mutate(g = 0L, y = x, s = cumsum(y))))
  h267_both(df, function(d) d |> group_by(g) |> mutate(y = x, s = cumsum(y)))
  h267_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y)))
})
