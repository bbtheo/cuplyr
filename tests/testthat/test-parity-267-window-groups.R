# A grouped (or `.by`) mutate() that assigns to a group column keeps the groups it
# started with for the whole call, as in dplyr, and regroups by the new values only
# at the end: also when a window call reads a column the same call made, which
# splits the mutate() into several steps.

h267_df <- function() {
  data.frame(
    g = c(1L, 1L, 2L, 2L, 3L, 2L),
    h = c("a", "b", "a", "a", "b", "b"),
    x = c(1, 2, 3, 4, 5, 6)
  )
}

test_that("a window over an earlier output keeps the input's groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y)))
  expect_dplyr_both(
    df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y), r = row_number(), m = mean(y))
  )
  # the issue's example
  expect_dplyr_both(data.frame(g = c(1L, 1L, 2L, 2L), x = c(1, 2, 3, 4)),
                    function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y)))
  # steps before the call (one plan when lazy)
  expect_dplyr_both(df, function(d) {
    d |> filter(x > 1) |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y)) |> mutate(t = s * 2)
  })
  # no rows
  expect_dplyr_both(df[0, ], function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y)))
  # calls that were right before stay right: the window reads only input
  # columns, or no group column is reassigned
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, s = cumsum(x)))
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(y = x, s = cumsum(y), m = mean(y)))
})

test_that("a window over an earlier output keeps the `.by` groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  expect_dplyr_both(df, function(d) mutate(d, g = 0L, y = x, s = cumsum(y), .by = g))
  expect_dplyr_both(df, function(d) mutate(d, h = "z", y = x * 2, s = cumsum(y), n = n(), .by = c(g, h)))
})

test_that("a window over the reassigned group column keeps the input's groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(g = 1L, s = cumsum(g)))
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(g = g * 2L, s = cumsum(g), l = dplyr::lag(g)))
  expect_dplyr_both(df, function(d) mutate(d, g = 1L, s = cumsum(g), .by = g))
  # the reassignment is itself a window call
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(g = row_number(), s = cumsum(g)))
})

test_that("several group columns with one reassigned (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  expect_dplyr_both(df, function(d) d |> group_by(g, h) |> mutate(h = "z", y = x * 2, s = cumsum(y), n = n()))
  expect_dplyr_both(
    df, function(d) d |> group_by(h, g) |> mutate(g = 9L, y = x, m = mean(y), r = row_number())
  )
})

test_that("a group column reassigned twice (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  expect_dplyr_both(
    df, function(d) d |> group_by(g) |> mutate(g = g * 10L, y = x, g = 0L, s = cumsum(y), l = dplyr::lag(y))
  )
  expect_dplyr_both(
    df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y), g = 5L, t = cumsum(s))
  )
})

test_that("a group column reassigned after the first window step (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(y = x, s = cumsum(y), g = 0L, t = cumsum(s)))
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(y = x, g = 0L, s = cumsum(y)))
})

test_dplyr_both(
  "window functions under order_by keep the input's groups (#267)",
  h267_df(),
  function(d) {
    d |> group_by(g) |> mutate(g = 0L, y = -x, o = dplyr::order_by(y, cumsum(x)), f = dplyr::first(x, order_by = y),
                 l = dplyr::lag(x, order_by = y))
  }
)

test_dplyr_both(
  "rank functions keep the input's groups (#267)",
  h267_df(),
  function(d) {
    d |> group_by(g) |> mutate(g = 0L, y = x, rk = dplyr::min_rank(y), dr = dplyr::dense_rank(desc(y)),
                 pr = dplyr::percent_rank(y), cd = dplyr::cume_dist(y), rn = row_number(y))
  }
)

test_that("shift and cumulative functions keep the input's groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  expect_dplyr_both(df, function(d) {
    d |> group_by(g) |> mutate(g = 0L, y = x, l = dplyr::lag(y, default = 0), ld = dplyr::lead(y), cx = cummax(y),
                                       cn = cummin(y), cp = cumprod(y))
  })
  expect_dplyr_both(df, function(d) {
    d |> group_by(g) |> mutate(g = 0L, y = x, cm = dplyr::cummean(y), ca = dplyr::cumany(y > 2), cl = dplyr::cumall(y < 4),
                                       ci = dplyr::consecutive_id(y))
  })
})

test_that("aggregates later in the call keep the input's groups (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  expect_dplyr_both(df, function(d) {
    d |> group_by(g) |> mutate(g = 0L, y = x, m = mean(y), mx = max(y), mn = min(y), sm = sum(y),
                                       n = n(), nd = n_distinct(y), fi = dplyr::first(y), la = dplyr::last(y))
  })
  # an aggregate of an input column next to a reassignment
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, m = mean(x), s = cumsum(y)))
  # an aggregate inside a larger expression
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, z = y - mean(y)))
})

test_that("the result is regrouped by the new values, as dplyr does (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  # groups 3 and 1 merge into one
  merge <- function(d) {
    d |> group_by(g) |> mutate(g = if_else(g == 3L, 1L, g), y = x, s = cumsum(y))
  }
  expect_dplyr_both(df, merge)
  expect_dplyr_both(
    df, function(d) merge(d) |> summarise(n = n(), s = sum(s), .groups = "drop"), arrange_by = "g"
  )
  expect_dplyr_both(df, function(d) merge(d) |> mutate(t = cumsum(s)))
  for (lazy in c(FALSE, TRUE)) {
    got <- merge(tbl_gpu(df, lazy = lazy))
    expect_identical(group_vars(got), "g")
    expect_identical(n_groups(collect(got)), 2L)
  }
  # `.by`: the result is not grouped
  expect_dplyr_both(df, function(d) mutate(d, g = 0L, y = x, s = cumsum(y), .by = g) |> summarise(n = n()))
})

test_that("`.keep`, `.before` and `.after` with a reassigned group column (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  for (k in c("all", "used", "unused", "none")) {
    expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y), .keep = k))
  }
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y), .before = 1))
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y), .after = g))
  expect_dplyr_both(df, function(d) mutate(d, g = 0L, y = x, s = cumsum(y), .by = g, .keep = "none"))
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
  expect_dplyr_both(
    df, function(d) d |> group_by(g) |> mutate(g = 5L, y = x, s = cumsum(y), r = row_number())
  )
  expect_dplyr_both(df, function(d) mutate(d, g = 5L, y = x, m = mean(y), .by = g))
})

test_that("factor, Date and character group columns (#267)", {
  skip_if_no_gpu()
  df <- h267_df()
  df$f <- factor(df$h, levels = c("b", "a"))
  df$dt <- as.Date("2020-01-01") + df$g
  expect_dplyr_both(df, function(d) d |> group_by(f) |> mutate(f = factor("q"), y = x, s = cumsum(y)))
  expect_dplyr_both(
    df, function(d) d |> group_by(dt) |> mutate(dt = as.Date("2021-01-01"), y = x, s = cumsum(y))
  )
  expect_dplyr_both(
    df, function(d) d |> group_by(h) |> mutate(h = "z", y = x, s = cumsum(y), r = row_number())
  )
  # a factor key that stays, beside a reassigned one
  expect_dplyr_both(df, function(d) d |> group_by(f, g) |> mutate(g = 0L, y = x, s = cumsum(y), m = mean(y)))
  # a factor key reassigned on the GPU: to a string, to another factor, by `.by`
  df$f2 <- factor(c("u", "v", "u", "v", "v", "u"))
  expect_dplyr_both(
    df, function(d) d |> group_by(f) |> mutate(f = "z", y = x, s = cumsum(y), m = mean(y), r = row_number())
  )
  expect_dplyr_both(
    df, function(d) d |> group_by(f) |> mutate(f = f2, y = x, s = cumsum(y), r = row_number())
  )
  expect_dplyr_both(df, function(d) mutate(d, f = "z", y = x, s = cumsum(y), n = n(), .by = f))
})

test_dplyr_both(
  "cur_group_id() and a window after a reassignment (#267)",
  h267_df(),
  function(d) d |> group_by(g) |> mutate(g = 0L, y = x, id = dplyr::cur_group_id(), s = cumsum(y))
)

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
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(y = x, s = cumsum(y)))
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(g = 0L, y = x, s = cumsum(y)))
})
