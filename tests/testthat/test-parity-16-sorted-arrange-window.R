# arrange() and grouped windows on sorted input (#16): cuplyr checks on the device
# whether the rows an operation would sort are in that order already, and skips
# the sort if so; tables below a per-route row threshold skip the check. The
# result is dplyr's either way: arrange() is stable with NA (and NaN, tied with
# NA) last in both directions, and a grouped window sees a group's rows in their
# original order.
#
# Hooks: gpu_sorted_min_rows(n) sets the thresholds (NA reads them, one number sets
# every route, a named vector sets those) and returns the old ones;
# gpu_sorted_hits() counts how often each fast path ran in this process.

use_dplyr("lag", "lead", "first", "last", "nth", "min_rank", "dense_rank")

# --- The hooks -------------------------------------------------------------------

test_that("gpu_sorted_hits() names every fast path", {
  skip_if_no_gpu()
  h <- gpu_sorted_hits()
  expect_setequal(names(h), c("arrange", "window", "summarise", "distinct", "n_distinct", "collect_text",
                             "text_rank"))
  expect_true(all(h >= 0))
})

test_that("gpu_sorted_min_rows() reads, sets and restores the thresholds", {
  skip_if_no_gpu()
  old <- gpu_sorted_min_rows(NA_integer_)
  withr::defer(gpu_sorted_min_rows(old))
  expect_true(all(c("arrange", "window", "summarise", "distinct", "n_distinct") %in% names(old)))
  # the defaults keep small tables off the check (F110's per-call cost)
  expect_true(all(old > 1000))
  # one number sets every route; the old values come back
  expect_equal(gpu_sorted_min_rows(5L), old)
  now <- gpu_sorted_min_rows(NA_integer_)
  expect_equal(names(now), names(old))
  expect_true(all(now == 5L))
  g <- tbl_gpu(data.frame(x = 1:10), lazy = FALSE)
  expect_equal(p16_hits("arrange", collect(arrange(g, x))), 1)
  gpu_sorted_min_rows(11L)
  expect_equal(p16_hits("arrange", collect(arrange(g, x))), 0)
  # a named vector sets only those routes
  gpu_sorted_min_rows(c(arrange = 5L))
  now <- gpu_sorted_min_rows(NA_integer_)
  expect_equal(now[["arrange"]], 5L)
  expect_equal(now[["summarise"]], 11L)
  expect_equal(p16_hits("arrange", collect(arrange(g, x))), 1)
  expect_equal(p16_hits("summarise", collect(count(g, x))), 0)
  # passing the old vector back restores every value
  gpu_sorted_min_rows(old)
  expect_equal(gpu_sorted_min_rows(NA_integer_), old)
})

test_that("a table below the default thresholds never runs the check", {
  skip_if_no_gpu()
  old <- gpu_sorted_min_rows(NA_integer_)
  g <- tbl_gpu(data.frame(x = 1:10, y = 10:1), lazy = FALSE)
  expect_equal(p16_hits("arrange", collect(arrange(g, x))), 0)
  expect_equal(p16_hits("summarise", collect(summarise(group_by(g, x), s = sum(y)))), 0)
  expect_equal(p16_hits("distinct", collect(distinct(g, x))), 0)
  expect_equal(p16_hits("n_distinct", collect(summarise(g, d = n_distinct(x)))), 0)
  expect_equal(p16_hits("window", collect(mutate(group_by(g, x), c = cumsum(y)))), 0)
  expect_equal(gpu_sorted_min_rows(NA_integer_), old)
})

test_that("at the default thresholds a large sorted table takes the grouped routes", {
  skip_if_no_gpu()
  # 3e5 rows, sorted by k (NA last), duplicated keys; a few MB on the device
  n <- 3e5L
  set.seed(1616)
  k <- sort(sample.int(5000L, n, TRUE))
  k[(n - 99L):n] <- NA_integer_
  df <- data.frame(k = k, v = round(runif(n), 3), s = sprintf("k%05d", k))
  for (lazy in c(FALSE, TRUE)) {
    run <- if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr
    expect_gte(p16_hits("summarise", run(df, function(d) {
      summarise(group_by(d, k), sv = sum(v), n = n(), .groups = "drop")
    })), 1)
    expect_gte(p16_hits("window", run(df, function(d) {
      mutate(group_by(d, k), cs = cumsum(v), r = row_number()) |> ungroup() |> filter(r <= 2L)
    })), 1)
    expect_gte(p16_hits("n_distinct", run(df, function(d) {
      summarise(d, a = n_distinct(k), b = n_distinct(s), c = n_distinct(k, na.rm = TRUE))
    })), 1)
    # whichever route the thresholds pick for these, the result is dplyr's
    run(df, function(d) arrange(d, k, s))
    run(df, function(d) distinct(d, k, .keep_all = TRUE))
    run(df[sample.int(n), ], function(d) arrange(d, k))
    run(df[sample.int(n), ], function(d) summarise(group_by(d, k), sv = sum(v)))
  }
})

# --- arrange() -------------------------------------------------------------------

test_that("arrange() on rows already in order skips the sort", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- p16_sorted_df()
  h <- p16_both(df, function(d) arrange(d, k), "arrange")
  expect_true(all(h == 1), info = paste(h, collapse = " "))
})

test_that("arrange() on rows out of order sorts them", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- p16_sorted_df()
  df <- df[c(2:nrow(df), 1L), ]
  h <- p16_both(df, function(d) arrange(d, k), "arrange")
  expect_true(all(h == 0), info = paste(h, collapse = " "))
  # only the last pair out of order
  df2 <- p16_sorted_df()
  df2[nrow(df2), "k"] <- 0L
  h <- p16_both(df2, function(d) arrange(d, k), "arrange")
  expect_true(all(h == 0), info = paste(h, collapse = " "))
})

test_that("arrange() by a prefix of the order the rows are in is a no-op", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- dplyr::arrange(p16_sorted_df(), k, w)
  expect_true(all(p16_both(df, function(d) arrange(d, k), "arrange") == 1))
  expect_true(all(p16_both(df, function(d) arrange(d, k, w), "arrange") == 1))
  # a key the rows are not sorted by is sorted, ties kept in input order
  expect_true(all(p16_both(df, function(d) arrange(d, w), "arrange") == 0))
  expect_true(all(p16_both(df, function(d) arrange(d, w, k), "arrange") == 0))
})

test_that("arrange(desc()) on rows already in descending order skips the sort", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(x = c(9, 7, 7, 3, 1, NA, NA), i = 1:7)
  expect_true(all(p16_both(df, function(d) arrange(d, desc(x)), "arrange") == 1))
  # ascending order is not descending order
  expect_true(all(p16_both(df[7:1, ], function(d) arrange(d, desc(x)), "arrange") == 0))
  expect_true(all(p16_both(df, function(d) arrange(d, desc(x), i), "arrange") == 1))
  expect_true(all(p16_both(df, function(d) arrange(d, desc(x), desc(i)), "arrange") == 0))
})

test_that("arrange() places NA last: NA first is out of order", {
  skip_if_no_gpu()
  p16_sorted_on()
  last <- data.frame(x = c(1L, 2L, 2L, 5L, NA, NA), i = 1:6)
  expect_true(all(p16_both(last, function(d) arrange(d, x), "arrange") == 1))
  first <- data.frame(x = c(NA, 1L, 2L, 2L, 5L, NA), i = 1:6)
  expect_true(all(p16_both(first, function(d) arrange(d, x), "arrange") == 0))
  # a string key
  s <- data.frame(x = c("a", "b", NA, "c"), i = 1:4)
  expect_true(all(p16_both(s, function(d) arrange(d, x), "arrange") == 0))
  expect_true(all(p16_both(s[c(1, 2, 4, 3), ], function(d) arrange(d, x), "arrange") == 1))
})

test_that("arrange() of a double key: NaN ties NA, -0 ties 0", {
  skip_if_no_gpu()
  p16_sorted_on()
  # dplyr: NA and NaN tie (both last, input order kept), so this is in order
  df <- data.frame(x = c(-Inf, -1, 2, Inf, NA, NaN, NA, NaN), i = 1:8)
  expect_true(all(p16_both(df, function(d) arrange(d, x), "arrange") == 1))
  expect_true(all(p16_both(df, function(d) arrange(d, desc(x)), "arrange") == 0))
  desc_df <- data.frame(x = c(Inf, 2, -1, NaN, NA, NaN), i = 1:6)
  expect_true(all(p16_both(desc_df, function(d) arrange(d, desc(x)), "arrange") == 1))
  # NaN before a number is out of order
  bad <- data.frame(x = c(1, NaN, 2, NA), i = 1:4)
  expect_true(all(p16_both(bad, function(d) arrange(d, x), "arrange") == 0))
  # -0 and 0 tie: rows keep their order and their sign
  z <- data.frame(x = c(-1, 0, -0, 0, -0, 1), i = 1:6)
  res <- p16_both(z, function(d) arrange(d, x), "arrange")
  expect_true(all(res == 1))
  got <- collect(arrange(tbl_gpu(z, lazy = FALSE), x))
  expect_identical(1 / got$x, 1 / z$x)
})

test_that("arrange() keys of every sortable type", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(
    d = as.Date("2024-01-01") + c(0L, 0L, 3L, 9L, NA),
    t = as.POSIXct("2024-01-01 00:00:00", tz = "UTC") + c(0, 1, 1, 60, NA),
    # bytewise ("C") order: upper case before lower case
    s = c("B", "Z", "a", "b", NA),
    l = c(FALSE, FALSE, TRUE, TRUE, NA),
    # factor order is level order, not alphabetical
    f = factor(c("z", "z", "m", "a", NA), levels = c("z", "m", "a")),
    i = 1:5,
    stringsAsFactors = FALSE
  )
  for (key in c("d", "t", "s", "l", "f")) {
    pipe <- function(d) arrange(d, !!rlang::sym(key))
    expect_true(all(p16_both(df, pipe, "arrange") == 1), info = key)
  }
  # a factor in alphabetical order is not in level order
  f2 <- data.frame(f = factor(c("a", "m", "z"), levels = c("z", "m", "a")), i = 1:3)
  expect_true(all(p16_both(f2, function(d) arrange(d, f), "arrange") == 0))
})

test_that("grouped arrange(.by_group = TRUE) skips the sort when groups and keys are in order", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- dplyr::arrange(p16_sorted_df(), k, w)
  pipe <- function(d) arrange(group_by(d, k), w, .by_group = TRUE)
  expect_true(all(p16_both(df, pipe, "arrange") == 1))
  # .by_group = FALSE sorts by w alone
  pipe2 <- function(d) arrange(group_by(d, k), w)
  expect_true(all(p16_both(df, pipe2, "arrange") == 0))
})

test_that("arrange() and grouped windows on an all-NA key", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(k = rep(NA_integer_, 6), s = rep(NA_character_, 6), v = c(3, 1, 2, 6, 5, 4))
  expect_true(all(p16_both(df, function(d) arrange(d, k), "arrange") == 1))
  expect_true(all(p16_both(df, function(d) arrange(d, desc(s), v), "arrange") == 0))
  expect_true(all(p16_both(df, function(d) mutate(group_by(d, k), cs = cumsum(v)), "window") >= 1))
  expect_dplyr_both(df, function(d) mutate(group_by(d, s), r = row_number(v), lg = lag(v)))
})

test_that("arrange() on 0 and 1 rows", {
  skip_if_no_gpu()
  p16_sorted_on()
  df0 <- data.frame(x = integer(), s = character())
  expect_same_as_dplyr(df0, function(d) arrange(d, x))
  expect_same_as_dplyr_lazy(df0, function(d) arrange(d, desc(s)))
  df1 <- data.frame(x = 1L, s = "a")
  expect_same_as_dplyr(df1, function(d) arrange(d, x))
  expect_same_as_dplyr_lazy(df1, function(d) arrange(d, x, s))
})

test_that("a skipped arrange() gives a table independent of its input", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- p16_sorted_df()
  g <- tbl_gpu(df, lazy = FALSE)
  a <- arrange(g, k)
  m <- mutate(a, k = k * 10L, v = -v)
  rm(a)
  gc()
  expect_equal(tibble::as_tibble(collect(g)), tibble::as_tibble(df))
  expect_equal(collect(m)$k, df$k * 10L)
  # and the other way round: the input is still readable after the result goes
  a2 <- arrange(tbl_gpu(df, lazy = FALSE), k, w)
  expect_equal(tibble::as_tibble(collect(filter(a2, k > 4L))),
               tibble::as_tibble(dplyr::filter(dplyr::arrange(df, k, w), k > 4L)))
})

test_that("arrange() then more verbs, eager and lazy", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- p16_sorted_df()
  expect_dplyr_both(df, function(d) {
    d |>
      arrange(k) |>
      mutate(z = v * 2) |>
      filter(w > 100L) |>
      arrange(k, desc(z)) |>
      select(k, z, s)
  })
})

# --- grouped window functions ----------------------------------------------------

test_that("grouped mutate() windows on rows sorted by the groups skip the sort", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- p16_sorted_df()
  pipe <- function(d) {
    d |>
      group_by(k) |>
      mutate(
        cs = cumsum(v),
        lg = lag(w),
        ld = lead(v, 2),
        rn = row_number(),
        m = mean(v),
        mx = max(w),
        nn = n(),
        fi = first(s)
      )
  }
  expect_true(all(p16_both(df, pipe, "window") >= 1))
})

test_that("grouped windows with NA group keys last skip the sort", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(
    g = c("a", "a", "b", "b", "b", NA, NA),
    x = c(5, 1, NA, 2, 3, 4, 6)
  )
  pipe <- function(d) mutate(group_by(d, g), cs = cumsum(x), r = row_number(), lg = lag(x))
  expect_true(all(p16_both(df, pipe, "window") >= 1))
  # NA first is out of order
  expect_true(all(p16_both(df[c(6, 1:5, 7), ], pipe, "window") == 0))
})

test_that("grouped windows on rows not sorted by the groups are still right", {
  skip_if_no_gpu()
  p16_sorted_on()
  set.seed(161)
  df <- p16_sorted_df()[sample.int(40L), ]
  pipe <- function(d) mutate(group_by(d, k), cs = cumsum(v), lg = lag(w), m = mean(v))
  expect_true(all(p16_both(df, pipe, "window") == 0))
})

test_that("a window with an order: the order column is part of the sort", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- dplyr::arrange(p16_sorted_df(), k, w)
  # rows sorted by (k, w): rank by w needs no sort
  pipe <- function(d) mutate(group_by(d, k), r = min_rank(w), rn = row_number(w))
  expect_true(all(p16_both(df, pipe, "window") >= 1))
  # rows sorted by k only: rank by v needs a sort, and gets it right
  pipe2 <- function(d) mutate(group_by(d, k), r = min_rank(v), d = dense_rank(desc(v)))
  expect_dplyr_both(df, pipe2)
})

test_that("grouped filter() with a window on sorted groups", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- p16_sorted_df()
  pipe <- function(d) filter(group_by(d, k), v == max(v) | row_number() == 1L)
  expect_true(all(p16_both(df, pipe, "window") >= 1))
  expect_dplyr_both(df, function(d) filter(d, w > mean(w), .by = k))
})

test_that("grouped windows on 0 rows and on one group", {
  skip_if_no_gpu()
  p16_sorted_on()
  df0 <- data.frame(k = integer(), v = double())
  expect_same_as_dplyr(df0, function(d) mutate(group_by(d, k), cs = cumsum(v)))
  expect_same_as_dplyr_lazy(df0, function(d) mutate(group_by(d, k), m = mean(v)))
  one <- data.frame(k = rep(1L, 6), v = c(3, 1, 2, NA, 5, 4))
  expect_dplyr_both(one, function(d) mutate(group_by(d, k), cs = cumsum(v), lg = lag(v)))
})
