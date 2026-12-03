# Acceptance tests for #16 (part 2 of 2): grouped summarise(), distinct(),
# n_distinct() and joins on sorted input take a faster route, and the result
# is still exactly dplyr's.
#
# The hooks gpu_sorted_min_rows() and gpu_sorted_hits() are described in
# test-parity-16-sorted-arrange-window.R. The routes:
#   summarise  group keys already ascending with NA last: a sort-based
#              groupby (cudf::sorted::YES) whose groups come out in dplyr's
#              order, instead of a hash groupby and a sort of its result.
#              That order is also first appearance, so summarise(.by = ) uses
#              it too.
#   distinct   the key rows already sorted (equal keys adjacent):
#              cudf::unique() keeps the first row of each run, which is
#              dplyr's first occurrence in input order. Not for string keys:
#              measured slower than the hash route there.
#   n_distinct ungrouped n_distinct() of a sorted column: cudf::unique_count().
# Joins: round 1 tried a sort-merge join when x's keys are sorted; it was
# measured slower than the hash join on realistic shapes (low match rates, two
# keys, string keys, a y larger than x) and dropped. The join tests below stay
# as result checks on sorted keys.
# dplyr references: group_by() orders groups by vec_order() of the keys, NA
# last (R/grouped-df.R, compute_groups()); `.by` keeps first appearance
# (vec_group_loc()); distinct() keeps the first occurrence in input order
# (vec_unique_loc()); n_distinct() is vec_unique_count() (NA and NaN are
# separate values); joins keep x's row order, y's matches in y order.
# Double keys need care: dplyr groups NaN apart from NA but -0 with 0, while
# arrange() ties NaN with NA, so "sorted" double keys can interleave NaN and
# NA rows. Those cases are checked for results here, whichever route runs.

# The test process does not attach dplyr: bind the window helpers the
# pipelines use (`lag` would otherwise be stats::lag()).
for (.p16f in c("lag", "lead", "first", "last", "nth", "min_rank", "dense_rank")) {
  assign(.p16f, getExportedValue("dplyr", .p16f))
}
rm(.p16f)

p16_sorted_on <- function(env = parent.frame()) {
  old <- gpu_sorted_min_rows(0L)
  withr::defer(gpu_sorted_min_rows(old), envir = env)
  invisible(old)
}

p16_hits <- function(site, code) {
  before <- gpu_sorted_hits()[[site]]
  force(code)
  gpu_sorted_hits()[[site]] - before
}

p16_both <- function(df, pipeline, site, ...) {
  c(
    eager = p16_hits(site, expect_same_as_dplyr(df, pipeline, ...)),
    lazy = p16_hits(site, expect_same_as_dplyr_lazy(df, pipeline, ...))
  )
}

p16_sorted_df <- function(n = 40L) {
  set.seed(16)
  data.frame(
    k = rep(1:8, each = n / 8L),
    v = round(runif(n) * 100, 2),
    w = sample.int(1000L, n),
    s = sprintf("s%03d", sample.int(999L, n)),
    stringsAsFactors = FALSE
  )
}

# ---------------------------------------------------------------------------
# grouped summarise()
# ---------------------------------------------------------------------------

test_that("summarise() by keys already in order takes the sorted route", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- p16_sorted_df()
  pipe <- function(d) {
    d |>
      group_by(k) |>
      summarise(
        sv = sum(v), mv = mean(v), lo = min(v), hi = max(v), n = n(),
        nd = n_distinct(w), md = median(v), sdv = sd(v),
        f = first(s), l = last(s), second = nth(v, 2), big = any(v > 90)
      )
  }
  expect_true(all(p16_both(df, pipe, "summarise") >= 1))
})

test_that("summarise() by keys out of order is still right", {
  skip_if_no_gpu()
  p16_sorted_on()
  set.seed(162)
  df <- p16_sorted_df()[sample.int(40L), ]
  pipe <- function(d) summarise(group_by(d, k), sv = sum(v), n = n(), f = first(s))
  expect_true(all(p16_both(df, pipe, "summarise") == 0))
  # descending keys are not ascending
  desc_df <- p16_sorted_df()[40:1, ]
  expect_true(all(p16_both(desc_df, pipe, "summarise") == 0))
})

test_that("summarise() with NA group keys last takes the sorted route", {
  skip_if_no_gpu()
  p16_sorted_on()
  ints <- data.frame(k = c(1L, 1L, 2L, 5L, NA, NA), x = c(1, NA, 3, 4, 5, 6))
  pipe <- function(d) summarise(group_by(d, k), s = sum(x), s2 = sum(x, na.rm = TRUE), n = n())
  expect_true(all(p16_both(ints, pipe, "summarise") >= 1))
  strs <- data.frame(k = c("a", "a", "b", NA), x = 1:4)
  pipe2 <- function(d) summarise(group_by(d, k), s = sum(x), m = max(x))
  expect_true(all(p16_both(strs, pipe2, "summarise") >= 1))
  # NA first is out of order
  expect_true(all(p16_both(strs[c(4, 1:3), ], pipe2, "summarise") == 0))
})

test_that("summarise() by several keys in order", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- dplyr::arrange(p16_sorted_df(), k, s)
  df$h <- df$w %% 3L
  df <- dplyr::arrange(df, k, h)
  pipe <- function(d) summarise(group_by(d, k, h), s = sum(v), n = n(), .groups = "drop")
  expect_true(all(p16_both(df, pipe, "summarise") >= 1))
  # sorted by (k, h) is not sorted by (h, k)
  pipe2 <- function(d) summarise(group_by(d, h, k), s = sum(v), n = n(), .groups = "drop")
  expect_true(all(p16_both(df, pipe2, "summarise") == 0))
})

test_that("summarise() group keys of every non-double type", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(
    d = as.Date("2024-01-01") + c(0L, 0L, 3L, 9L, NA),
    s = c("B", "Z", "a", "a", NA),
    l = c(FALSE, FALSE, TRUE, TRUE, NA),
    f = factor(c("z", "z", "m", "a", NA), levels = c("z", "m", "a")),
    x = c(1.5, 2.5, 3.5, 4.5, 5.5),
    stringsAsFactors = FALSE
  )
  for (key in c("d", "s", "l", "f")) {
    pipe <- function(d) summarise(group_by(d, !!rlang::sym(key)), sx = sum(x), n = n())
    expect_true(all(p16_both(df, pipe, "summarise") >= 1), info = key)
  }
})

test_that("summarise() and distinct() by sorted integer64 and POSIXct keys", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  p16_sorted_on()
  df <- data.frame(x = c(1.5, 2.5, 3.5, 4.5, 5.5, 6.5))
  df$i64 <- bit64::as.integer64(c("-9007199254740993", "-1", "-1", "3", "9007199254740993", NA))
  df$t <- as.POSIXct("2024-01-01 00:00:00", tz = "UTC") + c(-1, 0, 0, 0.5, 3600, NA)
  for (key in c("i64", "t")) {
    pipe <- function(d) summarise(group_by(d, !!rlang::sym(key)), sx = sum(x), n = n())
    expect_true(all(p16_both(df, pipe, "summarise") >= 1), info = key)
    pipe_d <- function(d) distinct(d, !!rlang::sym(key), .keep_all = TRUE)
    expect_true(all(p16_both(df, pipe_d, "distinct") >= 1), info = key)
    pipe_n <- function(d) summarise(d, a = n_distinct(!!rlang::sym(key)), b = n_distinct(!!rlang::sym(key), na.rm = TRUE))
    expect_true(all(p16_both(df, pipe_n, "n_distinct") >= 1), info = key)
  }
})

test_that("summarise(), distinct() and n_distinct() on an all-NA key", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(
    i = rep(NA_integer_, 5), s = rep(NA_character_, 5),
    d = rep(as.Date(NA), 5), l = rep(NA, 5), x = 1:5
  )
  for (key in c("i", "s", "d", "l")) {
    k <- rlang::sym(key)
    expect_same_as_dplyr(df, function(d) summarise(group_by(d, !!k), sx = sum(x), n = n()), info = key)
    expect_same_as_dplyr_lazy(df, function(d) summarise(d, sx = sum(x), .by = dplyr::all_of(key)), info = key)
    expect_same_as_dplyr(df, function(d) distinct(d, !!k, .keep_all = TRUE), info = key)
    expect_same_as_dplyr_lazy(df, function(d) distinct(d, !!k), info = key)
    pipe_n <- function(d) summarise(d, a = n_distinct(!!k), b = n_distinct(!!k, na.rm = TRUE), n = n())
    expect_same_as_dplyr(df, pipe_n, info = key)
    expect_same_as_dplyr_lazy(df, pipe_n, info = key)
  }
})

test_that("summarise(.by = ) on sorted keys: first appearance is key order", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- p16_sorted_df()
  pipe <- function(d) summarise(d, sv = sum(v), n = n(), .by = k)
  expect_true(all(p16_both(df, pipe, "summarise") >= 1))
  # keys descending: first appearance is not key order, and must be kept
  pipe2 <- function(d) summarise(d, sv = sum(v), n = n(), .by = c(k, s))
  expect_same_as_dplyr(df[40:1, ], pipe2)
  expect_same_as_dplyr_lazy(df[40:1, ], pipe2)
  expect_same_as_dplyr(df[40:1, ], pipe)
  expect_same_as_dplyr_lazy(df[40:1, ], pipe)
})

test_that("count() and tally() on sorted keys", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- p16_sorted_df()
  expect_true(all(p16_both(df, function(d) count(d, k), "summarise") >= 1))
  expect_same_as_dplyr(df, function(d) count(d, k, wt = w, sort = TRUE))
  expect_same_as_dplyr_lazy(df, function(d) count(d, k, wt = w, sort = TRUE))
  expect_same_as_dplyr(df, function(d) tally(group_by(d, k)))
  expect_same_as_dplyr_lazy(df, function(d) tally(group_by(d, k)))
})

test_that("summarise() by sorted double keys with NaN, NA and -0", {
  skip_if_no_gpu()
  p16_sorted_on()
  # arrange() order: NaN and NA tie (interleaved); -0 and 0 tie
  df <- data.frame(k = c(-0, 0, -0, 1, 1, NA, NaN, NA, NaN), x = 1:9)
  pipe <- function(d) summarise(group_by(d, k), s = sum(x), n = n())
  expect_same_as_dplyr(df, pipe)
  expect_same_as_dplyr_lazy(df, pipe)
  pipe2 <- function(d) summarise(d, s = sum(x), n = n(), .by = k)
  expect_same_as_dplyr(df, pipe2)
  expect_same_as_dplyr_lazy(df, pipe2)
  # cudf order (NaN, then NA) as well
  df2 <- data.frame(k = c(1, 2, 2, NaN, NaN, NA, NA), x = 1:7)
  expect_same_as_dplyr(df2, pipe)
  expect_same_as_dplyr_lazy(df2, pipe)
})

test_that("min()/max() of an all-NA group on sorted keys warns and gives Inf", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(k = c(1L, 1L, 2L, 2L, 3L), x = c(1, 2, NA, NA, 5))
  pipe <- function(d) summarise(group_by(d, k), lo = min(x, na.rm = TRUE), hi = max(x, na.rm = TRUE))
  want <- suppressWarnings(pipe(tibble::as_tibble(df)))
  for (lazy in c(FALSE, TRUE)) {
    expect_warning(
      got <- collect(pipe(tbl_gpu(df, lazy = lazy))),
      "no non-missing arguments"
    )
    expect_equal(tibble::as_tibble(got), want, info = paste("lazy:", lazy))
  }
})

test_that("summarise() on 0 rows, one group and .drop = FALSE", {
  skip_if_no_gpu()
  p16_sorted_on()
  df0 <- data.frame(k = integer(), x = double())
  pipe <- function(d) summarise(group_by(d, k), s = sum(x), n = n())
  expect_same_as_dplyr(df0, pipe)
  expect_same_as_dplyr_lazy(df0, pipe)
  one <- data.frame(k = rep(3L, 5), x = c(1, 2, 3, NA, 5))
  expect_same_as_dplyr(one, pipe)
  expect_same_as_dplyr_lazy(one, pipe)
  f <- data.frame(
    k = factor(c("a", "a", "c", "c"), levels = c("a", "b", "c")),
    x = c(1, 2, 3, 4)
  )
  pipe_drop <- function(d) summarise(group_by(d, k, .drop = FALSE), s = sum(x), n = n())
  expect_same_as_dplyr(f, pipe_drop)
  expect_same_as_dplyr_lazy(f, pipe_drop)
})

# ---------------------------------------------------------------------------
# distinct()
# ---------------------------------------------------------------------------

test_that("distinct() of sorted keys keeps dplyr's first rows", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- p16_sorted_df()
  expect_true(all(p16_both(df, function(d) distinct(d, k), "distinct") >= 1))
  expect_true(all(p16_both(df, function(d) distinct(d, k, .keep_all = TRUE), "distinct") >= 1))
})

test_that("distinct() of a prefix of the sort order", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(
    a = c(1L, 1L, 1L, 2L, 2L, 3L),
    b = c(1L, 1L, 2L, 1L, 2L, 2L),
    x = 1:6
  )
  expect_true(all(p16_both(df, function(d) distinct(d, a, b), "distinct") >= 1))
  expect_true(all(p16_both(df, function(d) distinct(d, a, .keep_all = TRUE), "distinct") >= 1))
  expect_true(all(p16_both(df, function(d) distinct(d, a, b, .keep_all = TRUE), "distinct") >= 1))
})

test_that("distinct() of a key the rows are not sorted by is still right", {
  skip_if_no_gpu()
  p16_sorted_on()
  # sorted by (a, b): equal b values are not adjacent
  df <- data.frame(a = c(1L, 1L, 2L, 2L, 3L), b = c(1L, 2L, 1L, 2L, 1L), x = 1:5)
  expect_true(all(p16_both(df, function(d) distinct(d, b), "distinct") == 0))
  expect_true(all(p16_both(df, function(d) distinct(d, b, .keep_all = TRUE), "distinct") == 0))
  expect_same_as_dplyr(df, function(d) distinct(d, b, a))
  expect_same_as_dplyr_lazy(df, function(d) distinct(d, b, a))
})

test_that("distinct() with NA keys last keeps one NA row", {
  skip_if_no_gpu()
  p16_sorted_on()
  ints <- data.frame(k = c(1L, 1L, 4L, NA, NA), x = 1:5)
  expect_true(all(p16_both(ints, function(d) distinct(d, k, .keep_all = TRUE), "distinct") >= 1))
  # string keys keep the hash route (measured slower sorted), still right
  strs <- data.frame(k = c("A", "a", "a", NA, NA), x = 1:5)
  expect_same_as_dplyr(strs, function(d) distinct(d, k, .keep_all = TRUE))
  expect_same_as_dplyr_lazy(strs, function(d) distinct(d, k, .keep_all = TRUE))
  # NA in the middle: not sorted, still right
  mid <- data.frame(k = c(1L, NA, 1L, NA, 2L), x = 1:5)
  expect_true(all(p16_both(mid, function(d) distinct(d, k, .keep_all = TRUE), "distinct") == 0))
})

test_that("distinct() of sorted double keys with NaN, NA and -0", {
  skip_if_no_gpu()
  p16_sorted_on()
  # arrange() order, NaN and NA interleaved: dplyr keeps one NA and one NaN
  df <- data.frame(k = c(1, 2, 2, NA, NaN, NA, NaN), x = 1:7)
  expect_same_as_dplyr(df, function(d) distinct(d, k))
  expect_same_as_dplyr_lazy(df, function(d) distinct(d, k, .keep_all = TRUE))
  z <- data.frame(k = c(-1, -0, 0, -0, 1), x = 1:5)
  expect_same_as_dplyr(z, function(d) distinct(d, k, .keep_all = TRUE))
  expect_same_as_dplyr_lazy(z, function(d) distinct(d, k, .keep_all = TRUE))
})

test_that("grouped distinct() and distinct() of every column", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(
    g = c(1L, 1L, 1L, 2L, 2L, 2L),
    k = c(1L, 1L, 2L, 1L, 2L, 2L),
    x = c(1L, 1L, 2L, 3L, 4L, 4L)
  )
  expect_true(all(p16_both(df, function(d) distinct(group_by(d, g), k), "distinct") >= 1))
  expect_true(all(p16_both(df, function(d) distinct(d), "distinct") >= 1))
  # with a string column among the keys: still right
  df$ks <- c("a", "a", "b", "a", "b", "b")
  expect_same_as_dplyr(df, function(d) distinct(group_by(d, g), ks))
  expect_same_as_dplyr_lazy(df, function(d) distinct(d))
  df0 <- df[0, ]
  expect_same_as_dplyr(df0, function(d) distinct(d, k))
  expect_same_as_dplyr_lazy(df0, function(d) distinct(d))
})

# ---------------------------------------------------------------------------
# n_distinct() (ungrouped)
# ---------------------------------------------------------------------------

test_that("n_distinct() of a sorted column takes the sorted route", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(x = c(1L, 1L, 2L, 7L, 7L, 9L, NA, NA), s = c("a", "a", "b", "b", "c", "d", "d", NA))
  pipe <- function(d) summarise(d, a = n_distinct(x), b = n_distinct(x, na.rm = TRUE))
  expect_true(all(p16_both(df, pipe, "n_distinct") >= 1))
  pipe2 <- function(d) summarise(d, a = n_distinct(s), b = n_distinct(s, na.rm = TRUE), n = n())
  expect_true(all(p16_both(df, pipe2, "n_distinct") >= 1))
})

test_that("n_distinct() of an unsorted column is still right", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(x = c(7L, 1L, NA, 2L, 7L, 1L, NA, 9L), y = 1:8)
  pipe <- function(d) summarise(d, a = n_distinct(x), b = n_distinct(x, na.rm = TRUE), s = sum(y))
  expect_true(all(p16_both(df, pipe, "n_distinct") == 0))
})

test_that("n_distinct() of sorted doubles with NaN, NA and -0", {
  skip_if_no_gpu()
  p16_sorted_on()
  df <- data.frame(x = c(-0, 0, 1, 1, NA, NaN, NA, NaN))
  pipe <- function(d) summarise(d, a = n_distinct(x), b = n_distinct(x, na.rm = TRUE))
  expect_same_as_dplyr(df, pipe)
  expect_same_as_dplyr_lazy(df, pipe)
})

test_that("n_distinct() on 0 rows and grouped n_distinct() on sorted keys", {
  skip_if_no_gpu()
  p16_sorted_on()
  df0 <- data.frame(x = integer())
  expect_same_as_dplyr(df0, function(d) summarise(d, a = n_distinct(x)))
  expect_same_as_dplyr_lazy(df0, function(d) summarise(d, a = n_distinct(x)))
  df <- p16_sorted_df()
  pipe <- function(d) summarise(group_by(d, k), a = n_distinct(w %% 5L), b = n_distinct(s))
  expect_same_as_dplyr(df, pipe)
  expect_same_as_dplyr_lazy(df, pipe)
})

# ---------------------------------------------------------------------------
# joins
# ---------------------------------------------------------------------------

p16_join_x <- function() {
  data.frame(k = c(1L, 1L, 2L, 3L, 3L, 3L, 5L, 8L), x = 1:8)
}
p16_join_y <- function() {
  data.frame(k = c(3L, 1L, 9L, 2L, 5L), y = c("c", "a", "z", "b", "e"))
}

test_that("inner_join() and left_join() with sorted x keys", {
  skip_if_no_gpu()
  p16_sorted_on()
  x <- p16_join_x()
  y <- p16_join_y()
  for (lazy in c(FALSE, TRUE)) {
    yt <- tbl_gpu(y, lazy = lazy)
    inner <- function(d) inner_join(d, if (inherits(d, "tbl_gpu")) yt else y, by = "k")
    left <- function(d) left_join(d, if (inherits(d, "tbl_gpu")) yt else y, by = "k")
    run <- if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr
    run(x, inner)
    run(x, left)
  }
})

test_that("sorted x joined to y with repeated keys keeps dplyr's row order", {
  skip_if_no_gpu()
  p16_sorted_on()
  x <- p16_join_x()
  y <- data.frame(k = c(3L, 1L, 3L, 2L, 1L, 3L), y = 1:6)
  for (lazy in c(FALSE, TRUE)) {
    yt <- tbl_gpu(y, lazy = lazy)
    run <- if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr
    pick <- function(d) if (inherits(d, "tbl_gpu")) yt else y
    run(x, function(d) inner_join(d, pick(d), by = "k", relationship = "many-to-many"))
    run(x, function(d) left_join(d, pick(d), by = "k", relationship = "many-to-many"))
    run(x, function(d) left_join(d, pick(d), by = "k", multiple = "first"))
    run(x, function(d) left_join(d, pick(d), by = "k", multiple = "last"))
    run(x, function(d) inner_join(d, pick(d), by = "k", multiple = "any") |> select(k, x))
  }
})

test_that("sorted string and two-column join keys", {
  skip_if_no_gpu()
  p16_sorted_on()
  x <- data.frame(a = c("A", "a", "a", "b", "b"), b = c(1L, 1L, 2L, 1L, 1L), x = 1:5)
  y <- data.frame(a = c("b", "a", "A", "a"), b = c(1L, 2L, 1L, 1L), y = c(10, 20, 30, 40))
  for (lazy in c(FALSE, TRUE)) {
    yt <- tbl_gpu(y, lazy = lazy)
    run <- if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr
    pick <- function(d) if (inherits(d, "tbl_gpu")) yt else y
    run(x, function(d) inner_join(d, pick(d), by = "a", relationship = "many-to-many"))
    run(x, function(d) left_join(d, pick(d), by = c("a", "b")))
  }
})

test_that("sorted join keys with NA: na_matches = 'na' and 'never'", {
  skip_if_no_gpu()
  p16_sorted_on()
  x <- data.frame(k = c(1L, 2L, 2L, NA, NA), x = 1:5)
  y <- data.frame(k = c(NA, 2L, 1L), y = c("na", "two", "one"))
  for (lazy in c(FALSE, TRUE)) {
    yt <- tbl_gpu(y, lazy = lazy)
    run <- if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr
    pick <- function(d) if (inherits(d, "tbl_gpu")) yt else y
    run(x, function(d) inner_join(d, pick(d), by = "k"))
    run(x, function(d) left_join(d, pick(d), by = "k"))
    run(x, function(d) inner_join(d, pick(d), by = "k", na_matches = "never"))
    run(x, function(d) left_join(d, pick(d), by = "k", na_matches = "never"))
  }
})

test_that("other joins and unsorted x on the same data stay right", {
  skip_if_no_gpu()
  p16_sorted_on()
  x <- p16_join_x()
  y <- p16_join_y()
  xu <- x[c(5, 1, 8, 3, 2, 7, 4, 6), ]
  for (lazy in c(FALSE, TRUE)) {
    yt <- tbl_gpu(y, lazy = lazy)
    run <- if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr
    pick <- function(d) if (inherits(d, "tbl_gpu")) yt else y
    run(xu, function(d) inner_join(d, pick(d), by = "k"))
    run(xu, function(d) left_join(d, pick(d), by = "k"))
    run(x, function(d) right_join(d, pick(d), by = "k"))
    run(x, function(d) full_join(d, pick(d), by = "k"))
    run(x, function(d) semi_join(d, pick(d), by = "k"))
    run(x, function(d) anti_join(d, pick(d), by = "k"))
  }
})

test_that("sorted double join keys and empty inputs", {
  skip_if_no_gpu()
  p16_sorted_on()
  x <- data.frame(k = c(-0, 0, 1.5, 1.5, NA, NaN), x = 1:6)
  y <- data.frame(k = c(NaN, 0, 1.5, NA), y = 1:4)
  for (lazy in c(FALSE, TRUE)) {
    yt <- tbl_gpu(y, lazy = lazy)
    y0 <- tbl_gpu(y[0, ], lazy = lazy)
    run <- if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr
    pick <- function(d) if (inherits(d, "tbl_gpu")) yt else y
    pick0 <- function(d) if (inherits(d, "tbl_gpu")) y0 else y[0, ]
    run(x, function(d) inner_join(d, pick(d), by = "k"))
    run(x, function(d) left_join(d, pick(d), by = "k"))
    run(x, function(d) left_join(d, pick0(d), by = "k"))
    run(x[0, ], function(d) inner_join(d, pick(d), by = "k"))
  }
})

test_that("arrange() then join then summarise, eager and lazy", {
  skip_if_no_gpu()
  p16_sorted_on()
  set.seed(163)
  x <- data.frame(k = sample.int(20L, 200L, TRUE), v = runif(200L))
  y <- data.frame(k = 1:20, lab = sprintf("L%02d", 20:1))
  for (lazy in c(FALSE, TRUE)) {
    yt <- tbl_gpu(y, lazy = lazy)
    run <- if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr
    pick <- function(d) if (inherits(d, "tbl_gpu")) yt else y
    run(x, function(d) {
      d |>
        arrange(k) |>
        inner_join(pick(d), by = "k") |>
        group_by(k, lab) |>
        summarise(s = sum(v), n = n(), .groups = "drop") |>
        distinct(lab, .keep_all = TRUE)
    })
  }
})
