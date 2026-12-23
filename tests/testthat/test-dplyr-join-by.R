# join_by() compared with dplyr 1.2.1: equi conditions, inequalities and
# ranges (native), closest(), and the shapes that go to the CPU fallback
# (join_by_natively_supported(), R/join.R).

mutating_joins <- list(dplyr::left_join, dplyr::inner_join, dplyr::full_join, dplyr::right_join)
filtering_joins <- list(dplyr::semi_join, dplyr::anti_join)

# expect_join_same() without a CPU fallback. dplyr's many-to-many warning is
# expected in some of the cases, so any warning would be too strict a check.
expect_native_join_same <- function(...) {
  withr::local_options(cuplyr.fallback = "error")
  expect_join_same(...)
}

# The join_by() object and its translation (no GPU data)

test_that("join_by() field shapes match this package's assumptions", {
  expect_shape <- function(jb, x = jb$x, y = jb$y, condition, filter) {
    expect_identical(jb$x, x)
    expect_identical(jb$y, y)
    expect_identical(jb$condition, condition)
    expect_identical(jb$filter, filter)
  }
  expect_shape(dplyr::join_by(a), "a", "a", "==", "none")
  expect_shape(dplyr::join_by(a == b, c >= d), c("a", "c"), c("b", "d"),
               c("==", ">="), c("none", "none"))
  expect_shape(dplyr::join_by(x$a == y$b), "a", "b", "==", "none")
  expect_shape(dplyr::join_by(between(a, lo, hi)), c("a", "a"), c("lo", "hi"),
               c(">=", "<="), c("none", "none"))
  expect_shape(dplyr::join_by(closest(a >= b)), "a", "b", ">=", "max")
  # one filter per condition, not one for the join
  expect_shape(dplyr::join_by(closest(a >= b), c == d), c("a", "c"), c("b", "d"),
               c(">=", "=="), c("max", "none"))
})

test_that("join_by_is_non_equi() classifies every shape correctly", {
  expect_false(join_by_is_non_equi(NULL))
  expect_false(join_by_is_non_equi("a"))
  expect_false(join_by_is_non_equi(c(a = "b")))
  expect_false(join_by_is_non_equi(dplyr::join_by(a)))
  expect_false(join_by_is_non_equi(dplyr::join_by(a == b, c == d)))
  expect_false(join_by_is_non_equi(dplyr::join_by(x$a == y$b)))

  expect_true(join_by_is_non_equi(dplyr::join_by(a >= b)))
  expect_true(join_by_is_non_equi(dplyr::join_by(between(a, lo, hi))))
  expect_true(join_by_is_non_equi(dplyr::join_by(closest(a >= b))))
  expect_true(join_by_is_non_equi(dplyr::join_by(closest(a >= b), c == d)))
})

test_that("parse_join_by() maps an equi join_by() object onto the 4-vector spec", {
  skip_if_no_binding()
  x <- tbl_gpu(data.frame(a = 1, c = 1))
  y <- tbl_gpu(data.frame(b = 1, d = 1))

  spec <- parse_join_by(dplyr::join_by(a == b, c == d), x, y)
  expect_identical(spec$left, c("a", "c"))
  expect_identical(spec$right, c("b", "d"))
  expect_identical(spec$op, c("==", "=="))
  expect_identical(spec$filter, c("none", "none"))

  spec_natural <- parse_join_by(dplyr::join_by(a), x, y)
  expect_identical(spec_natural$left, "a")
  expect_identical(spec_natural$right, "a")
})

# Equi conditions

num_x <- data.frame(a = c(1, 2, 3, 4), v = c(10, 20, 30, 40))
num_y <- data.frame(b = c(2, 3, 4, 5), w = c(200, 300, 400, 500))

test_that("join_by(a) (bare symbol, natural equi key) works for every join type", {
  skip_if_no_gpu()
  right_df <- data.frame(a = num_y$b, w = num_y$w)
  for (join_fn in c(mutating_joins, filtering_joins)) {
    expect_join_same(num_x, right_df, join_fn, by = dplyr::join_by(a), arrange_by = "a")
  }
})

test_that("join_by(a == b) (renamed equi key) works for every join type", {
  skip_if_no_gpu()
  for (join_fn in c(mutating_joins, filtering_joins)) {
    expect_join_same(num_x, num_y, join_fn, by = dplyr::join_by(a == b), arrange_by = "a")
    # the same result as with the string form
    by_string <- join_fn(tbl_gpu(num_x), tbl_gpu(num_y), by = c(a = "b"))
    by_join_by <- join_fn(tbl_gpu(num_x), tbl_gpu(num_y), by = dplyr::join_by(a == b))
    expect_equal(as.data.frame(collect(by_string)), as.data.frame(collect(by_join_by)))
  }
})

test_that("join_by(a == b, c == d) (multi-condition equi) works for every join type", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(1, 2, 3, 4), c = c(1, 1, 2, 2), v = c(10, 20, 30, 40))
  right_df <- data.frame(b = c(1, 2, 3, 4), d = c(1, 2, 1, 2), w = c(100, 200, 300, 400))
  for (join_fn in c(mutating_joins, filtering_joins)) {
    expect_join_same(left_df, right_df, join_fn, by = dplyr::join_by(a == b, c == d),
                     arrange_by = c("a", "c"))
  }
})

test_that("join_by(x$a == y$b) (explicit table-prefixed form) works", {
  skip_if_no_gpu()
  for (join_fn in list(dplyr::left_join, dplyr::inner_join)) {
    expect_join_same(num_x, num_y, join_fn, by = dplyr::join_by(x$a == y$b), arrange_by = "a")
  }
})

test_that("join_by() with keep = TRUE retains both key columns for every join type", {
  skip_if_no_gpu()
  right_df <- data.frame(a = c(2, 3, 4, 5), v = c(200, 300, 400, 500))
  for (join_fn in mutating_joins) {
    expect_join_same(num_x, right_df, join_fn, by = dplyr::join_by(a), keep = TRUE,
                     arrange_by = "v.x")
  }
})

# Inequalities and ranges are native. With na_matches = "na", an NA on both
# sides matches under "==", ">=" and "<=", never under ">" and "<".

chr_x <- data.frame(a = c(1, 6, 11), v = c("p", "q", "r"))
chr_y <- data.frame(b = c(0, 5, 10, 15), w = c("A", "B", "C", "D"))

test_that("join_by(a <op> b) is native (no fallback) for every inequality operator and join type", {
  skip_if_no_gpu()
  conditions <- list(
    ">=" = dplyr::join_by(a >= b), ">" = dplyr::join_by(a > b),
    "<=" = dplyr::join_by(a <= b), "<" = dplyr::join_by(a < b)
  )
  for (op in names(conditions)) {
    for (join_fn in mutating_joins) {
      expect_native_join_same(chr_x, chr_y, join_fn, by = conditions[[op]],
                              arrange_by = c("v", "w"), info = op)
    }
    for (join_fn in filtering_joins) {
      expect_native_join_same(chr_x, chr_y, join_fn, by = conditions[[op]], info = op)
    }
  }
})

test_that("join_by(between(...)/within(...)/overlaps(...)) is native for every join type", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(2, 12, 22, 40), v = c("p", "q", "r", "s"))
  right_df <- data.frame(id = c(1, 2, 3, 4), lo = c(0, 10, 20, 30),
                         hi = c(5, 15, 25, 35), w = c("A", "B", "C", "D"))
  for (join_fn in c(mutating_joins, filtering_joins)) {
    expect_native_join_same(left_df, right_df, join_fn,
                            by = dplyr::join_by(between(a, lo, hi)), arrange_by = "v")
  }

  # two range columns on the left against one range on the right
  left_df <- data.frame(lo = c(1, 11), hi = c(4, 14), v = c("p", "q"))
  right_df <- data.frame(lo2 = c(0, 10), hi2 = c(5, 15), w = c("A", "B"))
  expect_native_join_same(left_df, right_df, dplyr::inner_join,
                          by = dplyr::join_by(within(lo, hi, lo2, hi2)), arrange_by = "v")
  expect_native_join_same(left_df, right_df, dplyr::inner_join,
                          by = dplyr::join_by(overlaps(lo, hi, lo2, hi2)), arrange_by = "v")
})

test_that("join_by() mixing an equi condition with a non-equi one is native", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(1, 6, 11), c = c(1, 1, 2), v = c("p", "q", "r"))
  right_df <- data.frame(b = c(0, 5, 10, 15), d = c(1, 1, 2, 2), w = c("A", "B", "C", "D"))
  by <- dplyr::join_by(c == d, a >= b)
  for (join_fn in mutating_joins) {
    expect_native_join_same(left_df, right_df, join_fn, by = by, arrange_by = c("v", "w"))
  }
  for (join_fn in filtering_joins) {
    expect_native_join_same(left_df, right_df, join_fn, by = by)
  }
  # keep = NULL drops the equi pair's right key only; keep = TRUE keeps every key
  expect_native_join_same(left_df, right_df, dplyr::left_join, by = by, keep = TRUE,
                          arrange_by = c("v", "w"))
})

test_that("join_by() with multiple non-equi conditions (no equi at all) is native", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(1, 5, 9), c = c(2, 6, 10), v = c("p", "q", "r"))
  right_df <- data.frame(b = c(0, 4, 8), d = c(3, 7, 11), w = c("A", "B", "C"))
  for (join_fn in mutating_joins) {
    expect_native_join_same(left_df, right_df, join_fn, by = dplyr::join_by(a >= b, c <= d),
                            arrange_by = c("v", "w"))
  }
})

test_that("a self-join with a non-equi condition binds columns by side, not by name", {
  skip_if_no_gpu()
  df <- data.frame(a = c(1, 5, 9), b = c(9, 5, 1))
  for (join_fn in list(dplyr::inner_join, dplyr::left_join)) {
    expect_native_join_same(df, df, join_fn, by = dplyr::join_by(a >= b))
  }
})

test_that("join_by() non-equi with mismatched key types (INT32 vs FLOAT64) is native and correct", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(1L, 6L, 11L), v = c("p", "q", "r"))
  right_df <- data.frame(b = c(0.5, 5.5, 10.5, 15.5), w = c("A", "B", "C", "D"))
  for (join_fn in list(dplyr::left_join, dplyr::inner_join)) {
    expect_native_join_same(left_df, right_df, join_fn, by = dplyr::join_by(a >= b),
                            arrange_by = "v")
  }
})

test_that("join_by() non-equi produces a correct empty result", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(1, 2), v = c("p", "q"))
  right_df <- data.frame(b = c(100, 200), w = c("A", "B"))
  expected <- expect_join_same(left_df, right_df, dplyr::inner_join, by = dplyr::join_by(a >= b))
  expect_equal(dim(expected), c(0L, 4L))
  expect_join_same(left_df, right_df, dplyr::semi_join, by = dplyr::join_by(a >= b))
})

test_that("join_by() non-equi NA-key matching matches dplyr's na_matches= semantics", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(1, NA, 3), v = c("p", "q", "r"))
  right_df <- data.frame(b = c(1, NA, 2), w = c("A", "B", "C"))
  check <- function(join_fn, by, ...) {
    expect_join_same(left_df, right_df, join_fn, by = by, ..., arrange_by = "v")
  }
  check(dplyr::left_join, dplyr::join_by(a >= b))
  check(dplyr::inner_join, dplyr::join_by(a >= b))
  check(dplyr::left_join, dplyr::join_by(a <= b))
  check(dplyr::left_join, dplyr::join_by(a >= b), na_matches = "never")
  check(dplyr::left_join, dplyr::join_by(a > b))
  check(dplyr::inner_join, dplyr::join_by(a > b))
})

test_that("join_by() non-equi duplicate fan-out matches dplyr's row order", {
  skip_if_no_gpu()
  right_df <- data.frame(b = c(0, 0, 5, 5, 10), w = c("A1", "A2", "B1", "B2", "C"))
  for (join_fn in list(dplyr::left_join, dplyr::inner_join)) {
    expect_join_same(chr_x, right_df, join_fn, by = dplyr::join_by(a >= b),
                     arrange_by = c("v", "w"))
  }
})

test_that("multiple=/relationship=/unmatched= work on a native non-equi join_by()", {
  skip_if_no_gpu()
  right_df <- data.frame(b = c(0, 0, 5, 10, 15), w = c("A1", "A2", "B", "C", "D"))
  expect_join_same(chr_x, right_df, dplyr::left_join, by = dplyr::join_by(a >= b),
                   multiple = "first", arrange_by = "v")

  same_error <- function(x, y, join_fn, ...) {
    message_of <- function(x, y) {
      tryCatch(collect(join_fn(x, y, by = dplyr::join_by(a >= b), ...)),
               error = conditionMessage)
    }
    expected <- message_of(x, y)
    expect_type(expected, "character")
    expect_identical(message_of(tbl_gpu(x), tbl_gpu(y)), expected)
  }
  same_error(chr_x, right_df, dplyr::left_join, relationship = "one-to-many")
  same_error(data.frame(a = c(1, 2), v = c("p", "q")), data.frame(b = 100, w = "A"),
             dplyr::inner_join, unmatched = "error")
})

test_that("keep = FALSE with a non-equi join_by() errors with dplyr's exact text (native path)", {
  skip_if_no_gpu()
  # at the verb: nothing is collected
  message_of <- function(x, y) {
    tryCatch(dplyr::left_join(x, y, by = dplyr::join_by(a >= b), keep = FALSE),
             error = conditionMessage)
  }
  expected <- message_of(num_x, num_y)
  expect_type(expected, "character")
  expect_identical(message_of(tbl_gpu(num_x), tbl_gpu(num_y)), expected)
})

# Key columns of compatible but different types

test_that("non-equi keys of different types are cast as dplyr does", {
  skip_if_no_gpu()
  x <- data.frame(d = as.Date(c("2020-01-01", "2020-01-03")), a = 1:2)
  y <- data.frame(t = as.POSIXct("2020-01-02 00:00:00", tz = "UTC"), b = 10)
  expect_join_same(x, y, dplyr::inner_join, by = dplyr::join_by(d >= t))
  expect_join_same(x, y, dplyr::left_join, by = dplyr::join_by(d >= t))

  expect_join_same(data.frame(l = c(TRUE, FALSE)), data.frame(i = c(0L, 1L)),
                   dplyr::inner_join, by = dplyr::join_by(l <= i),
                   relationship = "many-to-many")
})

test_that("only one side needs a cast, and between() reuses a casted column", {
  skip_if_no_gpu()
  x <- data.frame(d = as.Date("2020-01-01") + 0:5, a = 1:6)
  y <- data.frame(lo = as.POSIXct("2020-01-02", tz = "UTC"),
                  hi = as.POSIXct("2020-01-04", tz = "UTC"), b = 1)
  for (join_fn in c(mutating_joins, filtering_joins)) {
    expect_join_same(x, y, join_fn, by = dplyr::join_by(between(d, lo, hi)))
  }
  # two non-equi pairs, one casted (Date vs POSIXct) and one numeric
  x <- data.frame(d = as.Date("2020-01-01") + 0:5, n = 1:6)
  y <- data.frame(t = as.POSIXct("2020-01-03", tz = "UTC"), m = 3.5)
  expect_join_same(x, y, dplyr::inner_join, by = dplyr::join_by(d <= t, n < m))
})

test_that("keep = TRUE and mixed equi/non-equi with casts keep original types", {
  skip_if_no_gpu()
  x <- data.frame(k = c(1L, 2L, 3L), l = c(TRUE, FALSE, TRUE), a = 1:3)
  y <- data.frame(k = c(1, 2, 4), i = c(0L, 1L, 1L), b = c(10, 20, 30))
  for (join_fn in mutating_joins) {
    expect_join_same(x, y, join_fn, by = dplyr::join_by(k, l <= i), keep = TRUE,
                     arrange_by = c("a", "b"))
  }
})

test_that("a factor key keeps its levels through a lazy select + join", {
  skip_if_no_gpu()
  sx <- data.frame(id = c("a", "b", "c"), v = 1:3, f2 = factor(c("u", "v", "u")))
  sy <- data.frame(id = c("c", "a"), w = c(30, 10))
  lab <- data.frame(f2 = c("u", "v"), desc = c("U!", "V!"))
  # the schema of a join over a pending select() carries the factor levels
  join_twice <- function(join_fn) {
    function(d) {
      d |>
        select(id, v, f2) |>
        left_join(like_table(d, sy), by = "id") |>
        compute() |>
        join_fn(like_table(d, lab), by = "f2")
    }
  }
  expect_same_as_dplyr_lazy(sx, join_twice(left_join))
  expect_same_as_dplyr_lazy(sx, join_twice(semi_join))
})

# closest(), string inequalities, and the CPU fallback

test_that("join_by(closest(...)) works natively", {
  skip_if_no_gpu()
  expect_native_join_same(chr_x, chr_y, dplyr::left_join,
                          by = dplyr::join_by(closest(a >= b)), arrange_by = "v")
})

test_that("join_by() mixing closest() with an equi condition works natively", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(1, 2), c = c(10, 20), v = c("p", "q"))
  right_df <- data.frame(b = c(0, 3), d = c(10, 20), w = c("A", "B"))
  expect_native_join_same(left_df, right_df, dplyr::left_join,
                          by = dplyr::join_by(closest(a >= b), c == d), arrange_by = "v")
})

test_that("join_by() with a STRING non-equi condition works natively", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c("apple", "banana", "cherry"), v = c(1, 2, 3))
  right_df <- data.frame(b = c("banana", "date"), w = c(10, 20))
  expect_native_join_same(left_df, right_df, dplyr::left_join, by = dplyr::join_by(a >= b),
                          arrange_by = "v")
})

test_that("two closest() conditions, closest() with another inequality, and STRING vs non-STRING still fall back correctly", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(1, 6, 11), b = c(2, 2, 9), v = c("p", "q", "r"))
  right_df <- data.frame(c = c(0, 5, 10, 15), d = c(1, 3, 8, 9), w = c("A", "B", "C", "D"))
  expect_join_same(left_df, right_df, dplyr::left_join,
                   by = dplyr::join_by(closest(a >= c), closest(b <= d)), arrange_by = "v")
  expect_join_same(left_df, right_df, dplyr::left_join,
                   by = dplyr::join_by(closest(a >= c), b <= d), arrange_by = "v")

  str_left <- data.frame(s = c("a", "b"), v = 1:2)
  num_right <- data.frame(n = c(1, 2), w = 1:2)
  expect_error(
    dplyr::left_join(tbl_gpu(str_left), tbl_gpu(num_right), by = dplyr::join_by(s >= n)),
    class = "dplyr_error_join_incompatible_type"
  )
})

test_that("a non-natively-supported join_by() triggers the fallback notification; a native non-equi one doesn't", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  left_df <- data.frame(a = c(1, 2, 3), b = c(1, 2, 3), v = c(10, 20, 30))
  right_df <- data.frame(c = c(2, 3, 4), d = c(2, 3, 4), w = c(200, 300, 400))
  left_joined <- function(x, y, by) collect(dplyr::left_join(tbl_gpu(x), tbl_gpu(y), by = by))

  expect_warning(
    left_joined(left_df, right_df, dplyr::join_by(closest(a >= c), closest(b >= d))),
    "fell back to CPU evaluation"
  )
  # one row a side: no many-to-many warning either
  expect_no_warning(left_joined(data.frame(a = 5, v = "p"), data.frame(b = 3, w = "A"),
                                dplyr::join_by(a >= b)))
  expect_no_warning(left_joined(left_df, right_df, dplyr::join_by(a == c)))
  expect_no_warning(left_joined(left_df, right_df, dplyr::join_by(closest(a >= c))))
})

test_that("show_query renders a closest() condition as closest(...)", {
  skip_if_no_gpu()
  x <- tbl_gpu(data.frame(id = 1, t = c(1, 5)), lazy = TRUE)
  y <- tbl_gpu(data.frame(id = 1, ty = c(0, 4)), lazy = TRUE)
  plan <- dplyr::left_join(x, y, by = dplyr::join_by(id, closest(t >= ty)))
  expect_output(show_query(plan), "join_by(id, closest(t >= ty))", fixed = TRUE)

  plain <- dplyr::left_join(x, y, by = dplyr::join_by(id, t >= ty))
  out <- paste(utils::capture.output(show_query(plain)), collapse = "\n")
  expect_match(out, "join_by(id, t >= ty)", fixed = TRUE)
  expect_false(grepl("closest", out, fixed = TRUE))
})
