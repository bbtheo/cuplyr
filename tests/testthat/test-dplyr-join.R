# Joins compared with dplyr 1.2.1: na_matches=, argument checks, the join spec,
# semi/anti joins, right_join() row order, factor columns, and lazy joins over
# a pending step.

# na_matches = "never": an NA key matches nothing, not even another NA. A left
# row with an NA key is an ordinary unmatched row; in full and right joins the
# NA rows of the two sides stay separate output rows.

for (fn in c("left_join", "inner_join", "full_join", "right_join")) {
  test_that(paste0(fn, "() na_matches = 'never' matches dplyr with NA keys"), {
    skip_if_no_gpu()
    join_fn <- getExportedValue("dplyr", fn)
    left_df <- data.frame(id = c(1, 2, NA, 3), v = c("a", "b", "c", "d"))
    right_df <- data.frame(id = c(1, NA, 3, 5), w = c("A", "B", "C", "D"))
    for (na in c("never", "na")) {
      expect_join_same(left_df, right_df, join_fn, by = "id", na_matches = na,
                       arrange_by = c("v", "w"), info = na)
    }
  })
}

test_that("na_matches = 'never' works with multi-key joins", {
  skip_if_no_gpu()
  left_df <- data.frame(k1 = c(1, NA, 2), k2 = c(10, 20, NA), x = c(5, 6, 7))
  right_df <- data.frame(k1 = c(1, NA, 2), k2 = c(10, 20, NA), y = c(50, 60, 70))
  for (join_fn in list(dplyr::left_join, dplyr::full_join)) {
    expect_join_same(left_df, right_df, join_fn, by = c("k1", "k2"),
                     na_matches = "never", arrange_by = c("x", "y"))
  }
})

test_that("na_matches = 'never' works with renamed keys", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(1, NA, 3), x = c(10, 20, 30))
  right_df <- data.frame(b = c(1, NA, 4), y = c(100, 200, 400))
  for (join_fn in list(dplyr::left_join, dplyr::full_join, dplyr::right_join)) {
    expect_join_same(left_df, right_df, join_fn, by = c("a" = "b"),
                     na_matches = "never", arrange_by = c("x", "y"))
  }
})

test_that("na_matches = 'never' works with keep = TRUE", {
  skip_if_no_gpu()
  left_df <- data.frame(id = c(1, NA, 3), x = c(10, 20, 30))
  right_df <- data.frame(id = c(1, NA, 4), y = c(100, 200, 400))
  for (join_fn in list(dplyr::left_join, dplyr::full_join)) {
    expect_join_same(left_df, right_df, join_fn, by = "id", na_matches = "never",
                     keep = TRUE, arrange_by = c("x", "y"))
  }
})

# Bad argument values give dplyr's own error text

test_that("join arguments reject bad values with dplyr's exact text", {
  skip_if_no_gpu()
  gx <- tbl_gpu(data.frame(id = 1:3))
  gy <- tbl_gpu(data.frame(id = 1:3))
  bad <- function(join_fn, text, ...) {
    expect_error(join_fn(gx, gy, by = "id", ...), text, fixed = TRUE)
  }

  for (join_fn in list(dplyr::left_join, dplyr::semi_join, dplyr::anti_join)) {
    bad(join_fn, '`na_matches` must be one of "na" or "never", not "bogus".',
        na_matches = "bogus")
  }
  bad(dplyr::left_join, "`na_matches` must be a string or character vector.", na_matches = 1)

  bad(dplyr::left_join, '`multiple` must be one of "all", "any", "first", or "last".',
      multiple = "bogus")
  bad(dplyr::left_join, "`multiple` must be a string.", multiple = NA)

  bad(dplyr::left_join, '`unmatched` must be one of "drop" or "error", not "bogus".',
      unmatched = "bogus")
  bad(dplyr::left_join, "`unmatched` must be a character vector, not TRUE.", unmatched = TRUE)
  bad(dplyr::left_join, "`unmatched` must be length 1, not 2.", unmatched = c("drop", "drop"))
  bad(dplyr::inner_join, "`unmatched` must be length 1 or 2, not 3.",
      unmatched = c("drop", "drop", "drop"))

  bad(dplyr::inner_join,
      paste0('`relationship` must be one of "one-to-one", "one-to-many", ',
             '"many-to-one", or "many-to-many", not "bogus".'),
      relationship = "bogus")
  bad(dplyr::inner_join, "`relationship` must be a string or character vector.",
      relationship = 1)
})

test_that("multiple=/unmatched=/relationship= accept every value on a clean 1:1 key", {
  skip_if_no_gpu()
  gx <- tbl_gpu(data.frame(id = 1:3))
  gy <- tbl_gpu(data.frame(id = 1:3))
  ok <- function(join_fn, ...) expect_no_error(collect(join_fn(gx, gy, by = "id", ...)))

  ok(dplyr::left_join, multiple = "first")
  ok(dplyr::left_join, unmatched = "error")
  ok(dplyr::inner_join, relationship = "one-to-one")
  ok(dplyr::left_join, multiple = "all")
  ok(dplyr::left_join, unmatched = "drop")
  ok(dplyr::inner_join, relationship = NULL)
})

test_that("full_join() has no unmatched= parameter (matches dplyr's own signature)", {
  skip_if_no_gpu()
  gx <- tbl_gpu(data.frame(id = 1:3))
  gy <- tbl_gpu(data.frame(id = 1:3))
  # it lands in `...`, which dplyr's full_join() checks
  expect_error(dplyr::full_join(gx, gy, by = "id", unmatched = "drop"),
               class = "rlib_error_dots_nonempty")
})

# The join spec: list(left, right, op, filter)

test_that("resolve_join_keep() resolves keep= against equi and non-equi specs", {
  equi_spec <- list(left = "id", right = "id", op = "==", filter = "none")
  cond_spec <- list(left = "id", right = "id", op = ">=", filter = "none")

  # NULL is FALSE for both: dplyr drops the right key per condition, only for
  # "==" ones, which build_join_output_info() reads from the spec's `op`
  expect_identical(resolve_join_keep(NULL, equi_spec), FALSE)
  expect_identical(resolve_join_keep(NULL, cond_spec), FALSE)
  expect_identical(resolve_join_keep(TRUE, equi_spec), TRUE)
  expect_identical(resolve_join_keep(FALSE, equi_spec), FALSE)
  expect_identical(resolve_join_keep(TRUE, cond_spec), TRUE)
  expect_error(
    resolve_join_keep(FALSE, cond_spec),
    "Can't set `keep = FALSE` when using an inequality, rolling, or overlap join.",
    fixed = TRUE
  )
})

test_that("join_is_equi()/join_equi_spec()/join_cond_spec() partition a mixed spec", {
  spec <- list(left = c("a", "b"), right = c("a", "b"), op = c("==", ">="),
               filter = "none")
  expect_false(join_is_equi(spec))
  expect_true(join_is_equi(list(left = "a", right = "a", op = "==", filter = "none")))

  fields <- c("left", "right", "op")
  expect_identical(join_equi_spec(spec)[fields], list(left = "a", right = "a", op = "=="))
  expect_identical(join_cond_spec(spec)[fields], list(left = "b", right = "b", op = ">="))
})

test_that("parse_join_by() returns the 4-vector spec for every existing by= form", {
  skip_if_no_gpu()
  x <- tbl_gpu(data.frame(a = 1, id = 1))
  y <- tbl_gpu(data.frame(b = 1, id = 1))
  expect_spec <- function(by, left, right) {
    spec <- parse_join_by(by, x, y)
    expect_identical(spec$left, left)
    expect_identical(spec$right, right)
    expect_identical(spec$op, "==")
    expect_identical(spec$filter, "none")
  }
  expect_spec(NULL, "id", "id")
  expect_spec("id", "id", "id")
  expect_spec(c(a = "b"), "a", "b")
})

# semi_join()/anti_join(): x's row order is kept, a left row appears at most
# once however many right rows match, duplicate left rows are kept or dropped
# one by one, and x's grouping is preserved. With several keys, a row matches
# only when every key does.

semi_anti_cases <- list(
  "single key" = list(
    data.frame(id = c(3, 1, 2, 1, NA), v = 1:5), data.frame(id = c(1, 2, 2, NA)),
    by = "id"
  ),
  "multiple keys" = list(
    data.frame(k1 = c(1, 2, 1, NA), k2 = c(10, 20, 10, 30), x = c(5, 6, 7, 8)),
    data.frame(k1 = c(1, NA), k2 = c(10, 30)),
    by = c("k1", "k2")
  ),
  "renamed keys" = list(
    data.frame(a = c(1, 2, 3, NA), x = c(10, 20, 30, 40)),
    data.frame(b = c(1, 3, NA), y = c(100, 300, 400)),
    by = c("a" = "b")
  ),
  "several right matches" = list(
    data.frame(id = c(1, 2, 3), v = c("a", "b", "c")), data.frame(id = c(1, 1, 1, 2, 2)),
    by = "id"
  ),
  "duplicate left rows" = list(
    data.frame(id = c(1, 1, 2, 1), v = c("a", "b", "c", "d")), data.frame(id = 1),
    by = "id"
  ),
  "an empty right table" = list(
    data.frame(id = c(1, 2, 3), v = 1:3), data.frame(id = numeric(0)), by = "id"
  ),
  "an empty left table" = list(
    data.frame(id = numeric(0), v = character(0)), data.frame(id = c(1, 2)), by = "id"
  ),
  "both tables empty" = list(
    data.frame(id = numeric(0), v = character(0)), data.frame(id = numeric(0)), by = "id"
  )
)

for (case in names(semi_anti_cases)) {
  test_that(paste0("semi_join()/anti_join() match dplyr: ", case), {
    skip_if_no_gpu()
    args <- semi_anti_cases[[case]]
    for (join_fn in list(dplyr::semi_join, dplyr::anti_join)) {
      for (na in c("na", "never")) {
        expect_join_same(args[[1]], args[[2]], join_fn, by = args$by, na_matches = na,
                         info = na)
      }
    }
  })
}

test_that("semi_join()/anti_join() preserve x's grouping (group_vars()), eager and lazy", {
  skip_if_no_gpu()
  left_df <- data.frame(id = c(1, 2, 3, 1), grp = c("a", "a", "b", "b"), v = 1:4)
  right_df <- data.frame(id = c(1, 3))
  for (join_fn in list(dplyr::semi_join, dplyr::anti_join)) {
    expect_same_both_modes(left_df, function(d) {
      join_fn(dplyr::group_by(d, grp), like_table(d, right_df), by = "id")
    })
  }
})

# right_join() row order: matched rows first, in x's order, then the unmatched
# y rows. y is shuffled and starts with a y-only row, so y's own order would
# show.

test_that("right_join() row order matches dplyr: x-matched order then unmatched-y tail", {
  skip_if_no_gpu()
  left_df <- data.frame(id = c(3, 1, 2, 9), v = c(30, 10, 20, 90))
  right_df <- data.frame(id = c(5, 2, 1, 3), w = c(500, 200, 100, 300))
  expected <- expect_join_same(left_df, right_df, dplyr::right_join, by = "id")
  expect_equal(expected$id, c(3, 1, 2, 5))
})

test_that("right_join() duplicate matches: right rows for one left row appear in right's own order", {
  skip_if_no_gpu()
  left_df <- data.frame(id = c(1, 2), v = c("a", "b"))
  right_df <- data.frame(id = c(1, 1, 2, 1), w = c(100, 200, 300, 400))
  expected <- expect_join_same(left_df, right_df, dplyr::right_join, by = "id")
  expect_equal(expected$w, c(100, 200, 400, 300))
})

# Factor columns keep their levels (the GPU holds only their codes)

test_that("left_join() preserves factor levels on a non-key factor column", {
  skip_if_no_gpu()
  left_df <- data.frame(id = c(1, 2, 3), v = c(10, 20, 30))
  right_df <- data.frame(id = c(1, 2, 3), grp = factor(c("m", "f", "m"), levels = c("f", "m")))
  expect_join_same(left_df, right_df, dplyr::left_join, by = "id")
})

test_that("left_join() preserves factor levels on an equi JOIN KEY (same levels both sides)", {
  skip_if_no_gpu()
  lvls <- c("a", "b", "c")
  left_df <- data.frame(grp = factor(c("a", "b", "c"), levels = lvls), v = 1:3)
  right_df <- data.frame(grp = factor(c("b", "c"), levels = lvls), w = c(20, 30))
  expect_join_same(left_df, right_df, dplyr::left_join, by = "grp")
})

test_that("inner_join() with keep = TRUE preserves factor levels on BOTH suffixed key copies", {
  skip_if_no_gpu()
  lvls <- c("a", "b", "c")
  left_df <- data.frame(grp = factor(c("a", "b"), levels = lvls), v = 1:2)
  right_df <- data.frame(grp = factor(c("b", "a"), levels = lvls), w = c(20, 30))
  expected <- expect_join_same(left_df, right_df, dplyr::inner_join, by = "grp",
                               keep = TRUE, arrange_by = "v")
  expect_equal(names(expected), c("grp.x", "v", "grp.y", "w"))
})

test_that("cross_join() preserves factor levels on both sides' columns", {
  skip_if_no_gpu()
  left_df <- data.frame(g = factor(c("a", "b")))
  right_df <- data.frame(g = factor(c("x", "y", "z")))
  expect_join_same(left_df, right_df, dplyr::cross_join)
})

test_that("semi_join()/anti_join() preserve factor levels (x's own schema verbatim)", {
  skip_if_no_gpu()
  left_df <- data.frame(grp = factor(c("a", "b", "c"), levels = c("a", "b", "c")), v = 1:3)
  right_df <- data.frame(grp = factor(c("b", "c")))
  expect_join_same(left_df, right_df, dplyr::semi_join, by = "grp")
  expect_join_same(left_df, right_df, dplyr::anti_join, by = "grp")
})

test_that("a join falls back to CPU when an equi factor KEY has different levels on both sides", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  # native joins compare factor keys by code, and a code means a different
  # label on each side here
  left_df <- data.frame(grp = factor(c("a", "b", "c")), v = 1:3)
  right_df <- data.frame(grp = factor(c("c", "b", "a"), levels = c("c", "b", "a")),
                         w = c(30, 20, 10))
  subset_df <- data.frame(grp = factor(c("b", "c"), levels = c("c", "b", "a")))
  expect_warning(
    left <- collect(dplyr::left_join(tbl_gpu(left_df), tbl_gpu(right_df), by = "grp")),
    "fell back to CPU evaluation"
  )
  expect_warning(
    semi <- collect(dplyr::semi_join(tbl_gpu(left_df), tbl_gpu(subset_df), by = "grp")),
    "fell back to CPU evaluation"
  )
  expect_equal(as.data.frame(left), dplyr::left_join(left_df, right_df, by = "grp"))
  expect_equal(as.data.frame(semi), dplyr::semi_join(left_df, subset_df, by = "grp"))
})

# A lazy join whose left side has a pending step: the trailing select() narrows
# the required columns, so the optimizer's projection pushdown goes through the
# join into that step

test_that("lazy join whose left side has a pending rename() survives projection pushdown", {
  skip_if_no_gpu()
  left_df <- data.frame(x = c(1, 2, 3, 4, 5), y = c(10, 11, 12, 13, 14))
  right_df <- data.frame(z = c(2, 4), w = c(200, 400))
  expect_same_as_dplyr_lazy(left_df, function(d) {
    d |>
      dplyr::rename(new_x = x) |>
      dplyr::inner_join(like_table(d, right_df), by = c("new_x" = "z")) |>
      dplyr::select(new_x, y, w)
  }, arrange_by = "new_x")
})

test_that("lazy join whose left side has a pending distinct(.keep_all=TRUE) survives projection pushdown", {
  skip_if_no_gpu()
  left_df <- data.frame(k = c(1, 1, 2, 2, 3), extra = c(1, 2, 3, 4, 5))
  right_df <- data.frame(k2 = c(1, 2, 3))
  expect_same_as_dplyr_lazy(left_df, function(d) {
    d |>
      dplyr::distinct(k, extra, .keep_all = TRUE) |>
      dplyr::inner_join(like_table(d, right_df), by = c("k" = "k2")) |>
      dplyr::select(k)
  }, arrange_by = "k")
})

test_that("lazy join whose left side has a pending slice_min() survives projection pushdown", {
  skip_if_no_gpu()
  left_df <- data.frame(k = c(1, 2, 3), rank_by = c(30, 10, 20))
  right_df <- data.frame(k2 = c(1, 2, 3))
  expect_same_as_dplyr_lazy(left_df, function(d) {
    d |>
      dplyr::slice_min(rank_by, n = 1) |>
      dplyr::inner_join(like_table(d, right_df), by = c("k" = "k2")) |>
      dplyr::select(k)
  }, arrange_by = "k")
})
