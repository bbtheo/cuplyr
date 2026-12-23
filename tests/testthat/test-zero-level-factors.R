# Factors without levels (`factor(NA)`) next to factors with levels.
#
# bind_rows() and the set operations union the levels and remap each side's
# codes through a lookup with one entry per old level: gpu_remap_codes()
# (inst/binding/src/ops_bind.cpp). A read outside that lookup, which is empty
# for a zero-level factor, is a CUDA illegal address and loses the process's
# GPU context, so these cases sit in a file of their own that ends with a check
# that the session still works. The binds and set operations must stay on the
# GPU: a CPU fallback would hide such a read.

no_levels <- tibble::tibble(f = factor(NA), x = 1L)
level_a <- tibble::tibble(f = factor("a"), x = 2L)
levels_cb <- tibble::tibble(f = factor(c("c", NA, "b"), levels = c("c", "b")), x = 3:5)

# `fn(x, y)` fails on the plain tables and on eager and lazy GPU tables.
expect_pair_error <- function(fn, x, y, ...) {
  case <- paste(deparse(levels(x$f)), "and", deparse(levels(y$f)))
  expect_error(fn(x, y), ..., info = case)
  for (lazy in c(FALSE, TRUE)) {
    expect_error(fn(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy)), ...,
                 info = paste0(case, ", lazy = ", lazy))
  }
}

# The same message, naming the ordered factor types as vctrs does.
expect_same_ordered_message <- function(fn, x, y) {
  message_of <- function(x, y) conditionMessage(tryCatch(fn(x, y), error = identity))
  gpu <- message_of(tbl_gpu(x), tbl_gpu(y))
  expect_match(gpu, "ordered<", fixed = TRUE)
  expect_equal(gpu, message_of(x, y))
}

# Pairs of ordered (or ordered and plain) factors with no common type.
ordered_f <- function(x, levels = unique(x)) {
  tibble::tibble(f = factor(x, levels = levels, ordered = TRUE))
}
incompatible_pairs <- list(
  "zero-level ordered, ordered" = list(
    tibble::tibble(f = factor(NA, ordered = TRUE)), ordered_f("a", c("b", "a"))
  ),
  "the same ordered levels in another order" = list(
    ordered_f(c("a", "b")), ordered_f("a", c("b", "a"))
  ),
  "factor, ordered" = list(tibble::tibble(f = factor("a")), ordered_f("a")),
  "ordered, factor" = list(ordered_f("a"), tibble::tibble(f = factor("a"))),
  "zero-level factor, ordered" = list(tibble::tibble(f = factor(NA)), ordered_f("a"))
)

# bind_rows()

test_that("bind_rows() of a zero-level factor and a factor with levels", {
  skip_if_no_gpu()
  bind_with <- function(...) {
    others <- list(...)
    function(t) do.call(bind_rows, c(list(t), lapply(others, function(y) like_table(t, y))))
  }
  several <- tibble::tibble(f = as.factor(rep(NA_character_, 4)), x = 1:4)
  # zero-row factors, without and with levels: the code column is empty
  empty <- tibble::tibble(f = factor(), x = integer())
  empty_xy <- tibble::tibble(f = factor(character(), levels = c("x", "y")), x = integer())
  only_x <- tibble::tibble(x = 9L)

  expect_native_both_modes(no_levels, bind_with(no_levels))
  expect_native_both_modes(no_levels, bind_with(level_a))
  expect_native_both_modes(level_a, bind_with(no_levels))
  expect_native_both_modes(several, bind_with(levels_cb))
  expect_native_both_modes(levels_cb, bind_with(several))
  expect_native_both_modes(empty, bind_with(level_a))
  expect_native_both_modes(level_a, bind_with(empty))
  expect_native_both_modes(empty, bind_with(no_levels))
  expect_native_both_modes(empty_xy, bind_with(level_a))
  expect_native_both_modes(level_a, bind_with(empty_xy))
  # more than two tables, one of them without the column
  expect_native_both_modes(no_levels, bind_with(only_x, level_a))
  expect_native_both_modes(level_a, bind_with(no_levels, levels_cb))
  expect_native_both_modes(no_levels, bind_with(levels_cb, level_a, no_levels))
})

test_that("bind_rows(.id = ) and groups next to a zero-level factor", {
  skip_if_no_gpu()
  expect_native_both_modes(no_levels, function(t) bind_rows(t, like_table(t, level_a), .id = "src"))
  expect_native_both_modes(level_a, function(t) {
    bind_rows(list(one = t, two = like_table(t, no_levels)), .id = "src")
  })
  two_rows <- tibble::tibble(f = factor(c(NA, NA)), x = c(1L, 2L))
  expect_native_both_modes(two_rows, function(t) bind_rows(group_by(t, x), like_table(t, level_a)))
  expect_native_both_modes(two_rows, function(t) bind_rows(group_by(t, f), like_table(t, levels_cb)))
})

test_that("bind_rows() of ordered factors: equal levels only", {
  skip_if_no_gpu()
  for (pair in incompatible_pairs) {
    expect_pair_error(bind_rows, pair[[1]], pair[[2]], class = "vctrs_error_incompatible_type")
  }
  expect_same_ordered_message(bind_rows, ordered_f("a"), ordered_f("b"))
  for (same in list(tibble::tibble(f = factor(NA, ordered = TRUE)), ordered_f(c("a", "b")))) {
    expect_native_both_modes(same, function(t) bind_rows(t, like_table(t, same)))
  }
})

# Set operations

set_ops <- list(
  union = dplyr::union, union_all = dplyr::union_all,
  intersect = dplyr::intersect, setdiff = dplyr::setdiff,
  symdiff = dplyr::symdiff
)

# (NA, 2) is in both
set_x <- tibble::tibble(f = factor(c(NA, NA)), n = c(1L, 2L))
set_y <- tibble::tibble(f = factor(c("a", NA, "b")), n = c(1L, 2L, 3L))

for (op in names(set_ops)) {
  test_that(paste0(op, "() of a zero-level factor and a factor with levels"), {
    skip_if_no_gpu()
    fn <- set_ops[[op]]
    check <- function(x, y) expect_native_both_modes(x, function(t) fn(t, like_table(t, y)))
    check(set_x, set_y)
    check(set_y, set_x)
    # one column
    check(no_levels["f"], level_a["f"])
    check(level_a["f"], no_levels["f"])
    # zero-level on both sides, and with no rows
    check(set_x, tibble::tibble(f = factor(NA), n = 2L))
    empty <- tibble::tibble(f = factor(), n = integer())
    check(empty, set_y)
    check(set_y, empty)
    ordered_none <- tibble::tibble(f = factor(NA, ordered = TRUE))
    check(ordered_none, ordered_none)
    expect_native_both_modes(set_x, function(t) fn(group_by(t, n), like_table(t, set_y)))
  })
}

test_that("set operations refuse factor pairs with no common type", {
  skip_if_no_gpu()
  for (fn in c(set_ops, setequal = dplyr::setequal)) {
    for (pair in incompatible_pairs[1:4]) {
      expect_pair_error(fn, pair[[1]], pair[[2]], "not compatible")
    }
  }
  for (fn in list(dplyr::union, dplyr::setdiff, dplyr::setequal)) {
    expect_same_ordered_message(fn, ordered_f("a"), ordered_f("b"))
    expect_same_ordered_message(fn, ordered_f("b"), ordered_f("a"))
  }
})

test_that("setequal() with a zero-level factor", {
  skip_if_no_gpu()
  withr::local_options(list(cuplyr.fallback = "error"))
  cases <- list(
    list(set_x, set_y),
    list(set_y, set_x),
    list(no_levels["f"], tibble::tibble(f = factor(NA_character_, levels = "a"))),
    list(no_levels["f"], level_a["f"])
  )
  for (k in seq_along(cases)) {
    x <- cases[[k]][[1]]
    y <- cases[[k]][[2]]
    for (lazy in c(FALSE, TRUE)) {
      expect_identical(
        dplyr::setequal(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy)),
        dplyr::setequal(x, y),
        info = sprintf("case %d, lazy = %s", k, lazy)
      )
    }
  }
})

# Other verbs that meet two level sets (natively or on the CPU)

all_na <- tibble::tibble(f = factor(c(NA, NA, NA)), v = 1:3)
keyed <- tibble::tibble(f = factor(c("a", NA)), w = c(10L, 20L))

test_that("grouping, counting and distinct on a zero-level factor", {
  skip_if_no_gpu()
  pipelines <- list(
    function(t) summarise(group_by(t, f), n = n()),
    function(t) summarise(group_by(t, f, .drop = FALSE), n = n()),
    function(t) count(t, f),
    function(t) count(t, f, .drop = FALSE),
    function(t) distinct(t, f),
    function(t) arrange(t, f, desc(v)),
    function(t) mutate(t, s = as.character(f)),
    function(t) group_trim(group_by(t, f)),
    function(t) group_trim(group_by(t, f, .drop = FALSE))
  )
  for (pipeline in pipelines) {
    expect_same_both_modes(all_na, pipeline, info = deparse1(body(pipeline)))
  }
})

test_that("joins with a zero-level factor key against a factor key with levels", {
  skip_if_no_gpu()
  for (nm in c("left_join", "inner_join", "right_join", "full_join", "semi_join", "anti_join")) {
    jn <- getExportedValue("dplyr", nm)
    expect_same_both_modes(all_na, function(t) jn(t, like_table(t, keyed), by = "f"), info = nm)
    expect_same_both_modes(keyed, function(t) jn(t, like_table(t, all_na), by = "f"), info = nm)
    expect_same_both_modes(
      all_na, function(t) jn(t, like_table(t, keyed), by = "f", na_matches = "never"),
      info = paste(nm, "na_matches = 'never'")
    )
  }
})

test_that("rows_append() of a zero-level factor into a factor with levels", {
  skip_if_no_gpu()
  expect_same_both_modes(keyed, function(t) rows_append(t, like_table(t, all_na["f"])))
  expect_same_both_modes(all_na["f"], function(t) rows_append(t, like_table(t, keyed["f"])))
})

test_that("coalesce(), if_else() and case_when() across a zero-level factor and one with levels", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c(NA, NA, NA)), h = factor(c("a", NA, "b")))
  expect_same_both_modes(df, function(t) mutate(t, g = dplyr::coalesce(f, h)))
  expect_same_both_modes(df, function(t) mutate(t, g = dplyr::coalesce(h, f)))
  expect_same_both_modes(df, function(t) mutate(t, g = dplyr::if_else(is.na(h), f, h)))
  expect_same_both_modes(df, function(t) mutate(t, g = dplyr::case_when(is.na(h) ~ f, .default = h)))
})

# Malformed factors: codes outside the levels. R stops on them and dplyr has no
# defined result (vctrs reads its level map without a bounds check). cuplyr
# uploads them as they are; collect() and the remap give NA for such a code.

malformed <- function(codes, levels) structure(codes, levels = levels, class = "factor")

remapped_codes <- function(f, from, to) {
  g <- tbl_gpu(tibble::tibble(f = f, x = seq_along(f)))
  out <- collect(remap_factor_column(g, "f", from, to))
  expect_identical(out$x, seq_along(f))
  as.integer(unclass(out$f))
}

test_that("a malformed factor uploads, and collect() gives NA for the code past its levels", {
  skip_if_no_gpu()
  bad <- malformed(c(1L, 7L, NA, 2L), c("a", "b"))
  for (lazy in c(FALSE, TRUE)) {
    out <- collect(tbl_gpu(tibble::tibble(f = bad), lazy = lazy))$f
    expect_identical(out, factor(c("a", NA, NA, "b"), levels = c("a", "b")))
  }
})

test_that("the remap gives NA for an empty map, a code outside it and an NA entry", {
  skip_if_no_gpu()
  expect_identical(remapped_codes(factor(c(NA, NA, NA)), character(), "a"), rep(NA_integer_, 3))
  expect_identical(remapped_codes(malformed(c(1L, 2L, NA, 1L), character()), character(), c("a", "b")),
                   rep(NA_integer_, 4))
  expect_identical(remapped_codes(factor(), character(), "a"), integer())
  expect_identical(
    remapped_codes(malformed(c(1L, 7L, NA, 0L, -3L, 2L, .Machine$integer.max), c("a", "b")),
                   c("a", "b"), c("b", "a")),
    c(2L, NA, NA, NA, NA, 1L, NA)
  )
  # "b" is missing from the target levels
  expect_identical(remapped_codes(factor(c("a", "b", "c", NA, "c")), c("a", "b", "c"), c("c", "a")),
                   c(2L, NA, 1L, NA, 1L))
})

test_that("bind_rows() and union_all() map a code past the levels to NA", {
  skip_if_no_gpu()
  bad <- tibble::tibble(f = malformed(c(1L, 7L, NA, 2L), c("a", "b")))
  z <- tibble::tibble(f = factor("z"))
  expected <- factor(c("a", NA, NA, "b", "z"), levels = c("a", "b", "z"))
  withr::local_options(list(cuplyr.fallback = "error"))
  for (lazy in c(FALSE, TRUE)) {
    for (fn in list(bind_rows, dplyr::union_all)) {
      out <- fn(tbl_gpu(bad, lazy = lazy), tbl_gpu(z, lazy = lazy))
      expect_identical(collect(out)$f, expected, info = paste("lazy =", lazy))
    }
  }
})

test_that("group_trim() maps a code outside the levels to NA and keeps the valid ones", {
  skip_if_no_gpu()
  # group_trim() builds its own map from the codes it sees (R/group-by.R); a
  # code outside the levels must neither relabel valid rows nor add a level.
  cases <- list(
    list(codes = c(0L, 1L, 2L, 7L, -3L, NA), levels = c("a", "b"),
         f = factor(c(NA, "a", "b", NA, NA, NA), levels = c("a", "b")), groups = 3L),
    list(codes = c(1L, 7L, NA, 2L), levels = c("a", "b"),
         f = factor(c("a", NA, NA, "b"), levels = c("a", "b")), groups = 3L),
    list(codes = c(3L, 9L, NA, 3L), levels = c("a", "b", "c"),
         f = factor(c("c", NA, NA, "c"), levels = "c"), groups = 2L)
  )
  for (k in seq_along(cases)) {
    cs <- cases[[k]]
    df <- tibble::tibble(f = malformed(cs$codes, cs$levels), x = seq_along(cs$codes))
    for (lazy in c(FALSE, TRUE)) {
      for (drop in c(TRUE, FALSE)) {
        res <- group_trim(group_by(tbl_gpu(df, lazy = lazy), f, .drop = drop))
        info <- sprintf("case %d, lazy = %s, .drop = %s", k, lazy, drop)
        expect_identical(collect(ungroup(res))$f, cs$f, info = info)
        expect_identical(dplyr::n_groups(res), cs$groups, info = info)
      }
    }
  }
})

test_that("the GPU session still works after the cases above", {
  skip_if_no_gpu()
  expect_equal(collect(tbl_gpu(data.frame(x = 1:3)))$x, 1:3)
})
