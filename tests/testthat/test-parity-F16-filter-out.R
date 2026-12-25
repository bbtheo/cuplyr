# dplyr 1.2.1's filter_out() drops the rows where the AND of all its dots is
# TRUE and keeps the rows where it is FALSE or NA (keep iff
# !((c1 & c2 & ...) %in% TRUE)). Zero dots drop every row. Same engine as
# filter(): eager and lazy, grouped and `.by` window predicates, the CPU
# fallback routes, and dplyr's errors and warnings.
#
# Also covers filter()'s matrix/array/named-input checks, shared with
# filter_out(). Calls the IR can parse run with a CPU fallback as an error
# (expect_dplyr_native()).

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

f16_df <- function() {
  tibble::tibble(
    g = c(1, 1, 2, 2, 3, NA),
    s = c("a", "b", NA, "a", "c", "b"),
    x = c(1, NA, 3, 4, 5, 2),
    i = c(10L, 20L, NA, 40L, 50L, 60L),
    y = c(TRUE, NA, FALSE, TRUE, TRUE, FALSE),
    f = factor(c("u", "v", "u", NA, "v", "u"), levels = c("u", "v", "w")),
    d = as.Date("2024-01-01") + c(0, 1, NA, 3, 4, 5)
  )
}

my_gt2 <- function(v) v > 2

# ---------------------------------------------------------------------------
# NA semantics, multiple dots, expression surface
# ---------------------------------------------------------------------------

test_that("filter_out() keeps rows where the condition is FALSE or NA", {
  skip_if_no_gpu()
  df <- f16_df()
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, x > 2))
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, y))
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, !y))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, is.na(x)))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, i >= 40L))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, s == "a"))
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, s %in% c("a", NA)))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, f == "u"))
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, d > as.Date("2024-01-02")))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, dplyr::between(x, 2, 4)))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, dplyr::if_else(x > 2, y, NA)))
})

test_that("filter_out() ANDs all dots before taking the complement", {
  skip_if_no_gpu()
  df <- f16_df()
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, x > 1, y))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, x > 1 & y))
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, x > 1 | y))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, xor(x > 2, y)))
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, x > 1, y, s != "c"))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, x > 1, !is.na(s)))
})

test_that("filter() and filter_out() are complements on all 3-valued combinations", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    x = c(TRUE, TRUE, TRUE, FALSE, FALSE, FALSE, NA, NA, NA),
    y = c(TRUE, FALSE, NA, TRUE, FALSE, NA, TRUE, FALSE, NA),
    id = 1:9
  )
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, x, y))
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, x | y))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, !x))
  for (lazy in c(FALSE, TRUE)) {
    t <- tbl_gpu(df, lazy = lazy)
    kept <- c(collect(filter(t, x, y))$id, collect(dplyr::filter_out(t, x, y))$id)
    expect_identical(sort(kept), 1:9, info = paste("lazy =", lazy))
  }
})

test_that("filter_out() with constant dots and no dots", {
  skip_if_no_gpu()
  df <- f16_df()
  expect_dplyr_native(df, function(d) dplyr::filter_out(d))
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, TRUE))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, FALSE))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, NA))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, TRUE, TRUE))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, TRUE, x > 2))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, FALSE, x > 2))
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, NA, x > 2))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, !!!list()))
})

test_that("filter_out() on zero-row, all-NA and zero-column inputs", {
  skip_if_no_gpu()
  df <- f16_df()
  expect_dplyr_both(df[0, ], function(d) dplyr::filter_out(d, x > 2))
  expect_dplyr_both(df[0, ], function(d) dplyr::filter_out(group_by(d, g), x > mean(x)))
  df_na <- tibble::tibble(x = c(NA_real_, NA_real_), y = c(NA, NA))
  expect_dplyr_both(df_na, function(d) dplyr::filter_out(d, x > 0))
  expect_dplyr_both(df_na, function(d) dplyr::filter_out(d, y))

  zero_col <- function(d) select(d, -dplyr::everything())
  expect_dplyr_both(df, function(d) dplyr::filter_out(zero_col(d), TRUE))
  expect_dplyr_both(df, function(d) dplyr::filter_out(zero_col(d), FALSE))
  expect_dplyr_both(tibble::tibble(), function(d) dplyr::filter_out(d, TRUE))
  expect_dplyr_both(tibble::tibble(), function(d) dplyr::filter_out(d, FALSE))
})

# ---------------------------------------------------------------------------
# Grouped, .by, window predicates, across-family, pick, cur_group_id
# ---------------------------------------------------------------------------

test_that("grouped filter_out() evaluates window predicates per group", {
  skip_if_no_gpu()
  df <- f16_df()
  expect_dplyr_both(df, function(d) dplyr::filter_out(group_by(d, g), x > mean(x, na.rm = TRUE)))
  expect_dplyr_native(df, function(d) dplyr::filter_out(group_by(d, g), dplyr::n() > 1))
  expect_dplyr_both(df, function(d) dplyr::filter_out(group_by(d, g), dplyr::row_number() == 1L))
  expect_dplyr_both(df, function(d) dplyr::filter_out(group_by(d, s), x > 1, cumsum(i) > 20L))
  expect_dplyr_native(df, function(d) dplyr::filter_out(group_by(d, g, s), y))
  # .by: same per-group semantics, ungrouped result
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, x > mean(x, na.rm = TRUE), .by = g))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, dplyr::row_number() == 1L, .by = c(g, s)))
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, dplyr::row_number() == 1L, .by = g))
  expect_dplyr_native(df, function(d) dplyr::filter_out(group_by(d, g), x > 2, .preserve = TRUE))
  expect_dplyr_native(df, function(d) filter(group_by(d, g), x > 2, .preserve = TRUE))
  df2 <- tibble::tibble(g = c(1, 1, 2, 1, 2), x = c(5, 10, 1, 2, 3))
  expect_dplyr_both(df2, function(d) dplyr::filter_out(d, x > mean(x), .by = g))
})

test_that("grouped filter_out() keeps the original row order", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 2, 1, 2, 1), time = 5:1, x = 5:1)
  expect_dplyr_both(df, function(d) arrange(dplyr::filter_out(group_by(d, g), x <= 2), time))
  expect_dplyr_both(df, function(d) dplyr::filter_out(arrange(group_by(d, g), time), x <= 2))
})

test_that("if_any(), if_all(), cur_group_id() and pick() inside filter_out()", {
  skip_if_no_gpu()
  df <- tibble::tibble(x1 = 1:10, x2 = c(1:5, 10:6))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, dplyr::if_all(dplyr::starts_with("x"), ~ . > 6)))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, dplyr::if_any(dplyr::starts_with("x"), ~ . > 6)))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, dplyr::if_any(c(x1, x2), ~ .x > 8), x1 > 2))
  expect_dplyr_native(df, function(d) dplyr::filter_out(d, dplyr::if_any(c(x1, x2), ~ .x > 6)))

  dfg <- f16_df()
  expect_dplyr_both(dfg, function(d) dplyr::filter_out(group_by(d, g), dplyr::cur_group_id() == 2L))

  dfp <- tibble::tibble(x = c(1, 2, NA, 3), y = c(2, NA, 5, 3))
  expect_dplyr_both(dfp, function(d) dplyr::filter_out(d, vctrs::vec_detect_complete(dplyr::pick(x, y))))
})

# ---------------------------------------------------------------------------
# CPU fallback routes
# ---------------------------------------------------------------------------

test_that("filter_out() with an expression the IR can't parse falls back correctly", {
  skip_if_no_gpu()
  df <- f16_df()
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, my_gt2(x)))
  # mixed with a GPU-parseable dot: still one AND, then the complement
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, my_gt2(x), y))
  expect_dplyr_both(df, function(d) dplyr::filter_out(group_by(d, g), my_gt2(x)))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, my_gt2(x), .by = g))
})

test_that("filter_out() with a standalone logical vector", {
  skip_if_no_gpu()
  df <- f16_df()
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, c(TRUE, FALSE, NA, TRUE, FALSE, NA)))
  expect_dplyr_both(df, function(d) dplyr::filter_out(d, c(TRUE, FALSE, NA, TRUE, FALSE, NA), x > 1))
})

test_that("a short logical vector is recycled per group (filter and filter_out)", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 1, 2, 2), y = c(1, 2, 3, 4))
  expect_dplyr_both(df, function(d) filter(group_by(d, x), c(TRUE, FALSE)))
  expect_dplyr_both(df, function(d) dplyr::filter_out(group_by(d, x), c(TRUE, FALSE)))
})

# ---------------------------------------------------------------------------
# Lazy pipelines (the optimizer sees the filter_out node)
# ---------------------------------------------------------------------------

test_that("filter_out() composes with other verbs in lazy pipelines", {
  skip_if_no_gpu()
  df <- f16_df()
  expect_dplyr_both(df, function(d) select(dplyr::filter_out(mutate(d, z = x * 2), z > 4), z, s))
  expect_dplyr_both(df, function(d) dplyr::filter_out(filter(d, !is.na(s)), x > 2))
  expect_dplyr_both(df, function(d) filter(dplyr::filter_out(d, x > 4), y))
  expect_dplyr_both(df, function(d) dplyr::filter_out(dplyr::filter_out(d, x > 4), s == "a"))
  expect_dplyr_both(df, function(d) arrange(dplyr::filter_out(d, y), dplyr::desc(x)))
  expect_dplyr_both(df, function(d) summarise(dplyr::filter_out(group_by(d, g), x > 2), n = dplyr::n()),
              arrange_by = "g")
})

test_that("filter_out() after a join keeps the join's NA rows correctly", {
  skip_if_no_gpu()
  df <- f16_df()
  rhs <- tibble::tibble(s = c("a", "b", "z"), w = c(1, NA, 3))
  # predicate on the right-hand column: unmatched rows have w = NA and are kept
  expect_dplyr_both(df, function(d) dplyr::filter_out(left_join(d, table_like(d, rhs), by = "s"), w > 0),
              arrange_by = c("x", "i"))
  expect_dplyr_both(df, function(d) dplyr::filter_out(inner_join(d, table_like(d, rhs), by = "s"), w > 0),
              arrange_by = c("x", "i"))
  # predicate on the left-hand column
  expect_dplyr_both(df, function(d) dplyr::filter_out(left_join(d, table_like(d, rhs), by = "s"), x > 2),
              arrange_by = c("x", "i"))
})

# ---------------------------------------------------------------------------
# Errors and warnings (filter and filter_out)
# ---------------------------------------------------------------------------

test_that("filter() and filter_out() reject matrices with >1 column and >2-dim arrays", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:3)
  for (verb in list(filter, dplyr::filter_out)) {
    oracle_same_error(df, function(d) verb(d, matrix(TRUE, nrow = 3, ncol = 2)), class = "rlang_error")
    oracle_same_error(df, function(d) verb(d, array(TRUE, dim = c(3, 1, 1))), class = "rlang_error")
  }
})

test_that("a 1-column matrix warns (deprecated) and works, ungrouped and grouped", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "warning")
  m <- matrix(c(TRUE, FALSE), nrow = 2)
  df <- tibble::tibble(x = 1:2)
  dfg <- tibble::tibble(x = c(1, 1, 2, 2), y = c(1, 2, 3, 4))
  expect_deprecated_result <- function(filtered, want) {
    expect_warning(out <- collect(filtered), class = "lifecycle_warning_deprecated")
    expect_equal(tibble::as_tibble(dplyr::ungroup(out)), want)
  }
  for (lazy in c(FALSE, TRUE)) {
    t <- tbl_gpu(df, lazy = lazy)
    expect_deprecated_result(filter(t, m), tibble::tibble(x = 1L))
    expect_deprecated_result(dplyr::filter_out(t, m), tibble::tibble(x = 2L))
    tg <- group_by(tbl_gpu(dfg, lazy = lazy), x)
    expect_deprecated_result(filter(tg, m), tibble::tibble(x = c(1, 2), y = c(1, 3)))
    expect_deprecated_result(dplyr::filter_out(tg, m), tibble::tibble(x = c(1, 2), y = c(2, 4)))
  }
})

test_that("filter() and filter_out() reject named inputs and the `by` typo", {
  skip_if_no_gpu()
  df <- f16_df()
  oracle_same_error(df, function(d) filter(d, a = x > 1), class = "rlang_error")
  oracle_same_error(df, function(d) dplyr::filter_out(d, a = x > 1), class = "rlang_error")
  oracle_same_error(df, function(d) dplyr::filter_out(d, by = g), class = "rlang_error")
})

test_that("filter_out() `.by` errors match dplyr", {
  skip_if_no_gpu()
  df <- f16_df()
  oracle_same_error(df, function(d) dplyr::filter_out(group_by(d, g), x > 1, .by = g), class = "rlang_error")
  oracle_same_error(df, function(d) dplyr::filter_out(d, x > 1, .by = g, .preserve = TRUE), class = "rlang_error")
})

test_that("filter_out() and filter() with a non-logical or wrong-size condition error", {
  skip_if_no_gpu()
  df <- f16_df()
  oracle_both_error(df, function(d) dplyr::filter_out(d, x))
  oracle_both_error(df, function(d) dplyr::filter_out(d, c(TRUE, FALSE)))
  # a non-logical window condition
  df <- tibble::tibble(g = c(1, 1, 2, 2), x = c(1, 0, -1, NA))
  oracle_both_error(df, function(d) dplyr::filter_out(d, cumsum(x)))
  oracle_both_error(df, function(d) dplyr::filter_out(group_by(d, g), mean(x)))
  oracle_both_error(df, function(d) dplyr::filter_out(group_by(d, g), dplyr::n()))
  oracle_both_error(df, function(d) filter(d, cumsum(x)))
  oracle_both_error(df, function(d) filter(group_by(d, g), dplyr::n()))
})
