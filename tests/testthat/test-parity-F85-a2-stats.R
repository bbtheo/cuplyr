# F85: what is pushed (INT32, INT64, Date, POSIXct) against the footers that lost
# rows on other types: deprecated min/max fields, missing or one-sided
# statistics, no null count, no statistics, timestamp unit and isAdjustedToUTC.
# Strings are not pushed.
#
# Every fixture holds a known frame. Those named *_stats have patched footers
# (hand-written from an arrow file). Each test compares against dplyr on that
# frame, with pushdown on, off, and eagerly.

stats_ids <- function(path, q, push, lazy = TRUE) {
  withr::with_options(list(cuplyr.parquet_pushdown = push),
                      collect(filter(read_parquet_gpu(path, lazy = lazy), !!q))$id)
}

# The row set of `q` by every route. Returns what the pushing route read.
expect_stats_rows <- function(path, oracle, q, info) {
  want <- dplyr::filter(oracle, !!q)$id
  parquet_last_read(reset = TRUE)
  on <- stats_ids(path, q, TRUE)
  read <- parquet_last_read()
  expect_identical(on, want, info = paste(info, "pushdown on"))
  expect_identical(stats_ids(path, q, FALSE), want, info = paste(info, "pushdown off"))
  expect_identical(stats_ids(path, q, TRUE, lazy = FALSE), want, info = paste(info, "eager"))
  read
}

stats_audit_preds <- function() {
  rlang::exprs(
    int_eq_low = i == 3L, int_eq_high = i == 11L, int_eq_absent = i == 7L,
    int_lt = i < 3L, int_le = i <= 3L, int_gt = i > 3L,
    int_ge = i >= 10L, int_ne = i != 1L, int_flip = 5L > i,
    int_not_na = !is.na(i),
    i64_eq = k == !!pq33_k(11), i64_lt = k < !!pq33_k(3), i64_ge = k >= !!pq33_k(10),
    i64_ne = k != !!pq33_k(1), i64_not_na = !is.na(k),
    date_eq = dt == !!pq33_dt(10), date_lt = dt < !!pq33_dt(2), date_ge = dt >= !!pq33_dt(9),
    date_ne = dt != !!pq33_dt(0),
    ts_eq = ts == !!pq33_ts(10), ts_lt = ts < !!pq33_ts(2), ts_ge = ts >= !!pq33_ts(9),
    ts_ne = ts != !!pq33_ts(0)
  )
}

# Every filter of stats_audit_preds() on a copy of pq33_df(): dplyr's rows, and
# the reader was given the filter. Returns what each of the reads did.
expect_audit_rows <- function(file) {
  preds <- stats_audit_preds()
  lapply(rlang::set_names(names(preds)), function(nm) {
    read <- expect_stats_rows(pq_fixture(file), pq33_df(), preds[[nm]], nm)
    expect_gt(length(read$predicates), 0L)
    read
  })
}

# The types whose statistics made the reader skip a row group
skipped_types <- function(reads) {
  skips <- vapply(reads, function(r) isTRUE(r$row_groups_after_stats < r$row_groups_total), logical(1))
  unique(sub("_.*", "", names(reads)[skips]))
}

test_that("a string comparison is never decided by the reader", {
  skip_if_no_gpu()
  path <- pq_fixture("deprecated_string_stats.parquet")
  oracle <- tibble::tibble(id = 1:6, s = c("a", "é", "c", "k", "m", "z"))
  preds <- rlang::exprs(s == "a", s == "é", s == "c", s == "k", s == "z", s == "b", s != "a", "a" == s)
  for (q in preds) {
    read <- expect_stats_rows(path, oracle, q, rlang::expr_text(q))
    expect_length(read$predicates, 0L)
    expect_true(is.na(read$row_groups_after_stats))
  }
})

test_that("integer, Date and POSIXct filters keep their rows on footers with only the deprecated min and max", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  reads <- expect_audit_rows("deprecated_fixed_stats.parquet")
  # the reader really used these statistics on every type, so the row sets above mean something
  expect_setequal(skipped_types(reads), c("int", "i64", "date", "ts"))
})

test_that("integer, Date and POSIXct filters keep their rows on footers with no null count", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  reads <- expect_audit_rows("no_null_count_stats.parquet")
  expect_setequal(skipped_types(reads), c("int", "i64", "date", "ts"))
})

test_that("integer, Date and POSIXct filters keep their rows when a row group has only one bound or none", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  expect_audit_rows("partial_bound_stats.parquet")
})

test_that("integer, Date and POSIXct filters keep their rows on a file with no statistics", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  for (read in expect_audit_rows("no_stats.parquet")) {
    expect_identical(as.integer(read$row_groups_after_stats), as.integer(read$row_groups_total))
  }
})

test_that("a timestamp with isAdjustedToUTC = false compares by its stored value", {
  skip_if_no_gpu()
  path <- pq_fixture("ts_unadjusted_stats.parquet")
  t0 <- as.POSIXct("2021-03-04 05:06:00", tz = "UTC")
  oracle <- tibble::tibble(id = 1:6, ts = t0 + c(0, 1, 2, 10, 11, 12))
  for (q in rlang::exprs(ts >= !!(t0 + 10), ts == !!(t0 + 11), ts < !!(t0 + 2), ts != !!(t0 + 1))) {
    read <- expect_stats_rows(path, oracle, q, rlang::expr_text(q))
    expect_length(read$predicates, 1L)
  }
  read <- expect_stats_rows(path, oracle, rlang::expr(ts >= !!(t0 + 10)), "skip")
  expect_lt(read$row_groups_after_stats, read$row_groups_total)
})

test_that("columns read through a cast keep their rows and are not given to the reader", {
  skip_if_no_gpu()
  t0 <- as.POSIXct("2021-03-04 05:06:00", tz = "UTC")
  ts_frame <- tibble::tibble(id = 1:6, ts = t0 + c(0, 1, 2, 10, 11, 12))
  ts_preds <- rlang::exprs(ts >= !!(t0 + 10), ts == !!(t0 + 11), ts < !!(t0 + 2))
  for (file in c("ts_int96.parquet", "ts_millis_stats.parquet")) {
    for (q in ts_preds) {
      read <- expect_stats_rows(pq_fixture(file), ts_frame, q, paste(file, rlang::expr_text(q)))
      expect_length(read$predicates, 0L)
    }
  }
  # unsigned statistics cross the signed range: 3e9 reads negative as an INT32
  u_frame <- tibble::tibble(id = 1:6, u = c(1, 2, 3e9, 3.1e9, 3.2e9, 5))
  for (q in rlang::exprs(u > 2e9, u == 3e9, u < 2e9, u >= 3.1e9)) {
    read <- expect_stats_rows(pq_fixture("uint32_stats.parquet"), u_frame, q, rlang::expr_text(q))
    expect_length(read$predicates, 0L)
  }
})
