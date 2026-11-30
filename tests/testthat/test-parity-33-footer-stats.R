# #33: footer statistics are checked before a filter is pushed into a parquet
# scan. A column whose statistics are malformed (a fixed-width min or max of the
# wrong length) or untrustworthy (a min above its max) is filtered after the
# read, as without pushdown; the other columns of the same file are still
# pushed.
#
# The fixtures are arrow-written copies of the audit frame of
# test-parity-F85-a2-stats.R (three row groups of three rows) with patched
# footers:
#   malformed_empty_stats       `i`, row group 1: zero-byte min_value/max_value
#   malformed_deprecated_stats  only the deprecated min/max; `i`, row group 1: zero bytes
#   malformed_short_stats       i, k, dt, ts, row group 1: half-width min_value/max_value
#   malformed_long_stats        i, k, dt, ts, row group 1: double-width min_value/max_value
#   inverted_stats              i, k, dt, ts, row group 2: min and max swapped
# A zero-byte statistic used to crash R inside libcudf's reader, so every read
# of these files with pushdown on runs in a child process: a crash fails the
# test, not the suite.

pq33_df <- function() {
  t0 <- as.POSIXct("2021-03-04 05:06:00", tz = "UTC")
  tibble::tibble(
    id = 1:9,
    i = c(1L, NA, 3L, 10L, 11L, 12L, NA, NA, NA),
    k = bit64::as.integer64(c(1, NA, 3, 10, 11, 12, NA, NA, NA)) + bit64::as.integer64("1099511627776"),
    dt = as.Date("2020-01-01") + c(0, NA, 2, 9, 10, 11, NA, NA, NA),
    ts = t0 + c(0, NA, 2, 9, 10, 11, NA, NA, NA)
  )
}
pq33_k <- function(v) bit64::as.integer64("1099511627776") + bit64::as.integer64(v)
pq33_dt <- function(v) as.Date("2020-01-01") + v
pq33_ts <- function(v) as.POSIXct("2021-03-04 05:06:00", tz = "UTC") + v

# A case: the files read, the filter conjuncts, the columns whose conjuncts the
# reader must be given (`pushed`) and whether row groups must be skipped.
pq33_case <- function(files, ..., pushed = character(), skips = FALSE) {
  list(paths = normalizePath(vapply(files, pq_fixture, ""), mustWork = TRUE),
       n_files = length(files), q = rlang::exprs(...), pushed = pushed, skips = skips)
}

# Run every case in one child process: lazy with pushdown on, lazy with
# pushdown off and eager, each with what the reader was asked. Returns NULL
# (after a failed expectation) if the child died.
pq33_run_in_child <- function(cases) {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = TRUE)
  res <- tryCatch(
    gpu_child_r(
      function(root, load, cases) {
        load(root)
        run <- function(cs, lazy, push) {
          withr::with_options(list(cuplyr.parquet_pushdown = push), {
            parquet_last_read(reset = TRUE)
            out <- tryCatch(
              list(ids = collect(dplyr::filter(read_parquet_gpu(cs$paths, lazy = lazy), !!!cs$q))$id),
              error = function(e) list(error = paste(class(e)[[1L]], conditionMessage(e)))
            )
            out$read <- parquet_last_read()
            out
          })
        }
        lapply(cases, function(cs) {
          list(on = run(cs, TRUE, TRUE), off = run(cs, TRUE, FALSE), eager = run(cs, FALSE, TRUE))
        })
      },
      args = list(root = root, load = cuplyr_child_loader(), cases = cases)
    ),
    error = function(e) e
  )
  if (inherits(res, "error")) {
    fail(paste("the child R process reading the fixtures died:", conditionMessage(res)))
    return(NULL)
  }
  res
}

# The columns of the pushed conjunct texts ("i > 5", "!is.na(i)").
pq33_pred_cols <- function(texts) {
  sub("^!is\\.na\\((.*)\\)$", "\\1", sub(" .*$", "", texts))
}

pq33_expect_cases <- function(cases) {
  got <- pq33_run_in_child(cases)
  if (is.null(got)) return(invisible())
  oracle <- pq33_df()
  for (j in seq_along(cases)) {
    cs <- cases[[j]]
    info <- paste(paste(basename(cs$paths), collapse = "+"), "/",
                  paste(vapply(cs$q, rlang::expr_text, ""), collapse = ", "))
    frame <- do.call(rbind, rep(list(oracle), cs$n_files))
    want <- dplyr::filter(frame, !!!cs$q)$id
    for (route in c("on", "off", "eager")) {
      r <- got[[j]][[route]]
      expect_null(r$error, info = paste(info, route))
      expect_identical(r$ids, want, info = paste(info, route))
    }
    read <- got[[j]]$on$read
    expect_identical(sort(unique(pq33_pred_cols(read$predicates))), sort(cs$pushed), info = paste(info, "pushed"))
    if (cs$skips) {
      expect_lt(read$row_groups_after_stats, read$row_groups_total, label = paste(info, "row groups after stats"))
    }
  }
}

test_that("a zero-byte footer statistic doesn't crash a pushed filter, and its column is filtered after the read", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  e <- "malformed_empty_stats.parquet"
  dep <- "malformed_deprecated_stats.parquet"
  pq33_expect_cases(list(
    pq33_case(e, i > 0L),
    pq33_case(e, i == 3L),
    pq33_case(e, i < 5L),
    pq33_case(e, !is.na(i)),
    pq33_case(e, 5L > i),
    # the other columns of the file keep their pushdown
    pq33_case(e, k >= !!pq33_k(10), pushed = "k", skips = TRUE),
    pq33_case(e, id > 6L, pushed = "id", skips = TRUE),
    pq33_case(e, dt < !!pq33_dt(2), pushed = "dt", skips = TRUE),
    # (a filter with a conjunct left above runs whole above the scan; the
    # pushable conjunct is still given to the reader)
    pq33_case(e, i > 0L, k >= !!pq33_k(10), pushed = "k", skips = TRUE),
    # the deprecated min/max fields are checked the same way
    pq33_case(dep, i > 0L),
    pq33_case(dep, i == 11L),
    pq33_case(dep, ts >= !!pq33_ts(9), pushed = "ts", skips = TRUE)
  ))
})

test_that("short and over-long fixed-width statistics keep every column's rows", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  cases <- list()
  for (f in c("malformed_short_stats.parquet", "malformed_long_stats.parquet")) {
    cases <- c(cases, list(
      pq33_case(f, i > 5L),
      pq33_case(f, i == 3L),
      pq33_case(f, k == !!pq33_k(11)),
      pq33_case(f, k < !!pq33_k(3)),
      pq33_case(f, dt < !!pq33_dt(2)),
      pq33_case(f, dt != !!pq33_dt(0)),
      pq33_case(f, ts >= !!pq33_ts(9)),
      pq33_case(f, !is.na(k)),
      pq33_case(f, id > 6L, pushed = "id", skips = TRUE)
    ))
  }
  pq33_expect_cases(cases)
})

test_that("a row group whose min is above its max is not skipped from those statistics", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  f <- "inverted_stats.parquet"
  # row group 2 holds 10, 11, 12 with min 12 and max 10 in its footer: a reader
  # trusting them skips it for each of these and loses its rows
  pq33_expect_cases(list(
    pq33_case(f, i == 11L),
    pq33_case(f, i >= 11L),
    pq33_case(f, i <= 10L),
    pq33_case(f, k == !!pq33_k(11)),
    pq33_case(f, k > !!pq33_k(11)),
    pq33_case(f, dt >= !!pq33_dt(10)),
    pq33_case(f, ts == !!pq33_ts(10)),
    pq33_case(f, ts < !!pq33_ts(10)),
    pq33_case(f, id > 6L, pushed = "id", skips = TRUE)
  ))
})

test_that("a column is filtered after the read when any of the files read has bad statistics for it", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  good <- "no_null_count_stats.parquet"
  pq33_expect_cases(list(
    pq33_case(c(good, "malformed_short_stats.parquet"), i > 5L),
    pq33_case(c("inverted_stats.parquet", good), k == !!pq33_k(11)),
    pq33_case(c(good, "malformed_empty_stats.parquet"), i == 3L),
    pq33_case(c(good, "malformed_empty_stats.parquet"), k >= !!pq33_k(10), pushed = "k", skips = TRUE),
    pq33_case(c(good, "inverted_stats.parquet"), id > 6L, pushed = "id", skips = TRUE)
  ))
})

test_that("a file whose statistics went bad after it was opened is not read with a pushed filter", {
  skip_if_no_gpu()
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = TRUE)
  good <- normalizePath(pq_fixture("deprecated_fixed_stats.parquet"), mustWork = TRUE)
  bad <- normalizePath(pq_fixture("malformed_empty_stats.parquet"), mustWork = TRUE)
  res <- tryCatch(
    gpu_child_r(
      function(root, load, good, bad) {
        load(root)
        tmp <- tempfile(fileext = ".parquet")
        file.copy(good, tmp)
        pushed <- dplyr::filter(read_parquet_gpu(tmp, lazy = TRUE), i > 5L)
        other <- dplyr::filter(read_parquet_gpu(tmp, lazy = TRUE), id > 6L)
        off <- withr::with_options(list(cuplyr.parquet_pushdown = FALSE),
                                   dplyr::filter(read_parquet_gpu(tmp, lazy = TRUE), i > 5L))
        file.copy(bad, tmp, overwrite = TRUE)
        err <- tryCatch({
          collect(pushed)
          NULL
        }, error = function(e) class(e))
        list(err = err,
             other = collect(other)$id,
             off = withr::with_options(list(cuplyr.parquet_pushdown = FALSE), collect(off)$id))
      },
      args = list(root = root, load = cuplyr_child_loader(), good = good, bad = bad)
    ),
    error = function(e) e
  )
  if (inherits(res, "error")) {
    fail(paste("the child R process died:", conditionMessage(res)))
    return(invisible())
  }
  expect_true("cuplyr_error_parquet_schema_changed" %in% res$err)
  expect_identical(res$other, 7:9)
  expect_identical(res$off, 4:6)
})

# ---------------------------------------------------------------------------
# The footer pass itself
# ---------------------------------------------------------------------------

# The thrift FileMetaData bytes of a parquet file (no length, no magic).
pq33_footer <- function(path) {
  rw <- readBin(path, "raw", n = file.size(path))
  n <- length(rw)
  flen <- readBin(rw[(n - 7L):(n - 4L)], "integer", size = 4L, endian = "little")
  rw[(n - 7L - flen):(n - 8L)]
}

test_that("the footer pass names the columns with malformed or inverted statistics, and only those", {
  skip_if_no_gpu()
  want <- list(
    malformed_empty_stats.parquet = "i",
    malformed_deprecated_stats.parquet = "i",
    malformed_short_stats.parquet = c("i", "k", "dt", "ts"),
    malformed_long_stats.parquet = c("i", "k", "dt", "ts"),
    inverted_stats.parquet = c("i", "k", "dt", "ts"),
    deprecated_fixed_stats.parquet = character(),
    no_null_count_stats.parquet = character(),
    partial_bound_stats.parquet = character(),
    no_stats.parquet = character(),
    ts_unadjusted_stats.parquet = character(),
    ts_int96.parquet = character(),
    duckdb_zero_bloom.parquet = character()
  )
  for (f in names(want)) {
    got <- parquet_stats_untrusted(pq33_footer(pq_fixture(f)))
    expect_identical(got$parsed, TRUE, info = f)
    expect_identical(sort(got$columns), sort(want[[f]]), info = f)
    # the probe hands it to the scan
    expect_identical(sort(gpu_parquet_probe(normalizePath(pq_fixture(f)))[[1L]]$stats_bad), sort(want[[f]]), info = f)
  }
  # a file cuplyr wrote, with NA, NaN, infinities, strings and a factor
  path <- pq_write(pq_sem_df(), row_group_size = 4L)
  got <- parquet_stats_untrusted(pq33_footer(path))
  expect_identical(got$parsed, TRUE)
  expect_identical(got$columns, character())
})

test_that("a footer the pass can't parse leaves every column untrusted, without a crash", {
  skip_if_no_gpu()
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = TRUE)
  footers <- lapply(c("malformed_empty_stats.parquet", "no_null_count_stats.parquet",
                      "duckdb_zero_bloom.parquet", "arrow_types.parquet"),
                    function(f) pq33_footer(pq_fixture(f)))
  res <- tryCatch(
    gpu_child_r(
      function(root, load, footers) {
        load(root)
        set.seed(33)
        out <- list()
        for (ft in footers) {
          n <- length(ft)
          prefixes <- c(list(raw(0), ft[1L], ft[seq_len(n %/% 2L)], ft[-n]),
                        lapply(sample.int(n - 1L, 40L), function(cut) ft[seq_len(cut)]))
          variants <- c(
            prefixes,
            lapply(1:60, function(r) {
              x <- ft
              at <- sample.int(n, sample.int(4L, 1L))
              x[at] <- as.raw(sample.int(256L, length(at), replace = TRUE) - 1L)
              x
            }),
            list(c(ft, as.raw(rep(0xFF, 64L))), as.raw(rep(0x19, 4096L)), as.raw(rep(0xFC, 4096L)))
          )
          for (v in variants) {
            g <- parquet_stats_untrusted(v)
            ok <- is.list(g) && is.logical(g$parsed) && length(g$parsed) == 1L && !is.na(g$parsed) &&
              is.character(g$columns) && !anyNA(g$columns)
            out[[length(out) + 1L]] <- list(ok = ok, parsed = isTRUE(g$parsed),
                                            prefix = length(v) < n && identical(v, ft[seq_along(v)]))
          }
        }
        out
      },
      args = list(root = root, load = cuplyr_child_loader(), footers = footers)
    ),
    error = function(e) e
  )
  if (inherits(res, "error")) {
    fail(paste("the child R process died:", conditionMessage(res)))
    return(invisible())
  }
  expect_true(all(vapply(res, `[[`, logical(1), "ok")))
  # a footer cut short never parses: FileMetaData ends with its stop byte
  prefix <- vapply(res, `[[`, logical(1), "prefix")
  expect_gt(sum(prefix), 40L)
  expect_false(any(vapply(res[prefix], `[[`, logical(1), "parsed")))
  expect_identical(parquet_stats_untrusted(raw(0))$parsed, FALSE)
  expect_identical(parquet_stats_untrusted(pq33_footer(pq_fixture("no_stats.parquet"))[1:10])$parsed, FALSE)
})

test_that("a file with sound statistics keeps its pushdown and row-group skipping", {
  skip_if_no_gpu()
  df <- tibble::tibble(id = 1:400, i = rep(c(1L, NA, 50L, 99L), 100L), g = rep(c("a", "b"), 200L))
  path <- pq_write(df, row_group_size = 100L)
  r <- pq_run(dplyr::filter(read_parquet_gpu(path, lazy = TRUE), id > 350L))
  expect_identical(r$result$id, 351:400)
  expect_length(r$read$predicates, 1L)
  expect_identical(as.integer(r$read$row_groups_after_stats), 1L)
  expect_identical(as.integer(r$read$row_groups_total), 4L)
})

# ---------------------------------------------------------------------------
# The bounds the reader actually uses (added after the first review)
# ---------------------------------------------------------------------------
# libcudf takes each bound on its own: min_value else the deprecated min, and
# max_value else the deprecated max; it finds a column's chunk by its
# path_in_schema; and it types a column from its LogicalType when it has one.
# More fixtures, each with row group 2 (10, 11, 12) inverted:
#   inverted_cross_min_stats   min_value = 12, deprecated max = 10 (i, k, dt, ts)
#   inverted_cross_max_stats   deprecated min = 12, max_value = 10 (i, k, dt, ts)
#   inverted_deprecated_stats  only the deprecated min = 12, max = 10 (i, k, dt, ts)
#   annotated_unsigned_stats   `i`: ConvertedType UINT_32 but LogicalType INTEGER(32, signed)
#   swapped_path_stats         `dt`'s chunk inverted, then path_in_schema swapped
#                              between the `id` and `dt` chunks

test_that("a min above its max is caught across the current and the deprecated statistics fields", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  cases <- list()
  for (f in c("inverted_cross_min_stats.parquet", "inverted_cross_max_stats.parquet",
              "inverted_deprecated_stats.parquet")) {
    cases <- c(cases, list(
      pq33_case(f, i == 11L),
      pq33_case(f, i >= 11L),
      pq33_case(f, i > 10L),
      pq33_case(f, i <= 10L),
      pq33_case(f, k == !!pq33_k(11)),
      pq33_case(f, dt >= !!pq33_dt(10)),
      pq33_case(f, ts == !!pq33_ts(10)),
      pq33_case(f, id > 6L, pushed = "id", skips = TRUE)
    ))
  }
  pq33_expect_cases(cases)
})

test_that("a signed INT32 column's statistics are checked whatever its ConvertedType says", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  f <- "annotated_unsigned_stats.parquet"
  expect_identical(gpu_parquet_probe(normalizePath(pq_fixture(f)))[[1L]]$types[[2L]], "INT32")
  pq33_expect_cases(list(
    pq33_case(f, i == 11L),
    pq33_case(f, i >= 11L),
    pq33_case(f, i <= 10L),
    pq33_case(f, k == !!pq33_k(11), pushed = "k", skips = TRUE)
  ))
})

test_that("statistics are judged on the chunk the reader takes for the column", {
  skip_if_no_gpu()
  f <- "swapped_path_stats.parquet"
  # the reader takes the chunk labelled `id` (dt's values, row group 2 inverted)
  expect_true("id" %in% gpu_parquet_probe(normalizePath(pq_fixture(f)))[[1L]]$stats_bad)
  cases <- list(
    pq33_case(f, id == 18272L), pq33_case(f, id >= 18272L), pq33_case(f, id < 18272L),
    pq33_case(f, id > 0L)
  )
  got <- pq33_run_in_child(cases)
  if (is.null(got)) return(invisible())
  for (j in seq_along(cases)) {
    info <- rlang::expr_text(cases[[j]]$q[[1L]])
    for (route in c("on", "off", "eager")) expect_null(got[[j]][[route]]$error, info = paste(info, route))
    expect_identical(got[[j]]$on$ids, got[[j]]$off$ids, info = info)
    expect_identical(got[[j]]$on$ids, got[[j]]$eager$ids, info = info)
    expect_false("id" %in% pq33_pred_cols(got[[j]]$on$read$predicates), info = info)
  }
  # the rows of row group 2 are found (2020-01-11 is day 18272)
  expect_identical(got[[1L]]$off$ids, 18272L)
})

test_that("the footer pass names the columns of the later fixtures", {
  skip_if_no_gpu()
  want <- list(
    inverted_cross_min_stats.parquet = c("i", "k", "dt", "ts"),
    inverted_cross_max_stats.parquet = c("i", "k", "dt", "ts"),
    inverted_deprecated_stats.parquet = c("i", "k", "dt", "ts"),
    annotated_unsigned_stats.parquet = "i"
  )
  for (f in names(want)) {
    got <- parquet_stats_untrusted(pq33_footer(pq_fixture(f)))
    expect_identical(got$parsed, TRUE, info = f)
    expect_identical(sort(got$columns), sort(want[[f]]), info = f)
  }
})

# ---------------------------------------------------------------------------
# Null counts (added after the second review)
# ---------------------------------------------------------------------------
# The reader also skips a row group whose null_count equals its num_values (all
# null) for every pushed comparison, and stops the read when null_count is
# above num_values. Row group 2 (10, 11, 12, no nulls) of:
#   nullcount_all_stats   i, k, dt, ts: null_count 3 = num_values, bounds present
#   nullcount_over_stats  i: null_count 4 > num_values 3

test_that("a null count that contradicts the chunk's values or bounds keeps its column above the scan", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  a <- "nullcount_all_stats.parquet"
  o <- "nullcount_over_stats.parquet"
  pq33_expect_cases(list(
    pq33_case(a, i == 11L),
    pq33_case(a, i >= 11L),
    pq33_case(a, i > 5L),
    pq33_case(a, i <= 10L),
    pq33_case(a, !is.na(i)),
    pq33_case(a, k == !!pq33_k(11)),
    pq33_case(a, !is.na(k)),
    pq33_case(a, dt == !!pq33_dt(10)),
    pq33_case(a, ts == !!pq33_ts(10)),
    pq33_case(a, id > 6L, pushed = "id", skips = TRUE),
    pq33_case(o, i == 11L),
    pq33_case(o, i > 5L),
    pq33_case(o, k >= !!pq33_k(10), pushed = "k", skips = TRUE),
    pq33_case(o, id > 6L, pushed = "id", skips = TRUE)
  ))
  for (f in c(a, o)) {
    got <- parquet_stats_untrusted(pq33_footer(pq_fixture(f)))
    expect_identical(got$parsed, TRUE, info = f)
    expect_identical(sort(got$columns), sort(if (f == a) c("i", "k", "dt", "ts") else "i"), info = f)
  }
})

test_that("nothing is pushed into a read of several files when one footer doesn't parse", {
  skip_if_no_gpu()
  files <- c("no_null_count_stats.parquet", "swapped_path_stats.parquet")
  cases <- list(pq33_case(files, id > 6L), pq33_case(files, i >= 10L))
  got <- pq33_run_in_child(cases)
  if (is.null(got)) return(invisible())
  for (j in seq_along(cases)) {
    info <- rlang::expr_text(cases[[j]]$q[[1L]])
    for (route in c("on", "off", "eager")) expect_null(got[[j]][[route]]$error, info = paste(info, route))
    expect_identical(got[[j]]$on$ids, got[[j]]$off$ids, info = info)
    expect_identical(got[[j]]$on$ids, got[[j]]$eager$ids, info = info)
    expect_length(got[[j]]$on$read$predicates, 0L)
  }
  # the first file's rows and the second's (whose `id` chunk holds day counts)
  expect_identical(got[[1L]]$off$ids, c(7:9, 18262L, 18264L, 18271L, 18272L, 18273L))
})

# ---------------------------------------------------------------------------
# A row group that lists its chunks twice (added after the third review)
# ---------------------------------------------------------------------------
# libcudf reads a second `columns` list of a row group into the chunks the first
# one filled, keeping every field the second copy lacks. Row group 2 of:
#   dup_columns_bounds_stats     copy 1 {max_value = one below the min}, copy 2 {min_value}
#   dup_columns_nullcount_stats  copy 1 {null_count 3 = num_values}, copy 2 {min_value, max_value}
# on i, k, dt, ts. Each copy alone is consistent; merged, they skip row group 2.

test_that("a row group listing its chunks twice is judged as the reader merges it", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  cases <- list()
  for (f in c("dup_columns_bounds_stats.parquet", "dup_columns_nullcount_stats.parquet")) {
    expect_true(all(c("i", "k", "dt", "ts") %in% gpu_parquet_probe(normalizePath(pq_fixture(f)))[[1L]]$stats_bad),
                info = f)
    cases <- c(cases, list(
      pq33_case(f, i == 11L),
      pq33_case(f, i >= 11L),
      pq33_case(f, i > 9L),
      pq33_case(f, i <= 10L),
      pq33_case(f, !is.na(i)),
      pq33_case(f, k == !!pq33_k(11)),
      pq33_case(f, dt >= !!pq33_dt(10)),
      pq33_case(f, ts == !!pq33_ts(10))
    ))
  }
  pq33_expect_cases(cases)
})
