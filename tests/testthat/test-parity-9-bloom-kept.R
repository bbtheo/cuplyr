# The row groups a read decodes (#9): gpu_parquet_row_groups_kept() applies
# libcudf's bloom filter stage after the statistics, as read_parquet() does, so
# the sizes streaming counts are the row groups the read really decodes.

b9_scan_atoms <- function(q) {
  node <- optimize_ast(q$lazy_ops)
  while (!identical(node$type, "source")) node <- node$input
  scan <- node$scan
  list(paths = scan$paths,
       atoms = unlist(lapply(scan$predicates, `[[`, "atoms"), recursive = FALSE, use.names = FALSE))
}

test_that("the kept row groups are the ones the read decodes, on a file with bloom filters", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  scan <- read_parquet_gpu(test_path("fixtures", "parquet-bloom", "duckdb_bloom_types.parquet"), lazy = TRUE)
  cases <- list(
    list("i", -3L), list("i", 0L), list("i", 1L), list("i", 2L), list("i", 7L), list("i", 1000L),
    list("i64", bit64::as.integer64("2147483648")), list("i64", bit64::as.integer64("1")),
    list("i64", bit64::as.integer64("-5")),
    list("dt", as.Date("2020-01-01")), list("dt", as.Date("2021-02-04")),
    list("ts", as.POSIXct("2021-03-04 05:06:07", tz = "UTC")), list("ts", as.POSIXct("2021-03-05 05:06:07", tz = "UTC"))
  )
  by_bloom <- 0L
  for (case in cases) {
    pred <- rlang::expr(!!rlang::sym(case[[1L]]) == !!case[[2L]])
    q <- filter(scan, !!pred)
    pa <- b9_scan_atoms(q)
    expect_gt(length(pa$atoms), 0L)
    kept <- gpu_parquet_row_groups_kept(pa$paths, pa$atoms)[[1L]]
    r <- pq_run(q)
    after_stats <- r$read$row_groups_after_stats
    after_bloom <- r$read$row_groups_after_bloom
    want <- if (is.na(after_bloom)) after_stats else after_bloom
    expect_length(kept, want)
    if (!is.na(after_bloom) && after_bloom < after_stats) by_bloom <- by_bloom + 1L
  }
  # (the bloom stage drops row groups the statistics keep, so a miss shows)
  expect_gt(by_bloom, 0L)
})

test_that("a pushed == keeps the row groups whose bloom filters have the value", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  n <- 20480L
  i <- seq_len(n)
  # 10 row groups of 2048 rows: every row group's range of `k` holds 1007, only
  # the 8th has it
  df <- data.frame(id = i, k = (i %% 100L) * 20L + (i - 1L) %/% 2048L, m = i %% 50L)
  path <- withr::local_tempfile(fileext = ".parquet")
  con <- DBI::dbConnect(duckdb::duckdb())
  DBI::dbExecute(con, "SET preserve_insertion_order = true")
  duckdb::duckdb_register(con, "b9", df)
  DBI::dbExecute(con, sprintf("COPY b9 TO '%s' (FORMAT PARQUET, ROW_GROUP_SIZE 2048)", path))
  duckdb::duckdb_unregister(con, "b9")
  DBI::dbDisconnect(con, shutdown = TRUE)
  scan <- read_parquet_gpu(path, lazy = TRUE)
  kept <- function(pred) {
    pa <- b9_scan_atoms(filter(scan, !!pred))
    gpu_parquet_row_groups_kept(pa$paths, pa$atoms)[[1L]]
  }
  expect_identical(kept(rlang::expr(k == 1007L)), 7L)
  expect_identical(kept(rlang::expr(k == 1010L)), integer())
  # a value every row group has
  expect_identical(kept(rlang::expr(m == 7L)), 0:9)
  # statistics alone, no bloom filter to ask
  expect_identical(kept(rlang::expr(id > 18000L)), 8:9)
  # nothing pushed: every row group
  expect_identical(gpu_parquet_row_groups_kept(path, list())[[1L]], 0:9)
  # the sizes streaming counts follow
  sc <- optimize_ast(filter(scan, k == 1007L)$lazy_ops)
  while (!identical(sc$type, "source")) sc <- sc$input
  est <- stream_estimate(sc$scan)
  expect_length(est$hi, 10L)
  expect_identical(stream_prune(sc$scan, est)$index, 7L)
})
