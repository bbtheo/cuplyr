# Performance-regression benchmarks: wall-clock time against a recorded baseline,
# never values (see helper-perf.R for the harness). Opt-in and machine-specific:
# skipped unless CUPLYR_PERF=1; run them with tools/perf, whose build is optimized
# (expect_no_perf_regression() refuses a -O0 one). The merge queue ratchets the
# baseline after a passing gate.
#
# Each benchmark is one `test_that("perf: <id>")`: the gate reads the ids from
# this file.
#
# `calibration` names the probe that scales a timing: "kernel" for a call bound by
# compute, "transfer" for one bound by the copy to or from the host. Probes are
# measured once per process, at the first benchmark that uses each. The transfer
# probe widens thresholds, so run the whole file, as the gate does, when
# comparing numbers with gate logs.
#
# A body that ends in gpu_sync() is not collected: the call takes a few ms and the
# copy to the host would drown it. Dozens of downloads early in the file also
# shifted the later download-heavy benchmarks (join_left, transfer_download_1e7).

# Force GPU clocks out of idle before the first benchmark (see perf_warm_gpu()).
if (identical(Sys.getenv("CUPLYR_PERF"), "1") && has_gpu()) {
  perf_warm_gpu()
}

# --- shared data ----------------------------------------------------------------

perf_big_df <- local({
  set.seed(20260726)
  n <- 1e6
  data.frame(
    id = sample.int(5000L, n, replace = TRUE),
    x = runif(n),
    y = runif(n),
    z = rnorm(n),
    grp = sample(paste0("g", seq_len(20)), n, replace = TRUE),
    stringsAsFactors = FALSE
  )
})

perf_join_probe_df <- local({
  set.seed(20260727)
  n <- 5e4
  data.frame(
    id = sample.int(5000L, n, replace = TRUE),
    w = runif(n)
  )
})

# For join_by(id >= id2): only the ~2% of perf_big_df's rows with id >= 4901 match,
# ~50 rows each, so the output is ~1e6 rows. A probe over all of 1:5000 would fan
# out to ~1e8.
perf_join_nonequi_probe_df <- local({
  data.frame(
    id2 = 4901:5000,
    w2 = runif(100)
  )
})

# --- filter() -------------------------------------------------------------------

test_that("perf: filter_chain_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("filter_chain_eager", function() {
    gpu_df |>
      dplyr::filter(x > 0.25, y <= 0.9, z > 0.1) |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: filter_chain_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("filter_chain_lazy", function() {
    gpu_df |>
      dplyr::filter(x > 0.25, y <= 0.9, z > 0.1) |>
      collect()
  }, calibration = "kernel")
})

# --- mutate() -------------------------------------------------------------------

test_that("perf: mutate_chain_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("mutate_chain_eager", function() {
    gpu_df |>
      dplyr::mutate(a = x + y, b = a * 2, c = b - z) |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: mutate_chain_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("mutate_chain_lazy", function() {
    gpu_df |>
      dplyr::mutate(a = x + y, b = a * 2, c = b - z) |>
      collect()
  }, calibration = "kernel")
})

# --- select() -------------------------------------------------------------------

test_that("perf: select_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("select_eager", function() {
    gpu_df |>
      dplyr::select(id, x, grp) |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: select_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("select_lazy", function() {
    gpu_df |>
      dplyr::select(id, x, grp) |>
      collect()
  }, calibration = "kernel")
})

# --- arrange() - multi-key with desc() and ties ---------------------------------

test_that("perf: arrange_multikey_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("arrange_multikey_eager", function() {
    gpu_df |>
      dplyr::arrange(grp, dplyr::desc(id), x) |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: arrange_multikey_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("arrange_multikey_lazy", function() {
    gpu_df |>
      dplyr::arrange(grp, dplyr::desc(id), x) |>
      collect()
  }, calibration = "kernel")
})

# --- mutate() with repeated handler subtrees (#17) ------------------------------
#
# `round(x, 2)` in four dots is computed once and read three times: 2.0 ms at 1e6
# rows with the sharing, 4.2 ms without it (gpu_cse_enable(FALSE)), a ratio the
# 1.5 gate sees.

test_that("perf: mutate_repeated_handler_eager", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("mutate_repeated_handler_eager", function() {
    out <- dplyr::mutate(
      gpu_df,
      a = round(x, 2) + 1,
      b = round(x, 2) * z,
      c = round(x, 2) - y,
      d = round(x, 2) / 3
    )
    gpu_sync()
    out
  }, calibration = "kernel")
})

# --- mutate() with a logarithm (#271) -------------------------------------------
#
# log10(), log2(), log(x, 10) and log(x, 2) are computed as log(x) / log(base),
# which can differ from base R in the last bit; that is kept for speed.

test_that("perf: log10_mutate_eager", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("log10_mutate_eager", function() {
    out <- dplyr::mutate(gpu_df, l = log10(x))
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: log10_expr_lazy", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("log10_expr_lazy", function() {
    out <- compute(dplyr::mutate(gpu_df, l = y + log10(x) * z))
    gpu_sync()
    out
  }, calibration = "kernel")
})

# --- group_by() |> summarise() --------------------------------------------------

test_that("perf: summarise_grouped_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("summarise_grouped_eager", function() {
    gpu_df |>
      dplyr::group_by(grp) |>
      dplyr::summarise(m = mean(x), s = sum(y), n = n(), .groups = "drop") |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: summarise_grouped_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("summarise_grouped_lazy", function() {
    gpu_df |>
      dplyr::group_by(grp) |>
      dplyr::summarise(m = mean(x), s = sum(y), n = n(), .groups = "drop") |>
      collect()
  }, calibration = "kernel")
})

# #15: a selective filter after arrange(), a key-only summarise() or a grouped
# window mutate() runs before the step. Each keeps few enough rows that losing
# the move costs more than the gate's 1.5x (measured 1.7-1.8x at 1e6 rows).
test_that("perf: filter_past_arrange_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("filter_past_arrange_lazy", function() {
    gpu_df |>
      dplyr::arrange(x) |>
      dplyr::filter(id <= 50L) |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: filter_past_summarise_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("filter_past_summarise_lazy", function() {
    gpu_df |>
      dplyr::group_by(id) |>
      dplyr::summarise(m = mean(x), s = sd(y), md = median(z)) |>
      dplyr::filter(id <= 50L) |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: filter_past_window_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("filter_past_window_lazy", function() {
    gpu_df |>
      dplyr::group_by(grp) |>
      dplyr::mutate(c = cumsum(x)) |>
      dplyr::filter(grp == "g1") |>
      collect()
  }, calibration = "kernel")
})

# #15: a filter over a plain mutate, with one predicate on its new column and
# one that is not, stays whole: split in two it costs a second mask and gather
# (+11% at 1e6 rows), and only a barrier below pays for that.
test_that("perf: filter_mutate_split_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("filter_mutate_split_lazy", function() {
    gpu_df |>
      dplyr::mutate(w = x * 2) |>
      dplyr::filter(id <= 500L, w > 1) |>
      collect()
  }, calibration = "kernel")
})

# #22: arithmetic around reducers: one mutate on the 20-row aggregated result.
test_that("perf: summarise_post_agg_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("summarise_post_agg_eager", function() {
    gpu_df |>
      dplyr::group_by(grp) |>
      dplyr::summarise(m = mean(x) + 1, lo = mean(x) - qnorm(.975) * sd(x) / sqrt(n()),
                       avg = sum(y) / n(), .groups = "drop") |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: summarise_post_agg_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("summarise_post_agg_lazy", function() {
    gpu_df |>
      dplyr::group_by(grp) |>
      dplyr::summarise(m = mean(x) + 1, lo = mean(x) - qnorm(.975) * sd(x) / sqrt(n()),
                       avg = sum(y) / n(), .groups = "drop") |>
      collect()
  }, calibration = "kernel")
})

# #50: summarise(.by =), groups in order of first appearance. Same data and
# dots as summarise_grouped_*.
test_that("perf: summarise_by_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("summarise_by_eager", function() {
    gpu_df |>
      dplyr::summarise(m = mean(x), s = sum(y), n = n(), .by = grp) |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: summarise_by_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("summarise_by_lazy", function() {
    gpu_df |>
      dplyr::summarise(m = mean(x), s = sum(y), n = n(), .by = grp) |>
      collect()
  }, calibration = "kernel")
})

# summarise() on a `.drop = FALSE` table with fixed group keys: a lazy semi_join()
# empties half of the 2e4 character-key groups. The cost over a plain grouped
# summarise is the observed-key download and match and one gather.
perf_fixed_keys_df <- local({
  set.seed(74)
  n <- 1e6
  data.frame(
    k = sprintf("k%05d", sample.int(2e4, n, replace = TRUE)),
    x = runif(n),
    stringsAsFactors = FALSE
  )
})
perf_fixed_keys_keep <- data.frame(k = sprintf("k%05d", seq(1, 2e4, by = 2)),
                                   stringsAsFactors = FALSE)

test_that("perf: summarise_fixed_keys_lazy", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_fixed_keys_df, lazy = TRUE)
  gpu_keep <- tbl_gpu(perf_fixed_keys_keep, lazy = TRUE)

  expect_no_perf_regression("summarise_fixed_keys_lazy", function() {
    gpu_df |>
      dplyr::group_by(k, .drop = FALSE) |>
      dplyr::semi_join(gpu_keep, by = "k") |>
      dplyr::summarise(n = n(), s = sum(x), m = mean(x)) |>
      collect()
  }, calibration = "kernel")
})

# summarise() on a `.drop = FALSE` factor key with 5e4 levels, half of them never
# observed: what it adds over a plain grouped summarise is per-group R work on the
# keys (the level expansion, the observed-key match).
perf_factor_drop_df <- local({
  set.seed(33)
  n <- 1e6
  lv <- sprintf("f%05d", seq_len(5e4))
  data.frame(
    f = factor(lv[sample(seq(1, 5e4, by = 2), n, replace = TRUE)], levels = lv),
    x = runif(n)
  )
})

test_that("perf: summarise_factor_drop_false_lazy", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_factor_drop_df, lazy = TRUE)

  expect_no_perf_regression("summarise_factor_drop_false_lazy", function() {
    gpu_df |>
      dplyr::group_by(f, .drop = FALSE) |>
      dplyr::summarise(n = n(), s = sum(x), m = mean(x)) |>
      collect()
  }, calibration = "kernel")
})

# --- window functions: grouped mutate() -----------------------------------------

test_that("perf: window_scan_grouped_lazy", {
  skip_if_no_gpu()

  expect_no_perf_regression("window_scan_grouped_lazy", function() {
    tbl_gpu(perf_big_df, lazy = TRUE) |>
      dplyr::group_by(grp) |>
      dplyr::mutate(c = cumsum(x), r = dplyr::row_number()) |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: window_agg_broadcast_lazy", {
  skip_if_no_gpu()

  expect_no_perf_regression("window_agg_broadcast_lazy", function() {
    tbl_gpu(perf_big_df, lazy = TRUE) |>
      dplyr::group_by(id) |>
      dplyr::mutate(d = x - mean(x)) |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: window_rank_grouped_lazy", {
  skip_if_no_gpu()

  expect_no_perf_regression("window_rank_grouped_lazy", function() {
    tbl_gpu(perf_big_df, lazy = TRUE) |>
      dplyr::group_by(grp) |>
      dplyr::mutate(r = dplyr::min_rank(x)) |>
      collect()
  }, calibration = "kernel")
})

# --- left_join() ----------------------------------------------------------------
#
# ~200 rows per id joined with ~10 fan out to ~1e7 output rows, so the time is the
# copy of that result to the host: "transfer". The key is many-to-many, hence
# dplyr's warning on every iteration.

test_that("perf: join_left_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)
  gpu_probe <- tbl_gpu(perf_join_probe_df, lazy = FALSE)

  expect_no_perf_regression("join_left_eager", function() {
    suppressWarnings(
      gpu_df |>
        dplyr::left_join(gpu_probe, by = "id") |>
        collect()
    )
  }, calibration = "transfer")
})

test_that("perf: join_left_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)
  gpu_probe <- tbl_gpu(perf_join_probe_df, lazy = TRUE)

  expect_no_perf_regression("join_left_lazy", function() {
    suppressWarnings(
      gpu_df |>
        dplyr::left_join(gpu_probe, by = "id") |>
        collect()
    )
  }, calibration = "transfer")
})

# --- semi_join() ----------------------------------------------------------------
#
# Never duplicates rows, so it is bound by the build and probe pass.

test_that("perf: join_semi_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)
  gpu_probe <- tbl_gpu(perf_join_probe_df, lazy = TRUE)

  expect_no_perf_regression("join_semi_lazy", function() {
    gpu_df |>
      dplyr::semi_join(gpu_probe, by = "id") |>
      collect()
  }, calibration = "kernel")
})

# --- non-equi join_by() ---------------------------------------------------------

test_that("perf: join_nonequi_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)
  gpu_probe <- tbl_gpu(perf_join_nonequi_probe_df, lazy = TRUE)

  expect_no_perf_regression("join_nonequi_lazy", function() {
    suppressWarnings(
      gpu_df |>
        dplyr::left_join(gpu_probe, by = dplyr::join_by(id >= id2)) |>
        collect()
    )
  }, calibration = "kernel")
})

# --- filtered default join (#112) -----------------------------------------------
#
# An inner_join() of a 2e6-row table sorted by `distance` with a 20-row dimension
# table, then a filter on one column of each side. The optimizer pushes each
# condition into its input; dplyr's many-to-many check, on the unfiltered keys, is
# one distinct count of y's 20 rows. Over parquet the conditions reach the reader,
# whose row-group statistics skip the ~93% of rows that `distance > 2800L` drops.

perf_join_filter_dfs <- local({
  set.seed(20261201)
  n <- 2e6
  fl <- data.frame(
    carrier = sample(sprintf("C%02d", 1:20), n, replace = TRUE),
    distance = sample(100:3000, n, replace = TRUE),
    air_time = runif(n, 30, 400),
    stringsAsFactors = FALSE
  )
  fl <- fl[order(fl$distance), ]
  rownames(fl) <- NULL
  list(
    fl = fl,
    cr = data.frame(carrier = sprintf("C%02d", 1:20), founded = 1910L + 1:20,
                    stringsAsFactors = FALSE)
  )
})

perf_join_filter_query <- function(x, y) {
  x |>
    dplyr::inner_join(y, by = "carrier") |>
    dplyr::filter(distance > 2800L, founded < 1925L) |>
    dplyr::summarise(n = dplyr::n(), t = sum(air_time)) |>
    collect()
}

test_that("perf: join_filter_parquet_lazy", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  p_fl <- withr::local_tempfile(fileext = ".parquet")
  p_cr <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(perf_join_filter_dfs$fl, lazy = FALSE), p_fl,
                    row_group_size = 100000L)
  write_parquet_gpu(tbl_gpu(perf_join_filter_dfs$cr, lazy = FALSE), p_cr)

  # what is timed: each condition reaches its own reader
  q <- read_parquet_gpu(p_fl, lazy = TRUE) |>
    dplyr::inner_join(read_parquet_gpu(p_cr, lazy = TRUE), by = "carrier") |>
    dplyr::filter(distance > 2800L, founded < 1925L)
  out <- utils::capture.output(explain(q))
  expect_true(any(grepl("reader filter: distance > 2800L", out, fixed = TRUE)))
  expect_true(any(grepl("reader filter: founded < 1925L", out, fixed = TRUE)))

  expect_no_perf_regression("join_filter_parquet_lazy", function() {
    perf_join_filter_query(read_parquet_gpu(p_fl, lazy = TRUE),
                           read_parquet_gpu(p_cr, lazy = TRUE))
  }, calibration = "kernel")
})

test_that("perf: join_filter_mem_lazy", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  gpu_fl <- tbl_gpu(perf_join_filter_dfs$fl, lazy = TRUE)
  gpu_cr <- tbl_gpu(perf_join_filter_dfs$cr, lazy = TRUE)

  expect_no_perf_regression("join_filter_mem_lazy", function() {
    perf_join_filter_query(gpu_fl, gpu_cr)
  }, calibration = "kernel")
})

# `unmatched = "error"`: two anti joins of the unfiltered keys show that every row
# is matched, without a join of the key columns.
test_that("perf: join_filter_unmatched_lazy", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  gpu_fl <- tbl_gpu(perf_join_filter_dfs$fl, lazy = TRUE)
  gpu_cr <- tbl_gpu(perf_join_filter_dfs$cr, lazy = TRUE)

  expect_no_perf_regression("join_filter_unmatched_lazy", function() {
    gpu_fl |>
      dplyr::inner_join(gpu_cr, by = "carrier", unmatched = "error") |>
      dplyr::filter(distance > 2800L, founded < 1925L) |>
      dplyr::summarise(n = dplyr::n(), t = sum(air_time)) |>
      collect()
  }, calibration = "kernel")
})

# An integer key in x and a double key in y: only the filtered x keys are cast.
test_that("perf: join_filter_cast_lazy", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  lv <- perf_join_filter_dfs$cr$carrier
  fl <- perf_join_filter_dfs$fl
  fl$k <- match(fl$carrier, lv)
  fl$carrier <- NULL
  cr <- data.frame(k = as.double(seq_along(lv)), founded = perf_join_filter_dfs$cr$founded)
  gpu_fl <- tbl_gpu(fl, lazy = TRUE)
  gpu_cr <- tbl_gpu(cr, lazy = TRUE)

  expect_no_perf_regression("join_filter_cast_lazy", function() {
    gpu_fl |>
      dplyr::inner_join(gpu_cr, by = "k") |>
      dplyr::filter(distance > 2800L, founded < 1925L) |>
      dplyr::summarise(n = dplyr::n(), t = sum(air_time)) |>
      collect()
  }, calibration = "kernel")
})

# --- fused lazy pipeline: lost fusion or pushdown -------------------------------

test_that("perf: fused_pipeline_lazy", {
  skip_if_no_gpu()

  expect_no_perf_regression("fused_pipeline_lazy", function() {
    tbl_gpu(perf_big_df, lazy = FALSE) |>
      as_lazy() |>
      dplyr::filter(x > 0.1) |>
      dplyr::mutate(a = x + y, b = a * z) |>
      dplyr::filter(b > 0) |>
      dplyr::select(id, grp, a, b) |>
      collect()
  }, calibration = "kernel")
})

# --- parquet and CSV files (in the page cache after the write) ------------------

test_that("perf: parquet_read", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  path <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(perf_big_df, lazy = FALSE), path)

  expect_no_perf_regression("parquet_read", function() {
    read_parquet_gpu(path, lazy = TRUE) |>
      collect()
  }, calibration = "transfer")
})

# An eager read of a wide file (300 integer columns, 1e4 rows): the time is mostly what the
# reader costs per column, which the footer work and the INT_MIN check of each column used to
# multiply (#411).
test_that("perf: parquet_read_wide", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  path <- withr::local_tempfile(fileext = ".parquet")
  set.seed(20261229)
  wide <- as.data.frame(stats::setNames(
    lapply(1:300, function(i) sample.int(1000L, 1e4L, replace = TRUE)), sprintf("c%03d", 1:300)))
  write_parquet_gpu(tbl_gpu(wide, lazy = FALSE), path)
  expect_identical(dim(read_parquet_gpu(path, lazy = FALSE)), c(10000L, 300L))

  expect_no_perf_regression("parquet_read_wide", function() {
    read_parquet_gpu(path, lazy = FALSE)
  }, calibration = "kernel")
})

# An eager read of 50 files of 2e4 rows each, of the columns of perf_big_df: each file's footer
# is opened and parsed once.
test_that("perf: parquet_read_files50", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  dir <- withr::local_tempdir()
  paths <- file.path(dir, sprintf("part%02d.parquet", 1:50))
  part <- tbl_gpu(perf_big_df[seq_len(2e4), ], lazy = FALSE)
  for (p in paths) write_parquet_gpu(part, p)
  expect_identical(dim(read_parquet_gpu(paths, lazy = FALSE)), c(1000000L, 5L))

  expect_no_perf_regression("parquet_read_files50", function() {
    read_parquet_gpu(paths, lazy = FALSE)
  }, calibration = "kernel")
})

# An eager read of a DuckDB file: one page per column and row group, which the host decompresses
# (#411).
test_that("perf: parquet_read_duckdb", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  skip_if_not_installed("duckdb")
  path <- withr::local_tempfile(fileext = ".parquet")
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbExecute(con, sprintf("
    COPY (SELECT i::INTEGER AS id, (hash(i) %% 1000000)::INTEGER AS k, (hash(i + 1) %% 100000000) / 10000.0::DOUBLE AS x,
                 sqrt(i) AS y, 'grp' || (hash(i + 2) %% 500) AS g, DATE '2020-01-01' + (hash(i + 3) %% 1500)::INTEGER AS day,
                 hash(i + 4) %% 2 = 0 AS flag
          FROM range(1000000) r(i)) TO '%s' (FORMAT parquet)", path))
  expect_identical(dim(read_parquet_gpu(path, lazy = FALSE)), c(1000000L, 7L))
  expect_gt(parquet_last_read()$host_chunks, 0L)

  expect_no_perf_regression("parquet_read_duckdb", function() {
    read_parquet_gpu(path, lazy = FALSE)
  }, calibration = "kernel")
})

# The first rows of the same file and collect(): single pages, decoded on the host (#412).
test_that("perf: parquet_head", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  skip_if_not_installed("duckdb")
  path <- withr::local_tempfile(fileext = ".parquet")
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbExecute(con, sprintf("
    COPY (SELECT i::INTEGER AS id, (hash(i) %% 1000000)::INTEGER AS k, (hash(i + 1) %% 100000000) / 10000.0::DOUBLE AS x,
                 sqrt(i) AS y, 'grp' || (hash(i + 2) %% 500) AS g, DATE '2020-01-01' + (hash(i + 3) %% 1500)::INTEGER AS day,
                 hash(i + 4) %% 2 = 0 AS flag
          FROM range(1000000) r(i)) TO '%s' (FORMAT parquet)", path))
  g <- read_parquet_gpu(path, lazy = TRUE)
  expect_identical(dim(collect(head(g, 10))), c(10L, 7L))
  expect_identical(parquet_last_read()$route, "pages")

  expect_no_perf_regression("parquet_head", function() {
    collect(head(g, 10))
  }, calibration = "kernel")
})

# Rows far apart in a file of cuplyr's own.
test_that("perf: parquet_slice", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  n <- 1e6L
  set.seed(412)
  path <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(data.frame(
    id = seq_len(n), x = rnorm(n), k = sample.int(1000L, n, TRUE), s = sprintf("item %d", sample.int(n)))), path,
    row_group_size = 100000)
  g <- read_parquet_gpu(path, lazy = TRUE)
  rows <- c(1, 250000, 500000, 750000, 1000000)
  expect_identical(collect(slice(g, rows))$id, as.integer(rows))
  expect_identical(parquet_last_read()$route, "pages")

  expect_no_perf_regression("parquet_slice", function() {
    collect(slice(g, rows))
  }, calibration = "kernel")
})

# An eager read of text that is different in every row, as DuckDB writes it: one page of 122,880
# strings per row group, which the host rewrites into small ones (#411).
test_that("perf: parquet_read_text", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  skip_if_not_installed("duckdb")
  path <- withr::local_tempfile(fileext = ".parquet")
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbExecute(con, sprintf("
    COPY (SELECT 'user_' || lpad((hash(i) %% 100000000)::VARCHAR, 8, '0') || '_' || i AS u FROM range(1000000) r(i))
    TO '%s' (FORMAT parquet)", path))
  expect_identical(dim(read_parquet_gpu(path, lazy = FALSE)), c(1000000L, 1L))
  expect_gt(parquet_last_read()$host_text, 0L)

  expect_no_perf_regression("parquet_read_text", function() {
    read_parquet_gpu(path, lazy = FALSE)
  }, calibration = "kernel")
})

# An eager read of four factors and no other text: they come as the file's dictionaries, whose
# strings are looked up among the levels (#411).
test_that("perf: parquet_read_factor", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  path <- withr::local_tempfile(fileext = ".parquet")
  set.seed(20261231)
  df <- as.data.frame(lapply(c(a = 5L, b = 50L, c = 500L, d = 5000L), function(k) {
    factor(sample.int(k, 1e6, replace = TRUE), levels = seq_len(k), labels = sprintf("level%04d", seq_len(k)))
  }))
  write_parquet_gpu(tbl_gpu(df, lazy = FALSE), path)
  expect_identical(dim(read_parquet_gpu(path, lazy = FALSE)), c(1000000L, 4L))
  if (package_version(cuplyr_build_versions()[["libcudf"]]) >= "26.10") {  # (26.02 makes the strings)
    expect_identical(parquet_last_read()$dictionaries, 4L)
  }

  expect_no_perf_regression("parquet_read_factor", function() {
    read_parquet_gpu(path, lazy = FALSE)
  }, calibration = "kernel")
})

# The whole read: the header and the type guess (one parse of the file as text), the
# typed read, the conversions to the types readr gives, and collect().
test_that("perf: csv_read", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  path <- withr::local_tempfile(fileext = ".csv")
  df <- data.frame(id = perf_big_df$id, x = perf_big_df$x, z = round(perf_big_df$z, 4),
                   grp = perf_big_df$grp,
                   day = as.Date("2020-01-01") + perf_big_df$id %% 365L,
                   stringsAsFactors = FALSE)
  utils::write.csv(df, path, row.names = FALSE)
  got <- read_csv_gpu(path, lazy = FALSE) |> collect()
  expect_identical(dim(got), c(1000000L, 5L))

  expect_no_perf_regression("csv_read", function() {
    read_csv_gpu(path, lazy = TRUE) |>
      collect()
  }, calibration = "transfer")
})

# An eager read of a mixed file of seven columns (integer, text, two doubles, integer, logical,
# date; 5e5 rows), with the types declared and with the types guessed. The time is the text
# read plus the conversions of the columns, no collect().
test_that("perf: csv_read_eager_declared", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  path <- withr::local_tempfile(fileext = ".csv")
  n <- 500000L
  set.seed(1)
  utils::write.csv(data.frame(
    id = seq_len(n), g = sample(sprintf("grp%03d", 1:500), n, TRUE), x = round(stats::runif(n, 0, 1e4), 4),
    y = stats::rnorm(n), k = sample.int(1e6, n, TRUE), flag = sample(c(TRUE, FALSE), n, TRUE),
    day = as.Date("2020-01-01") + sample.int(1500, n, TRUE)), path, row.names = FALSE)
  types <- c(id = "integer", g = "character", x = "double", y = "double", k = "integer", flag = "logical",
             day = "Date")
  got <- read_csv_gpu(path, col_types = types, lazy = FALSE)
  expect_identical(dim(got), c(500000L, 7L))

  expect_no_perf_regression("csv_read_eager_declared", function() {
    read_csv_gpu(path, col_types = types, lazy = FALSE)
  }, calibration = "transfer")
})

test_that("perf: csv_read_eager_guessed", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  path <- withr::local_tempfile(fileext = ".csv")
  n <- 500000L
  set.seed(1)
  utils::write.csv(data.frame(
    id = seq_len(n), g = sample(sprintf("grp%03d", 1:500), n, TRUE), x = round(stats::runif(n, 0, 1e4), 4),
    y = stats::rnorm(n), k = sample.int(1e6, n, TRUE), flag = sample(c(TRUE, FALSE), n, TRUE),
    day = as.Date("2020-01-01") + sample.int(1500, n, TRUE)), path, row.names = FALSE)
  got <- read_csv_gpu(path, lazy = FALSE)
  expect_identical(dim(got), c(500000L, 7L))

  expect_no_perf_regression("csv_read_eager_guessed", function() {
    read_csv_gpu(path, lazy = FALSE)
  }, calibration = "transfer")
})

# 1e6 rows is one slice of the sliced writer.
test_that("perf: parquet_write", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  path <- withr::local_tempfile(fileext = ".parquet")
  g <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("parquet_write", function() {
    write_parquet_gpu(g, path)
  }, calibration = "transfer")
})

# A footer of 2,500 row groups and a pushed integer filter that keeps one of them:
# the time is the footer work (libcudf's metadata, the stats filter, the fail-safe
# footer pass), run at open and again at collect().
test_that("perf: parquet_read_many_row_groups", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  path <- withr::local_tempfile(fileext = ".parquet")
  n <- 250000L
  df <- data.frame(id = seq_len(n), g = rep_len(1:7, n), x = as.double(seq_len(n)),
                   k = rev(seq_len(n)))
  write_parquet_gpu(tbl_gpu(df, lazy = FALSE), path, row_group_size = 100)

  # what is timed: the filter reaches the reader and its statistics keep one
  # row group of the 2,500
  parquet_last_read(reset = TRUE)
  read_parquet_gpu(path, lazy = TRUE) |>
    dplyr::filter(id > 249900L) |>
    collect()
  read <- parquet_last_read()
  expect_identical(read$predicates, "id > 249900")
  expect_identical(read$row_groups_total, 2500L)
  expect_identical(read$row_groups_after_stats, 1L)

  expect_no_perf_regression("parquet_read_many_row_groups", function() {
    read_parquet_gpu(path, lazy = TRUE) |>
      dplyr::filter(id > 249900L) |>
      collect()
  }, calibration = "kernel")
})

# --- transfers: data frame -> GPU -> R ------------------------------------------

test_that("perf: transfer_roundtrip", {
  skip_if_no_gpu()

  expect_no_perf_regression("transfer_roundtrip", function() {
    tbl_gpu(perf_big_df, lazy = FALSE) |>
      collect()
  }, calibration = "transfer")
})

# 1e7-row upload and download on their own (#8), one column of every common
# type: integer and double (with NA), logical, Date, POSIXct, factor and a
# short string. Built only when perf runs (about 0.5 GB on the host).
perf_transfer_1e7_df <- function() {
  set.seed(20261129)
  n <- 1e7
  data.frame(
    i = replace(sample.int(1e6, n, replace = TRUE), sample.int(n, 1e4), NA),
    x = replace(runif(n), sample.int(n, 1e4), NA),
    l = sample(c(TRUE, FALSE, NA), n, replace = TRUE),
    d = as.Date("2000-01-01") + sample.int(9000L, n, replace = TRUE),
    p = as.POSIXct("2010-01-01", tz = "UTC") + sample.int(1e8, n, replace = TRUE),
    f = factor(sample(month.abb, n, replace = TRUE)),
    s = sample(c("alpha", "beta", "gamma", "delta", NA), n, replace = TRUE),
    stringsAsFactors = FALSE
  )
}

test_that("perf: transfer_upload_1e7", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  df <- perf_transfer_1e7_df()

  expect_no_perf_regression("transfer_upload_1e7", function() {
    tbl_gpu(df, lazy = FALSE)
  }, calibration = "transfer")
})

test_that("perf: transfer_download_1e7", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  gt <- tbl_gpu(perf_transfer_1e7_df(), lazy = FALSE)

  expect_no_perf_regression("transfer_download_1e7", function() {
    collect(gt)
  }, calibration = "transfer")
})

# collect() of four double columns of 2e6 rows (64 MB): each column is a large vector,
# so R takes its memory fresh from the system, and the huge-page advice collect()
# gives that memory (#417) is what the benchmark guards.
test_that("perf: collect_fresh_memory_2e6", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  set.seed(20261229)
  n <- 2e6L
  gt <- tbl_gpu(data.frame(a = runif(n), b = runif(n), c = rnorm(n), d = runif(n)),
                lazy = FALSE)

  expect_no_perf_regression("collect_fresh_memory_2e6", function() {
    collect(gt)
  }, calibration = "transfer")
})

# collect() of one text column of 1e6 rows (#410): 50,000 distinct strings take the
# encoded route (R makes one string per key); all-distinct strings do not, and the
# benchmark guards what the sketch costs when the route is not taken.
test_that("perf: collect_text_repeated_1e6", {
  skip_if_no_gpu()
  set.seed(20261229)
  gt <- tbl_gpu(data.frame(s = sprintf("key%06d", sample.int(5e4, 1e6, replace = TRUE))),
                lazy = FALSE)

  expect_no_perf_regression("collect_text_repeated_1e6", function() {
    collect(gt)
  }, calibration = "transfer")
})

test_that("perf: collect_text_distinct_1e6", {
  skip_if_no_gpu()
  set.seed(20261229)
  gt <- tbl_gpu(data.frame(s = sprintf("key%07d", sample.int(1e6))), lazy = FALSE)

  expect_no_perf_regression("collect_text_distinct_1e6", function() {
    collect(gt)
  }, calibration = "transfer")
})

# --- checked integer arithmetic and rolling windows -----------------------------

perf_int_df <- local({
  set.seed(20261023)
  n <- 1e6
  data.frame(
    a = sample.int(1000L, n, replace = TRUE),
    b = sample.int(1000L, n, replace = TRUE),
    c = sample.int(1000L, n, replace = TRUE)
  )
})

test_that("perf: int_arith_eager", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_int_df, lazy = FALSE)

  expect_no_perf_regression("int_arith_eager", function() {
    out <- dplyr::mutate(gpu_df, s = a + b, p = a * c, q = (a + b) * 2L - c)
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: int_arith_lazy", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_int_df, lazy = TRUE)

  expect_no_perf_regression("int_arith_lazy", function() {
    out <- gpu_df |>
      dplyr::mutate(s = a + b, p = a * c, q = (a + b) * 2L - c) |>
      compute()
    gpu_sync()
    out
  }, calibration = "kernel")
})

# Operands that sum to ~2e9 row by row, but whose column ranges do not: the
# interval proof of the fast path fails (a's max + b's max is ~4e9), so this
# times the exact two-pass check. No row overflows, so nothing warns.
perf_int_bounds_df <- local({
  set.seed(20261024)
  n <- 1e6
  a <- sample.int(2000000000L, n, replace = TRUE)
  data.frame(
    a = a,
    b = 2000000000L - a + sample.int(1000L, n, replace = TRUE),
    c = sample.int(1000L, n, replace = TRUE)
  )
})

test_that("perf: int_arith_bounds_eager", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_int_bounds_df, lazy = FALSE)

  expect_no_perf_regression("int_arith_bounds_eager", function() {
    out <- dplyr::mutate(gpu_df, s = a + b, q = (a + b) - c)
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: roll_mean_w11_eager", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_big_df[, "x", drop = FALSE], lazy = FALSE)

  expect_no_perf_regression("roll_mean_w11_eager", function() {
    out <- dplyr::mutate(gpu_df, r = roll_mean(x, 11))
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: roll_mean_w1001_eager", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_big_df[, "x", drop = FALSE], lazy = FALSE)

  expect_no_perf_regression("roll_mean_w1001_eager", function() {
    out <- dplyr::mutate(gpu_df, r = roll_mean(x, 1001))
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: roll_sd_w11_eager", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_big_df[, "x", drop = FALSE], lazy = FALSE)

  expect_no_perf_regression("roll_sd_w11_eager", function() {
    out <- dplyr::mutate(gpu_df, r = roll_sd(x, 11))
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: roll_sd_w1001_eager", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(perf_big_df[, "x", drop = FALSE], lazy = FALSE)

  expect_no_perf_regression("roll_sd_w1001_eager", function() {
    out <- dplyr::mutate(gpu_df, r = roll_sd(x, 1001))
    gpu_sync()
    out
  }, calibration = "kernel")
})

# #332: bind_rows() of two tables whose factor columns have different level sets:
# the level union is built and the codes of both sides are remapped on the GPU.
perf_bind_factor_pair <- local({
  set.seed(332)
  n <- 5e5
  lv_a <- sprintf("f%04d", 1:1000)
  lv_b <- sprintf("f%04d", 501:1500)  # half of the levels shared
  list(
    a = data.frame(f = factor(sample(lv_a, n, replace = TRUE), levels = lv_a),
                   x = runif(n)),
    b = data.frame(f = factor(sample(lv_b, n, replace = TRUE), levels = lv_b),
                   x = runif(n))
  )
})

test_that("perf: bind_rows_factor_levels_eager", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_a <- tbl_gpu(perf_bind_factor_pair$a, lazy = FALSE)
  gpu_b <- tbl_gpu(perf_bind_factor_pair$b, lazy = FALSE)

  expect_no_perf_regression("bind_rows_factor_levels_eager", function() {
    out <- dplyr::bind_rows(gpu_a, gpu_b)
    gpu_sync()
    out
  }, calibration = "kernel")
})

# R-side cost of a lazy verb pipeline: at 1e3 rows the GPU work is a few small
# kernels. The plan is RECORDED inside the timed call (the verbs' parsing, the
# optimizer, the lowering, collect()).
perf_lazy_small_df <- local({
  set.seed(68)
  n <- 1e3
  data.frame(g = sample.int(100L, n, TRUE), x = runif(n), y = runif(n), w = rnorm(n))
})

test_that("perf: lazy_pipeline5_1e3", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_lazy_small_df, lazy = TRUE)

  expect_no_perf_regression("lazy_pipeline5_1e3", function() {
    gpu_df |>
      dplyr::filter(x > 0.1) |>
      dplyr::mutate(z = x * y + w) |>
      dplyr::group_by(g) |>
      dplyr::summarise(m = mean(z), n = n()) |>
      dplyr::arrange(dplyr::desc(m)) |>
      collect()
  }, calibration = "kernel")
})

# R-side floor of one EAGER verb call: parsing, validation, metadata and wrapping.
test_that("perf: eager_verb_floor_1e3", {
  skip_if_no_gpu()
  eager <- tbl_gpu(perf_lazy_small_df, lazy = FALSE)
  grouped <- dplyr::group_by(eager, g)

  expect_no_perf_regression("eager_verb_floor_1e3", function() {
    f <- dplyr::filter(eager, x > 0.5)
    m <- dplyr::mutate(eager, z = x * 2 + y)
    s <- dplyr::select(eager, g, x)
    a <- dplyr::arrange(eager, x)
    u <- dplyr::summarise(grouped, m = mean(x))
    gpu_sync()
    u
  }, calibration = "kernel")
})

# Top-k: arrange() |> head() in a lazy plan and slice_min() select the cut value
# instead of sorting the table.
test_that("perf: topk_arrange_head_lazy", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = TRUE)

  expect_no_perf_regression("topk_arrange_head_lazy", function() {
    gpu_df |>
      dplyr::arrange(x) |>
      head(10) |>
      collect()
  }, calibration = "kernel")
})

test_that("perf: topk_slice_min_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("topk_slice_min_eager", function() {
    gpu_df |>
      dplyr::slice_min(x, n = 10) |>
      collect()
  }, calibration = "kernel")
})

# grouped slice_min() on a numeric key (5000 integer groups)
test_that("perf: topk_slice_min_grouped_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("topk_slice_min_grouped_eager", function() {
    gpu_df |>
      dplyr::group_by(id) |>
      dplyr::slice_min(x, n = 3) |>
      collect()
  }, calibration = "kernel")
})

# round(x, 2): the R-exact rule's arithmetic on the device
test_that("perf: round_digits_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("round_digits_eager", function() {
    out <- dplyr::mutate(gpu_df, r = round(x, 2))
    gpu_sync()
    out
  }, calibration = "kernel")
})

# summarise() with no expressions on a `.drop = FALSE` factor grouping with no empty
# group (keys only, no row indices)
perf_drop_false_df <- local({
  set.seed(20261125)
  n <- 1e6
  data.frame(f = factor(sample(letters, n, replace = TRUE), levels = letters), x = runif(n))
})

test_that("perf: summarise_zero_dots_drop_false_eager", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = FALSE)
  gpu_df <- dplyr::group_by(tbl_gpu(perf_drop_false_df, lazy = FALSE), f, .drop = FALSE)

  expect_no_perf_regression("summarise_zero_dots_drop_false_eager", function() {
    out <- dplyr::summarise(gpu_df)
    gpu_sync()
    out
  }, calibration = "kernel")
})

# a few hundred chained expressions in one mutate(): the cost per dot must not grow
# with the number of dots
test_that("perf: mutate_many_exprs_eager", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  set.seed(20261126)
  gpu_df <- tbl_gpu(data.frame(x = runif(1e3), y = runif(1e3)), lazy = FALSE)
  k <- 400L
  dots <- lapply(seq_len(k), function(i) {
    if (i == 1L) rlang::expr(x * 2 + y) else rlang::expr(!!rlang::sym(paste0("v", i - 1L)) + x * !!i)
  })
  names(dots) <- paste0("v", seq_len(k))

  expect_no_perf_regression("mutate_many_exprs_eager", function() {
    out <- dplyr::mutate(gpu_df, !!!dots)
    gpu_sync()
    out
  }, calibration = "kernel")
})

# 101 quantile() probabilities over 1e4 groups in one reframe()
test_that("perf: quantile_many_probs_grouped_eager", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  set.seed(20261127)
  n <- 1e6
  gpu_df <- dplyr::group_by(
    tbl_gpu(data.frame(k = sample.int(1e4, n, replace = TRUE), x = runif(n)), lazy = FALSE), k
  )
  probs <- seq(0, 1, by = 0.01)

  expect_no_perf_regression("quantile_many_probs_grouped_eager", function() {
    out <- dplyr::reframe(gpu_df, q = quantile(x, probs))
    gpu_sync()
    out
  }, calibration = "kernel")
})

# --- sorted inputs (#16) --------------------------------------------------------
#
# Rows already in the order an operation would sort or group by skip that work: a
# cudf::is_sorted() check at run time, no table metadata.

perf_sorted_df <- function(n = 4e6, groups = 1e4) {
  set.seed(20261203)
  k <- sort(sample.int(groups, n, replace = TRUE))
  data.frame(k = k, v = runif(n), w = sample.int(1000L, n, replace = TRUE))
}

test_that("perf: arrange_sorted_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_sorted_df(), lazy = FALSE)

  expect_no_perf_regression("arrange_sorted_eager", function() {
    out <- dplyr::arrange(gpu_df, k)
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: arrange_sorted_string_eager", {
  skip_if_no_gpu()
  df <- perf_sorted_df(1e6)
  df$s <- sprintf("key%06d", df$k)
  gpu_df <- tbl_gpu(df, lazy = FALSE)

  expect_no_perf_regression("arrange_sorted_string_eager", function() {
    out <- dplyr::arrange(gpu_df, s)
    gpu_sync()
    out
  }, calibration = "kernel")
})

# --- text sort keys by rank (#409) -----------------------------------------------

perf_text_df <- function(distinct, n = 1e6) {
  set.seed(20261229)
  data.frame(
    g = sprintf("customer-%05d", sample.int(distinct, n, replace = TRUE)),
    y = runif(n)
  )
}

test_that("perf: arrange_text_rank_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_text_df(5e4), lazy = FALSE)

  expect_no_perf_regression("arrange_text_rank_eager", function() {
    out <- dplyr::arrange(gpu_df, g)
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: window_text_rank_eager", {
  skip_if_no_gpu()
  gpu_df <- dplyr::group_by(tbl_gpu(perf_text_df(5e4), lazy = FALSE), g)

  expect_no_perf_regression("window_text_rank_eager", function() {
    out <- dplyr::mutate(gpu_df, r = dplyr::row_number())
    gpu_sync()
    out
  }, calibration = "kernel")
})

# All distinct: the route's estimate says no, so this is the string sort plus the
# estimate's own cost.
test_that("perf: arrange_text_distinct_eager", {
  skip_if_no_gpu()
  set.seed(20261229)
  df <- data.frame(g = sprintf("customer-%07d", sample.int(1e6)), y = runif(1e6))
  gpu_df <- tbl_gpu(df, lazy = FALSE)

  expect_no_perf_regression("arrange_text_distinct_eager", function() {
    out <- dplyr::arrange(gpu_df, g)
    gpu_sync()
    out
  }, calibration = "kernel")
})

# A unique key before the text key: only a leading text key is ranked, so this is main's
# string sort with no extra GPU work.
test_that("perf: arrange_unique_then_text_eager", {
  skip_if_no_gpu()
  set.seed(20261229)
  df <- data.frame(id = sample.int(1e6),
                   g = sprintf("customer-%05d", sample.int(5e4, 1e6, replace = TRUE)),
                   y = runif(1e6))
  gpu_df <- tbl_gpu(df, lazy = FALSE)

  expect_no_perf_regression("arrange_unique_then_text_eager", function() {
    out <- dplyr::arrange(gpu_df, id, g)
    gpu_sync()
    out
  }, calibration = "kernel")
})

# Mostly distinct text after a key of 1e4 values: ranking would sort 7.5e5 distinct strings
# where the string sort compares only within groups of ~100 rows. Only a leading text key is
# ranked, so this is main's string sort with no extra GPU work.
test_that("perf: arrange_text_after_key_eager", {
  skip_if_no_gpu()
  set.seed(20261229)
  pool <- sprintf("customer-account-%08d", sample.int(1e8, 7.5e5))
  df <- data.frame(k = sample.int(1e4, 1e6, replace = TRUE),
                   g = sample(c(pool, sample(pool, 2.5e5, replace = TRUE))))
  gpu_df <- tbl_gpu(df, lazy = FALSE)

  expect_no_perf_regression("arrange_text_after_key_eager", function() {
    out <- dplyr::arrange(gpu_df, k, g)
    gpu_sync()
    out
  }, calibration = "kernel")
})

# A quarter NA, every other value distinct: the estimate is held against the non-NA rows,
# so this is the string sort plus the estimate's own cost.
test_that("perf: arrange_text_na_distinct_eager", {
  skip_if_no_gpu()
  set.seed(20261229)
  g <- rep(NA_character_, 1e6)
  g[sample.int(1e6, 7.5e5)] <- sprintf("%08d", sample.int(1e8, 7.5e5))
  gpu_df <- tbl_gpu(data.frame(g = g, y = runif(1e6)), lazy = FALSE)

  expect_no_perf_regression("arrange_text_na_distinct_eager", function() {
    out <- dplyr::arrange(gpu_df, g)
    gpu_sync()
    out
  }, calibration = "kernel")
})

# A small table, half NA and 75 % of the other values distinct: the string sort takes about
# 3 ms, and ranking this key took 1.6 times as long. The estimate must turn it down.
test_that("perf: arrange_text_small_distinct_eager", {
  skip_if_no_gpu()
  set.seed(20261229)
  pool <- sprintf("customer-account-%08d", sample.int(1e8, 11250))
  g <- rep(NA_character_, 3e4)
  g[sample.int(3e4, 1.5e4)] <- sample(c(pool, sample(pool, 3750, replace = TRUE)))
  gpu_df <- tbl_gpu(data.frame(g = g, y = runif(3e4)), lazy = FALSE)

  expect_no_perf_regression("arrange_text_small_distinct_eager", function() {
    out <- dplyr::arrange(gpu_df, g)
    gpu_sync()
    out
  }, calibration = "kernel")
})

# 95 % empty strings, the rest distinct: 5 % of the values are distinct, but the string sort
# passes over "" cheaply (1.8 ms), and ranking this key took 2.5 times as long. The count of
# empty strings must turn it down.
test_that("perf: arrange_text_mostly_empty_eager", {
  skip_if_no_gpu()
  set.seed(20261229)
  g <- character(2e5)
  g[sample.int(2e5, 1e4)] <- sprintf("customer-account-%08d", sample.int(1e8, 1e4))
  gpu_df <- tbl_gpu(data.frame(g = g, y = runif(2e5)), lazy = FALSE)

  expect_no_perf_regression("arrange_text_mostly_empty_eager", function() {
    out <- dplyr::arrange(gpu_df, g)
    gpu_sync()
    out
  }, calibration = "kernel")
})

# 4 byte codes, half NA: on 2e5 rows the string sort is as fast as a rank, so the key is
# turned down by its length, before the estimate.
test_that("perf: arrange_text_short_na_eager", {
  skip_if_no_gpu()
  set.seed(20261229)
  g <- sprintf("%04d", sample.int(7000, 2e5, replace = TRUE))
  g[sample.int(2e5, 1e5)] <- NA
  gpu_df <- tbl_gpu(data.frame(g = g, y = runif(2e5)), lazy = FALSE)

  expect_no_perf_regression("arrange_text_short_na_eager", function() {
    out <- dplyr::arrange(gpu_df, dplyr::desc(g), y)
    gpu_sync()
    out
  }, calibration = "kernel")
})

# A placeholder in most rows, the rest distinct 98 byte URLs: 5 % of the values are distinct,
# but ranking these keys takes 3.4 and 2.1 times as long as the string sort (5.6 and 9 ms),
# nearly all of it in the sort of the distinct strings. The check after the encode must turn
# them down: "-" in 95 % of the rows here, a URL of 23 bytes in the next one.
test_that("perf: arrange_text_placeholder_eager", {
  skip_if_no_gpu()
  set.seed(20261229)
  g <- rep("-", 1e5)
  g[sample.int(1e5, 5e3)] <- sprintf(
    "https://www.example.com/shop/en/products/outdoor/camping/tents/detail?ref=newsletter&item=%08d",
    sample.int(1e8, 5e3)
  )
  gpu_df <- tbl_gpu(data.frame(g = g, y = runif(1e5)), lazy = FALSE)

  expect_no_perf_regression("arrange_text_placeholder_eager", function() {
    out <- dplyr::arrange(gpu_df, g)
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: arrange_text_long_placeholder_eager", {
  skip_if_no_gpu()
  set.seed(20261230)
  g <- rep("https://www.google.com/", 99999)
  g[sample.int(99999, 5400)] <- sprintf(
    "https://www.example.com/shop/en/products/outdoor/camping/tents/detail?ref=newsletter&item=%08d",
    sample.int(1e8, 5400)
  )
  gpu_df <- tbl_gpu(data.frame(g = g, y = runif(99999)), lazy = FALSE)

  expect_no_perf_regression("arrange_text_long_placeholder_eager", function() {
    out <- dplyr::arrange(gpu_df, g)
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: summarise_sorted_keys_eager", {
  skip_if_no_gpu()
  gpu_df <- dplyr::group_by(tbl_gpu(perf_sorted_df(), lazy = FALSE), k)

  expect_no_perf_regression("summarise_sorted_keys_eager", function() {
    out <- dplyr::summarise(gpu_df, s = sum(v), m = mean(v), hi = max(w), n = n())
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: distinct_sorted_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_sorted_df(), lazy = FALSE)

  expect_no_perf_regression("distinct_sorted_eager", function() {
    out <- dplyr::distinct(gpu_df, k, .keep_all = TRUE)
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: n_distinct_sorted_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_sorted_df(), lazy = FALSE)

  expect_no_perf_regression("n_distinct_sorted_eager", function() {
    out <- dplyr::summarise(gpu_df, nd = dplyr::n_distinct(k))
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: window_sorted_grouped_eager", {
  skip_if_no_gpu()
  gpu_df <- dplyr::group_by(tbl_gpu(perf_sorted_df(), lazy = FALSE), k)

  expect_no_perf_regression("window_sorted_grouped_eager", function() {
    out <- dplyr::mutate(gpu_df, m = mean(v), cs = cumsum(v))
    gpu_sync()
    out
  }, calibration = "kernel")
})

# Joins take no sorted route (a sort-merge join was slower than the hash join on
# realistic shapes); this keeps the hash join on sorted keys honest.
test_that("perf: join_inner_sorted_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_sorted_df(), lazy = FALSE)
  gpu_y <- tbl_gpu(data.frame(k = sample.int(1e4L), lab = runif(1e4)), lazy = FALSE)

  expect_no_perf_regression("join_inner_sorted_eager", function() {
    out <- dplyr::inner_join(gpu_df, gpu_y, by = "k")
    gpu_sync()
    out
  }, calibration = "kernel")
})

# The checks must stay off where they would cost more than they save: UNSORTED keys
# at 1e6 rows (below the arrange and distinct thresholds: an int-key arrange()
# takes 0.3 ms and a check adds ~0.045 ms) and a sorted STRING key through
# distinct() (cudf::unique() is slower than the hash route on strings).
perf_unsorted_df <- function(n = 1e6, groups = 1e4) {
  df <- perf_sorted_df(n, groups)
  df[sample.int(n), ]
}

test_that("perf: arrange_unsorted_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_unsorted_df(), lazy = FALSE)

  expect_no_perf_regression("arrange_unsorted_eager", function() {
    out <- dplyr::arrange(gpu_df, k)
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: distinct_unsorted_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_unsorted_df(), lazy = FALSE)

  expect_no_perf_regression("distinct_unsorted_eager", function() {
    out <- dplyr::distinct(gpu_df, k, .keep_all = TRUE)
    gpu_sync()
    out
  }, calibration = "kernel")
})

test_that("perf: distinct_sorted_string_eager", {
  skip_if_no_gpu()
  df <- perf_sorted_df(1e6)
  df$s <- sprintf("key%06d", df$k)
  gpu_df <- tbl_gpu(df, lazy = FALSE)

  expect_no_perf_regression("distinct_sorted_string_eager", function() {
    out <- dplyr::distinct(gpu_df, s, .keep_all = TRUE)
    gpu_sync()
    out
  }, calibration = "kernel")
})
