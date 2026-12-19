# Performance-regression benchmarks
#
# These guard against silent performance regressions as core-execution code
# (filter/mutate/arrange/summarise/join, the AST optimizer, transfer layer)
# is rewritten. They complement the correctness oracles (helper-oracle.R):
# this file never checks *values*, only *wall-clock time* relative to a
# recorded baseline (see helper-perf.R for the full harness contract).
#
# Opt-in and machine-specific: every benchmark is skipped unless
# CUPLYR_PERF=1 is set (see expect_no_perf_regression()). The package must be
# loaded from an optimized (-O2) build: pkgload::load_all() defaults to
# debug = TRUE, which recompiles any edited .cpp at -O0 and makes timings
# meaningless (expect_no_perf_regression() refuses such a build). So build and
# load like this, from the worktree root. To (re)record baselines on this
# machine:
#
#   CUPLYR_PERF=1 CUPLYR_PERF_RECORD=1 pixi run Rscript -e \
#     'source("tools/ensure-optimized.R"); cuplyr_ensure_optimized_dll("."); pkgload::load_all(quiet=TRUE, debug=FALSE); testthat::test_file("tests/testthat/test-perf-regression.R")'
#
# and to check against the recorded baseline:
#
#   CUPLYR_PERF=1 pixi run Rscript -e \
#     'source("tools/ensure-optimized.R"); cuplyr_ensure_optimized_dll("."); pkgload::load_all(quiet=TRUE, debug=FALSE); testthat::test_file("tests/testthat/test-perf-regression.R")'
#
# The baseline is adaptive: after a fully passing merge gate, tools/merge-queue
# lowers an entry to the slower of its last two observations and adds new
# ids (tools/perf-ratchet; the gate records them via CUPLYR_PERF_OBSERVATIONS,
# see helper-perf.R). Re-recording is Theo's, as is raising an entry
# (tools/perf-baseline-set). A re-record takes no merge.lock, so don't start
# one while tools/merge-queue is running: it could overwrite or lose a ratchet.
#
# The calibration probes are measured once per process, at the first
# benchmark that uses each. The kernel probe reads ~0.7x its baseline in this
# file's process and ~1.2x in a bare session or on a repeat measurement (see
# perf_calibration_time() in helper-perf.R). That no longer matters: it never
# widens a kernel threshold and only errors above 1.5x. The transfer probe
# does widen transfer thresholds, so run the whole file the way the gate
# does when comparing numbers with gate logs.

# =============================================================================
# GPU warm-up (file start)
# =============================================================================
#
# Force GPU clocks out of idle (P8) before any benchmark in this file is
# timed -- see perf_warm_gpu() in helper-perf.R for why. Idempotent per
# process; expect_no_perf_regression() also calls this defensively so
# benchmarks are protected even if this file-level call is skipped (e.g.
# test_file() run without going through the whole suite).
if (identical(Sys.getenv("CUPLYR_PERF"), "1") && has_gpu()) {
  perf_warm_gpu()
}

# =============================================================================
# Shared test data (built once per test-file run, not per benchmark)
# =============================================================================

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

# Phase 7 J9: a small, deliberately-narrow-range probe for the non-equi
# (join_by(id >= id2)) benchmark below. perf_big_df's `id` is uniform over
# 1:5000 across 1e6 rows; this probe's 100 rows have `id2` uniform over the
# narrow high sub-range 4901:5000 (one row per value, no duplicates). Only
# left rows with id >= 4901 (~2% of 1e6 = ~20000 rows) can match anything at
# all, and each of those matches at most 100 right rows (fewer for smaller
# id) -- average ~50 matches per qualifying left row, for a total output on
# the order of ~1e6 rows, the same order of magnitude as this file's other
# "kernel"-calibrated (compute-bound, not fan-out-dominated) benchmarks. A
# uniform-range probe over the FULL 1:5000 span (like perf_join_probe_df)
# would instead fan out closer to a near-cartesian ~1e8 rows for `>=`, which
# is deliberately avoided here.
perf_join_nonequi_probe_df <- local({
  data.frame(
    id2 = 4901:5000,
    w2 = runif(100)
  )
})

# =============================================================================
# filter()
# =============================================================================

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

# =============================================================================
# mutate()
# =============================================================================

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

# =============================================================================
# select()
# =============================================================================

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

# =============================================================================
# arrange() - multi-key with desc() and ties
# =============================================================================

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

# =============================================================================
# mutate() with repeated handler subtrees (#17)
#
# round() is evaluated by its own kernel, so `round(x, 2)` in four dots is
# computed once and read three times. The benchmark times the mutate itself
# (gpu_sync(), no collect or CPU step) and fails on the CPU fallback, so a loss
# of the sharing is the only thing that moves it. At 1e6 rows the mutate took
# 2.0 ms with the sharing and 4.2 ms without (cuplyr:::gpu_cse_enable(FALSE)),
# a ratio of 2.1 against the 1.5 the gate allows.
# =============================================================================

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

# =============================================================================
# mutate() with a logarithm (#271)
#
# The perf gate had no benchmark that calls a logarithm. log10(), log2(),
# log(x, 10) and log(x, 2) are computed as log(x) / log(base), which can differ
# from base R in the last bit; that is kept for speed, so a slowdown here must
# be seen. Both time the mutate itself (gpu_sync(), no collect) and fail on the
# CPU fallback; the lazy one runs the plan with compute().
# =============================================================================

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

# =============================================================================
# group_by() |> summarise()
# =============================================================================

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

# #22: arithmetic around reducers (the issue's three examples). The reducers are
# aggregated and the arithmetic is one mutate on the 20-row result; before #22
# these dots ran on the CPU.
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

# F74: summarise() on a `.drop = FALSE` table with fixed group keys (a lazy
# semi_join() empties half of the 2e4 character-key groups). The cost over a
# plain grouped summarise is the observed-key download/match and one gather;
# before F74 this whole call ran on the CPU. Calibration "kernel": compute
# bound, a 2e4-row result.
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

# F33/F74: summarise() on a `group_by(.drop = FALSE)` factor key (no fixed
# keys) with 5e4 levels, half of them never observed. Everything this path
# adds over a plain grouped summarise is per-group R work on the keys (the
# level expansion, the observed-key match); F74 round 3 found it had doubled
# through a per-element `lengths()` on the `.rows` list_of. Calibration
# "kernel", like the fixed-keys benchmark above.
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

# =============================================================================
# Window functions (Phase 5) - grouped mutate()
#
# Calibration class: "kernel" -- like the other grouped-mutate/summarise
# benchmarks above, these are compute-heavy (a groupby-scan or groupby-
# aggregate pass over 1M rows, ~200 rows/group across 20 groups) and
# transfer-light (result stays the same 1M-row shape as the input, no
# fan-out like the join benchmarks below). Missing baseline entries for
# these 3 new ids skip cleanly (see helper-perf.R) until first recorded --
# added in Phase 5 task W9 per the design doc's perf policy.
# =============================================================================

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

# =============================================================================
# left_join()
#
# Calibration class: "transfer". perf_big_df's `id` is sampled uniformly
# from 1:5000 over 1e6 rows (~200 rows/id); perf_join_probe_df's `id` is
# sampled uniformly from the same 1:5000 range over 5e4 rows (~10 rows/id).
# A left join therefore fans out to roughly 200*10 = 2000 matches per id
# across 5000 ids -- on the order of 1e7 output rows, ~10x the row count of
# transfer_roundtrip's collect() (1e6 rows). At recorded baseline times
# (~0.44s for the join vs ~0.01-0.03s for filter/mutate/select/arrange on
# the same-sized 1e6-row input, and ~0.056s for transfer_roundtrip's plain
# 1e6-row round trip), the join's cost scales with the size of the
# *collected* result, not the input -- i.e. it is dominated by the
# device->host transfer of a ~10x-larger result, not by kernel work. That
# makes it a transfer-bound benchmark despite doing a hash join internally.
#
# Phase 7 J5: this fixture's ~200 rows/id x ~10 rows/id key distribution is
# a genuine many-to-many pattern, so `left_join()`'s default `relationship =
# NULL`/`multiple = "all"` now raises dplyr's own "unexpected many-to-many
# relationship" advisory warning (check_join_cardinality(), R/join.R) on
# every iteration -- expected and harmless (confirmed: still 17/17 on the
# perf gate: the warning is a handful of string-formatting/condition-
# dispatch calls, utterly dwarfed by this benchmark's multi-MB device->host
# transfer), but suppressWarnings() keeps it from cluttering every perf run
# with a duplicate warning per timed iteration.
# =============================================================================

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

# =============================================================================
# semi_join() (Phase 7 J9)
#
# Calibration class: "kernel" -- unlike left_join()'s fan-out-bound benchmark
# above, semi_join() never duplicates rows: the result is a subset of
# perf_big_df's own 1e6 rows (bounded above by 1e6, same order of magnitude
# as filter_chain/mutate_chain/etc.), so this benchmark is compute-bound
# (the filtered_join build+probe pass) like the other native-verb kernel
# benchmarks, not transfer-bound like the fan-out mutating joins.
# perf_join_probe_df's 5e4 rows sampled uniformly over 1:5000 almost
# certainly cover every distinct `id` value perf_big_df has, so this
# benchmark exercises the real filtered_join machinery against a
# realistically-sized build table without collapsing to a trivial no-op.
# =============================================================================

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

# =============================================================================
# Non-equi join_by() (Phase 7 J9)
#
# Calibration class: "kernel" -- a join_by(id >= id2) against
# perf_join_nonequi_probe_df's deliberately narrow-range 100-row probe (see
# that fixture's own comment above for the fan-out derivation): output is on
# the order of ~1e6 rows, the same order of magnitude as perf_big_df itself,
# so this benchmark is dominated by gpu_cond_join()'s conditional_join()
# compute pass (no equi component in this condition), not by transferring a
# huge fan-out result.
# =============================================================================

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

# =============================================================================
# Filtered default join (#112)
#
# A default inner_join() of a 2e6-row table (sorted by `distance`) with a
# 20-row dimension table, then a filter on one column of each side. dplyr's
# many-to-many check reads the keys of the full inputs, so the optimizer pushes
# each condition into its input and the join checks `carrier` of the unfiltered
# tables first: y's 20 keys are distinct, so that is one distinct count of 20
# rows and the join never sees the filtered-out rows. Over parquet the
# conditions also reach the reader (the file is sorted by `distance`, so the
# row-group statistics skip the ~93% of rows `distance > 2800L` drops). The
# result is a one-row summary, so nothing but
# the join and the filters is timed.
#
# Calibration class: "kernel" -- hash join and filter of a few 1e5 rows; the
# parquet variant adds the file read (in the page cache after the write).
# =============================================================================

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

# The same join with `unmatched = "error"`: every x row has a match and every y
# row is matched, which two anti joins of the unfiltered keys (against y's 20
# rows, and y's 20 rows against x's) show without a join of the key columns.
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

# The same join on an integer key in x and a double key in y: the check counts
# y's 20 keys, already of the common type (no join of the key columns; only the
# filtered x keys are cast, for the join).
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

# =============================================================================
# Fused lazy pipeline - exists specifically to catch optimizer regressions
# (lost fusion/pushdown across filter/mutate/select).
# =============================================================================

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

# =============================================================================
# Parquet read path (F85: the reader, its footer probes and collect())
#
# Calibration class: "transfer" -- like transfer_roundtrip, 1e6 rows come to the
# host at collect(); the file is in the page cache after the write above it.
# =============================================================================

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

# =============================================================================
# CSV read path (#226: libcudf's CSV reader, the type guess of read_csv_gpu()
# and the conversions to the types readr gives)
#
# Calibration class: "transfer" -- the table is collected at the end, as in
# parquet_read. What is timed is the whole read: the header and the guess (one
# parse of the file as text), the typed read, and collect(). The file (about
# 25 MB: two numeric columns, an integer key, a string and a date) is written
# once, outside the timing.
# =============================================================================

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

# =============================================================================
# Parquet write path (#34: the sliced writer; 1e6 rows is one slice)
#
# Calibration class: "transfer" -- like parquet_read, the file goes through the
# page cache to disk; the encode is a kernel but the sink is the larger part.
# =============================================================================

test_that("perf: parquet_write", {
  skip_if_no_gpu()
  skip_if_not(identical(Sys.getenv("CUPLYR_PERF"), "1"), "CUPLYR_PERF not set")
  path <- withr::local_tempfile(fileext = ".parquet")
  g <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("parquet_write", function() {
    write_parquet_gpu(g, path)
  }, calibration = "transfer")
})

# A footer of 2,500 row groups (four columns, 10,000 chunks) and a pushed
# integer filter that keeps one of them: the time is the footer work (libcudf's
# metadata, the stats filter and the fail-safe footer pass of #33, run at open
# and again at collect()), not the transfer, so the class is "kernel".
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

# =============================================================================
# Transfer layer (guards df -> GPU -> R round trip in isolation)
#
# Calibration class: "transfer" -- this benchmark *is* the transfer probe's
# shape (tbl_gpu() construction + collect(), no compute in between), so it
# is the canonical transfer-bound case.
# =============================================================================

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

# =============================================================================
# Checked integer arithmetic and rolling windows (F61)
#
# Calibration class: "kernel". These calls take 1-3 ms at 1e6 rows, so a
# collect() of the result would drown them in the device->host copy. Each body
# runs the verb and then fences with gpu_sync() (every verb returns when its
# work is queued): an eager mutate() executes inside the call, a lazy plan
# through compute(). perf_time() batches the calls into >= 50 ms samples (F52).
# =============================================================================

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

# #332: bind_rows() of two eager tables whose factor columns have different
# level sets: the level union is built and the codes of both sides are remapped
# on the GPU (bind_rows() of eager inputs runs at once). The tables are built
# once at file level. Calibration "kernel". Like the F61 bodies above, the call
# is fenced with gpu_sync() and not collected: downloading the 1e6-row result
# would time the device->host copy instead of the remap, and dozens of such
# downloads early in the file shifted the later download-heavy benchmarks
# (join_left, transfer_download_1e7).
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

# F68a: R-side cost of a lazy verb pipeline. F62's 5-verb pipeline on a 1e3-row
# lazy table, with the plan RECORDED inside the timed call (the verbs' parsing,
# the optimizer, the lowering, collect()): at this size the GPU work is a few
# small kernels and the time is R's. Calibration "kernel".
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

# F68b: R-side floor of one EAGER verb call. Each verb on a 1e3-row table is a
# few small kernels, so its time is the verb's parsing, validation, metadata and
# wrapping in R (a result is never copied back to R). The closure runs one
# filter, mutate, select, arrange and grouped summarise. Calibration "kernel".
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

# F98: top-k. arrange() |> head() in a lazy plan and slice_min() select the cut
# value instead of sorting the table (a few ms at 1e6 rows). Calibration "kernel".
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

# F115: grouped slice_min() on a numeric key (5000 integer groups)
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

# #75: round(x, 2): the R-exact rule's arithmetic on the device, x of perf_big_df
test_that("perf: round_digits_eager", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(perf_big_df, lazy = FALSE)

  expect_no_perf_regression("round_digits_eager", function() {
    out <- dplyr::mutate(gpu_df, r = round(x, 2))
    gpu_sync()
    out
  }, calibration = "kernel")
})

# #75: summarise() with no expressions on a `.drop = FALSE` factor grouping with
# no empty group (keys only, no row indices)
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

# #75: a few hundred chained expressions in one mutate() (the cost per dot must
# not grow with the number of dots)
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

# #75: 101 quantile() probabilities over 1e4 groups in one reframe()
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

# =============================================================================
# #16: sorted inputs. Rows already in the order an operation would sort or group
# by skip that work (a cudf::is_sorted() check at run time, no table metadata).
# Eager, results kept on the device (gpu_sync() instead of a download).
# =============================================================================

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

# Joins take no sorted route (a sort-merge join was measured slower than the hash
# join on realistic shapes and dropped); this id keeps the hash join on sorted keys
# honest.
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

# The checks must stay off where they would cost more than they save: UNSORTED
# keys at 1e6 rows (an int-key arrange() is 0.3 ms there and a check adds ~0.045 ms;
# the arrange and distinct thresholds sit above this size) and a sorted STRING key
# through distinct() (cudf::unique() is slower than the hash route on strings, so
# strings never take that route).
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
