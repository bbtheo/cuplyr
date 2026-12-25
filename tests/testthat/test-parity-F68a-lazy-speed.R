# Lazy verb calls are cheap: recording a verb and lowering a plan must not infer
# the schema of the whole pending plan again, which grows with the square of its
# depth.
#
# Timings are medians of interleaved batches (timing_medians(), helper-timing.R),
# and the checks are ratios on the same machine, so they don't depend on the
# GPU's absolute speed. A ratio over its bound is measured again (up to 3
# attempts) only when it is under 2x that bound.

# every attempt's ratio num/den, e.g. "1.62 / 1.12"
f68s_ratios <- function(runs, num, den) {
  paste(sprintf("%.2f", vapply(runs, function(r) r[[num]] / r[[den]], numeric(1))), collapse = " / ")
}

f68s_chain <- function(d, k) {
  for (i in seq_len(k)) {
    d <- d |> mutate(x = x + 1) |> filter(x > -1e9) |> select(g, x, y, w)
  }
  d
}

test_that("recording a verb costs the same on a deep pending plan as on a shallow one", {
  skip_timing_under_check()
  skip_if_no_gpu()
  lz <- tbl_gpu(pipeline5_df(1000L), lazy = TRUE)
  shallow <- f68s_chain(lz, 1L)   # 3 pending nodes
  deep <- f68s_chain(lz, 40L)     # 120 pending nodes
  ratios <- function(t) {
    c(filter = t[["filter_deep"]] / t[["filter_shallow"]],
      mutate = t[["mutate_deep"]] / t[["mutate_shallow"]],
      summarise = t[["summarise_deep"]] / t[["summarise_shallow"]])
  }
  runs <- timing_retry(
    function() {
      timing_medians(list(
        filter_shallow = function() filter(shallow, y > 0.5),
        filter_deep = function() filter(deep, y > 0.5),
        mutate_shallow = function() mutate(shallow, q = x * y),
        mutate_deep = function() mutate(deep, q = x * y),
        summarise_shallow = function() summarise(group_by(shallow, g), m = mean(x)),
        summarise_deep = function() summarise(group_by(deep, g), m = mean(x))
      ), samples = 11L, target = 0.03, label = "F68a recording deep/shallow")
    },
    ok = function(t) all(ratios(t) < 1.5),
    retry_if = function(t) all(ratios(t) < 3)
  )
  t <- runs[[length(runs)]]
  for (v in c("filter", "mutate", "summarise")) {
    expect_lt(ratios(t)[[v]], 1.5,
              label = sprintf("%s() deep/shallow: %s (attempts)", v,
                              f68s_ratios(runs, paste0(v, "_deep"), paste0(v, "_shallow"))))
  }
})

test_that("collecting a plan costs time linear in its depth", {
  skip_if_no_gpu()
  lz <- tbl_gpu(pipeline5_df(1000L), lazy = TRUE)
  p10 <- f68s_chain(lz, 10L)   # 30 pending nodes
  p40 <- f68s_chain(lz, 40L)   # 120 pending nodes
  expect_equal(collect(p40), collect(f68s_chain(tbl_gpu(pipeline5_df(1000L), lazy = FALSE), 40L)))
  # 4x the nodes: linear work is ~4x.
  skip_timing_under_check()
  runs <- timing_retry(
    function() {
      timing_medians(list(c10 = function() collect(p10), c40 = function() collect(p40)),
                     samples = 11L, target = 0.03, label = "F68a collect c40/c10")
    },
    ok = function(t) t[["c40"]] / t[["c10"]] < 6,
    retry_if = function(t) t[["c40"]] / t[["c10"]] < 12
  )
  t <- runs[[length(runs)]]
  expect_lt(t[["c40"]] / t[["c10"]], 6,
            label = sprintf("collect c40/c10: %s (attempts)", f68s_ratios(runs, "c40", "c10")))
})

test_that("a 5-verb pipeline is no slower lazy than eager at 1e3 and 1e6 rows", {
  skip_if_no_gpu()
  for (n in c(1e3, 1e6)) {
    df <- pipeline5_df(n)
    eg <- tbl_gpu(df, lazy = FALSE)
    lz <- tbl_gpu(df, lazy = TRUE)
    expect_equal(collect(pipeline5(lz)), collect(pipeline5(eg)))
    if (!timing_enabled()) next
    runs <- timing_retry(
      function() {
        timing_medians(list(
          eager = function() collect(pipeline5(eg)),
          lazy = function() collect(pipeline5(lz))
        ), samples = 11L, target = 0.15, label = sprintf("F68a lazy vs eager n=%g", n))
      },
      ok = function(t) t[["lazy"]] <= t[["eager"]],
      retry_if = function(t) t[["lazy"]] / t[["eager"]] < 1.1
    )
    t <- runs[[length(runs)]]
    expect_lte(t[["lazy"]], t[["eager"]],
               label = sprintf("lazy %.3f ms at n = %g (eager %.3f ms); lazy/eager over attempts: %s",
                               1e3 * t[["lazy"]], n, 1e3 * t[["eager"]],
                               f68s_ratios(runs, "lazy", "eager")))
    rm(eg, lz)
    gc()
  }
})

test_that("the perf gate times lazy recording + collect of a 5-verb pipeline at 1e3 rows", {
  cl <- perf_gate_call("lazy_pipeline5_1e3")
  expect_identical(cl$calibration, "kernel")
  # the timed closure records the plan inside the call (not a prebuilt plan)
  body_txt <- paste(deparse(cl[[3]]), collapse = " ")
  expect_match(body_txt, "collect")
  expect_match(body_txt, "summarise")
})
