# The per-call R cost of one eager verb. At 1e3 rows a verb is almost all R
# (parsing, validation, schema and metadata bookkeeping, wrapping): the GPU part
# of a filter() or mutate() is under 0.1 ms.
#
# Timings are medians of interleaved batches (timing_medians(), helper-timing.R).
# A run that misses a bound by under 10% is measured again (up to 3 attempts, 1 s
# apart); a larger miss fails at once, and the failure label lists every attempt.

# Limits, raised on 2026-12-24 (#379): the test machine has been slower since
# its 2026-12-19 system and BIOS update; the package did not change. To put
# them back, restore the old values below.
# Eager verb: was 0.5 ms; measured 0.65-0.67 (filter), 0.71-0.72 (mutate),
# 0.73-0.75 ms (summarise) over six full suite runs.
f68b_verb_limit <- 0.85e-3
# 5-verb pipeline: was 2.8 ms; measured 3.3-3.7 ms (1e3 and 1e6 rows) over the
# same runs.
f68b_pipeline_limit <- 4.2e-3

# every attempt's values, e.g. "0.512 / 0.498 ms"
f68b_attempts <- function(runs, v) {
  paste(sprintf("%.3f", vapply(runs, function(r) 1e3 * r[[v]], numeric(1))), collapse = " / ")
}

test_that("one eager verb on 1e3 rows takes under 0.85 ms", {
  skip_if_no_gpu()
  df <- pipeline5_df(1000L)
  eg <- tbl_gpu(df, lazy = FALSE)
  geg <- group_by(eg, g)
  tb <- tibble::as_tibble(df)
  same <- function(a, b) expect_equal(tibble::as_tibble(collect(a)), tibble::as_tibble(b))
  # the timed calls give dplyr's results
  same(filter(eg, x > 0.5), filter(tb, x > 0.5))
  same(mutate(eg, z = x * 2 + y), mutate(tb, z = x * 2 + y))
  same(select(eg, g, x), select(tb, g, x))
  same(arrange(eg, x), arrange(tb, x))
  same(summarise(geg, m = mean(x)), summarise(group_by(tb, g), m = mean(x)))
  skip_timing_under_check()
  fns <- list(
    filter = function() filter(eg, x > 0.5),
    mutate = function() mutate(eg, z = x * 2 + y),
    select = function() select(eg, g, x),
    arrange = function() arrange(eg, x),
    summarise = function() summarise(geg, m = mean(x))
  )
  runs <- timing_retry(
    function() timing_medians(fns, label = "F68b eager verbs 1e3"),
    ok = function(t) all(t < f68b_verb_limit),
    retry_if = function(t) all(t < f68b_verb_limit * 1.1),
    pause = 1
  )
  t <- runs[[length(runs)]]
  for (v in names(t)) {
    expect_lt(t[[v]], f68b_verb_limit,
              label = sprintf("eager %s() at 1e3 rows: %s ms (attempts)", v, f68b_attempts(runs, v)))
  }
})

test_that("a 5-verb pipeline takes under 4.2 ms in both modes", {
  skip_if_no_gpu()
  for (n in c(1e3, 1e6)) {
    df <- pipeline5_df(n)
    eg <- tbl_gpu(df, lazy = FALSE)
    lz <- tbl_gpu(df, lazy = TRUE)
    ref <- pipeline5(tibble::as_tibble(df))
    expect_equal(tibble::as_tibble(collect(pipeline5(eg))), ref)
    expect_equal(tibble::as_tibble(collect(pipeline5(lz))), ref)
    if (!timing_enabled()) next
    runs <- timing_retry(
      function() {
        timing_medians(list(
          eager = function() collect(pipeline5(eg)),
          lazy = function() collect(pipeline5(lz))
        ), samples = 11L, target = 0.15, label = sprintf("F68b pipeline n=%g", n))
      },
      ok = function(t) all(t < f68b_pipeline_limit),
      retry_if = function(t) all(t < f68b_pipeline_limit * 1.1),
      pause = 1
    )
    t <- runs[[length(runs)]]
    for (m in names(t)) {
      expect_lt(t[[m]], f68b_pipeline_limit,
                label = sprintf("%s pipeline at n = %g: %s ms (attempts)", m, n,
                                f68b_attempts(runs, m)))
    }
    rm(eg, lz)
    gc()
  }
})

test_that("the perf gate times single eager verbs at 1e3 rows", {
  cl <- perf_gate_call("eager_verb_floor_1e3")
  expect_identical(cl$calibration, "kernel")
  body_txt <- paste(deparse(cl[[3]]), collapse = " ")
  for (verb in c("filter", "mutate", "select", "arrange", "summarise")) {
    expect_match(body_txt, paste0("\\b", verb, "\\("), info = verb)
  }
  # the R-side floor: the closure does not copy results back to R
  expect_no_match(body_txt, "collect")
})
