# #315 item 3: the perf gate must not pass without a baseline.
#
# In gate and tools/perf runs (CUPLYR_PERF_OBSERVATIONS is set there) a
# missing, unreadable, unparsable or empty baseline, or a missing calibration
# entry for the benchmark's probe, is an error of class
# `cuplyr_perf_baseline_error`, never a skip. Outside those runs the old skips
# stay. A benchmark id the baseline does not hold yet is still timed, recorded
# and skipped (the merge queue's ratchet adds it).
#
# No GPU timing: the probes and the build check are mocked as in
# test-parity-F00-gate.R. tools/merge-gate's side (a pass row per baseline id)
# is in test-parity-315-gate-sandbox.R.

p315p_local_perf <- function(baseline_text = NULL, entries = NULL, observations = TRUE,
                             frame = parent.frame()) {
  path <- withr::local_tempfile(fileext = ".json", .local_envir = frame)
  if (!is.null(entries)) {
    perf_write_baseline(path, entries)
  } else if (!is.null(baseline_text)) {
    writeLines(baseline_text, path)
  }
  obs <- if (observations) withr::local_tempfile(fileext = ".tsv", .local_envir = frame) else NA
  record_var <- paste0("CUPLYR_PERF_", "RECORD")
  withr::local_envvar(
    c(CUPLYR_PERF = "1", CUPLYR_PERF_BASELINE = path, CUPLYR_PERF_OBSERVATIONS = obs),
    .local_envir = frame
  )
  withr::local_envvar(stats::setNames(NA, record_var), .local_envir = frame)
  rlang::local_bindings(
    perf_warm_gpu = function(...) invisible(FALSE),
    perf_current_calibration = function(...) 0.010,
    perf_current_calibration_transfer = function(...) 0.010,
    perf_build_is_optimized = function(...) TRUE,
    perf_binding_is_managed = function() FALSE,
    .env = environment(expect_no_perf_regression),
    .frame = frame
  )
  list(path = path, obs = obs)
}

p315p_entry <- function(s = 0.010) {
  list(median_s = s, recorded_at = "x", commit = "x", iterations = 5)
}

p315p_full <- function() {
  list(bench_k = p315p_entry(), bench_t = p315p_entry(),
       `_calibration` = p315p_entry(), `_calibration_transfer` = p315p_entry())
}

# "skip", "error:<class>" or "ran", without letting the condition escape
p315p_outcome <- function(expr) {
  tryCatch({
    suppressMessages(expr)
    "ran"
  },
  skip = function(s) "skip",
  cuplyr_perf_baseline_error = function(e) "error:cuplyr_perf_baseline_error",
  error = function(e) paste0("error:", class(e)[[1]]))
}

test_that("#315: a missing baseline is an error in an observation run, and nothing is timed", {
  p315p_local_perf()
  ran <- FALSE
  expect_identical(p315p_outcome(expect_no_perf_regression("bench_k", function() ran <<- TRUE)),
                   "error:cuplyr_perf_baseline_error")
  expect_false(ran)
})

test_that("#315: an empty, unparsable, non-object or entry-less baseline is an error in an observation run", {
  for (txt in list("", "   ", "this is not json {", "[1, 2, 3]", "{}")) {
    local({
      p315p_local_perf(baseline_text = txt)
      expect_identical(p315p_outcome(expect_no_perf_regression("bench_k", function() NULL)),
                       "error:cuplyr_perf_baseline_error",
                       label = sprintf("the outcome for baseline text %s", deparse(txt)))
    })
  }
})

test_that("#315: a baseline without the probe's calibration entry is an error in an observation run", {
  no_kernel <- p315p_full()
  no_kernel[["_calibration"]] <- NULL
  local({
    p315p_local_perf(entries = no_kernel)
    expect_identical(p315p_outcome(expect_no_perf_regression("bench_k", function() NULL, calibration = "kernel")),
                     "error:cuplyr_perf_baseline_error")
  })
  no_transfer <- p315p_full()
  no_transfer[["_calibration_transfer"]] <- NULL
  local({
    p315p_local_perf(entries = no_transfer)
    expect_identical(p315p_outcome(expect_no_perf_regression("bench_t", function() NULL, calibration = "transfer")),
                     "error:cuplyr_perf_baseline_error")
  })
})

test_that("#315: a new id is an error when the baseline lacks its calibration, even if the id is new", {
  no_kernel <- p315p_full()
  no_kernel[["_calibration"]] <- NULL
  p315p_local_perf(entries = no_kernel)
  expect_identical(p315p_outcome(expect_no_perf_regression("bench_new", function() NULL, calibration = "kernel")),
                   "error:cuplyr_perf_baseline_error")
})

test_that("#315: outside an observation run the old skips stay", {
  local({
    p315p_local_perf(observations = FALSE)
    expect_identical(p315p_outcome(expect_no_perf_regression("bench_k", function() NULL)), "skip")
  })
  local({
    p315p_local_perf(baseline_text = "this is not json {", observations = FALSE)
    expect_identical(p315p_outcome(expect_no_perf_regression("bench_k", function() NULL)), "skip")
  })
  no_kernel <- p315p_full()
  no_kernel[["_calibration"]] <- NULL
  local({
    p315p_local_perf(entries = no_kernel, observations = FALSE)
    expect_identical(p315p_outcome(expect_no_perf_regression("bench_k", function() NULL)), "skip")
  })
})

test_that("#315: a new id with a sound baseline is still timed, recorded and skipped", {
  skip_timing_under_check()
  p <- p315p_local_perf(entries = p315p_full())
  ran <- 0L
  expect_identical(
    p315p_outcome(expect_no_perf_regression("bench_new", function() {
      ran <<- ran + 1L
      Sys.sleep(0.002)
    })),
    "skip"
  )
  expect_gt(ran, 0L)
  obs <- utils::read.delim(p$obs, sep = "\t", stringsAsFactors = FALSE)
  expect_identical(obs$id, "bench_new")
})

test_that("#315: perf_read_baseline() keeps its lenient contract for its other callers", {
  missing <- tempfile(fileext = ".json")
  expect_identical(perf_read_baseline(missing), list())
  bad <- withr::local_tempfile(fileext = ".json")
  writeLines("not json {", bad)
  expect_identical(perf_read_baseline(bad), list())
})

test_that("#315: every perf benchmark sits in a test named `perf: <id>`, so the gate can map rows to ids", {
  path <- testthat::test_path("test-perf-regression.R")
  skip_if_not(file.exists(path), "test-perf-regression.R not available")
  exprs <- as.list(parse(path, keep.source = FALSE))
  ids_in <- function(e) {
    acc <- character()
    walk <- function(x) {
      if (is.call(x)) {
        if (identical(x[[1]], as.name("expect_no_perf_regression")) && length(x) >= 2L &&
            is.character(x[[2]])) {
          acc <<- c(acc, x[[2]])
        }
        for (a in as.list(x)) if (!missing(a)) walk(a)
      }
    }
    walk(e)
    acc
  }
  n <- 0L
  for (e in exprs) {
    ids <- ids_in(e)
    if (length(ids) == 0L) next
    expect_true(is.call(e) && identical(e[[1]], as.name("test_that")),
                label = sprintf("the benchmark(s) %s sit in a test_that() block", paste(ids, collapse = ", ")))
    expect_length(ids, 1L)
    expect_identical(e[[2]], paste0("perf: ", ids[[1]]))
    n <- n + 1L
  }
  expect_gt(n, 50L)
})
