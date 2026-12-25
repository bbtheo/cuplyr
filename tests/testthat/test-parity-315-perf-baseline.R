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

# =============================================================================
# tools/perf-gate.R: perf ids retired with a renamed or removed benchmark
# =============================================================================

s315_perf_gate <- function(repo, ids, rows, args = character()) {
  files <- withr::local_tempdir("cuplyr315p-")
  b <- file.path(files, "perf_baseline.json")
  s315_write_perf_baseline(b, ids)
  p <- file.path(files, "perf.tsv")
  s315_write_tsv(data.frame(file = "test-perf-regression.R", test = paste0("perf: ", rows$id),
                            status = rows$status, stringsAsFactors = FALSE), p)
  out <- file.path(files, "out")
  dir.create(out)
  r <- s315_rscript(repo, "perf-gate.R", c("--baseline", b, "--perf", p, "--out", out, args))
  r["retired"] <- list(s315_read_list(out, "perf_retired.txt"))
  r
}

s315_perf_repo <- function(frame = parent.frame()) {
  dir <- normalizePath(withr::local_tempdir("cuplyr315q-", .local_envir = frame))
  s315_git_init(dir)
  s315_write(dir, "tests/testthat/test-perf-regression.R", 'test_that("perf: a", { })')
  s315_commit(dir, "base")
  dir
}

s315_perf_rows <- data.frame(id = c("a", "b"), status = c("pass", "pass"), stringsAsFactors = FALSE)

test_that("#315 extra, perf-gate: an id with no row is retired when the benchmarks file changes, else a failure", {
  s315_skip()
  repo <- s315_perf_repo()
  # the benchmarks file is as on main: a vanished id fails and is named
  r0 <- s315_perf_gate(repo, c("a", "b", "gone"), s315_perf_rows, c("--base-ref", "main"))
  expect_identical(r0$status, 3L, info = s315_info(r0))
  expect_true(any(grepl("^perf: FAIL.*gone", r0$output)), info = s315_info(r0))
  expect_identical(r0$retired, character())

  # the candidate changes it (a renamed or removed benchmark): retired, listed
  writeLines('test_that("perf: b", { })', file.path(repo, "tests", "testthat", "test-perf-regression.R"))
  r1 <- s315_perf_gate(repo, c("a", "b", "gone"), s315_perf_rows, c("--base-ref", "main"))
  expect_identical(r1$status, 0L, info = s315_info(r1))
  expect_true(any(grepl("^perf: PASS.*retired: gone", r1$output)), info = s315_info(r1))
  expect_identical(r1$retired, "gone")

  # no base ref, no retirement
  r2 <- s315_perf_gate(repo, c("a", "b", "gone"), s315_perf_rows)
  expect_identical(r2$status, 3L, info = s315_info(r2))

  # a benchmark that is still there but skipped (or failed) is never retired
  skipped <- data.frame(id = c("a", "b", "gone"), status = c("pass", "pass", "skip"), stringsAsFactors = FALSE)
  r3 <- s315_perf_gate(repo, c("a", "b", "gone"), skipped, c("--base-ref", "main"))
  expect_identical(r3$status, 3L, info = s315_info(r3))
  expect_true(any(grepl("^perf: FAIL.*gone", r3$output)), info = s315_info(r3))

  # an unchanged baseline: no list
  r4 <- s315_perf_gate(repo, c("a", "b"), s315_perf_rows, c("--base-ref", "main"))
  expect_identical(r4$status, 0L, info = s315_info(r4))
  expect_identical(r4$retired, character())
  expect_identical(r4$output, "perf: PASS")
})

test_that("#315 extra, perf-gate: only an id the change removed from the benchmarks file is retired", {
  s315_skip()
  repo <- s315_perf_repo()
  s315_perf_file(repo, c("a", "b", "gone"))
  s315_commit(repo, "three benchmarks")
  ids <- c("a", "b", "gone")

  # removed by the candidate: retired
  s315_perf_file(repo, c("a", "b"))
  r1 <- s315_perf_gate(repo, ids, s315_perf_rows, c("--base-ref", "main"))
  expect_identical(r1$status, 0L, info = s315_info(r1))
  expect_identical(r1$retired, "gone")

  # still defined, but behind an `if` that is false: the file changed, the
  # benchmark did not run, and it is not retired
  s315_perf_file(repo, c("a", "b", "gone"), wrap = "gone")
  r2 <- s315_perf_gate(repo, ids, s315_perf_rows, c("--base-ref", "main"))
  expect_identical(r2$status, 3L, info = s315_info(r2))
  expect_identical(r2$retired, character())
  expect_true(any(grepl("^perf: FAIL \\(1 baseline id\\(s\\) without a pass row: gone;.*still defined.*did not run.*: gone\\)",
                        r2$output)), info = s315_info(r2))

  # the test renamed away but the call left behind: still defined
  writeLines(c('test_that("perf: a", { })', 'test_that("perf: b", { })',
               'test_that("perf: other", { expect_no_perf_regression("gone", function() NULL) })'),
             file.path(repo, "tests", "testthat", "test-perf-regression.R"))
  r3 <- s315_perf_gate(repo, ids, s315_perf_rows, c("--base-ref", "main"))
  expect_identical(r3$status, 3L, info = s315_info(r3))
  expect_identical(r3$retired, character())

  # an id that is a prefix of a defined one is not "defined" by it
  s315_perf_file(repo, c("a", "b", "gone_too"))
  r4 <- s315_perf_gate(repo, ids, s315_perf_rows, c("--base-ref", "main"))
  expect_identical(r4$status, 0L, info = s315_info(r4))
  expect_identical(r4$retired, "gone")
})

test_that("#315 extra, perf-gate: --main-ref lists a benchmark main added after the merge base, neither retired nor failed", {
  s315_skip()
  repo <- s315_perf_repo()
  s315_perf_file(repo, c("a", "b"))
  s315_commit(repo, "the branch point")
  base <- s315_git(repo, "rev-parse", "HEAD")
  s315_perf_file(repo, c("a", "b", "on_main"))
  s315_commit(repo, "main adds a benchmark")
  s315_git(repo, "checkout", "-q", "--detach", base)
  ids <- c("a", "b", "on_main")

  r <- s315_perf_gate(repo, ids, s315_perf_rows, c("--base-ref", base, "--main-ref", "main"))
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_identical(r$retired, character())
  expect_true(any(grepl("^perf: 1 baseline id\\(s\\) added on main after this branch.*merge origin/main.*: on_main$",
                        r$output)), info = s315_info(r))
  expect_true("perf: PASS" %in% r$output, info = s315_info(r))

  # the branch edits the file too: still not retired
  s315_perf_file(repo, c("a", "b", "c"))
  r2 <- s315_perf_gate(repo, ids, s315_perf_rows, c("--base-ref", base, "--main-ref", "main"))
  expect_identical(r2$status, 0L, info = s315_info(r2))
  expect_identical(r2$retired, character())

  # without --main-ref (the gate's call) the same run retires it, as an id
  # defined nowhere in a changed file
  r3 <- s315_perf_gate(repo, ids, s315_perf_rows, c("--base-ref", base))
  expect_identical(r3$retired, "on_main")
})

test_that("#315 extra, perf ratchet: retired ids leave the baseline, observed ids and the calibration never do", {
  s315_skip()
  lib <- new.env()
  sys.source(file.path(s315_root(), "tools", "perf-ratchet-lib.R"), envir = lib)
  dir <- withr::local_tempdir("cuplyr315k-")
  b <- file.path(dir, "baseline.json")
  s315_write_perf_baseline(b, c("a", "gone", "kept"))
  obs <- file.path(dir, "obs.tsv")
  writeLines(c("id\tcalibration\tcurrent_s\traw_scale\tscale\tobserved_s\titerations\treps",
               "a\tkernel\t0.01\t1\t1\t0.01\t5\t1"), obs)
  summ <- file.path(dir, "summary.txt")
  writeLines(c("suite: PASS", "perf: PASS", "conformance: PASS"), summ)
  out <- file.path(dir, "out")
  dir.create(out)
  # `a` was observed this gate, so it can't be retired even if listed
  lib$perf_ratchet_run(b, obs, summ, out, commit = "abc", retired = c("gone", "a", "_calibration", "nope"))
  after <- jsonlite::fromJSON(paste(readLines(b), collapse = "\n"), simplifyVector = FALSE)
  expect_false("gone" %in% names(after))
  expect_true(all(c("a", "kept", "_calibration", "_calibration_transfer") %in% names(after)))
  expect_true("gone retired" %in% readLines(file.path(out, "perf_ratchet.txt")))
  expect_true("perf baseline: gone retired" %in% readLines(summ))

  # a gate that did not pass changes nothing
  s315_write_perf_baseline(b, c("a", "gone"))
  writeLines(c("suite: PASS", "perf: FAIL", "conformance: PASS"), summ)
  expect_null(lib$perf_ratchet_run(b, obs, summ, out, commit = "abc", retired = "gone"))
  expect_true("gone" %in% names(jsonlite::fromJSON(paste(readLines(b), collapse = "\n"), simplifyVector = FALSE)))
})
