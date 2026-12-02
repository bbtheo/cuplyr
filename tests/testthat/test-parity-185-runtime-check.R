# #185: the GPU release check for the downloaded runtime.
#
# tools/runtime-check installs a release candidate's runtime and binding into
# a fresh CUPLYR_CACHE_DIR, makes sure the managed binding is the one in use,
# and runs the full suite, the dplyr conformance suite and the perf gate
# against it, then an upgrade from the previous lock. A real run takes 40-50
# minutes under the GPU lock, so it is not run here: these tests cover
#
#   - the script's arguments, its usage errors and its --dry-run plan (nothing
#     is created, fetched or installed; every call here passes --dry-run so a
#     missing check can't start a real run)
#   - what the script must never do (write a perf or conformance baseline, keep
#     the development binding)
#   - the runners' managed mode (CUPLYR_TEST_MANAGED=1): it refuses to run any
#     test against a binding that is not the managed runtime's
#   - skip_if_managed_binding(), the skip for tests that check the development
#     build itself
#
# The real run against a local release candidate is the acceptance evidence.
# Source checkout only: tools/ and .git are needed.

p185_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) || !dir.exists(file.path(root, "tools"))) {
    testthat::skip("not in a source checkout; tools/ is not shipped")
  }
  normalizePath(root)
}

# The script reads git (its default --ref, the main checkout's baselines); a
# tree exported without .git (as the release check itself runs the suite) can't
# run it.
p185_skip_unless_git <- function() {
  root <- p185_root()
  skip_if_not(file.exists(file.path(root, ".git")), "not a git checkout")
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  skip_if(!nzchar(Sys.which("bash")) || !nzchar(Sys.which("git")), "bash or git not available")
  skip_if_not_installed("processx")
  root
}

p185_script <- function() {
  path <- file.path(p185_root(), "tools", "runtime-check")
  if (!file.exists(path)) stop("tools/runtime-check does not exist", call. = FALSE)
  path
}

p185_text <- function(path) paste(readLines(path, warn = FALSE), collapse = "\n")

# The environment with `unset` removed and `set` added.
p185_env <- function(set = character(), unset = character()) {
  env <- Sys.getenv()
  env <- env[!names(env) %in% c(unset, names(set))]
  c(stats::setNames(as.character(env), names(env)), set)
}

# Run tools/runtime-check: list(status, stdout, stderr, out = both, lines).
p185_run <- function(args, timeout = 120) {
  res <- processx::run("bash", c(p185_script(), args), error_on_status = FALSE,
                       timeout = timeout, wd = p185_root(),
                       env = p185_env(unset = "CUPLYR_BINDING"))
  res$out <- paste(res$stdout, res$stderr, sep = "\n")
  res$lines <- strsplit(res$stdout, "\n", fixed = TRUE)[[1L]]
  res
}

# A lock directory like the one a release candidate brings: a copy of the
# tree's own inst/runtime/.
p185_lock_dir <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p185-lock-", .local_envir = env)
  src <- file.path(p185_root(), "inst", "runtime")
  file.copy(list.files(src, full.names = TRUE), dir)
  dir
}

p185_out_path <- function(env = parent.frame()) {
  parent <- withr::local_tempdir("p185-out-", .local_envir = env)
  file.path(parent, "check")
}

# The `key value` lines of a --dry-run plan whose key is `key`, values only.
p185_plan <- function(lines, key) {
  hit <- lines[startsWith(lines, paste0(key, " "))]
  substring(hit, nchar(key) + 2L)
}

p185_steps <- function(lines) {
  sub(" .*$", "", p185_plan(lines, "step"))
}

# --- the script ----------------------------------------------------------------------

test_that("tools/runtime-check is an executable bash script that parses", {
  p185_skip_unless_git()
  path <- p185_script()
  expect_true(file.access(path, 1L) == 0L)
  expect_match(readLines(path, n = 1L), "^#!/usr/bin/env bash")
  res <- processx::run("bash", c("-n", path), error_on_status = FALSE)
  expect_identical(res$status, 0L, info = res$stderr)
  # git records it as executable, so a clone can run it
  mode <- processx::run("git", c("-C", p185_root(), "ls-files", "-s", "tools/runtime-check"),
                        error_on_status = FALSE)$stdout
  expect_match(mode, "^100755 ")
})

test_that("--help prints the usage with every option and exits 0", {
  p185_skip_unless_git()
  res <- p185_run("--help")
  expect_identical(res$status, 0L, info = res$out)
  for (opt in c("--out", "--release", "--lock", "--mirror", "--ref", "--wheels", "--previous-ref",
                "--previous-lock", "--previous-mirror", "--steps", "--dry-run")) {
    expect_match(res$stdout, opt, fixed = TRUE, info = opt)
  }
  expect_match(res$stdout, "CUPLYR_CACHE_DIR", fixed = TRUE)
})

test_that("usage errors exit 2 and create nothing", {
  p185_skip_unless_git()
  lock <- p185_lock_dir()
  bad_lock <- withr::local_tempdir("p185-badlock-")
  writeLines("x", file.path(bad_lock, "binding.tsv"))
  full <- withr::local_tempdir("p185-full-")
  writeLines("x", file.path(full, "something"))
  missing_dir <- file.path(withr::local_tempdir("p185-missing-"), "nope")

  cases <- list(
    list(args = character(), why = "no arguments", pattern = "--out"),
    list(args = c("--bogus"), why = "an unknown option", pattern = "--bogus"),
    list(args = c("--lock", lock), why = "no --out", pattern = "--out"),
    list(args = c("--out", "OUT"), why = "neither --release nor --lock", pattern = "--release|--lock"),
    list(args = c("--out", "OUT", "--release", "binding-0.3.0", "--lock", lock),
         why = "both --release and --lock", pattern = "--release|--lock"),
    list(args = c("--out", full, "--lock", lock), why = "a non-empty --out", pattern = "empty"),
    list(args = c("--out", "OUT", "--lock", bad_lock), why = "a lock without runtime.dcf",
         pattern = "runtime.dcf"),
    list(args = c("--out", "OUT", "--lock", missing_dir), why = "a --lock that does not exist",
         pattern = "nope"),
    list(args = c("--out", "OUT", "--lock", lock, "--mirror", missing_dir),
         why = "a --mirror that does not exist", pattern = "nope"),
    list(args = c("--out", "OUT", "--lock", lock, "--previous-lock", bad_lock),
         why = "a previous lock without runtime.dcf", pattern = "runtime.dcf"),
    list(args = c("--out", "OUT", "--lock", lock, "--steps", "suite,bogus"),
         why = "an unknown step", pattern = "bogus"),
    list(args = c("--out", "OUT", "--lock", lock, "--ref", "no-such-ref-p185"),
         why = "a --ref that is not a commit", pattern = "no-such-ref-p185")
  )
  for (case in cases) {
    out <- p185_out_path()
    args <- ifelse(case$args == "OUT", out, case$args)
    res <- p185_run(c(args, "--dry-run"))
    expect_identical(res$status, 2L, info = paste(case$why, res$out, sep = ": "))
    expect_match(res$stderr, case$pattern, info = case$why)
    expect_false(dir.exists(out), info = case$why)
  }
  # the non-empty directory is left as it was
  expect_identical(list.files(full), "something")
})

test_that("--dry-run prints the plan for a local candidate and creates nothing", {
  p185_skip_unless_git()
  lock <- p185_lock_dir()
  mirror <- withr::local_tempdir("p185-mirror-")
  out <- p185_out_path()
  res <- p185_run(c("--out", out, "--lock", lock, "--mirror", mirror, "--dry-run"))
  expect_identical(res$status, 0L, info = res$out)
  expect_false(dir.exists(out))

  expect_length(p185_plan(res$lines, "tree"), 1L)
  expect_identical(p185_plan(res$lines, "lock"), normalizePath(lock))
  expect_length(p185_plan(res$lines, "mirror"), 1L)
  expect_match(p185_plan(res$lines, "mirror"), normalizePath(mirror), fixed = TRUE)
  # the install goes to a cache inside --out, never the user's cache
  expect_identical(p185_plan(res$lines, "cache"), file.path(normalizePath(dirname(out)), "check", "cache"))
  # perf and conformance are compared with the main checkout's baselines, read only
  expect_match(p185_plan(res$lines, "perf-baseline"), "scratchpad/perf_baseline\\.json$")
  expect_match(p185_plan(res$lines, "conformance-baseline"), "scratchpad/parity/conformance_baseline\\.tsv$")
  # every step, in order; no previous release given, so no upgrade
  expect_identical(p185_steps(res$lines), c("install", "managed", "suite", "conformance", "perf", "upgrade"))
  expect_match(p185_plan(res$lines, "step")[[6L]], "^upgrade skipped")
})

test_that("--out is taken as given: an absolute path with missing parents, never the working directory", {
  p185_skip_unless_git()
  lock <- p185_lock_dir()
  # parents that don't exist yet are fine and stay where they were named
  base <- withr::local_tempdir("p185-deep-")
  out <- file.path(normalizePath(base), "not", "yet", "check")
  res <- p185_run(c("--out", out, "--lock", lock, "--dry-run"))
  expect_identical(res$status, 0L, info = res$out)
  expect_identical(p185_plan(res$lines, "cache"), file.path(out, "cache"))
  expect_false(dir.exists(file.path(base, "not")))
  # `/` is not empty, and a trailing slash doesn't make it something else
  for (bad in c("/", "//")) {
    res <- p185_run(c("--out", bad, "--lock", lock, "--dry-run"))
    expect_identical(res$status, 2L, info = paste(bad, res$out, sep = ": "))
    expect_false(any(startsWith(res$lines, "cache ")), info = bad)
  }
})

test_that("--dry-run with a previous lock plans the upgrade; --steps limits the GPU steps", {
  p185_skip_unless_git()
  lock <- p185_lock_dir()
  prev <- p185_lock_dir()
  out <- p185_out_path()
  res <- p185_run(c("--out", out, "--lock", lock, "--previous-lock", prev, "--dry-run"))
  expect_identical(res$status, 0L, info = res$out)
  expect_match(paste(p185_plan(res$lines, "previous"), collapse = "\n"), normalizePath(prev), fixed = TRUE)
  expect_identical(p185_steps(res$lines)[[6L]], "upgrade")
  expect_false(grepl("skipped", p185_plan(res$lines, "step")[[6L]], fixed = TRUE))
  expect_false(dir.exists(out))

  res <- p185_run(c("--out", out, "--lock", lock, "--previous-lock", prev, "--steps", "perf,upgrade",
                    "--dry-run"))
  expect_identical(res$status, 0L, info = res$out)
  # install and the managed-binding check always run
  expect_identical(p185_steps(res$lines), c("install", "managed", "perf", "upgrade"))
  expect_false(dir.exists(out))
})

test_that("--dry-run --release plans the draft release's files and fetches nothing", {
  p185_skip_unless_git()
  out <- p185_out_path()
  res <- p185_run(c("--out", out, "--release", "binding-0.3.0", "--dry-run"))
  expect_identical(res$status, 0L, info = res$out)
  expect_identical(p185_plan(res$lines, "tree"), "binding-0.3.0")
  # the rows are on the lockfile pull request's branch the publish job opens
  expect_match(p185_plan(res$lines, "lock"), "feat/lock-binding-0.3.0", fixed = TRUE)
  expect_match(p185_plan(res$lines, "mirror"), "binding-0.3.0", fixed = TRUE)
  expect_identical(p185_steps(res$lines), c("install", "managed", "suite", "conformance", "perf", "upgrade"))
  expect_false(dir.exists(out))
})

test_that("the script uses the GPU lock, unsets CUPLYR_BINDING and writes no baseline", {
  p185_skip_unless_git()
  txt <- p185_text(p185_script())
  expect_match(txt, "gpu-run", fixed = TRUE)
  expect_match(txt, "(unset|env -u|-u)[^\n]*CUPLYR_BINDING")
  expect_match(txt, "CUPLYR_CACHE_DIR", fixed = TRUE)
  expect_match(txt, "CUPLYR_TEST_MANAGED", fixed = TRUE)
  expect_match(txt, "binding_source", fixed = TRUE)
  # never records or ratchets a baseline
  expect_false(grepl("CUPLYR_PERF_RECORD=", txt, fixed = TRUE))
  expect_false(grepl("export CUPLYR_PERF_RECORD", txt, fixed = TRUE))
  for (tool in c("perf-ratchet", "perf-baseline-set", "merge-queue")) {
    expect_false(grepl(tool, txt, fixed = TRUE), info = tool)
  }
})

# --- the runners' managed mode ------------------------------------------------------

# Run an R runner from the root under CUPLYR_TEST_MANAGED=1, with the binding
# set up by `set`/`unset`. A fixture test file writes a marker if it runs.
p185_managed_run <- function(runner_args, set = character(), unset = character()) {
  root <- p185_root()
  res <- processx::run("Rscript", runner_args, error_on_status = FALSE, timeout = 300, wd = root,
                       env = p185_env(set = c(CUPLYR_TEST_MANAGED = "1", set),
                                      unset = c("CUPLYR_TEST_BUILT", unset)))
  res$out <- paste(res$stdout, res$stderr, sep = "\n")
  res
}

p185_marker_test <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p185-fixture-", .local_envir = env)
  marker <- file.path(dir, "ran")
  file <- file.path(dir, "test-p185-fixture.R")
  writeLines(sprintf('test_that("fixture", { file.create("%s"); expect_true(TRUE) })', marker), file)
  list(file = file, marker = marker)
}

test_that("a managed-mode test run refuses the development binding before running any test", {
  p185_skip_unless_git()
  skip_if_no_gpu()
  dev <- file.path(p185_root(), "inst", "binding", "cuplyr.so")
  skip_if_not(file.exists(dev), "no development build in this tree")

  # named by CUPLYR_BINDING
  fx <- p185_marker_test()
  res <- p185_managed_run(c("tools/run-tests.R", "file", fx$file), set = c(CUPLYR_BINDING = dev))
  expect_false(identical(res$status, 0L), info = res$out)
  expect_match(res$out, "managed", fixed = TRUE)
  expect_match(res$out, "CUPLYR_BINDING", fixed = TRUE)
  expect_false(file.exists(fx$marker))

  # the tree's own build (the loader's "package" choice)
  fx <- p185_marker_test()
  res <- p185_managed_run(c("tools/run-tests.R", "file", fx$file), unset = "CUPLYR_BINDING")
  expect_false(identical(res$status, 0L), info = res$out)
  expect_match(res$out, "managed", fixed = TRUE)
  expect_match(res$out, "package", fixed = TRUE)
  expect_false(file.exists(fx$marker))
})

test_that("a managed-mode conformance run refuses the development binding", {
  p185_skip_unless_git()
  skip_if_no_gpu()
  dev <- file.path(p185_root(), "inst", "binding", "cuplyr.so")
  skip_if_not(file.exists(dev), "no development build in this tree")
  ids <- withr::local_tempfile(fileext = ".tsv")
  report <- withr::local_tempfile(fileext = ".md")
  res <- p185_managed_run(c("tools/run-dplyr-conformance.R", "test-count-tally.R", "--ids", ids,
                            "--report", report),
                          set = c(CUPLYR_BINDING = dev))
  expect_false(identical(res$status, 0L), info = res$out)
  expect_match(res$out, "managed", fixed = TRUE)
  expect_match(res$out, "CUPLYR_BINDING", fixed = TRUE)
  expect_false(file.exists(ids))
})

# --- skip_if_managed_binding() -------------------------------------------------------

p185_fake_info <- function(source) {
  function() structure(list(binding_source = source), class = "cuplyr_backend_info")
}

test_that("skip_if_managed_binding() skips under a managed binding, and only there", {
  expect_true(exists("skip_if_managed_binding", mode = "function"))

  local({
    local_mocked_bindings(cuplyr_backend_info = p185_fake_info("managed"))
    expect_condition(skip_if_managed_binding(), class = "skip", regexp = "development build")
  })
  for (src in list("package", "CUPLYR_BINDING", NA_character_)) {
    local({
      local_mocked_bindings(cuplyr_backend_info = p185_fake_info(src))
      expect_no_condition(skip_if_managed_binding(), class = "skip")
    })
  }
})

# The test_that() call named `name` in `file`, as an expression.
p185_find_test <- function(file, name) {
  exprs <- parse(file.path(p185_root(), "tests", "testthat", file), keep.source = FALSE)
  for (e in exprs) {
    if (is.call(e) && identical(e[[1L]], as.name("test_that")) && identical(e[[2L]], name)) {
      return(e)
    }
  }
  stop("no test_that(\"", name, "\") in ", file, call. = FALSE)
}

p185_calls <- function(expr, fn) {
  found <- FALSE
  walk <- function(x) {
    if (is.call(x)) {
      if (identical(x[[1L]], as.name(fn))) found <<- TRUE
      for (a in as.list(x)) if (!missing(a)) walk(a)
    }
  }
  walk(expr)
  found
}

test_that("the optimized-build test checks only the development build", {
  # the released binding is stripped (strip --strip-debug): it records no
  # compiler flags for perf_build_is_optimized() to read
  t <- p185_find_test("test-parity-F00-gate.R", "the loaded cuplyr build is optimized")
  expect_true(p185_calls(t, "skip_if_managed_binding"))
})
