# #185: the GPU release check for the downloaded runtime.
#
# tools/runtime-check installs a release candidate's runtime and binding into
# a fresh CUPLYR_CACHE_DIR, makes sure the managed binding is the one in use,
# and runs the full suite, the dplyr conformance suite and the perf gate
# against it, then an upgrade from the previous lock. A real run takes 40-50
# minutes under the GPU lock, so every call here passes --dry-run (a missing
# check can't start a real run). These tests cover
#
#   - the script's arguments, its usage errors and its --dry-run plan (nothing
#     is created, fetched or installed)
#   - what the script must never do (write a perf or conformance baseline, keep
#     the development binding), and the environment of its R processes
#   - the runners' managed mode (CUPLYR_TEST_MANAGED=1): it refuses to run any
#     test against a binding that is not the managed runtime's, before the
#     package is loaded
#   - the perf gate times a managed binding, which is stripped and records no
#     compiler flags
#   - skip_if_managed_binding() and skip_unless_git_checkout()
#
# Source checkout only: tools/ and .git are needed.

p185_root <- function() {
  skip_if_no_source_tree()
  skip_if_not(dir.exists(file.path(cuplyr_source_root(), "tools")), "tools/ is not shipped")
  cuplyr_source_root()
}

# The script reads git (its default --ref, the main checkout's baselines); a
# tree exported without .git (as the release check itself runs the suite) can't
# run it.
p185_skip_unless_git <- function() {
  skip_unless_git_checkout(p185_root())
  p185_skip_unless_processx()
  skip_if(!nzchar(Sys.which("bash")) || !nzchar(Sys.which("git")), "bash or git not available")
}

p185_skip_unless_processx <- function() {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  skip_if_not_installed("processx")
}

p185_script <- function() file.path(p185_root(), "tools", "runtime-check")

# Run `command args` in `wd` with the environment variables `unset` removed and
# `set` added: list(status, stdout, stderr, out = both, lines).
p185_run <- function(command, args, wd = p185_root(), set = character(), unset = character(),
                     timeout = 120) {
  env <- Sys.getenv()
  env <- env[!names(env) %in% c(unset, names(set))]
  res <- processx::run(command, args, error_on_status = FALSE, timeout = timeout, wd = wd,
                       env = c(stats::setNames(as.character(env), names(env)), set))
  res$out <- paste(res$stdout, res$stderr, sep = "\n")
  res$lines <- strsplit(res$stdout, "\n", fixed = TRUE)[[1L]]
  res
}

# tools/runtime-check (of the checkout `root`) --dry-run `args`.
p185_check <- function(args, root = p185_root()) {
  p185_run("bash", c(file.path(root, "tools", "runtime-check"), args, "--dry-run"), wd = root,
           unset = "CUPLYR_BINDING")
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
  res <- p185_run("bash", c(p185_script(), "--help"))
  expect_identical(res$status, 0L, info = res$out)
  for (opt in c("--out", "--release", "--lock", "--mirror", "--ref", "--wheels", "--previous-ref",
                "--previous-lock", "--previous-mirror", "--steps", "--dry-run", "--perf-baseline",
                "--conformance-baseline")) {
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
    list(args = c("--out", "OUT", "--lock", lock, "--steps", ""),
         why = "--steps with nothing in it, not all the steps", pattern = "--steps"),
    list(args = c("--out", "OUT", "--lock", lock, "--steps", "suite", "--perf-baseline", missing_dir),
         why = "a --perf-baseline that does not exist", pattern = "nope"),
    list(args = c("--out", "OUT", "--lock", lock, "--steps", "suite", "--conformance-baseline", missing_dir),
         why = "a --conformance-baseline that does not exist", pattern = "nope"),
    list(args = c("--out", "OUT", "--lock", lock, "--ref", "no-such-ref-p185"),
         why = "a --ref that is not a commit", pattern = "no-such-ref-p185")
  )
  for (case in cases) {
    out <- p185_out_path()
    args <- ifelse(case$args == "OUT", out, case$args)
    res <- p185_check(args)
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
  res <- p185_check(c("--out", out, "--lock", lock, "--mirror", mirror))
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
  res <- p185_check(c("--out", out, "--lock", lock))
  expect_identical(res$status, 0L, info = res$out)
  expect_identical(p185_plan(res$lines, "cache"), file.path(out, "cache"))
  expect_false(dir.exists(file.path(base, "not")))
  # `/` is not empty, and a trailing slash doesn't make it something else
  for (bad in c("/", "//")) {
    res <- p185_check(c("--out", bad, "--lock", lock))
    expect_identical(res$status, 2L, info = paste(bad, res$out, sep = ": "))
    expect_false(any(startsWith(res$lines, "cache ")), info = bad)
  }
})

test_that("--dry-run with a previous lock plans the upgrade; --steps limits the GPU steps", {
  p185_skip_unless_git()
  lock <- p185_lock_dir()
  prev <- p185_lock_dir()
  out <- p185_out_path()
  res <- p185_check(c("--out", out, "--lock", lock, "--previous-lock", prev))
  expect_identical(res$status, 0L, info = res$out)
  expect_match(paste(p185_plan(res$lines, "previous"), collapse = "\n"), normalizePath(prev), fixed = TRUE)
  expect_identical(p185_steps(res$lines)[[6L]], "upgrade")
  expect_false(grepl("skipped", p185_plan(res$lines, "step")[[6L]], fixed = TRUE))
  expect_false(dir.exists(out))

  res <- p185_check(c("--out", out, "--lock", lock, "--previous-lock", prev, "--steps", "perf,upgrade"))
  expect_identical(res$status, 0L, info = res$out)
  # install and the managed-binding check always run
  expect_identical(p185_steps(res$lines), c("install", "managed", "perf", "upgrade"))
  expect_false(dir.exists(out))
})

test_that("--dry-run --release plans the draft release's files and fetches nothing", {
  p185_skip_unless_git()
  out <- p185_out_path()
  res <- p185_check(c("--out", out, "--release", "binding-0.3.0"))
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
  txt <- paste(readLines(p185_script(), warn = FALSE), collapse = "\n")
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

test_that("--perf-baseline and --conformance-baseline name the files to compare with", {
  p185_skip_unless_git()
  lock <- p185_lock_dir()
  perf <- withr::local_tempfile(fileext = ".json")
  conf <- withr::local_tempfile(fileext = ".tsv")
  writeLines("{}", perf)
  writeLines("file\ttest\tstatus", conf)

  res <- p185_check(c("--out", p185_out_path(), "--lock", lock, "--perf-baseline", perf,
                      "--conformance-baseline", conf))
  expect_identical(res$status, 0L, info = res$out)
  expect_identical(p185_plan(res$lines, "perf-baseline"), normalizePath(perf))
  expect_identical(p185_plan(res$lines, "conformance-baseline"), normalizePath(conf))
})

# A git checkout of its own holding tools/runtime-check and tools/lib.sh (what the
# script needs of its checkout) and runners as given, so what the script says about
# a tree's runners doesn't depend on this checkout's history.
p185_mini_checkout <- function(runners, env = parent.frame()) {
  root <- normalizePath(withr::local_tempdir("p185-mini-", .local_envir = env))
  dir.create(file.path(root, "tools"))
  file.copy(file.path(p185_root(), "tools", c("runtime-check", "lib.sh")), file.path(root, "tools"))
  for (f in names(runners)) writeLines(runners[[f]], file.path(root, "tools", f))
  git <- function(...) processx::run("git", c("-C", root, ...), error_on_status = TRUE)
  git("init", "-q")
  git("add", "-A")
  git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "init")
  root
}

test_that("a tree whose runners have no managed mode is refused before anything is created, unless only the upgrade runs", {
  p185_skip_unless_git()
  lock <- p185_lock_dir()
  old <- "# the runner of a tree from before the managed mode existed"
  new <- "# knows CUPLYR_TEST_MANAGED"

  mini <- p185_mini_checkout(list(`run-tests.R` = old, `run-dplyr-conformance.R` = new))
  out <- p185_out_path()
  res <- p185_check(c("--out", out, "--lock", lock), mini)
  expect_identical(res$status, 2L, info = res$out)
  expect_match(res$out, "tools/run-tests.R", fixed = TRUE)
  expect_match(res$out, "no managed mode", fixed = TRUE)
  expect_false(dir.exists(out))
  # the perf step needs that runner too; the conformance step alone does not
  expect_identical(p185_check(c("--out", out, "--lock", lock, "--steps", "perf"), mini)$status, 2L)
  expect_identical(p185_check(c("--out", out, "--lock", lock, "--steps", "conformance"), mini)$status, 0L)
  # the upgrade runs no runner of the tree
  res <- p185_check(c("--out", out, "--lock", lock, "--previous-lock", p185_lock_dir(),
                      "--steps", "upgrade"), mini)
  expect_identical(res$status, 0L, info = res$out)

  # the conformance runner is checked when that step is selected
  mini <- p185_mini_checkout(list(`run-tests.R` = new, `run-dplyr-conformance.R` = old))
  res <- p185_check(c("--out", out, "--lock", lock), mini)
  expect_identical(res$status, 2L, info = res$out)
  expect_match(res$out, "tools/run-dplyr-conformance.R", fixed = TRUE)
  expect_identical(p185_check(c("--out", out, "--lock", lock, "--steps", "suite"), mini)$status, 0L)

  # both know it: the plan is made
  mini <- p185_mini_checkout(list(`run-tests.R` = new, `run-dplyr-conformance.R` = new))
  expect_identical(p185_check(c("--out", out, "--lock", lock), mini)$status, 0L)
})

# --- the runners' managed mode ------------------------------------------------------

# Run an R runner in `root` under CUPLYR_TEST_MANAGED=1, with CUPLYR_BINDING
# naming `binding`, or unset.
p185_managed_run <- function(runner_args, binding = NULL, root = p185_root()) {
  p185_run("Rscript", runner_args, wd = root, timeout = 300,
           set = c(CUPLYR_TEST_MANAGED = "1", CUPLYR_BINDING = binding),
           unset = c("CUPLYR_TEST_BUILT", "CUPLYR_BINDING"))
}

# A test file that writes a marker if it runs.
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
  res <- p185_managed_run(c("tools/run-tests.R", "file", fx$file), binding = dev)
  expect_false(identical(res$status, 0L), info = res$out)
  expect_match(res$out, "managed", fixed = TRUE)
  expect_match(res$out, "CUPLYR_BINDING", fixed = TRUE)
  expect_false(file.exists(fx$marker))

  # the tree's own build (the loader's "package" choice)
  fx <- p185_marker_test()
  res <- p185_managed_run(c("tools/run-tests.R", "file", fx$file))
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
                            "--report", report), binding = dev)
  expect_false(identical(res$status, 0L), info = res$out)
  expect_match(res$out, "managed", fixed = TRUE)
  expect_match(res$out, "CUPLYR_BINDING", fixed = TRUE)
  expect_false(file.exists(ids))
})

test_that("managed mode refuses a named binding or the tree's own build from what it can see, and a loader choice afterwards", {
  lib <- new.env(parent = globalenv())
  sys.source(file.path(p185_root(), "tools", "run-tests-lib.R"), envir = lib)
  so <- withr::local_tempfile(fileext = ".so")

  # nothing in the way: no named binding, no build of the tree's own
  expect_null(lib$managed_refusal_before_load(so, named = ""))
  # CUPLYR_BINDING comes first and is named
  msg <- lib$managed_refusal_before_load(so, named = "/x/cuplyr.so")
  expect_match(msg, "CUPLYR_BINDING names /x/cuplyr.so", fixed = TRUE)
  expect_match(msg, "Nothing was run", fixed = TRUE)
  # the tree's own build is what the loader would pick ("package")
  file.create(so)
  msg <- lib$managed_refusal_before_load(so, named = "")
  expect_match(msg, so, fixed = TRUE)
  expect_match(msg, "package", fixed = TRUE)
  expect_match(msg, "managed", fixed = TRUE)

  # after the load, whatever the loader chose has to be the managed binding, and
  # it has to be loaded: cuplyr_backend_info() reports the source the next load
  # would use when nothing is loaded, so "managed" alone proves nothing ran on it
  info <- function(source, loaded = NA_character_, error = NA_character_) {
    list(binding_source = source, loaded_binding = loaded, binding_error = error)
  }
  cache_so <- "/cache/bindings-v1/lib/cuplyr.so"
  expect_null(lib$managed_refusal_after_load(info("managed", cache_so)))
  expect_match(lib$managed_refusal_after_load(info("package", so)), '"package"', fixed = TRUE)
  expect_match(lib$managed_refusal_after_load(info("CUPLYR_BINDING", so)), '"CUPLYR_BINDING"', fixed = TRUE)
  expect_match(lib$managed_refusal_after_load(info(NA_character_)), "no binding can be loaded", fixed = TRUE)
  msg <- lib$managed_refusal_after_load(info("managed", error = "the device is gone"))
  expect_match(msg, "no binding is loaded", fixed = TRUE)
  expect_match(msg, "the device is gone", fixed = TRUE)
  expect_match(msg, "Nothing was run", fixed = TRUE)
  # nothing loaded and no error kept: still refused, and the message says so
  expect_match(lib$managed_refusal_after_load(info("managed")), "no binding is loaded", fixed = TRUE)
})

# A root with the runners and nothing to load: no DESCRIPTION, no R/ and no
# package, so a runner that got as far as loading it would stop with another
# message than the refusal.
p185_bare_root <- function(env = parent.frame()) {
  root <- normalizePath(withr::local_tempdir("p185-root-", .local_envir = env))
  dir.create(file.path(root, "tools"))
  file.copy(file.path(p185_root(), "tools", c("run-tests.R", "run-tests-lib.R", "run-dplyr-conformance.R")),
            file.path(root, "tools"))
  writeLines('test_that("m", { expect_true(TRUE) })', file.path(root, "test-m.R"))
  root
}

test_that("both runners refuse a managed run before they load the package", {
  p185_skip_unless_processx()
  root <- p185_bare_root()
  refused <- function(says, binding = NULL) {
    for (args in list(c("tools/run-tests.R", "file", "test-m.R"),
                      c("tools/run-dplyr-conformance.R", "none.R"))) {
      res <- p185_managed_run(args, binding = binding, root = root)
      expect_false(identical(res$status, 0L), info = res$out)
      expect_match(res$out, says, fixed = TRUE, info = args[[1L]])
      expect_match(res$out, "Nothing was run", fixed = TRUE, info = args[[1L]])
    }
  }

  refused("CUPLYR_BINDING names", binding = file.path(root, "named.so"))
  # the tree has a build of its own
  dir.create(file.path(root, "inst", "binding"), recursive = TRUE)
  file.create(file.path(root, "inst", "binding", "cuplyr.so"))
  refused("binding_source \"package\"")
})

# --- the perf gate and the managed binding -----------------------------------------

p185_fake_info <- function(source) {
  function() structure(list(binding_source = source), class = "cuplyr_backend_info")
}

test_that("the perf gate times a managed binding without reading its flags, and a development build only when optimized", {
  helper_env <- environment(perf_check_build)
  noted <- get(".perf_managed_noted", envir = helper_env)

  # managed: the released binding is stripped, so the DWARF scan finds no flags
  # (perf_build_is_optimized() says FALSE for it); it is timed all the same
  local({
    local_mocked_bindings(cuplyr_backend_info = p185_fake_info("managed"))
    rlang::local_bindings(perf_build_is_optimized = function(...) FALSE, .env = helper_env)
    expect_true(perf_binding_is_managed())
    expect_true(perf_build_is_timeable())
    noted$path <- NULL
    expect_message(perf_check_build(), "managed binding")
    # the file is named once per test file (the helpers are sourced again for
    # each), not once per benchmark
    expect_no_message(perf_check_build())
    # a build that was told explicitly to be refused still is
    expect_error(perf_check_build(optimized = FALSE), class = "cuplyr_perf_unoptimized_build")
  })

  # a development build ("package", or CUPLYR_BINDING): the flags decide, as before
  for (src in list("package", "CUPLYR_BINDING", NA_character_)) {
    local({
      local_mocked_bindings(cuplyr_backend_info = p185_fake_info(src))
      rlang::local_bindings(perf_build_is_optimized = function(...) FALSE, .env = helper_env)
      expect_false(perf_binding_is_managed(), label = format(src))
      expect_false(perf_build_is_timeable(), label = format(src))
      expect_error(perf_check_build(), class = "cuplyr_perf_unoptimized_build")
      rlang::local_bindings(perf_build_is_optimized = function(...) TRUE, .env = helper_env)
      expect_true(perf_build_is_timeable(), label = format(src))
      expect_no_error(perf_check_build())
    })
  }
})

# --- skip_if_managed_binding() -------------------------------------------------------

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
# --- the managed step's RMM check --------------------------------------------------

# The R code of a helper tools/runtime-check writes into DIR/r/ (a quoted heredoc).
p185_heredoc <- function(name) {
  lines <- readLines(p185_script())
  start <- which(lines == sprintf("  cat > \"$out/r/%s\" <<'R'", name))
  expect_length(start, 1L)
  end <- start + which(lines[-seq_len(start)] == "R")[[1L]]
  lines[(start + 1L):(end - 1L)]
}

# The first call to a function named `fn` (bare or ns$fn) in `expr`, or NULL.
p185_find_call <- function(expr, fn) {
  if (!is.call(expr)) return(NULL)
  head <- expr[[1L]]
  if (is.call(head) && identical(head[[1L]], as.name("$"))) head <- head[[3L]]
  if (identical(head, as.name(fn))) return(expr)
  for (i in seq_along(expr)[-1L]) {
    if (identical(expr[[i]], quote(expr = ))) next
    hit <- p185_find_call(expr[[i]], fn)
    if (!is.null(hit)) return(hit)
  }
  NULL
}

test_that("the managed step's RMM check uploads its table before the tracking window opens", {
  # The check passes when the parquet write's allocations reach the binding's
  # tracking adaptor, which they do only when libcudf shares the binding's RMM
  # resource. The upload is the binding's own allocation, seen either way: inside
  # the window it alone met the threshold and passed a binding that shares nothing.
  code <- parse(text = p185_heredoc("managed.R"), keep.source = FALSE)
  at <- which(vapply(code, function(e) !is.null(p185_find_call(e, "gpu_alloc_tracking")), NA))
  expect_length(at, 1L)
  window <- p185_find_call(code[[at]], "gpu_alloc_tracking")[[2L]]
  write <- p185_find_call(window, "write_parquet_gpu")
  expect_false(is.null(write), label = "a parquet write inside the window")
  expect_false(any(c("tbl_gpu", "as_tbl_gpu", "copy_to") %in% all.names(window)),
               label = paste("an upload inside the window:", deparse1(window)))

  # the table it writes is a name, bound to a tbl_gpu() upload before the window
  tab <- write[[2L]]
  expect_true(is.name(tab), label = paste("the table written is a name:", deparse1(tab)))
  upload <- Filter(function(e) {
    is.call(e) && (identical(e[[1L]], as.name("<-")) || identical(e[[1L]], as.name("="))) &&
      identical(e[[2L]], tab) &&
      "tbl_gpu" %in% all.names(e[[3L]])
  }, as.list(code[seq_len(at - 1L)]))
  expect_length(upload, 1L)
  # and the bound the check applies is the table's size, not less
  expect_match(paste(p185_heredoc("managed.R"), collapse = "\n"),
               "tracked$allocated_bytes < table_bytes", fixed = TRUE)
})

# --- the environment of the check's R processes ------------------------------------

test_that("scrubbed() runs a command with the managed environment, git fenced at --out's parent", {
  skip_if(!nzchar(Sys.which("bash")), "bash not available")
  skip_if_not_installed("processx")
  lines <- readLines(p185_script())
  start <- which(lines == "scrubbed() {")
  expect_length(start, 1L)
  end <- start + which(lines[-seq_len(start)] == "}")[[1L]]

  base <- withr::local_tempdir("p185-scrub-")
  out <- file.path(base, "check")
  cache <- file.path(base, "cache")
  # the function alone, with the script's $out; an assignment after the cache
  # (as the perf step passes its baseline) reaches the command
  code <- paste(c(lines[start:end], 'out=$1', 'scrubbed "$2" CUPLYR_PERF_BASELINE=/given env'),
                collapse = "\n")
  leaked <- c(CUPLYR_BINDING = "/dev/cuplyr.so", CUPLYR_TEST_BUILT = "1", LD_LIBRARY_PATH = "/dev/lib",
              CUPLYR_BACKEND_MIRROR = "file:///m", CUPLYR_PERF_RECORD = "1", CUPLYR_PERF = "1",
              CUPLYR_PERF_BASELINE = "/main.json", CUPLYR_PERF_OBSERVATIONS = "/obs.tsv",
              GIT_CEILING_DIRECTORIES = "/elsewhere", CUPLYR_CACHE_DIR = "/other-cache")
  res <- p185_run("bash", c("-c", code, "scrubbed", out, cache), base, set = leaked)
  expect_identical(res$status, 0L, info = res$out)
  value <- function(name) {
    hit <- res$lines[startsWith(res$lines, paste0(name, "="))]
    if (length(hit) == 1L) substring(hit, nchar(name) + 2L) else NA_character_
  }
  expect_identical(value("GIT_CEILING_DIRECTORIES"), base)
  expect_identical(value("CUPLYR_CACHE_DIR"), cache)
  expect_identical(value("CUPLYR_TEST_MANAGED"), "1")
  expect_identical(value("CUPLYR_REQUIRE_GPU"), "1")
  expect_identical(value("CUPLYR_PERF_BASELINE"), "/given")
  for (name in c("CUPLYR_BINDING", "CUPLYR_TEST_BUILT", "LD_LIBRARY_PATH", "CUPLYR_BACKEND_MIRROR",
                 "CUPLYR_PERF_RECORD", "CUPLYR_PERF", "CUPLYR_PERF_OBSERVATIONS")) {
    expect_true(is.na(value(name)), info = name)
  }
})

test_that("every R process tools/runtime-check starts runs through scrubbed()", {
  lines <- readLines(p185_script())
  # one string per command: continuation lines joined, comments dropped
  cmds <- character()
  acc <- ""
  for (l in lines) {
    acc <- paste(acc, l)
    if (!grepl("\\\\$", l)) {
      cmds <- c(cmds, acc)
      acc <- ""
    }
  }
  cmds <- cmds[!grepl("^\\s*#", cmds)]
  rscript <- cmds[grepl("\\bRscript\\b", cmds) & !grepl("command -v Rscript", cmds, fixed = TRUE)]
  # managed, suite, conformance (two), perf, upgrade, wheels, install
  expect_gte(length(rscript), 8L)
  for (cmd in rscript) {
    expect_match(cmd, "scrubbed \"\\$[[:alnum:]_]+\"[^|;&]*\\bRscript\\b", info = trimws(cmd))
  }
})

test_that("skip_unless_git_checkout() skips outside a clone or a worktree, and only there", {
  export <- withr::local_tempdir("p185-export-")
  res <- tryCatch({ skip_unless_git_checkout(export); "ran" }, skip = function(e) conditionMessage(e))
  expect_match(res, "tools/ wrapper", fixed = TRUE)
  expect_match(res, "git checkout", fixed = TRUE)
  # a clone has a .git directory, a worktree a .git file
  dir.create(file.path(export, ".git"))
  expect_identical(tryCatch({ skip_unless_git_checkout(export); "ran" }, skip = function(e) "skipped"), "ran")
  wt <- withr::local_tempdir("p185-wt-")
  writeLines("gitdir: /somewhere/.git/worktrees/x", file.path(wt, ".git"))
  expect_identical(tryCatch({ skip_unless_git_checkout(wt); "ran" }, skip = function(e) "skipped"), "ran")
})
