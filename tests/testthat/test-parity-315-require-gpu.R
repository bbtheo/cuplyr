# #315 item 1: a lost GPU turns tests into failures, not skips.
#
# skip_if_no_gpu() (helper-gpu.R) fails a test instead of skipping it only when
# CUPLYR_REQUIRE_GPU is set. tools/run-tests.R (tools/test, tools/test-file,
# tools/perf and the merge gate) exports it for every mode, and tools/lib.sh
# clears CUPLYR_DISABLE_GPU, so a process whose device is gone fails the run.
#
# The runner is driven on small fixture directories, as in
# test-parity-176-sharded-suite.R. Every run unsets CUPLYR_REQUIRE_GPU in the
# child's environment first (this process runs under the runner and has it), so
# a pass means the runner set it itself. No run rebuilds the package library.

p315r_skip <- function() {
  skip_if_no_gpu()
  root <- s315_root()
  skip_if_not(
    file.exists(file.path(root, "tools", "run-tests.R")) &&
      file.exists(file.path(root, "tools", "lib.sh")) &&
      file.exists(file.path(root, "DESCRIPTION")),
    "source tree not available in this test context"
  )
}

# Run `Rscript tools/run-tests.R <args>` from the worktree root, with
# CUPLYR_REQUIRE_GPU unset unless `env` sets it.
p315r_run <- function(args, env = character()) {
  root <- s315_root()
  gpu_free_for_child()
  rscript <- file.path(R.home("bin"), "Rscript")
  vars <- c(CUPLYR_MEMORY_POOL = "0", CUPLYR_REQUIRE_GPU = NA, CUPLYR_DISABLE_GPU = NA)
  vars[names(env)] <- env
  out <- withr::with_dir(root, withr::with_envvar(
    vars,
    suppressWarnings(system2(rscript, c("tools/run-tests.R", args),
                             stdout = TRUE, stderr = TRUE))
  ))
  list(status = as.integer(attr(out, "status") %||% 0L), output = as.character(out))
}

p315r_fixture <- function() {
  dir <- withr::local_tempdir("cuplyr315r-", .local_envir = parent.frame())
  fix <- file.path(dir, "tests")
  dir.create(fix)
  writeLines(character(), file.path(fix, "serial.txt"))
  writeLines(character(), file.path(fix, "sorted0-exclude.txt"))
  writeLines("file\tseconds", file.path(fix, "durations.tsv"))
  list(dir = dir, fix = fix)
}

p315r_env_test <- function(name) {
  c(sprintf('test_that("%s sees CUPLYR_REQUIRE_GPU", {', name),
    '  expect_identical(Sys.getenv("CUPLYR_REQUIRE_GPU"), "1")',
    '})')
}

test_that("#315: file mode runs its tests with CUPLYR_REQUIRE_GPU=1", {
  p315r_skip()
  f <- p315r_fixture()
  writeLines(p315r_env_test("file mode"), file.path(f$fix, "test-env.R"))
  out <- file.path(f$dir, "results.tsv")
  r <- p315r_run(c("file", file.path(f$fix, "test-env.R"), "--out", out))
  info <- paste(r$output, collapse = "\n")
  expect_identical(r$status, 0L, info = info)
  res <- s315_read_tsv(out)
  expect_identical(res$status, "pass", info = info)
})

test_that("#315: a sharded suite's children run with CUPLYR_REQUIRE_GPU=1", {
  p315r_skip()
  f <- p315r_fixture()
  writeLines(p315r_env_test("shard a"), file.path(f$fix, "test-a.R"))
  writeLines(p315r_env_test("shard b"), file.path(f$fix, "test-b.R"))
  out <- file.path(f$dir, "results.tsv")
  r <- p315r_run(c("suite", "--dir", f$fix, "--shards", "2",
                   "--serial-list", file.path(f$fix, "serial.txt"),
                   "--durations", file.path(f$fix, "durations.tsv"),
                   "--sorted0-exclude", file.path(f$fix, "sorted0-exclude.txt"),
                   "--out", out))
  info <- paste(r$output, collapse = "\n")
  expect_identical(r$status, 0L, info = info)
  res <- s315_read_tsv(out)
  expect_identical(nrow(res), 2L, info = info)
  expect_identical(res$status, c("pass", "pass"), info = info)
})

test_that("#315: with the GPU switched off, skip_if_no_gpu() is an error row and the run fails", {
  p315r_skip()
  f <- p315r_fixture()
  helper <- file.path(s315_root(), "tests", "testthat", "helper-gpu.R")
  # CUPLYR_DISABLE_GPU stands in for a device that is gone: has_gpu() is FALSE.
  # It is switched on inside the test (gpu_disabled() reads it on every call),
  # not for the whole runner: under tools/runtime-check the child inherits
  # CUPLYR_TEST_MANAGED=1, and a managed runner refuses to start at all when
  # no binding is loaded, before any test (#391).
  writeLines(c(
    sprintf("source(%s, local = TRUE)", deparse(helper)),
    'test_that("needs the GPU", {',
    '  withr::local_envvar(CUPLYR_DISABLE_GPU = "true")',
    '  skip_if_no_gpu()',
    '  expect_true(TRUE)',
    '})'
  ), file.path(f$fix, "test-lost.R"))
  out <- file.path(f$dir, "results.tsv")
  r <- p315r_run(c("file", file.path(f$fix, "test-lost.R"), "--out", out))
  info <- paste(r$output, collapse = "\n")
  expect_identical(r$status, 1L, info = info)
  res <- s315_read_tsv(out)
  expect_identical(res$status, "error", info = info)
  expect_true(any(grepl("CUPLYR_REQUIRE_GPU", r$output, fixed = TRUE)), info = info)
})

test_that("#315: run-tests.R sets CUPLYR_REQUIRE_GPU at top level before any mode-specific code", {
  p315r_skip()
  exprs <- as.list(parse(file.path(s315_root(), "tools", "run-tests.R"), keep.source = FALSE))
  text <- vapply(exprs, function(e) paste(deparse(e, width.cutoff = 500L), collapse = " "), "")
  is_setenv <- vapply(exprs, function(e) {
    is.call(e) && identical(e[[1]], as.name("Sys.setenv")) &&
      "CUPLYR_REQUIRE_GPU" %in% names(as.list(e)) &&
      identical(as.list(e)[["CUPLYR_REQUIRE_GPU"]], "1")
  }, logical(1))
  expect_true(any(is_setenv), label = "a top-level Sys.setenv(CUPLYR_REQUIRE_GPU = \"1\")")
  if (!any(is_setenv)) return(invisible())
  at <- which(is_setenv)[[1]]
  shard_block <- which(startsWith(text, "if (identical(mode, \"shard\"))"))
  mode_switch <- which(startsWith(text, "files <- switch(mode"))
  expect_length(shard_block, 1L)
  expect_length(mode_switch, 1L)
  expect_lt(at, shard_block)
  expect_lt(at, mode_switch)
})

test_that("#315: tools/lib.sh clears CUPLYR_DISABLE_GPU for every tool", {
  p315r_skip()
  skip_if(!nzchar(Sys.which("bash")), "bash not found")
  lib <- file.path(s315_root(), "tools", "lib.sh")
  out <- withr::with_envvar(
    c(CUPLYR_DISABLE_GPU = "true"),
    suppressWarnings(system2("bash", c("-c", shQuote('source "$1"; printf "%s" "${CUPLYR_DISABLE_GPU-<unset>}"'),
                                       "s315", shQuote(lib)),
                             stdout = TRUE, stderr = TRUE))
  )
  expect_identical(as.integer(attr(out, "status") %||% 0L), 0L, info = paste(out, collapse = "\n"))
  expect_identical(as.character(out), "<unset>")
})

test_that("#315: tools/check --no-gpu still switches the GPU off after sourcing lib.sh", {
  p315r_skip()
  check <- readLines(file.path(s315_root(), "tools", "check"), warn = FALSE)
  src <- grep("source .*lib\\.sh", check)
  off <- grep("export CUPLYR_DISABLE_GPU=true", check, fixed = TRUE)
  expect_length(src, 1L)
  expect_gte(length(off), 1L)
  expect_true(all(off > src))
})

test_that("#315: the switch tools/check --no-gpu exports survives its gpu-run step", {
  # tools/check --no-gpu exports CUPLYR_DISABLE_GPU=true and
  # CUPLYR_CHECK_NO_BINDING=1, then runs R CMD check through tools/gpu-run,
  # which sources lib.sh again: the switch must still reach the command.
  # gpu-run runs as a pass-through here (the lock is already held, the
  # environment already active), as it does inside a locked run.
  p315r_skip()
  skip_if(!nzchar(Sys.which("bash")), "bash not found")
  gpu_run <- file.path(s315_root(), "tools", "gpu-run")
  run <- function(env) {
    out <- withr::with_envvar(
      c(CUPLYR_GPU_LOCK_HELD = "1", CUPLYR_ENV_ACTIVE = "1", env),
      suppressWarnings(system2("bash", c(shQuote(gpu_run), "--label", "s315", "--",
                                         "bash", "-c", shQuote('printf "%s" "${CUPLYR_DISABLE_GPU-<unset>}"')),
                               stdout = TRUE, stderr = TRUE))
    )
    list(status = as.integer(attr(out, "status") %||% 0L), out = as.character(out))
  }
  no_gpu <- run(c(CUPLYR_DISABLE_GPU = "true", CUPLYR_CHECK_NO_BINDING = "1"))
  expect_identical(no_gpu$status, 0L, info = paste(no_gpu$out, collapse = "\n"))
  expect_identical(no_gpu$out, "true")
  # any other run through the tools: an inherited switch is cleared
  other <- run(c(CUPLYR_DISABLE_GPU = "true", CUPLYR_CHECK_NO_BINDING = NA))
  expect_identical(other$status, 0L, info = paste(other$out, collapse = "\n"))
  expect_identical(other$out, "<unset>")
})

test_that("#315: GitHub's workflows run no tools/ test wrapper and don't require a GPU", {
  p315r_skip()
  wf <- list.files(file.path(s315_root(), ".github", "workflows"), pattern = "[.]ya?ml$",
                   full.names = TRUE)
  skip_if(length(wf) == 0L, "no workflows in this tree")
  code <- unlist(lapply(wf, function(p) {
    l <- readLines(p, warn = FALSE)
    l[!grepl("^\\s*#", l)]
  }))
  expect_false(any(grepl("tools/(test|test-file|perf|run-tests\\.R|merge-gate)\\b", code)))
  expect_false(any(grepl("CUPLYR_REQUIRE_GPU", code, fixed = TRUE)))
})

test_that("#315 extra, lib.sh: CUPLYR_CHECK_NO_BINDING keeps the switch through a second sourcing", {
  s315_skip()
  lib <- file.path(s315_root(), "tools", "lib.sh")
  read <- function(env) {
    out <- withr::with_envvar(env, suppressWarnings(system2(
      "bash", c("-c", shQuote('source "$1"; source "$1"; printf "%s" "${CUPLYR_DISABLE_GPU-<unset>}"'),
                "s315", shQuote(lib)), stdout = TRUE, stderr = TRUE, timeout = 120)))
    list(status = as.integer(attr(out, "status") %||% 0L), out = as.character(out))
  }
  kept <- read(c(CUPLYR_DISABLE_GPU = "true", CUPLYR_CHECK_NO_BINDING = "1"))
  expect_identical(kept$out, "true", info = paste(kept$out, collapse = "\n"))
  cleared <- read(c(CUPLYR_DISABLE_GPU = "true", CUPLYR_CHECK_NO_BINDING = NA))
  expect_identical(cleared$out, "<unset>", info = paste(cleared$out, collapse = "\n"))
})

test_that("#315 extra, tools/check: --no-gpu exports the switch with CUPLYR_CHECK_NO_BINDING, the GPU run neither", {
  s315_skip()
  path <- file.path(s315_root(), "tools", "check")
  skip_if_not(file.exists(path), "tools/check not available")
  src <- readLines(path, warn = FALSE)
  # the first branch that `--no-gpu` takes (the settings), up to its `else`
  start <- grep("^if \\$no_gpu; then$", src)
  expect_gte(length(start), 1L)
  rest <- src[(start[[1]] + 1L):length(src)]
  stop_at <- grep("^(else|fi)$", rest)[[1]]
  no_gpu <- rest[seq_len(stop_at - 1L)]
  expect_true("  export CUPLYR_DISABLE_GPU=true" %in% no_gpu, info = paste(no_gpu, collapse = "\n"))
  expect_true("  export CUPLYR_CHECK_NO_BINDING=1" %in% no_gpu, info = paste(no_gpu, collapse = "\n"))
  # nowhere else does the script export them
  others <- src[-((start[[1]] + 1L):(start[[1]] + stop_at))]
  expect_false(any(grepl("^\\s*export (CUPLYR_CHECK_NO_BINDING|CUPLYR_DISABLE_GPU)\\b", others)))

  # and what the GPU-lock wrapper is handed, on a copy with stubs
  t <- normalizePath(withr::local_tempdir("cuplyr315c-"))
  s315_git(t, "init", "-q", "-b", "main")
  dir.create(file.path(t, "tools"))
  stopifnot(all(file.copy(file.path(s315_root(), "tools", c("check", "lib.sh")), file.path(t, "tools"),
                          copy.mode = TRUE)))
  s315_exec(t, "tools/gpu-run", c(
    "#!/usr/bin/env bash",
    'printf "DISABLE=%s NOBINDING=%s\\n" "${CUPLYR_DISABLE_GPU-<unset>}" "${CUPLYR_CHECK_NO_BINDING-<unset>}"'))
  s315_exec(t, "bin/Rscript", c("#!/usr/bin/env bash", "exit 0"))
  out <- withr::with_envvar(
    c(PATH = paste(file.path(t, "bin"), Sys.getenv("PATH"), sep = .Platform$path.sep),
      CUPLYR_ENV_ACTIVE = "1", CUPLYR_DISABLE_GPU = NA, CUPLYR_CHECK_NO_BINDING = NA),
    suppressWarnings(system2("bash", c(shQuote(file.path(t, "tools", "check")), "--out", shQuote(file.path(t, "out")),
                                       "--no-gpu"), stdout = TRUE, stderr = TRUE, timeout = 120)))
  expect_null(attr(out, "status"))
  expect_true("DISABLE=true NOBINDING=1" %in% out, info = paste(out, collapse = "\n"))
})
