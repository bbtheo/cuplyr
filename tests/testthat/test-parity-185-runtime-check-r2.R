# #185, the review's follow-ups to tools/runtime-check and the managed mode of
# the runners (test-parity-185-runtime-check.R is the acceptance file and is
# not edited):
#
#   - the perf gate times a managed binding, which is stripped and records no
#     compiler flags, and keeps its flag check for development builds
#   - the runners refuse a managed run before they load the package (no GPU work)
#   - tools/runtime-check: baseline overrides, `--steps ''`, and a tree whose
#     runners have no managed mode is refused
#
# No GPU is needed. Source checkout only.

p185b_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) || !dir.exists(file.path(root, "tools"))) {
    testthat::skip("not in a source checkout; tools/ is not shipped")
  }
  normalizePath(root)
}

p185b_skip_unless_git <- function() {
  root <- p185b_root()
  skip_if_not(file.exists(file.path(root, ".git")), "not a git checkout")
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  skip_if(!nzchar(Sys.which("bash")) || !nzchar(Sys.which("git")), "bash or git not available")
  skip_if_not_installed("processx")
  root
}

# The environment with `unset` removed and `set` added.
p185b_env <- function(set = character(), unset = character()) {
  env <- Sys.getenv()
  env <- env[!names(env) %in% c(unset, names(set))]
  c(stats::setNames(as.character(env), names(env)), set)
}

# Run `command args` in `wd` (an Rscript runner or tools/runtime-check):
# list(status, out = stdout and stderr together).
p185b_run <- function(command, args, wd, set = character(), unset = character(), timeout = 120) {
  res <- processx::run(command, args, error_on_status = FALSE, timeout = timeout, wd = wd,
                       env = p185b_env(set = set, unset = unset))
  res$out <- paste(res$stdout, res$stderr, sep = "\n")
  res$lines <- strsplit(res$stdout, "\n", fixed = TRUE)[[1L]]
  res
}

p185b_fake_info <- function(source) {
  function() structure(list(binding_source = source), class = "cuplyr_backend_info")
}

p185b_plan <- function(lines, key) {
  hit <- lines[startsWith(lines, paste0(key, " "))]
  substring(hit, nchar(key) + 2L)
}

# --- the perf gate and the managed binding -----------------------------------------

test_that("the perf gate times a managed binding without reading its flags, and a development build only when optimized", {
  helper_env <- environment(perf_check_build)
  noted <- get(".perf_managed_noted", envir = helper_env)

  # managed: the released binding is stripped, so the DWARF scan finds no flags
  # (perf_build_is_optimized() says FALSE for it); it is timed all the same
  local({
    local_mocked_bindings(cuplyr_backend_info = p185b_fake_info("managed"))
    rlang::local_bindings(perf_build_is_optimized = function(...) FALSE, .env = helper_env)
    expect_true(perf_binding_is_managed())
    expect_true(perf_build_is_timeable())
    noted$path <- NULL
    expect_message(perf_check_build(), "managed binding")
    # the file is named once per session, not once per benchmark
    expect_no_message(perf_check_build())
    # a build that was told explicitly to be refused still is
    expect_error(perf_check_build(optimized = FALSE), class = "cuplyr_perf_unoptimized_build")
  })

  # a development build ("package", or CUPLYR_BINDING): the flags decide, as before
  for (src in list("package", "CUPLYR_BINDING", NA_character_)) {
    local({
      local_mocked_bindings(cuplyr_backend_info = p185b_fake_info(src))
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

# --- the managed refusals, before anything is loaded -------------------------------

p185b_lib <- function() {
  e <- new.env(parent = globalenv())
  sys.source(file.path(p185b_root(), "tools", "run-tests-lib.R"), envir = e)
  e
}

test_that("managed mode refuses a named binding or the tree's own build from what it can see, and a loader choice afterwards", {
  p185b_root()
  lib <- p185b_lib()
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

  # after the load, whatever the loader chose has to be the managed binding
  expect_null(lib$managed_refusal_after_load("managed"))
  expect_match(lib$managed_refusal_after_load("package"), '"package"', fixed = TRUE)
  expect_match(lib$managed_refusal_after_load("CUPLYR_BINDING"), '"CUPLYR_BINDING"', fixed = TRUE)
  expect_match(lib$managed_refusal_after_load(NA_character_), "no binding can be loaded", fixed = TRUE)
})

# A root with the runners and nothing to load: no DESCRIPTION, no R/ and no
# package, so a runner that got as far as loading it would stop with another
# message than the refusal.
p185b_bare_root <- function(env = parent.frame()) {
  root <- normalizePath(withr::local_tempdir("p185b-root-", .local_envir = env))
  dir.create(file.path(root, "tools"))
  file.copy(file.path(p185b_root(), "tools", c("run-tests.R", "run-tests-lib.R", "run-dplyr-conformance.R")),
            file.path(root, "tools"))
  writeLines('test_that("m", { expect_true(TRUE) })', file.path(root, "test-m.R"))
  root
}

test_that("both runners refuse a managed run before they load the package", {
  p185b_root()
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  skip_if_not_installed("processx")
  root <- p185b_bare_root()
  bad <- file.path(root, "named.so")

  # CUPLYR_BINDING named
  for (args in list(c("tools/run-tests.R", "file", "test-m.R"), c("tools/run-dplyr-conformance.R", "none.R"))) {
    res <- p185b_run("Rscript", args, root, set = c(CUPLYR_TEST_MANAGED = "1", CUPLYR_BINDING = bad),
                     unset = "CUPLYR_TEST_BUILT")
    expect_false(identical(res$status, 0L), info = res$out)
    expect_match(res$out, "CUPLYR_BINDING names", fixed = TRUE, info = args[[1L]])
    expect_match(res$out, "Nothing was run", fixed = TRUE, info = args[[1L]])
  }

  # the tree has a build of its own
  dir.create(file.path(root, "inst", "binding"), recursive = TRUE)
  file.create(file.path(root, "inst", "binding", "cuplyr.so"))
  for (args in list(c("tools/run-tests.R", "file", "test-m.R"), c("tools/run-dplyr-conformance.R", "none.R"))) {
    res <- p185b_run("Rscript", args, root, set = c(CUPLYR_TEST_MANAGED = "1"),
                     unset = c("CUPLYR_TEST_BUILT", "CUPLYR_BINDING"))
    expect_false(identical(res$status, 0L), info = res$out)
    expect_match(res$out, "binding_source \"package\"", fixed = TRUE, info = args[[1L]])
    expect_match(res$out, "Nothing was run", fixed = TRUE, info = args[[1L]])
  }
})

# --- tools/runtime-check -----------------------------------------------------------

p185b_script <- function() file.path(p185b_root(), "tools", "runtime-check")

p185b_lock_dir <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p185b-lock-", .local_envir = env)
  src <- file.path(p185b_root(), "inst", "runtime")
  file.copy(list.files(src, full.names = TRUE), dir)
  dir
}

p185b_check <- function(args) {
  p185b_run("bash", c(p185b_script(), args, "--dry-run"), p185b_root(), unset = "CUPLYR_BINDING")
}

p185b_out <- function(env = parent.frame()) {
  file.path(withr::local_tempdir("p185b-out-", .local_envir = env), "check")
}

test_that("--perf-baseline and --conformance-baseline name the files to compare with, and must exist", {
  p185b_skip_unless_git()
  lock <- p185b_lock_dir()
  perf <- withr::local_tempfile(fileext = ".json")
  conf <- withr::local_tempfile(fileext = ".tsv")
  writeLines("{}", perf)
  writeLines("file\ttest\tstatus", conf)

  res <- p185b_check(c("--out", p185b_out(), "--lock", lock, "--perf-baseline", perf,
                       "--conformance-baseline", conf))
  expect_identical(res$status, 0L, info = res$out)
  expect_identical(p185b_plan(res$lines, "perf-baseline"), normalizePath(perf))
  expect_identical(p185b_plan(res$lines, "conformance-baseline"), normalizePath(conf))

  # a file that is not there is a usage error, whichever step is selected
  missing <- file.path(withr::local_tempdir("p185b-none-"), "nope.json")
  for (opt in c("--perf-baseline", "--conformance-baseline")) {
    out <- p185b_out()
    res <- p185b_check(c("--out", out, "--lock", lock, "--steps", "suite", opt, missing))
    expect_identical(res$status, 2L, info = paste(opt, res$out))
    expect_match(res$stderr, "nope.json", fixed = TRUE, info = opt)
    expect_false(dir.exists(out))
  }
  # an override stands in for a main checkout's baseline that is not there: a real
  # run would stop for the missing default but not for a file that was named
  res <- p185b_run("bash", c(p185b_script(), "--help"), p185b_root())
  expect_match(res$stdout, "--perf-baseline", fixed = TRUE)
  expect_match(res$stdout, "--conformance-baseline", fixed = TRUE)
})

test_that("--steps with nothing in it is a usage error, not all the steps", {
  p185b_skip_unless_git()
  lock <- p185b_lock_dir()
  out <- p185b_out()
  res <- p185b_check(c("--out", out, "--lock", lock, "--steps", ""))
  expect_identical(res$status, 2L, info = res$out)
  expect_match(res$stderr, "--steps", fixed = TRUE)
  expect_false(dir.exists(out))
})

# A git checkout of its own holding tools/runtime-check and tools/lib.sh (what the
# script needs of its checkout) and runners as given, so what the script says about
# a tree's runners doesn't depend on this checkout's history.
p185b_mini_checkout <- function(runners, env = parent.frame()) {
  root <- normalizePath(withr::local_tempdir("p185b-mini-", .local_envir = env))
  dir.create(file.path(root, "tools"))
  file.copy(file.path(p185b_root(), "tools", c("runtime-check", "lib.sh")), file.path(root, "tools"))
  for (f in names(runners)) writeLines(runners[[f]], file.path(root, "tools", f))
  git <- function(...) processx::run("git", c("-C", root, ...), error_on_status = TRUE)
  git("init", "-q")
  git("add", "-A")
  git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "init")
  root
}

p185b_mini_check <- function(root, args) {
  p185b_run("bash", c(file.path(root, "tools", "runtime-check"), args, "--dry-run"), root, unset = "CUPLYR_BINDING")
}

test_that("a tree whose runners have no managed mode is refused before anything is created, unless only the upgrade runs", {
  p185b_skip_unless_git()
  lock <- p185b_lock_dir()
  old <- "# the runner of a tree from before the managed mode existed"
  new <- "# knows CUPLYR_TEST_MANAGED"

  mini <- p185b_mini_checkout(list(`run-tests.R` = old, `run-dplyr-conformance.R` = new))
  out <- p185b_out()
  res <- p185b_mini_check(mini, c("--out", out, "--lock", lock))
  expect_identical(res$status, 2L, info = res$out)
  expect_match(res$out, "tools/run-tests.R", fixed = TRUE)
  expect_match(res$out, "no managed mode", fixed = TRUE)
  expect_false(dir.exists(out))
  # the perf step needs that runner too; the conformance step alone does not
  expect_identical(p185b_mini_check(mini, c("--out", out, "--lock", lock, "--steps", "perf"))$status, 2L)
  expect_identical(p185b_mini_check(mini, c("--out", out, "--lock", lock, "--steps", "conformance"))$status, 0L)
  # the upgrade runs no runner of the tree
  res <- p185b_mini_check(mini, c("--out", out, "--lock", lock, "--previous-lock", p185b_lock_dir(),
                                  "--steps", "upgrade"))
  expect_identical(res$status, 0L, info = res$out)

  # the conformance runner is checked when that step is selected
  mini <- p185b_mini_checkout(list(`run-tests.R` = new, `run-dplyr-conformance.R` = old))
  res <- p185b_mini_check(mini, c("--out", out, "--lock", lock))
  expect_identical(res$status, 2L, info = res$out)
  expect_match(res$out, "tools/run-dplyr-conformance.R", fixed = TRUE)
  expect_identical(p185b_mini_check(mini, c("--out", out, "--lock", lock, "--steps", "suite"))$status, 0L)

  # both know it: the plan is made
  mini <- p185b_mini_checkout(list(`run-tests.R` = new, `run-dplyr-conformance.R` = new))
  expect_identical(p185b_mini_check(mini, c("--out", out, "--lock", lock))$status, 0L)
})
