# #185, the review's follow-ups to tools/runtime-check and the managed mode of
# the runners (test-parity-185-runtime-check.R is the acceptance file and is
# not edited):
#
#   - the perf gate times a managed binding, which is stripped and records no
#     compiler flags, and keeps its flag check for development builds
#   - the runners refuse a managed run before they load the package (no GPU work)
#   - tools/runtime-check: baseline overrides, `--steps ''`, and a tree whose
#     runners have no managed mode is refused
#   - the managed step's RMM check uploads its table outside the tracking window
#   - scrubbed(), the environment every R process of the check runs with
#   - skip_unless_git_checkout(), for the tests that run a tools/ wrapper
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
  skip_unless_git_checkout(root)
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
    # the file is named once per test file (the helpers are sourced again for
    # each), not once per benchmark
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

# --- the managed step's RMM check --------------------------------------------------

# The R code of a helper tools/runtime-check writes into DIR/r/ (a quoted heredoc).
p185b_heredoc <- function(name) {
  lines <- readLines(p185b_script())
  start <- which(lines == sprintf("  cat > \"$out/r/%s\" <<'R'", name))
  expect_length(start, 1L)
  end <- start + which(lines[-seq_len(start)] == "R")[[1L]]
  lines[(start + 1L):(end - 1L)]
}

# The first call to a function named `fn` (bare or ns$fn) in `expr`, or NULL.
p185b_find_call <- function(expr, fn) {
  if (!is.call(expr)) return(NULL)
  head <- expr[[1L]]
  if (is.call(head) && identical(head[[1L]], as.name("$"))) head <- head[[3L]]
  if (identical(head, as.name(fn))) return(expr)
  for (i in seq_along(expr)[-1L]) {
    if (identical(expr[[i]], quote(expr = ))) next
    hit <- p185b_find_call(expr[[i]], fn)
    if (!is.null(hit)) return(hit)
  }
  NULL
}

test_that("the managed step's RMM check uploads its table before the tracking window opens", {
  p185b_root()
  # The check passes when the parquet write's allocations reach the binding's
  # tracking adaptor, which they do only when libcudf shares the binding's RMM
  # resource. The upload is the binding's own allocation, seen either way: inside
  # the window it alone met the threshold and passed a binding that shares nothing.
  code <- parse(text = p185b_heredoc("managed.R"), keep.source = FALSE)
  at <- which(vapply(code, function(e) !is.null(p185b_find_call(e, "gpu_alloc_tracking")), NA))
  expect_length(at, 1L)
  window <- p185b_find_call(code[[at]], "gpu_alloc_tracking")[[2L]]
  write <- p185b_find_call(window, "write_parquet_gpu")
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
  expect_match(paste(p185b_heredoc("managed.R"), collapse = "\n"),
               "tracked$allocated_bytes < table_bytes", fixed = TRUE)
})

# --- the environment of the check's R processes ------------------------------------

test_that("scrubbed() runs a command with the managed environment, git fenced at --out's parent", {
  skip_if(!nzchar(Sys.which("bash")), "bash not available")
  skip_if_not_installed("processx")
  lines <- readLines(p185b_script())
  start <- which(lines == "scrubbed() {")
  expect_length(start, 1L)
  end <- start + which(lines[-seq_len(start)] == "}")[[1L]]

  base <- withr::local_tempdir("p185b-scrub-")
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
  res <- p185b_run("bash", c("-c", code, "scrubbed", out, cache), base, set = leaked)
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
  lines <- readLines(p185b_script())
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
  export <- withr::local_tempdir("p185b-export-")
  res <- tryCatch({ skip_unless_git_checkout(export); "ran" }, skip = function(e) conditionMessage(e))
  expect_match(res, "tools/lib.sh", fixed = TRUE)
  expect_match(res, "git checkout", fixed = TRUE)
  # a clone has a .git directory, a worktree a .git file
  dir.create(file.path(export, ".git"))
  expect_identical(tryCatch({ skip_unless_git_checkout(export); "ran" }, skip = function(e) "skipped"), "ran")
  wt <- withr::local_tempdir("p185b-wt-")
  writeLines("gitdir: /somewhere/.git/worktrees/x", file.path(wt, ".git"))
  expect_identical(tryCatch({ skip_unless_git_checkout(wt); "ran" }, skip = function(e) "skipped"), "ran")
})
