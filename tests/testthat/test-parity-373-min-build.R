# #373: the binding sources compile on the oldest supported RAPIDS (26.02), and
# a check can prove it next to the 26.10 deprecation check.
#
#   tools/check-deprecations --env NAME [--compile-only]
#
# --env NAME compiles against the pixi environment NAME of CUPLYR_PIXI_MANIFEST,
# activated afresh even when the caller already runs in another environment
# (the merge gate runs inside the default one). An environment that is not
# installed is a FAIL that says so, before pixi is called and before anything
# compiles: nothing may be installed. --compile-only builds without
# -Werror=deprecated-declarations and reports `build: PASS|FAIL (...)`: on the
# minimum release only a compile error fails (the 26.10 check owns
# deprecations).
#
# Like test-parity-146-deprecations.R, these compile a small binding (the real
# inst/binding configure, Makefile and src/Makevars.in) in a temporary
# directory; one test compiles the real ops_expr.cpp with every header of
# inst/binding/src. CPU only; they skip without the source tree or without the
# rapids2602 environment.

p373_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

p373_skip_if_no_source_tree <- function() {
  root <- p373_root()
  skip_if_not(
    file.exists(file.path(root, "inst", "binding", "configure")) &&
      file.exists(file.path(root, "inst", "binding", "src", "Makevars.in")) &&
      file.exists(file.path(root, "tools", "check-deprecations")),
    "source tree not available in this test context"
  )
  skip_unless_git_checkout(root)
}

# The pixi manifest the tools use (CUPLYR_PIXI_MANIFEST, else the main
# checkout's pixi.toml).
p373_manifest <- function() {
  m <- Sys.getenv("CUPLYR_PIXI_MANIFEST")
  if (nzchar(m)) return(m)
  common <- suppressWarnings(system2("git", c("-C", shQuote(p373_root()), "rev-parse",
                                              "--path-format=absolute", "--git-common-dir"),
                                     stdout = TRUE, stderr = FALSE))
  file.path(dirname(common[1L]), "pixi.toml")
}

p373_env_dir <- function(name = "rapids2602") {
  file.path(dirname(p373_manifest()), ".pixi", "envs", name)
}

p373_skip_if_no_2602 <- function() {
  skip_if_not(dir.exists(file.path(p373_env_dir(), "conda-meta")),
              "pixi environment rapids2602 is not installed")
}

# A one-file binding: the real configure, Makefile and src/Makevars.in, plus
# `files` (name -> lines) in inst/binding/src/, and `copy` (names of files in
# the real inst/binding/src/) copied beside them.
p373_mini_pkg <- function(files = list(), copy = character(), env = parent.frame()) {
  root <- p373_root()
  dir <- withr::local_tempdir("cuplyr373-", .local_envir = env)
  binding <- file.path(dir, "inst", "binding")
  dir.create(file.path(binding, "src"), recursive = TRUE)
  stopifnot(all(file.copy(file.path(root, "inst", "binding", c("configure", "Makefile")), binding)))
  Sys.chmod(file.path(binding, "configure"), "755")
  copy <- unique(c("Makevars.in", "cuplyr_compat.hpp", copy))
  stopifnot(all(file.copy(file.path(root, "inst", "binding", "src", copy), file.path(binding, "src"))))
  writeLines(c(
    "Package: cuplyrprobe373",
    "Version: 0.0.1",
    "Title: Minimum RAPIDS Build Probe",
    "Description: Compiles a few files with the cuplyr build flags.",
    "License: GPL-3"
  ), file.path(dir, "DESCRIPTION"))
  writeLines("# probe", file.path(dir, "NAMESPACE"))
  for (nm in names(files)) writeLines(files[[nm]], file.path(binding, "src", nm))
  dir
}

# Runs tools/check-deprecations with `args` (plus --src `dir` when given) and
# extra environment `env`; list(status, output (one string)).
p373_run_check <- function(args, dir = NULL, env = character()) {
  script <- file.path(p373_root(), "tools", "check-deprecations")
  if (!is.null(dir)) args <- c("--src", shQuote(dir), args)
  out <- withr::with_envvar(c(CUPLYR_WHEEL_PREFIX = NA, CUDF_HOME = NA, env), suppressWarnings(
    system2(script, args, stdout = TRUE, stderr = TRUE)
  ))
  list(status = as.integer(attr(out, "status") %||% 0L), output = paste(out, collapse = "\n"))
}

# Compiles only against libcudf 26.02 (26.10 has the new-API marker header),
# and calls a deprecated declaration.
p373_probe_2602 <- c(
  '#include "cuplyr_compat.hpp"',
  'static_assert(!CUPLYR_CUDF_NEW_API, "probe373: these are not the RAPIDS 26.02 headers");',
  '[[deprecated("probe373: deprecated")]] inline int cuplyr_probe373_old() { return 1; }',
  'extern "C" int cuplyr_probe373() { return cuplyr_probe373_old(); }'
)

test_that("#373: --env with an environment that is not installed fails, says so, and calls no pixi", {
  p373_skip_if_no_source_tree()
  t <- withr::local_tempdir("cuplyr373-noenv-")
  writeLines(c("[workspace]", 'name = "probe373"'), file.path(t, "pixi.toml"))
  bin <- file.path(t, "bin")
  dir.create(bin)
  calls <- file.path(t, "pixi-calls.log")
  writeLines(c("#!/usr/bin/env bash", sprintf('echo "pixi $*" >> %s', shQuote(calls)), "exit 97"),
             file.path(bin, "pixi"))
  Sys.chmod(file.path(bin, "pixi"), "755")
  dir <- p373_mini_pkg(list(probe.cpp = 'extern "C" int cuplyr_probe373() { return 0; }'))
  env <- c(CUPLYR_PIXI_MANIFEST = file.path(t, "pixi.toml"), CUPLYR_ENV_ACTIVE = NA,
           PATH = paste(bin, Sys.getenv("PATH"), sep = .Platform$path.sep))

  for (mode in list(character(), "--compile-only")) {
    prefix <- if (length(mode)) "build" else "deprecations"
    res <- p373_run_check(c("--env", "nope373", mode), dir = dir, env = env)
    info <- paste(mode, res$output, sep = "\n")
    expect_false(identical(res$status, 0L), label = paste("exit status\n", info))
    expect_match(res$output, paste0(prefix, ": FAIL [^\n]*nope373[^\n]*not installed"), perl = TRUE,
                 info = info)
    expect_false(grepl(": PASS", res$output, fixed = TRUE), info = info)
    expect_false(grepl("Found libcudf", res$output, fixed = TRUE), label = paste("nothing compiled\n", info))
  }
  expect_false(file.exists(calls), label = "pixi was called for an environment that is not installed")
})

test_that("#373: --env rapids2602 --compile-only builds against 26.02 and only warns on a deprecation", {
  p373_skip_if_no_source_tree()
  p373_skip_if_no_2602()
  dir <- p373_mini_pkg(list(probe.cpp = p373_probe_2602))
  # Run from inside an activated default environment, as the merge gate does:
  # --env must switch to 26.02 anyway (the static_assert proves the headers).
  res <- p373_run_check(c("--env", "rapids2602", "--compile-only"), dir = dir)
  expect_identical(res$status, 0L, label = paste("exit status\n", res$output))
  expect_match(res$output, "build: PASS[^\n]*26\\.02", perl = TRUE)
  expect_false(grepl("probe373: these are not the RAPIDS 26.02 headers", res$output, fixed = TRUE),
               info = res$output)
  # the deprecation is shown, as a warning
  expect_match(res$output, "probe\\.cpp:[0-9]+:[0-9]+: warning: [^\n]*cuplyr_probe373_old", perl = TRUE)
  expect_false(grepl("deprecations: (PASS|FAIL)", res$output, perl = TRUE), info = res$output)
  # the sources are compiled in a copy
  expect_identical(list.files(file.path(dir, "inst", "binding", "src"), pattern = "(\\.o|\\.so)$|^Makevars$"),
                   character())
})

test_that("#373: --env rapids2602 without --compile-only still fails on a deprecated call", {
  p373_skip_if_no_source_tree()
  p373_skip_if_no_2602()
  dir <- p373_mini_pkg(list(probe.cpp = p373_probe_2602))
  res <- p373_run_check(c("--env", "rapids2602"), dir = dir)
  expect_false(identical(res$status, 0L), label = paste("exit status\n", res$output))
  # the verdict counts the deprecated call (not "... and no call to a deprecated declaration")
  expect_match(res$output, "deprecations: FAIL \\([1-9][0-9]* calls? to deprecated declaration", perl = TRUE)
  expect_match(res$output, "probe\\.cpp:[0-9]+:[0-9]+: error: [^\n]*cuplyr_probe373_old", perl = TRUE)
  expect_false(grepl("probe373: these are not the RAPIDS 26.02 headers", res$output, fixed = TRUE),
               info = res$output)
})

test_that("#373: --compile-only fails on a compile error", {
  p373_skip_if_no_source_tree()
  p373_skip_if_no_2602()
  dir <- p373_mini_pkg(list(probe.cpp = c(
    '#include "cuplyr_compat.hpp"',
    'extern "C" int cuplyr_probe373() { return probe373_undeclared_symbol; }'
  )))
  res <- p373_run_check(c("--env", "rapids2602", "--compile-only"), dir = dir)
  expect_false(identical(res$status, 0L), label = paste("exit status\n", res$output))
  expect_match(res$output, "build: FAIL", fixed = TRUE)
  expect_match(res$output, "probe\\.cpp:[0-9]+:[0-9]+: error: [^\n]*probe373_undeclared_symbol", perl = TRUE)
  expect_false(grepl("build: PASS", res$output, fixed = TRUE))
})

test_that("#373: the real ops_expr.cpp compiles against RAPIDS 26.02", {
  p373_skip_if_no_source_tree()
  p373_skip_if_no_2602()
  src <- file.path(p373_root(), "inst", "binding", "src")
  headers <- list.files(src, pattern = "\\.(hpp|h)$")
  dir <- p373_mini_pkg(copy = c(headers, "ops_expr.cpp"))
  res <- p373_run_check(c("--env", "rapids2602", "--compile-only"), dir = dir)
  expect_identical(res$status, 0L, label = paste("exit status\n", res$output))
  expect_match(res$output, "build: PASS[^\n]*26\\.02", perl = TRUE)
  expect_false(grepl("ops_expr\\.cpp:[0-9]+:[0-9]+: error:", res$output, perl = TRUE), info = res$output)
})
