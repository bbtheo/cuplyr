# #373: the guards of `tools/check-deprecations --env NAME` that the acceptance
# files don't pin.
#
# - an `--env` run whose activation did not switch environments fails and says
#   which libcudf configure used (a `pixi shell-hook` that fails still lets
#   `eval` return 0 and leaves the caller's environment active);
# - the verdict line of a missing environment names the environment directory
#   relative to the manifest, since the merge gate copies the line into a public
#   summary; the absolute path is on a line of its own;
# - cuplyr_scrub_paths() (tools/lib.sh), which the gate applies to the compiler
#   errors it copies, drops the environment's, the build copy's and the home
#   directory's absolute paths.
#
# CPU only; the guard test compiles one trivial file and skips without a
# libcudf in the active environment.

g373_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

g373_skip_if_no_source_tree <- function() {
  root <- g373_root()
  skip_if_not(
    file.exists(file.path(root, "inst", "binding", "configure")) &&
      file.exists(file.path(root, "inst", "binding", "src", "Makevars.in")) &&
      file.exists(file.path(root, "tools", "check-deprecations")) &&
      file.exists(file.path(root, "tools", "lib.sh")),
    "source tree not available in this test context"
  )
  skip_unless_git_checkout(root)
}

# A one-file binding: the real configure, Makefile and src/Makevars.in and a
# probe that includes no libcudf header.
g373_mini_pkg <- function(env = parent.frame()) {
  root <- g373_root()
  dir <- withr::local_tempdir("cuplyr373g-", .local_envir = env)
  binding <- file.path(dir, "inst", "binding")
  dir.create(file.path(binding, "src"), recursive = TRUE)
  stopifnot(all(file.copy(file.path(root, "inst", "binding", c("configure", "Makefile")), binding)))
  Sys.chmod(file.path(binding, "configure"), "755")
  stopifnot(all(file.copy(file.path(root, "inst", "binding", "src", c("Makevars.in", "cuplyr_compat.hpp")),
                          file.path(binding, "src"))))
  writeLines(c(
    "Package: cuplyrprobe373g",
    "Version: 0.0.1",
    "Title: Environment Guard Probe",
    "Description: Compiles one file with the cuplyr build flags.",
    "License: GPL-3"
  ), file.path(dir, "DESCRIPTION"))
  writeLines("# probe", file.path(dir, "NAMESPACE"))
  writeLines('extern "C" int cuplyr_probe373g() { return 0; }', file.path(binding, "src", "probe.cpp"))
  dir
}

g373_run_check <- function(args, dir, env = character()) {
  script <- file.path(g373_root(), "tools", "check-deprecations")
  out <- withr::with_envvar(c(CUPLYR_WHEEL_PREFIX = NA, CUDF_HOME = NA, env), suppressWarnings(
    system2(script, c("--src", shQuote(dir), args), stdout = TRUE, stderr = TRUE)
  ))
  list(status = as.integer(attr(out, "status") %||% 0L), output = out)
}

# A manifest directory with a `pixi` on PATH that logs its calls and, as a
# `shell-hook`, prints nothing (exit 0): `eval` of nothing leaves the caller's
# environment active.
g373_fake_pixi <- function(env_name, installed, frame = parent.frame()) {
  t <- withr::local_tempdir("cuplyr373g-pixi-", .local_envir = frame)
  writeLines(c("[workspace]", 'name = "probe373g"'), file.path(t, "pixi.toml"))
  if (installed) dir.create(file.path(t, ".pixi", "envs", env_name, "conda-meta"), recursive = TRUE)
  bin <- file.path(t, "bin")
  dir.create(bin)
  writeLines(c("#!/usr/bin/env bash", sprintf('echo "pixi $*" >> %s', shQuote(file.path(t, "pixi-calls.log"))),
               "exit 0"),
             file.path(bin, "pixi"))
  Sys.chmod(file.path(bin, "pixi"), "755")
  list(dir = t, env = c(CUPLYR_PIXI_MANIFEST = file.path(t, "pixi.toml"), CUPLYR_ENV_ACTIVE = NA,
                        PATH = paste(bin, Sys.getenv("PATH"), sep = .Platform$path.sep)))
}

test_that("#373: an --env run whose activation did not switch environments fails, naming the libcudf", {
  g373_skip_if_no_source_tree()
  prefix <- Sys.getenv("CONDA_PREFIX")
  skip_if_not(nzchar(prefix) && file.exists(file.path(prefix, "include", "cudf", "types.hpp")),
              "no libcudf in the active environment")
  fake <- g373_fake_pixi("fake373", installed = TRUE)
  dir <- g373_mini_pkg()
  for (mode in list(character(), "--compile-only")) {
    verdict <- if (length(mode)) "build" else "deprecations"
    res <- g373_run_check(c("--env", "fake373", mode), dir, fake$env)
    info <- paste(verdict, paste(res$output, collapse = "\n"), sep = "\n")
    expect_false(identical(res$status, 0L), label = paste("exit status\n", info))
    expect_true(any(grepl(paste0("^", verdict, ": FAIL \\(configure used a libcudf outside the environment fake373"),
                          res$output)), info = info)
    expect_false(any(grepl(": PASS", res$output, fixed = TRUE)), info = info)
  }
  # pixi was asked to activate it (so the guard, not the missing-environment
  # check, is what failed)
  expect_true(file.exists(file.path(fake$dir, "pixi-calls.log")))
})

test_that("#373: the verdict of a missing environment is relative to the manifest, the absolute path on its own line", {
  g373_skip_if_no_source_tree()
  fake <- g373_fake_pixi("nope373", installed = FALSE)
  dir <- g373_mini_pkg()
  for (mode in list(character(), "--compile-only")) {
    verdict <- if (length(mode)) "build" else "deprecations"
    res <- g373_run_check(c("--env", "nope373", mode), dir, fake$env)
    info <- paste(res$output, collapse = "\n")
    expect_false(identical(res$status, 0L), label = info)
    line <- grep(paste0("^", verdict, ": FAIL"), res$output, value = TRUE)
    expect_length(line, 1L)
    expect_match(line, "nope373 is not installed at .pixi/envs/nope373", fixed = TRUE)
    expect_false(grepl(fake$dir, line, fixed = TRUE), info = info)
    expect_true(file.path(fake$dir, ".pixi", "envs", "nope373") %in%
                  sub("^environment directory: ", "", grep("^environment directory: ", res$output, value = TRUE)),
                info = info)
  }
  expect_false(file.exists(file.path(fake$dir, "pixi-calls.log")), label = "pixi was called")
})

test_that("#373: cuplyr_scrub_paths drops the environment's, the build copy's and the home directory's paths", {
  g373_skip_if_no_source_tree()
  scrub <- function(lines, home = "/home/someone373") {
    out <- withr::with_envvar(c(HOME = home), suppressWarnings(system2(
      "bash", c("-c", shQuote(sprintf("source %s; cuplyr_scrub_paths", shQuote(file.path(g373_root(), "tools", "lib.sh")))))
      , stdout = TRUE, stderr = TRUE, input = lines)))
    stopifnot(is.null(attr(out, "status")))
    out
  }
  expect_identical(
    scrub(c(
      "/home/someone373/cuplr/.pixi/envs/rapids2602/include/cudf/a.hpp:12:3: error: boom",
      "/tmp/tmp.Ab3/inst/binding/src/ops_expr.cpp:146:34: error: no member named 'x'",
      "/home/someone373/other/foo.cpp:1:1: error: y",
      "/usr/include/c++/14/optional:9:1: error: z"
    )),
    c(
      ".../include/cudf/a.hpp:12:3: error: boom",
      "src/ops_expr.cpp:146:34: error: no member named 'x'",
      "~/other/foo.cpp:1:1: error: y",
      ".../include/c++/14/optional:9:1: error: z"
    )
  )
  # a line without an absolute path, and the verdict lines the gate copies as
  # they are, come out unchanged
  same <- c(
    "ops_expr.cpp:146:34: error: 'struct cudf::strings::regex_program' has no member named 'get_literal_fast_path'",
    "build: FAIL (pixi environment rapids2602 is not installed at /nowhere/.pixi/envs/rapids2602)",
    "build: FAIL (environment rapids2602 is not installed at .pixi/envs/rapids2602 next to the manifest)",
    ""
  )
  expect_identical(scrub(same), same)
  expect_identical(scrub(character()), character())
})
