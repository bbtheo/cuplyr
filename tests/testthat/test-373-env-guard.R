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
#   directory's absolute paths;
# - a compiler error line is one pattern for the check and the gate
#   (cuplyr_compiler_errors() in tools/lib.sh): a `fatal error:` (a header the
#   release lacks, a compiler killed for lack of memory) counts, so a header
#   only 26.10 has fails the 26.02 build as a compiler error;
# - a relative CUPLYR_PIXI_MANIFEST still passes the environment guard.
#
# CPU only; the compiling tests build one small file and skip without a
# libcudf in the active environment or without the rapids2602 environment.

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
# probe.cpp (by default one that includes no libcudf header).
g373_mini_pkg <- function(probe = 'extern "C" int cuplyr_probe373g() { return 0; }', env = parent.frame()) {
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
  writeLines(probe, file.path(binding, "src", "probe.cpp"))
  dir
}

# `wd`: the directory to run it in (the script's path is taken first: the
# package root is relative to the test directory).
g373_run_check <- function(args, dir, env = character(), wd = NULL) {
  script <- file.path(g373_root(), "tools", "check-deprecations")
  if (!is.null(wd)) withr::local_dir(wd)
  out <- withr::with_envvar(c(CUPLYR_WHEEL_PREFIX = NA, CUDF_HOME = NA, env), suppressWarnings(
    system2(script, c("--src", shQuote(dir), args), stdout = TRUE, stderr = TRUE)
  ))
  list(status = as.integer(attr(out, "status") %||% 0L), output = out)
}

# The pixi manifest the tools use (CUPLYR_PIXI_MANIFEST, else the main
# checkout's pixi.toml), and a skip without its rapids2602 environment.
g373_manifest <- function() {
  m <- Sys.getenv("CUPLYR_PIXI_MANIFEST")
  if (nzchar(m)) return(normalizePath(m, mustWork = FALSE))
  common <- suppressWarnings(system2("git", c("-C", shQuote(g373_root()), "rev-parse",
                                              "--path-format=absolute", "--git-common-dir"),
                                     stdout = TRUE, stderr = FALSE))
  file.path(dirname(common[1L]), "pixi.toml")
}

g373_skip_if_no_2602 <- function() {
  skip_if_not(dir.exists(file.path(dirname(g373_manifest()), ".pixi", "envs", "rapids2602", "conda-meta")),
              "pixi environment rapids2602 is not installed")
}

g373_skip_if_no_active_libcudf <- function() {
  prefix <- Sys.getenv("CONDA_PREFIX")
  skip_if_not(nzchar(prefix) && file.exists(file.path(prefix, "include", "cudf", "types.hpp")),
              "no libcudf in the active environment")
}

# Runs `cuplyr_compiler_errors` of tools/lib.sh on `lines` (as a file).
g373_compiler_errors <- function(lines) {
  f <- withr::local_tempfile(lines = lines)
  out <- suppressWarnings(system2(
    "bash", c("-c", shQuote(sprintf("source %s; cuplyr_compiler_errors %s",
                                    shQuote(file.path(g373_root(), "tools", "lib.sh")), shQuote(f)))),
    stdout = TRUE, stderr = TRUE))
  stopifnot(is.null(attr(out, "status")))
  out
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
    # how to install it, without a path
    expect_match(line, "`pixi install -e nope373`", fixed = TRUE)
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

test_that("#373: the environment directory of a relative CUPLYR_PIXI_MANIFEST is absolute", {
  g373_skip_if_no_source_tree()
  fake <- g373_fake_pixi("nope373", installed = FALSE)
  dir <- g373_mini_pkg()
  env <- fake$env
  env[["CUPLYR_PIXI_MANIFEST"]] <- "pixi.toml"
  res <- g373_run_check(c("--env", "nope373", "--compile-only"), dir, env, wd = fake$dir)
  info <- paste(res$output, collapse = "\n")
  expect_false(identical(res$status, 0L), label = info)
  expect_true(file.path(normalizePath(fake$dir), ".pixi", "envs", "nope373") %in%
                sub("^environment directory: ", "", grep("^environment directory: ", res$output, value = TRUE)),
              info = info)
})

test_that("#373: a relative CUPLYR_PIXI_MANIFEST passes the guard on a correct 26.02 build", {
  g373_skip_if_no_source_tree()
  g373_skip_if_no_2602()
  manifest <- g373_manifest()
  dir <- g373_mini_pkg()
  # the guard compares configure's libcudf with the environment directory after
  # the check has changed into the build copy
  res <- g373_run_check(c("--env", "rapids2602", "--compile-only"), dir,
                        c(CUPLYR_PIXI_MANIFEST = basename(manifest), CUPLYR_ENV_ACTIVE = NA),
                        wd = dirname(manifest))
  info <- paste(res$output, collapse = "\n")
  expect_identical(res$status, 0L, label = paste("exit status\n", info))
  expect_true(any(grepl("^build: PASS \\(compiled against libcudf 26\\.02", res$output)), info = info)
})

test_that("#373: cuplyr_compiler_errors counts fatal errors, once each, and no warning or command line", {
  g373_skip_if_no_source_tree()
  expect_identical(
    g373_compiler_errors(c(
      "g++ -std=gnu++20 -Werror=deprecated-declarations -c probe.cpp -o probe.o",
      "probe.cpp:1:10: fatal error: cudf/reduction/distinct_count.hpp: No such file or directory",
      "    1 | #include <cudf/reduction/distinct_count.hpp>",
      "compilation terminated.",
      "probe.cpp:3:5: warning: 'f' is deprecated [-Wdeprecated-declarations]",
      "probe.cpp:4:5: error: 'g' was not declared in this scope",
      "probe.cpp:1:10: fatal error: cudf/reduction/distinct_count.hpp: No such file or directory",
      "g++: fatal error: Killed signal terminated program cc1plus",
      "make[1]: *** [/usr/lib64/R/etc/Makeconf:199: probe.o] Error 1",
      "make: *** [Makefile:27: all] Error 1"
    )),
    c(
      "probe.cpp:1:10: fatal error: cudf/reduction/distinct_count.hpp: No such file or directory",
      "probe.cpp:4:5: error: 'g' was not declared in this scope",
      "g++: fatal error: Killed signal terminated program cc1plus"
    )
  )
  expect_identical(g373_compiler_errors(c("make: Nothing to be done for 'all'.", "")), character())
})

test_that("#373: a header only 26.10 has fails the 26.02 build as a compiler error", {
  g373_skip_if_no_source_tree()
  g373_skip_if_no_2602()
  # 26.10 has this header, 26.02 does not (cuplyr_compat.hpp guards it)
  dir <- g373_mini_pkg(c(
    "#include <cudf/reduction/distinct_count.hpp>",
    'extern "C" int cuplyr_probe373g() { return 0; }'
  ))
  res <- g373_run_check(c("--env", "rapids2602", "--compile-only"), dir)
  info <- paste(res$output, collapse = "\n")
  expect_false(identical(res$status, 0L), label = paste("exit status\n", info))
  expect_true(any(grepl("probe\\.cpp:1:10: fatal error: cudf/reduction/distinct_count\\.hpp", res$output)),
              info = info)
  line <- grep("^build: FAIL", res$output, value = TRUE)
  expect_identical(line, "build: FAIL (the build failed with 1 compiler error; see the build log)", info = info)
  expect_false(any(grepl("build: PASS", res$output, fixed = TRUE)), info = info)
})

test_that("#373: the 26.10 check names a failed build's compiler errors when no deprecation is among them", {
  g373_skip_if_no_source_tree()
  g373_skip_if_no_active_libcudf()
  dir <- g373_mini_pkg(c(
    "#include <cuplyr_probe373g_no_such_header.hpp>",
    'extern "C" int cuplyr_probe373g() { return 0; }'
  ))
  res <- g373_run_check(character(), dir)
  info <- paste(res$output, collapse = "\n")
  expect_false(identical(res$status, 0L), label = paste("exit status\n", info))
  line <- grep("^deprecations: FAIL", res$output, value = TRUE)
  expect_identical(
    line,
    "deprecations: FAIL (the build failed with 1 compiler error and no call to a deprecated declaration; see the build log)",
    info = info
  )
})
