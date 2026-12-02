# #178: the pieces of the binding build and loader that the acceptance files
# (test-parity-178-*.R) only exercise end to end: configure's Makevars is
# rewritten only when its content changes (so a second tool start compiles
# nothing), Rcpp's headers come from configure, the Makefile is plain make (R CMD
# check reads it), the tools clear an old root src/, and the loader names what
# differs between a binding and the manifest; build-tarball.sh leaves an old
# root src/ out, the skip helpers fail rather than skip where the tools require
# the binding, and diagnostics() says why a binding was refused. No GPU needed.

b178_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

b178_binding <- function(...) file.path(b178_root(), "inst", "binding", ...)

b178_skip_if_no_binding_sources <- function() {
  skip_on_os("windows")
  skip_if_not(
    file.exists(b178_binding("configure")) && file.exists(b178_binding("Makefile")) &&
      file.exists(b178_binding("src", "Makevars.in")),
    "binding sources not available in this test context"
  )
}

b178_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

# A conda-style prefix with just what configure looks for (as test-configure.R).
b178_fake_prefix <- function(root) {
  b178_touch(file.path(root, "targets", "x86_64-linux", "include", "cuda.h"))
  b178_touch(file.path(root, "targets", "x86_64-linux", "lib", "stubs", "libcuda.so"))
  dir.create(file.path(root, "bin"), recursive = TRUE, showWarnings = FALSE)
  writeLines(c("#!/usr/bin/env bash", "echo 'Cuda compilation tools, release 13.0, V13.0.0'"),
             file.path(root, "bin", "nvcc"))
  Sys.chmod(file.path(root, "bin", "nvcc"), "0755")
  b178_touch(file.path(root, "lib", "libcudart.so"))
  b178_touch(file.path(root, "include", "cudf", "types.hpp"))
  b178_touch(file.path(root, "lib", "libcudf.so"))
  root
}

# Runs configure in a scratch copy of the binding (configure and
# src/Makevars.in) and returns its status and output; the scratch dir is `pkg`.
b178_configure <- function(pkg, prefix, env = character()) {
  args <- c("-u", "CUDA_HOME", "-u", "CUDF_HOME", "-u", "CUPLYR_WHEEL_PREFIX",
            "-u", "CUPLYR_WERROR_DEPRECATED", "-u", "RCPP_INCLUDE",
            sprintf("%s=%s", names(env), env),
            paste0("CONDA_PREFIX=", prefix), "CUPLYR_ALLOW_CUDA_STUBS=1",
            "bash", "configure")
  out <- suppressWarnings(withr::with_dir(pkg, system2("env", args, stdout = TRUE, stderr = TRUE)))
  list(status = as.integer(attr(out, "status") %||% 0L), output = paste(out, collapse = "\n"))
}

b178_scratch_binding <- function(env = parent.frame()) {
  pkg <- withr::local_tempdir("cuplyr178b-", .local_envir = env)
  dir.create(file.path(pkg, "src"))
  file.copy(b178_binding("configure"), pkg)
  file.copy(b178_binding("src", "Makevars.in"), file.path(pkg, "src"))
  pkg
}

test_that("configure rewrites src/Makevars only when its content changes", {
  b178_skip_if_no_binding_sources()
  prefix <- b178_fake_prefix(withr::local_tempdir("conda-env-"))
  pkg <- b178_scratch_binding()
  makevars <- file.path(pkg, "src", "Makevars")

  res <- b178_configure(pkg, prefix)
  expect_identical(res$status, 0L, info = res$output)
  expect_true(file.exists(makevars))
  expect_false(file.exists(file.path(pkg, "src", "Makevars.new")), label = "a leftover temporary Makevars")

  # Same inputs: the file and its mtime are left alone.
  old <- as.POSIXct("2020-01-01", tz = "UTC")
  Sys.setFileTime(makevars, old)
  res <- b178_configure(pkg, prefix)
  expect_identical(res$status, 0L, info = res$output)
  expect_equal(as.numeric(file.mtime(makevars)), as.numeric(old))

  # Other inputs (the deprecation switch): rewritten.
  res <- b178_configure(pkg, prefix, c(CUPLYR_WERROR_DEPRECATED = "1"))
  expect_identical(res$status, 0L, info = res$output)
  expect_gt(as.numeric(file.mtime(makevars)), as.numeric(old))
  expect_match(paste(readLines(makevars), collapse = "\n"), "-Werror=deprecated-declarations", fixed = TRUE)
})

test_that("configure puts Rcpp's include directory in Makevars, and fails when it has none", {
  b178_skip_if_no_binding_sources()
  prefix <- b178_fake_prefix(withr::local_tempdir("conda-env-"))

  # RCPP_INCLUDE wins over asking R
  inc <- withr::local_tempdir("rcpp-include-")
  file.create(file.path(inc, "Rcpp.h"))
  pkg <- b178_scratch_binding()
  res <- b178_configure(pkg, prefix, c(RCPP_INCLUDE = inc))
  expect_identical(res$status, 0L, info = res$output)
  flags <- grep("^PKG_CPPFLAGS=", readLines(file.path(pkg, "src", "Makevars")), value = TRUE)
  expect_match(flags, paste0("-I", inc), fixed = TRUE)

  # asked from R when unset: the Rcpp this session uses
  pkg <- b178_scratch_binding()
  res <- b178_configure(pkg, prefix)
  expect_identical(res$status, 0L, info = res$output)
  flags <- grep("^PKG_CPPFLAGS=", readLines(file.path(pkg, "src", "Makevars")), value = TRUE)
  expect_match(flags, "Rcpp/include", fixed = TRUE)

  # a directory with no Rcpp.h: an error naming Rcpp, and no Makevars
  empty <- withr::local_tempdir("no-rcpp-")
  pkg <- b178_scratch_binding()
  res <- b178_configure(pkg, prefix, c(RCPP_INCLUDE = empty))
  expect_false(identical(res$status, 0L))
  expect_match(res$output, "Rcpp", fixed = TRUE)
  expect_false(file.exists(file.path(pkg, "src", "Makevars")))
})

test_that("the binding Makefile is plain make (R CMD check reads every Makefile)", {
  b178_skip_if_no_binding_sources()
  lines <- readLines(b178_binding("Makefile"), warn = FALSE)
  code <- lines[!grepl("^\\s*#", lines)]
  gnu <- "\\+=|:=|!=|\\?=|^\\s*(ifeq|ifneq|ifdef|ifndef|else|endif)\\b|\\$\\((shell|wildcard|if|sort|patsubst|filter|subst|foreach|call)\\b|\\.NOTPARALLEL"
  expect_identical(grep(gnu, code, value = TRUE, perl = TRUE), character())
})

test_that("an old root src/ holding only build outputs is removed, anything else is kept", {
  path <- testthat::test_path("..", "..", "tools", "ensure-optimized.R")
  skip_if_not(file.exists(path), "tools/ is not shipped in the package tarball")
  env <- new.env()
  sys.source(path, envir = env)

  root <- withr::local_tempdir("cuplyr178s-")
  src <- file.path(root, "src")
  for (f in c("cuplyr.so", "a.o", "Makevars", ".cuplyr-build-env")) b178_touch(file.path(src, f))
  expect_message(removed <- env$cuplyr_remove_leftover_src(root), "removed the old build outputs")
  expect_true(removed)
  expect_false(dir.exists(src))
  expect_false(env$cuplyr_remove_leftover_src(root))  # nothing there: nothing to do

  # a source file (or anything else) in it: left alone, with a warning
  for (f in c("x.o", "mine.cpp")) b178_touch(file.path(src, f))
  expect_warning(removed <- env$cuplyr_remove_leftover_src(root), "mine.cpp")
  expect_false(removed)
  expect_setequal(list.files(src), c("x.o", "mine.cpp"))
})

# A tiny package with this tree's scripts/build-tarball.sh and the cleanup it
# sources (tools/ensure-optimized.R), and a root src/ holding `src_files`.
b178_fake_package <- function(src_files, env = parent.frame()) {
  root <- withr::local_tempdir("cuplyr178p-", .local_envir = env)
  writeLines(c("Package: b178fake", "Version: 0.0.1", "Title: Fake", "Description: Fake.",
               "License: MIT", "Author: x", "Maintainer: x <x@example.com>"),
             file.path(root, "DESCRIPTION"))
  writeLines("export(f)", file.path(root, "NAMESPACE"))
  b178_touch(file.path(root, "R", "f.R"))
  writeLines("f <- function() 1", file.path(root, "R", "f.R"))
  for (d in c("scripts", "tools")) dir.create(file.path(root, d))
  file.copy(file.path(b178_root(), "scripts", "build-tarball.sh"), file.path(root, "scripts"))
  file.copy(file.path(b178_root(), "tools", "ensure-optimized.R"), file.path(root, "tools"))
  for (f in src_files) b178_touch(file.path(root, "src", f))
  root
}

# Runs the fake package's build-tarball.sh; returns its status, output and tarball.
b178_build_tarball <- function(root) {
  out <- withr::local_tempdir("cuplyr178o-")
  stage <- withr::local_tempdir("cuplyr178g-")
  log <- suppressWarnings(system2(
    "bash", c(shQuote(file.path(root, "scripts", "build-tarball.sh")),
              "--out-dir", shQuote(out), "--stage-dir", shQuote(stage)),
    stdout = TRUE, stderr = TRUE,
    env = paste0("PATH=", shQuote(paste(R.home("bin"), Sys.getenv("PATH"), sep = ":")))
  ))
  tarball <- list.files(out, pattern = "\\.tar\\.gz$", full.names = TRUE)
  list(status = as.integer(attr(log, "status") %||% 0L), output = paste(log, collapse = "\n"),
       files = if (length(tarball) == 1L) utils::untar(tarball, list = TRUE) else NULL)
}

test_that("build-tarball.sh leaves out an old root src/ of build outputs, and stops on any other", {
  skip_on_os("windows")
  skip_if_not(file.exists(file.path(b178_root(), "scripts", "build-tarball.sh")) &&
                file.exists(file.path(b178_root(), "tools", "ensure-optimized.R")),
              "scripts/ and tools/ are not shipped in the package tarball")

  root <- b178_fake_package(c("cuplyr.so", "a.o", "Makevars", ".cuplyr-build-env"))
  r <- b178_build_tarball(root)
  expect_identical(r$status, 0L, label = r$output)
  expect_true("b178fake/R/f.R" %in% r$files, label = r$output)
  expect_false(any(grepl("^b178fake/src(/|$)", r$files)), label = "a src/ directory in the tarball")
  expect_true(file.exists(file.path(root, "src", "a.o")))  # only the staged copy loses it

  root <- b178_fake_package(c("a.o", "mine.cpp"))
  r <- b178_build_tarball(root)
  expect_false(identical(r$status, 0L))
  expect_match(r$output, "holds files other than old build outputs", fixed = TRUE)
  expect_null(r$files)
})

# Makes the loader's state say the binding was refused for `reason`, until the
# calling test ends: a sticky failure, as a load that was tried and failed leaves
# (without it the report would run the loader again and replace the reason).
b178_local_refused_binding <- function(reason, env = parent.frame()) {
  fields <- c("path", "error", "failure", "loaded")
  saved <- mget(fields, envir = .cuplyr_binding, ifnotfound = rep(list(NULL), length(fields)))
  withr::defer({
    for (f in fields) {
      if (is.null(saved[[f]])) {
        if (exists(f, envir = .cuplyr_binding, inherits = FALSE)) rm(list = f, envir = .cuplyr_binding)
      } else {
        assign(f, saved[[f]], envir = .cuplyr_binding)
      }
    }
  }, envir = env)
  .cuplyr_binding$path <- NULL
  .cuplyr_binding$loaded <- NULL
  .cuplyr_binding$error <- reason
  .cuplyr_binding$failure <- structure(
    class = c("cuplyr_error_backend_corrupt", "cuplyr_binding_error", "error", "condition"),
    list(message = reason, call = NULL)
  )
}

# "ran", "skipped", or the error message.
b178_skip_outcome <- function(expr) {
  tryCatch({
    expr
    "ran"
  }, skip = function(e) "skipped", error = function(e) conditionMessage(e))
}

test_that("a refused binding is a failure under the tools and under CUPLYR_REQUIRE_GPU, else a skip", {
  b178_local_refused_binding("refused for the test")
  withr::local_envvar(CUPLYR_DISABLE_GPU = "true", CUPLYR_REQUIRE_GPU = NA,
                      CUPLYR_TEST_BUILT = "/some/worktree")
  # tools/ runners: skip_if_no_binding() lets the test run, so its native call fails
  expect_identical(b178_skip_outcome(skip_if_no_binding()), "ran")

  # R CMD check (no CUPLYR_TEST_BUILT): a skip, as on a machine with no binding ...
  withr::local_envvar(CUPLYR_TEST_BUILT = NA)
  expect_identical(b178_skip_outcome(skip_if_no_binding()), "skipped")
  expect_identical(b178_skip_outcome(skip_if_no_gpu()), "skipped")

  # ... unless tools/check runs it in GPU mode, which sets CUPLYR_REQUIRE_GPU
  withr::local_envvar(CUPLYR_REQUIRE_GPU = "1")
  expect_identical(b178_skip_outcome(skip_if_no_binding()),
                   "the C++ binding is not available, and CUPLYR_REQUIRE_GPU is set: refused for the test")
  expect_identical(b178_skip_outcome(skip_if_no_gpu()),
                   "GPU not available, and CUPLYR_REQUIRE_GPU is set: refused for the test")
})

test_that("diagnostics() names the loaded binding, or why there is none", {
  path <- .cuplyr_binding$path
  if (!is.null(path)) {
    expect_identical(diagnostics(redact = FALSE)$cuplyr_so_path, path)
  }

  reason <- "/x/cuplyr.so does not match this version of cuplyr (_cuplyr_f is missing)"
  b178_local_refused_binding(reason)
  info <- diagnostics(redact = FALSE)
  expect_identical(info$cuplyr_so_path, paste0("not loaded: ", reason))
  expect_identical(info$cuplyr_runpath, NA_character_)
})

test_that("the binding check names every kind of difference from the manifest", {
  manifest <- data.frame(symbol = c("_cuplyr_a", "_cuplyr_b", "_cuplyr_c"),
                         nargs = c(0L, 1L, 2L), stringsAsFactors = FALSE)
  routine <- function(n) list(numParameters = n)
  same <- list(`_cuplyr_a` = routine(0L), `_cuplyr_b` = routine(1L), `_cuplyr_c` = routine(2L))
  expect_identical(cuplyr_binding_differences(same, manifest), character())

  differs <- list(`_cuplyr_a` = routine(0L), `_cuplyr_b` = routine(3L), `_cuplyr_x` = routine(1L))
  d <- paste(cuplyr_binding_differences(differs, manifest), collapse = "\n")
  expect_match(d, "_cuplyr_c", fixed = TRUE)                    # expected, missing
  expect_match(d, "_cuplyr_x", fixed = TRUE)                    # registered, unknown
  expect_match(d, "_cuplyr_b (binding 3, package 1)", fixed = TRUE)  # another arity
  expect_false(grepl("_cuplyr_a", d, fixed = TRUE))
})

test_that("the manifest reader refuses a file that is not a manifest", {
  good <- withr::local_tempfile(lines = c("symbol\tnargs", "_cuplyr_a\t0", "_cuplyr_b\t2"))
  m <- cuplyr_read_manifest(good)
  expect_identical(m$symbol, c("_cuplyr_a", "_cuplyr_b"))
  expect_identical(m$nargs, c(0L, 2L))

  bad <- withr::local_tempfile(lines = c("name\tn", "_cuplyr_a\t0"))
  expect_error(cuplyr_read_manifest(bad), "header")
  expect_error(cuplyr_read_manifest(file.path(tempdir(), "no-such-manifest.tsv")), "manifest")
})
