# #178: the pieces of the binding build and loader that the acceptance files
# (test-parity-178-*.R) only exercise end to end: configure's Makevars is
# rewritten only when its content changes (so a second tool start compiles
# nothing), Rcpp's headers come from configure, the Makefile is plain make (R CMD
# check reads it), the tools clear an old root src/, and the loader names what
# differs between a binding and the manifest. No GPU needed.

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
