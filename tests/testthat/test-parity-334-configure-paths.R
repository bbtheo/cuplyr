# #334: the binding's configure (prefix mode, the default path) writes the paths
# it finds into src/Makevars as they are. A path with a space or a make or shell
# metacharacter there breaks the build in ways that are hard to read, so
# configure stops first with a clear error naming where the path came from.
# Paths with non-ASCII letters work and keep working.
#
# Fake prefixes and a fake CUDA toolkit in temporary directories; configure
# runs from a scratch copy of the script and template in a temporary directory,
# where its only output (src/Makevars) goes. Nothing is compiled, built or
# installed, and no GPU is needed.

p334c_skip <- function() {
  skip_on_os("windows")
  skip_if_no_source_tree()
  skip_if_not(file.exists(file.path(cuplyr_source_root(), "inst", "binding", "configure")), "configure not available")
  skip_if(Sys.which("bash") == "", "bash not available")
}

p334c_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

# A conda-style prefix at `prefix`: libcudf 26.10's headers, RMM's, and the four
# libraries in lib/.
p334c_prefix <- function(prefix) {
  p334c_touch(file.path(prefix, "include", "cudf", "types.hpp"))
  writeLines(c("#pragma once", "#define CUDF_VERSION_MAJOR 26", "#define CUDF_VERSION_MINOR 10",
               "#define CUDF_VERSION_PATCH 2"),
             file.path(prefix, "include", "cudf", "version_config.hpp"))
  p334c_touch(file.path(prefix, "include", "rmm", "rmm.hpp"))
  for (l in c("libcudf.so", "librmm.so", "libkvikio.so", "librapids_logger.so")) {
    p334c_touch(file.path(prefix, "lib", l))
  }
  prefix
}

# A CUDA toolkit at `cuda` (headers, nvcc that prints a release, the runtime and
# a stub driver) and Rcpp's header at `rcpp`.
p334c_toolchain <- function(cuda, rcpp) {
  p334c_touch(file.path(cuda, "include", "cuda.h"))
  nvcc <- file.path(cuda, "bin", "nvcc")
  dir.create(dirname(nvcc), recursive = TRUE, showWarnings = FALSE)
  writeLines(c("#!/bin/sh", "echo 'Cuda compilation tools, release 13.4, V13.4.0'"), nvcc)
  Sys.chmod(nvcc, "0755")
  p334c_touch(file.path(cuda, "lib64", "libcudart.so"))
  p334c_touch(file.path(cuda, "lib64", "stubs", "libcuda.so"))
  p334c_touch(file.path(rcpp, "Rcpp.h"))
  list(cuda = cuda, rcpp = rcpp)
}

# Runs configure from a scratch copy against `prefix` (CUDF_HOME, and
# CONDA_PREFIX unless `conda` is given). Returns the status, both streams and
# the generated Makevars' lines (NULL when none was written).
p334c_configure <- function(prefix, tools, conda = prefix) {
  pkg <- withr::local_tempdir("p334c-pkg-", .local_envir = parent.frame())
  dir.create(file.path(pkg, "src"))
  bdir <- file.path(cuplyr_source_root(), "inst", "binding")
  file.copy(file.path(bdir, "configure"), pkg)
  file.copy(file.path(bdir, "src", "Makevars.in"), file.path(pkg, "src"))
  out <- withr::local_tempfile(fileext = ".out", .local_envir = parent.frame())
  err <- withr::local_tempfile(fileext = ".err", .local_envir = parent.frame())
  unset <- c("CUPLYR_WHEEL_PREFIX", "CUDF_HOME", "CUDA_HOME", "CONDA_PREFIX", "CUPLYR_FORCE_CUDA_STUBS",
             "CUPLYR_ALLOW_CUDA_STUBS", "CUPLYR_WERROR_DEPRECATED", "RCPP_INCLUDE", "CUPLYR_CUDA_MIN_VERSION")
  env <- c(paste0("CONDA_PREFIX=", conda), paste0("CUDF_HOME=", prefix), paste0("CUDA_HOME=", tools$cuda),
           "CUPLYR_ALLOW_CUDA_STUBS=1", paste0("RCPP_INCLUDE=", tools$rcpp))
  args <- c(as.vector(rbind("-u", unset)), env, "bash", "configure")
  status <- withr::with_dir(pkg, suppressWarnings(system2("env", shQuote(args), stdout = out, stderr = err)))
  read <- function(f) if (file.exists(f)) readLines(f, warn = FALSE) else character()
  mv <- file.path(pkg, "src", "Makevars")
  list(
    status = as.integer(status),
    stdout = read(out),
    stderr = paste(read(err), collapse = "\n"),
    makevars = if (file.exists(mv)) readLines(mv, warn = FALSE) else NULL
  )
}

p334c_info <- function(res) {
  paste(c("--- stdout", res$stdout, "--- stderr", res$stderr), collapse = "\n")
}

# configure stopped before writing src/Makevars, with an error that says why.
p334c_expect_refused <- function(res, label) {
  expect_false(identical(res$status, 0L), label = paste(label, "status"))
  expect_null(res$makevars, label = paste(label, "Makevars"))
  expect_match(res$stderr, "src/Makevars", fixed = TRUE, label = label)
  expect_false(any(grepl("Configuration complete", res$stdout, fixed = TRUE)), label = label)
}

test_that("configure still accepts a plain conda prefix (and writes it into Makevars)", {
  p334c_skip()
  root <- withr::local_tempdir("p334c-")
  prefix <- p334c_prefix(file.path(root, "env"))
  res <- p334c_configure(prefix, p334c_toolchain(file.path(root, "cuda"), file.path(root, "rcpp")))
  expect_identical(res$status, 0L, info = p334c_info(res))
  expect_true(any(grepl(paste0("CUDF_INCLUDE=", prefix, "/include"), res$makevars, fixed = TRUE)),
              info = p334c_info(res))
})

test_that("configure stops with a clear error for a libcudf prefix path with a space", {
  p334c_skip()
  root <- withr::local_tempdir("p334c-")
  prefix <- p334c_prefix(file.path(root, "my envs", "env"))
  res <- p334c_configure(prefix, p334c_toolchain(file.path(root, "cuda"), file.path(root, "rcpp")))
  p334c_expect_refused(res, "space")
  expect_match(res$stderr, "space", fixed = TRUE, info = p334c_info(res))
})

test_that("configure stops for a libcudf prefix path with make or shell metacharacters", {
  p334c_skip()
  root <- withr::local_tempdir("p334c-")
  tools <- p334c_toolchain(file.path(root, "cuda"), file.path(root, "rcpp"))
  for (ch in c("$", "#", ":", ",", "'", "\"", "&", "|", ";", "(", "*", "=", "%", "\\")) {
    dir <- file.path(root, paste0("env", ch, "x"))
    ok <- tryCatch(dir.create(dir), warning = function(w) FALSE, error = function(e) FALSE)
    if (!isTRUE(ok)) next
    prefix <- p334c_prefix(file.path(dir, "env"))
    res <- p334c_configure(prefix, tools)
    p334c_expect_refused(res, ch)
  }
})

test_that("a pip-style libcudf prefix with a space in its path is refused too", {
  p334c_skip()
  root <- withr::local_tempdir("p334c-")
  site <- file.path(root, "my venv", "lib", "python3.12", "site-packages")
  prefix <- file.path(site, "libcudf")
  p334c_touch(file.path(prefix, "include", "cudf", "types.hpp"))
  p334c_touch(file.path(prefix, "lib64", "libcudf.so"))
  p334c_touch(file.path(site, "librmm", "lib64", "librmm.so"))
  p334c_touch(file.path(site, "libkvikio", "lib64", "libkvikio.so"))
  p334c_touch(file.path(site, "rapids_logger", "lib64", "librapids_logger.so"))
  tools <- p334c_toolchain(file.path(root, "cuda"), file.path(root, "rcpp"))
  res <- p334c_configure(prefix, tools, conda = "")
  p334c_expect_refused(res, "pip space")
  expect_match(res$stderr, "space", fixed = TRUE, info = p334c_info(res))
})

test_that("a CONDA_PREFIX with a space is refused even when CUDF_HOME is fine (its lib/ goes on the runtime path)", {
  p334c_skip()
  root <- withr::local_tempdir("p334c-")
  prefix <- p334c_prefix(file.path(root, "env"))
  conda <- file.path(root, "conda env")
  dir.create(file.path(conda, "lib"), recursive = TRUE)
  res <- p334c_configure(prefix, p334c_toolchain(file.path(root, "cuda"), file.path(root, "rcpp")), conda = conda)
  p334c_expect_refused(res, "CONDA_PREFIX")
  expect_match(res$stderr, "CONDA_PREFIX", fixed = TRUE, info = p334c_info(res))
})

test_that("a CUDA_HOME with a space is refused, naming CUDA", {
  p334c_skip()
  root <- withr::local_tempdir("p334c-")
  prefix <- p334c_prefix(file.path(root, "env"))
  res <- p334c_configure(prefix, p334c_toolchain(file.path(root, "cuda toolkit"), file.path(root, "rcpp")))
  p334c_expect_refused(res, "CUDA_HOME")
  expect_match(res$stderr, "CUDA", fixed = TRUE, info = p334c_info(res))
})

test_that("an Rcpp include directory with a space is refused, naming Rcpp", {
  p334c_skip()
  root <- withr::local_tempdir("p334c-")
  prefix <- p334c_prefix(file.path(root, "env"))
  res <- p334c_configure(prefix, p334c_toolchain(file.path(root, "cuda"), file.path(root, "R libs", "Rcpp")))
  p334c_expect_refused(res, "Rcpp")
  expect_match(res$stderr, "Rcpp", fixed = TRUE, info = p334c_info(res))
})

test_that("configure accepts a prefix path with non-ASCII letters", {
  p334c_skip()
  skip_if_not(isTRUE(l10n_info()$`UTF-8`), "not a UTF-8 locale")
  root <- withr::local_tempdir("p334c-")
  prefix <- p334c_prefix(file.path(root, "jos\u00e9", "env"))
  res <- p334c_configure(prefix, p334c_toolchain(file.path(root, "cuda"), file.path(root, "rcpp")))
  expect_identical(res$status, 0L, info = p334c_info(res))
  expect_false(is.null(res$makevars))
})
