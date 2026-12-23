# The binding's configure (prefix mode, the default path) writes the paths
# it finds into src/Makevars as they are. A path with a space or a make or shell
# metacharacter there breaks the build in ways that are hard to read, so
# configure stops first with a clear error naming where the path came from.
# Paths with non-ASCII letters work and keep working.
#
# Fake prefixes and a fake CUDA toolkit in temporary directories; configure runs
# from a scratch copy (run_binding_configure(), helper-cleanup-t1.R). Nothing is compiled,
# built or installed, and no GPU is needed.

# A conda-style prefix at `prefix`: libcudf 26.10's headers, RMM's, and the four
# libraries in lib/.
p334c_prefix <- function(prefix) {
  fake_cudf(prefix, version = "26.10.2")
  touch_file(file.path(prefix, "include", "rmm", "rmm.hpp"))
  for (l in c("librmm.so", "libkvikio.so", "librapids_logger.so")) {
    touch_file(file.path(prefix, "lib", l))
  }
  prefix
}

# Runs configure against `prefix` (CUDF_HOME, and CONDA_PREFIX unless `conda` is
# given), with a CUDA toolkit (headers, nvcc, the runtime and a stub driver) at
# `cuda` and Rcpp's header at `rcpp`, both under `root`.
p334c_configure <- function(root, prefix, conda = prefix, cuda = "cuda", rcpp = "rcpp") {
  cuda <- file.path(root, cuda)
  fake_toolkit(cuda, release = "13.4")
  touch_file(file.path(cuda, "lib64", "libcudart.so"))
  touch_file(file.path(cuda, "lib64", "stubs", "libcuda.so"))
  rcpp <- file.path(root, rcpp)
  touch_file(file.path(rcpp, "Rcpp.h"))
  run_binding_configure(c(
    paste0("CONDA_PREFIX=", conda), paste0("CUDF_HOME=", prefix), paste0("CUDA_HOME=", cuda),
    "CUPLYR_ALLOW_CUDA_STUBS=1", paste0("RCPP_INCLUDE=", rcpp)
  ))
}

# configure stopped before writing src/Makevars, with an error that says why.
p334c_expect_refused <- function(res, label) {
  expect_false(identical(res$status, 0L), label = paste(label, "status"))
  expect_null(res$makevars, label = paste(label, "Makevars"))
  expect_match(res$stderr, "src/Makevars", fixed = TRUE, label = label)
  expect_false(any(grepl("Configuration complete", res$stdout, fixed = TRUE)), label = label)
}

test_that("configure still accepts a plain conda prefix (and writes it into Makevars)", {
  skip_unless_configure()
  root <- withr::local_tempdir("p334c-")
  prefix <- p334c_prefix(file.path(root, "env"))
  res <- p334c_configure(root, prefix)
  expect_identical(res$status, 0L, info = res$output)
  expect_true(any(grepl(paste0("CUDF_INCLUDE=", prefix, "/include"), res$makevars, fixed = TRUE)),
              info = res$output)
})

test_that("configure stops with a clear error for a libcudf prefix path with a space", {
  skip_unless_configure()
  root <- withr::local_tempdir("p334c-")
  res <- p334c_configure(root, p334c_prefix(file.path(root, "my envs", "env")))
  p334c_expect_refused(res, "space")
  expect_match(res$stderr, "space", fixed = TRUE, info = res$output)
})

test_that("configure stops for a libcudf prefix path with make or shell metacharacters", {
  skip_unless_configure()
  root <- withr::local_tempdir("p334c-")
  for (ch in makevars_metacharacters) {
    dir <- file.path(root, paste0("env", ch, "x"))
    ok <- tryCatch(dir.create(dir), warning = function(w) FALSE, error = function(e) FALSE)
    if (!isTRUE(ok)) next
    p334c_expect_refused(p334c_configure(root, p334c_prefix(file.path(dir, "env"))), ch)
  }
})

test_that("a pip-style libcudf prefix with a space in its path is refused too", {
  skip_unless_configure()
  root <- withr::local_tempdir("p334c-")
  prefix <- fake_pip_cudf(file.path(root, "my venv", "lib", "python3.12", "site-packages"), dist_info = FALSE)
  res <- p334c_configure(root, prefix, conda = "")
  p334c_expect_refused(res, "pip space")
  expect_match(res$stderr, "space", fixed = TRUE, info = res$output)
})

test_that("a CONDA_PREFIX with a space is refused even when CUDF_HOME is fine (its lib/ goes on the runtime path)", {
  skip_unless_configure()
  root <- withr::local_tempdir("p334c-")
  conda <- file.path(root, "conda env")
  dir.create(file.path(conda, "lib"), recursive = TRUE)
  res <- p334c_configure(root, p334c_prefix(file.path(root, "env")), conda = conda)
  p334c_expect_refused(res, "CONDA_PREFIX")
  expect_match(res$stderr, "CONDA_PREFIX", fixed = TRUE, info = res$output)
})

test_that("a CUDA_HOME with a space is refused, naming CUDA", {
  skip_unless_configure()
  root <- withr::local_tempdir("p334c-")
  res <- p334c_configure(root, p334c_prefix(file.path(root, "env")), cuda = "cuda toolkit")
  p334c_expect_refused(res, "CUDA_HOME")
  expect_match(res$stderr, "CUDA", fixed = TRUE, info = res$output)
})

test_that("an Rcpp include directory with a space is refused, naming Rcpp", {
  skip_unless_configure()
  root <- withr::local_tempdir("p334c-")
  res <- p334c_configure(root, p334c_prefix(file.path(root, "env")), rcpp = "R libs/Rcpp")
  p334c_expect_refused(res, "Rcpp")
  expect_match(res$stderr, "Rcpp", fixed = TRUE, info = res$output)
})

test_that("configure accepts a prefix path with non-ASCII letters", {
  skip_unless_configure()
  skip_if_not(isTRUE(l10n_info()$`UTF-8`), "not a UTF-8 locale")
  root <- withr::local_tempdir("p334c-")
  res <- p334c_configure(root, p334c_prefix(file.path(root, "jos\u00e9", "env")))
  expect_identical(res$status, 0L, info = res$output)
  expect_false(is.null(res$makevars))
})
