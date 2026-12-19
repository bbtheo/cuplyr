# #334: the source build's preflight (cuplyr_source_preflight(), the first step
# of cuplyr_install(source = TRUE)) refuses a libcudf installed with pip, whose
# NVIDIA libraries (libnvcomp, libnvrtc, libnvJitLink) live in other wheels on
# no library search path, so the built binding could not load; the message
# names the way out (the downloaded runtime, cuplyr_install(), or a conda
# prefix). It also refuses a prefix path that the build's configure cannot
# write into src/Makevars.
#
# Only the preflight runs: it only reads. Fake prefixes in temporary
# directories; nothing is compiled, built, installed or downloaded, and no GPU
# is needed.

# The preflight's surroundings: Linux, binding sources whose hash matches, no
# CUDA_HOME, no CONDA_PREFIX and no system CUDA toolkit.
p334p_local <- function(env = parent.frame()) {
  skip_if(!nzchar(Sys.which("make")), "make not available")
  src <- withr::local_tempdir("p334p-src-", .local_envir = env)
  nowhere <- file.path(withr::local_tempdir("p334p-sys-", .local_envir = env), c("usr-local-cuda", "opt-cuda"))
  withr::local_envvar(CUDA_HOME = NA, CONDA_PREFIX = NA, CUDF_HOME = NA, .local_envir = env)
  testthat::local_mocked_bindings(
    cuplyr_configure_cuda_dirs = function() nowhere,
    cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35"),
    cuplyr_source_hash = function() "p334hash",
    cuplyr_binding_tree_hash = function(...) "p334hash",
    cuplyr_download_file = function(...) stop("the preflight must not download anything"),
    .env = env
  )
  src
}

p334p_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

# libcudf 26.10's headers under `dir`.
p334p_headers <- function(dir) {
  p334p_touch(file.path(dir, "include", "cudf", "types.hpp"))
  writeLines(c("#pragma once", "#define CUDF_VERSION_MAJOR 26", "#define CUDF_VERSION_MINOR 10",
               "#define CUDF_VERSION_PATCH 0"),
             file.path(dir, "include", "cudf", "version_config.hpp"))
}

# The CUDA compiler and headers, laid out as the conda packages put them.
p334p_toolkit <- function(dir) {
  dir.create(file.path(dir, "bin"), recursive = TRUE, showWarnings = FALSE)
  writeLines(c("#!/bin/sh", "echo 'Cuda compilation tools, release 13.0, V13.0.88'"), file.path(dir, "bin", "nvcc"))
  Sys.chmod(file.path(dir, "bin", "nvcc"), "0755")
  p334p_touch(file.path(dir, "targets", "x86_64-linux", "include", "cuda.h"))
  invisible(dir)
}

# A conda-style prefix at `dir`: libcudf's headers and library, and a toolkit.
p334p_conda <- function(dir) {
  p334p_headers(dir)
  p334p_touch(file.path(dir, "lib", "libcudf.so"))
  p334p_toolkit(dir)
  dir
}

# A complete system toolkit (bin/nvcc and include/cuda.h) at `dir`.
p334p_system_toolkit <- function(dir) {
  dir.create(file.path(dir, "bin"), recursive = TRUE, showWarnings = FALSE)
  writeLines(c("#!/bin/sh", "echo 'Cuda compilation tools, release 13.0, V13.0.88'"), file.path(dir, "bin", "nvcc"))
  Sys.chmod(file.path(dir, "bin", "nvcc"), "0755")
  p334p_touch(file.path(dir, "include", "cuda.h"))
  normalizePath(dir)
}

# The libcudf wheel and its neighbours in a Python packages directory `site`
# (pip's layout: libcudf/{include,lib64}, librmm, the NVIDIA wheels under
# nvidia/, and the wheel's .dist-info). Returns the libcudf directory.
p334p_pip <- function(site, dist_info = TRUE) {
  prefix <- file.path(site, "libcudf")
  p334p_headers(prefix)
  p334p_touch(file.path(prefix, "lib64", "libcudf.so"))
  p334p_touch(file.path(site, "librmm", "lib64", "librmm.so"))
  p334p_touch(file.path(site, "librmm", "include", "rmm", "device_buffer.hpp"))
  p334p_touch(file.path(site, "libkvikio", "lib64", "libkvikio.so"))
  p334p_touch(file.path(site, "rapids_logger", "lib64", "librapids_logger.so"))
  p334p_touch(file.path(site, "nvidia", "libnvcomp", "lib64", "libnvcomp.so.5"))
  p334p_touch(file.path(site, "nvidia", "cu13", "lib", "libnvrtc.so.13"))
  p334p_touch(file.path(site, "nvidia", "cu13", "lib", "libnvJitLink.so.13"))
  if (dist_info) {
    p334p_touch(file.path(site, "libcudf_cu13-26.10.0.dist-info", "METADATA"))
  }
  prefix
}

p334p_error <- function(prefix, src) {
  err <- tryCatch(cuplyr_source_preflight(prefix, src), error = function(e) e)
  expect_s3_class(err, "cuplyr_install_error")
  if (inherits(err, "error")) conditionMessage(err) else ""
}

# The message refuses a pip-installed libcudf and names both ways out.
p334p_expect_pip_refusal <- function(msg, paths, label) {
  expect_match(msg, "pip", fixed = TRUE, label = label)
  expect_match(msg, "cuplyr_install()", fixed = TRUE, label = label)
  expect_match(msg, "conda", fixed = TRUE, label = label)
  expect_true(any(vapply(paths, function(p) grepl(p, msg, fixed = TRUE), logical(1))),
              label = paste(label, "names the prefix"))
}

# --- a pip-installed libcudf -----------------------------------------------------------

test_that("the preflight refuses a libcudf installed with pip and names cuplyr_install() and a conda prefix", {
  src <- p334p_local()
  root <- withr::local_tempdir("p334p-")
  for (site in c(file.path(root, "venv", "lib", "python3.12", "site-packages"),
                 file.path(root, "debian", "lib", "python3", "dist-packages"))) {
    prefix <- p334p_pip(site)
    msg <- p334p_error(prefix, src)
    p334p_expect_pip_refusal(msg, c(prefix, normalizePath(prefix)), basename(site))
  }
})

test_that("a pip prefix is refused whatever the toolkit, before the toolkit check", {
  src <- p334p_local()
  root <- withr::local_tempdir("p334p-")
  prefix <- p334p_pip(file.path(root, "venv", "lib", "python3.12", "site-packages"))

  # no toolkit anywhere: the pip refusal, not the toolkit message
  msg <- p334p_error(prefix, src)
  p334p_expect_pip_refusal(msg, c(prefix, normalizePath(prefix)), "no toolkit")
  expect_no_match(msg, "cuda-nvcc", fixed = TRUE)

  # a complete toolkit in CUDA_HOME, which the build would use: still refused
  withr::local_envvar(CUDA_HOME = p334p_system_toolkit(file.path(root, "cuda")))
  msg <- p334p_error(prefix, src)
  p334p_expect_pip_refusal(msg, c(prefix, normalizePath(prefix)), "CUDA_HOME toolkit")

  # and with the toolkit inside the prefix itself (bin/nvcc and cuda.h)
  withr::local_envvar(CUDA_HOME = NA)
  p334p_toolkit(prefix)
  msg <- p334p_error(prefix, src)
  p334p_expect_pip_refusal(msg, c(prefix, normalizePath(prefix)), "prefix toolkit")
})

test_that("a pip install with --target (a libcudf .dist-info beside it) and a symlink to a pip prefix are refused", {
  src <- p334p_local()
  root <- withr::local_tempdir("p334p-")

  # pip install --target /some/dir: no site-packages in the path, the wheel's
  # .dist-info next to the libcudf directory
  prefix <- p334p_pip(file.path(root, "pylibs"))
  msg <- p334p_error(prefix, src)
  p334p_expect_pip_refusal(msg, c(prefix, normalizePath(prefix)), "--target")

  # a symlink to a pip prefix, with a harmless name
  pip <- p334p_pip(file.path(root, "venv", "lib", "python3.12", "site-packages"))
  link <- file.path(root, "rapids")
  skip_if_not(file.symlink(pip, link), "cannot create a symlink")
  msg <- p334p_error(link, src)
  p334p_expect_pip_refusal(msg, c(link, pip, normalizePath(pip)), "symlink")
})

test_that("a virtual environment's root with a pip libcudf below it gets the pip refusal", {
  src <- p334p_local()
  root <- withr::local_tempdir("p334p-")
  venv <- file.path(root, "venv")
  p334p_pip(file.path(venv, "lib", "python3.12", "site-packages"))

  msg <- p334p_error(venv, src)
  expect_match(msg, "pip", fixed = TRUE)
  expect_match(msg, "cuplyr_install()", fixed = TRUE)
  expect_match(msg, "conda", fixed = TRUE)
})

test_that("conda prefixes are still accepted, also one named libcudf or holding Python packages", {
  src <- p334p_local()
  root <- withr::local_tempdir("p334p-")

  # an ordinary conda environment
  prefix <- normalizePath(p334p_conda(file.path(root, "envs", "rapids")))
  expect_identical(cuplyr_source_preflight(prefix, src), prefix)

  # a prefix that happens to be called libcudf, outside any Python packages directory
  prefix <- normalizePath(p334p_conda(file.path(root, "opt", "libcudf")))
  expect_identical(cuplyr_source_preflight(prefix, src), prefix)

  # a conda environment with its own headers and library, and Python packages
  # (even a pip libcudf) under lib/python3.12/site-packages: the prefix's own
  # libcudf is what the build uses
  prefix <- p334p_conda(file.path(root, "envs", "mixed"))
  p334p_pip(file.path(prefix, "lib", "python3.12", "site-packages"))
  prefix <- normalizePath(prefix)
  expect_identical(cuplyr_source_preflight(prefix, src), prefix)
})

test_that("a prefix with no libcudf headers and no pip libcudf below it keeps the old message", {
  src <- p334p_local()
  bare <- withr::local_tempdir("p334p-bare-")
  msg <- p334p_error(bare, src)
  expect_match(msg, "cudf/types.hpp", fixed = TRUE)
  expect_no_match(msg, "pip", fixed = TRUE)
})

# --- prefix paths the build cannot write into src/Makevars ------------------------------

test_that("the preflight refuses a prefix path with a space, naming it", {
  src <- p334p_local()
  root <- withr::local_tempdir("p334p-")
  prefix <- normalizePath(p334p_conda(file.path(root, "my envs", "rapids")))
  msg <- p334p_error(prefix, src)
  expect_match(msg, "space", fixed = TRUE)
  expect_match(msg, prefix, fixed = TRUE)
})

test_that("the preflight refuses a prefix path with make or shell metacharacters", {
  src <- p334p_local()
  root <- withr::local_tempdir("p334p-")
  for (ch in c("$", "#", ":", ",", "'", "\"", "&", "|", ";", "(", "*", "=", "%", "\\")) {
    dir <- file.path(root, paste0("env", ch, "x"))
    ok <- tryCatch(dir.create(dir), warning = function(w) FALSE, error = function(e) FALSE)
    if (!isTRUE(ok)) next
    prefix <- p334p_conda(file.path(dir, "rapids"))
    msg <- p334p_error(prefix, src)
    expect_match(msg, "character", ignore.case = TRUE, label = ch)
  }
})

test_that("the preflight accepts a prefix path with non-ASCII letters", {
  skip_if_not(isTRUE(l10n_info()$`UTF-8`), "not a UTF-8 locale")
  src <- p334p_local()
  root <- withr::local_tempdir("p334p-")
  prefix <- normalizePath(p334p_conda(file.path(root, "jos\u00e9", "rapids")))
  expect_identical(cuplyr_source_preflight(prefix, src), prefix)
})

test_that("the preflight accepts the characters configure allows", {
  src <- p334p_local()
  root <- withr::local_tempdir("p334p-")
  prefix <- normalizePath(p334p_conda(file.path(root, "a.b_c+d@e~f-g", "rapids")))
  expect_identical(cuplyr_source_preflight(prefix, src), prefix)
})
