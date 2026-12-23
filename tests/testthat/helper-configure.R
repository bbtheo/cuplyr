# Fake CUDA toolkits and libcudf prefixes, and inst/binding/configure run against them in a
# scratch copy of the binding: no GPU and no CUDA install needed.

touch_file <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

stub_nvcc <- function(dir, release = "13.0") {
  nvcc <- file.path(dir, "bin", "nvcc")
  touch_file(nvcc)
  writeLines(c("#!/bin/sh", sprintf("echo 'Cuda compilation tools, release %s, V%s.88'", release, release)),
             nvcc)
  Sys.chmod(nvcc, "0755")
}

# A CUDA toolkit at `dir`: `layout` "system" (include/cuda.h) or "conda" (cuda.h
# only under targets/, where configure doesn't look for it in CUDA_HOME).
fake_toolkit <- function(dir, release = "13.0", layout = c("system", "conda")) {
  layout <- match.arg(layout)
  stub_nvcc(dir, release)
  include <- if (layout == "system") "include" else file.path("targets", "x86_64-linux", "include")
  touch_file(file.path(dir, include, "cuda.h"))
  normalizePath(dir)
}

# A libcudf prefix at `dir`: headers of libcudf `version` (NULL: no version
# header) unless `headers` is FALSE, and libcudf.so in `lib` (NULL: none).
fake_cudf <- function(dir, version = "26.10.0", lib = "lib", headers = TRUE) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  if (headers) {
    touch_file(file.path(dir, "include", "cudf", "types.hpp"))
    if (!is.null(version)) {
      v <- strsplit(version, ".", fixed = TRUE)[[1]]
      writeLines(c("#pragma once", sprintf("#define CUDF_VERSION_%s %s", c("MAJOR", "MINOR", "PATCH"), v)),
                 file.path(dir, "include", "cudf", "version_config.hpp"))
    }
  }
  if (!is.null(lib)) touch_file(file.path(dir, lib, "libcudf.so"))
  normalizePath(dir)
}

# pip's layout in a Python packages directory `site`: libcudf/{include,lib64},
# the other RAPIDS wheels, the NVIDIA wheels under nvidia/ and the wheel's
# .dist-info. Returns the libcudf directory.
fake_pip_cudf <- function(site, dist_info = TRUE) {
  prefix <- fake_cudf(file.path(site, "libcudf"), lib = "lib64")
  for (f in c("librmm/lib64/librmm.so", "librmm/include/rmm/device_buffer.hpp",
              "libkvikio/lib64/libkvikio.so", "rapids_logger/lib64/librapids_logger.so",
              "nvidia/libnvcomp/lib64/libnvcomp.so.5", "nvidia/cu13/lib/libnvrtc.so.13",
              "nvidia/cu13/lib/libnvJitLink.so.13",
              if (dist_info) "libcudf_cu13-26.10.0.dist-info/METADATA")) {
    touch_file(file.path(site, f))
  }
  prefix
}

# Characters a path can't have in src/Makevars (a space is the other one).
makevars_metacharacters <- c("$", "#", ":", ",", "'", "\"", "&", "|", ";", "(", "*", "=", "%", "\\")

skip_unless_configure <- function() {
  skip_on_os("windows")
  skip_if_no_source_tree()
  binding <- file.path(cuplyr_source_root(), "inst", "binding")
  skip_if_not(all(file.exists(file.path(binding, c("configure", "src/Makevars.in")))),
              "configure not available")
  skip_if(Sys.which("bash") == "", "bash not available")
}

# Runs the binding's configure in a scratch copy, where its only output
# (src/Makevars) goes, with `env` (NAME=value) and every other variable it reads
# unset. Returns the status, both streams and the lines of Makevars (NULL when
# none was written).
run_binding_configure <- function(env) {
  pkg <- withr::local_tempdir("configure-")
  dir.create(file.path(pkg, "src"))
  binding <- file.path(cuplyr_source_root(), "inst", "binding")
  file.copy(file.path(binding, "configure"), pkg)
  file.copy(file.path(binding, "src", "Makevars.in"), file.path(pkg, "src"))
  out <- file.path(pkg, "stdout")
  err <- file.path(pkg, "stderr")
  unset <- c("CUPLYR_WHEEL_PREFIX", "CUDF_HOME", "CUDA_HOME", "CONDA_PREFIX", "CUPLYR_FORCE_CUDA_STUBS",
             "CUPLYR_ALLOW_CUDA_STUBS", "CUPLYR_WERROR_DEPRECATED", "RCPP_INCLUDE", "CUPLYR_CUDA_MIN_VERSION")
  args <- c(rbind("-u", unset), env, "bash", "configure")
  status <- withr::with_dir(pkg, suppressWarnings(system2("env", shQuote(args), stdout = out, stderr = err)))
  makevars <- file.path(pkg, "src", "Makevars")
  stdout <- readLines(out, warn = FALSE)
  stderr <- readLines(err, warn = FALSE)
  list(
    status = as.integer(status),
    stdout = stdout,
    stderr = paste(stderr, collapse = "\n"),
    output = paste(c("--- stdout", stdout, "--- stderr", stderr), collapse = "\n"),
    makevars = if (file.exists(makevars)) readLines(makevars, warn = FALSE)
  )
}

cfg_file <- function(...) file.path(cuplyr_source_root(), "inst", "binding", ...)

cfg_skip <- function() {
  skip_on_os("windows")
  skip_if_no_source_tree()
  skip_if(Sys.which("bash") == "", "bash not available")
}

cfg_touch <- function(root, ...) {
  for (path in file.path(root, c(...))) {
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    file.create(path)
  }
}

cfg_script <- function(path, lines) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  writeLines(c("#!/usr/bin/env bash", lines), path)
  Sys.chmod(path, "0755")
}

# <root>/bin/nvcc, printing `says`.
cfg_nvcc <- function(root, says = "Cuda compilation tools, release 13.4, V13.4.0") {
  cfg_script(file.path(root, "bin", "nvcc"), sprintf("echo '%s'", says))
}

# The cudf (of c(major, minor, patch)) and rmm headers under <prefix>/include.
cfg_rapids_headers <- function(prefix, version = c(26, 10, 2)) {
  cfg_touch(prefix, "include/cudf/types.hpp", "include/rmm/rmm.hpp")
  writeLines(
    c("#pragma once",
      sprintf("#define CUDF_VERSION_%s %02d", c("MAJOR", "MINOR", "PATCH"), as.integer(version))),
    file.path(prefix, "include", "cudf", "version_config.hpp")
  )
}

# A conda/pixi environment: CUDA's headers under targets/, nvcc and all
# libraries at the top. `stub`, `nvcc`: with CUDA's libcuda stub, with nvcc.
cfg_conda_prefix <- function(root, version = c(26, 10, 2), stub = TRUE, nvcc = TRUE) {
  cfg_touch(root, "targets/x86_64-linux/include/cuda.h", "lib/libcudart.so",
            "lib/libcudf.so", "lib/librmm.so", "lib/libkvikio.so", "lib/librapids_logger.so")
  if (stub) cfg_touch(root, "targets/x86_64-linux/lib/stubs/libcuda.so")
  if (nvcc) cfg_nvcc(root)
  cfg_rapids_headers(root, version)
  root
}

# A pip-style prefix, <root>/site-packages/libcudf; the libraries libcudf needs
# are in sibling packages; `librmm` is librmm.so's directory in its package.
cfg_pip_prefix <- function(root, version = c(26, 10, 2), librmm = "lib64") {
  site <- file.path(root, "lib", "python3.12", "site-packages")
  cfg_rapids_headers(file.path(site, "libcudf"), version)
  cfg_touch(site, "libcudf/lib64/libcudf.so", file.path("librmm", librmm, "librmm.so"),
            "libkvikio/lib64/libkvikio.so", "rapids_logger/lib64/librapids_logger.so")
  file.path(site, "libcudf")
}

# What fetch-wheels --build lays out, without the files `omit`.
cfg_wheel_prefix <- function(root, version = c(26, 10, 2), omit = character()) {
  cfg_rapids_headers(root, version)
  cfg_touch(root, "include/rapids/cuda/stream_ref", "include/cuda_runtime_api.h",
            "lib/libcudf.so", "lib/librmm.so", "lib/libcudart.so.13")
  unlink(file.path(root, omit))
  root
}

# A system toolkit, everything under one CUDA_HOME, or part of one. `nvcc`: what
# nvcc prints, NULL for a toolkit without it.
cfg_cuda <- function(root, header = TRUE, nvcc = "Cuda compilation tools, release 13.4, V13.4.0",
                     cudart = TRUE, stub = TRUE) {
  dir.create(root, recursive = TRUE, showWarnings = FALSE)
  if (header) cfg_touch(root, "include/cuda.h")
  if (!is.null(nvcc)) cfg_nvcc(root, nvcc)
  if (cudart) cfg_touch(root, "lib64/libcudart.so")
  if (stub) cfg_touch(root, "lib64/stubs/libcuda.so")
  root
}

# Runs configure in `pkg` (default: a new scratch directory), with only the
# variables `env` set of those configure reads, and CUDA's stub allowed unless
# `stubs` is FALSE. `edit` changes the lines of Makevars.in; `seed` is the
# Makevars an earlier run left. Returns the exit status, what it printed, the
# lines of the generated Makevars (NULL: none) and its variables.
cfg_run <- function(env, pkg = NULL, edit = identity, seed = NULL, stubs = TRUE) {
  if (is.null(pkg)) pkg <- withr::local_tempdir("cfg-", .local_envir = parent.frame())
  dir.create(file.path(pkg, "src"), recursive = TRUE, showWarnings = FALSE)
  file.copy(cfg_file("configure"), pkg)
  template <- readLines(cfg_file("src", "Makevars.in"), warn = FALSE)
  writeLines(edit(template), file.path(pkg, "src", "Makevars.in"))
  makevars_file <- file.path(pkg, "src", "Makevars")
  if (!is.null(seed)) writeLines(seed, makevars_file)

  if (stubs) env <- c(env, CUPLYR_ALLOW_CUDA_STUBS = "1")
  unset <- c("CUPLYR_WHEEL_PREFIX", "CUDF_HOME", "CUDA_HOME", "CONDA_PREFIX", "RCPP_INCLUDE",
             "CUPLYR_FORCE_CUDA_STUBS", "CUPLYR_ALLOW_CUDA_STUBS", "CUPLYR_WERROR_DEPRECATED",
             "CUPLYR_CUDA_MIN_VERSION")
  args <- c(rbind("-u", unset), paste0(names(env), "=", env), "bash", "configure")
  stderr_file <- withr::local_tempfile()
  stdout <- withr::with_dir(pkg, suppressWarnings(
    system2("env", shQuote(args), stdout = TRUE, stderr = stderr_file)
  ))
  stderr <- readLines(stderr_file, warn = FALSE)

  makevars <- if (file.exists(makevars_file)) readLines(makevars_file, warn = FALSE)
  assigned <- grep("^[A-Za-z_][A-Za-z0-9_]*=", makevars, value = TRUE)
  list(
    status = attr(stdout, "status") %||% 0L,
    stdout = as.character(stdout),
    stderr = stderr,
    output = paste(c("--- stdout", stdout, "--- stderr", stderr), collapse = "\n"),
    makevars = makevars,
    vars = stats::setNames(sub("^[^=]*=", "", assigned), sub("=.*", "", assigned)),
    template = template
  )
}

# Makevars variables with their $(NAME) references filled in.
cfg_expand <- function(vars) {
  for (pass in 1:5) {
    for (name in names(vars)) {
      vars <- gsub(paste0("$(", name, ")"), vars[[name]], vars, fixed = TRUE)
    }
  }
  vars
}

# Every directory an (expanded) link line searches (-L) or records (-rpath).
cfg_link_dirs <- function(pkg_libs) {
  tokens <- strsplit(trimws(pkg_libs), "\\s+")[[1]]
  rpaths <- sub("^.*-rpath[,=]", "", grep("-rpath", tokens, value = TRUE))
  rpaths <- unlist(strsplit(rpaths, "[:,]"))
  list(L = sub("^-L", "", grep("^-L.", tokens, value = TRUE)), rpath = rpaths[nzchar(rpaths)])
}

cfg_same_dir <- function(a, b) {
  identical(normalizePath(a, mustWork = FALSE), normalizePath(b, mustWork = FALSE))
}
