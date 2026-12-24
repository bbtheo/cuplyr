# #334: check_deps(source = TRUE) reports the CUDA toolkit and the libcudf that
# a source build would use.
#
# cuplyr_install(source = TRUE) builds against `prefix`, CONDA_PREFIX by
# default, and runs configure with CONDA_PREFIX and CUDF_HOME both set to it:
# the user's CUDF_HOME and a libcudf loaded from elsewhere play no part, and a
# pip-installed libcudf is refused. The toolkit is configure's choice: with
# CUDA_HOME set it is CUDA_HOME when that is a directory, else the first
# system toolkit directory with include/cuda.h, whatever the prefix.
#
# The binding state, the driver query and the system toolkit directories are
# mocked; prefixes and toolkits are fake directories in temporary directories.
# Nothing is loaded, built, installed or downloaded, and no GPU is needed.

# A binding state as cuplyr_backend_state() returns it.
p334d_state <- function(loaded, source = NA_character_, path = NA_character_,
                        problem = NA_character_, class = NA_character_) {
  force(loaded); force(source); force(path); force(problem); force(class)
  function(load = FALSE) {
    list(loaded = loaded, source = source, path = path, problem = problem, class = class)
  }
}

p334d_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

p334d_nvcc <- function(dir, release) {
  dir.create(file.path(dir, "bin"), recursive = TRUE, showWarnings = FALSE)
  writeLines(c("#!/bin/sh", sprintf("echo 'Cuda compilation tools, release %s, V%s.88'", release, release)),
             file.path(dir, "bin", "nvcc"))
  Sys.chmod(file.path(dir, "bin", "nvcc"), "0755")
}

# A CUDA toolkit at `dir`: `layout` "system" (bin/nvcc, include/cuda.h) or
# "conda" (bin/nvcc, targets/x86_64-linux/include/cuda.h, no include/cuda.h).
p334d_toolkit <- function(dir, release = "13.0", layout = c("system", "conda")) {
  layout <- match.arg(layout)
  p334d_nvcc(dir, release)
  if (layout == "system") {
    p334d_touch(file.path(dir, "include", "cuda.h"))
  } else {
    p334d_touch(file.path(dir, "targets", "x86_64-linux", "include", "cuda.h"))
  }
  normalizePath(dir)
}

# A RAPIDS prefix at `dir` with libcudf `version`'s headers (unless `headers`
# is FALSE) and libcudf.so in `lib` ("lib", "lib64" or "none").
p334d_cudf <- function(dir, version = "26.10", lib = "lib", headers = TRUE) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  if (headers) {
    p334d_touch(file.path(dir, "include", "cudf", "types.hpp"))
    v <- strsplit(version, ".", fixed = TRUE)[[1]]
    writeLines(c("#pragma once", paste("#define CUDF_VERSION_MAJOR", v[[1]]),
                 paste("#define CUDF_VERSION_MINOR", v[[2]]), "#define CUDF_VERSION_PATCH 0"),
               file.path(dir, "include", "cudf", "version_config.hpp"))
  }
  if (lib != "none") p334d_touch(file.path(dir, lib, "libcudf.so"))
  normalizePath(dir)
}

# A pip-installed libcudf in a virtual environment under `root`; returns the
# libcudf directory.
p334d_pip <- function(root) {
  site <- file.path(root, "venv", "lib", "python3.12", "site-packages")
  prefix <- p334d_cudf(file.path(site, "libcudf"), lib = "lib64")
  p334d_touch(file.path(site, "librmm", "lib64", "librmm.so"))
  p334d_touch(file.path(site, "nvidia", "libnvcomp", "lib64", "libnvcomp.so.5"))
  p334d_touch(file.path(site, "nvidia", "cu13", "lib", "libnvrtc.so.13"))
  p334d_touch(file.path(site, "libcudf_cu13-26.10.0.dist-info", "METADATA"))
  prefix
}

# No binding installed, a working driver, no CUDA_HOME, CONDA_PREFIX or
# CUDF_HOME, no pixi environment, no libcudf loaded, and system toolkit
# directories that hold nothing.
p334d_local_env <- function(env = parent.frame()) {
  base <- withr::local_tempdir("p334d-", .local_envir = env)
  empty <- file.path(base, "empty")
  dir.create(empty)
  sys <- file.path(base, "sys", c("usr-local-cuda", "opt-cuda"))
  withr::local_envvar(
    CUDA_HOME = NA, CUDF_HOME = NA, CONDA_PREFIX = NA,
    PIXI_PROJECT_ROOT = NA, PIXI_ENVIRONMENT_NAME = NA,
    CUPLYR_CACHE_DIR = file.path(base, "cache"), CUPLYR_BACKEND_MIRROR = "",
    .local_envir = env
  )
  withr::local_dir(empty, .local_envir = env)
  testthat::local_mocked_bindings(
    run_nvidia_smi = function(args = character()) "580.65.06",
    loaded_libcudf_path = function(...) NA_character_,
    cuplyr_configure_cuda_dirs = function() sys,
    cuplyr_backend_state = p334d_state(loaded = FALSE, problem = "cuplyr's GPU runtime is not installed.",
                                       class = "cuplyr_error_backend_not_installed"),
    .env = env
  )
  invisible(list(base = base, empty = empty, sys = sys))
}

p334d_run <- function(...) {
  res <- NULL
  out <- utils::capture.output(res <- check_deps(...))
  list(res = res, out = paste(out, collapse = "\n"))
}

# --- the toolkit with CUDA_HOME set and no CONDA_PREFIX ----------------------------------

test_that("check_deps(source = TRUE) with CUDA_HOME and no CONDA_PREFIX fails a toolkit configure refuses", {
  e <- p334d_local_env()
  # a conda-layout toolkit: nvcc, but cuda.h under targets/ where configure
  # does not look for it in CUDA_HOME
  home <- p334d_toolkit(file.path(e$base, "conda-cuda"), layout = "conda")
  withr::local_envvar(CUDA_HOME = home)

  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
  expect_match(res$checks$cuda$message, home, fixed = TRUE)
  expect_match(res$checks$cuda$message, "cuda.h", fixed = TRUE)
  expect_match(res$checks$cuda$message, "CUDA_HOME", fixed = TRUE)
  expect_false(res$ok)
})

test_that("check_deps(source = TRUE) with a complete CUDA_HOME and no CONDA_PREFIX reports that toolkit", {
  e <- p334d_local_env()
  home <- p334d_toolkit(file.path(e$base, "cuda"), release = "12.8")
  withr::local_envvar(CUDA_HOME = home)

  res <- p334d_run(source = TRUE)$res
  expect_true(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
  expect_identical(res$checks$cuda$value, "12.8")
  expect_match(res$checks$cuda$message, home, fixed = TRUE)
})

test_that("check_deps(source = TRUE) with a CUDA_HOME that does not exist reports the system toolkit configure falls back to", {
  e <- p334d_local_env()
  gone <- file.path(e$base, "no-such-cuda")
  withr::local_envvar(CUDA_HOME = gone)

  # the second system directory holds a toolkit: configure uses it
  p334d_toolkit(e$sys[[2]], release = "12.6")
  res <- p334d_run(source = TRUE)$res
  expect_true(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
  expect_identical(res$checks$cuda$value, "12.6")
  # check_deps() reports the directory exactly as configure's mocked list handed
  # it over; p334d_toolkit()'s return value is normalized (/var -> /private/var on macOS)
  expect_match(res$checks$cuda$message, e$sys[[2]], fixed = TRUE)

  # with no system toolkit the build has none: the check fails and names CUDA_HOME
  unlink(e$sys[[2]], recursive = TRUE)
  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
  expect_match(res$checks$cuda$message, gone, fixed = TRUE)
})

test_that("check_deps(source = TRUE) with CONDA_PREFIX and a stale CUDA_HOME says to unset it", {
  e <- p334d_local_env()
  conda <- p334d_toolkit(file.path(e$base, "env"), layout = "conda")
  bare <- file.path(e$base, "bare-cuda")
  dir.create(bare)
  withr::local_envvar(CONDA_PREFIX = conda, CUDA_HOME = bare)

  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
  expect_match(res$checks$cuda$message, bare, fixed = TRUE)
  expect_match(res$checks$cuda$message, "unset", ignore.case = TRUE)
})

# --- libcudf: the build's prefix ---------------------------------------------------------

test_that("check_deps(source = TRUE) reports CONDA_PREFIX's libcudf, not CUDF_HOME's, as the build does", {
  e <- p334d_local_env()
  conda <- p334d_cudf(file.path(e$base, "env"))
  other <- p334d_cudf(file.path(e$base, "other"))
  withr::local_envvar(CONDA_PREFIX = conda, CUDF_HOME = other)

  res <- p334d_run(source = TRUE)$res
  expect_true(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_identical(normalizePath(res$checks$cudf$value), conda)
  expect_match(res$checks$cudf$message, conda, fixed = TRUE)
  # the CUDF_HOME the build does not use is pointed out
  expect_match(res$checks$cudf$message, "CUDF_HOME", fixed = TRUE)
})

test_that("check_deps(source = TRUE) reports CONDA_PREFIX's libcudf, not a loaded one from elsewhere", {
  e <- p334d_local_env()
  conda <- p334d_cudf(file.path(e$base, "env"))
  loaded_env <- p334d_cudf(file.path(e$base, "loaded-env"))
  local_mocked_bindings(loaded_libcudf_path = function(...) file.path(loaded_env, "lib", "libcudf.so"))
  withr::local_envvar(CONDA_PREFIX = conda)

  res <- p334d_run(source = TRUE)$res
  expect_true(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_identical(normalizePath(res$checks$cudf$value), conda)
})

test_that("check_deps(source = TRUE) fails when CONDA_PREFIX has no libcudf headers, even with a CUDF_HOME that has", {
  e <- p334d_local_env()
  conda <- p334d_cudf(file.path(e$base, "env"), headers = FALSE)
  other <- p334d_cudf(file.path(e$base, "other"))
  withr::local_envvar(CONDA_PREFIX = conda, CUDF_HOME = other)

  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_match(res$checks$cudf$message, conda, fixed = TRUE)
  expect_false(res$ok)
})

test_that("check_deps(source = TRUE) needs libcudf.so in CONDA_PREFIX's lib64 or lib", {
  e <- p334d_local_env()

  conda <- p334d_cudf(file.path(e$base, "env-nolib"), lib = "none")
  withr::local_envvar(CONDA_PREFIX = conda)
  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_match(res$checks$cudf$message, "libcudf.so", fixed = TRUE)

  conda <- p334d_cudf(file.path(e$base, "env-lib64"), lib = "lib64")
  withr::local_envvar(CONDA_PREFIX = conda)
  res <- p334d_run(source = TRUE)$res
  expect_true(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_identical(normalizePath(res$checks$cudf$value), conda)
})

test_that("check_deps(source = TRUE) fails a CONDA_PREFIX libcudf older than 26.02", {
  e <- p334d_local_env()
  conda <- p334d_cudf(file.path(e$base, "env-old"), version = "25.12")
  withr::local_envvar(CONDA_PREFIX = conda)
  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_match(res$checks$cudf$message, "26.02", fixed = TRUE)
})

test_that("check_deps(source = TRUE) refuses a pip-installed libcudf as the source build does", {
  e <- p334d_local_env()
  pip <- p334d_pip(e$base)

  # as the build's prefix
  withr::local_envvar(CONDA_PREFIX = pip)
  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_match(res$checks$cudf$message, "pip", fixed = TRUE)
  expect_match(res$checks$cudf$message, "cuplyr_install()", fixed = TRUE)

  # found through CUDF_HOME with no CONDA_PREFIX
  withr::local_envvar(CONDA_PREFIX = NA, CUDF_HOME = pip)
  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_match(res$checks$cudf$message, "pip", fixed = TRUE)
  expect_match(res$checks$cudf$message, "cuplyr_install()", fixed = TRUE)
})

test_that("without source = TRUE a loaded binding's libcudf is still what is reported", {
  e <- p334d_local_env()
  conda <- p334d_cudf(file.path(e$base, "env"))
  loaded_env <- p334d_cudf(file.path(e$base, "loaded-env"))
  local_mocked_bindings(
    loaded_libcudf_path = function(...) file.path(loaded_env, "lib", "libcudf.so"),
    cuplyr_backend_state = p334d_state(loaded = TRUE, source = "package", path = "/lib/cuplyr/cuplyr.so"),
    check_gpu_access = function(...) list(ok = TRUE, name = "GPU Access", value = "Fake GPU",
                                          message = "GPU accessible: Fake GPU")
  )
  withr::local_envvar(CONDA_PREFIX = conda)

  res <- p334d_run()$res
  expect_true(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_identical(normalizePath(res$checks$cudf$value), loaded_env)
  expect_match(res$checks$cudf$message, "loaded", fixed = TRUE)
})
