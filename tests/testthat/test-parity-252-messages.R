# The "driver installed but unusable" message names a stub libcuda.so.1 on
# LD_LIBRARY_PATH; a CUPLYR_BINDING file that exists but won't load gets a fix;
# cuplyr_source_preflight() checks the CUDA compiler and headers the build will
# use and names the conda packages. No GPU, no network; the preflight only
# reads, and nothing here builds or installs anything.

# Keep this session's binding error and failure as they were: a load failure is
# sticky, and a fake one left behind would break every later GPU test.
p252_local_binding_state <- function(env = parent.frame()) {
  saved <- list(error = .cuplyr_binding$error, failure = .cuplyr_binding$failure)
  withr::defer({
    .cuplyr_binding$error <- saved$error
    .cuplyr_binding$failure <- saved$failure
  }, envir = env)
}

# cuplyr_check_loaded() on a "loaded" DLL whose routines are mocked: the first
# routine called is the version report, the second the driver's CUDA version.
p252_check_loaded <- function(res, driver = 13030L, proc = NA_character_,
                              differences = character(), env = parent.frame()) {
  p252_local_binding_state(env)
  calls <- 0L
  local_mocked_bindings(
    cuplyr_binding_differences = function(...) differences,
    cuplyr_nvidia_driver_version = function(...) proc,
    cuplyr_call_routine = function(routine) {
      calls <<- calls + 1L
      if (calls == 1L) {
        c(r = as.character(getRversion()), cuda_runtime = "13.3", libcudf = "26.10.2", rmm = "26.10.0")
      } else {
        driver
      }
    },
    .env = env
  )
  tryCatch(cuplyr_check_loaded(getLoadedDLLs()[["stats"]], res, "/bindings/cuplyr.so"),
           error = function(e) e)
}

p252_managed <- list(source = "managed", runtime = "/runtime", problem = NULL,
                     lock = list(min_driver = "580.65.06", cuda = "13.3", rapids = "26.10.2"))

# --- a stub libcuda.so.1 ------------------------------------------------------------------------

test_that("an installed driver the runtime can't use: the message names a stub libcuda.so.1 on LD_LIBRARY_PATH", {
  withr::local_envvar(LD_LIBRARY_PATH = "")
  err <- p252_check_loaded(p252_managed, driver = 0L, proc = "580.65.06")
  p180_expect_problem(
    err, "cuplyr_error_backend_no_driver",
    "an NVIDIA driver (580.65.06) is installed, but cuplyr cannot use it",
    "nvidia-smi", "--gpus all", "restart R", "stub", "libcuda.so.1", "LD_LIBRARY_PATH"
  )
})

test_that("a stubs directory with libcuda.so.1 on LD_LIBRARY_PATH is named in the message", {
  base <- withr::local_tempdir("p252-ld-")
  stubs <- file.path(base, "cuda", "lib64", "stubs")
  other <- file.path(base, "other")
  dir.create(stubs, recursive = TRUE)
  dir.create(other)
  file.create(file.path(stubs, "libcuda.so.1"))
  withr::local_envvar(LD_LIBRARY_PATH = paste(other, stubs, sep = ":"))
  err <- p252_check_loaded(p252_managed, driver = 0L, proc = "580.65.06")
  p180_expect_problem(err, "cuplyr_error_backend_no_driver", stubs, not = other)

  # a stubs directory without libcuda.so.1 is not named
  unlink(file.path(stubs, "libcuda.so.1"))
  err <- p252_check_loaded(p252_managed, driver = 0L, proc = "580.65.06")
  p180_expect_problem(err, "cuplyr_error_backend_no_driver", not = stubs)
})

# --- CUPLYR_BINDING that exists but won't load ---------------------------------------------------

test_that("a CUPLYR_BINDING file that fails to load gets a fix", {
  p252_local_binding_state()
  res <- list(source = "CUPLYR_BINDING", path = "/work/build/cuplyr.so", problem = NULL)
  err <- tryCatch(
    cuplyr_load_failure(res, res$path, "/work/build/cuplyr.so: invalid ELF header"),
    error = function(e) e
  )
  p180_expect_problem(err, "cuplyr_error_backend_corrupt", "/work/build/cuplyr.so", "invalid ELF header",
                      "cuplyr_install()", "restart R")
  # the fix: point CUPLYR_BINDING at a working build, or unset it for the other bindings
  expect_match(conditionMessage(err), "CUPLYR_BINDING.*CUPLYR_BINDING")
  expect_match(conditionMessage(err), "unset", ignore.case = TRUE)
})

test_that("a CUPLYR_BINDING file that loads but does not match this cuplyr gets the same fix", {
  res <- list(source = "CUPLYR_BINDING", path = "/bindings/cuplyr.so", problem = NULL)
  err <- p252_check_loaded(res, differences = "missing routines: _cuplyr_fake_routine")
  p180_expect_problem(err, "cuplyr_error_backend_corrupt", "_cuplyr_fake_routine", "cuplyr_install()")
  expect_match(conditionMessage(err), "unset", ignore.case = TRUE)
})

# --- cuplyr_source_preflight(): nvcc and cuda.h ---------------------------------------------------

# An executable bin/nvcc in `dir` that prints a release line.
p252_fake_nvcc <- function(dir) {
  dir.create(file.path(dir, "bin"), recursive = TRUE)
  nvcc <- file.path(dir, "bin", "nvcc")
  writeLines(c("#!/bin/sh", "echo 'Cuda compilation tools, release 13.0, V13.0.88'"), nvcc)
  Sys.chmod(nvcc, "0755")
}

# A system CUDA toolkit (include/cuda.h, bin/nvcc) at `dir`.
p252_system_toolkit <- function(dir, nvcc = TRUE) {
  dir.create(file.path(dir, "include"), recursive = TRUE)
  file.create(file.path(dir, "include", "cuda.h"))
  if (nvcc) p252_fake_nvcc(dir)
  normalizePath(dir)
}

# A RAPIDS prefix with libcudf's header and library, and optionally the CUDA
# compiler (bin/nvcc) and headers (cuda.h, in the conda layout `targets` or in
# include/). The binding sources are an empty directory whose hash is mocked to
# match, the platform is Linux x86_64, CUDA_HOME/CUDA_INCLUDE are unset and the
# system toolkit directories configure falls back to (/usr/local/cuda, ...) are
# directories that don't exist, so every other preflight check passes and no
# toolkit on this machine is seen.
p252_prefix <- function(nvcc = FALSE, cuda_h = c("none", "targets", "include"), env = parent.frame()) {
  cuda_h <- match.arg(cuda_h)
  dir <- withr::local_tempdir("p252-prefix-", .local_envir = env)
  dir.create(file.path(dir, "include", "cudf"), recursive = TRUE)
  dir.create(file.path(dir, "lib"))
  file.create(file.path(dir, "include", "cudf", "types.hpp"))
  file.create(file.path(dir, "lib", "libcudf.so"))
  if (nvcc) p252_fake_nvcc(dir)
  if (cuda_h == "targets") {
    dir.create(file.path(dir, "targets", "x86_64-linux", "include"), recursive = TRUE)
    file.create(file.path(dir, "targets", "x86_64-linux", "include", "cuda.h"))
  } else if (cuda_h == "include") {
    file.create(file.path(dir, "include", "cuda.h"))
  }
  normalizePath(dir)
}

p252_local_preflight <- function(env = parent.frame()) {
  skip_if(!nzchar(Sys.which("make")), "make not available")
  src <- withr::local_tempdir("p252-src-", .local_envir = env)
  nowhere <- file.path(withr::local_tempdir("p252-sys-", .local_envir = env), c("usr-local-cuda", "opt-cuda"))
  withr::local_envvar(CUDA_HOME = NA, CUDA_INCLUDE = NA, CONDA_PREFIX = NA, .local_envir = env)
  testthat::local_mocked_bindings(
    cuplyr_configure_cuda_dirs = function() nowhere,
    cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35"),
    cuplyr_source_hash = function() "p252hash",
    cuplyr_binding_tree_hash = function(...) "p252hash",
    .env = env
  )
  src
}

# The preflight refuses `prefix` with a message that has every text of `...` and
# none of `not`, and that says to unset CUDA_HOME if `unset`.
p252_expect_refused <- function(prefix, src, ..., not = character(), unset = FALSE) {
  err <- tryCatch(cuplyr_source_preflight(prefix, src), error = function(e) e)
  p180_expect_problem(err, "cuplyr_install_error", ..., not = not)
  if (unset) expect_match(conditionMessage(err), "unset", ignore.case = TRUE)
}

test_that("the source preflight accepts a prefix with the CUDA compiler and headers", {
  src <- p252_local_preflight()
  for (layout in c("targets", "include")) {
    prefix <- p252_prefix(nvcc = TRUE, cuda_h = layout)
    expect_identical(cuplyr_source_preflight(prefix, src), prefix, label = layout)
  }
})

test_that("the source preflight refuses a prefix without nvcc or cuda.h and names the conda packages", {
  src <- p252_local_preflight()

  prefix <- p252_prefix(nvcc = FALSE, cuda_h = "none")
  # not the system-toolkit advice of configure
  p252_expect_refused(prefix, src, prefix, "nvcc", "cuda.h", "cuda-nvcc", "cuda-cudart-dev",
                      not = c("apt-get", "pixi run"))
  # only the compiler missing
  p252_expect_refused(p252_prefix(nvcc = FALSE, cuda_h = "targets"), src, "nvcc", "cuda-nvcc")
  # only the headers missing
  p252_expect_refused(p252_prefix(nvcc = TRUE, cuda_h = "none"), src, "cuda.h", "cuda-cudart-dev")
})

test_that("the source preflight checks the toolkit CUDA_HOME names, as configure uses it", {
  src <- p252_local_preflight()
  prefix <- p252_prefix(nvcc = FALSE, cuda_h = "none")

  # a complete toolkit in CUDA_HOME: the prefix needs none of its own
  withr::local_envvar(CUDA_HOME = p252_system_toolkit(file.path(withr::local_tempdir("p252-cuda-"), "cuda")))
  expect_identical(cuplyr_source_preflight(prefix, src), prefix)

  # a CUDA_HOME without nvcc is named, even with a complete toolkit in the prefix.
  # configure ignores the prefix's toolkit while CUDA_HOME is set: the way out is
  # to unset it (the prefix's toolkit is complete, so nothing is to be installed
  # into it) or to point it at a complete toolkit
  bare <- withr::local_tempdir("p252-bare-")
  withr::local_envvar(CUDA_HOME = bare)
  p252_expect_refused(p252_prefix(nvcc = TRUE, cuda_h = "targets"), src, "CUDA_HOME", bare, "nvcc",
                      not = c("into the prefix", "conda install"), unset = TRUE)
  # ... and with an incomplete prefix too, unsetting CUDA_HOME is named beside
  # the conda packages
  p252_expect_refused(p252_prefix(nvcc = FALSE, cuda_h = "none"), src, "cuda-nvcc", "cuda-cudart-dev",
                      unset = TRUE)
})

test_that("the source preflight follows configure when CUDA_HOME names a directory that does not exist", {
  src <- p252_local_preflight()
  sys <- withr::local_tempdir("p252-systk-")
  gone <- file.path(sys, "no-such-cuda")
  withr::local_envvar(CUDA_HOME = gone)

  # configure falls back to the system list, not to the prefix: a system
  # toolkit is used ...
  toolkit <- p252_system_toolkit(file.path(sys, "opt-cuda"))
  local_mocked_bindings(cuplyr_configure_cuda_dirs = function() c(file.path(sys, "usr-local-cuda"), toolkit))
  prefix <- p252_prefix(nvcc = FALSE, cuda_h = "none")
  expect_identical(cuplyr_source_preflight(prefix, src), prefix)

  # ... and with none, even a complete prefix is not used: refused, naming the
  # CUDA_HOME that does not exist and the way out (unset it)
  local_mocked_bindings(cuplyr_configure_cuda_dirs = function() file.path(sys, c("usr-local-cuda", "none")))
  p252_expect_refused(p252_prefix(nvcc = TRUE, cuda_h = "targets"), src, gone,
                      not = "into the prefix", unset = TRUE)
})

test_that("the source preflight accepts a prefix without a toolkit when configure falls back to a system one", {
  src <- p252_local_preflight()
  sys <- withr::local_tempdir("p252-systk-")
  # configure: CUDA_HOME defaults to the first directory; when that is not a
  # directory, the first of the list with include/cuda.h is used
  missing_default <- file.path(sys, "usr-local-cuda")
  toolkit <- p252_system_toolkit(file.path(sys, "opt-cuda"))
  local_mocked_bindings(cuplyr_configure_cuda_dirs = function() c(missing_default, toolkit))

  # configure takes the prefix's toolkit only when it has both an executable
  # bin/nvcc and cuda.h (find_conda_cuda_include()); with either missing it
  # builds with the system toolkit
  for (nvcc in c(FALSE, TRUE)) {
    prefix <- p252_prefix(nvcc = nvcc, cuda_h = "none")
    expect_identical(cuplyr_source_preflight(prefix, src), prefix, label = paste("prefix nvcc", nvcc))
  }
  prefix <- p252_prefix(nvcc = FALSE, cuda_h = "targets")
  expect_identical(cuplyr_source_preflight(prefix, src), prefix, label = "prefix cuda.h, no nvcc")

  # the default directory itself, when it holds the toolkit
  local_mocked_bindings(cuplyr_configure_cuda_dirs = function() c(toolkit, missing_default))
  prefix <- p252_prefix(nvcc = FALSE, cuda_h = "none")
  expect_identical(cuplyr_source_preflight(prefix, src), prefix)
})

test_that("the source preflight refuses a system toolkit without nvcc, as configure does", {
  src <- p252_local_preflight()
  # a system toolkit with headers but no nvcc, and none in the prefix: named,
  # with the conda packages as the way out
  sys <- withr::local_tempdir("p252-systk-")
  bare <- p252_system_toolkit(file.path(sys, "opt-cuda"), nvcc = FALSE)
  local_mocked_bindings(cuplyr_configure_cuda_dirs = function() c(file.path(sys, "usr-local-cuda"), bare))
  p252_expect_refused(p252_prefix(nvcc = FALSE, cuda_h = "none"), src, bare, "nvcc", "cuda-nvcc",
                      "cuda-cudart-dev", not = "apt-get")
})

test_that("the system toolkit directories of the preflight are the ones configure falls back to", {
  skip_if_no_source_tree()
  conf <- readLines(file.path(cuplyr_source_root(), "inst", "binding", "configure"), warn = FALSE)
  # CUDA_HOME's default, then the fallback loop
  default <- sub('^CUDA_HOME="\\$\\{CUDA_HOME:-(.*)\\}"$', "\\1",
                 grep('^CUDA_HOME="\\$\\{CUDA_HOME:-', conf, value = TRUE))
  loop <- grep("^\\s*for cuda_path in ", conf, value = TRUE)
  expect_length(default, 1L)
  expect_length(loop, 1L)
  fallbacks <- strsplit(trimws(sub("^\\s*for cuda_path in (.*); do\\s*$", "\\1", loop)), "\\s+")[[1]]
  dirs <- cuplyr_configure_cuda_dirs()
  expect_identical(dirs[[1]], default)
  expect_identical(dirs, unique(c(default, fallbacks)))
})

# --- NEWS --------------------------------------------------------------------------------------

test_that("NEWS no longer says no prebuilt binding is published by anything", {
  skip_if_no_source_tree()
  news <- paste(readLines(file.path(cuplyr_source_root(), "NEWS.md"), warn = FALSE), collapse = " ")
  news <- gsub("\\s+", " ", news)
  expect_no_match(news, "No prebuilt binding is published yet (#181)", fixed = TRUE)
  # the bullet still says what cuplyr_install() does until bindings are published
  expect_match(news, "no prebuilt cuplyr binding is published", fixed = TRUE)
  # and this change has its own bullet
  expect_match(news, "(#252)", fixed = TRUE)
})
