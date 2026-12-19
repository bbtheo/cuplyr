# #334 follow-ups: the path rule of a source build is the same byte-wise rule in
# R (cuplyr_makevars_bad_chars()) as in configure, check_deps(source = TRUE)
# applies it to the prefix it judges, and the pip rule for a `pip install
# --target` directory needs the wheel's own directory name.
#
# Fake prefixes in temporary directories; the binding state, the driver query
# and the system toolkit directories are mocked. Nothing is loaded, built,
# installed or downloaded, and no GPU is needed.

p334r_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

# A libcudf prefix at `dir`: headers (libcudf 26.10) and libcudf.so.
p334r_cudf <- function(dir) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  p334r_touch(file.path(dir, "include", "cudf", "types.hpp"))
  writeLines(c("#pragma once", "#define CUDF_VERSION_MAJOR 26", "#define CUDF_VERSION_MINOR 10",
               "#define CUDF_VERSION_PATCH 0"),
             file.path(dir, "include", "cudf", "version_config.hpp"))
  p334r_touch(file.path(dir, "lib", "libcudf.so"))
  normalizePath(dir)
}

# No binding installed, no CUDA_HOME, CONDA_PREFIX or CUDF_HOME, no libcudf
# loaded, and system toolkit directories that hold nothing.
p334r_local_env <- function(env = parent.frame()) {
  base <- withr::local_tempdir("p334r-", .local_envir = env)
  empty <- file.path(base, "empty")
  dir.create(empty)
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
    cuplyr_configure_cuda_dirs = function() file.path(base, "sys", c("usr-local-cuda", "opt-cuda")),
    cuplyr_backend_state = function(load = FALSE) {
      list(loaded = FALSE, source = NA_character_, path = NA_character_,
           problem = "cuplyr's GPU runtime is not installed.", class = "cuplyr_error_backend_not_installed")
    },
    .env = env
  )
  invisible(list(base = base))
}

p334r_cudf_check <- function(...) {
  res <- NULL
  utils::capture.output(res <- check_deps(...))
  res$checks$cudf
}

# --- the byte-wise rule ---------------------------------------------------------------------

test_that("cuplyr_makevars_bad_chars() reads bytes, so a non-ASCII path passes in the C locale", {
  # "/tmp/jos" and an e-acute in UTF-8, as native bytes without a declared encoding
  bytes <- as.raw(c(0x2f, 0x74, 0x6d, 0x70, 0x2f, 0x6a, 0x6f, 0x73, 0xc3, 0xa9))
  withr::local_locale(c(LC_CTYPE = "C"))
  expect_identical(Sys.getlocale("LC_CTYPE"), "C")

  # no re-encoding turns the high bytes into "<c3><a9>"
  expect_identical(cuplyr_makevars_bad_chars(rawToChar(bytes)), character(0))
  # the characters that matter are still named
  expect_identical(cuplyr_makevars_bad_chars(rawToChar(c(bytes, as.raw(c(0x20, 0x24))))),
                   c("space", "$"))
})

test_that("cuplyr_makevars_bad_chars() passes a path that is marked UTF-8 in a UTF-8 session", {
  path <- paste0("/tmp/jos", intToUtf8(0xe9))
  expect_identical(cuplyr_makevars_bad_chars(path), character(0))
})

# --- check_deps(source = TRUE) judges the prefix's path as the build does -------------------

test_that("check_deps(source = TRUE) fails a CONDA_PREFIX whose path the build refuses", {
  e <- p334r_local_env()
  bad <- p334r_cudf(file.path(e$base, "my envs", "rapids"))
  withr::local_envvar(CONDA_PREFIX = bad)

  res <- p334r_cudf_check(source = TRUE)
  expect_false(isTRUE(res$ok), info = res$message)
  expect_match(res$message, "space", fixed = TRUE)
  expect_match(res$message, "Makevars", fixed = TRUE)
  expect_match(res$message, bad, fixed = TRUE)

  # the same layout at a path the build accepts passes
  good <- p334r_cudf(file.path(e$base, "my-envs", "rapids"))
  withr::local_envvar(CONDA_PREFIX = good)
  res <- p334r_cudf_check(source = TRUE)
  expect_true(isTRUE(res$ok), info = res$message)
  expect_match(res$message, "26.10", fixed = TRUE)
})

test_that("check_deps(source = TRUE) fails a libcudf it finds by searching when the build refuses its path", {
  e <- p334r_local_env()
  bad <- p334r_cudf(file.path(e$base, "my envs", "rapids"))
  # no CONDA_PREFIX: the search takes CUDF_HOME
  withr::local_envvar(CUDF_HOME = bad)

  res <- p334r_cudf_check(source = TRUE)
  expect_false(isTRUE(res$ok), info = res$message)
  expect_match(res$message, "space", fixed = TRUE)
  expect_match(res$message, "Makevars", fixed = TRUE)
})

test_that("check_deps(source = TRUE) keeps the note on a CUDF_HOME that does not exist", {
  e <- p334r_local_env()
  conda <- p334r_cudf(file.path(e$base, "rapids"))
  gone <- file.path(e$base, "no-such-cudf-home")
  withr::local_envvar(CONDA_PREFIX = conda, CUDF_HOME = gone)

  res <- p334r_cudf_check(source = TRUE)
  expect_true(isTRUE(res$ok), info = res$message)
  expect_match(res$message, "CUDF_HOME is set to", fixed = TRUE)
  expect_match(res$message, "does not exist", fixed = TRUE)
})

# --- the pip rule for a directory beside a libcudf .dist-info -------------------------------

test_that("a prefix beside a libcudf .dist-info is a pip install only when it is the wheel's libcudf directory", {
  root <- withr::local_tempdir("p334r-pip-")
  pylibs <- file.path(root, "pylibs")
  p334r_touch(file.path(pylibs, "libcudf_cu13-26.10.0.dist-info", "METADATA"))

  # pip install --target: libcudf/ beside its .dist-info
  wheel <- p334r_cudf(file.path(pylibs, "libcudf"))
  expect_true(cuplyr_pip_libcudf(wheel))

  # a conda environment that happens to sit in the same directory is not
  conda <- p334r_cudf(file.path(pylibs, "my-conda-env"))
  expect_false(cuplyr_pip_libcudf(conda))
})
