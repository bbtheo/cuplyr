# check_deps(source = TRUE) reports the CUDA toolkit and the libcudf that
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
# mocked; prefixes and toolkits are fake directories in temporary directories
# (helper-configure.R). Nothing is loaded, built, installed or downloaded, and no
# GPU is needed.

# A binding state as cuplyr_backend_state() returns it.
p334d_state <- function(loaded, source = NA_character_, path = NA_character_,
                        problem = NA_character_, class = NA_character_) {
  force(loaded); force(source); force(path); force(problem); force(class)
  function(load = FALSE) {
    list(loaded = loaded, source = source, path = path, problem = problem, class = class)
  }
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
  home <- fake_toolkit(file.path(e$base, "conda-cuda"), layout = "conda")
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
  home <- fake_toolkit(file.path(e$base, "cuda"), release = "12.8")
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
  fake_toolkit(e$sys[[2]], release = "12.6")
  res <- p334d_run(source = TRUE)$res
  expect_true(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
  expect_identical(res$checks$cuda$value, "12.6")
  # check_deps() reports the directory exactly as configure's mocked list handed
  # it over; fake_toolkit()'s return value is normalized (/var -> /private/var on macOS)
  expect_match(res$checks$cuda$message, e$sys[[2]], fixed = TRUE)

  # with no system toolkit the build has none: the check fails and names CUDA_HOME
  unlink(e$sys[[2]], recursive = TRUE)
  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
  expect_match(res$checks$cuda$message, gone, fixed = TRUE)
})

test_that("check_deps(source = TRUE) with CONDA_PREFIX and a stale CUDA_HOME says to unset it", {
  e <- p334d_local_env()
  conda <- fake_toolkit(file.path(e$base, "env"), layout = "conda")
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
  conda <- fake_cudf(file.path(e$base, "env"))
  other <- fake_cudf(file.path(e$base, "other"))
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
  conda <- fake_cudf(file.path(e$base, "env"))
  loaded_env <- fake_cudf(file.path(e$base, "loaded-env"))
  local_mocked_bindings(loaded_libcudf_path = function(...) file.path(loaded_env, "lib", "libcudf.so"))
  withr::local_envvar(CONDA_PREFIX = conda)

  res <- p334d_run(source = TRUE)$res
  expect_true(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_identical(normalizePath(res$checks$cudf$value), conda)
})

test_that("check_deps(source = TRUE) fails when CONDA_PREFIX has no libcudf headers, even with a CUDF_HOME that has", {
  e <- p334d_local_env()
  conda <- fake_cudf(file.path(e$base, "env"), headers = FALSE)
  other <- fake_cudf(file.path(e$base, "other"))
  withr::local_envvar(CONDA_PREFIX = conda, CUDF_HOME = other)

  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_match(res$checks$cudf$message, conda, fixed = TRUE)
  expect_false(res$ok)
})

test_that("check_deps(source = TRUE) needs libcudf.so in CONDA_PREFIX's lib64 or lib", {
  e <- p334d_local_env()

  conda <- fake_cudf(file.path(e$base, "env-nolib"), lib = NULL)
  withr::local_envvar(CONDA_PREFIX = conda)
  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_match(res$checks$cudf$message, "libcudf.so", fixed = TRUE)

  conda <- fake_cudf(file.path(e$base, "env-lib64"), lib = "lib64")
  withr::local_envvar(CONDA_PREFIX = conda)
  res <- p334d_run(source = TRUE)$res
  expect_true(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_identical(normalizePath(res$checks$cudf$value), conda)
})

test_that("check_deps(source = TRUE) fails a CONDA_PREFIX libcudf older than 26.02", {
  e <- p334d_local_env()
  conda <- fake_cudf(file.path(e$base, "env-old"), version = "25.12.0")
  withr::local_envvar(CONDA_PREFIX = conda)
  res <- p334d_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cudf$ok), info = res$checks$cudf$message)
  expect_match(res$checks$cudf$message, "26.02", fixed = TRUE)
})

test_that("check_deps(source = TRUE) refuses a pip-installed libcudf as the source build does", {
  e <- p334d_local_env()
  pip <- fake_pip_cudf(file.path(e$base, "venv", "lib", "python3.12", "site-packages"))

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
  conda <- fake_cudf(file.path(e$base, "env"))
  loaded_env <- fake_cudf(file.path(e$base, "loaded-env"))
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

# --- the path rule: byte-wise, as in configure --------------------------------------------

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
  e <- p334d_local_env()
  bad <- fake_cudf(file.path(e$base, "my envs", "rapids"))
  withr::local_envvar(CONDA_PREFIX = bad)

  res <- p334d_run(source = TRUE)$res$checks$cudf
  expect_false(isTRUE(res$ok), info = res$message)
  expect_match(res$message, "space", fixed = TRUE)
  expect_match(res$message, "Makevars", fixed = TRUE)
  expect_match(res$message, bad, fixed = TRUE)

  # the same layout at a path the build accepts passes
  good <- fake_cudf(file.path(e$base, "my-envs", "rapids"))
  withr::local_envvar(CONDA_PREFIX = good)
  res <- p334d_run(source = TRUE)$res$checks$cudf
  expect_true(isTRUE(res$ok), info = res$message)
  expect_match(res$message, "26.10", fixed = TRUE)
})

test_that("check_deps(source = TRUE) fails a libcudf it finds by searching when the build refuses its path", {
  e <- p334d_local_env()
  bad <- fake_cudf(file.path(e$base, "my envs", "rapids"))
  # no CONDA_PREFIX: the search takes CUDF_HOME
  withr::local_envvar(CUDF_HOME = bad)

  res <- p334d_run(source = TRUE)$res$checks$cudf
  expect_false(isTRUE(res$ok), info = res$message)
  expect_match(res$message, "space", fixed = TRUE)
  expect_match(res$message, "Makevars", fixed = TRUE)
})

test_that("check_deps(source = TRUE) keeps the note on a CUDF_HOME that does not exist", {
  e <- p334d_local_env()
  conda <- fake_cudf(file.path(e$base, "rapids"))
  gone <- file.path(e$base, "no-such-cudf-home")
  withr::local_envvar(CONDA_PREFIX = conda, CUDF_HOME = gone)

  res <- p334d_run(source = TRUE)$res$checks$cudf
  expect_true(isTRUE(res$ok), info = res$message)
  expect_match(res$message, "CUDF_HOME is set to", fixed = TRUE)
  expect_match(res$message, "does not exist", fixed = TRUE)
})

# --- the pip rule for a directory beside a libcudf .dist-info -------------------------------

test_that("a prefix beside a libcudf .dist-info is a pip install only when it is the wheel's libcudf directory", {
  root <- withr::local_tempdir("p334d-pip-")
  pylibs <- file.path(root, "pylibs")
  touch_file(file.path(pylibs, "libcudf_cu13-26.10.0.dist-info", "METADATA"))

  # pip install --target: libcudf/ beside its .dist-info
  wheel <- fake_cudf(file.path(pylibs, "libcudf"))
  expect_true(cuplyr_pip_libcudf(wheel))

  # a conda environment that happens to sit in the same directory is not
  conda <- fake_cudf(file.path(pylibs, "my-conda-env"))
  expect_false(cuplyr_pip_libcudf(conda))
})
