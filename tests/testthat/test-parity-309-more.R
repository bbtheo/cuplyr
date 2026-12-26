# #309: what the reviews of the first rounds found, pinned.
#   - the driver version is found through nvidia-smi where the kernel module has
#     no report file (WSL2), and only by the install and the failure messages,
#     never on the load path; nvidia-smi is looked for on the PATH, then in
#     /usr/lib/wsl/lib
#   - the compute-capability floor follows the binding's CUDA (7.5 for CUDA 13,
#     7.0 before it)
#   - a source build says nothing about the driver, and needs source_hash.cpp
#   - the noexec messages name the cache and the right fix for each binding, and
#     a probe file that can't be written or made executable is not called noexec
#   - cuplyr_backend_state() reports the new refusals
#   - cuplyr_cache_clean(all = TRUE) removes the log of a failed source build,
#     and a successful build removes it too
#
# Nothing here downloads anything or touches the real cache: installs run on the
# fixtures of helper-parity-179.R and -183.R, loads in child processes of the
# source tree (skipped where there is none, as under R CMD check).

# --- helpers ---------------------------------------------------------------------------

# Keep this session's binding error and failure as they were (a load failure is
# sticky).
m309_keep_state <- function(env = parent.frame()) {
  saved <- list(error = .cuplyr_binding$error, failure = .cuplyr_binding$failure)
  withr::defer({
    .cuplyr_binding$error <- saved$error
    .cuplyr_binding$failure <- saved$failure
  }, envir = env)
}

# The child loads below run load_all() on the source tree, which only exists in a
# checkout (the check runs the tests from <pkg>.Rcheck/tests/testthat), and need
# callr and pkgload; the fake binding needs cc on Linux. Skip before compiling.
m309_skip_unless_child_load <- function() {
  skip_if_no_source_tree()
  skip_if_not_installed("pkgload")
  skip_if_not_installed("callr")
  p179_skip_unless_linux_cc()
}

# A fake binding that loads all the way, reporting `versions` from
# cuplyr_build_versions(), in a new temporary directory.
m309_fake_binding <- function(versions, env = parent.frame()) {
  m309_skip_unless_child_load()
  dir <- withr::local_tempdir("m309-so-", .local_envir = env)
  p179_cc(file.path(dir, "cuplyr.so"), "cuplyr.so", code = p183_loadable_code(versions = versions),
          extra = shQuote(paste0("-I", R.home("include"))))
}

m309_versions <- function(cuda = "13.3", ...) {
  v <- c(libcudf = "26.10.2", rmm = "26.10.0", r = as.character(getRversion()), ...)
  if (!is.null(cuda)) v <- c(v, cuda_runtime = cuda)
  v
}

# Load the binding `so` in a fresh child process as CUPLYR_BINDING, with the
# device's compute capability `cc` faked, `hash` as this package's source hash,
# `dyn_fail` as the message dlopen fails with. nvidia-smi must not be asked on the
# way (the child fails if it is).
# list(err = NULL | list(message, class), state = cuplyr_backend_state()).
m309_child_load <- function(so, cc = NULL, hash = NULL, dyn_fail = NULL) {
  m309_skip_unless_child_load()
  gpu_child_r(function(root, so, cc, hash, dyn_fail) {
    suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE, attach = FALSE,
                                       export_all = TRUE, helpers = FALSE,
                                       attach_testthat = FALSE))
    ns <- asNamespace("cuplyr")
    mocks <- list(
      cuplyr_package_binding_path = function() "",
      run_nvidia_smi = function(...) stop("nvidia-smi was asked on the load path")
    )
    if (!is.null(cc)) mocks$cuplyr_device_compute_capability <- function(...) cc
    if (!is.null(hash)) mocks$cuplyr_source_hash <- function() hash
    if (!is.null(dyn_fail)) mocks$cuplyr_dyn_load <- function(path, local = TRUE) stop(dyn_fail)
    do.call(testthat::local_mocked_bindings, c(mocks, list(.package = "cuplyr", .env = environment())))
    err <- tryCatch({
      ns$cuplyr_require_backend()
      NULL
    }, error = function(e) list(message = conditionMessage(e), class = class(e)))
    list(err = err, state = ns$cuplyr_backend_state())
  }, args = list(root = cuplyr_source_root(), so = so, cc = cc, hash = hash, dyn_fail = dyn_fail),
  env = c(CUPLYR_BINDING = so, CUPLYR_CACHE_DIR = withr::local_tempdir("m309-cache-"),
          CUPLYR_DISABLE_GPU = ""))
}

# A source build of fake sources against a fake prefix, in a temporary cache.
m309_source_start <- function(..., env = parent.frame()) {
  p183_skip_unless_tools()
  b <- p183_local_build(p183_fake_sources(..., env = env), env = env)
  b$prefix <- p183_fake_prefix(env = env)
  b
}

m309_refused <- function(prefix, pattern, ...) {
  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  msg <- conditionMessage(err)
  expect_match(msg, pattern, ...)
  invisible(msg)
}

# --- the driver version, WSL2 ------------------------------------------------------------

test_that("with no report file the driver version comes from nvidia-smi, and NA when that fails too", {
  dir <- withr::local_tempdir("m309-drv-")
  missing <- file.path(dir, "no-such-file")

  local_mocked_bindings(run_nvidia_smi = function(args = character()) "580.65.06")
  expect_identical(cuplyr_nvidia_driver_version(missing), "580.65.06")

  # the query gives nothing usable: the header is read
  local_mocked_bindings(run_nvidia_smi = function(args = character()) {
    if (length(args) > 0L) "no version in here" else
      c("Fri Dec 26 10:00:00 2026", "| NVIDIA-SMI 575.51.03   Driver Version: 575.51.03   CUDA Version: 12.9 |")
  })
  expect_identical(cuplyr_nvidia_driver_version(missing), "575.51.03")

  local_mocked_bindings(run_nvidia_smi = function(args = character()) NULL)
  expect_true(is.na(cuplyr_nvidia_driver_version(missing)))
})

test_that("a file that is there is the answer, and nvidia-smi is not asked", {
  dir <- withr::local_tempdir("m309-drv-")
  f <- file.path(dir, "version")
  local_mocked_bindings(run_nvidia_smi = function(...) stop("nvidia-smi was asked"))

  writeLines("NVRM version: NVIDIA UNIX x86_64 Kernel Module  535.104.05  Sat Aug 19 01:15:15 UTC 2023", f)
  expect_identical(cuplyr_nvidia_driver_version(f), "535.104.05")
  writeLines("something else", f)
  expect_true(is.na(cuplyr_nvidia_driver_version(f)))
})

# A fake nvidia-smi in a new directory that prints `lines` (any arguments).
m309_fake_smi <- function(lines, env = parent.frame()) {
  skip_on_os("windows")
  dir <- withr::local_tempdir("m309-smi-", .local_envir = env)
  smi <- file.path(dir, "nvidia-smi")
  writeLines(c("#!/bin/sh", paste0("echo ", shQuote(lines))), smi)
  Sys.chmod(smi, "755")
  smi
}

test_that("nvidia-smi is looked for on the PATH, then where WSL2 keeps it", {
  wsl <- m309_fake_smi("580.65.06")
  withr::local_envvar(PATH = withr::local_tempdir("m309-path-"))

  local_mocked_bindings(nvidia_smi_wsl_path = function() wsl)
  expect_identical(nvidia_smi_command(), wsl)
  # and it is run from there: the driver version of a WSL2 machine whose PATH lacks it
  expect_identical(cuplyr_nvidia_driver_version(file.path(dirname(wsl), "no-report-file")), "580.65.06")

  # one on the PATH comes first
  on_path <- m309_fake_smi("575.51.03")
  withr::local_envvar(PATH = dirname(on_path))
  expect_identical(normalizePath(nvidia_smi_command()), normalizePath(on_path))

  # neither
  withr::local_envvar(PATH = withr::local_tempdir("m309-path-"))
  local_mocked_bindings(nvidia_smi_wsl_path = function() file.path(dirname(wsl), "absent"))
  expect_null(nvidia_smi_command())
  expect_null(run_nvidia_smi())
})

test_that("on WSL2 (no report file, nvidia-smi works) an install gives no driver warning", {
  real <- cuplyr_nvidia_driver_version
  fx <- p179_start()
  missing <- file.path(fx$base, "no-such-version-file")
  smi <- "580.65.06"
  local_mocked_bindings(
    cuplyr_nvidia_driver_version = function(...) real(missing),
    run_nvidia_smi = function(args = character()) smi
  )
  warned <- list()
  withCallingHandlers(
    cuplyr_install(quiet = TRUE),
    warning = function(w) {
      warned[[length(warned) + 1L]] <<- w
      invokeRestart("muffleWarning")
    }
  )
  expect_length(warned, 0L)

  # and with nvidia-smi failing too, the warning is there
  smi <- NULL
  warned <- list()
  withCallingHandlers(
    cuplyr_install(quiet = TRUE, reinstall = TRUE),
    warning = function(w) {
      warned[[length(warned) + 1L]] <<- w
      invokeRestart("muffleWarning")
    }
  )
  expect_length(warned, 1L)
  expect_s3_class(warned[[1L]], "cuplyr_install_warning")
  expect_match(conditionMessage(warned[[1L]]), "No NVIDIA driver")
})

# --- the compute-capability floor -----------------------------------------------------------

test_that("the floor is 7.5 from CUDA 13 on and 7.0 before it or when the CUDA is unknown", {
  expect_identical(cuplyr_min_compute_capability(13L), "7.5")
  expect_identical(cuplyr_min_compute_capability(14L), "7.5")
  expect_identical(cuplyr_min_compute_capability(12L), "7.0")
  expect_identical(cuplyr_min_compute_capability(NA_integer_), "7.0")
})

test_that("a GPU of 7.0 loads a CUDA 12 binding and 6.1 is refused, naming Volta and 7.0", {
  so <- m309_fake_binding(m309_versions("12.9"))

  ok <- m309_child_load(so, cc = "7.0")
  expect_null(ok$err)
  expect_true(ok$state$loaded)

  res <- m309_child_load(so, cc = "6.1")
  expect_true("cuplyr_error_backend_unsupported_gpu" %in% res$err$class)
  expect_match(res$err$message, "6.1", fixed = TRUE)
  expect_match(res$err$message, "7.0", fixed = TRUE)
  expect_match(res$err$message, "Volta")
  expect_no_match(res$err$message, "7.5", fixed = TRUE)
})

test_that("a binding that doesn't say its CUDA has the floor of 7.0", {
  so <- m309_fake_binding(m309_versions(NULL))

  expect_null(m309_child_load(so, cc = "7.0")$err)
  res <- m309_child_load(so, cc = "6.1")
  expect_true("cuplyr_error_backend_unsupported_gpu" %in% res$err$class)
})

test_that("a CUDA 13 binding refuses 7.0 and says why", {
  so <- m309_fake_binding(m309_versions("13.3"))

  res <- m309_child_load(so, cc = "7.0")

  expect_true("cuplyr_error_backend_unsupported_gpu" %in% res$err$class)
  expect_match(res$err$message, "7.5", fixed = TRUE)
  expect_match(res$err$message, "CUDA 13 dropped Volta", fixed = TRUE)
})

# --- cuplyr_backend_state() for the new refusals -----------------------------------------------

test_that("cuplyr_backend_state() reports the class and the message of the compute-capability refusal", {
  so <- m309_fake_binding(m309_versions("13.3"))

  res <- m309_child_load(so, cc = "7.0")

  expect_false(res$state$loaded)
  expect_identical(res$state$class, "cuplyr_error_backend_unsupported_gpu")
  expect_identical(res$state$problem, res$err$message)
})

test_that("cuplyr_backend_state() reports the class and the message of the source-hash refusal", {
  so <- m309_fake_binding(m309_versions("13.3", source_sha256 = strrep("e", 64L)))

  res <- m309_child_load(so, cc = "8.9", hash = strrep("d", 64L))

  expect_identical(res$state$class, "cuplyr_error_backend_corrupt")
  expect_identical(res$state$problem, res$err$message)
  expect_match(res$err$message, "rebuild", ignore.case = TRUE)
})

test_that("cuplyr_backend_state() reports the class and the message of the noexec refusal", {
  so <- m309_fake_binding(m309_versions("13.3"))

  res <- m309_child_load(so, dyn_fail = paste0("unable to load shared object '", so, "':\n  ", so,
                                               ": failed to map segment from shared object"))

  expect_identical(res$state$class, "cuplyr_error_backend_noexec")
  expect_identical(res$state$problem, res$err$message)
})

# --- the noexec messages -----------------------------------------------------------------------

test_that("the noexec load message of a package or CUPLYR_BINDING binding gives no advice about the cache", {
  m309_keep_state()
  text <- "unable to load shared object '/x/lib/cuplyr.so':\n  /x/lib/cuplyr.so: failed to map segment from shared object"
  for (source in c("CUPLYR_BINDING", "package")) {
    err <- tryCatch(cuplyr_load_failure(list(source = source), "/x/lib/cuplyr.so", text),
                    error = function(e) e)
    expect_s3_class(err, "cuplyr_error_backend_noexec")
    msg <- conditionMessage(err)
    expect_match(msg, "noexec", fixed = TRUE, info = source)
    expect_match(msg, "/x/lib/cuplyr.so", fixed = TRUE, info = source)
    expect_no_match(msg, "CUPLYR_CACHE_DIR", fixed = TRUE, info = source)
    expect_no_match(msg, "damaged|audit", info = source)
  }
  err <- tryCatch(cuplyr_load_failure(list(source = "CUPLYR_BINDING"), "/x/lib/cuplyr.so", text),
                  error = function(e) e)
  expect_match(conditionMessage(err), "CUPLYR_BINDING", fixed = TRUE)
})

test_that("the noexec load message of the managed runtime and a source build names the cache and its variable", {
  m309_keep_state()
  text <- "unable to load shared object '/c/lib/libcudf.so':\n  /c/lib/libcudf.so: Operation not permitted"
  withr::local_envvar(CUPLYR_CACHE_DIR = "/m309/the-cache")
  for (res in list(list(source = "managed", runtime = "/m309/the-cache/runtime-v1/x",
                        lock = list(min_driver = "580.65.06", cuda = "13.3")),
                   list(source = "source", prefix = "/opt/rapids"))) {
    err <- tryCatch(cuplyr_load_failure(res, "/m309/the-cache/lib/cuplyr.so", text), error = function(e) e)
    expect_s3_class(err, "cuplyr_error_backend_noexec")
    expect_match(conditionMessage(err), "/m309/the-cache", fixed = TRUE, info = res$source)
    expect_match(conditionMessage(err), "CUPLYR_CACHE_DIR", fixed = TRUE, info = res$source)
  }
})

test_that("the install's noexec error names the cache directory, not the staging directory", {
  fx <- p179_start()
  local_mocked_bindings(cuplyr_cache_can_execute = function(...) FALSE)

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")

  msg <- paste(conditionMessage(err), collapse = "\n")
  expect_match(msg, "noexec", fixed = TRUE)
  expect_match(msg, cuplyr_cache_dir(), fixed = TRUE)
  expect_no_match(msg, "staging", fixed = TRUE)
})

test_that("a test file that can't be written is FALSE with the reason, not noexec", {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  dir <- file.path(withr::local_tempdir("m309-w-"), "no-such-directory")

  ok <- cuplyr_cache_can_execute(dir)

  expect_false(isTRUE(ok))
  expect_false(is.null(attr(ok, "write_error")))
  expect_true(nzchar(attr(ok, "write_error")))
})

test_that("the install says a probe file that can't be written is a write failure", {
  fx <- p179_start()
  local_mocked_bindings(
    cuplyr_cache_can_execute = function(...) structure(FALSE, write_error = "cannot open file: Disk quota exceeded"),
    cuplyr_download_file = function(...) stop("no download expected")
  )

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")

  msg <- paste(conditionMessage(err), collapse = "\n")
  expect_match(msg, "could not write", fixed = TRUE)
  expect_match(msg, "Disk quota exceeded", fixed = TRUE)
  expect_match(msg, cuplyr_cache_dir(), fixed = TRUE)
  expect_no_match(msg, "noexec", fixed = TRUE)
  p179_expect_nothing_installed(fx$cache)
})

test_that("the install says a probe file whose mode can't be set is a chmod failure", {
  fx <- p179_start()
  local_mocked_bindings(
    cuplyr_cache_can_execute = function(...) structure(FALSE, chmod_failed = TRUE),
    cuplyr_download_file = function(...) stop("no download expected")
  )

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")

  msg <- paste(conditionMessage(err), collapse = "\n")
  expect_match(msg, "executable (chmod failed)", fixed = TRUE)
  expect_match(msg, cuplyr_cache_dir(), fixed = TRUE)
  expect_no_match(msg, "could not write", fixed = TRUE)
  expect_no_match(msg, "noexec", fixed = TRUE)
  p179_expect_nothing_installed(fx$cache)
})

# --- the source build ------------------------------------------------------------------------------

test_that("a source build gives no driver warning, whatever the driver", {
  b <- m309_source_start()
  local_mocked_bindings(cuplyr_nvidia_driver_version = function(...) NA_character_)
  warned <- list()

  info <- withCallingHandlers(
    cuplyr_install(source = TRUE, prefix = b$prefix, quiet = TRUE),
    warning = function(w) {
      warned[[length(warned) + 1L]] <<- w
      invokeRestart("muffleWarning")
    }
  )

  expect_true(is.character(info$source_build_path) && !is.na(info$source_build_path))
  expect_false(any(vapply(warned, inherits, logical(1), what = "cuplyr_install_warning")))
})

test_that("a source tree without source_hash.cpp is an install error, before anything is built", {
  b <- m309_source_start()
  expect_true(file.exists(file.path(b$src, "src", "source_hash.cpp")))
  unlink(file.path(b$src, "src", "source_hash.cpp"))

  m309_refused(b$prefix, "source_hash.cpp", fixed = TRUE)

  expect_identical(p183_configure_runs(b$log), 0L)
  expect_true(is.na(cuplyr_backend_info()$source_build_path))
  expect_length(p183_staging_left(b$cache), 0L)
})

# --- the kept log ---------------------------------------------------------------------------------------

test_that("cuplyr_cache_clean(all = TRUE) removes the log of a failed source build and the empty cache", {
  b <- m309_source_start()
  withr::local_envvar(P183_FAIL_CONFIGURE = "1")
  m309_refused(b$prefix, "marker-c7731", fixed = TRUE)
  kept <- file.path(cuplyr_cache_dir(), "source-build-failed.log")
  expect_true(file.exists(kept))

  removed <- cuplyr_cache_clean(all = TRUE, quiet = TRUE)

  expect_false(file.exists(kept))
  expect_true(kept %in% removed)
  expect_false(dir.exists(b$cache))
})

test_that("the default cache_clean() keeps the log of a failed source build", {
  b <- m309_source_start()
  withr::local_envvar(P183_FAIL_CONFIGURE = "1")
  m309_refused(b$prefix, "marker-c7731", fixed = TRUE)
  kept <- file.path(cuplyr_cache_dir(), "source-build-failed.log")
  p179_use_lock(p183_lock(b$hash))

  cuplyr_cache_clean(quiet = TRUE)

  expect_true(file.exists(kept))
})

test_that("a successful source build removes the log an earlier failure left", {
  b <- m309_source_start()
  withr::local_envvar(P183_FAIL_CONFIGURE = "1")
  m309_refused(b$prefix, "marker-c7731", fixed = TRUE)
  kept <- file.path(cuplyr_cache_dir(), "source-build-failed.log")
  expect_true(file.exists(kept))
  withr::local_envvar(P183_FAIL_CONFIGURE = NA)

  info <- p183_install(b$prefix)

  expect_true(is.character(info$source_build_path) && !is.na(info$source_build_path))
  expect_false(file.exists(kept))
})
