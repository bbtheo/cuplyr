# Every report says the same thing the loader says.
#
# cuplyr_backend_info(), check_deps(), verify_installation(), diagnostics(),
# gpu_details() and show_gpu() all report why the GPU backend can't be used,
# and they must agree with the error a GPU call raises: same text, for every
# way the backend can be missing. Each case below runs in a fresh R process
# (the loader's state is per process) that calls every report FIRST, as a
# user's first call in a new session would, and only then a GPU call.
#
# HOME is pointed at the temporary directory that holds the cache (and the
# other paths of the case), so the messages contain it, and
# diagnostics(redact = TRUE) must not show it anywhere: neither in the list it
# returns nor in its JSON.
#
# cuplyr_backend_info() loads nothing: before any load attempt it knows only
# what can be told without loading (nothing installed, no binding for this R,
# the platform, a missing file, another libcudf in the process, a runtime
# library that can't be read). What only a load can show (no driver, an old
# driver, a file that is not a library, an old libstdc++) it reports once a
# load has failed.
#
# The seams replaced in the child are the ones test-parity-180-load.R lists.

# The child: point HOME at `home`, then call every report, has_gpu(), a GPU
# call, and the backend info again.
p180t_child <- function(ns, kit, home) {
  withr::local_envvar(HOME = home)
  info_before <- kit$quiet(ns$cuplyr_backend_info())
  deps <- kit$quiet(ns$check_deps())
  verify <- kit$quiet(ns$verify_installation())
  diag <- kit$quiet(ns$diagnostics(redact = FALSE))
  diag_red <- kit$quiet(ns$diagnostics(redact = TRUE))
  diag_json <- kit$quiet(ns$diagnostics(redact = TRUE, format = "json"))
  details <- kit$quiet(ns$gpu_details())
  show <- kit$quiet(ns$show_gpu())
  gpu <- kit$quiet(ns$has_gpu())
  req <- kit$catch(ns$cuplyr_require_backend())
  info_after <- kit$quiet(ns$cuplyr_backend_info())
  binding <- Filter(function(ch) grepl("binding", ch$name, ignore.case = TRUE),
                    if (is.list(deps$value)) deps$value$checks else list())
  list(
    info_before = unclass(info_before$value), info_after = unclass(info_after$value),
    printed = utils::capture.output(print(info_after$value)),
    info_warnings = c(info_before$warnings, info_after$warnings),
    deps = deps, binding = binding, verify = verify, diag = diag, diag_red = diag_red,
    diag_json = diag_json, details = details, show = show, gpu = gpu, req = req
  )
}

# Run the child on the lock, cache and binding of `m` (`...` goes to p180_run()),
# with HOME the directory that holds them, and check every report against the
# loader's error: its `class`, and the texts of `fix` in its message. `preload`:
# the problem is known before anything is loaded.
p180t_check <- function(m, class, preload, fix, ...) {
  res <- p180_run(p180t_child, m, args = list(home = m$root), ...)

  # the loader: the case's class, a message that names the fix
  p180_expect_refused(res, class, fix)
  msg <- res$req$message

  # cuplyr_backend_info(): what stands in the way, the loader's own text, without a warning
  expect_length(res$info_warnings, 0L)
  expect_identical(res$info_after$binding_error, msg, label = "binding_error after the call")
  expect_true(is.na(res$info_after$loaded_binding), label = "loaded_binding")
  expect_identical(res$info_before$binding_error, if (preload) msg else NA_character_,
                   label = "binding_error before any load")

  # check_deps(): a failed GPU binding check with the loader's message
  expect_length(res$binding, 1L)
  expect_identical(res$binding[[1]]$ok, FALSE, label = "check_deps() binding ok")
  expect_identical(res$binding[[1]]$message, msg, label = "check_deps() binding message")

  expect_false(isTRUE(res$verify$value$ok), label = "verify_installation() ok")
  expect_identical(res$details$value$available, FALSE, label = "gpu_details() available")
  expect_identical(res$details$value$backend_error, msg, label = "gpu_details() backend_error")
  expect_identical(res$diag$value$gpu$backend_error, msg, label = "diagnostics()$gpu$backend_error")

  # what each report prints
  printed <- list(`print(cuplyr_backend_info())` = res$printed, `check_deps()` = res$deps$output,
                  `verify_installation()` = res$verify$output, `show_gpu()` = res$show$output,
                  `diagnostics()` = res$diag$output)
  for (report in names(printed)) {
    expect_match(paste(printed[[report]], collapse = "\n"), msg, fixed = TRUE, label = paste(report, "output"))
  }

  # diagnostics(redact = TRUE): HOME nowhere, in any field, list or JSON; the fix still there
  json <- paste(res$diag_json$output, collapse = "\n")
  redacted <- list(list = res$diag_red$value, text = res$diag_red$output, json = json,
                   `list with format = "json"` = res$diag_json$value)
  for (form in names(redacted)) {
    strings <- as.character(unlist(redacted[[form]], use.names = FALSE))
    expect_identical(grep(m$root, strings, fixed = TRUE, value = TRUE), character(),
                     label = paste("HOME in diagnostics(redact = TRUE):", form))
  }
  red_error <- res$diag_red$value$gpu$backend_error
  expect_true(is.character(red_error) && length(red_error) == 1L,
              label = "redacted gpu$backend_error is a string")
  for (text in fix) {
    expect_match(json, text, fixed = TRUE, label = "the fix in the redacted JSON")
    expect_match(red_error, text, fixed = TRUE, label = "the fix in the redacted backend_error")
  }
}

# --- what is known before loading ---------------------------------------------------

test_that("nothing installed: every report says to run cuplyr_install(), as the loader does", {
  p180t_check(p180_managed(install = FALSE), "cuplyr_error_backend_not_installed", preload = TRUE,
              fix = c("cuplyr_install()", "about 455 MB"))
})

test_that("no binding for this R: every report names the R version, as the loader does", {
  p180t_check(p180_managed(install = FALSE, r_versions = c("4.0", "4.1")),
              "cuplyr_error_backend_r_version", preload = TRUE,
              fix = c(paste0("R ", p179_r_minor()), "4.1"))
})

test_that("an unsupported platform: every report names what is supported, as the loader does", {
  p180t_check(p180_managed(install = FALSE), "cuplyr_error_backend_platform", preload = TRUE,
              mocks = list(cuplyr_platform = function() list(os = "Darwin", arch = "arm64", glibc = NA_character_)),
              fix = c("Linux", "x86_64", "2.28"))
})

test_that("a CUPLYR_BINDING that does not exist: every report names the variable, as the loader does", {
  m <- p180_managed(install = FALSE)
  p180t_check(m, "cuplyr_error_backend_corrupt", preload = TRUE, fix = "CUPLYR_BINDING",
              env = c(CUPLYR_BINDING = file.path(m$root, "no-such-dir", "cuplyr.so")), package_binding = TRUE)
})

test_that("another libcudf in the process: every report names it, as the loader does", {
  m <- p180_managed()
  p180t_check(m, "cuplyr_error_backend_libcudf_conflict", preload = TRUE,
              mocks = list(loaded_libcudf_path = p180_constant(file.path(m$root, "venv", "lib", "libcudf.so"))),
              fix = c("libcudf.so", "Restart R"))
})

test_that("a runtime library that can't be read: every report says to audit and reinstall, as the loader does", {
  p180t_check(p180_managed(empty_libs = "librmm.so"), "cuplyr_error_backend_corrupt", preload = TRUE,
              fix = c("librmm.so", "cuplyr_runtime_audit()", "cuplyr_install(reinstall = TRUE)"))
})

test_that("a runtime library that can't be opened: no warning, and every report names the file, as the loader does", {
  m <- p180_managed(empty_libs = "librmm.so")
  lib <- file.path(m$runtime, "lib", "librmm.so")
  Sys.chmod(lib, "000")
  skip_if(file.access(lib, 4L) == 0L, "a mode-000 file is readable here (running as root)")
  p180t_check(m, "cuplyr_error_backend_corrupt", preload = TRUE,
              fix = c("librmm.so", "cuplyr_runtime_audit()", "cuplyr_install(reinstall = TRUE)"))
})

# --- what only a load shows ------------------------------------------------------------

test_that("a driver that reports no CUDA version after the binding loaded: every report says to install the driver, as the loader does", {
  # The CUDA 13 runtime libraries load without libcuda.so.1 and look for the
  # driver on first use, so a machine without a driver (or with only a stub)
  # loads the binding and then gets driver version 0.
  p180t_check(p180_managed(p180_fake_binding(driver = 0L)), "cuplyr_error_backend_no_driver",
              preload = FALSE, fix = c("NVIDIA driver", "--gpus all"))
})

test_that("no NVIDIA driver: every report names libcuda.so.1, as the loader does", {
  dyn_load <- function(path, ...) {
    stop(sprintf(paste0("unable to load shared object '%s':\n",
                        "  libcuda.so.1: cannot open shared object file: No such file or directory"),
                 path), call. = FALSE)
  }
  p180t_check(p180_managed(), "cuplyr_error_backend_no_driver", preload = FALSE,
              mocks = list(cuplyr_dyn_load = dyn_load), fix = c("libcuda.so.1", "NVIDIA driver"))
})

test_that("a driver too old: every report gives the versions, as the loader does", {
  p180t_check(p180_managed(p180_fake_binding(driver = 12080L)), "cuplyr_error_backend_old_driver",
              preload = FALSE, fix = c("12.8", "580.65.06"))
})

test_that("an installed binding that is not a library: every report says to audit and reinstall, as the loader does", {
  p180t_check(p180_managed(), "cuplyr_error_backend_corrupt", preload = FALSE,
              fix = c("cuplyr_runtime_audit()", "cuplyr_install(reinstall = TRUE)"))
})

test_that("an old libstdc++: every report names LD_LIBRARY_PATH, as the loader does", {
  dyn_load <- function(path, ...) {
    stop(sprintf(paste0("unable to load shared object '%s':\n",
                        "  /opt/old/lib/libstdc++.so.6: version `GLIBCXX_3.4.32' not found ",
                        "(required by %s)"), path, path), call. = FALSE)
  }
  p180t_check(p180_managed(), "cuplyr_error_backend_system_library", preload = FALSE,
              mocks = list(cuplyr_dyn_load = dyn_load), fix = c("libstdc++", "LD_LIBRARY_PATH"))
})

# --- a usable binding ---------------------------------------------------------------------

test_that("a binding that loads: every report names the same source and file, and no problem", {
  so <- p180_fake_binding()
  m <- p180_managed(install = FALSE)

  res <- p180_run(function(ns, kit, home) {
    withr::local_envvar(HOME = home)
    utils::capture.output({
      deps <- ns$check_deps()
      verify <- ns$verify_installation()
      diag <- ns$diagnostics(redact = FALSE)
    })
    binding <- Filter(function(ch) grepl("binding", ch$name, ignore.case = TRUE), deps$checks)
    list(info = unclass(ns$cuplyr_backend_info()), binding = binding,
         verify_source = verify$binding_source, diag_source = diag$binding_source,
         diag_path = diag$cuplyr_so_path)
  }, m, args = list(home = m$root), env = c(CUPLYR_BINDING = so), package_binding = TRUE)

  expect_identical(res$info$binding_source, "CUPLYR_BINDING")
  expect_true(is.na(res$info$binding_error))
  expect_identical(normalizePath(res$info$loaded_binding), normalizePath(so))
  expect_length(res$binding, 1L)
  expect_true(isTRUE(res$binding[[1]]$ok))
  expect_match(res$binding[[1]]$message, "CUPLYR_BINDING", fixed = TRUE)
  expect_identical(res$verify_source, "CUPLYR_BINDING")
  expect_identical(res$diag_source, "CUPLYR_BINDING")
  expect_identical(normalizePath(res$diag_path), normalizePath(so))
})
