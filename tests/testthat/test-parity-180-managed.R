# Loading a managed runtime, each case in a fresh R process (p180_run()) with a
# runtime laid out as cuplyr_install() leaves it, small libraries built with cc,
# and a fake binding that registers the manifest's routines and reports the
# versions given. No GPU: the switch is on, which skips the backend set-up (the
# fake routines return NULL).

# The managed runtime supports Linux on x86_64 only; the fixtures compile fake ELF libraries.
p180m_skip_unless_supported <- function() {
  p <- cuplyr_platform()
  testthat::skip_if_not(identical(p$os, "Linux") && p$arch %in% c("x86_64", "amd64"),
                        "the managed runtime supports Linux x86_64 only")
}

p180m_fake_binding <- function(..., env = parent.frame()) {
  p180m_skip_unless_supported()
  p180_fake_binding(..., env = env)
}

p180m_run <- function(func = p180_require, m, ...) {
  p180_run(func, m, ..., env = c(CUPLYR_DISABLE_GPU = "true"))
}

# Libraries for runtime/lib: libaaa_top.so needs libzzz_dep.so, so a load in file
# name order would fail.
p180m_libs <- function(env = parent.frame()) {
  p180m_skip_unless_supported()
  dir <- withr::local_tempdir("p180m-libs-", .local_envir = env)
  p179_cc(file.path(dir, "libzzz_dep.so"), "libzzz_dep.so", code = "int zzz_dep(void) { return 1; }")
  p179_cc(file.path(dir, "libaaa_top.so"), "libaaa_top.so",
          code = "extern int zzz_dep(void); int aaa_top(void) { return zzz_dep(); }",
          needed = "libzzz_dep.so", libdir = dir)
  list(libaaa_top.so = file.path(dir, "libaaa_top.so"), libzzz_dep.so = file.path(dir, "libzzz_dep.so"))
}

# A runtime whose lib/ holds a libcudf.so (a small library named so), which the
# loader maps into the process as it would the real one.
p180m_cudf_libs <- function(env = parent.frame()) {
  p180m_skip_unless_supported()
  dir <- withr::local_tempdir("p180m-cudf-", .local_envir = env)
  list(libcudf.so = p179_cc(file.path(dir, "libcudf.so"), "libcudf.so",
                            code = "int cudf_fake(void) { return 1; }"))
}

# The real dyn.load in a child, noting what it was asked; returns a function
# that gives the calls.
p180m_record <- function(ns) {
  calls <- list()
  real <- ns$cuplyr_dyn_load
  testthat::local_mocked_bindings(
    cuplyr_dyn_load = function(path, local = TRUE) {
      calls[[length(calls) + 1L]] <<- list(file = basename(path), local = local)
      real(path, local)
    },
    .package = "cuplyr",
    .env = parent.frame()
  )
  function() calls
}

test_that("the runtime's libraries load first, in dependency order and local, then the binding with local = FALSE", {
  res <- p180m_run(function(ns, kit, record) {
    calls <- record(ns)
    req <- kit$catch(ns$cuplyr_require_backend())
    list(req = req, calls = calls(), source = ns$.cuplyr_binding$source, path = ns$.cuplyr_binding$path)
  }, p180_managed(p180m_fake_binding(), p180m_libs()), args = list(record = p180m_record))

  expect_null(res$req)
  files <- vapply(res$calls, `[[`, "", "file")
  locals <- vapply(res$calls, `[[`, NA, "local")
  expect_identical(files, c("libzzz_dep.so", "libaaa_top.so", "cuplyr.so"))
  expect_identical(locals, c(TRUE, TRUE, FALSE))
  expect_identical(res$source, "managed")
  expect_match(res$path, "cuplyr.so", fixed = TRUE)
})

test_that("a library of the runtime that is already loaded in the process is not loaded again", {
  m <- p180_managed(p180m_fake_binding(), p180m_libs())

  res <- p180m_run(function(ns, kit, record, runtime) {
    # a second dyn.load() of a path unloads the first: the loader must skip it
    dep <- file.path(runtime, "lib", "libzzz_dep.so")
    dyn.load(dep, local = TRUE, now = TRUE)
    calls <- record(ns)
    req <- kit$catch(ns$cuplyr_require_backend())
    paths <- vapply(unclass(getLoadedDLLs()), function(d) unclass(d)[["path"]], "")
    list(req = req, calls = calls(), kept = normalizePath(dep) %in% normalizePath(paths))
  }, m, args = list(record = p180m_record, runtime = m$runtime))

  expect_null(res$req)
  files <- vapply(res$calls, `[[`, "", "file")
  expect_identical(files, c("libaaa_top.so", "cuplyr.so"))
  expect_true(res$kept)
})

test_that("a managed binding built for another libcudf than the lock pins is corrupt, with the audit advice", {
  res <- p180m_run(m = p180_managed(p180m_fake_binding(libcudf = "26.8.0")))
  p180_expect_refused(res, "cuplyr_error_backend_corrupt", "26.8", "26.10",
                      "cuplyr_runtime_audit()", "cuplyr_install(reinstall = TRUE)")
})

test_that("a driver that reports no CUDA version is a missing driver", {
  res <- p180m_run(m = p180_managed(p180m_fake_binding(driver = 0L)))
  p180_expect_refused(res, "cuplyr_error_backend_no_driver", "NVIDIA driver", "580.65.06")
})

test_that("a managed binding built for another R minor says to audit and reinstall", {
  res <- p180m_run(m = p180_managed(p180m_fake_binding(r = "4.1.3")))
  p180_expect_refused(res, "cuplyr_error_backend_r_version", "R 4.1", paste0("R ", p179_r_minor()),
                      "cuplyr_install(reinstall = TRUE)")
})

test_that("the binding counts as loaded only after the set-up ran; a failed set-up is done again by the next call", {
  res <- p180m_run(function(ns, kit) {
    first <- testthat::with_mocked_bindings(
      kit$catch(ns$cuplyr_require_backend()),
      cuplyr_backend_setup = function() stop("interrupted in the set-up"),
      .package = "cuplyr"
    )
    mid <- ns$.cuplyr_binding$loaded
    second <- kit$catch(ns$cuplyr_require_backend())
    sym <- get("_cuplyr_gpu_driver_version", envir = ns$.cuplyr_native)
    list(first = first, mid = mid, second = second, loaded = ns$.cuplyr_binding$loaded,
         plain = !bindingIsActive("_cuplyr_gpu_driver_version", ns$.cuplyr_native),
         class = class(sym))
  }, p180_managed(p180m_fake_binding()))

  expect_match(res$first$message, "interrupted in the set-up", fixed = TRUE)
  expect_false(isTRUE(res$mid))
  expect_null(res$second)
  expect_true(res$loaded)
  # the routines keep the class R registered them with
  expect_true(res$plain)
  expect_true(all(c("CallRoutine", "NativeSymbolInfo") %in% res$class))
})

test_that("a library that needs a driver function the driver lacks is an old driver, kept for the session", {
  res <- p180m_run(function(ns, kit) {
    calls <- 0L
    testthat::local_mocked_bindings(
      cuplyr_dyn_load = function(path, local = TRUE) {
        calls <<- calls + 1L
        stop(sprintf("unable to load shared object '%s':\n  %s: undefined symbol: cuKernelGetName",
                     path, path), call. = FALSE)
      },
      cuplyr_nvidia_driver_version = function() "535.104.05",
      .package = "cuplyr"
    )
    req <- kit$catch(ns$cuplyr_require_backend())
    first <- calls
    again <- kit$catch(ns$cuplyr_require_backend())
    list(req = req, again = again, first = first, calls = calls, gpu = kit$quiet(ns$has_gpu()))
  }, p180_managed(p180m_fake_binding()))

  p180_expect_refused(res, "cuplyr_error_backend_old_driver",
                      "cuKernelGetName", "535.104.05", "580.65.06", "CUDA 13.3",
                      not = "cuplyr_runtime_audit")
  expect_identical(res$again$class, res$req$class)
  expect_identical(res$calls, res$first)
})

test_that("a package binding built for another CUDA than the lock's is not told the lock's minimum driver", {
  fake <- p180m_fake_binding(driver = 0L, cuda = "12.8")
  res <- p180m_run(m = p180_managed(install = FALSE),
                   mocks = list(cuplyr_package_binding_path = p180_constant(fake)))
  p180_expect_refused(res, "cuplyr_error_backend_no_driver", "Install the NVIDIA driver",
                      not = "580.65.06")
})

test_that("unloading frees the staging buffers whenever the routines are plain, and loads nothing before", {
  res <- p180m_run(function(ns, kit, record) {
    calls <- record(ns)
    released <- 0L
    testthat::local_mocked_bindings(
      gpu_transfer_release_staging = function() {
        released <<- released + 1L
        invisible(0)
      },
      .package = "cuplyr"
    )
    ns$.onUnload("")
    before <- list(calls = length(calls()), released = released)
    # the set-up fails after the routines were made plain: `loaded` stays FALSE,
    # but wrappers called now reach the binding (and may make staging buffers)
    failed <- testthat::with_mocked_bindings(
      kit$catch(ns$cuplyr_require_backend()),
      cuplyr_backend_setup = function() stop("interrupted in the set-up"),
      .package = "cuplyr"
    )
    ns$.onUnload("")
    list(before = before, failed = failed, loaded = ns$.cuplyr_binding$loaded, released = released)
  }, p180_managed(p180m_fake_binding()), args = list(record = p180m_record))

  expect_identical(res$before$calls, 0L)
  expect_identical(res$before$released, 0L)
  expect_match(res$failed$message, "interrupted in the set-up", fixed = TRUE)
  expect_false(isTRUE(res$loaded))
  expect_identical(res$released, 1L)
})

# --- what the reports say on a managed runtime -------------------------------------

test_that("check_deps() loads the binding before it checks libcudf, so a first call reports the managed runtime", {
  m <- p180_managed(p180m_fake_binding(), p180m_cudf_libs())

  res <- p180m_run(function(ns, kit) {
    # nothing that would find another libcudf: only the one cuplyr loads counts
    withr::local_envvar(CONDA_PREFIX = NA, CUDF_HOME = NA, PIXI_PROJECT_ROOT = NA,
                        CUDA_HOME = NA)
    withr::local_dir(tempdir())
    first <- ns$.cuplyr_binding$loaded
    utils::capture.output(r1 <- ns$check_deps())
    utils::capture.output(r2 <- ns$check_deps())
    list(first = first, r1 = r1, r2 = r2)
  }, m)

  expect_false(isTRUE(res$first))
  for (r in list(res$r1, res$r2)) {
    expect_identical(names(r$checks),
                     c("driver", "cuda", "cudf", "r_version", "r_packages", "binding", "gpu"))
    expect_true(isTRUE(r$checks$binding$ok))
    expect_match(r$checks$binding$message, "managed", fixed = TRUE)
    expect_true(isTRUE(r$checks$cudf$ok), info = r$checks$cudf$message)
    expect_match(r$checks$cudf$message, "libcudf loaded by cuplyr from the managed runtime",
                 fixed = TRUE)
    expect_match(r$checks$cudf$message, file.path(m$runtime, "lib", "libcudf.so"), fixed = TRUE)
    expect_match(r$checks$cudf$message, "(libcudf 26.10.2)", fixed = TRUE)
    expect_identical(r$checks$cudf$version, "26.10.2")
    # the managed runtime needs no toolkit: not evaluated, not a failure
    expect_true(is.na(r$checks$cuda$ok))
    expect_match(r$checks$cuda$message, "not needed", fixed = TRUE)
  }
})

test_that("diagnostics() loads the binding before it reads the loaded libcudf, so a first call has its version", {
  m <- p180_managed(p180m_fake_binding(), p180m_cudf_libs())

  res <- p180m_run(function(ns, kit) {
    first <- ns$.cuplyr_binding$loaded
    utils::capture.output(info <- ns$diagnostics(redact = FALSE))
    list(first = first, info = info[c("libcudf_path", "libcudf_loaded_version", "binding_source")])
  }, m)

  expect_false(isTRUE(res$first))
  expect_identical(res$info$binding_source, "managed")
  expect_identical(normalizePath(res$info$libcudf_path),
                   normalizePath(file.path(m$runtime, "lib", "libcudf.so")))
  expect_identical(res$info$libcudf_loaded_version, "26.10.2")
})

test_that("cuplyr_backend_info() and show_gpu() say what is missing, and stop saying it once it is installed", {
  m <- p180_managed(p180m_fake_binding())
  staged <- file.path(m$root, "staged")
  file.rename(m$cache, staged)

  res <- p180m_run(function(ns, kit, staged, cache) {
    # the switch off: has_gpu() and show_gpu() try the backend
    withr::local_envvar(CUPLYR_DISABLE_GPU = NA)
    gpu <- kit$quiet(ns$has_gpu())
    shown <- utils::capture.output(ns$show_gpu())
    details <- ns$gpu_details()
    before <- ns$cuplyr_backend_info()
    # what cuplyr_install() lays out, during the session
    file.rename(staged, cache)
    after <- ns$cuplyr_backend_info()
    list(gpu = gpu, shown = shown, details = details, before = unclass(before), after = unclass(after),
         printed = utils::capture.output(print(after)), loaded = ns$.cuplyr_binding$loaded,
         dlls = kit$dlls())
  }, m, args = list(staged = staged, cache = m$cache))

  # has_gpu() is silent; show_gpu() and gpu_details() give the loader's reason
  expect_false(res$gpu$value)
  expect_length(c(res$gpu$output, res$gpu$messages, res$gpu$warnings), 0L)
  shown <- paste(res$shown, collapse = "\n")
  expect_match(shown, "No GPU available", fixed = TRUE)
  expect_match(shown, "cuplyr_install()", fixed = TRUE)
  expect_no_match(shown, "CUDA drivers not installed", fixed = TRUE)
  expect_false(res$details$available)
  expect_match(res$details$backend_error, "not installed", fixed = TRUE)

  expect_false(res$before$runtime_installed)
  expect_true(is.na(res$before$binding_source))
  expect_match(res$before$binding_error, "cuplyr_install()", fixed = TRUE)

  # installed: the next load would use it, and nothing is reported missing
  expect_true(res$after$runtime_installed)
  expect_true(res$after$binding_installed)
  expect_identical(res$after$binding_source, "managed")
  expect_true(is.na(res$after$binding_error))
  expect_true(is.na(res$after$loaded_binding))
  expect_no_match(paste(res$printed, collapse = "\n"), "problem:", fixed = TRUE)
  # and nothing was loaded to find that out
  expect_false(isTRUE(res$loaded))
  expect_length(res$dlls, 0L)
})

test_that("a package binding the driver is too old for is an old driver, with the lock's minimum for its CUDA", {
  fake <- p180m_fake_binding(driver = 12080L, cuda = "13.3")
  res <- p180m_run(function(ns, kit) {
    list(req = kit$catch(ns$cuplyr_require_backend()), gpu = kit$quiet(ns$has_gpu()),
         again = kit$catch(ns$cuplyr_require_backend()))
  }, p180_managed(install = FALSE), mocks = list(cuplyr_package_binding_path = p180_constant(fake)))

  p180_expect_refused(res, "cuplyr_error_backend_old_driver", "it supports CUDA 12.8", "needs CUDA 13",
                      "driver 580.65.06 or newer", "Update the NVIDIA driver")
  expect_identical(res$again$class, res$req$class)
})

test_that("a package binding that loads reads no runtime lock", {
  fake <- p180m_fake_binding()
  res <- p180m_run(function(ns, kit) {
    reads <- 0L
    real <- ns$cuplyr_runtime_lock
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock = function(...) {
        reads <<- reads + 1L
        real(...)
      },
      .package = "cuplyr"
    )
    req <- kit$catch(ns$cuplyr_require_backend())
    list(req = req, reads = reads, source = ns$.cuplyr_binding$source)
  }, p180_managed(install = FALSE), mocks = list(cuplyr_package_binding_path = p180_constant(fake)))

  expect_null(res$req)
  expect_identical(res$source, "package")
  expect_identical(res$reads, 0L)
})
