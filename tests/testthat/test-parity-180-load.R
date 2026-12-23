# The GPU backend loads on first use, and every way it can be missing gives a
# message that names the fix.
#
# Loading the namespace (.onLoad) loads no native code, creates no directory and
# uses no network. The first call that needs the binding runs
# cuplyr_require_backend(), which loads the first complete binding of
#   1. CUPLYR_BINDING,
#   2. binding/cuplyr.so in the package (cuplyr_package_binding_path()),
#   3. the managed runtime of the package's lock (what cuplyr_install() lays out
#      under CUPLYR_CACHE_DIR),
# checks it and caches every routine, so that later calls cost what a call
# through a plain symbol costs. Each failure is a classed error (all inherit
# cuplyr_binding_error) whose message names the fix, and has_gpu() is FALSE
# without a word.
#
# The loader's state is per process and this session already has its binding, so
# every case runs in a fresh R process: p180_run() (helper-parity-180.R), with
# the lock, cache and binding of p180_managed(). The seams the tests replace:
#   cuplyr_runtime_lock_dir()      the lock directory
#   cuplyr_package_binding_path()  the in-package binding ("" = none); under
#                                  load_all it is the tree's inst/binding/cuplyr.so
#   cuplyr_platform()              list(os, arch, glibc)
#   cuplyr_dyn_load(path, ...)     the loader's dyn.load()
#   loaded_libcudf_path()          the libcudf already mapped into the process
# Fake bindings are compiled with cc where a real ELF library is needed; nothing
# touches the network.

# --- loading on first use ------------------------------------------------------------

test_that("loading the namespace loads no native code; the first call loads the binding and caches every routine", {
  skip_if_no_gpu()
  dev <- built_binding()
  cache <- file.path(withr::local_tempdir("p180-"), "cache")

  res <- p180_run(function(ns, kit, cache) {
    before <- list(dlls = kit$dlls(), libcudf = ns$loaded_libcudf_path(), cache = dir.exists(cache))
    gpu <- ns$has_gpu()
    native <- get(".cuplyr_native", envir = ns)
    m <- ns$cuplyr_read_manifest()
    active <- vapply(m$symbol, function(s) {
      exists(s, envir = native, inherits = FALSE) && bindingIsActive(s, native)
    }, NA)
    classes <- vapply(m$symbol, function(s) {
      exists(s, envir = native, inherits = FALSE) &&
        inherits(get(s, envir = native), "NativeSymbolInfo")
    }, NA)
    n <- nrow(dplyr::collect(ns$tbl_gpu(data.frame(x = 1:3))))
    list(before = before, gpu = gpu, after = kit$dlls(), active = active, classes = classes,
         n = n, source = ns$cuplyr_backend_info()$binding_source, cache = dir.exists(cache))
  }, args = list(cache = cache), env = c(CUPLYR_BINDING = dev, CUPLYR_CACHE_DIR = cache),
  package_binding = TRUE)

  expect_length(res$before$dlls, 0L)
  expect_true(is.na(res$before$libcudf), label = "no libcudf mapped after loading the namespace")
  expect_false(res$before$cache)
  expect_true(res$gpu)
  expect_identical(normalizePath(res$after), dev)
  # after the first call a wrapper reads a plain NativeSymbolInfo: no per-call cost
  expect_false(any(res$active), label = "an active binding left in .cuplyr_native after the load")
  expect_true(all(res$classes), label = "every routine is cached as its NativeSymbolInfo")
  expect_identical(res$n, 3L)
  expect_identical(res$source, "CUPLYR_BINDING")
  expect_false(res$cache, label = "the cache directory was created")
})

test_that("with the GPU switched off, has_gpu() is FALSE and loads nothing", {
  res <- p180_run(function(ns, kit) list(gpu = kit$quiet(ns$has_gpu()), dlls = kit$dlls()),
                  env = c(CUPLYR_BINDING = built_binding(), CUPLYR_DISABLE_GPU = "true"),
                  package_binding = TRUE)

  expect_false(res$gpu$value)
  expect_length(res$dlls, 0L)
  expect_length(c(res$gpu$output, res$gpu$messages, res$gpu$warnings), 0L)
})

# --- not installed ---------------------------------------------------------------------

test_that("with nothing installed, has_gpu() is FALSE, nothing loads or is written, and GPU calls say to run cuplyr_install()", {
  m <- p180_managed(install = FALSE)

  res <- p180_run(function(ns, kit, cache) {
    gpu <- kit$quiet(ns$has_gpu())
    req <- kit$catch(ns$cuplyr_require_backend())
    again <- kit$catch(ns$cuplyr_require_backend())
    verb <- kit$catch(dplyr::collect(ns$tbl_gpu(data.frame(x = 1:3))))
    attach <- kit$quiet(ns$.onAttach(dirname(getNamespaceInfo(ns, "path")), "cuplyr"))
    info <- ns$cuplyr_backend_info()
    list(gpu = gpu, req = req, again = again, verb = verb, attach = attach,
         dlls = kit$dlls(), libcudf = ns$loaded_libcudf_path(), cache = dir.exists(cache),
         source = info$binding_source, error = info$binding_error)
  }, m, args = list(cache = m$cache))

  p180_expect_refused(res, "cuplyr_error_backend_not_installed",
                      "not installed", "cuplyr_install()", "about 455 MB")
  expect_identical(res$again, res$req)

  # a GPU verb says the same, with the same class
  p180_expect_problem(res$verb, c("cuplyr_error_backend_not_installed", "cuplyr_binding_error"), "cuplyr_install()")

  # library(cuplyr) says what to do instead of failing
  expect_false(inherits(res$attach$value, "p180_error"))
  expect_match(paste(res$attach$messages, collapse = "\n"), "cuplyr_install()", fixed = TRUE)

  expect_length(res$dlls, 0L)
  expect_true(is.na(res$libcudf))
  expect_false(res$cache, label = "the cache directory was created")
  expect_true(is.na(res$source))
  expect_match(res$error, "cuplyr_install()", fixed = TRUE)
})

test_that("a runtime without a complete binding counts as not installed", {
  res <- p180_run(m = p180_managed(binding_complete = FALSE))
  p180_expect_refused(res, "cuplyr_error_backend_not_installed", "cuplyr_install()")
  expect_length(res$dlls, 0L)
})

test_that("check_deps(), verify_installation() and diagnostics() say the runtime is not installed and how to get it", {
  res <- p180_run(function(ns, kit) {
    deps <- kit$quiet(ns$check_deps())
    verify <- kit$quiet(ns$verify_installation())
    diag <- kit$quiet(ns$diagnostics(redact = FALSE))
    binding <- Filter(function(ch) grepl("binding", ch$name, ignore.case = TRUE), deps$value$checks)
    list(deps_out = deps$output, binding = binding, verify_ok = verify$value$ok,
         verify_out = verify$output, diag_out = diag$output)
  }, p180_managed(install = FALSE))

  expect_length(res$binding, 1L)
  expect_false(isTRUE(res$binding[[1]]$ok))
  expect_false(res$verify_ok)
  for (said in list(res$binding[[1]]$message, res$deps_out, res$verify_out, res$diag_out)) {
    expect_match(paste(said, collapse = "\n"), "cuplyr_install()", fixed = TRUE)
  }
})

# --- wrong R version, unsupported platform ------------------------------------------------

test_that("an R version with no published binding, or an unsupported platform, is named, and nothing loads", {
  minor <- p180_run(m = p180_managed(install = FALSE, r_versions = c("4.0", "4.1")))
  p180_expect_refused(minor, "cuplyr_error_backend_r_version", paste0("R ", p179_r_minor()), "4.1")
  expect_length(minor$dlls, 0L)

  m <- p180_managed(install = FALSE)
  os <- p180_run(m = m, mocks = list(
    cuplyr_platform = function() list(os = "Darwin", arch = "arm64", glibc = NA_character_)
  ))
  p180_expect_refused(os, "cuplyr_error_backend_platform", "Linux")
  expect_length(os$dlls, 0L)

  glibc <- p180_run(m = m, mocks = list(
    cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.17")
  ))
  p180_expect_refused(glibc, "cuplyr_error_backend_platform", "2.28", "2.17")
  expect_length(glibc$dlls, 0L)
})

test_that("a binding built for another R version is refused and the message names both versions", {
  res <- p180_run(env = c(CUPLYR_BINDING = p180_fake_binding(r = "4.1.3")), package_binding = TRUE)
  p180_expect_refused(res, "cuplyr_error_backend_r_version", "4.1", p179_r_minor())
})

# --- driver ----------------------------------------------------------------------------

test_that("a missing NVIDIA driver (libcuda.so.1) is named, and the error is kept instead of loading again", {
  res <- p180_run(function(ns, kit) {
    calls <- 0L
    testthat::local_mocked_bindings(
      cuplyr_dyn_load = function(path, ...) {
        calls <<- calls + 1L
        stop(sprintf(paste0("unable to load shared object '%s':\n",
                            "  libcuda.so.1: cannot open shared object file: No such file or directory"),
                     path), call. = FALSE)
      },
      .package = "cuplyr"
    )
    req <- kit$catch(ns$cuplyr_require_backend())
    first <- calls
    again <- kit$catch(ns$cuplyr_require_backend())
    gpu <- kit$quiet(ns$has_gpu())
    list(req = req, again = again, first = first, calls = calls, gpu = gpu)
  }, p180_managed())

  p180_expect_refused(res, "cuplyr_error_backend_no_driver", "libcuda.so.1", "NVIDIA driver")
  expect_gte(res$first, 1L)
  expect_identical(res$calls, res$first)
  p180_expect_problem(res$again, c("cuplyr_error_backend_no_driver", "cuplyr_binding_error"))
})

test_that("a driver too old for the runtime's CUDA gives the version found and the one needed", {
  res <- p180_run(m = p180_managed(p180_fake_binding(driver = 12080L)))
  p180_expect_refused(res, "cuplyr_error_backend_old_driver", "12.8", "580.65.06")
})

# --- corrupt or mismatched files ---------------------------------------------------------

test_that("an installed binding that is not a library says to audit and reinstall", {
  res <- p180_run(function(ns, kit) {
    list(req = kit$catch(ns$cuplyr_require_backend()), gpu = kit$quiet(ns$has_gpu()),
         again = kit$catch(ns$gpu_is_available()), dlls = kit$dlls())
  }, p180_managed())

  p180_expect_refused(res, "cuplyr_error_backend_corrupt",
                      "cuplyr_runtime_audit()", "cuplyr_install(reinstall = TRUE)")
  p180_expect_problem(res$again, c("cuplyr_error_backend_corrupt", "cuplyr_binding_error"))
  expect_length(res$dlls, 0L)
})

test_that("an installed binding whose routines differ from the package's is refused, with the same advice", {
  res <- p180_run(function(ns, kit) {
    list(req = kit$catch(ns$cuplyr_require_backend()), gpu = kit$quiet(ns$has_gpu()),
         wrapper = kit$catch(ns$gpu_is_available()))
  }, p180_managed(p180_fake_binding(drop = "_cuplyr_gpu_info")))

  p180_expect_refused(res, "cuplyr_error_backend_corrupt", "_cuplyr_gpu_info", "cuplyr_runtime_audit()")
  p180_expect_problem(res$wrapper, c("cuplyr_error_backend_corrupt", "cuplyr_binding_error"))
})

test_that("a CUPLYR_BINDING that is not a library is refused by path, with no fallback", {
  m <- p180_managed()
  bad <- file.path(m$root, "cuplyr.so")
  writeLines("this is not a shared library", bad)

  res <- p180_run(m = m, env = c(CUPLYR_BINDING = bad), package_binding = TRUE)

  p180_expect_refused(res, "cuplyr_error_backend_corrupt", bad, "CUPLYR_BINDING")
  expect_length(res$dlls, 0L)
})

test_that("a system library too old for the binding (GLIBCXX) is named with LD_LIBRARY_PATH", {
  res <- p180_run(m = p180_managed(), mocks = list(cuplyr_dyn_load = function(path, ...) {
    stop(sprintf(paste0("unable to load shared object '%s':\n",
                        "  /opt/old/lib/libstdc++.so.6: version `GLIBCXX_3.4.32' not found ",
                        "(required by %s)"), path, path), call. = FALSE)
  }))
  p180_expect_refused(res, "cuplyr_error_backend_system_library", "libstdc++", "LD_LIBRARY_PATH")
})

# --- another libcudf in the process ------------------------------------------------------

test_that("another libcudf already loaded in the process is refused before anything loads", {
  other <- "/opt/venv/lib/python3.12/site-packages/libcudf/lib64/libcudf.so"
  res <- p180_run(m = p180_managed(), mocks = list(loaded_libcudf_path = p180_constant(other)))

  # the installed binding is not a library: had it been loaded, this would be "corrupt"
  p180_expect_refused(res, "cuplyr_error_backend_libcudf_conflict", other)
  expect_length(res$dlls, 0L)
})

# --- the order of the sources ---------------------------------------------------------------

test_that("the package's own binding comes before the managed runtime", {
  skip_if_no_gpu()
  skip_if_no_source_tree()
  built <- file.path(cuplyr_source_root(), "inst", "binding", "cuplyr.so")
  skip_if(!file.exists(built), "no built binding (run tools/build)")

  res <- p180_run(function(ns, kit) {
    list(gpu = ns$has_gpu(), dlls = kit$dlls(), source = ns$cuplyr_backend_info()$binding_source)
  }, p180_managed(), package_binding = TRUE)

  expect_true(res$gpu)
  expect_identical(normalizePath(res$dlls), normalizePath(built))
  expect_identical(res$source, "package")
})

test_that("a runtime installed during the session is used by the next call", {
  skip_if_no_gpu()
  dev <- built_binding()
  # the lock pins the libcudf and CUDA runtime this build reports
  built <- cuplyr_build_versions()
  cuda <- if ("cuda_runtime" %in% names(built)) unname(built[["cuda_runtime"]]) else "13.3"
  m <- p180_managed(install = FALSE, rapids = unname(built[["libcudf"]]), cuda = cuda)

  res <- p180_run(function(ns, kit, m, dev) {
    before <- kit$catch(ns$cuplyr_require_backend())
    # what cuplyr_install() leaves behind, with this worktree's build as the binding
    dir.create(file.path(m$runtime, "lib"), recursive = TRUE)
    writeLines("cuplyr runtime", file.path(m$runtime, "COMPLETE"))
    dir.create(file.path(m$binding, "lib"), recursive = TRUE)
    file.symlink(dev, file.path(m$binding, "lib", "cuplyr.so"))
    writeLines("cuplyr binding", file.path(m$binding, "COMPLETE"))
    gpu <- ns$has_gpu()
    n <- nrow(dplyr::collect(ns$tbl_gpu(data.frame(x = 1:3))))
    list(before = before, gpu = gpu, n = n, source = ns$cuplyr_backend_info()$binding_source)
  }, m, args = list(m = m, dev = dev))

  p180_expect_problem(res$before, c("cuplyr_error_backend_not_installed", "cuplyr_binding_error"))
  expect_true(res$gpu)
  expect_identical(res$n, 3L)
  expect_identical(res$source, "managed")
})
