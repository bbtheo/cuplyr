# #180: loading a managed runtime. Cases the acceptance file leaves out, each in
# a fresh R process (gpu_child_r()) with a runtime laid out as cuplyr_install()
# leaves it, small libraries built with cc, and a fake binding that registers the
# manifest's routines and reports the versions given. No GPU: the switch is on,
# which skips the backend set-up (the fake routines return NULL).
#
#   - the runtime's lib/ is preloaded in dependency order, local = TRUE, before the
#     binding (local = FALSE); a library already in the process is not loaded again
#   - libcudf of another major.minor than the lock's RAPIDS: corrupt
#   - a driver that reports no CUDA version: no_driver
#   - a managed binding built for another R minor: r_version
#   - a library needing a driver function the driver lacks: old_driver
#   - a package binding for another CUDA than the lock's: no claim of the lock's
#     minimum driver
#   - .onUnload frees the staging buffers whenever the routines are plain, and
#     loads nothing when they are not

p180m_root <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  skip_if(!(file.exists(file.path(root, "DESCRIPTION")) && dir.exists(file.path(root, "R")) &&
              dir.exists(file.path(root, "inst", "binding"))),
          "package source tree not available in this test context")
  skip_if_not_installed("pkgload")
  p179_skip_unless_tools()
  root
}

p180m_minor <- function() {
  v <- getRversion()
  paste(v$major, v$minor, sep = ".")
}

# A lock directory with one runtime row (RAPIDS 26.10.2) and a binding row for
# this R minor.
p180m_lock <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p180m-lock-", .local_envir = env)
  hex <- function(ch) strrep(ch, 64L)
  writeLines(c("Schema: 1", "RAPIDS: 26.10.2", "CUDA: 13.3", "Minimum-Driver: 580.65.06",
               "Minimum-glibc: 2.28", "Platforms: linux-x86_64"),
             file.path(dir, "runtime.dcf"))
  utils::write.table(
    data.frame(role = "runtime", component = "cudf", package = "libcudf-cu13",
               version = "26.10.2", filename = "libcudf.whl", url = "file:///nonexistent/a.whl",
               size = "400000000", sha256 = hex("a"),
               members = paste0("libcudf/lib64/libcudf.so=", hex("b")), stringsAsFactors = FALSE),
    file.path(dir, "linux-x86_64.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  utils::write.table(
    data.frame(platform = "linux-x86_64", r_version = p180m_minor(),
               cuplyr_version = "0.0.0", source_sha256 = cuplyr_source_hash(),
               filename = "b.zip", url = "file:///nonexistent/b.zip", size = "35000000",
               sha256 = hex("c"), members = paste0("cuplyr.so=", hex("d")),
               stringsAsFactors = FALSE),
    file.path(dir, "binding.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  dir
}

# A fake cuplyr.so: one .Call routine per manifest row; cuplyr_build_versions()
# reports `versions` (`cuda` is its CUDA runtime), gpu_driver_version() `driver`.
p180m_fake_binding <- function(libcudf = "26.10.2", r = as.character(getRversion()),
                               driver = 13000L, cuda = "13.3", env = parent.frame()) {
  dir <- withr::local_tempdir("p180m-fake-", .local_envir = env)
  versions <- c(libcudf = libcudf, rmm = "26.10.0", cuda_runtime = cuda, r = r)
  m <- p179_manifest()
  q <- function(x) paste0("\"", x, "\"")
  fns <- vapply(seq_len(nrow(m)), function(i) {
    n <- m$nargs[[i]]
    params <- if (n == 0L) "void" else paste0("SEXP a", seq_len(n), collapse = ", ")
    body <- switch(m$symbol[[i]],
      "_cuplyr_cuplyr_build_versions" = "return fake_versions();",
      "_cuplyr_gpu_driver_version" = sprintf("return ScalarInteger(%d);", as.integer(driver)),
      "return R_NilValue;"
    )
    sprintf("static SEXP f%d(%s) { %s }", i, params, body)
  }, "")
  entries <- sprintf('  {"%s", (DL_FUNC) &f%d, %d},', m$symbol, seq_len(nrow(m)), m$nargs)
  code <- c("#include <R.h>", "#include <Rinternals.h>", "#include <R_ext/Rdynload.h>",
    "static SEXP fake_versions(void) {",
    sprintf("  const char *nm[] = {%s};", paste(q(names(versions)), collapse = ", ")),
    sprintf("  const char *val[] = {%s};", paste(q(versions), collapse = ", ")),
    sprintf("  int n = %d;", length(versions)),
    "  SEXP out = PROTECT(allocVector(STRSXP, n));",
    "  SEXP names = PROTECT(allocVector(STRSXP, n));",
    "  for (int i = 0; i < n; i++) {",
    "    SET_STRING_ELT(out, i, mkChar(val[i]));",
    "    SET_STRING_ELT(names, i, mkChar(nm[i]));",
    "  }",
    "  setAttrib(out, R_NamesSymbol, names);",
    "  UNPROTECT(2);",
    "  return out;",
    "}",
    fns,
    "static const R_CallMethodDef calls[] = {", entries, "  {NULL, NULL, 0}", "};",
    "void R_init_cuplyr(DllInfo *dll) {",
    "  R_registerRoutines(dll, NULL, calls, NULL, NULL);",
    "  R_useDynamicSymbols(dll, FALSE);",
    "}")
  p179_cc(file.path(dir, "cuplyr.so"), "cuplyr.so", code = code,
          extra = shQuote(paste0("-I", R.home("include"))))
}

# The managed runtime and binding of `lock` under `cache`, as cuplyr_install()
# lays them out: `libs` (named: file -> a library to copy into runtime/lib) and the
# binding `so`. The runtime's directory is returned.
p180m_install <- function(cache, lock_dir, so, libs = list()) {
  lock <- cuplyr_runtime_lock(lock_dir, "linux-x86_64")
  row <- cuplyr_binding_row(lock, p180m_minor())
  runtime <- cuplyr_runtime_dir(cache, lock)
  binding <- cuplyr_binding_dir(cache, lock, row, p180m_minor())
  dir.create(file.path(runtime, "lib"), recursive = TRUE)
  for (f in names(libs)) file.copy(libs[[f]], file.path(runtime, "lib", f))
  writeLines("cuplyr runtime", file.path(runtime, "COMPLETE"))
  dir.create(file.path(binding, "lib"), recursive = TRUE)
  file.copy(so, file.path(binding, "lib", "cuplyr.so"))
  writeLines("cuplyr binding", file.path(binding, "COMPLETE"))
  runtime
}

# What the child needs.
p180m_kit <- list(
  load = function(root) {
    suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE, attach = FALSE,
                                       export_all = TRUE, helpers = FALSE,
                                       attach_testthat = FALSE))
    asNamespace("cuplyr")
  },
  catch = function(expr) {
    tryCatch({
      force(expr)
      NULL
    }, error = function(e) list(class = class(e), message = conditionMessage(e)))
  }
)

# `func(root, kit, ...)` in a fresh process, on the managed runtime of `lock` in
# `cache` and nothing else (no CUPLYR_BINDING, no binding in the package).
p180m_run <- function(func, lock, cache, args = list()) {
  root <- p180m_root()
  wrapped <- function(root, kit, lock, extra) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      .package = "cuplyr"
    )
    extra$func(ns, kit, extra$args)
  }
  gpu_child_r(wrapped, args = list(root = root, kit = p180m_kit, lock = lock,
                                   extra = list(func = func, args = args)),
              env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache, CUPLYR_DISABLE_GPU = "true"))
}

# Libraries for runtime/lib: libaaa_top.so needs libzzz_dep.so, so a load in file
# name order would fail.
p180m_libs <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p180m-libs-", .local_envir = env)
  p179_cc(file.path(dir, "libzzz_dep.so"), "libzzz_dep.so", code = "int zzz_dep(void) { return 1; }")
  p179_cc(file.path(dir, "libaaa_top.so"), "libaaa_top.so",
          code = "extern int zzz_dep(void); int aaa_top(void) { return zzz_dep(); }",
          needed = "libzzz_dep.so", libdir = dir)
  list(libaaa_top.so = file.path(dir, "libaaa_top.so"), libzzz_dep.so = file.path(dir, "libzzz_dep.so"))
}

# The recorder every case uses: the real dyn.load, noting what it was asked.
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
  fake <- p180m_fake_binding()
  cache <- file.path(withr::local_tempdir("p180m-"), "cache")
  lock <- p180m_lock()
  runtime <- p180m_install(cache, lock, fake, p180m_libs())

  res <- p180m_run(function(ns, kit, args) {
    record <- args$record(ns)
    req <- kit$catch(ns$cuplyr_require_backend())
    list(req = req, calls = record(), source = ns$.cuplyr_binding$source,
         path = ns$.cuplyr_binding$path)
  }, lock, cache, args = list(record = p180m_record))

  expect_null(res$req)
  files <- vapply(res$calls, `[[`, "", "file")
  locals <- vapply(res$calls, `[[`, NA, "local")
  expect_identical(files, c("libzzz_dep.so", "libaaa_top.so", "cuplyr.so"))
  expect_identical(locals, c(TRUE, TRUE, FALSE))
  expect_identical(res$source, "managed")
  expect_match(res$path, "cuplyr.so", fixed = TRUE)
})

test_that("a library of the runtime that is already loaded in the process is not loaded again", {
  fake <- p180m_fake_binding()
  cache <- file.path(withr::local_tempdir("p180m-"), "cache")
  lock <- p180m_lock()
  runtime <- p180m_install(cache, lock, fake, p180m_libs())

  res <- p180m_run(function(ns, kit, args) {
    # a second dyn.load() of a path unloads the first: the loader must skip it
    dep <- file.path(args$runtime, "lib", "libzzz_dep.so")
    dyn.load(dep, local = TRUE, now = TRUE)
    record <- args$record(ns)
    req <- kit$catch(ns$cuplyr_require_backend())
    paths <- vapply(unclass(getLoadedDLLs()), function(d) unclass(d)[["path"]], "")
    list(req = req, calls = record(), kept = normalizePath(dep) %in% normalizePath(paths))
  }, lock, cache, args = list(record = p180m_record, runtime = runtime))

  expect_null(res$req)
  files <- vapply(res$calls, `[[`, "", "file")
  expect_identical(files, c("libaaa_top.so", "cuplyr.so"))
  expect_true(res$kept)
})

test_that("a managed binding built for another libcudf than the lock pins is corrupt, with the audit advice", {
  fake <- p180m_fake_binding(libcudf = "26.8.0")
  cache <- file.path(withr::local_tempdir("p180m-"), "cache")
  lock <- p180m_lock()
  p180m_install(cache, lock, fake)

  res <- p180m_run(function(ns, kit, args) {
    list(req = kit$catch(ns$cuplyr_require_backend()))
  }, lock, cache)

  expect_true(all(c("cuplyr_error_backend_corrupt", "cuplyr_binding_error") %in% res$req$class))
  expect_match(res$req$message, "26.8", fixed = TRUE)
  expect_match(res$req$message, "26.10", fixed = TRUE)
  expect_match(res$req$message, "cuplyr_runtime_audit()", fixed = TRUE)
  expect_match(res$req$message, "cuplyr_install(reinstall = TRUE)", fixed = TRUE)
})

test_that("a driver that reports no CUDA version is a missing driver", {
  fake <- p180m_fake_binding(driver = 0L)
  cache <- file.path(withr::local_tempdir("p180m-"), "cache")
  lock <- p180m_lock()
  p180m_install(cache, lock, fake)

  res <- p180m_run(function(ns, kit, args) {
    list(req = kit$catch(ns$cuplyr_require_backend()))
  }, lock, cache)

  expect_true(all(c("cuplyr_error_backend_no_driver", "cuplyr_binding_error") %in% res$req$class))
  expect_match(res$req$message, "NVIDIA driver", fixed = TRUE)
  expect_match(res$req$message, "580.65.06", fixed = TRUE)
})

test_that("a managed binding built for another R minor says to audit and reinstall", {
  fake <- p180m_fake_binding(r = "4.1.3")
  cache <- file.path(withr::local_tempdir("p180m-"), "cache")
  lock <- p180m_lock()
  p180m_install(cache, lock, fake)

  res <- p180m_run(function(ns, kit, args) {
    list(req = kit$catch(ns$cuplyr_require_backend()))
  }, lock, cache)

  expect_true(all(c("cuplyr_error_backend_r_version", "cuplyr_binding_error") %in% res$req$class))
  expect_match(res$req$message, "R 4.1", fixed = TRUE)
  expect_match(res$req$message, paste0("R ", p180m_minor()), fixed = TRUE)
  expect_match(res$req$message, "cuplyr_install(reinstall = TRUE)", fixed = TRUE)
})

test_that("the binding counts as loaded only after the set-up ran; a failed set-up is done again by the next call", {
  fake <- p180m_fake_binding()
  cache <- file.path(withr::local_tempdir("p180m-"), "cache")
  lock <- p180m_lock()
  p180m_install(cache, lock, fake)

  res <- p180m_run(function(ns, kit, args) {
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
  }, lock, cache)

  expect_match(res$first$message, "interrupted in the set-up", fixed = TRUE)
  expect_false(isTRUE(res$mid))
  expect_null(res$second)
  expect_true(res$loaded)
  # the routines keep the class R registered them with
  expect_true(res$plain)
  expect_true(all(c("CallRoutine", "NativeSymbolInfo") %in% res$class))
})

test_that("a library that needs a driver function the driver lacks is an old driver, kept for the session", {
  fake <- p180m_fake_binding()
  cache <- file.path(withr::local_tempdir("p180m-"), "cache")
  lock <- p180m_lock()
  p180m_install(cache, lock, fake)

  res <- p180m_run(function(ns, kit, args) {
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
    list(req = req, again = again, first = first, calls = calls, gpu = ns$has_gpu())
  }, lock, cache)

  expect_true(all(c("cuplyr_error_backend_old_driver", "cuplyr_binding_error") %in% res$req$class))
  expect_match(res$req$message, "cuKernelGetName", fixed = TRUE)
  expect_match(res$req$message, "535.104.05", fixed = TRUE)
  expect_match(res$req$message, "580.65.06", fixed = TRUE)
  expect_match(res$req$message, "CUDA 13.3", fixed = TRUE)
  expect_no_match(res$req$message, "cuplyr_runtime_audit", fixed = TRUE)
  expect_identical(res$again$class, res$req$class)
  expect_identical(res$calls, res$first)
  expect_false(res$gpu)
})

test_that("a package binding built for another CUDA than the lock's is not told the lock's minimum driver", {
  fake <- p180m_fake_binding(driver = 0L, cuda = "12.8")
  cache <- file.path(withr::local_tempdir("p180m-"), "cache")
  lock <- p180m_lock()

  res <- p180m_run(function(ns, kit, args) {
    testthat::local_mocked_bindings(cuplyr_package_binding_path = function() args$fake,
                                    .package = "cuplyr")
    list(req = kit$catch(ns$cuplyr_require_backend()))
  }, lock, cache, args = list(fake = fake))

  expect_true(all(c("cuplyr_error_backend_no_driver", "cuplyr_binding_error") %in% res$req$class))
  expect_match(res$req$message, "Install the NVIDIA driver", fixed = TRUE)
  expect_no_match(res$req$message, "580.65.06", fixed = TRUE)
})

test_that("unloading frees the staging buffers whenever the routines are plain, and loads nothing before", {
  fake <- p180m_fake_binding()
  cache <- file.path(withr::local_tempdir("p180m-"), "cache")
  lock <- p180m_lock()
  p180m_install(cache, lock, fake)

  res <- p180m_run(function(ns, kit, args) {
    record <- args$record(ns)
    released <- 0L
    testthat::local_mocked_bindings(
      gpu_transfer_release_staging = function() {
        released <<- released + 1L
        invisible(0)
      },
      .package = "cuplyr"
    )
    ns$.onUnload("")
    before <- list(calls = length(record()), released = released)
    # the set-up fails after the routines were made plain: `loaded` stays FALSE,
    # but wrappers called now reach the binding (and may make staging buffers)
    failed <- testthat::with_mocked_bindings(
      kit$catch(ns$cuplyr_require_backend()),
      cuplyr_backend_setup = function() stop("interrupted in the set-up"),
      .package = "cuplyr"
    )
    ns$.onUnload("")
    list(before = before, failed = failed, loaded = ns$.cuplyr_binding$loaded, released = released)
  }, lock, cache, args = list(record = p180m_record))

  expect_identical(res$before$calls, 0L)
  expect_identical(res$before$released, 0L)
  expect_match(res$failed$message, "interrupted in the set-up", fixed = TRUE)
  expect_false(isTRUE(res$loaded))
  expect_identical(res$released, 1L)
})
