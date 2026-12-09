# Acceptance tests for #180: the GPU backend loads on first use, and every way
# it can be missing gives a message that names the fix.
#
# Loading the namespace (.onLoad) loads no native code, creates no directory and
# uses no network. The first call that needs the binding runs
# cuplyr_require_backend(), which loads the first complete binding of
#   1. CUPLYR_BINDING,
#   2. binding/cuplyr.so in the package (cuplyr_package_binding_path()),
#   3. the managed runtime of the package's lock (what cuplyr_install() lays out
#      under CUPLYR_CACHE_DIR, #179),
# checks it and caches every routine, so that later calls cost what they did
# before. Each failure is a classed error (all inherit cuplyr_binding_error)
# whose message names the fix, and has_gpu() is FALSE without a word.
#
# Every case runs in a fresh R process (gpu_child_r()), because the loader's
# state is per process and this test session already has its binding. The
# child loads this source tree with pkgload::load_all(attach = FALSE), then
# replaces seams with testthat::local_mocked_bindings() before anything loads:
#   cuplyr_runtime_lock_dir()      the lock directory (#179)
#   cuplyr_package_binding_path()  the in-package binding ("" = none); under
#                                  load_all it is the tree's inst/binding/cuplyr.so
#   cuplyr_platform()              list(os, arch, glibc) (#179)
#   cuplyr_dyn_load(path, ...)     the loader's dyn.load()
#   loaded_libcudf_path()          the libcudf already mapped into the process
# Fake bindings are compiled with cc (helper-parity-179.R) where a real ELF
# library is needed; nothing touches the network.

p180_root <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  if (file.exists(file.path(root, "DESCRIPTION")) && dir.exists(file.path(root, "R")) &&
      dir.exists(file.path(root, "inst", "binding"))) {
    root
  } else {
    NULL
  }
}

p180_skip_if_no_source <- function() {
  root <- p180_root()
  skip_if(is.null(root), "package source tree not available in this test context")
  skip_if_not_installed("pkgload")
  root
}

# The binding this worktree built (what the tools export as CUPLYR_BINDING).
p180_dev_binding <- function() {
  b <- Sys.getenv("CUPLYR_BINDING")
  if (!nzchar(b)) {
    root <- p180_root()
    if (!is.null(root)) b <- file.path(root, "inst", "binding", "cuplyr.so")
  }
  skip_if(!nzchar(b) || !file.exists(b), "no built binding (run tools/build)")
  normalizePath(b)
}

p180_minor <- function() {
  v <- getRversion()
  paste(v$major, v$minor, sep = ".")
}

p180_hex <- function(ch) strrep(ch, 64L)

# A lock directory like inst/runtime/: runtime.dcf, linux-x86_64.tsv with one
# runtime row of 400 MB and binding.tsv with one 35 MB row per R minor in
# `r_versions`, all for this package's binding sources. Together 435 MB to
# download.
p180_lock <- function(r_versions = p180_minor(), rapids = "26.10.2", cuda = "13.3",
                      env = parent.frame()) {
  dir <- withr::local_tempdir("p180-lock-", .local_envir = env)
  writeLines(c("Schema: 1", paste0("RAPIDS: ", rapids), paste0("CUDA: ", cuda),
               "Minimum-Driver: 580.65.06", "Minimum-glibc: 2.28",
               "Platforms: linux-x86_64"),
             file.path(dir, "runtime.dcf"))
  rows <- data.frame(
    role = "runtime", component = "libcudf", package = "libcudf-cu13", version = rapids,
    filename = "libcudf_cu13-fake.whl", url = "file:///nonexistent/libcudf_cu13-fake.whl",
    size = "400000000", sha256 = p180_hex("a"),
    members = paste0("libcudf/lib64/libcudf.so=", p180_hex("b")),
    stringsAsFactors = FALSE
  )
  utils::write.table(rows, file.path(dir, "linux-x86_64.tsv"), sep = "\t", quote = FALSE,
                     row.names = FALSE)
  brows <- data.frame(
    platform = "linux-x86_64", r_version = r_versions,
    cuplyr_version = as.character(utils::packageVersion("cuplyr")),
    source_sha256 = cuplyr_source_hash(), runtime_id = p179_runtime_id(rows),
    filename = "cuplyr-binding.zip",
    url = "file:///nonexistent/cuplyr-binding.zip", size = "35000000",
    sha256 = p180_hex("c"), members = paste0("cuplyr.so=", p180_hex("d")),
    stringsAsFactors = FALSE
  )
  utils::write.table(brows, file.path(dir, "binding.tsv"), sep = "\t", quote = FALSE,
                     row.names = FALSE)
  dir
}

# Where cuplyr_install() would put the runtime and the binding of `lock_dir`
# under `cache`.
p180_paths <- function(cache, lock_dir) {
  lock <- cuplyr_runtime_lock(lock_dir, "linux-x86_64")
  row <- cuplyr_binding_row(lock, p180_minor())
  bd <- cuplyr_binding_dir(cache, lock, row, p180_minor())
  list(runtime = cuplyr_runtime_dir(cache, lock), binding = bd,
       so = file.path(bd, "lib", "cuplyr.so"))
}

# Lay out an install as cuplyr_install() leaves it: runtime/{lib/, COMPLETE}
# and binding/{lib/cuplyr.so, COMPLETE}. `so` is copied in as lib/cuplyr.so,
# or symlinked with `link = TRUE`; NULL writes bytes that are not a library.
p180_install <- function(cache, lock_dir, so = NULL, link = FALSE, runtime = TRUE,
                         binding = TRUE, binding_complete = TRUE) {
  p <- p180_paths(cache, lock_dir)
  if (runtime) {
    dir.create(file.path(p$runtime, "lib"), recursive = TRUE, showWarnings = FALSE)
    writeLines("cuplyr runtime", file.path(p$runtime, "COMPLETE"))
  }
  if (binding) {
    dir.create(dirname(p$so), recursive = TRUE, showWarnings = FALSE)
    if (is.null(so)) {
      writeLines("this is not a shared library", p$so)
    } else if (link) {
      file.symlink(so, p$so)
    } else {
      file.copy(so, p$so)
    }
    if (binding_complete) writeLines("cuplyr binding", file.path(p$binding, "COMPLETE"))
  }
  p
}

# C source of a fake binding: R_init_cuplyr registers one .Call routine per
# manifest row (same name and arity) minus `drop`. cuplyr_build_versions()
# returns `versions`, gpu_driver_version() returns `driver` (cudaDriverGetVersion's
# 1000 * major + 10 * minor); every other routine returns NULL.
p180_binding_code <- function(versions, driver, drop = character()) {
  m <- utils::read.delim(system.file("native-symbols.tsv", package = "cuplyr"),
                         colClasses = "character", quote = "", comment.char = "")
  m$nargs <- as.integer(m$nargs)
  m <- m[!m$symbol %in% drop, , drop = FALSE]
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
  c("#include <R.h>", "#include <Rinternals.h>", "#include <R_ext/Rdynload.h>",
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
}

# A fake cuplyr.so in a new temporary directory. By default it reports the
# versions a managed binding for p180_lock() would (libcudf 26.10.2, CUDA
# runtime 13.3, this R) and a driver that supports CUDA 13.0.
p180_fake_binding <- function(r = as.character(getRversion()), driver = 13000L,
                              drop = character(), env = parent.frame()) {
  p179_skip_unless_tools()
  dir <- withr::local_tempdir("p180-fake-", .local_envir = env)
  versions <- c(libcudf = "26.10.2", rmm = "26.10.0", cuda_runtime = "13.3", r = r)
  p179_cc(file.path(dir, "cuplyr.so"), "cuplyr.so",
          code = p180_binding_code(versions, driver, drop),
          extra = shQuote(paste0("-I", R.home("include"))))
}

# What the child needs; travels to it as an argument (gpu_child_r() re-homes
# the child function to the global environment).
p180_kit <- list(
  # this source tree, nothing compiled, not attached (so no .onAttach)
  load = function(root) {
    suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE, attach = FALSE,
                                       export_all = TRUE, helpers = FALSE,
                                       attach_testthat = FALSE))
    asNamespace("cuplyr")
  },
  # NULL, or the error's class and message
  catch = function(expr) {
    tryCatch({
      force(expr)
      NULL
    }, error = function(e) list(class = class(e), message = conditionMessage(e)))
  },
  # the value, with everything printed, messaged or warned on the way
  quiet = function(expr) {
    msgs <- character()
    warns <- character()
    out <- utils::capture.output(value <- withCallingHandlers(
      expr,
      message = function(m) {
        msgs <<- c(msgs, conditionMessage(m))
        invokeRestart("muffleMessage")
      },
      warning = function(w) {
        warns <<- c(warns, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ))
    list(value = value, output = out, messages = msgs, warnings = warns)
  },
  # paths of the loaded DLLs named cuplyr
  dlls = function() {
    d <- unclass(getLoadedDLLs())
    d <- d[names(d) == "cuplyr"]
    unname(vapply(d, function(x) unclass(x)[["path"]], ""))
  }
)

# Run `func(root, kit, ...)` in a fresh R process with the GPU switch off.
p180_run <- function(func, args = list(), env = character()) {
  root <- p180_skip_if_no_source()
  # the caller's values win (callr takes the first of duplicated names)
  env <- c(env, CUPLYR_DISABLE_GPU = "")
  gpu_child_r(func, args = c(list(root = root, kit = p180_kit), args),
              env = env[!duplicated(names(env))])
}

p180_expect_class <- function(err, class) {
  expect_false(is.null(err), label = paste("an error of class", class))
  if (is.null(err)) return(invisible())
  expect_true(class %in% err$class,
              label = paste0("class ", class, " in c(", paste(err$class, collapse = ", "), ")"))
  expect_true("cuplyr_binding_error" %in% err$class,
              label = paste0("class cuplyr_binding_error in c(", paste(err$class, collapse = ", "), ")"))
}

# --- loading on first use ------------------------------------------------------------

test_that("loading the namespace loads no native code; the first call loads the binding and caches every routine", {
  skip_if_no_gpu()
  dev <- p180_dev_binding()
  cache <- file.path(withr::local_tempdir("p180-"), "cache")

  res <- p180_run(function(root, kit, cache) {
    ns <- kit$load(root)
    before <- list(dlls = kit$dlls(), libcudf = ns$loaded_libcudf_path(),
                   cache = dir.exists(cache))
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
  }, args = list(cache = cache), env = c(CUPLYR_BINDING = dev, CUPLYR_CACHE_DIR = cache))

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
  dev <- p180_dev_binding()

  res <- p180_run(function(root, kit) {
    ns <- kit$load(root)
    gpu <- kit$quiet(ns$has_gpu())
    list(gpu = gpu, dlls = kit$dlls())
  }, env = c(CUPLYR_BINDING = dev, CUPLYR_DISABLE_GPU = "true"))

  expect_false(res$gpu$value)
  expect_length(res$dlls, 0L)
  expect_length(c(res$gpu$output, res$gpu$messages, res$gpu$warnings), 0L)
})

# --- not installed ---------------------------------------------------------------------

test_that("with nothing installed, has_gpu() is FALSE, nothing loads or is written, and GPU calls say to run cuplyr_install()", {
  base <- withr::local_tempdir("p180-")
  cache <- file.path(base, "cache")
  lock <- p180_lock()

  res <- p180_run(function(root, kit, lock, cache) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      .package = "cuplyr"
    )
    gpu <- kit$quiet(ns$has_gpu())
    req <- kit$catch(ns$cuplyr_require_backend())
    again <- kit$catch(ns$cuplyr_require_backend())
    verb <- kit$catch(dplyr::collect(ns$tbl_gpu(data.frame(x = 1:3))))
    attach <- kit$quiet(ns$.onAttach(dirname(root), "cuplyr"))
    info <- ns$cuplyr_backend_info()
    list(gpu = gpu, req = req, again = again, verb = verb, attach = attach,
         dlls = kit$dlls(), libcudf = ns$loaded_libcudf_path(), cache = dir.exists(cache),
         source = info$binding_source, error = info$binding_error)
  }, args = list(lock = lock, cache = cache), env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  expect_false(res$gpu$value)
  expect_length(c(res$gpu$output, res$gpu$messages, res$gpu$warnings), 0L)

  p180_expect_class(res$req, "cuplyr_error_backend_not_installed")
  expect_match(res$req$message, "not installed", fixed = TRUE)
  expect_match(res$req$message, "cuplyr_install()", fixed = TRUE)
  expect_match(res$req$message, "about 435 MB", fixed = TRUE)
  expect_identical(res$again, res$req)

  # a GPU verb says the same, with the same class
  p180_expect_class(res$verb, "cuplyr_error_backend_not_installed")
  expect_match(res$verb$message, "cuplyr_install()", fixed = TRUE)

  # library(cuplyr) says what to do instead of failing
  expect_match(paste(res$attach$messages, collapse = "\n"), "cuplyr_install()", fixed = TRUE)

  expect_length(res$dlls, 0L)
  expect_true(is.na(res$libcudf))
  expect_false(res$cache, label = "the cache directory was created")
  expect_true(is.na(res$source))
  expect_match(res$error, "cuplyr_install()", fixed = TRUE)
})

test_that("a runtime without a complete binding counts as not installed", {
  base <- withr::local_tempdir("p180-")
  cache <- file.path(base, "cache")
  lock <- p180_lock()
  p180_install(cache, lock, binding_complete = FALSE)

  res <- p180_run(function(root, kit, lock) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      .package = "cuplyr"
    )
    list(req = kit$catch(ns$cuplyr_require_backend()), gpu = ns$has_gpu(), dlls = kit$dlls())
  }, args = list(lock = lock), env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  p180_expect_class(res$req, "cuplyr_error_backend_not_installed")
  expect_match(res$req$message, "cuplyr_install()", fixed = TRUE)
  expect_false(res$gpu)
  expect_length(res$dlls, 0L)
})

test_that("check_deps(), verify_installation() and diagnostics() say the runtime is not installed and how to get it", {
  base <- withr::local_tempdir("p180-")
  cache <- file.path(base, "cache")
  lock <- p180_lock()

  res <- p180_run(function(root, kit, lock) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      .package = "cuplyr"
    )
    deps <- kit$quiet(ns$check_deps())
    verify <- kit$quiet(ns$verify_installation())
    diag <- kit$quiet(ns$diagnostics(redact = FALSE))
    binding <- Filter(function(ch) grepl("binding", ch$name, ignore.case = TRUE),
                      deps$value$checks)
    list(deps_out = deps$output, binding = binding, verify_ok = verify$value$ok,
         verify_out = verify$output, diag_out = diag$output)
  }, args = list(lock = lock), env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  expect_length(res$binding, 1L)
  if (length(res$binding) == 1L) {
    expect_false(isTRUE(res$binding[[1]]$ok))
    expect_match(res$binding[[1]]$message, "cuplyr_install()", fixed = TRUE)
  }
  expect_match(paste(res$deps_out, collapse = "\n"), "cuplyr_install()", fixed = TRUE)
  expect_false(isTRUE(res$verify_ok))
  expect_match(paste(res$verify_out, collapse = "\n"), "cuplyr_install()", fixed = TRUE)
  expect_match(paste(res$diag_out, collapse = "\n"), "cuplyr_install()", fixed = TRUE)
})

# --- wrong R version, unsupported platform ------------------------------------------------

test_that("an R version with no published binding, or an unsupported platform, is named, and nothing loads", {
  lock_other <- p180_lock(r_versions = c("4.0", "4.1"))
  lock <- p180_lock()
  cache <- file.path(withr::local_tempdir("p180-"), "cache")

  res <- p180_run(function(root, kit, lock_other, lock) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(cuplyr_package_binding_path = function() "",
                                    .package = "cuplyr")
    minor <- testthat::with_mocked_bindings(
      list(req = kit$catch(ns$cuplyr_require_backend()), gpu = ns$has_gpu()),
      cuplyr_runtime_lock_dir = function() lock_other, .package = "cuplyr"
    )
    os <- testthat::with_mocked_bindings(
      list(req = kit$catch(ns$cuplyr_require_backend()), gpu = ns$has_gpu()),
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_platform = function() list(os = "Darwin", arch = "arm64", glibc = NA_character_),
      .package = "cuplyr"
    )
    glibc <- testthat::with_mocked_bindings(
      list(req = kit$catch(ns$cuplyr_require_backend()), gpu = ns$has_gpu()),
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.17"),
      .package = "cuplyr"
    )
    list(minor = minor, os = os, glibc = glibc, dlls = kit$dlls())
  }, args = list(lock_other = lock_other, lock = lock),
  env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  p180_expect_class(res$minor$req, "cuplyr_error_backend_r_version")
  expect_match(res$minor$req$message, paste0("R ", p180_minor()), fixed = TRUE)
  expect_match(res$minor$req$message, "4.1", fixed = TRUE)
  expect_false(res$minor$gpu)

  p180_expect_class(res$os$req, "cuplyr_error_backend_platform")
  expect_match(res$os$req$message, "Linux", fixed = TRUE)
  expect_false(res$os$gpu)

  p180_expect_class(res$glibc$req, "cuplyr_error_backend_platform")
  expect_match(res$glibc$req$message, "2.28", fixed = TRUE)
  expect_match(res$glibc$req$message, "2.17", fixed = TRUE)
  expect_false(res$glibc$gpu)

  expect_length(res$dlls, 0L)
})

test_that("a binding built for another R version is refused and the message names both versions", {
  fake <- p180_fake_binding(r = "4.1.3")

  res <- p180_run(function(root, kit) {
    ns <- kit$load(root)
    list(req = kit$catch(ns$cuplyr_require_backend()), gpu = ns$has_gpu())
  }, env = c(CUPLYR_BINDING = fake))

  p180_expect_class(res$req, "cuplyr_error_backend_r_version")
  expect_match(res$req$message, "4.1", fixed = TRUE)
  expect_match(res$req$message, p180_minor(), fixed = TRUE)
  expect_false(res$gpu)
})

# --- driver ----------------------------------------------------------------------------

test_that("a missing NVIDIA driver (libcuda.so.1) is named, and the error is kept instead of loading again", {
  cache <- file.path(withr::local_tempdir("p180-"), "cache")
  lock <- p180_lock()
  p180_install(cache, lock)

  res <- p180_run(function(root, kit, lock) {
    ns <- kit$load(root)
    calls <- 0L
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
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
  }, args = list(lock = lock), env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  p180_expect_class(res$req, "cuplyr_error_backend_no_driver")
  expect_match(res$req$message, "libcuda.so.1", fixed = TRUE)
  expect_match(res$req$message, "NVIDIA driver", fixed = TRUE)
  expect_gte(res$first, 1L)
  expect_identical(res$calls, res$first)
  p180_expect_class(res$again, "cuplyr_error_backend_no_driver")
  expect_false(res$gpu$value)
  expect_length(c(res$gpu$output, res$gpu$messages, res$gpu$warnings), 0L)
})

test_that("a driver too old for the runtime's CUDA gives the version found and the one needed", {
  fake <- p180_fake_binding(driver = 12080L)
  cache <- file.path(withr::local_tempdir("p180-"), "cache")
  lock <- p180_lock()
  p180_install(cache, lock, so = fake)

  res <- p180_run(function(root, kit, lock) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      .package = "cuplyr"
    )
    list(req = kit$catch(ns$cuplyr_require_backend()), gpu = ns$has_gpu())
  }, args = list(lock = lock), env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  p180_expect_class(res$req, "cuplyr_error_backend_old_driver")
  expect_match(res$req$message, "12.8", fixed = TRUE)
  expect_match(res$req$message, "580.65.06", fixed = TRUE)
  expect_false(res$gpu)
})

# --- corrupt or mismatched files ---------------------------------------------------------

test_that("an installed binding that is not a library says to audit and reinstall", {
  cache <- file.path(withr::local_tempdir("p180-"), "cache")
  lock <- p180_lock()
  p180_install(cache, lock)

  res <- p180_run(function(root, kit, lock) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      .package = "cuplyr"
    )
    req <- kit$catch(ns$cuplyr_require_backend())
    gpu <- kit$quiet(ns$has_gpu())
    list(req = req, gpu = gpu, again = kit$catch(ns$gpu_is_available()), dlls = kit$dlls())
  }, args = list(lock = lock), env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  p180_expect_class(res$req, "cuplyr_error_backend_corrupt")
  expect_match(res$req$message, "cuplyr_runtime_audit()", fixed = TRUE)
  expect_match(res$req$message, "cuplyr_install(reinstall = TRUE)", fixed = TRUE)
  expect_false(res$gpu$value)
  expect_length(c(res$gpu$output, res$gpu$messages, res$gpu$warnings), 0L)
  p180_expect_class(res$again, "cuplyr_error_backend_corrupt")
  expect_length(res$dlls, 0L)
})

test_that("an installed binding whose routines differ from the package's is refused, with the same advice", {
  fake <- p180_fake_binding(drop = "_cuplyr_gpu_info")
  cache <- file.path(withr::local_tempdir("p180-"), "cache")
  lock <- p180_lock()
  p180_install(cache, lock, so = fake)

  res <- p180_run(function(root, kit, lock) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      .package = "cuplyr"
    )
    list(req = kit$catch(ns$cuplyr_require_backend()), gpu = ns$has_gpu(),
         wrapper = kit$catch(ns$gpu_is_available()))
  }, args = list(lock = lock), env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  p180_expect_class(res$req, "cuplyr_error_backend_corrupt")
  expect_match(res$req$message, "_cuplyr_gpu_info", fixed = TRUE)
  expect_match(res$req$message, "cuplyr_runtime_audit()", fixed = TRUE)
  expect_false(res$gpu)
  p180_expect_class(res$wrapper, "cuplyr_error_backend_corrupt")
})

test_that("a CUPLYR_BINDING that is not a library is refused by path, with no fallback", {
  dir <- withr::local_tempdir("p180-")
  bad <- file.path(dir, "cuplyr.so")
  writeLines("this is not a shared library", bad)
  cache <- file.path(dir, "cache")
  lock <- p180_lock()
  p180_install(cache, lock)

  res <- p180_run(function(root, kit, lock) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(cuplyr_runtime_lock_dir = function() lock, .package = "cuplyr")
    list(req = kit$catch(ns$cuplyr_require_backend()), gpu = ns$has_gpu(), dlls = kit$dlls())
  }, args = list(lock = lock), env = c(CUPLYR_BINDING = bad, CUPLYR_CACHE_DIR = cache))

  p180_expect_class(res$req, "cuplyr_error_backend_corrupt")
  expect_match(res$req$message, bad, fixed = TRUE)
  expect_match(res$req$message, "CUPLYR_BINDING", fixed = TRUE)
  expect_false(res$gpu)
  expect_length(res$dlls, 0L)
})

test_that("a system library too old for the binding (GLIBCXX) is named with LD_LIBRARY_PATH", {
  cache <- file.path(withr::local_tempdir("p180-"), "cache")
  lock <- p180_lock()
  p180_install(cache, lock)

  res <- p180_run(function(root, kit, lock) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      cuplyr_dyn_load = function(path, ...) {
        stop(sprintf(paste0("unable to load shared object '%s':\n",
                            "  /opt/old/lib/libstdc++.so.6: version `GLIBCXX_3.4.32' not found ",
                            "(required by %s)"), path, path), call. = FALSE)
      },
      .package = "cuplyr"
    )
    list(req = kit$catch(ns$cuplyr_require_backend()), gpu = ns$has_gpu())
  }, args = list(lock = lock), env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  p180_expect_class(res$req, "cuplyr_error_backend_system_library")
  expect_match(res$req$message, "libstdc++", fixed = TRUE)
  expect_match(res$req$message, "LD_LIBRARY_PATH", fixed = TRUE)
  expect_false(res$gpu)
})

# --- another libcudf in the process ------------------------------------------------------

test_that("another libcudf already loaded in the process is refused before anything loads", {
  cache <- file.path(withr::local_tempdir("p180-"), "cache")
  lock <- p180_lock()
  p180_install(cache, lock)
  other <- "/opt/venv/lib/python3.12/site-packages/libcudf/lib64/libcudf.so"

  res <- p180_run(function(root, kit, lock, other) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      loaded_libcudf_path = function(...) other,
      .package = "cuplyr"
    )
    list(req = kit$catch(ns$cuplyr_require_backend()), gpu = ns$has_gpu(), dlls = kit$dlls())
  }, args = list(lock = lock, other = other), env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  # the installed binding is not a library: had it been loaded, this would be "corrupt"
  p180_expect_class(res$req, "cuplyr_error_backend_libcudf_conflict")
  expect_match(res$req$message, other, fixed = TRUE)
  expect_false(res$gpu)
  expect_length(res$dlls, 0L)
})

# --- the order of the sources ---------------------------------------------------------------

test_that("the package's own binding comes before the managed runtime", {
  skip_if_no_gpu()
  root <- p180_skip_if_no_source()
  built <- file.path(root, "inst", "binding", "cuplyr.so")
  skip_if(!file.exists(built), "no built binding (run tools/build)")
  cache <- file.path(withr::local_tempdir("p180-"), "cache")
  lock <- p180_lock()
  p180_install(cache, lock)

  res <- p180_run(function(root, kit, lock) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(cuplyr_runtime_lock_dir = function() lock, .package = "cuplyr")
    gpu <- ns$has_gpu()
    list(gpu = gpu, dlls = kit$dlls(), source = ns$cuplyr_backend_info()$binding_source)
  }, args = list(lock = lock), env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  expect_true(res$gpu)
  expect_identical(normalizePath(res$dlls), normalizePath(built))
  expect_identical(res$source, "package")
})

test_that("a runtime installed during the session is used by the next call", {
  skip_if_no_gpu()
  dev <- p180_dev_binding()
  cache <- file.path(withr::local_tempdir("p180-"), "cache")
  # the lock pins the libcudf and CUDA runtime this build reports
  built <- cuplyr_build_versions()
  rapids <- unname(built[["libcudf"]])
  cuda <- if ("cuda_runtime" %in% names(built)) unname(built[["cuda_runtime"]]) else "13.3"
  lock <- p180_lock(rapids = rapids, cuda = cuda)
  p <- p180_paths(cache, lock)

  res <- p180_run(function(root, kit, lock, p, dev) {
    ns <- kit$load(root)
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      .package = "cuplyr"
    )
    before <- kit$catch(ns$cuplyr_require_backend())
    # what cuplyr_install() leaves behind, with this worktree's build as the binding
    dir.create(file.path(p$runtime, "lib"), recursive = TRUE)
    writeLines("cuplyr runtime", file.path(p$runtime, "COMPLETE"))
    dir.create(dirname(p$so), recursive = TRUE)
    file.symlink(dev, p$so)
    writeLines("cuplyr binding", file.path(p$binding, "COMPLETE"))
    gpu <- ns$has_gpu()
    n <- nrow(dplyr::collect(ns$tbl_gpu(data.frame(x = 1:3))))
    list(before = before, gpu = gpu, n = n, source = ns$cuplyr_backend_info()$binding_source)
  }, args = list(lock = lock, p = p, dev = dev), env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  p180_expect_class(res$before, "cuplyr_error_backend_not_installed")
  expect_true(res$gpu)
  expect_identical(res$n, 3L)
  expect_identical(res$source, "managed")
})
