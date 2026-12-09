# Acceptance tests for #180: every report says the same thing the loader says.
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

p180t_root <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  ok <- file.exists(file.path(root, "DESCRIPTION")) && dir.exists(file.path(root, "R")) &&
    dir.exists(file.path(root, "inst", "binding"))
  if (ok) root else NULL
}

p180t_minor <- function() {
  v <- getRversion()
  paste(v$major, v$minor, sep = ".")
}

p180t_hex <- function(ch) strrep(ch, 64L)

# A lock directory like inst/runtime/ (one runtime row, one binding row per R
# minor in `r_versions`, for this package's binding sources).
p180t_lock <- function(dir, r_versions = p180t_minor()) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  writeLines(c("Schema: 1", "RAPIDS: 26.10.2", "CUDA: 13.3", "Minimum-Driver: 580.65.06",
               "Minimum-glibc: 2.28", "Platforms: linux-x86_64"),
             file.path(dir, "runtime.dcf"))
  rows <- data.frame(
    role = c("runtime", "runtime"), component = c("libcudf", "librmm"),
    package = c("libcudf-cu13", "librmm-cu13"), version = c("26.10.2", "26.10.0"),
    filename = c("libcudf.whl", "librmm.whl"),
    url = c("file:///nonexistent/libcudf.whl", "file:///nonexistent/librmm.whl"),
    size = c("400000000", "20000000"), sha256 = c(p180t_hex("a"), p180t_hex("b")),
    members = c(paste0("libcudf/lib64/libcudf.so=", p180t_hex("c")),
                paste0("librmm/lib64/librmm.so=", p180t_hex("d"))),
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
    sha256 = p180t_hex("e"), members = paste0("cuplyr.so=", p180t_hex("f")),
    stringsAsFactors = FALSE
  )
  utils::write.table(brows, file.path(dir, "binding.tsv"), sep = "\t", quote = FALSE,
                     row.names = FALSE)
  dir
}

# Lay out an install as cuplyr_install() leaves it: runtime/{lib/, COMPLETE},
# binding/{lib/cuplyr.so, COMPLETE}. `so` is copied in as the binding; NULL
# writes bytes that are not a library. `runtime_libs` are written into
# runtime/lib as empty files (not readable as ELF).
p180t_install <- function(cache, lock_dir, so = NULL, runtime_libs = character()) {
  lock <- cuplyr_runtime_lock(lock_dir, "linux-x86_64")
  row <- cuplyr_binding_row(lock, p180t_minor())
  runtime <- cuplyr_runtime_dir(cache, lock)
  bdir <- cuplyr_binding_dir(cache, lock, row, p180t_minor())
  dir.create(file.path(runtime, "lib"), recursive = TRUE, showWarnings = FALSE)
  for (f in runtime_libs) file.create(file.path(runtime, "lib", f))
  writeLines("cuplyr runtime", file.path(runtime, "COMPLETE"))
  dir.create(file.path(bdir, "lib"), recursive = TRUE, showWarnings = FALSE)
  so_path <- file.path(bdir, "lib", "cuplyr.so")
  if (is.null(so)) writeLines("this is not a shared library", so_path) else file.copy(so, so_path)
  writeLines("cuplyr binding", file.path(bdir, "COMPLETE"))
  invisible(list(runtime = runtime, binding = bdir))
}

# A fake cuplyr.so (C, compiled with cc) registering every routine of the
# manifest; cuplyr_build_versions() reports a managed binding of p180t_lock()
# for this R, gpu_driver_version() returns `driver`, gpu_is_available() FALSE (no
# device), every other routine NULL.
p180t_fake_binding <- function(dir, driver = 13000L) {
  p179_skip_unless_tools()
  m <- utils::read.delim(system.file("native-symbols.tsv", package = "cuplyr"),
                         colClasses = "character", quote = "", comment.char = "")
  m$nargs <- as.integer(m$nargs)
  versions <- c(libcudf = "26.10.2", rmm = "26.10.0", cuda_runtime = "13.3",
                r = as.character(getRversion()))
  q <- function(x) paste0("\"", x, "\"")
  fns <- vapply(seq_len(nrow(m)), function(i) {
    n <- m$nargs[[i]]
    params <- if (n == 0L) "void" else paste0("SEXP a", seq_len(n), collapse = ", ")
    body <- switch(m$symbol[[i]],
      "_cuplyr_cuplyr_build_versions" = "return fake_versions();",
      "_cuplyr_gpu_driver_version" = sprintf("return ScalarInteger(%d);", as.integer(driver)),
      "_cuplyr_gpu_is_available" = "return ScalarLogical(0);",
      "return R_NilValue;"
    )
    sprintf("static SEXP f%d(%s) { %s }", i, params, body)
  }, "")
  code <- c(
    "#include <R.h>", "#include <Rinternals.h>", "#include <R_ext/Rdynload.h>",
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
    "static const R_CallMethodDef calls[] = {",
    sprintf('  {"%s", (DL_FUNC) &f%d, %d},', m$symbol, seq_len(nrow(m)), m$nargs),
    "  {NULL, NULL, 0}", "};",
    "void R_init_cuplyr(DllInfo *dll) {",
    "  R_registerRoutines(dll, NULL, calls, NULL, NULL);",
    "  R_useDynamicSymbols(dll, FALSE);",
    "}"
  )
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  p179_cc(file.path(dir, "cuplyr.so"), "cuplyr.so", code = code,
          extra = shQuote(paste0("-I", R.home("include"))))
}

# The child: load this tree (not attached), replace the seams of `case`, point
# HOME at `home`, then call every report, has_gpu(), a GPU call, and the
# backend info again.
p180t_child <- function(root, home, lock, mocks, dyn_load_error, libcudf) {
  suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE, attach = FALSE,
                                     export_all = TRUE, helpers = FALSE,
                                     attach_testthat = FALSE))
  ns <- asNamespace("cuplyr")
  quiet <- function(expr) {
    msgs <- character()
    warns <- character()
    out <- utils::capture.output(value <- withCallingHandlers(
      tryCatch(expr, error = function(e) structure(list(message = conditionMessage(e)),
                                                   class = "p180t_error")),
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
  }
  seams <- list()
  if (!is.null(lock)) seams$cuplyr_runtime_lock_dir <- function() lock
  if ("no_package_binding" %in% mocks) seams$cuplyr_package_binding_path <- function() ""
  if ("darwin" %in% mocks) {
    seams$cuplyr_platform <- function() list(os = "Darwin", arch = "arm64", glibc = NA_character_)
  }
  if (!is.null(dyn_load_error)) {
    seams$cuplyr_dyn_load <- function(path, ...) {
      stop(sprintf(dyn_load_error, path, path), call. = FALSE)
    }
  }
  if (!is.null(libcudf)) seams$loaded_libcudf_path <- function(...) libcudf
  if (length(seams) > 0L) {
    do.call(testthat::local_mocked_bindings, c(seams, list(.package = "cuplyr", .env = environment())))
  }
  withr::local_envvar(HOME = home)

  info_before_q <- quiet(ns$cuplyr_backend_info())
  info_before <- info_before_q$value
  deps <- quiet(ns$check_deps())
  verify <- quiet(ns$verify_installation())
  diag <- quiet(ns$diagnostics(redact = FALSE))
  diag_red <- quiet(ns$diagnostics(redact = TRUE))
  diag_json <- quiet(ns$diagnostics(redact = TRUE, format = "json"))
  details <- quiet(ns$gpu_details())
  show <- quiet(ns$show_gpu())
  gpu <- quiet(ns$has_gpu())
  err <- tryCatch({
    ns$cuplyr_require_backend()
    NULL
  }, error = function(e) list(class = class(e), message = conditionMessage(e)))
  info_after_q <- quiet(ns$cuplyr_backend_info())
  info_after <- info_after_q$value
  printed <- utils::capture.output(print(info_after))
  binding <- Filter(function(ch) grepl("binding", ch$name, ignore.case = TRUE),
                    if (is.list(deps$value)) deps$value$checks else list())
  list(
    info_before = unclass(info_before), info_after = unclass(info_after), printed = printed,
    info_warnings = c(info_before_q$warnings, info_after_q$warnings),
    deps = deps, binding = binding, verify = verify, diag = diag, diag_red = diag_red,
    diag_json = diag_json, details = details, show = show, gpu = gpu, err = err,
    dlls = unname(vapply(Filter(function(d) identical(unclass(d)[["name"]], "cuplyr"),
                                unclass(getLoadedDLLs())),
                         function(d) unclass(d)[["path"]], ""))
  )
}

# Set up `case` under a fresh HOME, run the child, check every report against
# the loader's error.
p180t_check <- function(case) {
  root <- p180t_root()
  skip_if(is.null(root), "package source tree not available in this test context")
  skip_if_not_installed("pkgload")
  skip_if_not_installed("withr")
  home <- normalizePath(withr::local_tempdir("p180t-home-"))
  cache <- file.path(home, ".cache", "R", "cuplyr")
  lock_dir <- p180t_lock(file.path(home, "lock"), r_versions = case$r_versions %||% p180t_minor())
  setup <- case$setup %||% function(home, cache, lock_dir) list()
  extra <- setup(home, cache, lock_dir)
  if (is.function(case$skip_unless)) case$skip_unless(home, cache, lock_dir)
  env <- c(CUPLYR_BINDING = extra$binding %||% "", CUPLYR_CACHE_DIR = cache,
           CUPLYR_DISABLE_GPU = "")
  res <- gpu_child_r(p180t_child, args = list(
    root = root, home = home, lock = lock_dir, mocks = case$mocks %||% character(),
    dyn_load_error = case$dyn_load_error, libcudf = extra$libcudf
  ), env = env)

  label <- function(what) paste0(case$name, ": ", what)

  # the loader: the case's class, a message that names the fix
  expect_false(is.null(res$err), label = label("the GPU call failed"))
  if (is.null(res$err)) {
    return(invisible(res))
  }
  msg <- res$err$message
  expect_true(case$class %in% res$err$class, label = label(paste0(
    "class ", case$class, " in c(", paste(res$err$class, collapse = ", "), ")")))
  expect_true("cuplyr_binding_error" %in% res$err$class, label = label("cuplyr_binding_error"))
  for (fix in case$fix) {
    expect_match(msg, fix, fixed = TRUE, label = label("the loader's message"))
  }

  # has_gpu(): FALSE, without a word
  expect_identical(res$gpu$value, FALSE, label = label("has_gpu()"))
  expect_length(c(res$gpu$output, res$gpu$messages, res$gpu$warnings), 0L)

  # cuplyr_backend_info(): what stands in the way, the loader's own text, without a warning
  expect_length(res$info_warnings, 0L)
  expect_identical(res$info_after$binding_error, msg, label = label("binding_error after the call"))
  expect_true(is.na(res$info_after$loaded_binding), label = label("loaded_binding"))
  expect_match(paste(res$printed, collapse = "\n"), msg, fixed = TRUE,
               label = label("print(cuplyr_backend_info())"))
  if (isTRUE(case$preload)) {
    expect_identical(res$info_before$binding_error, msg,
                     label = label("binding_error before any load"))
  } else {
    expect_true(is.na(res$info_before$binding_error),
                label = label("binding_error before any load (a load is needed to know)"))
  }

  # check_deps(): a failed GPU binding check with the loader's message
  expect_false(inherits(res$deps$value, "p180t_error"), label = label("check_deps() did not fail"))
  expect_length(res$binding, 1L)
  if (length(res$binding) == 1L) {
    expect_identical(res$binding[[1]]$ok, FALSE, label = label("check_deps() binding ok"))
    expect_identical(res$binding[[1]]$message, msg, label = label("check_deps() binding message"))
  }
  expect_match(paste(res$deps$output, collapse = "\n"), msg, fixed = TRUE,
               label = label("check_deps() output"))

  # verify_installation()
  expect_false(isTRUE(res$verify$value$ok), label = label("verify_installation() ok"))
  expect_match(paste(res$verify$output, collapse = "\n"), msg, fixed = TRUE,
               label = label("verify_installation() output"))

  # gpu_details(), show_gpu()
  expect_identical(res$details$value$available, FALSE, label = label("gpu_details() available"))
  expect_identical(res$details$value$backend_error, msg, label = label("gpu_details() backend_error"))
  expect_match(paste(res$show$output, collapse = "\n"), msg, fixed = TRUE,
               label = label("show_gpu() output"))

  # diagnostics(): the message in the text report and in the list
  expect_false(inherits(res$diag$value, "p180t_error"), label = label("diagnostics() did not fail"))
  expect_match(paste(res$diag$output, collapse = "\n"), msg, fixed = TRUE,
               label = label("diagnostics() output"))
  expect_identical(res$diag$value$gpu$backend_error, msg, label = label("diagnostics()$gpu$backend_error"))

  # diagnostics(redact = TRUE): HOME nowhere, in any field, list or JSON; the fix still there
  strings <- unlist(res$diag_red$value, use.names = FALSE)
  strings <- as.character(strings)
  expect_false(any(grepl(home, strings, fixed = TRUE)),
               label = label(paste0("HOME in diagnostics(redact = TRUE)'s list: ",
                                    paste(strings[grepl(home, strings, fixed = TRUE)], collapse = " | "))))
  red_text <- paste(res$diag_red$output, collapse = "\n")
  expect_false(grepl(home, red_text, fixed = TRUE), label = label("HOME in diagnostics(redact = TRUE)'s text"))
  json <- paste(res$diag_json$output, collapse = "\n")
  expect_false(grepl(home, json, fixed = TRUE), label = label("HOME in diagnostics(redact = TRUE, format = \"json\")"))
  json_strings <- as.character(unlist(res$diag_json$value, use.names = FALSE))
  expect_false(any(grepl(home, json_strings, fixed = TRUE)),
               label = label("HOME in the list diagnostics(format = \"json\") returns"))
  red_error <- res$diag_red$value$gpu$backend_error
  expect_true(is.character(red_error) && length(red_error) == 1L,
              label = label("redacted gpu$backend_error is a string"))
  for (fix in case$json_fix %||% case$fix) {
    expect_match(json, fix, fixed = TRUE, label = label("the fix in the redacted JSON"))
    expect_match(red_error, fix, fixed = TRUE, label = label("the fix in the redacted backend_error"))
  }

  invisible(res)
}

p180t_dlerror <- paste0("unable to load shared object '%s':\n",
                        "  libcuda.so.1: cannot open shared object file: No such file or directory")
p180t_glibcxx <- paste0("unable to load shared object '%s':\n",
                        "  /opt/old/lib/libstdc++.so.6: version `GLIBCXX_3.4.32' not found ",
                        "(required by %s)")

# --- what is known before loading ---------------------------------------------------

test_that("nothing installed: every report says to run cuplyr_install(), as the loader does", {
  p180t_check(list(
    name = "not installed", class = "cuplyr_error_backend_not_installed", preload = TRUE,
    mocks = "no_package_binding", fix = c("cuplyr_install()", "about 455 MB")
  ))
})

test_that("no binding for this R: every report names the R version, as the loader does", {
  p180t_check(list(
    name = "R version", class = "cuplyr_error_backend_r_version", preload = TRUE,
    mocks = "no_package_binding", r_versions = c("4.0", "4.1"),
    fix = c(paste0("R ", p180t_minor()), "4.1")
  ))
})

test_that("an unsupported platform: every report names what is supported, as the loader does", {
  p180t_check(list(
    name = "platform", class = "cuplyr_error_backend_platform", preload = TRUE,
    mocks = c("no_package_binding", "darwin"), fix = c("Linux", "x86_64", "2.28")
  ))
})

test_that("a CUPLYR_BINDING that does not exist: every report names the variable, as the loader does", {
  p180t_check(list(
    name = "missing CUPLYR_BINDING", class = "cuplyr_error_backend_corrupt", preload = TRUE,
    setup = function(home, cache, lock_dir) {
      list(binding = file.path(home, "no-such-dir", "cuplyr.so"))
    },
    fix = "CUPLYR_BINDING"
  ))
})

test_that("another libcudf in the process: every report names it, as the loader does", {
  p180t_check(list(
    name = "libcudf conflict", class = "cuplyr_error_backend_libcudf_conflict", preload = TRUE,
    mocks = "no_package_binding",
    setup = function(home, cache, lock_dir) {
      p180t_install(cache, lock_dir)
      list(libcudf = file.path(home, "venv", "lib", "libcudf.so"))
    },
    fix = c("libcudf.so", "Restart R")
  ))
})

test_that("a runtime library that can't be read: every report says to audit and reinstall, as the loader does", {
  p180t_check(list(
    name = "unreadable runtime library", class = "cuplyr_error_backend_corrupt", preload = TRUE,
    mocks = "no_package_binding",
    setup = function(home, cache, lock_dir) {
      p180t_install(cache, lock_dir, runtime_libs = "librmm.so")
      list()
    },
    fix = c("librmm.so", "cuplyr_runtime_audit()", "cuplyr_install(reinstall = TRUE)")
  ))
})

test_that("a runtime library that can't be opened: no warning, and every report names the file, as the loader does", {
  p180t_check(list(
    name = "runtime library not readable", class = "cuplyr_error_backend_corrupt", preload = TRUE,
    mocks = "no_package_binding",
    setup = function(home, cache, lock_dir) {
      p <- p180t_install(cache, lock_dir, runtime_libs = "librmm.so")
      Sys.chmod(file.path(p$runtime, "lib", "librmm.so"), "000")
      list()
    },
    # root reads a file whatever its mode
    skip_unless = function(home, cache, lock_dir) {
      libs <- list.files(cache, pattern = "^librmm[.]so$", recursive = TRUE, full.names = TRUE)
      skip_if(length(libs) != 1L || file.access(libs, 4L) == 0L,
              "a mode-000 file is readable here (running as root)")
    },
    fix = c("librmm.so", "cuplyr_runtime_audit()", "cuplyr_install(reinstall = TRUE)")
  ))
})

# --- what only a load shows ------------------------------------------------------------

test_that("a driver that reports no CUDA version after the binding loaded: every report says to install the driver, as the loader does", {
  # The CUDA 13 runtime libraries load without libcuda.so.1 and look for the
  # driver on first use, so a machine without a driver (or with only a stub)
  # loads the binding and then gets driver version 0.
  p180t_check(list(
    name = "no driver after load", class = "cuplyr_error_backend_no_driver", preload = FALSE,
    mocks = "no_package_binding",
    setup = function(home, cache, lock_dir) {
      so <- p180t_fake_binding(file.path(home, "fake"), driver = 0L)
      p180t_install(cache, lock_dir, so = so)
      list()
    },
    fix = c("NVIDIA driver", "--gpus all")
  ))
})

test_that("no NVIDIA driver: every report names libcuda.so.1, as the loader does", {
  p180t_check(list(
    name = "no driver", class = "cuplyr_error_backend_no_driver", preload = FALSE,
    mocks = "no_package_binding", dyn_load_error = p180t_dlerror,
    setup = function(home, cache, lock_dir) {
      p180t_install(cache, lock_dir)
      list()
    },
    fix = c("libcuda.so.1", "NVIDIA driver")
  ))
})

test_that("a driver too old: every report gives the versions, as the loader does", {
  p180t_check(list(
    name = "old driver", class = "cuplyr_error_backend_old_driver", preload = FALSE,
    mocks = "no_package_binding",
    setup = function(home, cache, lock_dir) {
      so <- p180t_fake_binding(file.path(home, "fake"), driver = 12080L)
      p180t_install(cache, lock_dir, so = so)
      list()
    },
    fix = c("12.8", "580.65.06")
  ))
})

test_that("an installed binding that is not a library: every report says to audit and reinstall, as the loader does", {
  p180t_check(list(
    name = "not a library", class = "cuplyr_error_backend_corrupt", preload = FALSE,
    mocks = "no_package_binding",
    setup = function(home, cache, lock_dir) {
      p180t_install(cache, lock_dir)
      list()
    },
    fix = c("cuplyr_runtime_audit()", "cuplyr_install(reinstall = TRUE)")
  ))
})

test_that("an old libstdc++: every report names LD_LIBRARY_PATH, as the loader does", {
  p180t_check(list(
    name = "libstdc++", class = "cuplyr_error_backend_system_library", preload = FALSE,
    mocks = "no_package_binding", dyn_load_error = p180t_glibcxx,
    setup = function(home, cache, lock_dir) {
      p180t_install(cache, lock_dir)
      list()
    },
    fix = c("libstdc++", "LD_LIBRARY_PATH")
  ))
})

# --- a usable binding ---------------------------------------------------------------------

test_that("a binding that loads: every report names the same source and file, and no problem", {
  root <- p180t_root()
  skip_if(is.null(root), "package source tree not available in this test context")
  skip_if_not_installed("pkgload")
  home <- normalizePath(withr::local_tempdir("p180t-home-"))
  so <- p180t_fake_binding(file.path(home, "fake"))
  lock_dir <- p180t_lock(file.path(home, "lock"))

  res <- gpu_child_r(function(root, home, lock) {
    suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE, attach = FALSE,
                                       export_all = TRUE, helpers = FALSE,
                                       attach_testthat = FALSE))
    ns <- asNamespace("cuplyr")
    testthat::local_mocked_bindings(cuplyr_runtime_lock_dir = function() lock, .package = "cuplyr")
    withr::local_envvar(HOME = home)
    out <- utils::capture.output({
      deps <- ns$check_deps()
      verify <- ns$verify_installation()
      diag <- ns$diagnostics(redact = FALSE)
    })
    binding <- Filter(function(ch) grepl("binding", ch$name, ignore.case = TRUE), deps$checks)
    list(info = unclass(ns$cuplyr_backend_info()), binding = binding,
         verify_source = verify$binding_source, diag_source = diag$binding_source,
         diag_path = diag$cuplyr_so_path)
  }, args = list(root = root, home = home, lock = lock_dir),
  env = c(CUPLYR_BINDING = so, CUPLYR_CACHE_DIR = file.path(home, "cache"), CUPLYR_DISABLE_GPU = ""))

  expect_identical(res$info$binding_source, "CUPLYR_BINDING")
  expect_true(is.na(res$info$binding_error))
  expect_identical(normalizePath(res$info$loaded_binding), normalizePath(so))
  expect_length(res$binding, 1L)
  if (length(res$binding) == 1L) {
    expect_true(isTRUE(res$binding[[1]]$ok))
    expect_match(res$binding[[1]]$message, "CUPLYR_BINDING", fixed = TRUE)
  }
  expect_identical(res$verify_source, "CUPLYR_BINDING")
  expect_identical(res$diag_source, "CUPLYR_BINDING")
  expect_identical(normalizePath(res$diag_path), normalizePath(so))
})
