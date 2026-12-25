# #309: cuplyr_install() and the loader check what they can before the work, and
# say what is wrong.
#   1. the NVIDIA driver is checked before the download (a warning), the GPU's
#      compute capability at load (an error below 7.5);
#   2. a cache on a noexec mount is named as such, at install and at load;
#   3. before R 4.5, the glibc and binding checks come before the digest prompt;
#   4. the log of a failed source build is kept in the cache;
#   5. the binding carries the hash of its sources, compared at load;
#   6. an interactive session says when it loads the managed or source runtime.
#
# Nothing here downloads anything real or writes outside temporary directories:
# the installer runs on the fake wheels of helper-parity-179.R and the fake
# source builds of helper-parity-183.R, and loads happen in child processes.

# --- helpers ---------------------------------------------------------------------------

# Keep this session's binding error and failure as they were (a load failure is
# sticky).
p309_local_binding_state <- function(env = parent.frame()) {
  saved <- list(error = .cuplyr_binding$error, failure = .cuplyr_binding$failure)
  withr::defer({
    .cuplyr_binding$error <- saved$error
    .cuplyr_binding$failure <- saved$failure
  }, envir = env)
}

# A source build of fake sources against a fake prefix, in a temporary cache (as
# test-parity-183-source-build.R starts one).
p309_source_start <- function(..., env = parent.frame()) {
  p183_skip_unless_tools()
  b <- p183_local_build(p183_fake_sources(..., env = env), env = env)
  b$prefix <- p183_fake_prefix(env = env)
  b
}

# A source build against `prefix` is an install error whose message has `pattern`.
# Returns the message.
p309_source_refused <- function(prefix, pattern, ...) {
  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  msg <- conditionMessage(err)
  expect_match(msg, pattern, ...)
  invisible(msg)
}

# Nothing was built and nothing is left over from trying.
p309_source_nothing <- function(b) {
  expect_true(is.na(cuplyr_backend_info()$source_build_path))
  expect_length(p183_staging_left(b$cache), 0L)
}

# A complete source build of fake sources whose binding loads all the way
# (p183_loadable_code()), with nothing else in the way.
p309_built <- function(env = parent.frame()) {
  p183_skip_unless_tools()
  skip_if_no_source_tree()
  skip_if_not_installed("pkgload")
  src <- p183_fake_sources(code = p183_loadable_code(), env = env)
  b <- p183_local_build(src, env = env)
  lock <- p183_lock(b$hash, env = env)
  p179_use_lock(lock, env = env)
  testthat::local_mocked_bindings(cuplyr_package_binding_path = function() "", .env = env)
  prefix <- p183_fake_prefix(env = env)
  info <- p183_install(prefix)
  c(b, list(lock = lock, prefix = prefix, info = info,
            so = file.path(info$source_build_path, "lib", "cuplyr.so")))
}

# A fake binding that loads all the way, reporting `versions` from
# cuplyr_build_versions(), compiled into a new temporary directory.
p309_fake_binding <- function(versions, env = parent.frame()) {
  dir <- withr::local_tempdir("p309-so-", .local_envir = env)
  p179_cc(file.path(dir, "cuplyr.so"), "cuplyr.so", code = p183_loadable_code(versions = versions),
          extra = shQuote(paste0("-I", R.home("include"))))
}

# Load the binding in a fresh child process (the package from source, the lock,
# binding path and source hash of `x`), optionally with the device's compute
# capability `cc` faked and rlang's interactive switch set. Returns
# list(err = NULL | list(message, class), msgs = list of list(text, class)).
p309_child_load <- function(x, binding = "", cc = NULL, interactive = FALSE) {
  gpu_child_r(function(root, lock, hash, cc, interactive) {
    suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE, attach = FALSE,
                                       export_all = TRUE, helpers = FALSE,
                                       attach_testthat = FALSE))
    ns <- asNamespace("cuplyr")
    mocks <- list(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      cuplyr_source_hash = function() hash
    )
    if (!is.null(cc)) {
      mocks$cuplyr_device_compute_capability <- function(...) cc
    }
    do.call(testthat::local_mocked_bindings, c(mocks, list(.package = "cuplyr", .env = environment())))
    options(rlang_interactive = interactive)
    msgs <- list()
    err <- tryCatch(
      withCallingHandlers({
        ns$cuplyr_require_backend()
        NULL
      }, message = function(m) {
        msgs[[length(msgs) + 1L]] <<- list(text = conditionMessage(m), class = class(m))
        invokeRestart("muffleMessage")
      }),
      error = function(e) list(message = conditionMessage(e), class = class(e))
    )
    list(err = err, msgs = msgs)
  }, args = list(root = cuplyr_source_root(), lock = x$lock, hash = x$hash, cc = cc,
                 interactive = interactive),
  env = c(CUPLYR_BINDING = binding, CUPLYR_CACHE_DIR = x$cache, CUPLYR_DISABLE_GPU = ""))
}

# cuplyr_install() on the p179 fixture with `driver` as the installed NVIDIA
# driver's version. Returns list(info, warnings, events): `events` records
# "warning" and "download" in the order they happened.
p309_install_with_driver <- function(driver, ...) {
  orig_download <- cuplyr_download_file
  events <- character()
  warnings <- list()
  testthat::local_mocked_bindings(
    cuplyr_nvidia_driver_version = function(...) driver,
    cuplyr_download_file = function(url, destfile, quiet = TRUE) {
      events <<- c(events, "download")
      orig_download(url, destfile, quiet)
    },
    ...
  )
  info <- withCallingHandlers(
    cuplyr_install(quiet = TRUE),
    warning = function(w) {
      warnings[[length(warnings) + 1L]] <<- w
      events <<- c(events, "warning")
      invokeRestart("muffleWarning")
    }
  )
  list(info = info, warnings = warnings, events = events)
}

# --- 1. the driver before the download ----------------------------------------------------

test_that("with no NVIDIA driver, the install warns before it downloads anything, and completes", {
  fx <- p179_start()

  out <- p309_install_with_driver(NA_character_)

  expect_length(out$warnings, 1L)
  w <- out$warnings[[1L]]
  expect_s3_class(w, "cuplyr_install_warning")
  expect_match(conditionMessage(w), "driver")
  # the lock's Minimum-Driver (p179_dcf())
  expect_match(conditionMessage(w), "580.65.06", fixed = TRUE)
  expect_identical(out$events[[1L]], "warning")
  expect_true("download" %in% out$events)
  expect_true(out$info$runtime_installed)
  expect_true(out$info$binding_installed)
})

test_that("a driver older than the lock's minimum is a warning naming both versions, and the install completes", {
  fx <- p179_start()

  out <- p309_install_with_driver("535.54.03")

  expect_length(out$warnings, 1L)
  w <- out$warnings[[1L]]
  expect_s3_class(w, "cuplyr_install_warning")
  expect_match(conditionMessage(w), "535.54.03", fixed = TRUE)
  expect_match(conditionMessage(w), "580.65.06", fixed = TRUE)
  expect_identical(out$events[[1L]], "warning")
  expect_true(out$info$runtime_installed)
  expect_true(out$info$binding_installed)
})

test_that("a driver at or above the lock's minimum gives no warning", {
  fx <- p179_start()

  out <- p309_install_with_driver("580.65.06")
  expect_length(out$warnings, 0L)
  expect_true(out$info$binding_installed)
})

test_that("a missing driver is said once, even when the test-load then fails for libcuda.so.1", {
  fx <- p179_start()

  out <- p309_install_with_driver(NA_character_, cuplyr_child_load = function(...) {
    list(ok = FALSE, message = "unable to load shared object 'x/libbar.so':\n  libcuda.so.1: cannot open shared object file: No such file or directory")
  })

  expect_length(out$warnings, 1L)
  expect_true(out$info$runtime_installed)
  expect_true(out$info$binding_installed)
})

# --- 1. the compute capability at load ------------------------------------------------------

test_that("a GPU below compute capability 7.5 is refused at load with a classed error", {
  x <- p309_built()

  res <- p309_child_load(x, cc = "7.0")

  expect_false(is.null(res$err))
  expect_true("cuplyr_error_backend_unsupported_gpu" %in% res$err$class, label = paste(res$err$class, collapse = ", "))
  expect_true("cuplyr_binding_error" %in% res$err$class)
  expect_match(res$err$message, "7.0", fixed = TRUE)
  expect_match(res$err$message, "7.5", fixed = TRUE)
})

test_that("compute capability 7.5 loads; in an interactive session the runtime's load is announced once", {
  x <- p309_built()

  res <- p309_child_load(x, cc = "7.5", interactive = TRUE)

  expect_null(res$err)
  expect_length(res$msgs, 1L)
  m <- res$msgs[[1L]]
  expect_true("packageStartupMessage" %in% m$class, label = paste(m$class, collapse = ", "))
  expect_match(m$text, x$info$source_build_path, fixed = TRUE)
})

test_that("the compute capability is read from the loaded binding", {
  skip_if_no_gpu()
  dll <- getLoadedDLLs()[["cuplyr"]]
  routines <- getDLLRegisteredRoutines(dll)$.Call

  cc <- cuplyr_device_compute_capability(routines)

  expect_identical(cc, gpu_info()$compute_capability)
  expect_true(utils::compareVersion(cc, "7.5") >= 0L)
})

# --- 6. the loading line --------------------------------------------------------------------

test_that("a non-interactive session loads the source build without a message", {
  x <- p309_built()

  res <- p309_child_load(x, interactive = FALSE)

  expect_null(res$err)
  expect_length(res$msgs, 0L)
})

# --- 5. the source hash in the binding ------------------------------------------------------

test_that("a CUPLYR_BINDING built from the same sources loads, without a loading message", {
  x <- p309_built()
  so <- p309_fake_binding(c(libcudf = "26.10.2", rmm = "26.10.0", cuda_runtime = "13.3",
                            r = as.character(getRversion()), source_sha256 = x$hash))

  res <- p309_child_load(x, binding = so, interactive = TRUE)

  expect_null(res$err)
  expect_length(res$msgs, 0L)
})

test_that("a CUPLYR_BINDING built from other sources is refused, naming the file, both hashes and a rebuild", {
  x <- p309_built()
  other <- strrep("e", 64L)
  so <- p309_fake_binding(c(libcudf = "26.10.2", rmm = "26.10.0", cuda_runtime = "13.3",
                            r = as.character(getRversion()), source_sha256 = other))

  res <- p309_child_load(x, binding = so)

  expect_false(is.null(res$err))
  expect_true("cuplyr_binding_error" %in% res$err$class)
  expect_match(res$err$message, so, fixed = TRUE)
  expect_match(res$err$message, substr(other, 1L, 12L), fixed = TRUE)
  expect_match(res$err$message, substr(x$hash, 1L, 12L), fixed = TRUE)
  expect_match(res$err$message, "rebuild", ignore.case = TRUE)
})

test_that("the binding's sources hold the recorded hash in a generated file the hash leaves out", {
  rec <- system.file("binding-source.sha256", package = "cuplyr")
  dir <- system.file("binding", package = "cuplyr")
  gen <- file.path(dir, "src", "source_hash.cpp")
  skip_if(!nzchar(rec) || !nzchar(dir), "no binding sources in this install")
  recorded <- trimws(readLines(rec, n = 1L, warn = FALSE))

  expect_true(file.exists(gen))
  expect_true(any(grepl(recorded, readLines(gen, warn = FALSE), fixed = TRUE)))

  # a copy of the hashed sources plus the generated file
  files <- c(cuplyr_binding_tree_files(dir), "src/source_hash.cpp")
  expect_false("src/source_hash.cpp" %in% cuplyr_binding_tree_files(dir))
  copy <- withr::local_tempdir("p309-src-")
  for (f in unique(files)) {
    dir.create(dirname(file.path(copy, f)), recursive = TRUE, showWarnings = FALSE)
    file.copy(file.path(dir, f), file.path(copy, f))
  }
  expect_identical(cuplyr_binding_tree_hash(copy), recorded)
  # the generated file does not count ...
  cat("// edited\n", file = file.path(copy, "src", "source_hash.cpp"), append = TRUE)
  expect_identical(cuplyr_binding_tree_hash(copy), recorded)
  # ... every other source does
  other <- setdiff(cuplyr_binding_tree_files(copy), "src/source_hash.cpp")[[1L]]
  cat("\n", file = file.path(copy, other), append = TRUE)
  expect_false(identical(cuplyr_binding_tree_hash(copy), recorded))
})

test_that("the loaded binding reports the hash of the sources it was built from", {
  skip_if_no_binding()

  v <- cuplyr_build_versions()

  expect_true("source_sha256" %in% names(v))
  expect_identical(unname(v[["source_sha256"]]), cuplyr_source_hash())
})

# --- 2. noexec ----------------------------------------------------------------------------

test_that("a runtime library that can't be mapped is named a noexec problem, not a damaged runtime", {
  texts <- c(
    "unable to load shared object '/c/runtime-v1/linux-x86_64/abc/lib/libcudf.so':\n  /c/runtime-v1/linux-x86_64/abc/lib/libcudf.so: failed to map segment from shared object",
    "unable to load shared object '/c/runtime-v1/linux-x86_64/abc/lib/libcudf.so':\n  /c/runtime-v1/linux-x86_64/abc/lib/libcudf.so: Operation not permitted"
  )
  managed <- list(source = "managed", runtime = "/c/runtime-v1/linux-x86_64/abc",
                  path = "/c/bindings-v1/linux-x86_64/r-4.6/x/abc/lib/cuplyr.so",
                  lock = list(min_driver = "580.65.06", cuda = "13.3"))
  source <- list(source = "source", prefix = "/opt/rapids",
                 path = "/c/source-builds-v1/linux-x86_64/r-4.6/abcd/lib/cuplyr.so")
  for (res in list(managed, source)) {
    for (text in texts) {
      err <- local({
        p309_local_binding_state()
        tryCatch(cuplyr_load_failure(res, res$path, text), error = function(e) e)
      })
      info <- paste(res$source, text)
      expect_s3_class(err, "cuplyr_error_backend_noexec")
      expect_s3_class(err, "cuplyr_binding_error")
      msg <- conditionMessage(err)
      expect_match(msg, "noexec", fixed = TRUE, info = info)
      expect_match(msg, "CUPLYR_CACHE_DIR", fixed = TRUE, info = info)
      expect_no_match(msg, "damaged|reinstall|cuplyr_runtime_audit", info = info)
    }
  }
})

test_that("an install into a cache where files can't be executed stops before any download", {
  fx <- p179_start()
  local_mocked_bindings(
    cuplyr_cache_can_execute = function(...) FALSE,
    cuplyr_download_file = function(...) stop("no download expected")
  )

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "noexec", fixed = TRUE)
  expect_match(conditionMessage(err), "CUPLYR_CACHE_DIR", fixed = TRUE)
  p179_expect_nothing_installed(fx$cache)
})

test_that("an install with nothing to do doesn't test the cache for execution", {
  fx <- p179_start()
  cuplyr_install(quiet = TRUE)
  local_mocked_bindings(cuplyr_cache_can_execute = function(...) stop("not expected"))

  expect_no_error(cuplyr_install(quiet = TRUE))
})

test_that("a source build into a cache where files can't be executed stops before configure runs", {
  b <- p309_source_start()
  local_mocked_bindings(cuplyr_cache_can_execute = function(...) FALSE)

  msg <- p309_source_refused(b$prefix, "noexec", fixed = TRUE)
  expect_match(msg, "CUPLYR_CACHE_DIR", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
  p309_source_nothing(b)
})

test_that("the execution test passes on an ordinary directory and leaves nothing behind", {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  dir <- withr::local_tempdir("p309-exec-")

  expect_true(isTRUE(cuplyr_cache_can_execute(dir)))
  expect_length(list.files(dir, all.files = TRUE, no.. = TRUE), 0L)
})

# --- 3. no digest prompt before the glibc and binding checks ---------------------------------

# This R as one before 4.5 without digest: hashing a file would ask for it.
p309_no_digest <- function(env = parent.frame()) {
  testthat::local_mocked_bindings(
    cuplyr_tools_sha256 = function() NULL,
    cuplyr_has_digest = function() FALSE,
    cuplyr_sha256 = function(...) stop("p309: the digest package would be asked for"),
    cuplyr_download_file = function(...) stop("no download expected"),
    .env = env
  )
}

p309_all_messages <- function(err) {
  out <- character()
  while (!is.null(err)) {
    out <- c(out, conditionMessage(err))
    err <- err$parent
  }
  paste(out, collapse = "\n")
}

test_that("with no binding published for this R, the refusal comes before any digest prompt", {
  fx <- p179_start(lock = FALSE)
  brows <- fx$binding_rows
  brows$r_version <- "3.9"
  p179_use_lock(p179_lock_dir(fx, binding_rows = brows))
  p309_no_digest()

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
  msg <- p309_all_messages(err)
  expect_match(msg, p179_r_minor(), fixed = TRUE)
  expect_no_match(msg, "digest")
  expect_false(dir.exists(fx$cache))
})

test_that("with a glibc below the floor, the refusal comes before any digest prompt", {
  fx <- p179_start()
  p309_no_digest()
  local_mocked_bindings(cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.17"))

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
  msg <- p309_all_messages(err)
  expect_match(msg, "2.28", fixed = TRUE)
  expect_no_match(msg, "digest")
  expect_false(dir.exists(fx$cache))
})

test_that("once the preflight passes, the runtime id is still made with digest", {
  fx <- p179_start()
  p309_no_digest()

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
  expect_match(p309_all_messages(err), "p309: the digest package would be asked for", fixed = TRUE)
  expect_false(dir.exists(file.path(fx$cache, "runtime-v1")))
})

# --- 4. the log of a failed source build ------------------------------------------------------

p309_logs_in <- function(msg) {
  logs <- regmatches(msg, gregexpr("/[^ \n'\"`]+\\.log", msg))[[1L]]
  logs[file.exists(logs)]
}

test_that("the log of a failed source build is kept in the cache, where leftover cleaning keeps it", {
  b <- p309_source_start()
  withr::local_envvar(P183_FAIL_CONFIGURE = "1")

  msg <- p309_source_refused(b$prefix, "marker-c7731", fixed = TRUE)
  kept <- p309_logs_in(msg)
  expect_length(kept, 1L)
  kept <- normalizePath(kept[[1L]])
  expect_true(startsWith(kept, paste0(normalizePath(b$cache), "/")), label = kept)
  expect_false(grepl(cuplyr_scratch_pattern, basename(kept)))
  expect_match(paste(readLines(kept), collapse = "\n"), "marker-c7731", fixed = TRUE)

  cuplyr_remove_leftovers(b$cache)
  expect_true(file.exists(kept))
})

test_that("the next failed source build replaces the kept log", {
  b <- p309_source_start()
  withr::local_envvar(P183_FAIL_CONFIGURE = "1")
  first <- normalizePath(p309_logs_in(p309_source_refused(b$prefix, "marker-c7731", fixed = TRUE))[[1L]])
  withr::local_envvar(P183_FAIL_CONFIGURE = NA, P183_FAIL_MAKE = "1")

  second <- p309_logs_in(p309_source_refused(b$prefix, "marker-m4410", fixed = TRUE))

  expect_length(second, 1L)
  second <- normalizePath(second[[1L]])
  text <- paste(readLines(second), collapse = "\n")
  expect_match(text, "marker-m4410", fixed = TRUE)
  expect_no_match(text, "marker-c7731", fixed = TRUE)
  logs <- list.files(b$cache, pattern = "\\.log$", recursive = TRUE, all.files = TRUE)
  expect_length(logs, 1L)
})
