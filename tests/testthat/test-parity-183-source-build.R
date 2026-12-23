# cuplyr_install(source = TRUE, prefix = ) builds the GPU binding from the sources
# shipped with the package against the RAPIDS headers and libraries in `prefix` (a
# pixi, conda or system RAPIDS), checks it like a downloaded binding and puts it in
# the cache, where the loader finds it (test-parity-183-loader.R).
#
# Fake sources, fake prefix and temporary cache: helper-parity-183.R.

# The local build of fake sources (p183_local_build()) and a fake `prefix`.
p183_start <- function(..., env = parent.frame()) {
  p183_skip_unless_tools()
  b <- p183_local_build(p183_fake_sources(..., env = env), env = env)
  b$prefix <- p183_fake_prefix(env = env)
  b
}

# A source build against `prefix` is an install error whose message has `pattern`.
# Returns the message.
p183_expect_refused <- function(prefix, pattern, ...) {
  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  msg <- conditionMessage(err)
  expect_match(msg, pattern, ...)
  invisible(msg)
}

# Nothing was built and nothing is left over from trying.
p183_expect_nothing <- function(b) {
  expect_true(is.na(cuplyr_backend_info()$source_build_path))
  expect_length(p183_staging_left(b$cache), 0L)
}

# --- the build -------------------------------------------------------------------------

test_that("a source build compiles the shipped sources against the prefix, in the cache, and installs the binding there", {
  b <- p183_start()
  before <- p179_tree(b$src)
  withr::local_envvar(CUPLYR_WHEEL_PREFIX = "/somewhere/wheels", CONDA_PREFIX = "/not/the/prefix",
                      CUDF_HOME = "/not/the/prefix/either")

  info <- p183_install(b$prefix)

  # configure saw the prefix (and not the caller's values), outside wheel mode
  cfg <- p183_read_env(file.path(b$log, "configure.env"))
  expect_identical(normalizePath(cfg[["CONDA_PREFIX"]]), b$prefix)
  expect_identical(normalizePath(cfg[["CUDF_HOME"]]), b$prefix)
  expect_identical(cfg[["CUPLYR_WHEEL_PREFIX"]], "")
  # in a copy under the cache, not in the package's sources
  cache <- normalizePath(b$cache)
  expect_true(startsWith(cfg[["PWD"]], paste0(cache, "/")), label = cfg[["PWD"]])
  expect_identical(p179_tree(b$src), before)
  # make with this R
  mk <- p183_read_env(file.path(b$log, "make.env"))
  expect_identical(normalizePath(mk[["R_BIN"]]), normalizePath(file.path(R.home("bin"), "R")))

  # the result: a complete build for this R minor under the cache
  expect_s3_class(info, "cuplyr_backend_info")
  path <- info$source_build_path
  expect_true(is.character(path) && length(path) == 1L && !is.na(path))
  expect_true(startsWith(normalizePath(path), paste0(cache, "/")))
  expect_match(path, paste0("r-", p179_r_minor()), fixed = TRUE)
  expect_true(file.exists(file.path(path, "lib", "cuplyr.so")))
  expect_true(file.exists(file.path(path, "COMPLETE")))
  expect_identical(normalizePath(info$source_build_prefix), b$prefix)
  dcf <- read.dcf(file.path(path, "build.dcf"))
  expect_identical(normalizePath(unname(dcf[1L, "Prefix"])), b$prefix)
  expect_identical(unname(dcf[1L, "Source-SHA256"]), b$hash)
  expect_true(file.exists(file.path(path, "build.log")))
  expect_match(paste(readLines(file.path(path, "build.log")), collapse = "\n"),
               "fake configure: libcudf from", fixed = TRUE)
  # nothing left over in the cache root
  expect_length(p183_staging_left(b$cache), 0L)
})

test_that("cuplyr_install(source = TRUE) returns cuplyr_backend_info() invisibly, and says what it does unless quiet", {
  b <- p183_start()

  out <- withVisible(suppressWarnings(suppressMessages(
    cuplyr_install(source = TRUE, prefix = b$prefix, quiet = TRUE)
  )))
  expect_false(out$visible)
  expect_s3_class(out$value, "cuplyr_backend_info")

  msgs <- testthat::capture_messages(
    suppressWarnings(cuplyr_install(source = TRUE, prefix = b$prefix, reinstall = TRUE))
  )
  expect_true(any(grepl(b$prefix, msgs, fixed = TRUE)), label = paste(msgs, collapse = " | "))
})

test_that("the prefix defaults to CONDA_PREFIX", {
  b <- p183_start()
  withr::local_envvar(CONDA_PREFIX = b$prefix)

  info <- suppressWarnings(cuplyr_install(source = TRUE, quiet = TRUE))

  cfg <- p183_read_env(file.path(b$log, "configure.env"))
  expect_identical(normalizePath(cfg[["CUDF_HOME"]]), b$prefix)
  expect_identical(normalizePath(info$source_build_prefix), b$prefix)
})

test_that("a source build downloads nothing and needs no published binding or runtime for this R", {
  b <- p183_start()
  # a lock that publishes a binding only for an R version that doesn't exist
  lock <- withr::local_tempdir("p183-lock-")
  writeLines(c("Schema: 1", "RAPIDS: 26.10.2", "CUDA: 13.3", "Minimum-Driver: 580.65.06",
               "Minimum-glibc: 2.28", "Platforms: linux-x86_64"), file.path(lock, "runtime.dcf"))
  utils::write.table(
    data.frame(platform = "linux-x86_64", r_version = "0.1", cuplyr_version = "0.0.1",
               source_sha256 = strrep("e", 64), runtime_id = strrep("0", 16),
               filename = "b.zip",
               url = "file:///nonexistent/b.zip", size = "1", sha256 = strrep("f", 64),
               members = paste0("cuplyr.so=", strrep("a", 64)), stringsAsFactors = FALSE),
    file.path(lock, "binding.tsv"), sep = "\t", quote = FALSE, row.names = FALSE
  )
  p179_use_lock(lock)

  info <- p183_install(b$prefix)

  expect_false(info$binding_available)
  expect_true(file.exists(file.path(info$source_build_path, "lib", "cuplyr.so")))
  expect_false(dir.exists(file.path(b$cache, "runtime-v1")))
  expect_false(dir.exists(file.path(b$cache, "bindings-v1")))
})

test_that("a source build says where its log is, writes a readable record and says when it won't be used", {
  b <- p183_start()
  p179_use_lock(p183_lock(b$hash))
  testthat::local_mocked_bindings(
    cuplyr_package_binding_path = function() "",
    cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35")
  )
  withr::local_envvar(CUPLYR_BINDING = "/nowhere/cuplyr.so")

  msgs <- testthat::capture_messages(
    info <- suppressWarnings(cuplyr_install(source = TRUE, prefix = b$prefix))
  )

  expect_true(any(grepl("build.log", msgs, fixed = TRUE)))
  # the log is announced before the compile, so a user can follow it
  expect_lt(which(grepl("build.log", msgs, fixed = TRUE))[1L],
            which(grepl("Installed the binding", msgs, fixed = TRUE))[1L])
  expect_true(any(grepl("CUPLYR_BINDING", msgs, fixed = TRUE) & grepl("not used", msgs, fixed = TRUE)))
  # one line per field in the record
  lines <- readLines(file.path(info$source_build_path, "build.dcf"))
  expect_length(grep("^[A-Za-z0-9-]+: ", lines), 5L)
  expect_false(any(grepl("^\\s", lines)))
})

test_that("a second call builds nothing; reinstall = TRUE and another prefix build again", {
  b <- p183_start()
  other <- p183_fake_prefix()

  first <- p183_install(b$prefix)
  expect_identical(p183_configure_runs(b$log), 1L)
  so <- file.path(first$source_build_path, "lib", "cuplyr.so")
  stamp <- file.mtime(so)

  again <- p183_install(b$prefix)
  expect_identical(p183_configure_runs(b$log), 1L)
  expect_identical(again$source_build_path, first$source_build_path)
  expect_identical(file.mtime(so), stamp)

  p183_install(b$prefix, reinstall = TRUE)
  expect_identical(p183_configure_runs(b$log), 2L)

  moved <- p183_install(other)
  expect_identical(p183_configure_runs(b$log), 3L)
  expect_identical(normalizePath(moved$source_build_prefix), other)
  dcf <- read.dcf(file.path(moved$source_build_path, "build.dcf"))
  expect_identical(normalizePath(unname(dcf[1L, "Prefix"])), other)
  expect_length(p183_staging_left(b$cache), 0L)
})

# --- what is refused, and what a failure leaves ------------------------------------------

test_that("sources that don't match the package's record are refused before anything is compiled", {
  b <- p183_start()
  testthat::local_mocked_bindings(cuplyr_source_hash = function() strrep("0", 64))

  p183_expect_refused(b$prefix, "source", ignore.case = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
  expect_false(dir.exists(file.path(b$cache, "source-builds-v1")))
  expect_length(p183_staging_left(b$cache), 0L)
})

test_that("a configure failure is an error with the end of the log and a kept log, and installs nothing", {
  b <- p183_start()
  withr::local_envvar(P183_FAIL_CONFIGURE = "1")

  msg <- p183_expect_refused(b$prefix, "marker-c7731", fixed = TRUE)
  logs <- regmatches(msg, gregexpr("/[^ \n'\"`]+\\.log", msg))[[1]]
  expect_true(length(logs) >= 1L && any(file.exists(logs)), label = msg)
  kept <- logs[file.exists(logs)][[1]]
  expect_match(paste(readLines(kept), collapse = "\n"), "marker-c7731", fixed = TRUE)

  p183_expect_nothing(b)
})

test_that("a compile failure is an error with the end of the log, and installs nothing", {
  b <- p183_start()
  withr::local_envvar(P183_FAIL_MAKE = "1")

  p183_expect_refused(b$prefix, "marker-m4410", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 1L)
  p183_expect_nothing(b)
})

test_that("a built binding whose routines differ from the package's manifest is refused", {
  p183_skip_unless_tools()
  gone <- p179_manifest()$symbol[[3L]]
  b <- p183_start(drop = gone)

  p183_expect_refused(b$prefix, gone, fixed = TRUE)
  p183_expect_nothing(b)
})

test_that("a rebuild that fails leaves the earlier build in place", {
  b <- p183_start()
  first <- p183_install(b$prefix)
  so <- file.path(first$source_build_path, "lib", "cuplyr.so")
  sum_before <- p179_sha256(so)

  withr::local_envvar(P183_FAIL_MAKE = "1")
  expect_error(p183_install(b$prefix, reinstall = TRUE), class = "cuplyr_install_error")

  expect_true(file.exists(file.path(first$source_build_path, "COMPLETE")))
  expect_identical(p179_sha256(so), sum_before)
  expect_identical(cuplyr_backend_info()$source_build_path, first$source_build_path)
  expect_length(p183_staging_left(b$cache), 0L)
})

# --- arguments and preflight -------------------------------------------------------------

test_that("source must be TRUE or FALSE, and prefix a single string", {
  # the argument checks' messages, not R's "unused argument"
  expect_error(cuplyr_install(source = "yes"), "`source`", fixed = TRUE)
  expect_error(cuplyr_install(source = NA), "`source`", fixed = TRUE)
  expect_error(cuplyr_install(source = TRUE, prefix = c("/a", "/b")), "`prefix`", fixed = TRUE)
  expect_error(cuplyr_install(source = TRUE, prefix = 1), "`prefix`", fixed = TRUE)
})

test_that("prefix without source = TRUE is an error that names source = TRUE", {
  e <- p179_local_env()
  testthat::local_mocked_bindings(
    cuplyr_download_file = function(...) stop("no download"),
    cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35")
  )
  err <- expect_error(cuplyr_install(prefix = "/opt/rapids", quiet = TRUE),
                      class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "source = TRUE", fixed = TRUE)
  expect_false(dir.exists(e$cache))
})

test_that("with no prefix and no CONDA_PREFIX the error says to name one", {
  b <- p183_start()
  withr::local_envvar(CONDA_PREFIX = NA)

  err <- expect_error(cuplyr_install(source = TRUE, quiet = TRUE), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "prefix", fixed = TRUE)
  expect_match(conditionMessage(err), "CONDA_PREFIX", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
})

test_that("an empty prefix is said to be empty, not missing", {
  # (the Linux check comes first)
  testthat::local_mocked_bindings(
    cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35")
  )
  err <- expect_error(cuplyr_source_preflight("", cuplyr_binding_source_dir()), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "empty", fixed = TRUE)
  expect_false(grepl("was not given", conditionMessage(err), fixed = TRUE))
})

test_that("a prefix that doesn't exist, or has no libcudf headers, is named before anything runs", {
  b <- p183_start()
  missing <- file.path(withr::local_tempdir("p183-"), "no-such-prefix")
  bare <- withr::local_tempdir("p183-bare-")

  p183_expect_refused(missing, missing, fixed = TRUE)
  p183_expect_refused(bare, "cudf/types.hpp", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
  expect_false(dir.exists(file.path(b$cache, "source-builds-v1")))
})

test_that("a source build without make on PATH stops before configure runs", {
  b <- p183_start()
  withr::local_envvar(PATH = withr::local_tempdir("p183-empty-path-"))

  p183_expect_refused(b$prefix, "make", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
})

test_that("a package without its binding sources says so", {
  b <- p183_start()
  testthat::local_mocked_bindings(cuplyr_binding_source_dir = function() "")

  p183_expect_refused(b$prefix, "source", ignore.case = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
})

test_that("a source build is for Linux, but any architecture and without the runtime's glibc floor", {
  b <- p183_start()

  testthat::local_mocked_bindings(
    cuplyr_platform = function() list(os = "Darwin", arch = "arm64", glibc = NA_character_)
  )
  p183_expect_refused(b$prefix, "Linux", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)

  testthat::local_mocked_bindings(
    cuplyr_platform = function() list(os = "Linux", arch = "aarch64", glibc = "2.17")
  )
  info <- p183_install(b$prefix)
  expect_identical(p183_configure_runs(b$log), 1L)
  expect_match(info$source_build_path, "linux-aarch64", fixed = TRUE)
  expect_true(file.exists(file.path(info$source_build_path, "lib", "cuplyr.so")))
})
