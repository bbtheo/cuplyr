# Acceptance tests for #183: cuplyr_install(source = TRUE, prefix = ) builds the
# GPU binding from the sources shipped with the package (binding/ in the
# installed package, inst/binding/ under load_all()) against the RAPIDS headers
# and libraries in `prefix` (a pixi, conda or system RAPIDS), checks it like a
# downloaded binding (child test-load, routines against the manifest) and puts
# it in the cache, where the loader finds it (test-parity-183-loader.R).
#
# The fixtures (fake sources, fake prefix, temporary cache) are in
# helper-parity-183.R.

# --- the build -------------------------------------------------------------------------

test_that("a source build compiles the shipped sources against the prefix, in the cache, and installs the binding there", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()
  before <- p179_tree(src)
  withr::local_envvar(CUPLYR_WHEEL_PREFIX = "/somewhere/wheels", CONDA_PREFIX = "/not/the/prefix",
                      CUDF_HOME = "/not/the/prefix/either")

  info <- p183_install(prefix)

  # configure saw the prefix (and not the caller's values), outside wheel mode
  cfg <- p183_read_env(file.path(b$log, "configure.env"))
  expect_identical(normalizePath(cfg[["CONDA_PREFIX"]]), prefix)
  expect_identical(normalizePath(cfg[["CUDF_HOME"]]), prefix)
  expect_identical(cfg[["CUPLYR_WHEEL_PREFIX"]], "")
  # in a copy under the cache, not in the package's sources
  cache <- normalizePath(b$cache)
  expect_true(startsWith(cfg[["PWD"]], paste0(cache, "/")), label = cfg[["PWD"]])
  expect_identical(p179_tree(src), before)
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
  expect_identical(normalizePath(info$source_build_prefix), prefix)
  dcf <- read.dcf(file.path(path, "build.dcf"))
  expect_identical(normalizePath(unname(dcf[1L, "Prefix"])), prefix)
  expect_identical(unname(dcf[1L, "Source-SHA256"]), b$hash)
  expect_true(file.exists(file.path(path, "build.log")))
  expect_match(paste(readLines(file.path(path, "build.log")), collapse = "\n"),
               "fake configure: libcudf from", fixed = TRUE)
  # nothing left over in the cache root
  expect_length(p183_staging_left(b$cache), 0L)
})

test_that("cuplyr_install(source = TRUE) returns cuplyr_backend_info() invisibly, and says what it does unless quiet", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()

  out <- withVisible(suppressWarnings(suppressMessages(
    cuplyr_install(source = TRUE, prefix = prefix, quiet = TRUE)
  )))
  expect_false(out$visible)
  expect_s3_class(out$value, "cuplyr_backend_info")

  msgs <- character()
  withCallingHandlers(
    suppressWarnings(cuplyr_install(source = TRUE, prefix = prefix, reinstall = TRUE)),
    message = function(m) {
      msgs <<- c(msgs, conditionMessage(m))
      invokeRestart("muffleMessage")
    }
  )
  expect_true(any(grepl(prefix, msgs, fixed = TRUE)), label = paste(msgs, collapse = " | "))
})

test_that("the prefix defaults to CONDA_PREFIX", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()
  withr::local_envvar(CONDA_PREFIX = prefix)

  info <- suppressWarnings(cuplyr_install(source = TRUE, quiet = TRUE))

  cfg <- p183_read_env(file.path(b$log, "configure.env"))
  expect_identical(normalizePath(cfg[["CUDF_HOME"]]), prefix)
  expect_identical(normalizePath(info$source_build_prefix), prefix)
})

test_that("a source build downloads nothing and needs no published binding or runtime for this R", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()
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

  info <- p183_install(prefix)

  expect_false(info$binding_available)
  expect_true(file.exists(file.path(info$source_build_path, "lib", "cuplyr.so")))
  expect_false(dir.exists(file.path(b$cache, "runtime-v1")))
  expect_false(dir.exists(file.path(b$cache, "bindings-v1")))
})

test_that("a second call builds nothing; reinstall = TRUE and another prefix build again", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()
  other <- p183_fake_prefix()

  first <- p183_install(prefix)
  expect_identical(p183_configure_runs(b$log), 1L)
  so <- file.path(first$source_build_path, "lib", "cuplyr.so")
  stamp <- file.mtime(so)

  again <- p183_install(prefix)
  expect_identical(p183_configure_runs(b$log), 1L)
  expect_identical(again$source_build_path, first$source_build_path)
  expect_identical(file.mtime(so), stamp)

  p183_install(prefix, reinstall = TRUE)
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
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()
  testthat::local_mocked_bindings(cuplyr_source_hash = function() strrep("0", 64))

  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "source", ignore.case = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
  expect_false(dir.exists(file.path(b$cache, "source-builds-v1")))
  expect_length(p183_staging_left(b$cache), 0L)
})

test_that("a configure failure is an error with the end of the log and a kept log, and installs nothing", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  withr::local_envvar(P183_FAIL_CONFIGURE = "1")
  prefix <- p183_fake_prefix()

  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  msg <- conditionMessage(err)
  expect_match(msg, "marker-c7731", fixed = TRUE)
  logs <- regmatches(msg, gregexpr("/[^ \n'\"`]+\\.log", msg))[[1]]
  expect_true(length(logs) >= 1L && any(file.exists(logs)), label = msg)
  kept <- logs[file.exists(logs)][[1]]
  expect_match(paste(readLines(kept), collapse = "\n"), "marker-c7731", fixed = TRUE)

  expect_true(is.na(cuplyr_backend_info()$source_build_path))
  expect_length(p183_staging_left(b$cache), 0L)
})

test_that("a compile failure is an error with the end of the log, and installs nothing", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  withr::local_envvar(P183_FAIL_MAKE = "1")
  prefix <- p183_fake_prefix()

  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "marker-m4410", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 1L)
  expect_true(is.na(cuplyr_backend_info()$source_build_path))
  expect_length(p183_staging_left(b$cache), 0L)
})

test_that("a built binding whose routines differ from the package's manifest is refused", {
  p183_skip_unless_tools()
  gone <- p179_manifest()$symbol[[3L]]
  src <- p183_fake_sources(drop = gone)
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()

  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), gone, fixed = TRUE)
  expect_true(is.na(cuplyr_backend_info()$source_build_path))
  expect_length(p183_staging_left(b$cache), 0L)
})

test_that("a rebuild that fails leaves the earlier build in place", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()
  first <- p183_install(prefix)
  so <- file.path(first$source_build_path, "lib", "cuplyr.so")
  sum_before <- p179_sha256(so)

  withr::local_envvar(P183_FAIL_MAKE = "1")
  expect_error(p183_install(prefix, reinstall = TRUE), class = "cuplyr_install_error")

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
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  withr::local_envvar(CONDA_PREFIX = NA)

  err <- expect_error(cuplyr_install(source = TRUE, quiet = TRUE), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "prefix", fixed = TRUE)
  expect_match(conditionMessage(err), "CONDA_PREFIX", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
})

test_that("a prefix that doesn't exist, or has no libcudf headers, is named before anything runs", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  missing <- file.path(withr::local_tempdir("p183-"), "no-such-prefix")
  bare <- withr::local_tempdir("p183-bare-")

  err <- expect_error(p183_install(missing), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), missing, fixed = TRUE)
  err <- expect_error(p183_install(bare), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "cudf/types.hpp", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
  expect_false(dir.exists(file.path(b$cache, "source-builds-v1")))
})

test_that("a source build without make on PATH stops before configure runs", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()
  withr::local_envvar(PATH = withr::local_tempdir("p183-empty-path-"))

  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "make", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
})

test_that("a package without its binding sources says so", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()
  testthat::local_mocked_bindings(cuplyr_binding_source_dir = function() "")

  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "source", ignore.case = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
})

test_that("a source build is for Linux, but any architecture and without the runtime's glibc floor", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()

  testthat::local_mocked_bindings(
    cuplyr_platform = function() list(os = "Darwin", arch = "arm64", glibc = NA_character_)
  )
  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "Linux", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)

  testthat::local_mocked_bindings(
    cuplyr_platform = function() list(os = "Linux", arch = "aarch64", glibc = "2.17")
  )
  info <- p183_install(prefix)
  expect_identical(p183_configure_runs(b$log), 1L)
  expect_match(info$source_build_path, "linux-aarch64", fixed = TRUE)
  expect_true(file.exists(file.path(info$source_build_path, "lib", "cuplyr.so")))
})
