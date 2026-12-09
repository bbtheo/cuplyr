# #183: the cache clean on a platform with no lockfiles; the small messages and
# files of the source build. No GPU, no network, nothing installed in a real
# library. (The tests of the old installer's Colab path, of the post-build
# loader check and of diagnose_loader() went with those functions in 0.3.0,
# #280.)

# --- cuplyr_cache_clean() where there are no lockfiles ----------------------------------------------

test_that("cuplyr_cache_clean() on a platform with no lockfiles still removes leftovers and unused source builds", {
  e <- p179_local_env()
  testthat::local_mocked_bindings(
    cuplyr_platform = function() list(os = "Linux", arch = "aarch64", glibc = "2.39")
  )
  skip_if(is.na(cuplyr_source_hash()))
  minor <- cuplyr_r_minor()
  builds <- file.path(e$cache, "source-builds-v1", "linux-aarch64", paste0("r-", minor))
  mine <- file.path(builds, substr(cuplyr_source_hash(), 1L, 16L))
  other <- file.path(builds, strrep("a", 16L))
  managed <- file.path(e$cache, "runtime-v1", "linux-aarch64", strrep("b", 16L))
  leftover <- file.path(e$cache, ".cuplyr-staging-abc123")
  for (d in c(mine, other, managed, leftover)) {
    dir.create(d, recursive = TRUE)
    writeLines("x", file.path(d, "COMPLETE"))
  }

  removed <- expect_no_error(cuplyr_cache_clean(quiet = TRUE))

  expect_false(dir.exists(other))
  expect_false(dir.exists(leftover))
  expect_true(dir.exists(mine))
  # what it can't judge it leaves alone
  expect_true(dir.exists(managed))
})

# --- the messages ---------------------------------------------------------------------------------

# Keep this session's binding error and failure as they were: a load failure
# is sticky, and a fake one left behind breaks every later skip_if_no_binding()
# under CUPLYR_REQUIRE_GPU and what the session reports.
p183c_local_binding_state <- function(env = parent.frame()) {
  saved <- list(error = .cuplyr_binding$error, failure = .cuplyr_binding$failure)
  withr::defer({
    .cuplyr_binding$error <- saved$error
    .cuplyr_binding$failure <- saved$failure
  }, envir = env)
}

test_that("a source build that can't be loaded names its prefix and the way out", {
  before <- list(error = .cuplyr_binding$error, failure = .cuplyr_binding$failure)
  res <- list(source = "source", prefix = "/opt/rapids", path = "/cache/source-builds-v1/p/r-4.6/abcd/lib/cuplyr.so")
  err <- local({
    p183c_local_binding_state()
    tryCatch(cuplyr_load_failure(res, res$path, "libcudf.so.26.10: cannot open shared object file"),
             error = function(e) e)
  })
  expect_identical(list(error = .cuplyr_binding$error, failure = .cuplyr_binding$failure), before)
  expect_s3_class(err, "cuplyr_binding_error")
  msg <- conditionMessage(err)
  expect_match(msg, "/opt/rapids", fixed = TRUE)
  expect_match(msg, "cuplyr_install(source = TRUE, reinstall = TRUE)", fixed = TRUE)
  expect_match(msg, "/cache/source-builds-v1/p/r-4.6/abcd", fixed = TRUE)
})

test_that("the platform message of the loader names a source build on Linux only", {
  lock <- p183_lock(cuplyr_source_hash())
  p179_use_lock(lock)
  e <- p179_local_env()
  withr::local_envvar(CUPLYR_BINDING = "")
  for (p in list(list(os = "Darwin", arch = "arm64", glibc = NA_character_),
                 list(os = "Linux", arch = "aarch64", glibc = "2.39"))) {
    testthat::local_mocked_bindings(
      cuplyr_package_binding_path = function() "",
      cuplyr_platform = function() p
    )
    msg <- cuplyr_resolve_binding()$problem$message
    expect_identical(grepl("source = TRUE", msg, fixed = TRUE), identical(p$os, "Linux"), label = p$os)
  }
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

# --- the source records -----------------------------------------------------------------------------

test_that("an empty binding-source.sha256 in a library doesn't break the cache clean", {
  lib <- withr::local_tempdir("p183c-rec-")
  dir.create(file.path(lib, "cuplyr"))
  file.create(file.path(lib, "cuplyr", "binding-source.sha256"))
  withr::local_libpaths(lib, action = "prefix")
  root <- withr::local_tempdir("p183c-cache-")
  expect_no_error(unused <- cuplyr_source_builds_unused(root, "linux-x86_64", "4.6"))
  expect_length(unused, 0L)
})

# --- a real (fake-sourced) source build ------------------------------------------------------------

test_that("a source build says where its log is, writes a readable record and says when it won't be used", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  p179_use_lock(p183_lock(b$hash))
  testthat::local_mocked_bindings(
    cuplyr_package_binding_path = function() "",
    cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35")
  )
  withr::local_envvar(CUPLYR_BINDING = "/nowhere/cuplyr.so")
  prefix <- p183_fake_prefix()

  msgs <- character()
  info <- withCallingHandlers(
    suppressWarnings(cuplyr_install(source = TRUE, prefix = prefix)),
    message = function(m) {
      msgs <<- c(msgs, conditionMessage(m))
      invokeRestart("muffleMessage")
    }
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
