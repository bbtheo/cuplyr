# The loader and the reports know a source build. What cuplyr_install(source = TRUE)
# builds (test-parity-183-source-build.R) is binding source "source", used when
# nothing comes before it:
#   1. CUPLYR_BINDING,
#   2. binding/cuplyr.so in the package (the conda package, a checkout),
#   3. a complete source build for this minor version and these binding sources,
#   4. the managed runtime of the package's lock (cuplyr_install()).
#
# cuplyr_resolve_binding() loads nothing, so most tests run in this process with
# the seams replaced; one child process loads a fake source build all the way.

# A complete source build of the fake sources against a fake prefix, with nothing
# else in the way: CUPLYR_BINDING unset, no package binding, and a lock that
# publishes a binding for this version and these sources.
p183_built <- function(code = NULL, env = parent.frame()) {
  src <- p183_fake_sources(code = code, env = env)
  b <- p183_local_build(src, env = env)
  lock <- p183_lock(b$hash, env = env)
  p179_use_lock(lock, env = env)
  testthat::local_mocked_bindings(cuplyr_package_binding_path = function() "", .env = env)
  prefix <- p183_fake_prefix(env = env)
  info <- p183_install(prefix)
  c(b, list(lock = lock, prefix = prefix, info = info,
            so = file.path(info$source_build_path, "lib", "cuplyr.so")))
}

# --- the order of the sources ---------------------------------------------------------------

test_that("a source build comes after CUPLYR_BINDING and the package's binding, and before the managed runtime", {
  p183_skip_unless_tools()
  x <- p183_built()
  managed <- p183_lay_out_managed(x$cache, x$lock, x$so)

  res <- cuplyr_resolve_binding()
  expect_identical(res$source, "source")
  expect_identical(normalizePath(res$path), normalizePath(x$so))
  expect_null(res$problem)

  pkg <- file.path(withr::local_tempdir("p183-pkg-"), "cuplyr.so")
  file.copy(x$so, pkg)
  testthat::local_mocked_bindings(cuplyr_package_binding_path = function() pkg)
  res <- cuplyr_resolve_binding()
  expect_identical(res$source, "package")
  expect_identical(res$path, pkg)

  withr::local_envvar(CUPLYR_BINDING = pkg)
  expect_identical(cuplyr_resolve_binding()$source, "CUPLYR_BINDING")
})

test_that("without a source build the managed runtime is used, and the source build takes over once built", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  lock <- p183_lock(b$hash)
  p179_use_lock(lock)
  testthat::local_mocked_bindings(cuplyr_package_binding_path = function() "")
  fake <- p179_cc(file.path(withr::local_tempdir("p183-so-"), "cuplyr.so"), "cuplyr.so",
                  code = p179_binding_code(), extra = shQuote(paste0("-I", R.home("include"))))
  managed <- p183_lay_out_managed(b$cache, lock, fake)

  expect_identical(cuplyr_resolve_binding()$source, "managed")
  info <- p183_install(p183_fake_prefix())
  res <- cuplyr_resolve_binding()
  expect_identical(res$source, "source")
  expect_identical(normalizePath(res$path),
                   normalizePath(file.path(info$source_build_path, "lib", "cuplyr.so")))
})

test_that("a source build of other binding sources (the package was upgraded) is not used", {
  p183_skip_unless_tools()
  x <- p183_built()
  expect_identical(cuplyr_resolve_binding()$source, "source")

  testthat::local_mocked_bindings(cuplyr_source_hash = function() strrep("9", 64))
  res <- cuplyr_resolve_binding()
  expect_false(identical(res$source, "source"))
  expect_true(is.na(cuplyr_backend_info()$source_build_path))
})

test_that("a source build without its completion marker is not used", {
  p183_skip_unless_tools()
  x <- p183_built()
  unlink(file.path(x$info$source_build_path, "COMPLETE"))

  expect_false(identical(cuplyr_resolve_binding()$source, "source"))
  expect_true(is.na(cuplyr_backend_info()$source_build_path))
})

# --- reports ------------------------------------------------------------------------------------

test_that("cuplyr_backend_info() reports the source build and its prefix, NA when there is none", {
  p183_skip_unless_tools()
  src <- p183_fake_sources()
  b <- p183_local_build(src)
  p179_use_lock(p183_lock(b$hash))

  before <- cuplyr_backend_info()
  expect_true(all(c("source_build_path", "source_build_prefix") %in% names(before)))
  expect_true(is.na(before$source_build_path))
  expect_true(is.na(before$source_build_prefix))

  prefix <- p183_fake_prefix()
  p183_install(prefix)
  after <- cuplyr_backend_info()
  expect_true(dir.exists(after$source_build_path))
  expect_identical(normalizePath(after$source_build_prefix), prefix)
  printed <- paste(utils::capture.output(print(after)), collapse = "\n")
  expect_match(printed, prefix, fixed = TRUE)
})

# The package's lock, publishing bindings for `r_versions`, on the platform `p`
# (default: one the runtime covers, whatever this machine is); no binding set and
# no download. Returns the environment of p179_local_env().
p183_on_platform <- function(r_versions = p179_r_minor(), p = list(), env = parent.frame()) {
  p <- utils::modifyList(list(os = "Linux", arch = "x86_64", glibc = "2.35"), p)
  p179_use_lock(p183_lock(cuplyr_source_hash(), r_versions = r_versions, env = env), env)
  withr::local_envvar(CUPLYR_BINDING = "", .local_envir = env)
  testthat::local_mocked_bindings(
    cuplyr_package_binding_path = function() "",
    cuplyr_download_file = function(...) stop("no download"),
    cuplyr_platform = function() p,
    .env = env
  )
  p179_local_env(env)
}

test_that("with no binding published for this R, the loader's message names the source build", {
  p183_on_platform(r_versions = "0.1")
  res <- cuplyr_resolve_binding()
  expect_identical(res$problem$class, "cuplyr_error_backend_r_version")
  expect_match(res$problem$message, "cuplyr_install(source = TRUE", fixed = TRUE)
})

test_that("on a platform the runtime doesn't cover, the loader's message names the source build", {
  p183_on_platform(p = list(arch = "aarch64", glibc = "2.39"))
  res <- cuplyr_resolve_binding()
  expect_identical(res$problem$class, "cuplyr_error_backend_platform")
  expect_match(res$problem$message, "cuplyr_install(source = TRUE", fixed = TRUE)
})

test_that("the platform message of the loader names a source build on Linux only", {
  for (p in list(list(os = "Darwin", arch = "arm64", glibc = NA_character_),
                 list(os = "Linux", arch = "aarch64", glibc = "2.39"))) {
    p183_on_platform(p = p)
    msg <- cuplyr_resolve_binding()$problem$message
    expect_identical(grepl("source = TRUE", msg, fixed = TRUE), identical(p$os, "Linux"), label = p$os)
  }
})

test_that("cuplyr_install() with no binding published for this R says to build one from source", {
  p183_on_platform(r_versions = "0.1")
  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "source = TRUE", fixed = TRUE)
})

test_that("cuplyr_install() on a Linux the runtime doesn't cover says to build from source", {
  for (p in list(list(arch = "aarch64", glibc = "2.39"), list(glibc = "2.17"))) {
    e <- p183_on_platform(p = p)
    err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
    expect_match(conditionMessage(err), "source = TRUE", fixed = TRUE)
    expect_false(dir.exists(file.path(e$cache, "runtime-v1")))
  }
})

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

# --- the cache ----------------------------------------------------------------------------------

test_that("cuplyr_cache_clean() keeps the source build the package uses and those of other R versions", {
  p183_skip_unless_tools()
  x <- p183_built()
  path <- x$info$source_build_path
  minor <- paste0("/r-", p179_r_minor(), "/")
  expect_match(path, minor, fixed = TRUE)
  other_r <- sub(minor, "/r-0.1/", path, fixed = TRUE)
  dir.create(dirname(other_r), recursive = TRUE)
  file.copy(path, dirname(other_r), recursive = TRUE)
  expect_true(file.exists(file.path(other_r, "COMPLETE")))

  removed <- cuplyr_cache_clean(quiet = TRUE)
  expect_false(any(startsWith(normalizePath(removed, mustWork = FALSE), normalizePath(path))))
  expect_true(file.exists(file.path(path, "COMPLETE")))
  expect_true(file.exists(file.path(other_r, "COMPLETE")))
  expect_identical(cuplyr_resolve_binding()$source, "source")
})

test_that("cuplyr_cache_clean() removes a source build no cuplyr can use, and all = TRUE removes every one", {
  p183_skip_unless_tools()
  x <- p183_built()
  path <- x$info$source_build_path

  # the package's sources changed: the old build is for sources nobody has
  testthat::local_mocked_bindings(cuplyr_source_hash = function() strrep("9", 64))
  removed <- cuplyr_cache_clean(quiet = TRUE)
  expect_false(dir.exists(path))
  expect_true(any(normalizePath(removed, mustWork = FALSE) == normalizePath(path, mustWork = FALSE)))

  # a fresh build for the current sources, then everything
  testthat::local_mocked_bindings(cuplyr_source_hash = function() x$hash)
  info <- p183_install(x$prefix)
  expect_true(dir.exists(info$source_build_path))
  cuplyr_cache_clean(all = TRUE, quiet = TRUE)
  expect_false(dir.exists(info$source_build_path))
  expect_false(dir.exists(file.path(x$cache, "source-builds-v1")))
})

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

test_that("an empty binding-source.sha256 in a library doesn't break the cache clean", {
  lib <- withr::local_tempdir("p183c-rec-")
  dir.create(file.path(lib, "cuplyr"))
  file.create(file.path(lib, "cuplyr", "binding-source.sha256"))
  withr::local_libpaths(lib, action = "prefix")
  root <- withr::local_tempdir("p183c-cache-")
  expect_no_error(unused <- cuplyr_source_builds_unused(root, "linux-x86_64", "4.6"))
  expect_length(unused, 0L)
})

# --- loading it -----------------------------------------------------------------------------------

test_that("a source build loads when nothing comes before it, and is reported as the source", {
  p183_skip_unless_tools()
  root <- cuplyr_source_root()
  skip_if(is.null(root), "package source tree not available in this test context")
  skip_if_not_installed("pkgload")
  x <- p183_built(code = p183_loadable_code())

  res <- gpu_child_r(function(root, cache, lock, hash) {
    suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE, attach = FALSE,
                                       export_all = TRUE, helpers = FALSE,
                                       attach_testthat = FALSE))
    ns <- asNamespace("cuplyr")
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      cuplyr_source_hash = function() hash,
      .package = "cuplyr"
    )
    err <- tryCatch({
      ns$cuplyr_require_backend()
      NULL
    }, error = function(e) conditionMessage(e))
    d <- unclass(getLoadedDLLs())
    d <- d[names(d) == "cuplyr"]
    list(err = err,
         dlls = unname(vapply(d, function(x) unclass(x)[["path"]], "")),
         info = ns$cuplyr_backend_info()[c("binding_source", "loaded_binding", "binding_error",
                                           "source_build_path")])
  }, args = list(root = root, cache = x$cache, lock = x$lock, hash = x$hash),
  env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = x$cache, CUPLYR_DISABLE_GPU = ""))

  expect_null(res$err)
  expect_identical(normalizePath(res$dlls), normalizePath(x$so))
  expect_identical(res$info$binding_source, "source")
  expect_identical(normalizePath(res$info$loaded_binding), normalizePath(x$so))
  expect_true(is.na(res$info$binding_error))
  expect_identical(normalizePath(res$info$source_build_path), normalizePath(x$info$source_build_path))
})
