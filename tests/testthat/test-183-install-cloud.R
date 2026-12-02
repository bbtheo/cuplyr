# #183 round 2: install_cuplyr(method = "conda"|"system") on Colab and cloud
# GPUs checks the binding the install just wrote (<lib>/cuplyr/binding/cuplyr.so),
# and diagnose_loader() finds it; quoting of the make arguments; the cache clean
# on a platform with no lockfiles; the small messages and files of the source
# build. No GPU, no network, nothing installed in a real library: the "install"
# is a mocked run_in_dir() that puts a compiled library in a temporary one.
# Nothing here may depend on the host's loader path or platform, or leave state
# behind: the ldd checks run with a system libstdc++ ahead on LD_LIBRARY_PATH
# (as R has it on the Linux CI runners), the ELF tests are Linux-only and the
# rest pin cuplyr_platform().

# --- find_installed_cuplyr_so() ---------------------------------------------------------------

# A library `lib` holding cuplyr with the given files (relative to <lib>/cuplyr).
p183c_fake_lib <- function(files, env = parent.frame()) {
  lib <- withr::local_tempdir("p183c-lib-", .local_envir = env)
  for (f in files) {
    path <- file.path(lib, "cuplyr", f)
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    writeLines(f, path)
  }
  lib
}

test_that("find_installed_cuplyr_so(lib) finds the binding an install wrote, and only in lib", {
  lib <- p183c_fake_lib("binding/cuplyr.so")
  stale <- p183c_fake_lib("libs/cuplyr.so")
  withr::local_libpaths(c(lib, stale), action = "prefix")

  expect_identical(normalizePath(find_installed_cuplyr_so(lib)),
                   normalizePath(file.path(lib, "cuplyr", "binding", "cuplyr.so")))
  # an older install on .libPaths() is not the install that was just made
  expect_null(find_installed_cuplyr_so(p183c_fake_lib("DESCRIPTION")))
})

test_that("find_installed_cuplyr_so(lib) prefers binding/ and falls back to libs/ for an old tree", {
  both <- p183c_fake_lib(c("binding/cuplyr.so", "libs/cuplyr.so"))
  old <- p183c_fake_lib("libs/cuplyr.so")
  expect_match(find_installed_cuplyr_so(both), "/binding/cuplyr.so", fixed = TRUE)
  expect_match(find_installed_cuplyr_so(old), "/libs/cuplyr.so", fixed = TRUE)
})

# --- a post-build check with a real library ----------------------------------------------------

# A prefix whose lib/ has libstdc++.so.6, and a library "cuplyr.so" with that lib
# in its RUNPATH; `bare` is one with no RUNPATH at all; `syslib` the directory
# of the system libstdc++.so.6 the prefix's is a copy of. Skips when the tools
# to make them are missing.
p183c_compiled <- function(env = parent.frame()) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only (ELF, ldd)")
  skip_if(!nzchar(Sys.which("gcc")) || !nzchar(Sys.which("g++")), "no C compiler")
  skip_if(!nzchar(Sys.which("readelf")) || !nzchar(Sys.which("ldd")), "no readelf or ldd")
  stdcpp <- system2("g++", "-print-file-name=libstdc++.so.6", stdout = TRUE)
  skip_if(!file.exists(stdcpp), "no libstdc++.so.6 to copy")
  dir <- withr::local_tempdir("p183c-so-", .local_envir = env)
  prefix <- file.path(dir, "prefix")
  dir.create(file.path(prefix, "lib"), recursive = TRUE)
  dir.create(file.path(prefix, "include", "cudf"), recursive = TRUE)
  dir.create(file.path(prefix, "bin"))
  file.copy(stdcpp, file.path(prefix, "lib", "libstdc++.so.6"))
  file.create(file.path(prefix, "include", "cudf", "types.hpp"), file.path(prefix, "lib", "libcudf.so"))
  writeLines("#!/bin/sh", file.path(prefix, "bin", "nvcc"))
  Sys.chmod(file.path(prefix, "bin", "nvcc"), "0755")
  writeLines("int cuplyr_fake(void) { return 1; }", file.path(dir, "x.c"))
  good <- file.path(dir, "good", "cuplyr.so")
  bare <- file.path(dir, "bare", "cuplyr.so")
  dir.create(dirname(good))
  dir.create(dirname(bare))
  link <- c("-Wl,--no-as-needed", "-l:libstdc++.so.6")
  st <- system2("gcc", c("-shared", "-fPIC", "-o", shQuote(good), shQuote(file.path(dir, "x.c")),
                         "-Wl,--enable-new-dtags", shQuote(paste0("-Wl,-rpath,", prefix, "/lib")),
                         shQuote(paste0("-L", prefix, "/lib")), link), stdout = FALSE, stderr = FALSE)
  st2 <- system2("gcc", c("-shared", "-fPIC", "-o", shQuote(bare), shQuote(file.path(dir, "x.c")),
                          "-Wl,--enable-new-dtags", shQuote(paste0("-L", prefix, "/lib")), link),
                 stdout = FALSE, stderr = FALSE)
  skip_if(!identical(st, 0L) || !identical(st2, 0L), "could not compile a test library")
  list(prefix = prefix, good = good, bare = bare, syslib = dirname(normalizePath(stdcpp)))
}

# The loader path of R on the Linux CI runners, whatever this host's is: the
# system libstdc++'s directory ahead on LD_LIBRARY_PATH, which ld.so searches
# before a library's RUNPATH. A cloud install puts <prefix>/lib in front of it
# (configure_cloud_library_paths()) before its check; whatever that sets is
# undone when `env` ends. CUDA_HOME names an empty directory.
p183c_local_host_path <- function(x, env = parent.frame()) {
  withr::local_envvar(
    LD_LIBRARY_PATH = paste(c(x$syslib, Sys.getenv("LD_LIBRARY_PATH")), collapse = ":"),
    R_LD_LIBRARY_PATH = NA,
    CUDA_HOME = file.path(dirname(x$prefix), "no-cuda"),
    .local_envir = env
  )
}

# Puts `so` at <lib>/cuplyr/binding/cuplyr.so.
p183c_install_binding <- function(lib, so) {
  dir.create(file.path(lib, "cuplyr", "binding"), recursive = TRUE, showWarnings = FALSE)
  file.copy(so, file.path(lib, "cuplyr", "binding", "cuplyr.so"), overwrite = TRUE)
}

test_that("validate_cloud_loader_resolution() checks the binding in lib, not an older install", {
  x <- p183c_compiled()
  lib <- withr::local_tempdir("p183c-lib-")
  stale <- withr::local_tempdir("p183c-stale-")
  # an older cuplyr, ahead of nothing but on .libPaths(), whose library has no RUNPATH
  dir.create(file.path(stale, "cuplyr", "libs"), recursive = TRUE)
  file.copy(x$bare, file.path(stale, "cuplyr", "libs", "cuplyr.so"))
  withr::local_libpaths(c(lib, stale), action = "prefix")
  p183c_local_host_path(x)

  # nothing installed in lib: not found, and the old install is not looked at
  expect_error(validate_cloud_loader_resolution(x$prefix, lib = lib), "could not locate", fixed = TRUE)

  p183c_install_binding(lib, x$good)
  # the system libstdc++ ahead on the loader path wins over the RUNPATH ...
  expect_error(validate_cloud_loader_resolution(x$prefix, lib = lib),
               "libstdc++.so.6 resolves outside conda prefix", fixed = TRUE)
  # ... until the path is the one a cloud install sets
  configure_cloud_library_paths("/nonexistent/driver", x$prefix)
  expect_true(validate_cloud_loader_resolution(x$prefix, lib = lib))

  # the one that was installed is the one judged
  p183c_install_binding(lib, x$bare)
  expect_error(validate_cloud_loader_resolution(x$prefix, lib = lib), "RUNPATH", fixed = TRUE)
})

# --- install_cuplyr(method = "conda" | "system") on Colab ----------------------------------------

# The installer on Colab with what reaches outside the session mocked (ldconfig,
# the commands it runs): the install step puts the compiled library in the
# library named by --library=. The loader path is the CI runners' and the
# installer's own configure_cloud_library_paths() sets it up, as on Colab.
# Returns what it ran.
p183c_colab_install <- function(x, method, env = parent.frame()) {
  p183c_local_host_path(x, env = env)
  lib <- withr::local_tempdir("p183c-target-", .local_envir = env)
  stale <- withr::local_tempdir("p183c-old-", .local_envir = env)
  dir.create(file.path(stale, "cuplyr", "libs"), recursive = TRUE)
  file.copy(x$bare, file.path(stale, "cuplyr", "libs", "cuplyr.so"))
  withr::local_libpaths(c(lib, stale), action = "prefix", .local_envir = env)
  src <- withr::local_tempdir("p183c-src-", .local_envir = env)
  calls <- new.env(parent = emptyenv())
  calls$runs <- list()
  testthat::local_mocked_bindings(
    install_environment = function(override = "") "colab",
    find_real_driver_lib = function() "/nonexistent/driver",
    register_library_paths = function(...) invisible(TRUE),
    patch_makevars_for_cloud = function(...) invisible(TRUE),
    clean_binding_objects = function(...) invisible(0L),
    check_deps = function(...) list(checks = list(cuda = list(ok = TRUE), cudf = list(ok = TRUE))),
    run_in_dir = function(dir, cmd, args = character(), verbose = FALSE) {
      calls$runs[[length(calls$runs) + 1L]] <- list(dir = dir, cmd = cmd, args = args)
      if (identical(args[1:2], c("CMD", "INSTALL"))) {
        into <- sub("^--library=", "", gsub("'", "", args[3L]))
        p183c_install_binding(into, x$good)
      }
      0L
    },
    .env = env
  )
  withr::local_envvar(CONDA_PREFIX = x$prefix, .local_envir = env)
  suppressMessages(switch(method,
    conda = install_via_conda(src, conda_prefix = x$prefix, configure_args = character(),
                              dry_run = FALSE, verbose = FALSE),
    system = install_via_system(src, configure_args = character(), dry_run = FALSE, verbose = FALSE)
  ))
  list(runs = calls$runs, lib = lib)
}

test_that("install_cuplyr(method = \"conda\") on Colab validates the binding it just installed", {
  x <- p183c_compiled()
  out <- p183c_colab_install(x, "conda")

  install <- Filter(function(r) identical(r$args[1:2], c("CMD", "INSTALL")), out$runs)
  expect_length(install, 1L)
  # the same R builds the binding and installs the package, into the named library
  expect_identical(install[[1L]]$cmd, file.path(R.home("bin"), "R"))
  expect_identical(install[[1L]]$args[3L], shQuote(paste0("--library=", normalizePath(out$lib, "/"))))
  expect_true(file.exists(file.path(out$lib, "cuplyr", "binding", "cuplyr.so")))
})

test_that("install_cuplyr(method = \"system\") on Colab validates the binding it just installed", {
  x <- p183c_compiled()
  out <- p183c_colab_install(x, "system")
  expect_true(file.exists(file.path(out$lib, "cuplyr", "binding", "cuplyr.so")))
})

test_that("make builds the binding with the R that installs the package, a path with a space or a quote included", {
  skip_on_os("windows")
  skip_if(!nzchar(Sys.which("make")), "make not available")
  src <- withr::local_tempdir("p183c-make-")
  bdir <- file.path(src, "inst", "binding")
  dir.create(bdir, recursive = TRUE)
  file.create(file.path(bdir, "configure"))
  # writes R_BIN as the binding's Makefile reads it ("$(R_BIN)" in a recipe)
  writeLines(c("R_BIN =", "", "all:", "\t@printf '%s' \"$(R_BIN)\" > r_bin.txt"), file.path(bdir, "Makefile"))
  got <- function() readLines(file.path(bdir, "r_bin.txt"), warn = FALSE)

  build_binding(src)
  expect_identical(got(), file.path(R.home("bin"), "R"))

  odd <- "/x y/R'z/bin/R"
  testthat::local_mocked_bindings(installer_r = function() odd)
  build_binding(src)
  expect_identical(got(), odd)
})

# --- diagnose_loader() ----------------------------------------------------------------------------

test_that("diagnose_loader() finds the binding of an install made since the binding moved", {
  x <- p183c_compiled()
  lib <- withr::local_tempdir("p183c-diag-")
  p183c_install_binding(lib, x$good)
  withr::local_libpaths(lib, action = "prefix")
  withr::local_envvar(CONDA_PREFIX = x$prefix)

  res <- NULL
  lifecycle::expect_deprecated(utils::capture.output(res <- diagnose_loader()))
  expect_true(res$found)
  # the loaded package's own install is looked at first (under load_all() that
  # is the checkout's inst/, with a built binding), then the libraries
  own <- system.file(package = "cuplyr")
  own <- c(file.path(own, "binding", "cuplyr.so"), file.path(own, "libs", "cuplyr.so"))[nzchar(own)]
  own <- own[file.exists(own)]
  want <- if (length(own) > 0L) own[[1L]] else file.path(lib, "cuplyr", "binding", "cuplyr.so")
  expect_identical(normalizePath(res$so_path), normalizePath(want))
})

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
