# Acceptance tests for #183: the conda package and the installs from a checkout
# keep building the binding into the package.
#
# The conda package (conda/build.sh) builds inst/binding against the host
# environment and installs it as binding/cuplyr.so, which the loader takes
# before anything in the cache, so nothing is downloaded. Its package test
# (conda/test-package.R, run by rattler-build in the test environment) reports
# that binding. Building the conda package itself is a maintainers' step; here
# the recipe's files are checked as text.
#
# install_cuplyr(method = "conda"/"system") and install.sh --method=conda|system
# build from a checkout. Since #178 the C++ lives in inst/binding/ with its own
# configure and Makefile (no top-level configure), so they configure and make
# the binding there and then install the package, which carries it as
# binding/cuplyr.so, as the pixi task and conda/build.sh do.

p183_repo_file <- function(...) {
  path <- file.path(testthat::test_path("..", ".."), ...)
  skip_if_not(file.exists(path), paste(file.path(...), "not available in this test context"))
  normalizePath(path)
}

# --- the conda package -----------------------------------------------------------------------

test_that("the conda package test reports the binding shipped in the package", {
  path <- p183_repo_file("conda", "test-package.R")
  exprs <- as.list(parse(path, keep.source = FALSE))
  text <- vapply(exprs, function(e) paste(deparse(e, width.cutoff = 500L), collapse = " "), "")

  unset <- which(grepl("Sys.unsetenv", text, fixed = TRUE) & grepl("CUPLYR_BINDING", text, fixed = TRUE))
  loads <- which(grepl("library(cuplyr)", text, fixed = TRUE) |
                   grepl("loadNamespace(\"cuplyr\")", text, fixed = TRUE))
  expect_true(length(unset) >= 1L, label = "CUPLYR_BINDING is unset")
  expect_true(length(loads) >= 1L, label = "cuplyr is loaded")
  if (length(unset) && length(loads)) {
    expect_lt(min(unset), min(loads))
  }

  checks <- which(grepl("binding_source", text, fixed = TRUE) & grepl("\"package\"", text, fixed = TRUE))
  expect_true(length(checks) >= 1L, label = "a check that binding_source is \"package\"")
  expect_true(any(grepl("cuplyr_backend_info()", text[checks], fixed = TRUE)))
  # a check that stops the test, not one that only prints
  expect_true(any(grepl("stop", text[checks], fixed = TRUE)))
  if (length(checks) && length(loads)) {
    expect_gt(max(checks), min(loads))
  }
  # what it checked before stays: the libraries resolve inside the environment
  expect_true(any(grepl("ldd", text, fixed = TRUE)))
  expect_true(any(grepl("libcudf", text, fixed = TRUE)))
})

test_that("conda/README.md says the package carries its binding and gives the build command", {
  path <- p183_repo_file("conda", "README.md")
  text <- paste(readLines(path, warn = FALSE), collapse = "\n")
  flat <- gsub("\\s*\\\\\\n\\s*", " ", text)
  flat <- gsub("[ \t]+", " ", flat)
  expect_match(flat, "rattler-build build --recipe conda/recipe.yaml -m conda/variants.yaml", fixed = TRUE)
  expect_match(flat, "-c rapidsai -c conda-forge -c nvidia --output-dir", fixed = TRUE)
  expect_match(text, "binding/cuplyr.so", fixed = TRUE)
  expect_match(text, "binding_source", fixed = TRUE)
})

test_that("conda/build.sh still builds the binding into the package, with no download", {
  path <- p183_repo_file("conda", "build.sh")
  text <- readLines(path, warn = FALSE)
  code <- text[!grepl("^\\s*#", text)]
  expect_true(any(grepl("cd inst/binding && ./configure", code, fixed = TRUE)))
  expect_true(any(grepl("make -C inst/binding", code, fixed = TRUE)))
  expect_false(any(grepl("cuplyr_install(", code, fixed = TRUE)))
  expect_false(any(grepl("\\b(curl|wget)\\b", code, perl = TRUE)))
})

# --- install_cuplyr() from a checkout ---------------------------------------------------------

# A checkout as #178 left it: DESCRIPTION and the binding's configure, Makefile
# and sources under inst/binding/, no top-level configure.
p183_checkout <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p183-checkout-", .local_envir = env)
  writeLines(c("Package: cuplyr", "Version: 0.2.0.9000"), file.path(dir, "DESCRIPTION"))
  dir.create(file.path(dir, "inst", "binding", "src"), recursive = TRUE)
  writeLines(c("#!/usr/bin/env bash", "exit 0"), file.path(dir, "inst", "binding", "configure"))
  Sys.chmod(file.path(dir, "inst", "binding", "configure"), "0755")
  writeLines(c("all:", "\t@true"), file.path(dir, "inst", "binding", "Makefile"))
  writeLines("# Makevars.in", file.path(dir, "inst", "binding", "src", "Makevars.in"))
  normalizePath(dir)
}

test_that("install_cuplyr() finds a checkout whose configure is in inst/binding", {
  root <- withr::local_tempdir("p183-root-")
  dir.create(file.path(root, "cuplyr"))
  src <- file.path(root, "cuplyr")
  writeLines(c("Package: cuplyr", "Version: 0.2.0.9000"), file.path(src, "DESCRIPTION"))
  dir.create(file.path(src, "inst", "binding"), recursive = TRUE)
  file.create(file.path(src, "inst", "binding", "configure"))

  withr::local_dir(root)
  expect_identical(get_source_dir(repo = NULL, ref = "main", dry_run = FALSE, verbose = FALSE),
                   normalizePath(src))
  withr::local_dir(src)
  expect_identical(get_source_dir(repo = NULL, ref = "main", dry_run = FALSE, verbose = FALSE),
                   normalizePath(src))
})

# Every command the installer runs: list(dir, cmd, args, conda_prefix).
p183_record_runs <- function(env = parent.frame()) {
  calls <- new.env(parent = emptyenv())
  calls$runs <- list()
  testthat::local_mocked_bindings(
    install_environment = function(override = "") "container",
    run_in_dir = function(dir, cmd, args = character(), verbose = FALSE) {
      calls$runs[[length(calls$runs) + 1L]] <- list(
        dir = normalizePath(dir, mustWork = FALSE), cmd = cmd, args = args,
        conda_prefix = Sys.getenv("CONDA_PREFIX")
      )
      0L
    },
    .env = env
  )
  calls
}

p183_expect_binding_then_package <- function(runs, src) {
  binding <- file.path(src, "inst", "binding")
  label <- paste(vapply(runs, function(r) paste(r$dir, r$cmd, paste(r$args, collapse = " ")), ""),
                 collapse = " | ")
  is_configure <- vapply(runs, function(r) grepl("configure$", r$cmd), TRUE)
  is_make <- vapply(runs, function(r) identical(basename(r$cmd), "make"), TRUE)
  is_install <- vapply(runs, function(r) {
    identical(basename(r$cmd), "R") && identical(r$args[1:2], c("CMD", "INSTALL"))
  }, TRUE)
  # configure runs in inst/binding, never in the checkout's root
  expect_true(any(is_configure), label = label)
  expect_true(all(vapply(runs[is_configure], function(r) identical(r$dir, binding), TRUE)), label = label)
  # make builds inst/binding (from there, or with -C inst/binding)
  make_binding <- vapply(runs, function(r) {
    identical(basename(r$cmd), "make") &&
      (identical(r$dir, binding) ||
         any(vapply(r$args[which(r$args == "-C") + 1L], function(a) {
           p <- if (startsWith(a, "/")) a else file.path(r$dir, a)
           identical(normalizePath(p, mustWork = FALSE), binding)
         }, TRUE)))
  }, TRUE)
  expect_true(any(make_binding), label = label)
  expect_true(any(is_install), label = label)
  if (any(make_binding) && any(is_install) && any(is_configure)) {
    expect_lt(max(which(is_configure)), min(which(make_binding)))
    expect_lt(max(which(make_binding)), min(which(is_install)))
  }
  invisible()
}

test_that("install_cuplyr(method = \"conda\") configures and makes the binding in inst/binding, then installs", {
  skip_on_os("windows")
  src <- p183_checkout()
  prefix <- withr::local_tempdir("p183-conda-")
  dir.create(file.path(prefix, "include", "cudf"), recursive = TRUE)
  dir.create(file.path(prefix, "lib"))
  dir.create(file.path(prefix, "bin"))
  file.create(file.path(prefix, "include", "cudf", "types.hpp"))
  file.create(file.path(prefix, "lib", "libcudf.so"))
  writeLines("#!/bin/sh", file.path(prefix, "bin", "nvcc"))
  Sys.chmod(file.path(prefix, "bin", "nvcc"), "0755")
  calls <- p183_record_runs()

  suppressMessages(install_via_conda(src, conda_prefix = prefix, configure_args = character(),
                                     dry_run = FALSE, verbose = FALSE))

  p183_expect_binding_then_package(calls$runs, src)
  cfg <- Filter(function(r) grepl("configure$", r$cmd), calls$runs)
  expect_true(all(vapply(cfg, function(r) identical(normalizePath(r$conda_prefix), normalizePath(prefix)), TRUE)))
})

test_that("install_cuplyr(method = \"system\") configures and makes the binding in inst/binding, then installs", {
  skip_on_os("windows")
  src <- p183_checkout()
  calls <- p183_record_runs()
  testthat::local_mocked_bindings(
    check_deps = function(...) list(checks = list(cuda = list(ok = TRUE), cudf = list(ok = TRUE)))
  )

  suppressMessages(install_via_system(src, configure_args = character(), dry_run = FALSE, verbose = FALSE))

  p183_expect_binding_then_package(calls$runs, src)
})

test_that("the dry runs of the conda and system methods name inst/binding, not a top-level configure", {
  skip_on_os("windows")
  src <- p183_checkout()
  calls <- p183_record_runs()
  testthat::local_mocked_bindings(
    check_deps = function(...) list(checks = list(cuda = list(ok = TRUE), cudf = list(ok = TRUE)))
  )
  prefix <- withr::local_tempdir("p183-conda-")
  dir.create(file.path(prefix, "include", "cudf"), recursive = TRUE)
  dir.create(file.path(prefix, "lib"))
  dir.create(file.path(prefix, "bin"))
  file.create(file.path(prefix, "include", "cudf", "types.hpp"))
  file.create(file.path(prefix, "lib", "libcudf.so"))
  writeLines("#!/bin/sh", file.path(prefix, "bin", "nvcc"))

  for (run in list(
    function() install_via_conda(src, conda_prefix = prefix, configure_args = character(),
                                 dry_run = TRUE, verbose = FALSE),
    function() install_via_system(src, configure_args = character(), dry_run = TRUE, verbose = FALSE)
  )) {
    msgs <- character()
    withCallingHandlers(run(), message = function(m) {
      msgs <<- c(msgs, conditionMessage(m))
      invokeRestart("muffleMessage")
    })
    steps <- msgs[grepl("[dry-run]", msgs, fixed = TRUE) & grepl("configure|make|INSTALL", msgs)]
    label <- paste(msgs, collapse = " | ")
    expect_true(any(grepl("inst/binding", steps, fixed = TRUE) & grepl("configure", steps, fixed = TRUE)),
                label = label)
    expect_true(any(grepl("make", steps, fixed = TRUE) & grepl("inst/binding", steps, fixed = TRUE)),
                label = label)
    with_configure <- steps[grepl("configure", steps, fixed = TRUE)]
    expect_true(all(grepl("inst/binding", with_configure, fixed = TRUE)), label = label)
  }
  expect_length(calls$runs, 0L)
})

test_that("patch_makevars_for_cloud() patches the binding's Makevars in inst/binding/src", {
  src <- p183_checkout()
  makevars <- file.path(src, "inst", "binding", "src", "Makevars")
  writeLines(c("PKG_CPPFLAGS=-I/x", "PKG_LIBS=-lcudf"), makevars)
  withr::local_envvar(CONDA_PREFIX = "/opt/rapids")

  expect_true(suppressMessages(patch_makevars_for_cloud(src, "/usr/lib/drv")))
  mk <- readLines(makevars)
  expect_match(mk[grepl("^PKG_LIBS=", mk)], "-rpath,/usr/lib/drv", fixed = TRUE)
  expect_false(file.exists(file.path(src, "src", "Makevars")))
})

# --- install.sh from a checkout ---------------------------------------------------------------

p183_install_sh <- function() p183_repo_file("install.sh")

# Runs install.sh in `cwd` with fake commands from `bin` first on PATH.
p183_run_install_sh <- function(args, cwd, bin, env = character()) {
  skip_on_os("windows")
  env[["PATH"]] <- paste(c(bin, "/usr/bin", "/bin"), collapse = ":")
  unset <- setdiff(c("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CUDA_HOME", "CUDF_HOME"), names(env))
  cmd <- c(as.vector(rbind("-u", unset)), sprintf("%s=%s", names(env), env),
           "bash", p183_install_sh(), args)
  out <- withr::with_dir(cwd, system2("env", cmd, stdout = TRUE, stderr = TRUE))
  list(status = as.integer(attr(out, "status") %||% 0L), output = paste(out, collapse = "\n"))
}

p183_fake_command <- function(bin, name, body) {
  dir.create(bin, recursive = TRUE, showWarnings = FALSE)
  path <- file.path(bin, name)
  writeLines(c("#!/usr/bin/env bash", body), path)
  Sys.chmod(path, "0755")
  path
}

test_that("install.sh --method=system builds the binding in inst/binding, then installs the package", {
  src <- p183_checkout()
  bin <- withr::local_tempdir("p183-bin-")
  log <- file.path(bin, "calls.log")
  writeLines(c("#!/usr/bin/env bash", sprintf('echo "$(pwd -P) configure" >> %s', shQuote(log)), "exit 0"),
             file.path(src, "inst", "binding", "configure"))
  p183_fake_command(bin, "make", sprintf('echo "$(pwd -P) make $*" >> %s', shQuote(log)))
  p183_fake_command(bin, "R", sprintf('echo "$(pwd -P) R $*" >> %s', shQuote(log)))
  p183_fake_command(bin, "Rscript", "exit 0")

  res <- p183_run_install_sh("--method=system", cwd = src, bin = bin, env = c(HOME = bin))

  expect_identical(res$status, 0L, label = res$output)
  calls <- if (file.exists(log)) readLines(log) else character()
  label <- paste(c(res$output, calls), collapse = "\n")
  binding <- file.path(src, "inst", "binding")
  cfg <- grep(" configure$", calls)
  mk <- which(grepl(" make", calls) &
                (startsWith(calls, paste0(binding, " ")) | grepl("inst/binding", calls, fixed = TRUE)))
  inst <- grep(" R CMD INSTALL", calls, fixed = TRUE)
  expect_true(length(cfg) >= 1L && all(startsWith(calls[cfg], paste0(binding, " "))), label = label)
  expect_true(length(mk) >= 1L, label = label)
  expect_true(length(inst) >= 1L && all(startsWith(calls[inst], paste0(src, " "))), label = label)
  if (length(cfg) && length(mk) && length(inst)) {
    expect_lt(max(cfg), min(mk))
    expect_lt(max(mk), min(inst))
  }
})

test_that("install.sh's conda and system dry runs name inst/binding, not a top-level configure", {
  src <- p183_checkout()
  bin <- withr::local_tempdir("p183-bin-")
  p183_fake_command(bin, "R", "exit 0")
  p183_fake_command(bin, "Rscript", "exit 0")

  for (method in c("--method=conda", "--method=system")) {
    res <- p183_run_install_sh(c(method, "--dry-run"), cwd = src, bin = bin, env = c(HOME = bin))
    expect_identical(res$status, 0L, label = res$output)
    lines <- strsplit(res$output, "\n", fixed = TRUE)[[1]]
    steps <- lines[grepl("[dry-run]", lines, fixed = TRUE) & grepl("configure|make", lines)]
    expect_true(any(grepl("inst/binding", steps, fixed = TRUE) & grepl("configure", steps, fixed = TRUE)),
                label = res$output)
    expect_true(any(grepl("make", steps, fixed = TRUE) & grepl("inst/binding", steps, fixed = TRUE)),
                label = res$output)
    with_configure <- steps[grepl("configure", steps, fixed = TRUE)]
    expect_true(all(grepl("inst/binding", with_configure, fixed = TRUE)), label = res$output)
  }
})

test_that("install.sh finds a checkout whose configure is in inst/binding (no clone)", {
  src <- p183_checkout()
  bin <- withr::local_tempdir("p183-bin-")
  log <- file.path(bin, "git.log")
  p183_fake_command(bin, "R", "exit 0")
  p183_fake_command(bin, "Rscript", "exit 0")
  p183_fake_command(bin, "git", c(sprintf('echo "$*" >> %s', shQuote(log)), "exit 1"))

  res <- p183_run_install_sh(c("--method=system", "--dry-run"), cwd = src, bin = bin, env = c(HOME = bin))

  expect_identical(res$status, 0L, label = res$output)
  expect_false(file.exists(log))
  expect_match(res$output, src, fixed = TRUE)
})
