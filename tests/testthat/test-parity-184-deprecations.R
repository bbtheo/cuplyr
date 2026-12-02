# #184: the source-install helpers are deprecated (lifecycle, as of 0.3.0, for
# removal in 0.4.0) now that `install.packages("cuplyr")` followed by
# `cuplyr_install()` is the install path.
#
# - install_cuplyr() points to cuplyr_install(); when one of its source-install
#   arguments (method, repo, ref, configure_args) is given, the warning names it
#   and points to cuplyr_install(source = TRUE).
# - detect_environment() and diagnose_loader() (the Colab and loader helpers)
#   are deprecated too; diagnose_loader() points to cuplyr_backend_info().
# - Each call warns once (one lifecycle warning, never a second one from an
#   internal call of another deprecated helper) and still does what it did.
# - Nothing else in the package calls the deprecated helpers, so no other
#   function (verify_installation(), check_deps(), ...) warns.
# - install.sh says it is deprecated and what to use instead.
#
# No test here needs a GPU: the install routes are mocked or stopped before they
# build anything.

p184_deprecations <- function(expr) {
  warnings <- list()
  value <- withCallingHandlers(
    tryCatch(expr, error = function(e) e),
    lifecycle_warning_deprecated = function(w) {
      warnings[[length(warnings) + 1L]] <<- w
      invokeRestart("muffleWarning")
    }
  )
  list(value = value, warnings = warnings,
       messages = vapply(warnings, conditionMessage, ""))
}

# --- install_cuplyr() ---------------------------------------------------------

test_that("install_cuplyr() is deprecated in favour of cuplyr_install() and still runs", {
  withr::local_options(lifecycle_verbosity = "warning")
  called <- NULL
  testthat::local_mocked_bindings(
    get_source_dir = function(repo, ref, dry_run, verbose) tempdir(),
    detect_install_method = function(src_dir = ".", verbose = FALSE) "system",
    install_via_system = function(src_dir, configure_args, dry_run, verbose) {
      called <<- list(src_dir = src_dir, dry_run = dry_run)
      invisible(TRUE)
    }
  )
  res <- NULL
  out <- p184_deprecations(suppressMessages(res <- install_cuplyr(dry_run = TRUE)))
  expect_false(inherits(out$value, "error"))
  expect_length(out$warnings, 1L)
  msg <- out$messages[[1]]
  expect_match(msg, "install_cuplyr()", fixed = TRUE)
  expect_match(msg, "0.3.0", fixed = TRUE)
  expect_match(msg, "cuplyr_install()", fixed = TRUE)
  # and it still dispatched to the install route
  expect_false(is.null(called))
  expect_true(called$dry_run)
  expect_true(res)
})

test_that("install_cuplyr()'s source-install arguments point to cuplyr_install(source = TRUE)", {
  withr::local_options(lifecycle_verbosity = "warning")
  calls <- 0L
  testthat::local_mocked_bindings(
    get_source_dir = function(repo, ref, dry_run, verbose) tempdir(),
    detect_install_method = function(src_dir = ".", verbose = FALSE) "system",
    install_via_system = function(src_dir, configure_args, dry_run, verbose) {
      calls <<- calls + 1L
      invisible(TRUE)
    },
    install_via_conda = function(src_dir, conda_prefix, configure_args, dry_run, verbose) {
      calls <<- calls + 1L
      invisible(TRUE)
    }
  )
  cases <- list(
    method = function() install_cuplyr(method = "conda", dry_run = TRUE),
    repo = function() install_cuplyr(repo = tempdir(), dry_run = TRUE),
    ref = function() install_cuplyr(ref = "v0.2.0", dry_run = TRUE),
    configure_args = function() install_cuplyr(configure_args = "--with-cuda=/x", dry_run = TRUE)
  )
  for (arg in names(cases)) {
    out <- p184_deprecations(suppressMessages(cases[[arg]]()))
    expect_false(inherits(out$value, "error"), info = arg)
    expect_length(out$warnings, 1L)
    if (length(out$warnings) == 1L) {
      msg <- out$messages[[1]]
      expect_match(msg, paste0("`", arg, "`"), fixed = TRUE, info = arg)
      expect_match(msg, "install_cuplyr()", fixed = TRUE, info = arg)
      expect_match(msg, "cuplyr_install", fixed = TRUE, info = arg)
      expect_match(msg, "source", fixed = TRUE, info = arg)
      expect_match(msg, "0.3.0", fixed = TRUE, info = arg)
    }
  }
  expect_equal(calls, length(cases))
})

test_that("install_cuplyr() warns once even though its route detects the environment", {
  withr::local_options(lifecycle_verbosity = "warning")
  # The system route detects the environment and runs check_deps() first; a
  # failing CUDA check stops it before anything is built.
  testthat::local_mocked_bindings(
    get_source_dir = function(repo, ref, dry_run, verbose) tempdir(),
    check_deps = function(...) {
      list(ok = FALSE, checks = list(cuda = list(ok = FALSE), libcudf = list(ok = FALSE)))
    }
  )
  out <- p184_deprecations(suppressMessages(install_cuplyr(method = "system", dry_run = TRUE)))
  expect_s3_class(out$value, "error")
  expect_length(out$warnings, 1L)
  expect_match(out$messages[[1]], "`method`", fixed = TRUE)
})

test_that("install_cuplyr() has a deprecated badge and names its replacement", {
  skip_if_no_source_tree()
  rd <- paste(readLines(file.path(cuplyr_source_root(), "man", "install_cuplyr.Rd"), warn = FALSE),
              collapse = "\n")
  expect_match(rd, "lifecycle-deprecated", fixed = TRUE)
  expect_match(rd, "cuplyr_install", fixed = TRUE)
  expect_match(rd, "source = TRUE", fixed = TRUE)
  expect_true(file.exists(file.path(cuplyr_source_root(), "man", "figures", "lifecycle-deprecated.svg")))
})

# --- detect_environment() -----------------------------------------------------

test_that("detect_environment() is deprecated and still returns the environment", {
  withr::local_options(lifecycle_verbosity = "warning")
  for (env in c("local", "colab", "container", "cloud_gpu")) {
    out <- p184_deprecations(detect_environment(override = env))
    expect_identical(out$value, env)
    expect_length(out$warnings, 1L)
    expect_match(out$messages[[1]], "detect_environment()", fixed = TRUE)
    expect_match(out$messages[[1]], "0.3.0", fixed = TRUE)
  }
  # without an override it still answers with one of the four values
  out <- p184_deprecations(detect_environment(override = ""))
  expect_true(out$value %in% c("local", "colab", "container", "cloud_gpu"))
  expect_length(out$warnings, 1L)
})

test_that("detect_environment() has a deprecated badge", {
  skip_if_no_source_tree()
  rd <- paste(readLines(file.path(cuplyr_source_root(), "man", "detect_environment.Rd"), warn = FALSE),
              collapse = "\n")
  expect_match(rd, "lifecycle-deprecated", fixed = TRUE)
})

# --- diagnose_loader() --------------------------------------------------------

test_that("diagnose_loader() is deprecated in favour of cuplyr_backend_info() and still runs", {
  withr::local_options(lifecycle_verbosity = "warning")
  testthat::local_mocked_bindings(find_installed_cuplyr_so = function(lib = NULL) NULL)
  printed <- NULL
  out <- p184_deprecations(printed <- utils::capture.output(res <- diagnose_loader()))
  expect_false(inherits(out$value, "error"))
  expect_length(out$warnings, 1L)
  expect_match(out$messages[[1]], "diagnose_loader()", fixed = TRUE)
  expect_match(out$messages[[1]], "cuplyr_backend_info()", fixed = TRUE)
  expect_match(out$messages[[1]], "0.3.0", fixed = TRUE)
  expect_false(res$found)
  # what it prints no longer sends the user to the deprecated installer
  expect_false(any(grepl("install_cuplyr", printed, fixed = TRUE)))
})

test_that("diagnose_loader() has a deprecated badge and says what it does not see", {
  skip_if_no_source_tree()
  rd <- paste(readLines(file.path(cuplyr_source_root(), "man", "diagnose_loader.Rd"), warn = FALSE),
              collapse = "\n")
  expect_match(rd, "lifecycle-deprecated", fixed = TRUE)
  expect_match(rd, "cuplyr_backend_info", fixed = TRUE)
  expect_match(rd, "CUPLYR_BINDING", fixed = TRUE)
})

# --- nothing else calls them ---------------------------------------------------

test_that("no other function in the package calls a deprecated install helper", {
  ns <- asNamespace("cuplyr")
  deprecated <- c("install_cuplyr", "detect_environment", "diagnose_loader")
  offenders <- character()
  for (name in ls(ns, all.names = TRUE)) {
    if (name %in% deprecated) next
    f <- get(name, envir = ns)
    if (!is.function(f) || is.primitive(f)) next
    used <- intersect(all.names(body(f)), deprecated)
    if (length(used)) offenders <- c(offenders, paste0(name, " -> ", paste(used, collapse = ", ")))
  }
  expect_identical(offenders, character())
})

test_that("only R/install.R uses the Colab and loader helpers", {
  skip_if_no_source_tree()
  helpers <- c("find_real_driver_lib", "disable_cuda_stubs", "configure_cloud_library_paths",
               "register_library_paths", "patch_makevars_for_cloud",
               "validate_cloud_loader_resolution", "find_installed_cuplyr_so")
  root <- cuplyr_source_root()
  # the functions R/install.R defines may call each other until 0.4.0 removes them
  exprs <- parse(file.path(root, "R", "install.R"), keep.source = FALSE)
  install_fns <- unlist(lapply(exprs, function(e) {
    if (is.call(e) && identical(e[[1]], as.name("<-")) && is.name(e[[2]])) as.character(e[[2]])
  }))
  ns <- asNamespace("cuplyr")
  offenders <- character()
  for (name in setdiff(ls(ns, all.names = TRUE), install_fns)) {
    f <- get(name, envir = ns)
    if (!is.function(f) || is.primitive(f)) next
    used <- intersect(all.names(body(f)), helpers)
    if (length(used)) offenders <- c(offenders, paste0(name, " -> ", paste(used, collapse = ", ")))
  }
  expect_identical(offenders, character())
})

test_that("no message outside R/install.R sends users to install_cuplyr()", {
  skip_if_no_source_tree()
  files <- setdiff(list.files(file.path(cuplyr_source_root(), "R"), pattern = "[.]R$", full.names = TRUE),
                   file.path(cuplyr_source_root(), "R", "install.R"))
  hits <- character()
  for (f in files) {
    lines <- readLines(f, warn = FALSE)
    at <- grep("install_cuplyr", lines, fixed = TRUE)
    if (length(at)) hits <- c(hits, paste0(basename(f), ":", at, ": ", trimws(lines[at])))
  }
  expect_identical(hits, character())
})

test_that("verify_installation() does not warn about a deprecated helper", {
  withr::local_options(lifecycle_verbosity = "warning")
  # stop it at the first GPU step: the binding check
  testthat::local_mocked_bindings(
    cuplyr_backend_state = function(load = FALSE) {
      list(loaded = FALSE, problem = "no binding (test)", source = NA_character_, path = NA_character_)
    }
  )
  out <- p184_deprecations(utils::capture.output(res <- verify_installation()))
  expect_false(inherits(out$value, "error"))
  expect_length(out$warnings, 0L)
  expect_false(res$ok)
})

# --- install.sh -----------------------------------------------------------------

test_that("install.sh says it is deprecated and what to use instead", {
  skip_if_no_source_tree()
  script <- file.path(cuplyr_source_root(), "install.sh")
  skip_if_not(file.exists(script), "install.sh not in this checkout")
  out <- suppressWarnings(system2("bash", c(shQuote(script), "--help"), stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status") %||% 0L
  expect_equal(as.integer(status), 0L, info = paste(out, collapse = "\n"))
  text <- paste(out, collapse = "\n")
  expect_match(text, "deprecated", ignore.case = TRUE)
  expect_match(text, "0.4.0", fixed = TRUE)
  expect_match(text, "install.packages(\"cuplyr\")", fixed = TRUE)
  expect_match(text, "cuplyr_install()", fixed = TRUE)
  expect_match(text, "cuplyr_install(source = TRUE", fixed = TRUE)
})

test_that("install.sh prints its deprecation notice first, on stderr", {
  skip_if_no_source_tree()
  script <- file.path(cuplyr_source_root(), "install.sh")
  skip_if_not(file.exists(script), "install.sh not in this checkout")
  err <- tempfile()
  on.exit(unlink(err), add = TRUE)
  out <- suppressWarnings(system2("bash", c(shQuote(script), "--help"), stdout = TRUE, stderr = err))
  err_text <- readLines(err, warn = FALSE)
  expect_true(length(err_text) > 0L)
  expect_match(err_text[[1]], "deprecated", ignore.case = TRUE)
  # the usage text itself stays on stdout
  expect_true(any(grepl("--method", out, fixed = TRUE)))
})
