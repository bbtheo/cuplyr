# #184, #280: the source-install helpers (install_cuplyr(), detect_environment(),
# diagnose_loader()) are defunct as of 0.3.0 (test-parity-280-defunct.R tests
# that they stop), now that `install.packages("cuplyr")` followed by
# `cuplyr_install()` is the install path. What is left to check here:
#
# - Nothing else in the package calls them, so no other function
#   (verify_installation(), check_deps(), ...) stops or warns because of them.
# - No message outside R/install.R sends users to install_cuplyr().
#
# (The tests of the deprecation warnings, and of install.sh's deprecation
# notice, went with the code that warned: install.sh's notice is in
# test-parity-280-install-sh.R.)
#
# No test here needs a GPU.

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

test_that("no other function in the package calls a defunct install helper", {
  ns <- asNamespace("cuplyr")
  defunct <- c("install_cuplyr", "detect_environment", "diagnose_loader")
  offenders <- character()
  for (name in ls(ns, all.names = TRUE)) {
    if (name %in% defunct) next
    f <- get(name, envir = ns)
    if (!is.function(f) || is.primitive(f)) next
    used <- intersect(all.names(body(f)), defunct)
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
