# Acceptance tests for #183: the conda package keeps building the binding into
# the package.
#
# The conda package (conda/build.sh) builds inst/binding against the host
# environment and installs it as binding/cuplyr.so, which the loader takes
# before anything in the cache, so nothing is downloaded. Its package test
# (conda/test-package.R, run by rattler-build in the test environment) reports
# that binding. Building the conda package itself is a maintainers' step; here
# the recipe's files are checked as text. (The tests of the old source routes,
# and of the checkout layout they built from, went in 0.3.0, #280.)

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
