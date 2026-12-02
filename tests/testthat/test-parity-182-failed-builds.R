# 182: on R devel the dependency step remembers a Suggests package that did not
# build (with the version the lockfile named) and leaves it out until that
# version changes. The helpers are in .github/scripts/failed-builds.R; these
# tests read the source checkout and skip in an installed package. No GPU.

p182f_env <- function() {
  root <- testthat::test_path("..", "..")
  script <- file.path(root, ".github", "scripts", "failed-builds.R")
  if (!file.exists(script)) testthat::skip("not in a source checkout; .github/ is not shipped")
  env <- new.env(parent = baseenv())
  sys.source(script, envir = env)
  env
}

# The shape pak writes: one object per package, "ref" and "package" first.
p182f_lock <- function(path) {
  writeLines(c(
    '{',
    '  "lockfile_version": 1,',
    '  "os": "Ubuntu 24.04 LTS",',
    '  "r_version": "R Under development",',
    '  "packages": [',
    '    {',
    '      "ref": "any::cli",',
    '      "package": "cli",',
    '      "version": "3.6.5",',
    '      "type": "standard",',
    '      "dependencies": [],',
    '      "sources": ["https://example.org/src/contrib/cli_3.6.5.tar.gz"]',
    '    },',
    '    {',
    '      "ref": "any::duckdb",',
    '      "package": "duckdb",',
    '      "version": "1.4.2",',
    '      "type": "standard",',
    '      "dependencies": ["DBI"]',
    '    },',
    '    {',
    '      "ref": "any::data.table",',
    '      "package": "data.table",',
    '      "version": "1.17.0"',
    '    }',
    '  ]',
    '}'), path)
  path
}

test_that("locked_versions() reads package and version from a lockfile", {
  env <- p182f_env()
  lock <- p182f_lock(withr::local_tempfile())
  expect_identical(env$locked_versions(lock),
                   c(cli = "3.6.5", duckdb = "1.4.2", data.table = "1.17.0"))
  empty <- withr::local_tempfile()
  writeLines('{"packages": []}', empty)
  expect_identical(env$locked_versions(empty), character())
})

test_that("a failure is skipped until the locked version changes", {
  env <- p182f_env()
  lib <- withr::local_tempdir()
  expect_identical(nrow(env$read_failed_builds(lib)), 0L)

  failed <- data.frame(package = "duckdb", version = "1.4.2", stringsAsFactors = FALSE)
  env$write_failed_builds(lib, failed)
  expect_true(file.exists(env$failed_builds_file(lib)))
  # The record is a file, not a directory: the dependency step drops
  # directories of a library that have no package metadata.
  expect_false(dir.exists(env$failed_builds_file(lib)))
  back <- env$read_failed_builds(lib)
  expect_identical(back, failed)

  sugg <- c("duckdb", "cli")
  expect_identical(env$still_failing(back, c(cli = "3.6.5", duckdb = "1.4.2"), sugg), "duckdb")
  # A new version is tried again.
  expect_identical(env$still_failing(back, c(cli = "3.6.5", duckdb = "1.4.3"), sugg), character())
  # A package the lockfile no longer names, or one that isn't in Suggests.
  expect_identical(env$still_failing(back, c(cli = "3.6.5"), sugg), character())
  expect_identical(env$still_failing(back, c(duckdb = "1.4.2"), "cli"), character())

  env$write_failed_builds(lib, failed[0, ])
  expect_false(file.exists(env$failed_builds_file(lib)))
})

test_that("a damaged record is ignored", {
  env <- p182f_env()
  lib <- withr::local_tempdir()
  writeLines(c("what", "is\tthis"), env$failed_builds_file(lib))
  expect_identical(nrow(env$read_failed_builds(lib)), 0L)
})

test_that("only a package named on a failure line is blamed", {
  env <- p182f_env()
  msg <- paste("Error: ! error in pak subprocess",
               "Caused by error in `stop_task_build(state, worker)`:",
               "! Failed to build source package duckdb.", "Using a cache for cli",
               sep = "\n")
  expect_identical(env$named_in_failure(msg, c("duckdb", "cli", "DBI")), "duckdb")
  # `.` in a name is literal, and a longer name that contains it doesn't count.
  msg2 <- "! Failed to build source package data.table2."
  expect_identical(env$named_in_failure(msg2, c("data.table", "data_table")), character())
  expect_identical(env$named_in_failure("all fine", "cli"), character())
  # The progress line names the package and its version.
  expect_identical(env$named_in_failure("✖ Failed to build duckdb 1.4.2 (41m 3s)",
                                        c("duckdb", "cli")), "duckdb")
})

test_that("a download or network failure blames no package", {
  env <- p182f_env()
  msg <- paste("Error: ! error in pak subprocess",
               "Caused by error:",
               "! Failed to download duckdb from https://cloud.r-project.org/src/contrib/duckdb_1.4.2.tar.gz.",
               "Caused by error in `download.file()`:",
               "! Timeout of 60 seconds was reached", sep = "\n")
  expect_identical(env$named_in_failure(msg, c("duckdb", "cli")), character())
  expect_identical(env$named_in_failure("Failed to download cli 3.6.5 from the cache.", "cli"),
                   character())
  # The error text of a condition holds the parent's message too.
  e <- structure(class = c("error", "condition"),
                 list(message = "Failed to install duckdb", call = NULL,
                      parent = simpleError("Failed to build source package duckdb.")))
  expect_identical(env$named_in_failure(env$error_text(e), "duckdb"), "duckdb")
  e2 <- simpleError("Failed to download duckdb from https://example.org/duckdb.tar.gz.")
  expect_identical(env$named_in_failure(env$error_text(e2), "duckdb"), character())
})

test_that("a compile line does not blame an unrelated package", {
  env <- p182f_env()
  msg <- paste(
    "! Failed to build source package duckdb.",
    "g++ -std=gnu++17 -Wall -Werror=format-security -I/tmp/Rtmp/cli/include -c cli.cpp",
    "ERROR: compilation failed for package 'duckdb' (see /home/runner/work/cli/cli.log)",
    "error: cli.h: No such file or directory", sep = "\n")
  # `cli` is in a path and on lines that say "error"/"failed", yet isn't blamed.
  expect_identical(env$named_in_failure(msg, c("duckdb", "cli", "Werror", "format")), "duckdb")
  expect_identical(env$named_in_failure(
    "-Werror=format-security /build/cli/src/x.c: error: failed", c("cli", "format")), character())
})

test_that("the Suggests helpers read and trim a DESCRIPTION", {
  env <- p182f_env()
  dcf <- matrix(c("pkg", "testthat (>= 3.0.0),\n    duckdb,\n    cli"), nrow = 1,
                dimnames = list(NULL, c("Package", "Suggests")))
  expect_identical(env$suggests_of(dcf), c("testthat", "duckdb", "cli"))
  expect_identical(env$suggests_of(dcf[, "Package", drop = FALSE]), character())
  expect_identical(env$suggests_of(env$drop_suggests(dcf, "duckdb")), c("testthat", "cli"))
  expect_identical(env$suggests_of(env$drop_suggests(dcf, character())), c("testthat", "duckdb", "cli"))
})

test_that("installed_versions() names the packages of a library", {
  env <- p182f_env()
  lib <- withr::local_tempdir()
  expect_identical(length(env$installed_versions(lib)), 0L)
  dir.create(file.path(lib, "toy", "Meta"), recursive = TRUE)
  writeLines(c("Package: toy", "Version: 0.1.0", "Title: t", "Description: d",
               "License: GPL-3", "Built: R 4.5.0; ; 2026-01-01 00:00:00 UTC; unix"),
             file.path(lib, "toy", "DESCRIPTION"))
  saveRDS(list(DESCRIPTION = c(Package = "toy", Version = "0.1.0", Built = "R 4.5.0; ; 2026-01-01 00:00:00 UTC; unix")),
          file.path(lib, "toy", "Meta", "package.rds"))
  expect_identical(env$installed_versions(lib), c(toy = "0.1.0"))
})

test_that("installed_at_locked() compares element by element", {
  env <- p182f_env()
  have <- c(cli = "3.6.5", duckdb = "1.4.1")
  locked <- c(cli = "3.6.5", duckdb = "1.4.2", R6 = "2.6.0")
  expect_identical(env$installed_at_locked(have, locked, c("cli", "duckdb", "R6", "zzz")),
                   c(TRUE, FALSE, FALSE, FALSE))
  # No lockfile: nothing counts as installed at its locked version.
  expect_identical(env$installed_at_locked(have, character(), c("cli", "duckdb")), c(FALSE, FALSE))
  expect_identical(env$installed_at_locked(have, locked, character()), logical())
})
