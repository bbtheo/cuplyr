# #317, round 3: the zero shard selects a test file that reaches the oracle
# through a helper, not only one that names it.
#
#  - sorted0_files() reads the files testthat sources before a test file
#    (helper*.R and setup*.R, .R or .r) of the test directory: a
#    top-level `name <- function(...)` whose body uses expect_same_as_dplyr(),
#    expect_same_as_dplyr_lazy(), oracle_expect_exact() or a function that
#    already reaches one of them is an oracle wrapper too (to a fixed point), and
#    a test file that uses any of these names is selected.
#  - A helper that never reaches the oracle selects nothing, even when it names
#    the oracle in a comment or a string.

p317h_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

p317h_lib <- function() {
  root <- p317h_root()
  skip_if_not(file.exists(file.path(root, "tools", "run-tests-lib.R")),
              "source tree not available in this test context")
  e <- new.env(parent = globalenv())
  sys.source(file.path(root, "tools", "run-tests-lib.R"), envir = e)
  e
}

test_that("#317: a test file that calls the oracle only through helper wrappers is selected", {
  lib <- p317h_lib()
  dir <- withr::local_tempdir("cuplyr317w-")
  w <- function(name, lines) writeLines(lines, file.path(dir, name))
  # helper-a.R sorts before helper-wrap.R, so outermost() is read before the
  # outer() it calls is known to reach the oracle: one pass over the helpers
  # in file order would miss it
  w("helper-a.R", c(
    "# a wrapper of a wrapper of a wrapper, in a file before the one it calls",
    "outermost <- function(df) outer(df)"
  ))
  w("helper-wrap.R", c(
    "# inner() is the oracle with a fixed pipeline; outer() wraps inner()",
    "inner <- function(df) expect_same_as_dplyr(df, function(d) d)",
    "outer <- function(df) {",
    "  for (lazy in c(FALSE, TRUE)) inner(df)",
    "}",
    "# the lazy twin as a value, and the exact comparison",
    "pick <- function(lazy) if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr",
    "exact = function(a, b) oracle_expect_exact(a, b)"
  ))
  w("helper-plain.R", c(
    "# plain_check() is not expect_same_as_dplyr(): it never reaches the oracle",
    "plain_check <- function(x) {",
    "  msg <- \"expect_same_as_dplyr\"",
    "  expect_true(nzchar(msg) && x)",
    "}",
    "# a top-level call is not a definition",
    "invisible(inner)"
  ))
  w("test-outer.R", 'test_that("a", { outer(data.frame(x = 1)) })')
  w("test-outermost.R", 'test_that("a", { outermost(data.frame(x = 1)) })')
  w("test-inner.R", 'test_that("a", { inner(data.frame(x = 1)) })')
  w("test-pick.R", 'test_that("a", { pick(TRUE)(data.frame(x = 1), identity) })')
  w("test-exact.R", 'test_that("a", { exact(1, 1) })')
  w("test-plain.R", 'test_that("a", { plain_check(TRUE) })')
  w("test-mention.R", c("# outer() would be too slow here", 'test_that("outer", { expect_true(TRUE) })'))
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))

  got <- lib$sorted0_files(dir, files, serial = character(), exclude = character())
  expect_identical(got, lib$sort_bytes(paste0("test-", c("exact", "inner", "outer", "outermost", "pick"), ".R")))

  # the wrapper names found in the helpers
  expect_setequal(setdiff(lib$oracle_names(dir), lib$oracle_names(withr::local_tempdir("cuplyr317n-"))),
                  c("inner", "outer", "outermost", "pick", "exact"))
  # with no helpers, the oracle itself
  expect_setequal(lib$oracle_names(withr::local_tempdir("cuplyr317n-")),
                  c("expect_same_as_dplyr", "expect_same_as_dplyr_lazy", "oracle_expect_exact"))
})

test_that("#317: a helper that does not parse adds no wrappers and does not stop the selection", {
  lib <- p317h_lib()
  dir <- withr::local_tempdir("cuplyr317b-")
  writeLines(c("broken <- function(df) expect_same_as_dplyr(df, identity", ""),
             file.path(dir, "helper-broken.R"))
  writeLines('test_that("a", { broken(data.frame(x = 1)) })', file.path(dir, "test-broken-user.R"))
  writeLines('test_that("a", { expect_same_as_dplyr(data.frame(x = 1), identity) })',
             file.path(dir, "test-direct.R"))
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))
  expect_identical(lib$sorted0_files(dir, files, character(), character()), "test-direct.R")
})

test_that("#317: helpers are found by testthat's own file patterns", {
  lib <- p317h_lib()
  dir <- withr::local_tempdir("cuplyr317p-")
  w <- function(name, lines) writeLines(lines, file.path(dir, name))
  # testthat sources ^helper.*\.[rR]$ and ^setup.*\.[rR]$, not only helper-*.R
  w("helper_x.r", "underscore_lower <- function(df) expect_same_as_dplyr(df, identity)")
  w("helper.R", "bare <- function(df) expect_same_as_dplyr(df, identity)")
  w("setup-y.R", "from_setup <- function(df) expect_same_as_dplyr(df, identity)")
  # neither a helper nor a setup file: testthat never sources it
  w("utils-z.R", "not_sourced <- function(df) expect_same_as_dplyr(df, identity)")
  for (nm in c("underscore_lower", "bare", "from_setup", "not_sourced")) {
    w(paste0("test-", nm, ".R"), sprintf('test_that("a", { %s(data.frame(x = 1)) })', nm))
  }
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))
  expect_identical(lib$sorted0_files(dir, files, character(), character()),
                   lib$sort_bytes(paste0("test-", c("bare", "from_setup", "underscore_lower"), ".R")))
})

test_that("#317: the real test directory's helper wrappers select their users", {
  lib <- p317h_lib()
  dir <- file.path(p317h_root(), "tests", "testthat")
  nms <- lib$oracle_names(dir)
  # p74_native() (helper-parity-74.R) calls f124_check(), defined in a helper
  # that sorts after it
  expect_true(all(c("f48_check", "f67_check", "f124_check", "f26_check", "f35_expect_parity",
                    "expect_parquet_same_as_dplyr", "p74_native") %in% nms),
              info = paste(nms, collapse = ", "))
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))
  got <- lib$sorted0_files(dir, files, serial = character(), exclude = character())
  for (f in c("test-parity-F48-types.R", "test-parity-F67-negzero.R", "test-parity-F124-window.R",
              "test-parity-74-narm.R")) {
    expect_true(f %in% got, info = f)
  }
})
