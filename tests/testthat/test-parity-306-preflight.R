# Acceptance tests for #306: cuplyr_install(source = TRUE) refuses a prefix
# whose libcudf is older than the binding's configure accepts, before anything
# is built, and reads that floor from the configure it is about to run
# (CUDF_MIN_VERSION), not from a second constant.
#
# Fixtures: fake binding sources, a fake RAPIDS prefix and a temporary cache
# from helper-parity-183.R. Nothing is compiled against RAPIDS, nothing is
# downloaded and no GPU is used.

# The libcudf version header of a prefix (as RAPIDS installs it).
p306_set_version <- function(prefix, major, minor, patch = 0L) {
  writeLines(c("#pragma once", "",
               paste("#define CUDF_VERSION_MAJOR", major),
               paste("#define CUDF_VERSION_MINOR", minor),
               paste("#define CUDF_VERSION_PATCH", patch)),
             file.path(prefix, "include", "cudf", "version_config.hpp"))
  invisible(prefix)
}

# Fake binding sources whose configure defines CUDF_MIN_VERSION as `floor`, the
# way the real one does (a shell assignment near the top).
p306_sources <- function(floor, env = parent.frame()) {
  src <- p183_fake_sources(env = env)
  cfg <- file.path(src, "configure")
  lines <- readLines(cfg)
  lines <- append(lines, c("# Supported libcudf: CUDF_MIN_VERSION and later.",
                           paste0('CUDF_MIN_VERSION="', floor, '"'),
                           'CUDF_INSTALL_VERSION="26.10"'), after = 2L)
  writeLines(lines, cfg)
  src
}

p306_configure_floor <- function() {
  root <- cuplyr_source_root()
  lines <- readLines(file.path(root, "inst", "binding", "configure"), warn = FALSE)
  hit <- regmatches(lines, regexec('^CUDF_MIN_VERSION="([0-9.]+)"', lines))
  hit <- Filter(length, hit)
  if (length(hit) == 0L) NA_character_ else hit[[1L]][[2L]]
}

test_that("a prefix with a libcudf older than configure's floor is refused before configure runs", {
  p183_skip_unless_tools()
  src <- p306_sources("26.02")
  b <- p183_local_build(src)
  prefix <- p306_set_version(p183_fake_prefix(), 25, 12, 0)

  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  msg <- conditionMessage(err)
  # names what it found, where, and the floor
  expect_match(msg, "25.12", fixed = TRUE)
  expect_match(msg, "26.02", fixed = TRUE)
  expect_match(msg, prefix, fixed = TRUE)
  expect_match(msg, "libcudf", fixed = TRUE)
  # nothing ran and nothing was installed
  expect_identical(p183_configure_runs(b$log), 0L)
  expect_length(p183_staging_left(b$cache), 0L)
  expect_false(dir.exists(file.path(b$cache, "source-builds-v1")))
})

test_that("the floor is the one in the configure that would run, not a constant", {
  p183_skip_unless_tools()
  src <- p306_sources("99.04")
  b <- p183_local_build(src)
  prefix <- p306_set_version(p183_fake_prefix(), 26, 10, 2)

  err <- expect_error(p183_install(prefix), class = "cuplyr_install_error")
  expect_match(conditionMessage(err), "99.04", fixed = TRUE)
  expect_match(conditionMessage(err), "26.10", fixed = TRUE)
  expect_identical(p183_configure_runs(b$log), 0L)
})

test_that("a libcudf at or above the floor builds", {
  p183_skip_unless_tools()
  for (v in list(c(26, 2, 0), c(26, 10, 2), c(27, 0, 0))) {
    src <- p306_sources("26.02")
    b <- p183_local_build(src)
    prefix <- p306_set_version(p183_fake_prefix(), v[[1]], v[[2]], v[[3]])
    info <- p183_install(prefix)
    expect_s3_class(info, "cuplyr_backend_info")
    expect_identical(normalizePath(info$source_build_prefix), prefix)
    expect_identical(p183_configure_runs(b$log), 1L)
  }
})

test_that("an unreadable libcudf version, or a configure with no floor, is left to configure", {
  p183_skip_unless_tools()
  # no version_config.hpp in the prefix: configure warns and goes on, so the
  # preflight does not refuse either
  src <- p306_sources("26.02")
  b <- p183_local_build(src)
  prefix <- p183_fake_prefix()
  expect_false(file.exists(file.path(prefix, "include", "cudf", "version_config.hpp")))
  expect_s3_class(p183_install(prefix), "cuplyr_backend_info")

  # sources whose configure defines no floor: nothing to compare against
  src2 <- p183_fake_sources()
  b2 <- p183_local_build(src2)
  prefix2 <- p306_set_version(p183_fake_prefix(), 25, 12, 0)
  expect_s3_class(p183_install(prefix2), "cuplyr_backend_info")
})

test_that("the package's own configure defines the floor the R checks use", {
  skip_if_no_source_tree()
  floor <- p306_configure_floor()
  expect_false(is.na(floor))
  # check_deps(), diagnostics() and verify_installation() compare against
  # cuplyr_min_libcudf: it must be the same value as the build's
  expect_identical(cuplyr_min_libcudf, floor)
})
