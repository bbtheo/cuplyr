# configure's wheel mode (#177 round 2-3): the checks added after the
# acceptance tests in test-parity-177-configure-wheels.R. librmm.so must be in
# the prefix, the prefix's libraries are linked by absolute path, a template
# line the rewrites miss fails the run (and leaves no src/Makevars), and a
# prefix path with characters that sed or make would misread is refused up
# front. Like the acceptance file, configure runs in a scratch package copy
# against fake prefixes: no GPU and no CUDA install needed.

cw_configure_script <- function() {
  normalizePath(file.path(testthat::test_path("..", ".."), "inst", "binding", "configure"),
                mustWork = FALSE)
}

cw_skip <- function() {
  skip_on_os("windows")
  skip_if_not(file.exists(cw_configure_script()),
              message = "configure not available in this test context")
}

cw_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

# What fetch-wheels --build lays out, as empty files (as in the acceptance file).
cw_fake_wheel_prefix <- function(root, omit = character()) {
  files <- c("include/cudf/types.hpp", "include/rmm/rmm.hpp",
             "include/rapids/cuda/stream_ref", "include/cuda_runtime_api.h",
             "lib/libcudf.so", "lib/librmm.so", "lib/libcudart.so.13")
  for (f in setdiff(files, omit)) cw_touch(file.path(root, f))
  writeLines(c("#define CUDF_VERSION_MAJOR 26", "#define CUDF_VERSION_MINOR 10",
               "#define CUDF_VERSION_PATCH 2"),
             file.path(root, "include", "cudf", "version_config.hpp"))
  root
}

# A scratch package: configure and src/Makevars.in, the template edited by
# `edit` (a function of its lines) when given.
cw_pkg <- function(edit = NULL, pkg = NULL, env = parent.frame()) {
  if (is.null(pkg)) pkg <- withr::local_tempdir("cuplyr-configure-", .local_envir = env)
  dir.create(file.path(pkg, "src"), recursive = TRUE, showWarnings = FALSE)
  file.copy(cw_configure_script(), pkg)
  tmpl <- readLines(file.path(dirname(cw_configure_script()), "src", "Makevars.in"))
  if (!is.null(edit)) tmpl <- edit(tmpl)
  writeLines(tmpl, file.path(pkg, "src", "Makevars.in"))
  pkg
}

# Runs wheel-mode configure in `pkg`. Every argument is shell-quoted, so a
# prefix with a space, a newline or a $ reaches configure as it is.
cw_run <- function(pkg, prefix) {
  args <- c("-u", "CUDF_HOME", "-u", "CUDA_HOME", "-u", "CONDA_PREFIX",
            paste0("CUPLYR_WHEEL_PREFIX=", prefix), "CUPLYR_ALLOW_CUDA_STUBS=1",
            "bash", "configure")
  out <- withr::with_dir(pkg, suppressWarnings(
    system2("env", shQuote(args), stdout = TRUE, stderr = TRUE)))
  status <- attr(out, "status")
  makevars <- file.path(pkg, "src", "Makevars")
  pkg_libs <- character()
  if (file.exists(makevars)) {
    pkg_libs <- sub("^PKG_LIBS=", "", grep("^PKG_LIBS=", readLines(makevars), value = TRUE))
  }
  list(status = if (is.null(status)) 0L else as.integer(status),
       lines = out, output = paste(out, collapse = "\n"), has_makevars = file.exists(makevars),
       pkg_libs = pkg_libs)
}

cw_same_dir <- function(a, b) {
  identical(normalizePath(a, mustWork = FALSE), normalizePath(b, mustWork = FALSE))
}

# --- the prefix's libraries ------------------------------------------------------

test_that("wheel mode names a prefix without lib/librmm.so", {
  cw_skip()
  wheel <- cw_fake_wheel_prefix(withr::local_tempdir("wheel-prefix-"), omit = "lib/librmm.so")

  res <- cw_run(cw_pkg(), wheel)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "lib/librmm.so", fixed = TRUE)
  expect_match(res$output, "fetch-wheels --build", fixed = TRUE)
  expect_false(res$has_makevars)
})

test_that("wheel mode links libcudf.so and librmm.so of the prefix by absolute path", {
  cw_skip()
  wheel <- cw_fake_wheel_prefix(withr::local_tempdir("wheel-prefix-"))

  res <- cw_run(cw_pkg(), wheel)

  expect_equal(res$status, 0L, info = res$output)
  expect_length(res$pkg_libs, 1L)
  words <- strsplit(res$pkg_libs, " ", fixed = TRUE)[[1]]
  for (lib in c("libcudf.so", "librmm.so")) {
    at <- which(basename(words) == lib)
    expect_length(at, 1L)
    expect_true(startsWith(words[at], "/"), info = res$pkg_libs)
    expect_true(cw_same_dir(dirname(words[at]), file.path(wheel, "lib")), info = res$pkg_libs)
    # ahead of -lcudf, so a libcudf found through -L elsewhere is never the one linked
    expect_lt(at, match("-lcudf", words), label = lib)
  }
})

# --- the template ----------------------------------------------------------------

test_that("a template placeholder wheel mode does not fill fails the run and leaves no Makevars", {
  cw_skip()
  wheel <- cw_fake_wheel_prefix(withr::local_tempdir("wheel-prefix-"))
  pkg <- cw_pkg(edit = function(lines) c(lines, "NEW_SETTING=@NEW_SETTING@"))

  res <- cw_run(pkg, wheel)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "@NEW_SETTING@", fixed = TRUE)
  expect_false(res$has_makevars)
})

test_that("a PKG_LIBS line wheel mode cannot rewrite fails the run and leaves no Makevars", {
  cw_skip()
  wheel <- cw_fake_wheel_prefix(withr::local_tempdir("wheel-prefix-"))
  # reformatted as `PKG_LIBS = ...`: the rewrite (^PKG_LIBS=) misses it
  pkg <- cw_pkg(edit = function(lines) sub("^PKG_LIBS=", "PKG_LIBS = ", lines))

  res <- cw_run(pkg, wheel)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "shared CUDA runtime (libcudart.so.13)", fixed = TRUE)
  expect_false(res$has_makevars)
})

# --- the prefix path's characters -------------------------------------------------

test_that("a prefix path with characters sed or make would misread is refused, naming them", {
  cw_skip()
  root <- withr::local_tempdir("wheel-chars-")
  cases <- list(
    list(name = "cw-prefix-a b", says = "space"),
    list(name = "cw-prefix-a&b", says = "&"),
    list(name = "cw-prefix-a|b", says = "|"),
    list(name = "cw-prefix-a#b", says = "#"),
    list(name = "cw-prefix-a$b", says = "$"),
    list(name = "cw-prefix-a\\b", says = "\\"),
    list(name = "cw-prefix-a\nb", says = "newline")
  )
  for (cs in cases) {
    wheel <- cw_fake_wheel_prefix(file.path(root, cs$name))
    expect_true(dir.exists(wheel), label = cs$name)

    res <- cw_run(cw_pkg(), wheel)

    expect_false(res$status == 0L, label = cs$name, info = res$output)
    expect_match(res$output, "cannot write into src/Makevars", fixed = TRUE, label = cs$name)
    # the characters found, named on the error line
    line <- grep("cannot write into src/Makevars: ", res$lines, fixed = TRUE, value = TRUE)
    found <- strsplit(sub(".*cannot write into src/Makevars: ", "", line[1]), " ", fixed = TRUE)[[1]]
    expect_true(cs$says %in% found, label = cs$name, info = line[1])
    # the path is named (printf %q quoting, so look for the part before the character)
    expect_match(res$output, "cw-prefix-a", fixed = TRUE, label = cs$name)
    expect_false(res$has_makevars, label = cs$name)
  }
})

test_that("a relative prefix whose absolute path has a space is refused too", {
  cw_skip()
  pkg <- cw_pkg(pkg = file.path(withr::local_tempdir("wheel-chars-"), "pkg dir"))
  cw_fake_wheel_prefix(file.path(pkg, "prefix"))

  res <- cw_run(pkg, "prefix")

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "cannot write into src/Makevars: space", fixed = TRUE)
  expect_match(res$output, "pkg\\ dir/prefix", fixed = TRUE)
  expect_false(res$has_makevars)
})

test_that("a prefix path of letters, digits and . _ + - @ ~ is accepted", {
  cw_skip()
  wheel <- cw_fake_wheel_prefix(file.path(withr::local_tempdir("wheel-chars-"),
                                          "cw_prefix-1.2+x@host~v"))

  res <- cw_run(cw_pkg(), wheel)

  expect_equal(res$status, 0L, info = res$output)
  expect_match(res$pkg_libs, "cw_prefix-1.2+x@host~v/lib/libcudf.so", fixed = TRUE)
})
