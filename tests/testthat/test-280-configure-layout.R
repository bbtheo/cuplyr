# #280: what configure puts on the binding's link line for each RAPIDS layout.
#
# In a conda prefix librmm, libkvikio and librapids_logger sit next to libcudf,
# whose $ORIGIN runtime path finds them, so the link line is the template's,
# unchanged. In a pip-style prefix they live in sibling package directories and
# configure adds them to the link line, as a group after -lcudf, by a sed on the
# generated file. The template (src/Makevars.in) carries no placeholder for it:
# editing the template would leave the built library older than its sources.
#
# Fake prefixes and a fake CUDA toolkit in scratch directories; configure runs
# from a scratch copy. No GPU, nothing built, nothing installed.

p280l_skip <- function() {
  skip_on_os("windows")
  skip_if_no_source_tree()
  skip_if_not(file.exists(file.path(cuplyr_source_root(), "inst", "binding", "configure")), "configure not available")
  skip_if(Sys.which("bash") == "", "bash not available")
}

p280l_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

# libcudf's headers under `prefix`, and Rcpp.h and a CUDA toolkit under `root`.
p280l_headers <- function(prefix) {
  p280l_touch(file.path(prefix, "include", "cudf", "types.hpp"))
  writeLines(c("#pragma once", "#define CUDF_VERSION_MAJOR 26", "#define CUDF_VERSION_MINOR 10",
               "#define CUDF_VERSION_PATCH 2"),
             file.path(prefix, "include", "cudf", "version_config.hpp"))
  p280l_touch(file.path(prefix, "include", "rmm", "rmm.hpp"))
}

p280l_toolchain <- function(root) {
  cuda <- file.path(root, "cuda")
  p280l_touch(file.path(cuda, "include", "cuda.h"))
  nvcc <- file.path(cuda, "bin", "nvcc")
  dir.create(dirname(nvcc), recursive = TRUE, showWarnings = FALSE)
  writeLines(c("#!/bin/sh", "echo 'Cuda compilation tools, release 13.4, V13.4.0'"), nvcc)
  Sys.chmod(nvcc, "0755")
  p280l_touch(file.path(cuda, "lib64", "libcudart.so"))
  p280l_touch(file.path(cuda, "lib64", "stubs", "libcuda.so"))
  p280l_touch(file.path(root, "rcpp", "Rcpp.h"))
  list(cuda = cuda, rcpp = file.path(root, "rcpp"))
}

# A conda prefix: the four libraries in <root>/env/lib.
p280l_conda_prefix <- function(root) {
  prefix <- file.path(root, "env")
  p280l_headers(prefix)
  for (l in c("libcudf.so", "librmm.so", "libkvikio.so", "librapids_logger.so")) {
    p280l_touch(file.path(prefix, "lib", l))
  }
  prefix
}

# A pip-style prefix, <site>/libcudf. `libdirs` names, per sibling package, the
# directory its library is in.
p280l_pip_prefix <- function(root, libdirs = c(librmm = "lib64", libkvikio = "lib64", rapids_logger = "lib64")) {
  site <- file.path(root, "site-packages")
  prefix <- file.path(site, "libcudf")
  p280l_headers(prefix)
  p280l_touch(file.path(prefix, "lib64", "libcudf.so"))
  files <- c(librmm = "librmm.so", libkvikio = "libkvikio.so", rapids_logger = "librapids_logger.so")
  for (pkg in names(files)) p280l_touch(file.path(site, pkg, libdirs[[pkg]], files[[pkg]]))
  prefix
}

# Runs configure on a scratch copy of the binding's configure and template
# (`edit` changes the template's lines) against `prefix`. Returns the status,
# the standard error, and the generated Makevars' lines (NULL when none).
p280l_configure <- function(prefix, tools, edit = identity, seed = NULL) {
  pkg <- withr::local_tempdir("p280l-pkg-", .local_envir = parent.frame())
  dir.create(file.path(pkg, "src"))
  bdir <- file.path(cuplyr_source_root(), "inst", "binding")
  file.copy(file.path(bdir, "configure"), pkg)
  template <- readLines(file.path(bdir, "src", "Makevars.in"), warn = FALSE)
  writeLines(edit(template), file.path(pkg, "src", "Makevars.in"))
  if (!is.null(seed)) writeLines(seed, file.path(pkg, "src", "Makevars"))
  out <- withr::local_tempfile(fileext = ".out", .local_envir = parent.frame())
  err <- withr::local_tempfile(fileext = ".err", .local_envir = parent.frame())
  unset <- c("CUPLYR_WHEEL_PREFIX", "CUDF_HOME", "CUDA_HOME", "CONDA_PREFIX", "CUPLYR_FORCE_CUDA_STUBS",
             "CUPLYR_ALLOW_CUDA_STUBS", "CUPLYR_WERROR_DEPRECATED", "RCPP_INCLUDE", "CUPLYR_CUDA_MIN_VERSION")
  env <- c(paste0("CONDA_PREFIX=", prefix), paste0("CUDF_HOME=", prefix), paste0("CUDA_HOME=", tools$cuda),
           "CUPLYR_ALLOW_CUDA_STUBS=1", paste0("RCPP_INCLUDE=", tools$rcpp))
  args <- c(as.vector(rbind("-u", unset)), env, "bash", "configure")
  status <- withr::with_dir(pkg, suppressWarnings(system2("env", shQuote(args), stdout = out, stderr = err)))
  read <- function(f) if (file.exists(f)) readLines(f, warn = FALSE) else character()
  mv <- file.path(pkg, "src", "Makevars")
  list(
    status = as.integer(status),
    stdout = read(out),
    stderr = read(err),
    makevars = if (file.exists(mv)) readLines(mv, warn = FALSE) else NULL,
    template = template
  )
}

p280l_info <- function(res) {
  paste(c("--- stdout", res$stdout, "--- stderr", res$stderr), collapse = "\n")
}

p280l_line <- function(lines, name) {
  hit <- grep(paste0("^", name, "="), lines, value = TRUE)
  expect_length(hit, 1L)
  hit
}

test_that("the template has no placeholder for the sibling libraries", {
  p280l_skip()
  template <- readLines(file.path(cuplyr_source_root(), "inst", "binding", "src", "Makevars.in"), warn = FALSE)
  expect_false(any(grepl("RAPIDS_DEP_LIBS", template, fixed = TRUE)))
  expect_true(grepl(" -lcudf ", p280l_line(template, "PKG_LIBS"), fixed = TRUE))
})

test_that("a conda-style prefix gets the template's PKG_LIBS, no link group", {
  p280l_skip()
  root <- withr::local_tempdir("p280l-")
  prefix <- p280l_conda_prefix(root)

  res <- p280l_configure(prefix, p280l_toolchain(root))

  expect_identical(res$status, 0L, info = p280l_info(res))
  skip_if(is.null(res$makevars))
  expect_identical(p280l_line(res$makevars, "PKG_LIBS"), p280l_line(res$template, "PKG_LIBS"))
  expect_false(any(grepl("push-state|no-as-needed", res$makevars)), info = p280l_info(res))
  expect_false(any(grepl("^Linking ", res$stdout)), info = p280l_info(res))
})

test_that("a conda-style prefix is not affected by a template that has no ' -lcudf ' to anchor on", {
  p280l_skip()
  root <- withr::local_tempdir("p280l-")
  prefix <- p280l_conda_prefix(root)

  # nothing needs adding, so nothing needs the anchor (tab: not ' -lcudf ')
  # a Makevars left by an earlier configure run must be removed, not reused
  res <- p280l_configure(prefix, p280l_toolchain(root), edit = function(x) sub(" -lcudf ", " -lcudf\t", x, fixed = TRUE),
                         seed = "PKG_LIBS=stale")
  expect_identical(res$status, 0L, info = p280l_info(res))
})

test_that("a pip-style prefix gets the three libraries as one group right after -lcudf", {
  p280l_skip()
  root <- withr::local_tempdir("p280l-")
  prefix <- p280l_pip_prefix(root)
  site <- dirname(prefix)

  res <- p280l_configure(prefix, p280l_toolchain(root))

  expect_identical(res$status, 0L, info = p280l_info(res))
  skip_if(is.null(res$makevars))
  group <- paste(c("-Wl,--push-state,--no-as-needed",
                   file.path(site, "librmm", "lib64", "librmm.so"),
                   file.path(site, "libkvikio", "lib64", "libkvikio.so"),
                   file.path(site, "rapids_logger", "lib64", "librapids_logger.so"),
                   "-Wl,--pop-state"), collapse = " ")
  expected <- sub(" -lcudf ", paste0(" -lcudf ", group, " "), p280l_line(res$template, "PKG_LIBS"), fixed = TRUE)
  expect_identical(p280l_line(res$makevars, "PKG_LIBS"), expected)
  # the rest of the file is the template with the prefix filled in
  expect_identical(length(res$makevars), length(res$template))
  expect_false(any(grepl("@[A-Za-z_]+@", res$makevars)), info = p280l_info(res))
})

test_that("a library found in lib/ while lib64/ exists puts its own directory on the runtime path", {
  p280l_skip()
  root <- withr::local_tempdir("p280l-")
  prefix <- p280l_pip_prefix(root, c(librmm = "lib", libkvikio = "lib64", rapids_logger = "lib64"))
  site <- dirname(prefix)
  # librmm also has an (empty) lib64/, which the runtime-path loop prefers
  dir.create(file.path(site, "librmm", "lib64"), recursive = TRUE, showWarnings = FALSE)

  res <- p280l_configure(prefix, p280l_toolchain(root))

  expect_identical(res$status, 0L, info = p280l_info(res))
  skip_if(is.null(res$makevars))
  dirs <- strsplit(sub("^RAPIDS_RPATHS=", "", p280l_line(res$makevars, "RAPIDS_RPATHS")), ":", fixed = TRUE)[[1]]
  expect_true(file.path(site, "librmm", "lib") %in% dirs, info = p280l_info(res))
  expect_true(file.path(site, "libkvikio", "lib64") %in% dirs, info = p280l_info(res))
})

test_that("a template with no ' -lcudf ' fails on stderr, and leaves no Makevars, when libraries must be added", {
  p280l_skip()
  root <- withr::local_tempdir("p280l-")
  prefix <- p280l_pip_prefix(root)

  # a Makevars left by an earlier configure run must be removed, not reused
  res <- p280l_configure(prefix, p280l_toolchain(root), edit = function(x) sub(" -lcudf ", " -lcudf\t", x, fixed = TRUE),
                         seed = "PKG_LIBS=stale")

  expect_false(res$status == 0L, info = p280l_info(res))
  expect_true(any(grepl("^ERROR: .*-lcudf", res$stderr)), info = p280l_info(res))
  expect_false(any(grepl("ERROR", res$stdout, fixed = TRUE)), info = p280l_info(res))
  expect_null(res$makevars)
})
