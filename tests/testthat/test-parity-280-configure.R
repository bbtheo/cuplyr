# #280: the binding's configure must not write into the RAPIDS prefix it builds
# against, and must print its error blocks on stderr.
#
# cuplyr_install(source = TRUE, prefix = ...) runs configure with CUDF_HOME and
# CONDA_PREFIX set to the prefix. For a pip-style prefix
# (.../site-packages/libcudf) the RAPIDS libraries libcudf needs (librmm,
# libkvikio, rapids_logger) live in sibling package directories. configure used
# to link them into the prefix's own lib64/ so libcudf's $ORIGIN runpath found
# them; now the binding finds them through its own link line and runtime path,
# and the prefix is left as it was.
#
# Everything runs in scratch directories: configure is copied with its
# Makevars.in and run against fake prefixes and a fake CUDA toolkit. The link
# test builds tiny stand-in shared libraries with the C compiler (no CUDA, no
# RAPIDS) and checks with ldd how the loader resolves them. No GPU.

p280c_skip <- function() {
  skip_on_os("windows")
  skip_if_no_source_tree()
  skip_if_not(file.exists(file.path(cuplyr_source_root(), "inst", "binding", "configure")), "configure not available")
  skip_if(Sys.which("bash") == "", "bash not available")
}

p280c_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

p280c_nvcc <- function(path, text = "Cuda compilation tools, release 13.4, V13.4.0") {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  writeLines(c("#!/bin/sh", sprintf("echo '%s'", text)), path)
  Sys.chmod(path, "0755")
}

# A CUDA toolkit under `root`: the parts configure looks for, each optional.
p280c_cuda <- function(root, header = TRUE, nvcc = "Cuda compilation tools, release 13.4, V13.4.0",
                       cudart = TRUE, stub = TRUE) {
  dir.create(root, recursive = TRUE, showWarnings = FALSE)
  if (header) p280c_touch(file.path(root, "include", "cuda.h"))
  if (!is.null(nvcc)) p280c_nvcc(file.path(root, "bin", "nvcc"), nvcc)
  if (cudart) p280c_touch(file.path(root, "lib64", "libcudart.so"))
  if (stub) p280c_touch(file.path(root, "lib64", "stubs", "libcuda.so"))
  root
}

# A pip-style RAPIDS: site-packages/{libcudf,librmm,libkvikio,rapids_logger}.
# Returns the site-packages directory; the prefix is <site>/libcudf.
p280c_pip_site <- function(root) {
  site <- file.path(root, "lib", "python3.12", "site-packages")
  p280c_touch(file.path(site, "libcudf", "include", "cudf", "types.hpp"))
  writeLines(c("#pragma once", "#define CUDF_VERSION_MAJOR 26", "#define CUDF_VERSION_MINOR 10",
               "#define CUDF_VERSION_PATCH 2"),
             file.path(site, "libcudf", "include", "cudf", "version_config.hpp"))
  p280c_touch(file.path(site, "libcudf", "lib64", "libcudf.so"))
  p280c_touch(file.path(site, "librmm", "include", "rmm", "rmm.hpp"))
  p280c_touch(file.path(site, "librmm", "lib64", "librmm.so"))
  p280c_touch(file.path(site, "libkvikio", "lib64", "libkvikio.so"))
  p280c_touch(file.path(site, "rapids_logger", "lib64", "librapids_logger.so"))
  site
}

# Rcpp's headers as configure checks for them, so it starts no R process.
p280c_rcpp <- function(root) {
  p280c_touch(file.path(root, "rcpp", "Rcpp.h"))
  file.path(root, "rcpp")
}

# Every path under `dir` with its link target ("" for a plain file or directory).
p280c_tree <- function(dir) {
  f <- list.files(dir, recursive = TRUE, all.files = TRUE, include.dirs = TRUE, no.. = TRUE)
  sort(paste(f, Sys.readlink(file.path(dir, f)), sep = " -> "))
}

# Runs configure from a scratch copy of inst/binding with the environment
# `env` (NAME=value strings; every variable configure reads is unset first).
# Returns the status, stdout and stderr (separately) and the generated Makevars.
p280c_configure <- function(env) {
  pkg <- withr::local_tempdir("p280c-pkg-", .local_envir = parent.frame())
  dir.create(file.path(pkg, "src"))
  bdir <- file.path(cuplyr_source_root(), "inst", "binding")
  file.copy(file.path(bdir, "configure"), pkg)
  file.copy(file.path(bdir, "src", "Makevars.in"), file.path(pkg, "src"))
  out <- withr::local_tempfile(fileext = ".out", .local_envir = parent.frame())
  err <- withr::local_tempfile(fileext = ".err", .local_envir = parent.frame())
  unset <- c("CUPLYR_WHEEL_PREFIX", "CUDF_HOME", "CUDA_HOME", "CONDA_PREFIX", "CUPLYR_FORCE_CUDA_STUBS",
             "CUPLYR_ALLOW_CUDA_STUBS", "CUPLYR_WERROR_DEPRECATED", "RCPP_INCLUDE", "CUPLYR_CUDA_MIN_VERSION")
  args <- c(as.vector(rbind("-u", unset)), env, "bash", "configure")
  status <- withr::with_dir(pkg, suppressWarnings(
    system2("env", shQuote(args), stdout = out, stderr = err)
  ))
  read <- function(f) if (file.exists(f)) readLines(f, warn = FALSE) else character()
  mv <- file.path(pkg, "src", "Makevars")
  list(
    status = as.integer(status),
    stdout = read(out),
    stderr = read(err),
    makevars = if (file.exists(mv)) mv else NA_character_,
    dir = pkg
  )
}

p280c_info <- function(res) {
  paste(c("--- stdout", res$stdout, "--- stderr", res$stderr), collapse = "\n")
}

# The environment cuplyr_install(source = TRUE, prefix = <site>/libcudf) gives
# configure, with the fake toolkit and Rcpp.
p280c_source_build_env <- function(site, cuda, rcpp) {
  prefix <- file.path(site, "libcudf")
  c(paste0("CONDA_PREFIX=", prefix), paste0("CUDF_HOME=", prefix), paste0("CUDA_HOME=", cuda),
    "CUPLYR_ALLOW_CUDA_STUBS=1", paste0("RCPP_INCLUDE=", rcpp))
}

# --- the prefix is left alone ------------------------------------------------------------

test_that("configure against a pip-style prefix leaves the prefix and its siblings untouched", {
  p280c_skip()
  root <- withr::local_tempdir("p280c-")
  site <- p280c_pip_site(root)
  cuda <- p280c_cuda(file.path(root, "cuda"))
  before <- p280c_tree(site)

  res <- p280c_configure(p280c_source_build_env(site, cuda, p280c_rcpp(root)))

  # configure ran to the end, past the step that used to link into the prefix
  expect_identical(res$status, 0L, info = p280c_info(res))
  expect_false(is.na(res$makevars), info = p280c_info(res))
  expect_identical(p280c_tree(site), before)
  expect_identical(list.files(file.path(site, "libcudf", "lib64"), all.files = TRUE, no.. = TRUE), "libcudf.so")
})

test_that("configure keeps the sibling RAPIDS library directories on the binding's runtime path", {
  p280c_skip()
  root <- withr::local_tempdir("p280c-")
  site <- p280c_pip_site(root)
  cuda <- p280c_cuda(file.path(root, "cuda"))
  res <- p280c_configure(p280c_source_build_env(site, cuda, p280c_rcpp(root)))
  expect_identical(res$status, 0L, info = p280c_info(res))
  skip_if(is.na(res$makevars))
  mv <- readLines(res$makevars, warn = FALSE)
  rpaths <- sub("^RAPIDS_RPATHS=", "", grep("^RAPIDS_RPATHS=", mv, value = TRUE))
  expect_length(rpaths, 1L)
  dirs <- strsplit(rpaths, ":", fixed = TRUE)[[1]]
  for (pkg in c("libcudf", "librmm", "libkvikio", "rapids_logger")) {
    expect_true(file.path(site, pkg, "lib64") %in% dirs, label = paste(pkg, "lib64 on RAPIDS_RPATHS"))
  }
})

# --- the binding finds the sibling libraries itself ------------------------------------------

p280c_skip_no_toolchain <- function() {
  skip_on_os("mac")
  for (tool in c("cc", "make", "ldd")) skip_if(Sys.which(tool) == "", paste(tool, "not available"))
}

# Builds a shared library `path` from C `code` with soname `soname`; `libs`
# are extra linker arguments. Fails the test when the compiler fails.
p280c_shlib <- function(path, code, soname = basename(path), libs = character()) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  src <- tempfile("p280c-", fileext = ".c")
  on.exit(unlink(src))
  writeLines(code, src)
  out <- suppressWarnings(system2(
    "cc", shQuote(c("-shared", "-fPIC", "-o", path, src, paste0("-Wl,-soname,", soname), libs)),
    stdout = TRUE, stderr = TRUE
  ))
  expect_null(attr(out, "status"), label = paste("building", basename(path), paste(out, collapse = "\n")))
  path
}

# The PKG_LIBS of a generated Makevars, with its make variables expanded.
p280c_pkg_libs <- function(makevars) {
  mk <- tempfile("p280c-", fileext = ".mk")
  on.exit(unlink(mk))
  writeLines(c("$(info P280LIBS=$(PKG_LIBS))", "p280-print: ; @:"), mk)
  out <- suppressWarnings(system2(
    "env", shQuote(c("-u", "MAKEFLAGS", "-u", "MFLAGS", "make", "-s", "-f", makevars, "-f", mk, "p280-print")),
    stdout = TRUE, stderr = TRUE
  ))
  line <- grep("^P280LIBS=", out, value = TRUE)
  expect_length(line, 1L)
  strsplit(trimws(sub("^P280LIBS=", "", line[1])), "\\s+")[[1]]
}

test_that("a binding linked with configure's flags loads the pip-style RAPIDS libraries from their own directories", {
  p280c_skip()
  p280c_skip_no_toolchain()
  root <- withr::local_tempdir("p280c-")
  site <- file.path(root, "lib", "python3.12", "site-packages")
  lib <- function(pkg, name) file.path(site, pkg, "lib64", name)

  # Stand-ins with the wheels' dependency chain: libcudf -> librmm, libkvikio;
  # librmm -> librapids_logger. Each finds its dependencies only through
  # $ORIGIN, as libcudf does in the wheels, so libcudf alone cannot load
  # librmm, and librmm alone cannot load librapids_logger.
  p280c_shlib(lib("rapids_logger", "librapids_logger.so"), "int p280_logger(void) { return 1; }")
  p280c_shlib(lib("libkvikio", "libkvikio.so"), "int p280_kvikio(void) { return 3; }")
  p280c_shlib(lib("librmm", "librmm.so"),
              c("int p280_logger(void);", "int p280_rmm(void) { return p280_logger() + 1; }"),
              libs = c(paste0("-L", dirname(lib("rapids_logger", "x"))), "-lrapids_logger", "-Wl,-rpath,$ORIGIN"))
  p280c_shlib(lib("libcudf", "libcudf.so"),
              c("int p280_rmm(void);", "int p280_kvikio(void);",
                "int p280_cudf(void) { return p280_rmm() + p280_kvikio(); }"),
              libs = c(paste0("-L", dirname(lib("librmm", "x"))), "-lrmm",
                       paste0("-L", dirname(lib("libkvikio", "x"))), "-lkvikio",
                       paste0("-Wl,-rpath-link,", dirname(lib("rapids_logger", "x"))), "-Wl,-rpath,$ORIGIN"))
  p280c_touch(file.path(site, "libcudf", "include", "cudf", "types.hpp"))
  writeLines(c("#pragma once", "#define CUDF_VERSION_MAJOR 26", "#define CUDF_VERSION_MINOR 10",
               "#define CUDF_VERSION_PATCH 2"),
             file.path(site, "libcudf", "include", "cudf", "version_config.hpp"))
  p280c_touch(file.path(site, "librmm", "include", "rmm", "rmm.hpp"))
  cuda <- p280c_cuda(file.path(root, "cuda"), cudart = FALSE, stub = FALSE)
  p280c_shlib(file.path(cuda, "lib64", "libcudart.so"), "int p280_cudart(void) { return 0; }")
  p280c_shlib(file.path(cuda, "lib64", "stubs", "libcuda.so"), "int p280_cuda(void) { return 0; }",
              soname = "libcuda.so.1")
  before <- p280c_tree(site)

  res <- p280c_configure(p280c_source_build_env(site, cuda, p280c_rcpp(root)))
  expect_identical(res$status, 0L, info = p280c_info(res))
  skip_if(is.na(res$makevars))
  expect_identical(p280c_tree(site), before)

  # Link a stand-in binding that calls into libcudf, the way the build does:
  # PKG_LIBS from the generated Makevars, after --as-needed as some toolchains
  # (Ubuntu's gcc, R builds on Arch) add by default.
  probe_c <- file.path(root, "probe.c")
  writeLines(c("int p280_cudf(void);", "int p280_probe(void) { return p280_cudf(); }"), probe_c)
  probe <- file.path(root, "probe.so")
  libs <- p280c_pkg_libs(res$makevars)
  out <- suppressWarnings(system2(
    "cc", shQuote(c("-shared", "-fPIC", "-o", probe, probe_c, "-Wl,--as-needed", libs)),
    stdout = TRUE, stderr = TRUE
  ))
  expect_null(attr(out, "status"), label = paste(c("linking the probe", libs, out), collapse = "\n"))
  skip_if(!file.exists(probe))

  ldd <- suppressWarnings(system2("env", shQuote(c("-u", "LD_LIBRARY_PATH", "ldd", probe)),
                                  stdout = TRUE, stderr = TRUE))
  info <- paste(ldd, collapse = "\n")
  for (x in list(c("libcudf", "libcudf.so"), c("librmm", "librmm.so"), c("libkvikio", "libkvikio.so"),
                 c("rapids_logger", "librapids_logger.so"))) {
    hit <- grep(paste0("^\\s*", gsub(".", "\\.", x[[2]], fixed = TRUE), " => "), ldd, value = TRUE)
    expect_length(hit, 1L)
    expect_false(any(grepl("not found", hit, fixed = TRUE)), label = paste(x[[2]], "resolved"), info = info)
    expect_true(any(grepl(paste0(" => ", lib(x[[1]], x[[2]]), " "), hit, fixed = TRUE)),
                label = paste(x[[2]], "loaded from", file.path(x[[1]], "lib64")), info = info)
  }
})

# --- errors on stderr ---------------------------------------------------------------------------

# Expects configure to fail with the error `error` (start of the ERROR line)
# and the hint `hint` from the same block on stderr, and nothing of either on
# stdout.
p280c_expect_stderr_error <- function(res, error, hint) {
  info <- p280c_info(res)
  expect_false(res$status == 0L, info = info)
  expect_true(any(startsWith(res$stderr, paste("ERROR:", error))), label = paste("stderr has", error), info = info)
  expect_true(any(grepl(hint, res$stderr, fixed = TRUE)), label = paste("stderr has", hint), info = info)
  expect_false(any(grepl("ERROR", res$stdout, fixed = TRUE)), label = "stdout has no ERROR line", info = info)
  expect_false(any(grepl(hint, res$stdout, fixed = TRUE)), label = paste("stdout has", hint), info = info)
}

test_that("configure's toolkit errors go to stderr", {
  p280c_skip()
  root <- withr::local_tempdir("p280c-")
  rcpp <- paste0("RCPP_INCLUDE=", p280c_rcpp(root))
  home <- function(dir) paste0("CUDA_HOME=", dir)

  empty <- file.path(root, "empty")
  dir.create(empty)
  p280c_expect_stderr_error(p280c_configure(c(home(empty), rcpp)),
                            "CUDA toolkit not found", "export CUDA_HOME=/path/to/cuda")

  no_nvcc <- p280c_cuda(file.path(root, "no-nvcc"), nvcc = NULL)
  p280c_expect_stderr_error(p280c_configure(c(home(no_nvcc), rcpp)),
                            "nvcc not found", "Install a full toolkit")

  odd <- p280c_cuda(file.path(root, "odd"), nvcc = "nvcc: some other output")
  p280c_expect_stderr_error(p280c_configure(c(home(odd), rcpp)),
                            "Could not parse CUDA version", "Expected a 'release X.Y' entry")

  old <- p280c_cuda(file.path(root, "old"), nvcc = "Cuda compilation tools, release 11.8, V11.8.89")
  p280c_expect_stderr_error(p280c_configure(c(home(old), rcpp)),
                            "CUDA 11.8 found", "with RAPIDS libcudf")
})

test_that("configure's driver, runtime and libcudf errors go to stderr", {
  p280c_skip()
  root <- withr::local_tempdir("p280c-")
  rcpp <- paste0("RCPP_INCLUDE=", p280c_rcpp(root))
  home <- function(dir) paste0("CUDA_HOME=", dir)
  force <- "CUPLYR_FORCE_CUDA_STUBS=1"

  no_stub <- p280c_cuda(file.path(root, "no-stub"), stub = FALSE)
  p280c_expect_stderr_error(p280c_configure(c(home(no_stub), force, rcpp)),
                            "CUPLYR_FORCE_CUDA_STUBS is set, but no CUDA stub", "Unset CUPLYR_FORCE_CUDA_STUBS")

  no_cudart <- p280c_cuda(file.path(root, "no-cudart"), cudart = FALSE)
  p280c_expect_stderr_error(p280c_configure(c(home(no_cudart), force, rcpp)),
                            "libcudart.so not found", "Reinstall the CUDA toolkit")

  # configure also looks in a few system paths for libcudf
  defaults <- file.path(c("/usr/local", "/opt/rapids", "/opt/conda", "/usr"), "include", "cudf", "types.hpp")
  skip_if(any(file.exists(defaults)), "a system libcudf is installed")
  cuda <- p280c_cuda(file.path(root, "cuda"))
  p280c_expect_stderr_error(p280c_configure(c(home(cuda), force, rcpp)),
                            "libcudf not found", "export CUDF_HOME=/path/to/cudf")
})

# Line numbers of `echo` lines of an error block that print on stdout. An error
# block starts at an `echo "ERROR...` line and runs to the next `exit` or to
# the end of the `{ ... }` group it is in. A line prints on stderr when it
# carries `>&2` itself or sits in a `{ ... } >&2` group.
p280c_stdout_error_lines <- function(lines) {
  n <- length(lines)
  on_stderr <- logical(n)
  stack <- integer()
  for (i in seq_len(n)) {
    l <- lines[[i]]
    if (grepl("^\\s*#", l)) next
    if (grepl("^\\s*\\}", l)) {
      if (length(stack) > 0L) {
        top <- stack[[length(stack)]]
        stack <- stack[-length(stack)]
        if (grepl(">&2", l, fixed = TRUE)) on_stderr[top:i] <- TRUE
      }
    } else if (grepl("\\{\\s*$", l)) {
      stack <- c(stack, i)
    }
  }
  bad <- integer()
  for (i in grep("^\\s*echo\\s+[\"']?ERROR", lines)) {
    ends <- grep("^\\s*(exit\\b|\\})", lines)
    ends <- ends[ends > i]
    j <- if (length(ends) > 0L) ends[[1]] - 1L else n
    for (k in i:j) {
      if (grepl("^\\s*echo\\b", lines[[k]]) && !grepl(">&2", lines[[k]], fixed = TRUE) && !on_stderr[[k]]) {
        bad <- c(bad, k)
      }
    }
  }
  unique(bad)
}

test_that("the error-block scan finds blocks printed on stdout", {
  lines <- c(
    "good() {",                      # 1
    "    {",                         # 2
    "        echo \"ERROR: one\"",   # 3
    "        echo \"hint one\"",     # 4
    "    } >&2",                     # 5
    "    exit 1",                    # 6
    "}",                             # 7
    "echo \"ERROR: two\" >&2",       # 8
    "echo \"ERROR: three\"",         # 9
    "echo \"hint three\"",           # 10
    "exit 1",                        # 11
    "{",                             # 12
    "  echo \"ERROR: four\"",        # 13
    "  echo \"hint four\"",          # 14
    "}",                             # 15
    "exit 1"                         # 16
  )
  expect_identical(p280c_stdout_error_lines(lines), c(9L, 10L, 13L, 14L))
})

test_that("every error block in configure prints on stderr", {
  p280c_skip()
  lines <- readLines(file.path(cuplyr_source_root(), "inst", "binding", "configure"), warn = FALSE)
  bad <- p280c_stdout_error_lines(lines)
  expect_identical(sprintf("configure:%d: %s", bad, trimws(lines[bad])), character())
})
