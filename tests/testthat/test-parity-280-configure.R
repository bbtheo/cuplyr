# #280: configure must not write into the RAPIDS prefix it builds against, and
# must print its error blocks on stderr.
#
# In a pip-style prefix (.../site-packages/libcudf) the libraries libcudf needs
# (librmm, libkvikio, rapids_logger) live in sibling package directories.
# configure leaves the prefix as it is and adds them to the binding's own link
# line, as a group after -lcudf, and to its runtime path. In a conda prefix they
# sit next to libcudf, whose $ORIGIN runtime path finds them, and the link line
# is the template's.
#
# Fake prefixes and the scratch run: cfg_*() in helper-cleanup-t6.R. The link test
# builds tiny stand-in shared libraries with the C compiler and checks with ldd
# how the loader resolves them.

# Every path under `dir` with its link target ("" for a plain file or directory).
p280c_tree <- function(dir) {
  f <- list.files(dir, recursive = TRUE, all.files = TRUE, include.dirs = TRUE, no.. = TRUE)
  sort(paste(f, Sys.readlink(file.path(dir, f)), sep = " -> "))
}

# Runs configure as cuplyr_install(source = TRUE, prefix = ) does, with a CUDA
# toolkit and Rcpp's headers under `root` (so it starts no R process).
p280c_configure <- function(prefix, root, cuda = cfg_cuda(file.path(root, "cuda")), ...) {
  cfg_touch(root, "rcpp/Rcpp.h")
  cfg_run(c(CONDA_PREFIX = prefix, CUDF_HOME = prefix, CUDA_HOME = cuda,
            RCPP_INCLUDE = file.path(root, "rcpp")), ...)
}

p280c_line <- function(lines, name) {
  hit <- grep(paste0("^", name, "="), lines, value = TRUE)
  expect_length(hit, 1L)
  hit
}

# A template with no ' -lcudf ' for configure to anchor the siblings on.
p280c_no_anchor <- function(lines) sub(" -lcudf ", " -lcudf\t", lines, fixed = TRUE)

# --- the prefix is left alone ---------------------------------------------------

test_that("configure against a pip-style prefix leaves the prefix and its siblings untouched", {
  cfg_skip()
  root <- withr::local_tempdir("p280c-")
  prefix <- cfg_pip_prefix(root)
  before <- p280c_tree(dirname(prefix))

  res <- p280c_configure(prefix, root)

  # configure ran to the end, past the step that used to link into the prefix
  expect_identical(res$status, 0L, info = res$output)
  expect_false(is.null(res$makevars), info = res$output)
  expect_identical(p280c_tree(dirname(prefix)), before)
  expect_identical(list.files(file.path(prefix, "lib64"), all.files = TRUE, no.. = TRUE), "libcudf.so")
})

test_that("configure keeps the sibling RAPIDS library directories on the binding's runtime path", {
  cfg_skip()
  root <- withr::local_tempdir("p280c-")
  prefix <- cfg_pip_prefix(root)

  res <- p280c_configure(prefix, root)

  expect_identical(res$status, 0L, info = res$output)
  dirs <- strsplit(res$vars[["RAPIDS_RPATHS"]], ":", fixed = TRUE)[[1]]
  for (pkg in c("libcudf", "librmm", "libkvikio", "rapids_logger")) {
    expect_true(file.path(dirname(prefix), pkg, "lib64") %in% dirs,
                label = paste(pkg, "lib64 on RAPIDS_RPATHS"))
  }
})

test_that("a library found in lib/ while lib64/ exists puts its own directory on the runtime path", {
  cfg_skip()
  root <- withr::local_tempdir("p280c-")
  prefix <- cfg_pip_prefix(root, librmm = "lib")
  site <- dirname(prefix)
  # librmm also has an (empty) lib64/, which the runtime-path loop prefers
  dir.create(file.path(site, "librmm", "lib64"))

  res <- p280c_configure(prefix, root)

  expect_identical(res$status, 0L, info = res$output)
  dirs <- strsplit(res$vars[["RAPIDS_RPATHS"]], ":", fixed = TRUE)[[1]]
  expect_true(file.path(site, "librmm", "lib") %in% dirs, info = res$output)
  expect_true(file.path(site, "libkvikio", "lib64") %in% dirs, info = res$output)
})

# --- the link line --------------------------------------------------------------

test_that("the template has no placeholder for the sibling libraries", {
  cfg_skip()
  # editing the template would leave the built library older than its sources
  template <- readLines(cfg_file("src", "Makevars.in"), warn = FALSE)
  expect_false(any(grepl("RAPIDS_DEP_LIBS", template, fixed = TRUE)))
  expect_match(p280c_line(template, "PKG_LIBS"), " -lcudf ", fixed = TRUE)
})

test_that("a conda-style prefix gets the template's PKG_LIBS, no link group", {
  cfg_skip()
  root <- withr::local_tempdir("p280c-")
  prefix <- cfg_conda_prefix(file.path(root, "env"))

  res <- p280c_configure(prefix, root)

  expect_identical(res$status, 0L, info = res$output)
  expect_identical(p280c_line(res$makevars, "PKG_LIBS"), p280c_line(res$template, "PKG_LIBS"))
  expect_false(any(grepl("push-state|no-as-needed", res$makevars)), info = res$output)
  expect_false(any(grepl("^Linking ", res$stdout)), info = res$output)
})

test_that("a pip-style prefix gets the three libraries as one group right after -lcudf", {
  cfg_skip()
  root <- withr::local_tempdir("p280c-")
  prefix <- cfg_pip_prefix(root)
  site <- dirname(prefix)

  res <- p280c_configure(prefix, root)

  expect_identical(res$status, 0L, info = res$output)
  group <- paste(c("-Wl,--push-state,--no-as-needed",
                   file.path(site, "librmm", "lib64", "librmm.so"),
                   file.path(site, "libkvikio", "lib64", "libkvikio.so"),
                   file.path(site, "rapids_logger", "lib64", "librapids_logger.so"),
                   "-Wl,--pop-state"), collapse = " ")
  expected <- sub(" -lcudf ", paste0(" -lcudf ", group, " "), p280c_line(res$template, "PKG_LIBS"),
                  fixed = TRUE)
  expect_identical(p280c_line(res$makevars, "PKG_LIBS"), expected)
  # the rest of the file is the template with the prefix filled in
  expect_identical(length(res$makevars), length(res$template))
  expect_false(any(grepl("@[A-Za-z_]+@", res$makevars)), info = res$output)
})

test_that("a conda-style prefix is not affected by a template that has no ' -lcudf ' to anchor on", {
  cfg_skip()
  root <- withr::local_tempdir("p280c-")
  prefix <- cfg_conda_prefix(file.path(root, "env"))

  res <- p280c_configure(prefix, root, edit = p280c_no_anchor, seed = "PKG_LIBS=stale")

  expect_identical(res$status, 0L, info = res$output)
})

test_that("a template with no ' -lcudf ' fails on stderr, and leaves no Makevars, when libraries must be added", {
  cfg_skip()
  root <- withr::local_tempdir("p280c-")
  prefix <- cfg_pip_prefix(root)

  # a Makevars left by an earlier configure run must be removed, not reused
  res <- p280c_configure(prefix, root, edit = p280c_no_anchor, seed = "PKG_LIBS=stale")

  expect_false(res$status == 0L, info = res$output)
  expect_true(any(grepl("^ERROR: .*-lcudf", res$stderr)), info = res$output)
  expect_false(any(grepl("ERROR", res$stdout, fixed = TRUE)), info = res$output)
  expect_null(res$makevars)
})

# --- the binding finds the sibling libraries itself ------------------------------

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

# The PKG_LIBS of the generated Makevars (its lines), as make expands it.
p280c_pkg_libs <- function(makevars) {
  mk <- withr::local_tempfile(lines = c(
    makevars, "$(info P280LIBS=$(PKG_LIBS))", "p280-print: ; @:"
  ))
  out <- suppressWarnings(system2(
    "env", shQuote(c("-u", "MAKEFLAGS", "-u", "MFLAGS", "make", "-s", "-f", mk, "p280-print")),
    stdout = TRUE, stderr = TRUE
  ))
  line <- grep("^P280LIBS=", out, value = TRUE)
  expect_length(line, 1L)
  strsplit(trimws(sub("^P280LIBS=", "", line[1])), "\\s+")[[1]]
}

test_that("a binding linked with configure's flags loads the pip-style RAPIDS libraries from their own directories", {
  cfg_skip()
  skip_on_os("mac")
  for (tool in c("cc", "make", "ldd")) skip_if(Sys.which(tool) == "", paste(tool, "not available"))
  root <- withr::local_tempdir("p280c-")
  prefix <- cfg_pip_prefix(root)
  site <- dirname(prefix)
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
  cuda <- cfg_cuda(file.path(root, "cuda"))
  p280c_shlib(file.path(cuda, "lib64", "libcudart.so"), "int p280_cudart(void) { return 0; }")
  p280c_shlib(file.path(cuda, "lib64", "stubs", "libcuda.so"), "int p280_cuda(void) { return 0; }",
              soname = "libcuda.so.1")
  before <- p280c_tree(site)

  res <- p280c_configure(prefix, root, cuda)
  expect_identical(res$status, 0L, info = res$output)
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

# --- errors on stderr -----------------------------------------------------------

# Expects configure, run with `env`, to fail with the error `error` (start of the
# ERROR line) and the hint `hint` from the same block on stderr, and nothing of
# either on stdout.
p280c_expect_stderr_error <- function(env, error, hint) {
  res <- cfg_run(env, stubs = FALSE)
  info <- res$output
  expect_false(res$status == 0L, info = info)
  expect_true(any(startsWith(res$stderr, paste("ERROR:", error))), label = paste("stderr has", error), info = info)
  expect_true(any(grepl(hint, res$stderr, fixed = TRUE)), label = paste("stderr has", hint), info = info)
  expect_false(any(grepl("ERROR", res$stdout, fixed = TRUE)), label = "stdout has no ERROR line", info = info)
  expect_false(any(grepl(hint, res$stdout, fixed = TRUE)), label = paste("stdout has", hint), info = info)
}

test_that("configure's toolkit errors go to stderr", {
  cfg_skip()
  root <- withr::local_tempdir("p280c-")
  cfg_touch(root, "rcpp/Rcpp.h")
  env <- function(name, ...) {
    c(CUDA_HOME = cfg_cuda(file.path(root, name), ...), RCPP_INCLUDE = file.path(root, "rcpp"))
  }

  p280c_expect_stderr_error(env("empty", header = FALSE, nvcc = NULL, cudart = FALSE, stub = FALSE),
                            "CUDA toolkit not found", "export CUDA_HOME=/path/to/cuda")
  p280c_expect_stderr_error(env("no-nvcc", nvcc = NULL), "nvcc not found", "Install a full toolkit")
  p280c_expect_stderr_error(env("odd", nvcc = "nvcc: some other output"),
                            "Could not parse CUDA version", "Expected a 'release X.Y' entry")
  p280c_expect_stderr_error(env("old", nvcc = "Cuda compilation tools, release 11.8, V11.8.89"),
                            "CUDA 11.8 found", "with RAPIDS libcudf")
})

test_that("configure's driver, runtime and libcudf errors go to stderr", {
  cfg_skip()
  root <- withr::local_tempdir("p280c-")
  cfg_touch(root, "rcpp/Rcpp.h")
  env <- function(name, ...) {
    c(CUDA_HOME = cfg_cuda(file.path(root, name), ...), CUPLYR_FORCE_CUDA_STUBS = "1",
      RCPP_INCLUDE = file.path(root, "rcpp"))
  }

  p280c_expect_stderr_error(env("no-stub", stub = FALSE),
                            "CUPLYR_FORCE_CUDA_STUBS is set, but no CUDA stub", "Unset CUPLYR_FORCE_CUDA_STUBS")
  p280c_expect_stderr_error(env("no-cudart", cudart = FALSE),
                            "libcudart.so not found", "Reinstall the CUDA toolkit")

  # configure also looks in a few system paths for libcudf
  defaults <- file.path(c("/usr/local", "/opt/rapids", "/opt/conda", "/usr"), "include", "cudf", "types.hpp")
  skip_if(any(file.exists(defaults)), "a system libcudf is installed")
  p280c_expect_stderr_error(env("cuda"), "libcudf not found", "export CUDF_HOME=/path/to/cudf")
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
  cfg_skip()
  lines <- readLines(cfg_file("configure"), warn = FALSE)
  bad <- p280c_stdout_error_lines(lines)
  expect_identical(sprintf("configure:%d: %s", bad, trimws(lines[bad])), character())
})
