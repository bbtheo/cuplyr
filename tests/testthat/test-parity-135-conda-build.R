# #135: how the conda package links CUDA, and what conda/build.sh feeds configure.
#
# - CUPLYR_FORCE_CUDA_STUBS=1 links libcuda against the toolkit's stub, even when
#   the build machine has a driver, and puts no driver or stub directory on the
#   library's RUNPATH. libcuda is linked --as-needed: cuplyr calls only the CUDA
#   runtime API, so the library loads on a machine without a driver, and at run
#   time libcudart finds the user's driver through the system loader. With no
#   stub, configure fails rather than fall back to the machine's driver.
# - Without the switch a driver found on the machine is linked and on RUNPATH.
# - conda/build.sh (run by rattler-build in the source directory, PREFIX = the
#   host environment) configures against PREFIX only, whatever the caller's shell
#   has; removes objects copied from a development checkout; forces the stub;
#   builds the binding and installs with $R; and stops when configure fails.
# - R, as build.sh starts it, reads none of the user's startup files and no
#   personal Makevars: rattler-build outside strict isolation passes HOME on, and
#   R CMD INSTALL runs configure again from an R process, which would pick up a
#   CUDA_HOME or CUDF_HOME set in ~/.Renviron.
#
# configure and build.sh run against fake prefixes (cfg_*() in
# helper-cleanup-t6.R): no GPU, no CUDA install.

p135b_skip <- function() {
  cfg_skip()
  skip_if_not(dir.exists(file.path(cuplyr_source_root(), "conda")), "conda/ not available")
}

# A conda host environment with RAPIDS and a CUDA 13 toolkit, what else configure
# takes from it (cuda-crt-dev's and r-rcpp's headers), and a fake R that records
# how it was called. `...`: see cfg_conda_prefix().
p135b_fake_prefix <- function(root, ...) {
  root <- normalizePath(root)
  cfg_conda_prefix(root, ...)
  cfg_touch(root, "targets/x86_64-linux/include/crt/host_config.h",
            "lib/R/library/Rcpp/include/Rcpp.h")
  # The fake R does what `R CMD INSTALL` does before compiling: R reads the
  # user's Renviron (R_ENVIRON_USER, else ~/.Renviron), then INSTALL runs
  # ./configure unless --no-configure is given. It records its arguments and
  # environment. `R CMD SHLIB -o <file>` (the binding build) makes <file>.
  cfg_script(file.path(root, "bin", "R"), c(
    "here=\"$(cd \"$(dirname \"$0\")/..\" && pwd)\"",
    "printf '%s\\n' \"$*\" >> \"$here/r-calls.txt\"",
    "env > \"$here/r-env.txt\"",
    "case \" $* \" in *\" CMD SHLIB \"*)",
    "  out=''; prev=''; for a in \"$@\"; do [ \"$prev\" = -o ] && out=\"$a\"; prev=\"$a\"; done",
    "  [ -z \"$out\" ] || : > \"$out\" ;;",
    "esac",
    "renv=\"${R_ENVIRON_USER:-$HOME/.Renviron}\"",
    "if [ -f \"$renv\" ]; then set -a; . \"$renv\"; set +a; fi",
    "case \" $* \" in",
    "  *\" --no-configure \"*) ;;",
    "  *) if [ -x ./configure ]; then ./configure > \"$here/r-configure.log\" 2>&1 || exit 1; fi ;;",
    "esac"
  ))
  root
}

# Puts a user's R startup files in the HOME `root`: an .Renviron pointing
# CUDA_HOME and CUDF_HOME elsewhere and a personal ~/.R/Makevars with its own
# LDFLAGS.
p135b_fill_home <- function(root, cuda_home, cudf_home) {
  writeLines(c(sprintf("CUDA_HOME=%s", cuda_home), sprintf("CUDF_HOME=%s", cudf_home)),
             file.path(root, ".Renviron"))
  dir.create(file.path(root, ".R"))
  writeLines("LDFLAGS = -L/usr/lib", file.path(root, ".R", "Makevars"))
  writeLines("Sys.setenv(CUDA_HOME = 'from-Rprofile')", file.path(root, ".Rprofile"))
}

# TRUE when the environment variable in `env_lines` (output of `env`) points
# R at no file: /dev/null, an empty file or a file that doesn't exist.
p135b_points_nowhere <- function(env_lines, name) {
  hit <- grep(sprintf("^%s=", name), env_lines, value = TRUE)
  if (length(hit) != 1L) return(FALSE)
  path <- sub("^[^=]*=", "", hit)
  nzchar(path) && (path == "/dev/null" || !file.exists(path) || file.size(path) == 0)
}

# A conda build of a scratch copy of the package: host and build environments, an
# empty HOME and the variables rattler-build sets (`vars`). `...` goes to
# p135b_fake_prefix() for the host environment. With `n_excluded` the package also
# has its .Rbuildignore and an inst/ holding a directory .Rbuildignore excludes
# (dplyr-conformance, with that many directories of long names) and one it keeps
# (docker).
p135b_build <- function(..., n_excluded = 0L, env = parent.frame()) {
  local_dir <- function(name) normalizePath(withr::local_tempdir(name, .local_envir = env))
  host <- p135b_fake_prefix(local_dir("host-env-"), ...)
  build <- local_dir("build-env-")
  dir.create(file.path(build, "bin"))

  pkg <- local_dir("cuplyr-conda-")
  root_file <- function(...) file.path(cuplyr_source_root(), ...)
  dir.create(file.path(pkg, "inst", "binding", "src"), recursive = TRUE)
  dir.create(file.path(pkg, "conda"))
  file.copy(cfg_file(c("configure", "Makefile")), file.path(pkg, "inst", "binding"))
  file.copy(cfg_file("src", "Makevars.in"), file.path(pkg, "inst", "binding", "src"))
  file.copy(root_file("DESCRIPTION"), pkg)
  file.copy(root_file("conda", "build.sh"), file.path(pkg, "conda"))
  if (n_excluded > 0L) {
    file.copy(root_file(".Rbuildignore"), pkg)
    # one directory per file: find opens each one as it walks, so a cleanup
    # that deletes while find is still listing would make it fail
    cfg_touch(file.path(pkg, "inst", "dplyr-conformance"),
              sprintf("tests-%s-%05d/test.R", strrep("x", 80), seq_len(n_excluded)))
    cfg_touch(pkg, "inst/docker/Dockerfile")
  }

  list(
    host = host,
    pkg = pkg,
    src = file.path(pkg, "inst", "binding", "src"),
    r_calls = file.path(host, "r-calls.txt"),
    vars = c(
      HOME = local_dir("home-"),
      PREFIX = host,
      BUILD_PREFIX = build,
      SRC_DIR = pkg,
      RECIPE_DIR = file.path(pkg, "conda"),
      PKG_NAME = "r-cuplyr",
      PKG_VERSION = read.dcf(file.path(pkg, "DESCRIPTION"), fields = "Version")[[1]],
      CONDA_BUILD = "1",
      R = file.path(host, "bin", "R"),
      PATH = paste(file.path(host, "bin"), file.path(build, "bin"), Sys.getenv("PATH"), sep = ":")
    )
  )
}

# Runs conda/build.sh of `b` with the variables `vars`, and none of the others a
# caller's shell may hold.
p135b_run <- function(b, vars = b$vars) {
  unset <- c("PREFIX", "SRC_DIR", "CONDA_PREFIX", "CUDA_HOME", "CUDF_HOME", "CUPLYR_WHEEL_PREFIX",
             "CUPLYR_ALLOW_CUDA_STUBS", "CUPLYR_FORCE_CUDA_STUBS",
             "R_ENVIRON_USER", "R_PROFILE_USER", "R_MAKEVARS_USER")
  args <- c(rbind("-u", unset), sprintf("%s=%s", names(vars), vars), "bash", "conda/build.sh")
  output <- withr::with_dir(b$pkg, suppressWarnings(
    system2("env", args, stdout = TRUE, stderr = TRUE)
  ))
  makevars <- file.path(b$src, "Makevars")
  text <- if (file.exists(makevars)) readLines(makevars, warn = FALSE)
  assigned <- grep("^[A-Za-z_]+=", text, value = TRUE)
  list(
    status = attr(output, "status") %||% 0L,
    output = paste(output, collapse = "\n"),
    vars = stats::setNames(sub("^[^=]*=", "", assigned), sub("=.*", "", assigned)),
    makevars = paste(text, collapse = "\n")
  )
}

# Is --as-needed in effect for -lcuda on this link line?
p135b_cuda_as_needed <- function(pkg_libs) {
  tokens <- strsplit(trimws(pkg_libs), "\\s+")[[1]]
  pos <- which(tokens == "-lcuda")
  if (length(pos) != 1L) return(NA)
  before <- unlist(strsplit(tokens[seq_len(pos - 1L)], ","))
  toggles <- grep("^--(no-)?as-needed$", before, value = TRUE)
  length(toggles) > 0L && toggles[[length(toggles)]] == "--as-needed"
}

# Has this machine a real libcuda.so.1 (not a stub)?
p135b_has_driver <- function() {
  out <- suppressWarnings(tryCatch(
    system2("sh", c("-c", shQuote("ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null")),
            stdout = TRUE, stderr = FALSE),
    error = function(e) character()
  ))
  hits <- sub("^.*=>\\s*", "", grep("libcuda\\.so\\.1\\b", out, value = TRUE))
  hits <- hits[file.exists(hits) & !grepl("/stubs/|/compat/|/targets/", hits)]
  any(file.size(hits) > 1e6)
}

# --- configure: CUPLYR_FORCE_CUDA_STUBS -----------------------------------------

p135b_configure <- function(prefix, force = NULL) {
  cfg_run(c(CONDA_PREFIX = prefix, CUPLYR_FORCE_CUDA_STUBS = force), stubs = FALSE)
}

test_that("CUPLYR_FORCE_CUDA_STUBS=1 links the environment's stub, even with a driver installed", {
  p135b_skip()
  prefix <- p135b_fake_prefix(withr::local_tempdir("host-env-"))

  res <- p135b_configure(prefix, force = "1")

  expect_identical(res$status, 0L, info = res$output)
  expect_identical(res$vars[["CUDA_DRIVER_LIB"]],
                   file.path(prefix, "targets", "x86_64-linux", "lib", "stubs"),
                   info = res$output)
  expect_identical(res$vars[["CUDA_DRIVER_RPATH_FLAG"]], "", info = res$output)
  expect_match(res$output, "stub", ignore.case = TRUE)

  dirs <- cfg_link_dirs(cfg_expand(res$vars)[["PKG_LIBS"]])
  expect_gt(length(dirs$rpath), 0L)
  expect_true(all(startsWith(unlist(dirs), prefix)), info = paste(unlist(dirs), collapse = "\n"))
  expect_false(any(grepl("stubs", dirs$rpath)), info = paste(dirs$rpath, collapse = "\n"))
})

test_that("CUPLYR_FORCE_CUDA_STUBS=1 links libcuda --as-needed", {
  p135b_skip()
  prefix <- p135b_fake_prefix(withr::local_tempdir("host-env-"))

  res <- p135b_configure(prefix, force = "1")

  expect_identical(res$status, 0L, info = res$output)
  pkg_libs <- cfg_expand(res$vars)[["PKG_LIBS"]]
  expect_true(isTRUE(p135b_cuda_as_needed(pkg_libs)), info = pkg_libs)
  # libcudf and libcudart are linked as without the switch
  expect_match(pkg_libs, "(^|\\s)-lcudf(\\s|$)")
  expect_match(pkg_libs, "(^|\\s)-lcudart(\\s|$)")
})

test_that("CUPLYR_FORCE_CUDA_STUBS=1 fails when there is no stub to link", {
  p135b_skip()
  prefix <- p135b_fake_prefix(withr::local_tempdir("host-env-"), stub = FALSE)

  res <- p135b_configure(prefix, force = "1")

  expect_false(identical(res$status, 0L), info = res$output)
  expect_match(res$output, "stub", ignore.case = TRUE)
  expect_match(res$output, "CUPLYR_FORCE_CUDA_STUBS", fixed = TRUE)
})

test_that("without CUPLYR_FORCE_CUDA_STUBS, a source install still links the installed driver", {
  p135b_skip()
  skip_if(!p135b_has_driver(), "no NVIDIA driver on this machine")
  prefix <- p135b_fake_prefix(withr::local_tempdir("host-env-"))

  for (force in list(NULL, "0")) {
    res <- p135b_configure(prefix, force = force)
    expect_identical(res$status, 0L, info = res$output)
    expect_false(grepl("stubs", res$vars[["CUDA_DRIVER_LIB"]]), info = res$output)
    expect_match(res$vars[["CUDA_DRIVER_RPATH_FLAG"]], "-rpath", fixed = TRUE, info = res$output)
    expect_false(isTRUE(p135b_cuda_as_needed(cfg_expand(res$vars)[["PKG_LIBS"]])), info = res$output)
    expect_false(any(grepl("as-needed", res$makevars, fixed = TRUE)), info = res$output)
  }
})

# --- conda/build.sh ---------------------------------------------------------------

test_that("conda/build.sh configures against the host prefix only and installs with $R", {
  p135b_skip()
  b <- p135b_build()
  # what a maintainer's shell may hold: an active pixi/conda env with another
  # RAPIDS, and a system toolkit
  other_env <- p135b_fake_prefix(withr::local_tempdir("active-env-"), version = c(26, 2, 0))
  system_cuda <- cfg_cuda(normalizePath(withr::local_tempdir("system-cuda-")))
  # objects and a Makevars left by a development build of the checkout
  stale <- file.path(b$src, "stale.o")
  library_file <- file.path(b$pkg, "inst", "binding", "cuplyr.so")
  file.create(stale)
  writeLines("stale", library_file)
  writeLines("CUDF_INCLUDE=/somewhere/else", file.path(b$src, "Makevars"))

  res <- p135b_run(b, c(b$vars, CONDA_PREFIX = other_env, CUDF_HOME = other_env,
                        CUDA_HOME = system_cuda))

  expect_identical(res$status, 0L, info = res$output)
  expect_false(file.exists(stale))
  # the stale library is gone; the empty one the fake R "built" took its place
  expect_identical(file.size(library_file), 0)
  calls <- paste(readLines(b$r_calls), collapse = "\n")
  expect_match(calls, "CMD SHLIB -o ../cuplyr.so", fixed = TRUE)
  expect_match(calls, "CMD INSTALL", fixed = TRUE)

  expect_identical(res$vars[["CUDF_INCLUDE"]], file.path(b$host, "include"), info = res$makevars)
  expect_identical(res$vars[["CUDA_INCLUDE"]],
                   file.path(b$host, "targets", "x86_64-linux", "include"), info = res$makevars)
  expect_identical(res$vars[["CUDA_DRIVER_LIB"]],
                   file.path(b$host, "targets", "x86_64-linux", "lib", "stubs"), info = res$makevars)
  expect_identical(res$vars[["CUDA_DRIVER_RPATH_FLAG"]], "", info = res$makevars)

  pkg_libs <- cfg_expand(res$vars)[["PKG_LIBS"]]
  expect_true(all(startsWith(unlist(cfg_link_dirs(pkg_libs)), b$host)), info = pkg_libs)
  expect_true(isTRUE(p135b_cuda_as_needed(pkg_libs)), info = pkg_libs)
  expect_false(grepl(other_env, res$makevars, fixed = TRUE), info = res$makevars)
  expect_false(grepl(system_cuda, res$makevars, fixed = TRUE), info = res$makevars)
})

test_that("conda/build.sh keeps the user's R startup files and ~/.R/Makevars out of the build", {
  p135b_skip()
  b <- p135b_build()
  other_env <- p135b_fake_prefix(withr::local_tempdir("active-env-"), version = c(26, 2, 0))
  system_cuda <- cfg_cuda(normalizePath(withr::local_tempdir("system-cuda-")))
  p135b_fill_home(b$vars[["HOME"]], system_cuda, other_env)
  user_lib <- normalizePath(withr::local_tempdir("user-lib-"))

  res <- p135b_run(b, c(b$vars, R_LIBS = user_lib))

  expect_identical(res$status, 0L, info = res$output)
  r_configure <- file.path(b$host, "r-configure.log")
  info <- paste(c(res$output, if (file.exists(r_configure)) readLines(r_configure)), collapse = "\n")

  # the Makevars the compile uses is the host prefix's, whatever R ran
  expect_identical(res$vars[["CUDA_INCLUDE"]],
                   file.path(b$host, "targets", "x86_64-linux", "include"), info = info)
  expect_identical(res$vars[["CUDF_INCLUDE"]], file.path(b$host, "include"), info = info)
  expect_false(grepl(system_cuda, res$makevars, fixed = TRUE), info = res$makevars)
  expect_false(grepl(other_env, res$makevars, fixed = TRUE), info = res$makevars)

  # R itself reads no user startup file and no personal Makevars
  r_env <- readLines(file.path(b$host, "r-env.txt"))
  for (var in c("R_ENVIRON_USER", "R_PROFILE_USER", "R_MAKEVARS_USER")) {
    expect_true(p135b_points_nowhere(r_env, var), info = paste(var, "in R's environment"))
  }
  # and no library from the caller's shell
  expect_false(any(grepl(user_lib, r_env, fixed = TRUE)), info = paste(r_env, collapse = "\n"))
})

test_that("conda/build.sh stops when configure fails", {
  p135b_skip()
  b <- p135b_build(stub = FALSE)

  res <- p135b_run(b)

  expect_false(identical(res$status, 0L), info = res$output)
  expect_false(file.exists(b$r_calls), info = res$output)
})

test_that("conda/build.sh leaves out of inst/ what .Rbuildignore excludes, and keeps the rest", {
  p135b_skip()
  # many excluded files: deleting them while they are still being listed
  # must not fail the build
  b <- p135b_build(n_excluded = 4000L)

  res <- p135b_run(b)

  expect_identical(res$status, 0L, info = substr(res$output, 1, 4000))
  expect_false(dir.exists(file.path(b$pkg, "inst", "dplyr-conformance")))
  expect_true(file.exists(file.path(b$pkg, "inst", "docker", "Dockerfile")))
  expect_true(file.exists(b$r_calls))
})

test_that("conda/build.sh run outside a conda build changes nothing", {
  p135b_skip()

  # without PREFIX, or without SRC_DIR, it stops before touching the tree
  for (missing in c("PREFIX", "SRC_DIR")) {
    b <- p135b_build(n_excluded = 3L)
    keep <- file.path(b$src, "keep.o")
    file.create(keep)

    res <- p135b_run(b, b$vars[names(b$vars) != missing])

    expect_false(identical(res$status, 0L), info = paste(missing, res$output))
    expect_true(dir.exists(file.path(b$pkg, "inst", "dplyr-conformance")), info = missing)
    expect_true(file.exists(keep), info = missing)
    expect_match(res$output, missing, fixed = TRUE, info = missing)
    expect_false(file.exists(b$r_calls), info = missing)
  }
})

test_that("conda/build.sh fails when configure finds the toolkit outside the host prefix", {
  p135b_skip()
  # no nvcc in the host environment: configure falls back to a system toolkit
  # when the machine has one (and fails when it has none)
  b <- p135b_build(nvcc = FALSE)

  res <- p135b_run(b)

  expect_false(identical(res$status, 0L), info = res$output)
  expect_false(file.exists(b$r_calls), info = res$output)
})

test_that("conda/build.sh checks every path in the generated Makevars, and every word of it", {
  p135b_skip()
  elsewhere <- normalizePath(withr::local_tempdir("elsewhere-"))
  # path variables a later template could add, pointing outside the host env; in
  # the second only the first word does (configure fills in @CUDF_LIB@)
  lines <- c(EXTRA_LIB_DIR = "%s/lib", EXTRA_FLAGS = "-L%s/lib2 -L@CUDF_LIB@")
  reported <- c(EXTRA_LIB_DIR = "%s/lib", EXTRA_FLAGS = "%s/lib2")
  for (name in names(lines)) {
    b <- p135b_build()
    cat(name, "=", sprintf(lines[[name]], elsewhere), "\n", sep = "",
        file = file.path(b$src, "Makevars.in"), append = TRUE)

    res <- p135b_run(b)

    expect_false(identical(res$status, 0L), info = res$output)
    # configure prints the Makevars, so look for build.sh's own message
    expect_match(res$output, paste0(name, ": ", sprintf(reported[[name]], elsewhere)), fixed = TRUE)
    expect_false(file.exists(b$r_calls), info = res$output)
  }
})
