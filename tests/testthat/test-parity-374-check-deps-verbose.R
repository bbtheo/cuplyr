# #374: check_deps(verbose = TRUE) prints, under each check, what the check
# read: the environment variables it used ("not set" where so), the places it
# searched in order and which of them exist, and the commands it ran. The
# default text, format = "json" and the returned list stay exactly as they were.
#
# The binding state, the driver query, the loaded libcudf and the system CUDA
# directories are mocked; toolkits and RAPIDS prefixes are fake directories in
# temporary directories. Nothing is loaded, built, installed or downloaded, and
# no GPU is needed. Paths are expected as the test handed them over (never
# normalized: on macOS tempdir() is under a symlink).

# A binding state as cuplyr_backend_state() returns it.
p374_state <- function(loaded, source = NA_character_, path = NA_character_,
                       problem = NA_character_, class = NA_character_) {
  force(loaded); force(source); force(path); force(problem); force(class)
  function(load = FALSE) {
    list(loaded = loaded, source = source, path = path, problem = problem, class = class)
  }
}

p374_not_installed <- p374_state(
  loaded = FALSE, problem = "cuplyr's GPU runtime is not installed.",
  class = "cuplyr_error_backend_not_installed"
)

p374_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

# A CUDA toolkit at `dir`: an nvcc that reports `release` and appends a line
# to `counter` on every run; `layout` "system" (include/cuda.h) or "conda"
# (cuda.h under targets/, none in include/).
p374_toolkit <- function(dir, release = "12.8", counter = NULL, layout = c("system", "conda")) {
  layout <- match.arg(layout)
  dir.create(file.path(dir, "bin"), recursive = TRUE, showWarnings = FALSE)
  writeLines(c(
    "#!/bin/sh",
    if (!is.null(counter)) sprintf("echo run >> '%s'", counter),
    sprintf("echo 'Cuda compilation tools, release %s, V%s.88'", release, release)
  ), file.path(dir, "bin", "nvcc"))
  Sys.chmod(file.path(dir, "bin", "nvcc"), "0755")
  if (layout == "system") {
    p374_touch(file.path(dir, "include", "cuda.h"))
  } else {
    p374_touch(file.path(dir, "targets", "x86_64-linux", "include", "cuda.h"))
  }
  invisible(dir)
}

# A RAPIDS prefix at `dir` with libcudf `version`'s headers and libcudf.so in lib/.
p374_cudf <- function(dir, version = "26.10") {
  p374_touch(file.path(dir, "include", "cudf", "types.hpp"))
  v <- strsplit(version, ".", fixed = TRUE)[[1]]
  writeLines(c("#pragma once", paste("#define CUDF_VERSION_MAJOR", v[[1]]),
               paste("#define CUDF_VERSION_MINOR", v[[2]]), "#define CUDF_VERSION_PATCH 0"),
             file.path(dir, "include", "cudf", "version_config.hpp"))
  p374_touch(file.path(dir, "lib", "libcudf.so"))
  invisible(dir)
}

# No binding installed (unless `state` says otherwise), a driver that answers
# the query (unless `smi` says otherwise), no CUDA_HOME, CUDF_HOME,
# CONDA_PREFIX, CUPLYR_BINDING or pixi variables, no libcudf loaded, system
# toolkit directories that hold nothing, and no colours.
p374_local_env <- function(state = p374_not_installed,
                           smi = function(args = character()) "580.65.06",
                           env = parent.frame()) {
  base <- withr::local_tempdir("p374-", .local_envir = env)
  empty <- file.path(base, "empty")
  dir.create(empty)
  sys <- file.path(base, "sys", c("usr-local-cuda", "opt-cuda"))
  withr::local_envvar(
    CUDA_HOME = NA, CUDF_HOME = NA, CONDA_PREFIX = NA, CUPLYR_BINDING = NA,
    PIXI_PROJECT_ROOT = NA, PIXI_ENVIRONMENT_NAME = NA,
    CUPLYR_CACHE_DIR = file.path(base, "cache"), CUPLYR_BACKEND_MIRROR = "",
    .local_envir = env
  )
  withr::local_options(cli.num_colors = 1L, .local_envir = env)
  withr::local_dir(empty, .local_envir = env)
  testthat::local_mocked_bindings(
    run_nvidia_smi = smi,
    loaded_libcudf_path = function(...) NA_character_,
    cuplyr_configure_cuda_dirs = function() sys,
    cuplyr_backend_state = state,
    .env = env
  )
  invisible(list(base = base, empty = empty, sys = sys))
}

# check_deps(...) run with its output captured: list(res, lines).
p374_run <- function(...) {
  res <- NULL
  lines <- utils::capture.output(res <- check_deps(...))
  list(res = res, lines = lines)
}

# The detail lines printed under the check `name` (its status line reads
# "<symbol> <name>: <message>"): the indented lines that follow it, trimmed.
p374_block <- function(lines, name) {
  status <- !grepl("^\\s", lines) & startsWith(sub("^\\S+ ", "", lines), paste0(name, ": "))
  at <- which(status)
  if (length(at) != 1L) {
    stop("expected one status line for ", name, ", found ", length(at), ":\n",
         paste(lines, collapse = "\n"))
  }
  out <- character()
  i <- at + 1L
  while (i <= length(lines) && grepl("^\\s", lines[[i]]) && nzchar(trimws(lines[[i]]))) {
    out <- c(out, trimws(lines[[i]]))
    i <- i + 1L
  }
  out
}

# The value printed for environment variable `var` in a block ("<VAR>: <value>"),
# NA when the block has no line for it.
p374_env <- function(block, var) {
  hit <- block[startsWith(block, paste0(var, ": "))]
  if (length(hit) == 0L) NA_character_ else substring(hit[[1L]], nchar(var) + 3L)
}

# Where `path` is listed in a block ("<path> (exists...)"/"<path> (missing...)"),
# NA when it is not.
p374_pos <- function(block, path) {
  hit <- which(startsWith(block, paste0(path, " (")))
  if (length(hit) == 0L) NA_integer_ else hit[[1L]]
}

# "exists" or "missing", as the block marks `path`; NA when it is not listed.
p374_mark <- function(block, path) {
  i <- p374_pos(block, path)
  if (is.na(i)) {
    return(NA_character_)
  }
  sub("^\\(([a-z]+).*$", "\\1", substring(block[[i]], nchar(path) + 2L))
}

p374_show <- function(lines) paste(lines, collapse = "\n")

p374_names <- c("NVIDIA Driver", "CUDA Toolkit", "libcudf", "R Version",
                "R Packages", "GPU Binding", "GPU Access")
p374_rule <- paste0(strrep("-", 50), " ")
p374_pkgs <- c("Rcpp", "dplyr", "rlang", "vctrs", "cli", "tidyselect", "tibble")

# --- the default output, JSON and returned list stay as they were -----------

test_that("check_deps() prints the same text as before when nothing is installed", {
  p374_local_env()
  r <- p374_run()
  rv <- as.character(getRversion())
  expect_identical(r$lines, c(
    "cuplyr dependency check",
    p374_rule,
    paste0(cli::symbol$tick, " NVIDIA Driver: Driver version 580.65.06"),
    paste0("- CUDA Toolkit: not checked: only a build from source (cuplyr_install(source = TRUE)) ",
           "needs a CUDA toolkit; check_deps(source = TRUE) checks it"),
    paste0("- libcudf: not checked: no GPU binding is loaded to say which libcudf it uses, and only a ",
           "build from source (cuplyr_install(source = TRUE)) needs the search for a libcudf with ",
           "headers; check_deps(source = TRUE) checks it"),
    paste0(cli::symbol$tick, " R Version: R ", rv),
    paste0(cli::symbol$tick, " R Packages: All 7 required packages installed"),
    paste0(cli::symbol$cross, " GPU Binding: cuplyr's GPU runtime is not installed."),
    "- GPU Access: not checked: no GPU binding is loaded",
    p374_rule,
    "Some checks failed. Fix the issues above."
  ))
  expect_identical(p374_run(verbose = FALSE)$lines, r$lines)
})

test_that("check_deps() returns the same list as before, with or without verbose", {
  p374_local_env()
  rv <- as.character(getRversion())
  expected <- list(ok = FALSE, checks = list(
    driver = list(ok = TRUE, name = "NVIDIA Driver", value = "580.65.06",
                  message = "Driver version 580.65.06"),
    cuda = list(ok = NA, name = "CUDA Toolkit", value = NA_character_,
                message = paste0("not checked: only a build from source (cuplyr_install(source = TRUE)) ",
                                 "needs a CUDA toolkit; check_deps(source = TRUE) checks it")),
    cudf = list(ok = NA, name = "libcudf", value = NA_character_,
                message = paste0("not checked: no GPU binding is loaded to say which libcudf it uses, ",
                                 "and only a build from source (cuplyr_install(source = TRUE)) needs ",
                                 "the search for a libcudf with headers; check_deps(source = TRUE) checks it")),
    r_version = list(ok = TRUE, name = "R Version", value = rv, message = paste0("R ", rv)),
    r_packages = list(ok = TRUE, name = "R Packages", value = paste(p374_pkgs, collapse = ", "),
                      message = "All 7 required packages installed"),
    binding = list(ok = FALSE, name = "GPU Binding", value = NA_character_,
                   message = "cuplyr's GPU runtime is not installed."),
    gpu = list(ok = NA, name = "GPU Access", value = NA_character_,
               message = "not checked: no GPU binding is loaded")
  ))
  expect_identical(p374_run()$res, expected)
  expect_identical(p374_run(verbose = TRUE)$res, expected)
  expect_identical(p374_run(format = "json", verbose = TRUE)$res, expected)
})

test_that("check_deps(format = \"json\") prints the same JSON as before, with or without verbose", {
  p374_local_env()
  rv <- as.character(getRversion())
  expected <- c(
    "{",
    "  \"ok\": false,",
    "  \"checks\": {",
    "    \"nvidia_driver\": {\"ok\": true, \"value\": \"580.65.06\", \"message\": \"Driver version 580.65.06\"},",
    paste0("    \"cuda_toolkit\": {\"ok\": null, \"value\": null, \"message\": \"not checked: only a build ",
           "from source (cuplyr_install(source = TRUE)) needs a CUDA toolkit; check_deps(source = TRUE) ",
           "checks it\"},"),
    paste0("    \"libcudf\": {\"ok\": null, \"value\": null, \"message\": \"not checked: no GPU binding is ",
           "loaded to say which libcudf it uses, and only a build from source (cuplyr_install(source = ",
           "TRUE)) needs the search for a libcudf with headers; check_deps(source = TRUE) checks it\"},"),
    paste0("    \"r_version\": {\"ok\": true, \"value\": \"", rv, "\", \"message\": \"R ", rv, "\"},"),
    paste0("    \"r_packages\": {\"ok\": true, \"value\": \"", paste(p374_pkgs, collapse = ", "),
           "\", \"message\": \"All 7 required packages installed\"},"),
    paste0("    \"gpu_binding\": {\"ok\": false, \"value\": null, \"message\": \"cuplyr's GPU runtime ",
           "is not installed.\"},"),
    "    \"gpu_access\": {\"ok\": null, \"value\": null, \"message\": \"not checked: no GPU binding is loaded\"}",
    "  }",
    "} "
  )
  expect_identical(p374_run(format = "json")$lines, expected)
  expect_identical(p374_run(format = "json", verbose = TRUE)$lines, expected)
})

# CUDA_HOME a complete toolkit, CONDA_PREFIX a RAPIDS prefix with libcudf
# 26.10, source = TRUE: both build checks are evaluated.
p374_build_env <- function(env = parent.frame()) {
  e <- p374_local_env(env = env)
  e$counter <- file.path(e$base, "nvcc-runs")
  e$home <- file.path(e$base, "cuda")
  p374_toolkit(e$home, release = "12.8", counter = e$counter)
  e$prefix <- file.path(e$base, "rapids")
  p374_cudf(e$prefix)
  withr::local_envvar(CUDA_HOME = e$home, CONDA_PREFIX = e$prefix, .local_envir = env)
  e
}

test_that("check_deps(source = TRUE) prints and returns the same as before for a complete build environment", {
  e <- p374_build_env()
  rv <- as.character(getRversion())
  libcudf <- paste0("Found headers and libcudf.so at ", e$prefix,
                    ", the prefix a source build uses by default (libcudf 26.10.0)")
  r <- p374_run(source = TRUE)
  expect_identical(r$lines, c(
    "cuplyr dependency check",
    p374_rule,
    paste0(cli::symbol$tick, " NVIDIA Driver: Driver version 580.65.06"),
    paste0(cli::symbol$tick, " CUDA Toolkit: CUDA 12.8 at ", e$home),
    paste0(cli::symbol$tick, " libcudf: ", libcudf),
    paste0(cli::symbol$tick, " R Version: R ", rv),
    paste0(cli::symbol$tick, " R Packages: All 7 required packages installed"),
    paste0(cli::symbol$cross, " GPU Binding: cuplyr's GPU runtime is not installed."),
    "- GPU Access: not checked: no GPU binding is loaded",
    p374_rule,
    "Some checks failed. Fix the issues above."
  ))
  expect_identical(r$res$checks$cuda,
                   list(ok = TRUE, name = "CUDA Toolkit", value = "12.8",
                        message = paste0("CUDA 12.8 at ", e$home)))
  expect_identical(r$res$checks$cudf,
                   list(ok = TRUE, name = "libcudf", value = e$prefix, message = libcudf,
                        version = "26.10.0"))

  v <- p374_run(source = TRUE, verbose = TRUE)
  expect_identical(v$res, r$res)
  expect_identical(p374_run(source = TRUE, format = "json", verbose = TRUE)$lines,
                   p374_run(source = TRUE, format = "json")$lines)
})

# --- verbose = TRUE ------------------------------------------------------------

test_that("check_deps(verbose = TRUE) prints details under every check and leaves the rest as it was", {
  p374_local_env()
  default <- p374_run()$lines
  v <- p374_run(verbose = TRUE)$lines
  # the status, rule and summary lines are exactly the default output
  expect_identical(v[!grepl("^\\s", v)], default)
  # every check has details, a failing one (GPU Binding) and the not evaluated
  # ones (CUDA Toolkit, libcudf, GPU Access) included
  for (name in p374_names) {
    expect_gt(length(p374_block(v, name)), 0L, label = paste("detail lines under", name))
  }
  expect_gt(length(v), length(default))
})

test_that("check_deps(verbose = TRUE) names the environment variables each check read, \"not set\" where so", {
  e <- p374_build_env()
  v <- p374_run(source = TRUE, verbose = TRUE)$lines
  info <- p374_show(v)

  cuda <- p374_block(v, "CUDA Toolkit")
  expect_true(startsWith(p374_env(cuda, "CUDA_HOME"), e$home), info = info)
  expect_true(startsWith(p374_env(cuda, "CONDA_PREFIX"), e$prefix), info = info)

  cudf <- p374_block(v, "libcudf")
  expect_identical(p374_env(cudf, "CUDF_HOME"), "not set", info = info)
  expect_true(startsWith(p374_env(cudf, "CONDA_PREFIX"), e$prefix), info = info)

  binding <- p374_block(v, "GPU Binding")
  expect_identical(p374_env(binding, "CUPLYR_BINDING"), "not set", info = info)
})

test_that("check_deps(verbose = TRUE) shows the files the build checks tested and the nvcc it ran", {
  e <- p374_build_env()
  v <- p374_run(source = TRUE, verbose = TRUE)$lines
  info <- p374_show(v)

  cuda <- p374_block(v, "CUDA Toolkit")
  nvcc <- file.path(e$home, "bin", "nvcc")
  expect_identical(p374_mark(cuda, nvcc), "exists", info = info)
  expect_identical(p374_mark(cuda, file.path(e$home, "include", "cuda.h")), "exists", info = info)
  expect_true(any(grepl(paste0(nvcc, " --version"), cuda, fixed = TRUE)), info = info)

  cudf <- p374_block(v, "libcudf")
  expect_identical(p374_mark(cudf, file.path(e$prefix, "include", "cudf", "types.hpp")), "exists",
                   info = info)
  expect_identical(p374_mark(cudf, file.path(e$prefix, "lib", "libcudf.so")), "exists", info = info)
  # the libcudf loaded in this process: none
  expect_true(any(grepl("loaded", cudf) & grepl("none", cudf)), info = info)
})

test_that("check_deps(verbose = TRUE) shows why a failing toolkit check failed", {
  e <- p374_local_env()
  # a conda-layout toolkit: nvcc, but no include/cuda.h, where configure looks
  # for it in CUDA_HOME
  home <- file.path(e$base, "conda-cuda")
  p374_toolkit(home, layout = "conda")
  withr::local_envvar(CUDA_HOME = home)

  r <- p374_run(source = TRUE, verbose = TRUE)
  expect_false(isTRUE(r$res$checks$cuda$ok))
  info <- p374_show(r$lines)
  cuda <- p374_block(r$lines, "CUDA Toolkit")
  expect_true(startsWith(p374_env(cuda, "CUDA_HOME"), home), info = info)
  expect_identical(p374_env(cuda, "CONDA_PREFIX"), "not set", info = info)
  expect_identical(p374_mark(cuda, file.path(home, "bin", "nvcc")), "exists", info = info)
  expect_identical(p374_mark(cuda, file.path(home, "include", "cuda.h")), "missing", info = info)
})

test_that("check_deps(verbose = TRUE) lists the toolkit and libcudf searches in the order they were made", {
  e <- p374_local_env()
  gone <- file.path(e$base, "no-such-env")
  root <- file.path(e$base, "project")
  pixi <- file.path(root, ".pixi", "envs", "default")
  p374_toolkit(pixi, release = "12.9")
  p374_cudf(pixi)
  withr::local_envvar(CONDA_PREFIX = gone, PIXI_PROJECT_ROOT = root)

  r <- p374_run(source = TRUE, verbose = TRUE)
  info <- p374_show(r$lines)
  expect_true(isTRUE(r$res$checks$cuda$ok), info = info)
  expect_identical(r$res$checks$cuda$value, "12.9")
  expect_true(isTRUE(r$res$checks$cudf$ok), info = info)

  cuda <- p374_block(r$lines, "CUDA Toolkit")
  expect_identical(p374_env(cuda, "CUDA_HOME"), "not set", info = info)
  expect_true(startsWith(p374_env(cuda, "CONDA_PREFIX"), gone), info = info)
  expect_true(startsWith(p374_env(cuda, "PIXI_PROJECT_ROOT"), root), info = info)
  expect_identical(p374_mark(cuda, file.path(gone, "bin", "nvcc")), "missing", info = info)
  expect_identical(p374_mark(cuda, file.path(pixi, "bin", "nvcc")), "exists", info = info)
  expect_lt(p374_pos(cuda, file.path(gone, "bin", "nvcc")), p374_pos(cuda, file.path(pixi, "bin", "nvcc")))

  cudf <- p374_block(r$lines, "libcudf")
  expect_identical(p374_env(cudf, "CUDF_HOME"), "not set", info = info)
  expect_true(startsWith(p374_env(cudf, "CONDA_PREFIX"), gone), info = info)
  expect_true(startsWith(p374_env(cudf, "PIXI_PROJECT_ROOT"), root), info = info)
  gone_header <- file.path(gone, "include", "cudf", "types.hpp")
  pixi_header <- file.path(pixi, "include", "cudf", "types.hpp")
  expect_identical(p374_mark(cudf, gone_header), "missing", info = info)
  expect_identical(p374_mark(cudf, pixi_header), "exists", info = info)
  expect_lt(p374_pos(cudf, gone_header), p374_pos(cudf, pixi_header))
})

test_that("check_deps(verbose = TRUE) names a CUDF_HOME it searched and found nothing in", {
  e <- p374_local_env()
  home <- file.path(e$base, "cudf-home")
  dir.create(home)
  withr::local_envvar(CUDF_HOME = home)

  r <- p374_run(source = TRUE, verbose = TRUE)
  info <- p374_show(r$lines)
  cudf <- p374_block(r$lines, "libcudf")
  expect_true(startsWith(p374_env(cudf, "CUDF_HOME"), home), info = info)
  expect_identical(p374_env(cudf, "CONDA_PREFIX"), "not set", info = info)
  expect_identical(p374_mark(cudf, file.path(home, "include", "cudf", "types.hpp")), "missing",
                   info = info)
})

test_that("check_deps(verbose = TRUE) shows the nvidia-smi commands run, and which failed", {
  p374_local_env(smi = function(args = character()) NULL)
  r <- p374_run(verbose = TRUE)
  expect_false(r$res$checks$driver$ok)
  info <- p374_show(r$lines)
  driver <- p374_block(r$lines, "NVIDIA Driver")
  query <- grepl("nvidia-smi --query-gpu=driver_version --format=csv,noheader", driver, fixed = TRUE)
  expect_true(any(query & grepl("failed", driver)), info = info)
  # then the plain nvidia-smi (its header), which failed too
  expect_true(any(!query & grepl("nvidia-smi", driver, fixed = TRUE) & grepl("failed", driver)),
              info = info)

  p374_local_env()
  ok <- p374_block(p374_run(verbose = TRUE)$lines, "NVIDIA Driver")
  query <- grepl("nvidia-smi --query-gpu=driver_version --format=csv,noheader", ok, fixed = TRUE)
  expect_true(any(query & grepl("580.65.06", ok, fixed = TRUE)), info = p374_show(ok))
})

test_that("check_deps(verbose = TRUE) lists every required R package with its version", {
  p374_local_env()
  v <- p374_run(verbose = TRUE)$lines
  pkgs <- p374_block(v, "R Packages")
  for (pkg in p374_pkgs) {
    line <- pkgs[startsWith(pkgs, pkg) & grepl(as.character(utils::packageVersion(pkg)), pkgs, fixed = TRUE)]
    expect_length(line, 1L)
  }
  expect_gt(length(p374_block(v, "R Version")), 0L)
})

test_that("check_deps(verbose = TRUE) reports the loaded binding, its libcudf and the GPU access check", {
  e <- p374_local_env()
  so <- file.path(e$base, "pkg", "binding", "cuplyr.so")
  p374_touch(so)
  rapids <- file.path(e$base, "loaded-rapids")
  p374_cudf(rapids)
  lib <- file.path(rapids, "lib", "libcudf.so")
  testthat::local_mocked_bindings(
    cuplyr_backend_state = p374_state(loaded = TRUE, source = "package", path = so),
    loaded_libcudf_path = function(...) lib,
    has_gpu = function() TRUE,
    gpu_details = function() list(available = TRUE, name = "Fake GPU")
  )

  r <- p374_run(verbose = TRUE)
  info <- p374_show(r$lines)
  expect_true(isTRUE(r$res$checks$binding$ok), info = info)
  expect_true(isTRUE(r$res$checks$gpu$ok), info = info)

  binding <- p374_block(r$lines, "GPU Binding")
  expect_identical(p374_env(binding, "CUPLYR_BINDING"), "not set", info = info)
  expect_true(any(grepl(so, binding, fixed = TRUE)), info = info)
  expect_true(any(grepl("package", binding, fixed = TRUE)), info = info)

  cudf <- p374_block(r$lines, "libcudf")
  expect_true(any(grepl(lib, cudf, fixed = TRUE)), info = info)

  # the toolkit is not needed with a binding loaded: still says why
  expect_gt(length(p374_block(r$lines, "CUDA Toolkit")), 0L)
  expect_gt(length(p374_block(r$lines, "GPU Access")), 0L)
})

test_that("check_deps(verbose = TRUE) shows the CUPLYR_BINDING it read", {
  e <- p374_local_env()
  so <- file.path(e$base, "mine", "cuplyr.so")
  p374_touch(so)
  withr::local_envvar(CUPLYR_BINDING = so)
  testthat::local_mocked_bindings(
    cuplyr_backend_state = p374_state(loaded = FALSE, source = "CUPLYR_BINDING", path = so,
                                      problem = "the GPU binding could not be loaded.",
                                      class = "cuplyr_error_backend_corrupt")
  )
  r <- p374_run(verbose = TRUE)
  info <- p374_show(r$lines)
  binding <- p374_block(r$lines, "GPU Binding")
  expect_true(startsWith(p374_env(binding, "CUPLYR_BINDING"), so), info = info)
})

test_that("check_deps(verbose = TRUE) runs nvidia-smi and nvcc no more often than check_deps()", {
  e <- p374_build_env()
  calls <- 0L
  testthat::local_mocked_bindings(run_nvidia_smi = function(args = character()) {
    calls <<- calls + 1L
    "580.65.06"
  })
  p374_run(source = TRUE)
  default_smi <- calls
  default_nvcc <- length(readLines(e$counter))
  expect_identical(default_smi, 1L)
  expect_identical(default_nvcc, 1L)

  calls <- 0L
  unlink(e$counter)
  p374_run(source = TRUE, verbose = TRUE)
  expect_identical(calls, default_smi)
  expect_identical(length(readLines(e$counter)), default_nvcc)
})

test_that("the help page says what check_deps(verbose = TRUE) prints", {
  rd <- testthat::test_path("..", "..", "man", "check_deps.Rd")
  skip_if_not(file.exists(rd), "no man/ directory (not a source tree)")
  text <- gsub("\\s+", " ", paste(readLines(rd, warn = FALSE), collapse = " "))
  start <- regexpr("\\item{verbose}{", text, fixed = TRUE)
  expect_gt(start, 0L)
  rest <- substring(text, start + 1L)
  entry <- substring(rest, 1L, regexpr("\\item{", rest, fixed = TRUE) - 1L)
  for (word in c("CUDA_HOME", "CUDF_HOME", "CONDA_PREFIX", "CUPLYR_BINDING", "not set")) {
    expect_match(entry, word, fixed = TRUE)
  }
})

# --- each place once, and the test a check failed on ---------------------------

# No line repeats in any check's block of `lines`.
p374_expect_no_repeats <- function(lines) {
  for (name in p374_names) {
    block <- p374_block(lines, name)
    expect_identical(block[duplicated(block)], character(),
                     label = paste("repeated detail lines under", name), info = p374_show(lines))
  }
}

test_that("check_deps(verbose = TRUE) lists each place once when CONDA_PREFIX is not a directory", {
  e <- p374_local_env()
  # the search finds a libcudf (and a toolkit) in the pixi environment
  root <- file.path(e$base, "project")
  pixi <- file.path(root, ".pixi", "envs", "default")
  p374_toolkit(pixi, release = "12.9")
  p374_cudf(pixi)
  withr::local_envvar(CONDA_PREFIX = file.path(e$base, "no-such-env"), PIXI_PROJECT_ROOT = root)
  r <- p374_run(source = TRUE, verbose = TRUE)
  expect_true(isTRUE(r$res$checks$cudf$ok), info = p374_show(r$lines))
  p374_expect_no_repeats(r$lines)

  # the search finds it in CUDF_HOME, CONDA_PREFIX not set
  home <- file.path(e$base, "cudf-home")
  p374_cudf(home)
  withr::local_envvar(CONDA_PREFIX = NA, PIXI_PROJECT_ROOT = NA, CUDF_HOME = home)
  r <- p374_run(source = TRUE, verbose = TRUE)
  expect_true(isTRUE(r$res$checks$cudf$ok), info = p374_show(r$lines))
  expect_identical(p374_mark(p374_block(r$lines, "libcudf"),
                             file.path(home, "include", "cudf", "types.hpp")), "exists")
  p374_expect_no_repeats(r$lines)
})

test_that("check_deps(source = TRUE, verbose = TRUE) with a loaded binding lists each place once", {
  e <- p374_local_env()
  so <- file.path(e$base, "pkg", "binding", "cuplyr.so")
  p374_touch(so)
  rapids <- file.path(e$base, "loaded-rapids")
  p374_cudf(rapids)
  lib <- file.path(rapids, "lib", "libcudf.so")
  home <- file.path(e$base, "cuda")
  p374_toolkit(home, release = "12.8")
  withr::local_envvar(CUDA_HOME = home)
  testthat::local_mocked_bindings(
    cuplyr_backend_state = p374_state(loaded = TRUE, source = "package", path = so),
    loaded_libcudf_path = function(...) lib,
    has_gpu = function() TRUE,
    gpu_details = function() list(available = TRUE, name = "Fake GPU")
  )
  r <- p374_run(source = TRUE, verbose = TRUE)
  info <- p374_show(r$lines)
  expect_true(isTRUE(r$res$checks$cudf$ok), info = info)
  expect_true(any(grepl(lib, p374_block(r$lines, "libcudf"), fixed = TRUE)), info = info)
  p374_expect_no_repeats(r$lines)
})

test_that("check_deps(verbose = TRUE) says when the nvcc a toolkit check tested is not executable", {
  e <- p374_local_env()
  home <- file.path(e$base, "cuda")
  p374_toolkit(home)
  nvcc <- file.path(home, "bin", "nvcc")
  Sys.chmod(nvcc, "0644")
  skip_if(file.access(nvcc, 1L) == 0L, "this file system reports every file as executable")
  withr::local_envvar(CUDA_HOME = home)

  r <- p374_run(source = TRUE, verbose = TRUE)
  info <- p374_show(r$lines)
  expect_false(isTRUE(r$res$checks$cuda$ok))
  cuda <- p374_block(r$lines, "CUDA Toolkit")
  expect_identical(p374_mark(cuda, nvcc), "exists", info = info)
  line <- cuda[startsWith(cuda, paste0(nvcc, " ("))]
  expect_true(length(line) >= 1L && all(grepl("not executable", line, fixed = TRUE)), info = info)
  expect_identical(p374_mark(cuda, file.path(home, "include", "cuda.h")), "exists", info = info)
})

test_that("check_deps(verbose = TRUE) prints a path with a non-ASCII or non-UTF-8 byte as it was set", {
  skip_if(!l10n_info()[["UTF-8"]])
  p374_local_env()
  for (prefix in c("/opt/caf\xff-issue374", "/opt/zo\u00eb-374")) {
    withr::local_envvar(CONDA_PREFIX = prefix)
    lines <- NULL
    expect_no_warning(lines <- utils::capture.output(check_deps(source = TRUE, verbose = TRUE)))
    # the env var line under CUDA Toolkit and libcudf, and the nvcc candidate
    expect_gte(sum(grepl(paste0("CONDA_PREFIX: ", prefix), lines, fixed = TRUE, useBytes = TRUE)), 2L)
    expect_true(any(grepl(paste0(prefix, "/bin/nvcc ("), lines, fixed = TRUE, useBytes = TRUE)))
    expect_false(any(grepl("^\\s*NA$", lines, useBytes = TRUE)))
    # the status lines are still the default output
    default <- utils::capture.output(check_deps(source = TRUE))
    expect_identical(lines[!grepl("^\\s", lines, useBytes = TRUE)], default)
  }
})
