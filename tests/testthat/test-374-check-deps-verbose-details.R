# #374: details of check_deps(verbose = TRUE) beyond the acceptance file's
# cases: the variables listed are the ones the search read, a failing nvcc and a
# failing has_gpu() are named, and every printed line of a detail is indented.
# No GPU; the binding state, the driver, the loaded libcudf and the system CUDA
# directories are mocked, toolkits and RAPIDS prefixes are fake directories.

d374_state <- function(loaded, source = NA_character_, path = NA_character_, problem = NA_character_) {
  force(loaded); force(source); force(path); force(problem)
  function(load = FALSE) {
    list(loaded = loaded, source = source, path = path, problem = problem, class = NA_character_)
  }
}

d374_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

# A toolkit at `dir` whose nvcc runs `body` (shell lines).
d374_toolkit <- function(dir, body = "echo 'Cuda compilation tools, release 12.8, V12.8.88'") {
  dir.create(file.path(dir, "bin"), recursive = TRUE, showWarnings = FALSE)
  writeLines(c("#!/bin/sh", body), file.path(dir, "bin", "nvcc"))
  Sys.chmod(file.path(dir, "bin", "nvcc"), "0755")
  d374_touch(file.path(dir, "include", "cuda.h"))
  invisible(dir)
}

d374_cudf <- function(dir) {
  d374_touch(file.path(dir, "include", "cudf", "types.hpp"))
  writeLines(c("#define CUDF_VERSION_MAJOR 26", "#define CUDF_VERSION_MINOR 10"),
             file.path(dir, "include", "cudf", "version_config.hpp"))
  d374_touch(file.path(dir, "lib", "libcudf.so"))
  invisible(dir)
}

d374_env <- function(state = d374_state(FALSE, problem = "cuplyr's GPU runtime is not installed."),
                     loaded_libcudf = NA_character_, env = parent.frame()) {
  force(loaded_libcudf)
  base <- withr::local_tempdir("d374-", .local_envir = env)
  empty <- file.path(base, "empty")
  dir.create(empty)
  withr::local_envvar(
    CUDA_HOME = NA, CUDF_HOME = NA, CONDA_PREFIX = NA, CUPLYR_BINDING = NA,
    PIXI_PROJECT_ROOT = NA, PIXI_ENVIRONMENT_NAME = NA,
    CUPLYR_CACHE_DIR = file.path(base, "cache"), CUPLYR_BACKEND_MIRROR = "",
    .local_envir = env
  )
  withr::local_options(cli.num_colors = 1L, .local_envir = env)
  withr::local_dir(empty, .local_envir = env)
  testthat::local_mocked_bindings(
    run_nvidia_smi = function(args = character()) "580.65.06",
    loaded_libcudf_path = function(...) loaded_libcudf,
    cuplyr_configure_cuda_dirs = function() file.path(base, "sys", c("usr-local-cuda", "opt-cuda")),
    cuplyr_backend_state = state,
    .env = env
  )
  invisible(list(base = base))
}

d374_lines <- function(...) {
  res <- NULL
  lines <- utils::capture.output(res <- check_deps(...))
  list(res = res, lines = lines)
}

# The indented lines under the status line of check `name`, trimmed.
d374_block <- function(lines, name) {
  at <- which(!grepl("^\\s", lines) & startsWith(sub("^\\S+ ", "", lines), paste0(name, ": ")))
  stopifnot(length(at) == 1L)
  out <- character()
  i <- at + 1L
  while (i <= length(lines) && grepl("^\\s", lines[[i]])) {
    out <- c(out, trimws(lines[[i]]))
    i <- i + 1L
  }
  out
}

test_that("PIXI_PROJECT_ROOT is listed under libcudf only where the search read it", {
  e <- d374_env()
  root <- file.path(e$base, "project")
  withr::local_envvar(PIXI_PROJECT_ROOT = root)

  # the search ran: it read the variable
  cudf <- d374_block(d374_lines(source = TRUE, verbose = TRUE)$lines, "libcudf")
  expect_true(any(startsWith(cudf, "PIXI_PROJECT_ROOT: ")))

  # the loaded libcudf (with headers) was reported without a search
  rapids <- file.path(e$base, "rapids")
  d374_cudf(rapids)
  testthat::local_mocked_bindings(
    loaded_libcudf_path = function(...) file.path(rapids, "lib", "libcudf.so"),
    cuplyr_backend_state = d374_state(TRUE, "package", file.path(e$base, "cuplyr.so"))
  )
  lines <- d374_lines(verbose = TRUE)$lines
  cudf <- d374_block(lines, "libcudf")
  expect_true(any(grepl("no search was made", cudf, fixed = TRUE)))
  expect_false(any(startsWith(cudf, "PIXI_PROJECT_ROOT")))

  # the build judged against CONDA_PREFIX did not read it either
  d374_cudf(file.path(e$base, "env"))
  withr::local_envvar(CONDA_PREFIX = file.path(e$base, "env"))
  cudf <- d374_block(d374_lines(source = TRUE, verbose = TRUE)$lines, "libcudf")
  expect_false(any(startsWith(cudf, "PIXI_PROJECT_ROOT")))
})

test_that("an nvcc that exits with a status is reported with it", {
  e <- d374_env()
  home <- file.path(e$base, "cuda")
  d374_toolkit(home, body = "echo broken; exit 3")
  withr::local_envvar(CUDA_HOME = home)
  r <- d374_lines(source = TRUE, verbose = TRUE)
  cuda <- d374_block(r$lines, "CUDA Toolkit")
  expect_false(isTRUE(r$res$checks$cuda$ok))
  expect_true(any(grepl("--version: exited with status 3", cuda, fixed = TRUE)), info = paste(r$lines, collapse = "\n"))
  expect_false(any(grepl("no CUDA release", cuda, fixed = TRUE)))
})

test_that("a has_gpu() that throws is reported as failed, with its message", {
  e <- d374_env(state = d374_state(TRUE, "package", "/x/cuplyr.so"))
  testthat::local_mocked_bindings(has_gpu = function() stop("device exploded"))
  r <- d374_lines(verbose = TRUE)
  gpu <- d374_block(r$lines, "GPU Access")
  expect_true(any(grepl("has_gpu() failed: device exploded", gpu, fixed = TRUE)))
  expect_false(any(grepl("has_gpu(): FALSE", gpu, fixed = TRUE)))
  expect_false(isTRUE(r$res$checks$gpu$ok))
})

test_that("a GPU Binding message with a newline leaves no unindented line in verbose output", {
  d374_env(state = d374_state(FALSE, problem = "could not load\nthe binding: undefined symbol"))
  verbose <- d374_lines(verbose = TRUE)$lines
  plain <- d374_lines()$lines
  expect_identical(verbose[!grepl("^\\s", verbose)], plain)
  binding <- d374_block(verbose, "GPU Binding")
  expect_false(any(grepl("problem:", binding, fixed = TRUE)))
})

test_that("a place two variables point at is listed once", {
  e <- d374_env()
  home <- file.path(e$base, "cuda")
  d374_toolkit(home)
  d374_cudf(home)
  # CUDA_HOME and CONDA_PREFIX name the same directory: one prefix, one set of lines
  withr::local_envvar(CUDA_HOME = home, CONDA_PREFIX = home)
  r <- d374_lines(source = TRUE, verbose = TRUE)
  for (name in c("CUDA Toolkit", "libcudf")) {
    block <- d374_block(r$lines, name)
    expect_identical(block[duplicated(block)], character(), info = paste(r$lines, collapse = "\n"))
  }
  # the search for nvcc: CUDA_HOME and CONDA_PREFIX name one directory, so one candidate
  details <- find_cuda_toolkit()$details
  expect_identical(details[duplicated(details)], character())
  expect_identical(sum(startsWith(details, paste0(home, "/bin/nvcc ("))), 1L)
})
