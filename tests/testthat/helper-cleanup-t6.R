# Parity tests stated once for both exec modes.

# `pipeline` eager and lazy against dplyr. Returns the eager pair of tables.
expect_dplyr_both <- function(df, pipeline, ...) {
  res <- expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
  invisible(res)
}

# The same, and a CPU fallback is an error.
expect_dplyr_native <- function(df, pipeline, ...) {
  withr::local_options(cuplyr.fallback = "error")
  expect_dplyr_both(df, pipeline, ...)
}

# The tbl_gpu `x` collects to the rows of the data frame `want`, groups aside.
expect_collects <- function(x, want, ...) {
  expect_equal(tibble::as_tibble(collect(x)), tibble::as_tibble(want), ...)
}

# expect_dplyr_native() for each pipeline of `...`; a failure names it.
expect_native_each <- function(df, ...) {
  pipelines <- list(...)
  for (name in names(pipelines)) {
    expect_dplyr_native(df, pipelines[[name]], info = name)
  }
}

# `pipeline` on a tbl_gpu falls back to the CPU with a warning matching
# `warning`, and gives dplyr's result.
expect_dplyr_fallback <- function(df, pipeline, warning) {
  withr::local_options(cuplyr.fallback = "warn")
  expect_warning(result <- collect(pipeline(tbl_gpu(df))), warning)
  expect_equal(tibble::as_tibble(dplyr::ungroup(result)),
               tibble::as_tibble(dplyr::ungroup(pipeline(df))))
}

# `pipeline` run from one seed draws alike on dplyr and on a tbl_gpu, eager and
# lazy: the same rows, groups (empty ones too) and .drop, and the same random
# number after it.
expect_same_draws <- function(df, pipeline, seed = 42, native = TRUE) {
  if (native) withr::local_options(cuplyr.fallback = "error")
  run <- function(x) {
    set.seed(seed)
    out <- pipeline(x)
    next_draw <- stats::runif(1)
    if (is_tbl_gpu(out)) out <- collect(out)
    list(
      rows = dplyr::ungroup(tibble::as_tibble(out)),
      groups = tibble::as_tibble(dplyr::group_data(out)),
      drop = dplyr::group_by_drop_default(out),
      next_draw = next_draw
    )
  }
  want <- run(tibble::as_tibble(df))
  for (mode in c("eager", "lazy")) {
    expect_equal(run(tbl_gpu(df, lazy = mode == "lazy")), want, info = mode)
  }
}

# A table of parity tests on one `df`: `...` is `"test name" = pipeline`, one
# test_that() per entry. An entry list(pipeline, names = <chr>) also pins the
# result's column names. `.native`: a CPU fallback is an error.
test_dplyr_cases <- function(df, ..., .arrange_by = NULL, .native = FALSE) {
  check <- if (.native) expect_dplyr_native else expect_dplyr_both
  cases <- list(...)
  for (name in names(cases)) {
    case <- cases[[name]]
    if (is.function(case)) case <- list(case)
    test_that(name, {
      skip_if_no_gpu()
      result <- check(df, case[[1]], arrange_by = .arrange_by)
      if (!is.null(case$names)) expect_identical(names(result$gpu), case$names)
    })
  }
}

# --- dplyr's value or error, and its warnings -----------------------------------

# Binds dplyr's exports named in `...` in the calling file: the tests run where
# only cuplyr's imports are visible.
use_dplyr <- function(..., env = parent.frame()) {
  for (name in c(...)) assign(name, getExportedValue("dplyr", name), envir = env)
}

# `pipeline(x)`, a tbl_gpu result collected: its value or error, whether the
# error came from the "verb" or from "collect", and every warning in order.
outcome_of <- function(x, pipeline) {
  warnings <- list()
  stage <- "verb"
  value <- tryCatch(
    withCallingHandlers(
      {
        out <- pipeline(x)
        if (is_tbl_gpu(out)) {
          stage <- "collect"
          out <- collect(out)
        }
        out
      },
      warning = function(w) {
        warnings[[length(warnings) + 1L]] <<- list(class = class(w), message = conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = identity
  )
  list(value = value, stage = stage, warnings = warnings)
}

describe_error <- function(e) {
  if (is.null(e)) return(NULL)
  list(class = class(e), message = conditionMessage(e),
       call = if (!is.null(e$call)) rlang::format_error_call(e$call))
}

# dplyr on a tibble and cuplyr, eager and lazy, give the same value (types and
# groups included) or the same error (class, message, call, and those of its
# parent), raised at the verb, and the same warnings. `error` and `warns` say
# whether dplyr itself fails and warns, so a test can't compare two errors by
# accident. `native`: a CPU fallback is an error. Returns dplyr's outcome.
expect_same_outcome <- function(df, pipeline, error = NA, warns = NA, native = FALSE,
                                lifecycle = "quiet") {
  withr::local_options(lifecycle_verbosity = lifecycle)
  want <- outcome_of(tibble::as_tibble(df), pipeline)
  failed <- inherits(want$value, "error")
  if (!is.na(error)) {
    expect_identical(failed, error,
                     info = if (failed) conditionMessage(want$value) else "dplyr gave a value")
  }
  if (!is.na(warns)) {
    expect_identical(length(want$warnings) > 0L, warns, info = "dplyr itself warns")
  }
  withr::local_options(cuplyr.fallback = if (native) "error" else "silent")
  for (mode in c("eager", "lazy")) {
    got <- outcome_of(tbl_gpu(df, lazy = mode == "lazy"), pipeline)
    if (inherits(got$value, "error") != failed) {
      fail(paste0(mode, ": ", if (failed) "no error" else conditionMessage(got$value)))
    } else if (failed) {
      expect_identical(got$stage, "verb", info = mode)
      expect_identical(describe_error(got$value), describe_error(want$value), info = mode)
      expect_identical(describe_error(got$value$parent), describe_error(want$value$parent), info = mode)
    } else {
      expect_identical(dplyr::group_vars(got$value), dplyr::group_vars(want$value), info = mode)
      expect_equal(dplyr::ungroup(tibble::as_tibble(got$value)),
                   dplyr::ungroup(tibble::as_tibble(want$value)), info = mode)
      # expect_equal() takes an integer for a double
      expect_identical(lapply(got$value, class), lapply(want$value, class), info = mode)
    }
    expect_identical(got$warnings, want$warnings, info = mode)
  }
  invisible(want)
}

# dplyr's error; its value, wherever it is computed; its value, on the GPU.
same_error <- function(df, pipeline) expect_same_outcome(df, pipeline, error = TRUE)
same_value <- function(df, pipeline) expect_same_outcome(df, pipeline, error = FALSE)
same_native <- function(df, pipeline) expect_same_outcome(df, pipeline, error = FALSE, native = TRUE)

# `pipeline` fails in dplyr, and fails alike on a tbl_gpu, eager and lazy, at the
# verb or at collect() (warnings are not compared). Returns dplyr's error.
expect_same_error_as_dplyr <- function(df, pipeline) {
  want <- suppressMessages(outcome_of(tibble::as_tibble(df), pipeline))$value
  expect_s3_class(want, "error")
  for (mode in c("eager", "lazy")) {
    got <- suppressMessages(outcome_of(tbl_gpu(df, lazy = mode == "lazy"), pipeline))$value
    expect_s3_class(got, "error")
    if (!inherits(got, "error")) next
    expect_identical(describe_error(got), describe_error(want), info = mode)
    expect_identical(class(got$parent), class(want$parent), info = mode)
  }
  invisible(want)
}

# --- transfers and files --------------------------------------------------------

# Sets the staging chunk size of GPU transfers until `env` exits. Returns the
# size it replaced.
local_chunk_bytes <- function(bytes, env = parent.frame()) {
  old <- gpu_transfer_set_chunk_bytes(bytes)
  withr::defer(gpu_transfer_set_chunk_bytes(old), envir = env)
  invisible(old)
}

# A CSV file of the bytes of `txt` (in UTF-8), deleted when `env` exits.
csv_file <- function(txt, env = parent.frame()) {
  f <- withr::local_tempfile(fileext = ".csv", .local_envir = env)
  writeBin(charToRaw(enc2utf8(txt)), f)
  f
}

# --- inst/binding/configure against fake prefixes -----------------------------
# configure runs in a scratch copy of the binding, against empty files in the
# places it looks: no GPU and no CUDA install needed.

cfg_file <- function(...) file.path(cuplyr_source_root(), "inst", "binding", ...)

cfg_skip <- function() {
  skip_on_os("windows")
  skip_if_no_source_tree()
  skip_if(Sys.which("bash") == "", "bash not available")
}

cfg_touch <- function(root, ...) {
  for (path in file.path(root, c(...))) {
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    file.create(path)
  }
}

cfg_script <- function(path, lines) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  writeLines(c("#!/usr/bin/env bash", lines), path)
  Sys.chmod(path, "0755")
}

# <root>/bin/nvcc, printing `says`.
cfg_nvcc <- function(root, says = "Cuda compilation tools, release 13.4, V13.4.0") {
  cfg_script(file.path(root, "bin", "nvcc"), sprintf("echo '%s'", says))
}

# The cudf (of c(major, minor, patch)) and rmm headers under <prefix>/include.
cfg_rapids_headers <- function(prefix, version = c(26, 10, 2)) {
  cfg_touch(prefix, "include/cudf/types.hpp", "include/rmm/rmm.hpp")
  writeLines(
    c("#pragma once",
      sprintf("#define CUDF_VERSION_%s %02d", c("MAJOR", "MINOR", "PATCH"), as.integer(version))),
    file.path(prefix, "include", "cudf", "version_config.hpp")
  )
}

# A conda/pixi environment: CUDA's headers under targets/, nvcc and all
# libraries at the top. `stub`, `nvcc`: with CUDA's libcuda stub, with nvcc.
cfg_conda_prefix <- function(root, version = c(26, 10, 2), stub = TRUE, nvcc = TRUE) {
  cfg_touch(root, "targets/x86_64-linux/include/cuda.h", "lib/libcudart.so",
            "lib/libcudf.so", "lib/librmm.so", "lib/libkvikio.so", "lib/librapids_logger.so")
  if (stub) cfg_touch(root, "targets/x86_64-linux/lib/stubs/libcuda.so")
  if (nvcc) cfg_nvcc(root)
  cfg_rapids_headers(root, version)
  root
}

# A pip-style prefix, <root>/site-packages/libcudf; the libraries libcudf needs
# are in sibling packages; `librmm` is librmm.so's directory in its package.
cfg_pip_prefix <- function(root, version = c(26, 10, 2), librmm = "lib64") {
  site <- file.path(root, "lib", "python3.12", "site-packages")
  cfg_rapids_headers(file.path(site, "libcudf"), version)
  cfg_touch(site, "libcudf/lib64/libcudf.so", file.path("librmm", librmm, "librmm.so"),
            "libkvikio/lib64/libkvikio.so", "rapids_logger/lib64/librapids_logger.so")
  file.path(site, "libcudf")
}

# What fetch-wheels --build lays out, without the files `omit`.
cfg_wheel_prefix <- function(root, version = c(26, 10, 2), omit = character()) {
  cfg_rapids_headers(root, version)
  cfg_touch(root, "include/rapids/cuda/stream_ref", "include/cuda_runtime_api.h",
            "lib/libcudf.so", "lib/librmm.so", "lib/libcudart.so.13")
  unlink(file.path(root, omit))
  root
}

# A system toolkit, everything under one CUDA_HOME, or part of one. `nvcc`: what
# nvcc prints, NULL for a toolkit without it.
cfg_cuda <- function(root, header = TRUE, nvcc = "Cuda compilation tools, release 13.4, V13.4.0",
                     cudart = TRUE, stub = TRUE) {
  dir.create(root, recursive = TRUE, showWarnings = FALSE)
  if (header) cfg_touch(root, "include/cuda.h")
  if (!is.null(nvcc)) cfg_nvcc(root, nvcc)
  if (cudart) cfg_touch(root, "lib64/libcudart.so")
  if (stub) cfg_touch(root, "lib64/stubs/libcuda.so")
  root
}

# Runs configure in `pkg` (default: a new scratch directory), with only the
# variables `env` set of those configure reads, and CUDA's stub allowed unless
# `stubs` is FALSE. `edit` changes the lines of Makevars.in; `seed` is the
# Makevars an earlier run left. Returns the exit status, what it printed, the
# lines of the generated Makevars (NULL: none) and its variables.
cfg_run <- function(env, pkg = NULL, edit = identity, seed = NULL, stubs = TRUE) {
  if (is.null(pkg)) pkg <- withr::local_tempdir("cfg-", .local_envir = parent.frame())
  dir.create(file.path(pkg, "src"), recursive = TRUE, showWarnings = FALSE)
  file.copy(cfg_file("configure"), pkg)
  template <- readLines(cfg_file("src", "Makevars.in"), warn = FALSE)
  writeLines(edit(template), file.path(pkg, "src", "Makevars.in"))
  makevars_file <- file.path(pkg, "src", "Makevars")
  if (!is.null(seed)) writeLines(seed, makevars_file)

  if (stubs) env <- c(env, CUPLYR_ALLOW_CUDA_STUBS = "1")
  unset <- c("CUPLYR_WHEEL_PREFIX", "CUDF_HOME", "CUDA_HOME", "CONDA_PREFIX", "RCPP_INCLUDE",
             "CUPLYR_FORCE_CUDA_STUBS", "CUPLYR_ALLOW_CUDA_STUBS", "CUPLYR_WERROR_DEPRECATED",
             "CUPLYR_CUDA_MIN_VERSION")
  args <- c(rbind("-u", unset), paste0(names(env), "=", env), "bash", "configure")
  stderr_file <- withr::local_tempfile()
  stdout <- withr::with_dir(pkg, suppressWarnings(
    system2("env", shQuote(args), stdout = TRUE, stderr = stderr_file)
  ))
  stderr <- readLines(stderr_file, warn = FALSE)

  makevars <- if (file.exists(makevars_file)) readLines(makevars_file, warn = FALSE)
  assigned <- grep("^[A-Za-z_][A-Za-z0-9_]*=", makevars, value = TRUE)
  list(
    status = attr(stdout, "status") %||% 0L,
    stdout = as.character(stdout),
    stderr = stderr,
    output = paste(c("--- stdout", stdout, "--- stderr", stderr), collapse = "\n"),
    makevars = makevars,
    vars = stats::setNames(sub("^[^=]*=", "", assigned), sub("=.*", "", assigned)),
    template = template
  )
}

# Makevars variables with their $(NAME) references filled in.
cfg_expand <- function(vars) {
  for (pass in 1:5) {
    for (name in names(vars)) {
      vars <- gsub(paste0("$(", name, ")"), vars[[name]], vars, fixed = TRUE)
    }
  }
  vars
}

# Every directory an (expanded) link line searches (-L) or records (-rpath).
cfg_link_dirs <- function(pkg_libs) {
  tokens <- strsplit(trimws(pkg_libs), "\\s+")[[1]]
  rpaths <- sub("^.*-rpath[,=]", "", grep("-rpath", tokens, value = TRUE))
  rpaths <- unlist(strsplit(rpaths, "[:,]"))
  list(L = sub("^-L", "", grep("^-L.", tokens, value = TRUE)), rpath = rpaths[nzchar(rpaths)])
}

cfg_same_dir <- function(a, b) {
  identical(normalizePath(a, mustWork = FALSE), normalizePath(b, mustWork = FALSE))
}

# --- wheel libraries ------------------------------------------------------------

fw_sha256 <- function(path) sub(" .*", "", system2("sha256sum", shQuote(path), stdout = TRUE)[[1]])

# The values of the dynamic-section entries `tag` (NEEDED, RPATH, ...) of `lib`.
fw_dyn_field <- function(lib, tag) {
  lines <- system2("readelf", c("-d", shQuote(lib)), stdout = TRUE, stderr = TRUE)
  sub(".*\\[(.*)\\].*", "\\1", grep(sprintf("(%s)", tag), lines, fixed = TRUE, value = TRUE))
}

# Each row of a prefix's inventory.tsv has the size and sha256 of its file.
# Returns the inventory.
fw_expect_inventory <- function(prefix) {
  inventory <- utils::read.delim(file.path(prefix, "inventory.tsv"), colClasses = "character")
  expect_true(all(c("file", "size", "sha256") %in% names(inventory)))
  expect_setequal(inventory$file, file.path("lib", list.files(file.path(prefix, "lib"))))
  for (i in seq_len(nrow(inventory))) {
    path <- file.path(prefix, inventory$file[[i]])
    expect_identical(inventory$sha256[[i]], fw_sha256(path), info = path)
    expect_identical(as.numeric(inventory$size[[i]]), as.numeric(file.size(path)), info = path)
  }
  inventory
}
