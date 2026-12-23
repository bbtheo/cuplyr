# Helpers for tests of two-table verbs and for checks that run in both modes.

# `df` as the other table of a verb on `d`: a tbl_gpu in `d`'s mode when `d` is
# a tbl_gpu, else a tibble. For pipelines given to expect_same_as_dplyr().
like_table <- function(d, df) {
  if (!is_tbl_gpu(d)) {
    return(tibble::as_tibble(df))
  }
  tbl_gpu(df, lazy = identical(d$exec_mode, "lazy"))
}

# expect_same_as_dplyr() on an eager and on a lazy table.
expect_same_both_modes <- function(df, pipeline, ...) {
  expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

# `join_fn(x, y, ...)` on two eager and on two lazy GPU tables gives dplyr's
# result on the plain data frames: names, values and row order. `arrange_by`
# sorts both sides first, where the row order is not under test.
expect_join_same <- function(left_df, right_df, join_fn, ..., arrange_by = NULL,
                             info = NULL) {
  normalize <- function(df) {
    df <- as.data.frame(df)
    if (!is.null(arrange_by)) {
      ord <- do.call(order, c(as.list(df[arrange_by]), list(na.last = TRUE)))
      df <- df[ord, , drop = FALSE]
      rownames(df) <- NULL
    }
    df
  }
  expected <- normalize(join_fn(left_df, right_df, ...))
  for (lazy in c(FALSE, TRUE)) {
    got <- join_fn(tbl_gpu(left_df, lazy = lazy), tbl_gpu(right_df, lazy = lazy), ...)
    expect_equal(
      normalize(collect(got)), expected,
      info = paste(c(info, if (lazy) "lazy" else "eager"), collapse = ", ")
    )
  }
  invisible(expected)
}

# expect_same_both_modes() with every CPU fallback turned into an error.
expect_native_both_modes <- function(df, pipeline, ...) {
  withr::local_options(cuplyr.fallback = "error")
  expect_same_both_modes(df, pipeline, ...)
}

# A pipeline of the five common verbs, and its input, for the lazy-plan and
# timing tests.
pipeline5 <- function(d) {
  d |>
    filter(x > 0.1) |>
    mutate(z = x * y + w) |>
    group_by(g) |>
    summarise(m = mean(z), n = n()) |>
    arrange(desc(m))
}

pipeline5_df <- function(n) {
  set.seed(1)
  data.frame(g = sample.int(100L, n, TRUE), x = runif(n), y = runif(n), w = rnorm(n))
}

# The expect_no_perf_regression() call of the perf gate with this id, which
# must be there exactly once.
perf_gate_call <- function(id) {
  found <- list()
  walk <- function(e) {
    if (is.call(e)) {
      if (identical(e[[1]], as.name("expect_no_perf_regression"))) {
        found[[length(found) + 1L]] <<- e
      }
      for (a in as.list(e)[-1]) if (!missing(a)) walk(a)
    }
  }
  for (e in parse(test_path("test-perf-regression.R"), keep.source = FALSE)) walk(e)
  ids <- vapply(found, function(cl) as.character(cl[[2]]), character(1))
  expect_identical(sum(ids == id), 1L, info = id)
  expect_false(anyDuplicated(ids) > 0L)
  found[[match(id, ids)]]
}

# --- tools/run-tests.R driven on fixture directories -------------------------

skip_if_no_runner <- function() {
  skip_if_no_gpu()
  root <- cuplyr_source_root()
  skip_if(
    is.null(root) || !file.exists(file.path(root, "tools", "run-tests.R")) ||
      !dir.exists(file.path(root, "inst", "binding", "src")),
    "source tree not available in this test context"
  )
}

# The planning and reporting functions of tools/run-tests-lib.R.
runner_lib <- function(root = cuplyr_source_root()) {
  e <- new.env(parent = globalenv())
  sys.source(file.path(root, "tools", "run-tests-lib.R"), envir = e)
  e
}

# `Rscript tools/run-tests.R <args>` from `root`: list(status, output). The
# child holds only a CUDA context, not a memory pool, unless `env` says so.
run_test_runner <- function(args, env = character(), root = cuplyr_source_root()) {
  # A runner without the sharding library would ignore --dir and run the real
  # suite: this fails first.
  runner_lib(root)
  gpu_free_for_child()
  vars <- c(CUPLYR_MEMORY_POOL = "0")
  vars[names(env)] <- env
  out <- withr::with_dir(root, withr::with_envvar(
    vars,
    suppressWarnings(system2(file.path(R.home("bin"), "Rscript"),
                             c("tools/run-tests.R", args), stdout = TRUE, stderr = TRUE))
  ))
  list(status = as.integer(attr(out, "status") %||% 0L), output = as.character(out))
}

# A result file as written: every column as text, NA not interpreted.
read_result_tsv <- function(path) {
  utils::read.delim(path, sep = "\t", quote = "", stringsAsFactors = FALSE,
                    colClasses = "character", na.strings = character())
}

write_durations <- function(path, seconds) {
  utils::write.table(data.frame(file = names(seconds), seconds = unname(seconds)), path,
                     sep = "\t", quote = FALSE, row.names = FALSE)
}

# --- the release tools (tools/binding/, tools/runtime-check) -----------------

release_source_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, ".github")) ||
      !dir.exists(file.path(root, "tools", "binding"))) {
    testthat::skip("not in a source checkout; .github/ and tools/ are not shipped")
  }
  normalizePath(root)
}

skip_unless_linux_with <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) {
    skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
  }
}

# A 64-digit stand-in for a sha256.
fake_sha256 <- function(ch) strrep(ch, 64L)

sha256_of <- function(path) sub(" .*$", "", system2("sha256sum", shQuote(path), stdout = TRUE)[[1L]])

# A bash command line: list(status, stdout, stderr). `env`: "NAME=value" strings.
run_bash <- function(cmd, env = character(), dir = NULL) {
  out <- tempfile("bash-out-")
  err <- tempfile("bash-err-")
  full <- paste(c(if (!is.null(dir)) paste("cd", shQuote(dir), "&&"), "umask 022;", env, cmd),
                collapse = " ")
  status <- suppressWarnings(system2("bash", c("-c", shQuote(full)), stdout = out, stderr = err))
  list(status = as.integer(status),
       stdout = readLines(out, warn = FALSE),
       stderr = paste(readLines(err, warn = FALSE), collapse = "\n"))
}

# The same for a script of tools/binding/.
run_binding_script <- function(name, args = character(), env = character()) {
  path <- file.path(release_source_root(), "tools", "binding", name)
  if (!file.exists(path)) stop("tools/binding/", name, " does not exist", call. = FALSE)
  run_bash(paste("exec bash", shQuote(path), paste(vapply(args, shQuote, ""), collapse = " ")), env = env)
}

# The R code of a helper tools/runtime-check writes into DIR/r/ (a quoted heredoc).
runtime_check_heredoc <- function(name) {
  lines <- readLines(file.path(release_source_root(), "tools", "runtime-check"), warn = FALSE)
  start <- which(lines == sprintf("  cat > \"$out/r/%s\" <<'R'", name))
  expect_length(start, 1L)
  end <- start + which(lines[-seq_len(start)] == "R")[[1L]]
  lines[(start + 1L):(end - 1L)]
}

# mapped_outside_cache() as managed.R defines it, evaluated on its own.
runtime_check_mapped_outside_cache <- function() {
  code <- parse(text = runtime_check_heredoc("managed.R"), keep.source = FALSE)
  def <- Filter(function(e) {
    is.call(e) && identical(e[[1L]], as.name("<-")) && identical(e[[2L]], as.name("mapped_outside_cache"))
  }, as.list(code))
  expect_length(def, 1L)
  env <- new.env(parent = baseenv())
  eval(def[[1L]], env)
  env$mapped_outside_cache
}

# --- the benchmarks (bench/, not shipped) ------------------------------------

bench_source_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION"))) {
    testthat::skip("not in a source checkout; bench/ is not shipped")
  }
  normalizePath(root, mustWork = TRUE)
}

# The functions of bench/memory-resource-lib.R.
memory_bench_lib <- function() {
  path <- file.path(bench_source_root(), "bench", "memory-resource-lib.R")
  testthat::expect_true(file.exists(path), label = "bench/memory-resource-lib.R exists")
  if (!file.exists(path)) testthat::skip("bench/memory-resource-lib.R missing (failure recorded)")
  e <- new.env(parent = globalenv())
  sys.source(path, envir = e)
  testthat::expect_true(is.function(e$mr_read_csv), label = "mr_read_csv() is defined")
  testthat::expect_true(is.function(e$mr_append_csv), label = "mr_append_csv() is defined")
  e
}

# The benchmark's children allocate from the device, not from this process's
# resource, which caches what earlier tests freed: hand it back first
# (gpu_free_for_child(), helper-memory.R, returns the device's free bytes then).
# The message starts like skip_if_insufficient_gpu_memory()'s, so a skip next to
# the suite's parallel shards counts as an error rather than vanishing.
skip_unless_bench_child_fits <- function(bytes) {
  skip_if_no_gpu()
  skip_if_not_installed("callr")
  free <- gpu_free_for_child()
  if (is.na(free) || free < bytes) {
    skip(sprintf("Insufficient GPU memory: need %.1f GB free on the device for a child, have %.1f GB",
                 bytes / 1e9, free / 1e9))
  }
}

# --- fake CUDA toolkits and libcudf prefixes (check_deps(), source builds) ----

touch_file <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

stub_nvcc <- function(dir, release = "13.0") {
  nvcc <- file.path(dir, "bin", "nvcc")
  touch_file(nvcc)
  writeLines(c("#!/bin/sh", sprintf("echo 'Cuda compilation tools, release %s, V%s.88'", release, release)),
             nvcc)
  Sys.chmod(nvcc, "0755")
}

# A CUDA toolkit at `dir`: `layout` "system" (include/cuda.h) or "conda" (cuda.h
# only under targets/, where configure doesn't look for it in CUDA_HOME).
fake_toolkit <- function(dir, release = "13.0", layout = c("system", "conda")) {
  layout <- match.arg(layout)
  stub_nvcc(dir, release)
  include <- if (layout == "system") "include" else file.path("targets", "x86_64-linux", "include")
  touch_file(file.path(dir, include, "cuda.h"))
  normalizePath(dir)
}

# A libcudf prefix at `dir`: headers of libcudf `version` (NULL: no version
# header) unless `headers` is FALSE, and libcudf.so in `lib` (NULL: none).
fake_cudf <- function(dir, version = "26.10.0", lib = "lib", headers = TRUE) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  if (headers) {
    touch_file(file.path(dir, "include", "cudf", "types.hpp"))
    if (!is.null(version)) {
      v <- strsplit(version, ".", fixed = TRUE)[[1]]
      writeLines(c("#pragma once", sprintf("#define CUDF_VERSION_%s %s", c("MAJOR", "MINOR", "PATCH"), v)),
                 file.path(dir, "include", "cudf", "version_config.hpp"))
    }
  }
  if (!is.null(lib)) touch_file(file.path(dir, lib, "libcudf.so"))
  normalizePath(dir)
}

# pip's layout in a Python packages directory `site`: libcudf/{include,lib64},
# the other RAPIDS wheels, the NVIDIA wheels under nvidia/ and the wheel's
# .dist-info. Returns the libcudf directory.
fake_pip_cudf <- function(site, dist_info = TRUE) {
  prefix <- fake_cudf(file.path(site, "libcudf"), lib = "lib64")
  for (f in c("librmm/lib64/librmm.so", "librmm/include/rmm/device_buffer.hpp",
              "libkvikio/lib64/libkvikio.so", "rapids_logger/lib64/librapids_logger.so",
              "nvidia/libnvcomp/lib64/libnvcomp.so.5", "nvidia/cu13/lib/libnvrtc.so.13",
              "nvidia/cu13/lib/libnvJitLink.so.13",
              if (dist_info) "libcudf_cu13-26.10.0.dist-info/METADATA")) {
    touch_file(file.path(site, f))
  }
  prefix
}

# Characters a path can't have in src/Makevars (a space is the other one).
makevars_metacharacters <- c("$", "#", ":", ",", "'", "\"", "&", "|", ";", "(", "*", "=", "%", "\\")

skip_unless_configure <- function() {
  skip_on_os("windows")
  skip_if_no_source_tree()
  binding <- file.path(cuplyr_source_root(), "inst", "binding")
  skip_if_not(all(file.exists(file.path(binding, c("configure", "src/Makevars.in")))),
              "configure not available")
  skip_if(Sys.which("bash") == "", "bash not available")
}

# Runs the binding's configure in a scratch copy, where its only output
# (src/Makevars) goes, with `env` (NAME=value) and every other variable it reads
# unset. Returns the status, both streams and the lines of Makevars (NULL when
# none was written).
run_binding_configure <- function(env) {
  pkg <- withr::local_tempdir("configure-")
  dir.create(file.path(pkg, "src"))
  binding <- file.path(cuplyr_source_root(), "inst", "binding")
  file.copy(file.path(binding, "configure"), pkg)
  file.copy(file.path(binding, "src", "Makevars.in"), file.path(pkg, "src"))
  out <- file.path(pkg, "stdout")
  err <- file.path(pkg, "stderr")
  unset <- c("CUPLYR_WHEEL_PREFIX", "CUDF_HOME", "CUDA_HOME", "CONDA_PREFIX", "CUPLYR_FORCE_CUDA_STUBS",
             "CUPLYR_ALLOW_CUDA_STUBS", "CUPLYR_WERROR_DEPRECATED", "RCPP_INCLUDE", "CUPLYR_CUDA_MIN_VERSION")
  args <- c(rbind("-u", unset), env, "bash", "configure")
  status <- withr::with_dir(pkg, suppressWarnings(system2("env", shQuote(args), stdout = out, stderr = err)))
  makevars <- file.path(pkg, "src", "Makevars")
  stdout <- readLines(out, warn = FALSE)
  stderr <- readLines(err, warn = FALSE)
  list(
    status = as.integer(status),
    stdout = stdout,
    stderr = paste(stderr, collapse = "\n"),
    output = paste(c("--- stdout", stdout, "--- stderr", stderr), collapse = "\n"),
    makevars = if (file.exists(makevars)) readLines(makevars, warn = FALSE)
  )
}

# --- print(), format() and glimpse() -----------------------------------------

# expect_snapshot() skips itself unless NOT_CRAN is set, which the tools/ runners
# don't do.
local_snapshots_on <- function(env = parent.frame()) {
  withr::local_envvar(NOT_CRAN = "true", .local_envir = env)
}

# Every column type, with NA, quotes, a tab and a non-syntactic name.
preview_df <- function() {
  tibble::tibble(
    d = c(1.5, 2, NA, 3, NaN, -4.25, 10, 0.5, 7, 8, 9, 11),
    i = c(1:11, NA),
    s = c("a", NA, "NA", "say \"hi\"", "a\tb", strrep("long", 8), letters[1:6]),
    l = c(TRUE, NA, FALSE, rep(TRUE, 9)),
    dt = as.Date("2024-01-01") + c(0:10, NA),
    ts = as.POSIXct("2024-01-01 10:00:00", tz = "America/New_York") + 3600 * c(0:10, NA),
    f = factor(c("x", NA, "y", rep("x", 9)), levels = c("y", "x", "z")),
    o = factor(rep(c("lo", "hi"), 6), levels = c("lo", "hi"), ordered = TRUE),
    `a b` = 12:1
  )
}

preview_wide_df <- function() {
  tibble::as_tibble(stats::setNames(
    lapply(1:30, function(k) seq(k + 0.25, by = 1000.5, length.out = 12)),
    paste0("column_", 1:30)
  ))
}

# Tables with NA, empty and duplicated names. NA and empty names come back from
# collect() as "": the preview shows what collect() returns.
preview_odd_names <- function() {
  na <- data.frame(a = c(1.5, 2), b = 1:2)
  names(na) <- c(NA, "b")
  empty <- data.frame(a = c(1.5, 2), b = 1:2)
  names(empty) <- c("", "b")
  dup <- tibble::as_tibble(data.frame(a = c(1.5, 2), a = 1:2, check.names = FALSE),
                           .name_repair = "minimal")
  list(na = na, empty = empty, dup = dup)
}

# Rows each transfer from the GPU returned (`rows` of the result), recorded
# through the native calls.
local_transfer_log <- function(env = parent.frame()) {
  log <- new.env()
  log$rows <- integer()
  logged <- function(real, columns = identity) {
    force(real)
    function(...) {
      res <- real(...)
      log$rows <- c(log$rows, max(lengths(columns(res)), 0L))
      res
    }
  }
  testthat::local_mocked_bindings(
    gpu_head = logged(gpu_head),
    gpu_collect = logged(gpu_collect),
    gpu_collect_slice = logged(gpu_collect_slice),
    # the group data (keys pointer, offsets, row permutation)
    gpu_group_info = logged(gpu_group_info, function(res) res[c("offsets", "perm")]),
    .package = "cuplyr",
    .env = env
  )
  log
}
