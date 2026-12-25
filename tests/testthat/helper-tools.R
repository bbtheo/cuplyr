# The scripts of tools/ and bench/, driven or read by tests. Neither is in the built package.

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

# A path in tools/; skips where tools/ is absent (it is not in the built package).
repo_tool <- function(...) {
  dir <- normalizePath(testthat::test_path("..", "..", "tools"), mustWork = FALSE)
  if (!dir.exists(dir)) {
    testthat::skip("tools/ is not present (build-ignored); the test needs a checkout")
  }
  file.path(dir, ...)
}

# The functions of tools/<name>, read once.
repo_tool_cache <- new.env(parent = emptyenv())

repo_tool_lib <- function(name) {
  path <- repo_tool(name)
  if (is.null(repo_tool_cache[[name]])) {
    env <- new.env(parent = globalenv())
    sys.source(path, envir = env)
    repo_tool_cache[[name]] <- env
  }
  repo_tool_cache[[name]]
}
