# Which CUDA toolkit and libcudf configure picks, run against fake prefixes in a
# scratch copy (cfg_*() in helper-cleanup-t6.R).

test_that("configure finds CUDA split across a conda environment", {
  cfg_skip()
  prefix <- cfg_conda_prefix(withr::local_tempdir("conda-env-"))

  res <- cfg_run(c(CONDA_PREFIX = prefix))

  expect_equal(res$status, 0L, info = res$output)
  expect_equal(
    res$vars[["CUDA_INCLUDE"]],
    file.path(prefix, "targets", "x86_64-linux", "include"),
    info = res$output
  )
  expect_equal(res$vars[["CUDA_RUNTIME_LIB"]], file.path(prefix, "lib"))
  expect_match(res$vars[["PKG_CPPFLAGS"]], "-I$(CUDA_INCLUDE)", fixed = TRUE)
})

test_that("configure prefers the conda toolkit over a system one", {
  cfg_skip()
  skip_if_not(
    any(file.exists(file.path(c("/usr/local/cuda", "/opt/cuda"), "include", "cuda.h"))),
    message = "no system CUDA toolkit to compete with"
  )
  prefix <- cfg_conda_prefix(withr::local_tempdir("conda-env-"))

  res <- cfg_run(c(CONDA_PREFIX = prefix))

  expect_equal(res$status, 0L, info = res$output)
  expect_equal(res$vars[["CUDA_HOME"]], prefix, info = res$output)
})

test_that("an explicit CUDA_HOME wins over the conda toolkit", {
  cfg_skip()
  prefix <- cfg_conda_prefix(withr::local_tempdir("conda-env-"))
  system_cuda <- cfg_cuda(withr::local_tempdir("system-cuda-"))

  res <- cfg_run(c(CONDA_PREFIX = prefix, CUDA_HOME = system_cuda))

  expect_equal(res$status, 0L, info = res$output)
  expect_equal(res$vars[["CUDA_HOME"]], system_cuda, info = res$output)
  expect_equal(res$vars[["CUDA_INCLUDE"]], file.path(system_cuda, "include"))
})

# --- the note on CUDF_HOME after an unsupported libcudf (#61) -------------------
# It appears only when CUDF_HOME supplied the rejected prefix and that prefix is
# not the active conda env. test-parity-61-version-bounds.R has the other layouts.

# The standard error after its first ERROR line.
after_error <- function(res) {
  at <- grep("^ERROR", res$stderr)
  if (length(at) == 0L) return("")
  paste(res$stderr[-seq_len(at[[1]])], collapse = "\n")
}

test_that("a pip-layout CUDF_HOME that supplied the rejected libcudf gets the note", {
  cfg_skip()
  env <- cfg_conda_prefix(withr::local_tempdir("conda-env-"))
  pip_env <- cfg_conda_prefix(withr::local_tempdir("pip-env-"), version = c(25, 12, 0))
  cudf_home <- file.path(pip_env, "lib", "python3.12", "site-packages", "libcudf")
  dir.create(cudf_home, recursive = TRUE)

  res <- cfg_run(c(CONDA_PREFIX = env, CUDF_HOME = cudf_home))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, paste0("Found libcudf at: ", pip_env), fixed = TRUE)
  expect_match(after_error(res), paste0("CUDF_HOME=", cudf_home), fixed = TRUE)
})

test_that("CUDF_HOME naming the active env with a trailing slash gets no note", {
  cfg_skip()
  env <- cfg_conda_prefix(withr::local_tempdir("conda-env-"), version = c(25, 12, 0))
  cudf_home <- paste0(env, "/")

  res <- cfg_run(c(CONDA_PREFIX = env, CUDF_HOME = cudf_home))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "25.12", fixed = TRUE)
  expect_no_match(after_error(res), paste0("CUDF_HOME=", cudf_home), fixed = TRUE)
})
