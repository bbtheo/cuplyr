# check_cuda_toolkit() in a conda environment. (The installer's conda and pixi
# paths were removed in 0.3.0, #280.)

test_that("check_cuda_toolkit() finds nvcc in a conda environment", {
  skip_on_os("windows")
  prefix <- withr::local_tempdir("conda-env-")
  dir.create(file.path(prefix, "bin"))
  nvcc <- file.path(prefix, "bin", "nvcc")
  writeLines(
    c("#!/bin/sh", "echo 'Cuda compilation tools, release 12.9, V12.9.86'"),
    nvcc
  )
  Sys.chmod(nvcc, "0755")
  withr::local_envvar(CUDA_HOME = NA, CONDA_PREFIX = prefix, PATH = "/usr/bin:/bin")
  # a session on the managed runtime skips the toolkit check (#180)
  local_mocked_bindings(cuplyr_backend_state = function(load = FALSE) list(source = NA_character_))

  res <- check_cuda_toolkit()

  expect_true(res$ok, info = res$message)
  expect_equal(res$value, "12.9")
  expect_match(res$message, prefix, fixed = TRUE)
})
