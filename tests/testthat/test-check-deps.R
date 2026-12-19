test_that("check_deps() returns expected structure", {
  result <- check_deps(verbose = FALSE)

  expect_type(result, "list")
  expect_true("ok" %in% names(result))
  expect_true("checks" %in% names(result))
  expect_type(result$ok, "logical")

  # Each check has required fields
  for (check in result$checks) {
    expect_true(all(c("ok", "name", "value", "message") %in% names(check)))
    expect_type(check$name, "character")
    expect_type(check$message, "character")
  }
})

test_that("check_deps() has all expected checks", {
  result <- check_deps()

  expected_checks <- c("driver", "cuda", "cudf", "r_version", "r_packages", "gpu")
  expect_true(all(expected_checks %in% names(result$checks)))
})

test_that("check_deps(format = 'json') produces valid JSON structure", {
  json_output <- capture.output(check_deps(format = "json"))
  json_str <- paste(json_output, collapse = "\n")

  # Basic JSON structure checks

  expect_true(grepl("^\\{", json_str))
  expect_true(grepl("\"ok\":", json_str))
  expect_true(grepl("\"checks\":", json_str))
})

test_that("R version check works correctly", {
  result <- check_deps()
  r_check <- result$checks$r_version

  expect_true(r_check$ok)
  expect_equal(r_check$value, as.character(getRversion()))
})

test_that("R packages check finds installed packages", {
  result <- check_deps()
  pkg_check <- result$checks$r_packages

  # Since we're running tests, all required packages must be installed
  expect_true(pkg_check$ok)
})

test_that("check_deps() GPU access works when cuplyr is loaded", {
  skip_if_no_gpu()

  result <- check_deps()
  expect_true(result$checks$gpu$ok)
})

test_that("check_deps() treats skipped GPU check as non-fatal", {
  make_check <- function(ok, name, message = "ok") {
    list(ok = ok, name = name, value = "test", message = message)
  }

  # a loaded binding (so the GPU access check runs and needs no toolkit), and a
  # GPU access check that reports itself skipped
  testthat::local_mocked_bindings(
    cuplyr_backend_state = function(load = FALSE) list(loaded = TRUE, source = "package"),
    check_nvidia_driver = function() make_check(TRUE, "NVIDIA Driver"),
    check_libcudf = function(...) make_check(TRUE, "libcudf"),
    check_r_version = function() make_check(TRUE, "R Version"),
    check_r_packages = function() make_check(TRUE, "R Packages"),
    check_gpu_binding = function() make_check(TRUE, "GPU binding"),
    check_gpu_access = function() make_check(NA, "GPU Access", "cuplyr not yet installed (skipped)")
  )

  result <- suppressMessages(check_deps(verbose = FALSE))
  expect_true(result$ok)
  expect_true(is.na(result$checks$gpu$ok))
  expect_identical(result$checks$gpu$message, "cuplyr not yet installed (skipped)")
  # with the source-build checks asked for, a toolkit found still leaves it ok
  testthat::local_mocked_bindings(check_build_toolkit = function() make_check(TRUE, "CUDA Toolkit"))
  result <- suppressMessages(check_deps(verbose = FALSE, source = TRUE))
  expect_true(result$ok)
  expect_true(isTRUE(result$checks$cuda$ok))
  expect_true(is.na(result$checks$gpu$ok))
})

test_that("CUDA version helpers enforce minimum version", {
  expect_equal(
    parse_cuda_release_version("Cuda compilation tools, release 12.1, V12.1.105"),
    "12.1"
  )
  expect_false(is_cuda_version_supported("12.1", required = "12.2"))
  expect_true(is_cuda_version_supported("12.2", required = "12.2"))
  expect_true(is_cuda_version_supported("13.0", required = "12.2"))
})

test_that("check_libcudf() requires shared library presence", {
  tmp <- tempfile("cuplyr-cudf-")
  dir.create(file.path(tmp, "include", "cudf"), recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp, recursive = TRUE, force = TRUE), add = TRUE)

  file.create(file.path(tmp, "include", "cudf", "types.hpp"))

  result <- check_libcudf(search_paths = tmp)
  expect_false(result$ok)
  expect_match(result$message, "libcudf", ignore.case = TRUE)
})

test_that("check_libcudf() succeeds when headers and library exist", {
  tmp <- tempfile("cuplyr-cudf-")
  dir.create(file.path(tmp, "include", "cudf"), recursive = TRUE, showWarnings = FALSE)
  dir.create(file.path(tmp, "lib"), recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp, recursive = TRUE, force = TRUE), add = TRUE)

  file.create(file.path(tmp, "include", "cudf", "types.hpp"))
  file.create(file.path(tmp, "lib", "libcudf.so"))

  result <- check_libcudf(search_paths = tmp)
  expect_true(result$ok)
})

test_that("deps_to_json() escapes special characters correctly", {
  # Create a check result with special characters in message
  result <- list(
    ok = TRUE,
    checks = list(
      test = list(
        ok = TRUE,
        name = "Test Check",
        value = "test\"value\\with\nspecial\tchars",
        message = "Message with \"quotes\" and\nnewlines\tand\\backslashes"
      )
    )
  )

  json_str <- deps_to_json(result)

  # Should contain properly escaped sequences
  expect_match(json_str, '\\\\"quotes\\\\"', fixed = FALSE)
  expect_match(json_str, '\\\\n', fixed = FALSE)
  expect_match(json_str, '\\\\t', fixed = FALSE)
  expect_match(json_str, '\\\\\\\\', fixed = FALSE)

  # Should be valid JSON structure
  expect_match(json_str, '\\{\\s*"ok":\\s*true')
  expect_match(json_str, '"checks":\\s*\\{')
})
