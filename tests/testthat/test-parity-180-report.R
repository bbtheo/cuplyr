# In this session, cuplyr_backend_info(), check_deps(), verify_installation()
# and diagnostics() say which binding was chosen and why, and diagnostics()
# reads the libcudf version of a managed runtime (which ships no headers) from
# the lock. The loading cases are in test-parity-180-load.R. The first four
# tests run on the development build (CUPLYR_BINDING) and, under
# tools/runtime-check, assert the managed binding in the cache
# (binding_under_test()).

test_that("cuplyr_backend_info() names where the loaded binding came from", {
  skip_if_no_gpu()
  b <- binding_under_test()
  info <- cuplyr_backend_info()
  expect_identical(info$binding_source, b$source)
  expect_identical(info$loaded_binding, b$path)
  expect_true(is.na(info$binding_error))
  out <- paste(utils::capture.output(print(info)), collapse = "\n")
  expect_match(out, b$source, fixed = TRUE)
  expect_match(out, b$path, fixed = TRUE)
})

test_that("check_deps() has a GPU binding check that names the source and the file", {
  skip_if_no_gpu()
  b <- binding_under_test()
  out <- utils::capture.output(res <- check_deps())
  binding <- Filter(function(ch) grepl("binding", ch$name, ignore.case = TRUE), res$checks)
  expect_length(binding, 1L)
  if (length(binding) == 1L) {
    expect_true(isTRUE(binding[[1]]$ok))
    expect_match(binding[[1]]$message, b$source, fixed = TRUE)
    expect_match(binding[[1]]$message, b$path, fixed = TRUE)
  }
  expect_match(paste(out, collapse = "\n"), b$source, fixed = TRUE)
})

test_that("verify_installation() reports the binding it checked", {
  skip_if_no_gpu()
  b <- binding_under_test()
  out <- utils::capture.output(res <- verify_installation())
  expect_identical(res$binding_source, b$source)
  expect_match(paste(out, collapse = "\n"), b$source, fixed = TRUE)
})

test_that("diagnostics() shows which binding is loaded and why", {
  skip_if_no_gpu()
  b <- binding_under_test()
  out <- utils::capture.output(info <- diagnostics(redact = FALSE))
  text <- paste(out, collapse = "\n")
  expect_match(text, b$source, fixed = TRUE)
  expect_match(text, b$path, fixed = TRUE)
  expect_identical(info$binding_source, b$source)
})

test_that("diagnostics() takes the libcudf version of a managed runtime from the lock", {
  m <- p180_managed(empty_libs = "libcudf.so")
  # no rows, as in the package's own binding.tsv
  binding_tsv <- file.path(m$lock_dir, "binding.tsv")
  writeLines(readLines(binding_tsv)[[1L]], binding_tsv)
  withr::local_envvar(CUPLYR_CACHE_DIR = m$cache)
  local_mocked_bindings(
    cuplyr_runtime_lock_dir = function() m$lock_dir,
    cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.28"),
    loaded_libcudf_path = function(...) file.path(m$runtime, "lib", "libcudf.so")
  )

  utils::capture.output(info <- diagnostics(redact = FALSE))

  expect_identical(info$libcudf_loaded_version, "26.10.2")
})

test_that("diagnostics()$binding_source is the binding in use, else the one the next load would use, else NA", {
  skip_if_no_gpu()
  state <- function(source) {
    function(load = FALSE) {
      list(loaded = FALSE, source = source, path = NA_character_, problem = NA_character_,
           class = NA_character_)
    }
  }
  run <- function() {
    out <- NULL
    utils::capture.output(suppressWarnings(out <- diagnostics(redact = FALSE)))
    out
  }
  local_mocked_bindings(cuplyr_backend_state = state("managed"))
  expect_identical(run()$binding_source, "managed")
  local_mocked_bindings(cuplyr_backend_state = state(NA_character_))
  expect_true(is.na(run()$binding_source))
  # the roxygen source exists only in a source checkout (not under R CMD check)
  src <- test_path("..", "..", "R", "diagnostics.R")
  skip_if_not(file.exists(src), "package source not available")
  doc <- paste(readLines(src), collapse = "\n")
  expect_match(doc, "the one the next load would use", fixed = TRUE)
})
