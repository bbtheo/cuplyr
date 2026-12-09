# Acceptance tests for #180, in this session: cuplyr_backend_info(),
# check_deps(), verify_installation() and diagnostics() say which binding was
# chosen and why, and diagnostics() reads the libcudf version of a managed
# runtime (which ships no headers) from the lock. The loading cases themselves
# are in test-parity-180-load.R. The four report tests run on the development
# build (CUPLYR_BINDING) and, under tools/runtime-check, assert the managed
# binding in the cache instead of skipping (binding_under_test()).

p180r_minor <- function() {
  v <- getRversion()
  paste(v$major, v$minor, sep = ".")
}

test_that("cuplyr_backend_info() names where the loaded binding came from", {
  skip_if_no_gpu()
  b <- binding_under_test()
  info <- cuplyr_backend_info()
  expect_identical(info$binding_source, b$source)
  expect_identical(normalizePath(info$loaded_binding), b$path)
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
  dir <- withr::local_tempdir("p180r-")
  lock_dir <- file.path(dir, "lock")
  dir.create(lock_dir)
  writeLines(c("Schema: 1", "RAPIDS: 26.10.2", "CUDA: 13.3", "Minimum-Driver: 580.65.06",
               "Minimum-glibc: 2.28", "Platforms: linux-x86_64"),
             file.path(lock_dir, "runtime.dcf"))
  hex <- function(ch) strrep(ch, 64L)
  rows <- data.frame(
    role = c("runtime", "runtime"), component = c("libcudf", "librmm"),
    package = c("libcudf-cu13", "librmm-cu13"), version = c("26.10.2", "26.10.0"),
    filename = c("libcudf.whl", "librmm.whl"),
    url = c("file:///nonexistent/libcudf.whl", "file:///nonexistent/librmm.whl"),
    size = c("1", "1"), sha256 = c(hex("a"), hex("b")),
    members = c(paste0("libcudf/lib64/libcudf.so=", hex("c")),
                paste0("librmm/lib64/librmm.so=", hex("d"))),
    stringsAsFactors = FALSE
  )
  utils::write.table(rows, file.path(lock_dir, "linux-x86_64.tsv"), sep = "\t", quote = FALSE,
                     row.names = FALSE)
  writeLines(paste(c("platform", "r_version", "cuplyr_version", "source_sha256", "runtime_id",
                     "filename", "url", "size", "sha256", "members"), collapse = "\t"),
             file.path(lock_dir, "binding.tsv"))
  cache <- file.path(dir, "cache")
  withr::local_envvar(CUPLYR_CACHE_DIR = cache)
  local_mocked_bindings(cuplyr_runtime_lock_dir = function() lock_dir)
  local_mocked_bindings(cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.28"))
  lock <- cuplyr_runtime_lock(lock_dir, "linux-x86_64")
  lib <- file.path(cuplyr_runtime_dir(cuplyr_cache_dir(), lock), "lib")
  dir.create(lib, recursive = TRUE)
  writeLines("cuplyr runtime", file.path(dirname(lib), "COMPLETE"))
  so <- file.path(lib, "libcudf.so")
  writeLines("", so)
  local_mocked_bindings(loaded_libcudf_path = function(...) so)

  utils::capture.output(info <- diagnostics(redact = FALSE))

  expect_identical(info$libcudf_loaded_version, "26.10.2")
})
