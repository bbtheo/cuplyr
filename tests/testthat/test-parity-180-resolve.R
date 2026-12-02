# #180: choosing a binding without loading it (cuplyr_resolve_binding()), the
# conflict check and the version helpers. No GPU and no child process: the
# session's own binding stays as it is, and the seams (lock directory, platform,
# package binding) are mocked. The loading cases are in test-parity-180-load.R.

p180s_minor <- function() {
  v <- getRversion()
  paste(v$major, v$minor, sep = ".")
}

# A lock directory with a 400 MB runtime and a 35 MB binding for this R minor.
p180s_lock <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p180s-lock-", .local_envir = env)
  hex <- function(ch) strrep(ch, 64L)
  writeLines(c("Schema: 1", "RAPIDS: 26.10.2", "CUDA: 13.3", "Minimum-Driver: 580.65.06",
               "Minimum-glibc: 2.28", "Platforms: linux-x86_64"),
             file.path(dir, "runtime.dcf"))
  utils::write.table(
    data.frame(role = "runtime", component = "cudf", package = "libcudf-cu13",
               version = "26.10.2", filename = "libcudf.whl", url = "file:///nonexistent/a.whl",
               size = "400000000", sha256 = hex("a"),
               members = paste0("libcudf/lib64/libcudf.so=", hex("b")), stringsAsFactors = FALSE),
    file.path(dir, "linux-x86_64.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  utils::write.table(
    data.frame(platform = "linux-x86_64", r_version = p180s_minor(),
               cuplyr_version = "0.0.0", source_sha256 = cuplyr_source_hash(),
               filename = "b.zip", url = "file:///nonexistent/b.zip", size = "35000000",
               sha256 = hex("c"), members = paste0("cuplyr.so=", hex("d")),
               stringsAsFactors = FALSE),
    file.path(dir, "binding.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  dir
}

p180s_local_managed <- function(env = parent.frame()) {
  lock_dir <- p180s_lock(env)
  cache <- file.path(withr::local_tempdir("p180s-", .local_envir = env), "cache")
  withr::local_envvar(CUPLYR_BINDING = NA, CUPLYR_CACHE_DIR = cache, .local_envir = env)
  local_mocked_bindings(cuplyr_runtime_lock_dir = function() lock_dir,
                        cuplyr_package_binding_path = function() "",
                        .env = env)
  lock <- cuplyr_runtime_lock(lock_dir, "linux-x86_64")
  row <- cuplyr_binding_row(lock, p180s_minor())
  list(lock = lock, row = row, cache = cache,
       runtime = cuplyr_runtime_dir(cache, lock),
       binding = cuplyr_binding_dir(cache, lock, row, p180s_minor()))
}

test_that("the download size is of what is missing, and the check reads the cache without writing", {
  skip_if(!identical(Sys.info()[["sysname"]], "Linux"), "the managed runtime is Linux only")
  m <- p180s_local_managed()
  local_mocked_bindings(cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35"))

  none <- cuplyr_resolve_binding()
  expect_true(is.na(none$source))
  expect_identical(none$problem$class, "cuplyr_error_backend_not_installed")
  expect_match(none$problem$message, "about 435 MB", fixed = TRUE)

  dir.create(file.path(m$runtime, "lib"), recursive = TRUE)
  writeLines("x", file.path(m$runtime, "COMPLETE"))
  part <- cuplyr_resolve_binding()
  expect_identical(part$problem$class, "cuplyr_error_backend_not_installed")
  expect_match(part$problem$message, "about 35 MB", fixed = TRUE)

  dir.create(file.path(m$binding, "lib"), recursive = TRUE)
  writeLines("x", file.path(m$binding, "COMPLETE"))
  full <- cuplyr_resolve_binding()
  expect_null(full$problem)
  expect_identical(full$source, "managed")
  expect_identical(full$path, file.path(m$binding, "lib", "cuplyr.so"))
  expect_identical(normalizePath(full$runtime), normalizePath(m$runtime))
})

test_that("CUPLYR_BINDING is chosen before the package's binding, and a missing file has no fallback", {
  dir <- withr::local_tempdir("p180s-")
  so <- file.path(dir, "cuplyr.so")
  writeLines("x", so)
  local_mocked_bindings(cuplyr_package_binding_path = function() "/somewhere/cuplyr.so")

  withr::local_envvar(CUPLYR_BINDING = so)
  expect_identical(cuplyr_resolve_binding()$source, "CUPLYR_BINDING")

  withr::local_envvar(CUPLYR_BINDING = NA)
  expect_identical(cuplyr_resolve_binding()$source, "package")

  withr::local_envvar(CUPLYR_BINDING = file.path(dir, "gone", "cuplyr.so"))
  gone <- cuplyr_resolve_binding()
  expect_true(is.na(gone$source))
  expect_match(gone$problem$message, file.path(dir, "gone", "cuplyr.so"), fixed = TRUE)

  other <- file.path(dir, "other.so")
  writeLines("x", other)
  withr::local_envvar(CUPLYR_BINDING = other)
  expect_match(cuplyr_resolve_binding()$problem$message, "cuplyr.so", fixed = TRUE)
})

test_that("the loaded libcudf must be the one the binding uses", {
  dir <- withr::local_tempdir("p180s-")
  lib <- file.path(dir, "lib")
  dir.create(lib)
  file.create(file.path(lib, "libcudf.so"))
  res <- list(source = "CUPLYR_BINDING", path = file.path(dir, "cuplyr.so"))

  # a binding that is no readable ELF file has no libcudf to compare with:
  # unknown, so no refusal
  local_mocked_bindings(loaded_libcudf_path = function(...) file.path(lib, "libcudf.so"))
  expect_null(cuplyr_libcudf_conflict(res))

  # a managed runtime: its lib/ is the only acceptable home
  runtime <- file.path(dir, "runtime")
  dir.create(file.path(runtime, "lib"), recursive = TRUE)
  managed <- list(source = "managed", path = file.path(dir, "b.so"), runtime = runtime)
  msg <- cuplyr_libcudf_conflict(managed)
  expect_match(msg, file.path(lib, "libcudf.so"), fixed = TRUE)
  expect_match(msg, "restart R", ignore.case = TRUE)

  local_mocked_bindings(loaded_libcudf_path = function(...) file.path(runtime, "lib", "libcudf.so"))
  expect_null(cuplyr_libcudf_conflict(managed))

  local_mocked_bindings(loaded_libcudf_path = function(...) NA_character_)
  expect_null(cuplyr_libcudf_conflict(managed))
})

test_that("versions are compared as major.minor, and the lock's version is written as the headers write it", {
  expect_identical(cuplyr_major_minor("13.3"), "13.3")
  expect_identical(cuplyr_major_minor("4.6.1"), "4.6")
  expect_identical(cuplyr_major_minor("26.02.0"), "26.2")
  expect_true(is.na(cuplyr_major_minor(NA_character_)))
  expect_true(is.na(cuplyr_major_minor("13")))

  expect_identical(cuplyr_format_rapids("26.10.2"), "26.10.2")
  expect_identical(cuplyr_format_rapids("26.2.0"), "26.02.0")
  expect_identical(cuplyr_format_rapids("26.2"), "26.02.0")
})

test_that("the placeholders load nothing and leave routines that are already plain alone", {
  skip_if_no_binding()
  tryCatch(cuplyr_require_backend(), error = function(e) NULL)
  skip_if(!isTRUE(.cuplyr_binding$loaded), "no binding loaded in this session")
  before <- mget(cuplyr_read_manifest()$symbol, envir = .cuplyr_native)
  cuplyr_native_placeholders()
  after <- mget(cuplyr_read_manifest()$symbol, envir = .cuplyr_native)
  expect_identical(after, before)
  expect_false(any(vapply(names(after), bindingIsActive, NA, env = .cuplyr_native)))
})
