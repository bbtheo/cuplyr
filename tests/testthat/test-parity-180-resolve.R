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
  rows <- data.frame(role = "runtime", component = "libcudf", package = "libcudf-cu13",
                     version = "26.10.2", filename = "libcudf.whl", url = "file:///nonexistent/a.whl",
                     size = "400000000", sha256 = hex("a"),
                     members = paste0("libcudf/lib64/libcudf.so=", hex("b")), stringsAsFactors = FALSE)
  utils::write.table(rows, file.path(dir, "linux-x86_64.tsv"), sep = "\t", quote = FALSE,
                     row.names = FALSE)
  utils::write.table(
    data.frame(platform = "linux-x86_64", r_version = p180s_minor(),
               cuplyr_version = "0.0.0", source_sha256 = cuplyr_source_hash(),
               runtime_id = p179_runtime_id(rows), filename = "b.zip", url = "file:///nonexistent/b.zip", size = "35000000",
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

# --- the runtime id on the load path (R before 4.5 has no tools::sha256sum) ---------------

# Forget the ids kept for the session until the test ends, so the hash is made.
p180s_local_empty_memo <- function(env = parent.frame()) {
  saved <- .cuplyr_memo$ids
  .cuplyr_memo$ids <- NULL
  withr::defer(.cuplyr_memo$ids <- saved, envir = env)
}

test_that("without a way to hash in memory, the managed runtime counts as not installed and the message names the fix", {
  skip_if(!identical(Sys.info()[["sysname"]], "Linux"), "the managed runtime is Linux only")
  m <- p180s_local_managed()
  p180s_local_empty_memo()
  local_mocked_bindings(
    cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35"),
    cuplyr_tools_sha256 = function() NULL,
    cuplyr_has_digest = function() FALSE
  )
  asked <- 0L
  local_mocked_bindings(
    check_installed = function(...) {
      asked <<- asked + 1L
      stop("rlang::check_installed() was reached")
    },
    .package = "rlang"
  )

  lock <- cuplyr_runtime_lock(quiet = TRUE)
  expect_true(lock$id_unavailable)
  expect_true(is.na(lock$runtime_id))

  res <- cuplyr_resolve_binding()
  expect_true(is.na(res$source))
  expect_identical(res$problem$class, "cuplyr_error_backend_not_installed")
  expect_match(res$problem$message, "install.packages(\"digest\")", fixed = TRUE)
  expect_match(res$problem$message, "cuplyr_install()", fixed = TRUE)

  # the reports read the same lock, and none of it asks for a package or fails
  info <- cuplyr_backend_info()
  expect_true(is.na(info$runtime_id))
  expect_false(info$runtime_installed)
  expect_true(is.na(cuplyr_managed_libcudf_version("/anywhere/libcudf.so")))
  expect_identical(asked, 0L)
})

test_that("without a way to hash in memory, a lock with no binding for this R says so, not to install digest", {
  skip_if(!identical(Sys.info()[["sysname"]], "Linux"), "the managed runtime is Linux only")
  m <- p180s_local_managed()
  p180s_local_empty_memo()
  local_mocked_bindings(
    cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35"),
    cuplyr_tools_sha256 = function() NULL,
    cuplyr_has_digest = function() FALSE
  )
  binding_tsv <- file.path(cuplyr_runtime_lock_dir(), "binding.tsv")
  rows <- utils::read.delim(binding_tsv, colClasses = "character")
  write_rows <- function(x) {
    utils::write.table(x, binding_tsv, sep = "\t", quote = FALSE, row.names = FALSE)
  }
  expect_true(cuplyr_runtime_lock(quiet = TRUE)$id_unavailable)

  # a binding for another R minor only
  rows$r_version <- "3.9"
  write_rows(rows)
  res <- cuplyr_resolve_binding()
  expect_true(is.na(res$source))
  expect_identical(res$problem$class, "cuplyr_error_backend_r_version")
  expect_match(res$problem$message, paste0("no GPU binding for R ", p180s_minor()), fixed = TRUE)
  expect_match(res$problem$message, "published for R 3.9", fixed = TRUE)
  expect_no_match(res$problem$message, "digest", fixed = TRUE)

  # none at all: the package's own binding.tsv today, a header and no rows
  write_rows(rows[0L, , drop = FALSE])
  res <- cuplyr_resolve_binding()
  expect_identical(res$problem$class, "cuplyr_error_backend_r_version")
  expect_match(res$problem$message, "none is published for this version of cuplyr yet", fixed = TRUE)
  expect_no_match(res$problem$message, "digest", fixed = TRUE)
})

test_that("with the lock's id available, the published-for-R list leaves out the rows of another runtime", {
  skip_if(!identical(Sys.info()[["sysname"]], "Linux"), "the managed runtime is Linux only")
  m <- p180s_local_managed()
  local_mocked_bindings(cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35"))
  binding_tsv <- file.path(cuplyr_runtime_lock_dir(), "binding.tsv")
  rows <- utils::read.delim(binding_tsv, colClasses = "character")
  expect_false(isTRUE(cuplyr_runtime_lock(quiet = TRUE)$id_unavailable))

  # R 3.9 built against this lock; R 3.8 against another runtime, R 3.7 for another
  # platform and R 3.6 for another binding source
  mine <- rows
  mine$r_version <- "3.9"
  other_runtime <- rows
  other_runtime$r_version <- "3.8"
  other_runtime$runtime_id <- strrep("0", 16L)
  other_platform <- rows
  other_platform$r_version <- "3.7"
  other_platform$platform <- "linux-aarch64"
  other_source <- rows
  other_source$r_version <- "3.6"
  other_source$source_sha256 <- strrep("0", 64L)
  utils::write.table(rbind(mine, other_runtime, other_platform, other_source), binding_tsv,
                     sep = "\t", quote = FALSE, row.names = FALSE)

  res <- cuplyr_resolve_binding()
  expect_identical(res$problem$class, "cuplyr_error_backend_r_version")
  expect_match(res$problem$message, "published for R 3.9)", fixed = TRUE)
  for (left_out in c("3.8", "3.7", "3.6")) {
    expect_no_match(res$problem$message, left_out, fixed = TRUE)
  }
})

test_that("the load path never asks for a package, with or without tools::sha256sum", {
  skip_if(!identical(Sys.info()[["sysname"]], "Linux"), "the managed runtime is Linux only")
  m <- p180s_local_managed()
  local_mocked_bindings(cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35"))
  local_mocked_bindings(
    check_installed = function(...) stop("rlang::check_installed() was reached from the load path"),
    .package = "rlang"
  )
  for (variant in c("as is", "no tools", "digest only")) {
    p180s_local_empty_memo()
    if (variant != "as is") {
      local_mocked_bindings(cuplyr_tools_sha256 = function() NULL)
    }
    if (variant == "digest only") {
      skip_if_not_installed("digest")
      local_mocked_bindings(cuplyr_has_digest = function() TRUE)
    }
    expect_no_error(cuplyr_resolve_binding())
    expect_no_error(cuplyr_backend_info())
    expect_no_error(cuplyr_lock_field("min_driver"))
    expect_no_error(cuplyr_backend_state(load = TRUE))
  }
})

test_that("the in-memory runtime id is the installer's, by either way of hashing, and is made once per session", {
  skip_if_not_installed("digest")
  rows <- data.frame(
    package = "libcudf-cu13", version = "26.10.2", filename = "x.whl", size = "1",
    sha256 = paste(sample(c(0:9, letters[1:6]), 64L, replace = TRUE), collapse = ""),
    members = "a=b", stringsAsFactors = FALSE
  )
  want <- cuplyr_runtime_id(rows)
  expect_match(want, "^[0-9a-f]{16}$")

  p180s_local_empty_memo()
  expect_identical(cuplyr_runtime_id(rows, quiet = TRUE), want)

  p180s_local_empty_memo()
  local_mocked_bindings(cuplyr_tools_sha256 = function() NULL, cuplyr_has_digest = function() TRUE)
  expect_identical(cuplyr_runtime_id(rows, quiet = TRUE), want)

  # kept: the second call needs no hash
  local_mocked_bindings(cuplyr_has_digest = function() stop("hashed again"))
  expect_identical(cuplyr_runtime_id(rows, quiet = TRUE), want)

  # a hash that can't be made is not kept
  p180s_local_empty_memo()
  local_mocked_bindings(cuplyr_has_digest = function() FALSE)
  expect_true(is.na(cuplyr_runtime_id(rows, quiet = TRUE)))
  local_mocked_bindings(cuplyr_has_digest = function() TRUE)
  expect_identical(cuplyr_runtime_id(rows, quiet = TRUE), want)
})

test_that("the C library version is asked from the system once per session", {
  saved <- .cuplyr_memo$glibc
  withr::defer(.cuplyr_memo$glibc <- saved)
  .cuplyr_memo$glibc <- "2.99"
  expect_identical(cuplyr_glibc_version(), "2.99")
  skip_if(!identical(Sys.info()[["sysname"]], "Linux"), "glibc is read on Linux only")
  expect_identical(cuplyr_platform()$glibc, "2.99")
})

test_that("a C library version that could not be read is asked again, and one that was read is kept", {
  saved <- .cuplyr_memo$glibc
  withr::defer(.cuplyr_memo$glibc <- saved)
  .cuplyr_memo$glibc <- NULL
  asked <- 0L
  local_mocked_bindings(cuplyr_glibc_probe = function() {
    asked <<- asked + 1L
    character()
  })
  expect_true(is.na(cuplyr_glibc_version()))
  expect_true(is.na(cuplyr_glibc_version()))
  expect_identical(asked, 2L)

  # getconf's answer, and ldd's as glibc distributions word it
  for (out in list("glibc 2.39", "ldd (Ubuntu GLIBC 2.39-0ubuntu8) 2.39", "ldd (GNU libc) 2.39")) {
    .cuplyr_memo$glibc <- NULL
    local_mocked_bindings(cuplyr_glibc_probe = function() {
      asked <<- asked + 1L
      out
    })
    asked <- 0L
    expect_identical(cuplyr_glibc_version(), "2.39")
    expect_identical(cuplyr_glibc_version(), "2.39")
    expect_identical(asked, 1L)
  }

  # musl's ldd is no glibc
  .cuplyr_memo$glibc <- NULL
  local_mocked_bindings(cuplyr_glibc_probe = function() "musl libc (x86_64) Version 1.2.4")
  expect_true(is.na(cuplyr_glibc_version()))
})

# --- which libcudf a binding would resolve -----------------------------------------------

test_that("a binding with a RUNPATH finds LD_LIBRARY_PATH's libcudf first; one with only an RPATH, its own", {
  p179_skip_unless_tools()
  base <- withr::local_tempdir("p180s-")
  own <- file.path(base, "own")
  env <- file.path(base, "env")
  for (d in c(own, env)) {
    dir.create(d)
    file.create(file.path(d, "libcudf.so"))
  }
  withr::local_envvar(LD_LIBRARY_PATH = env)

  runpath <- p179_cc(file.path(base, "runpath-cuplyr.so"), "cuplyr.so", rpath = NULL, runpath = own)
  rpath <- p179_cc(file.path(base, "rpath-cuplyr.so"), "cuplyr.so", rpath = own, runpath = NULL)
  expect_identical(cuplyr_binding_libcudf_file(runpath), normalizePath(file.path(env, "libcudf.so")))
  expect_identical(cuplyr_binding_libcudf_file(rpath), normalizePath(file.path(own, "libcudf.so")))

  # $ORIGIN is the binding's directory
  origin <- p179_cc(file.path(base, "origin-cuplyr.so"), "cuplyr.so", rpath = "$ORIGIN/own")
  expect_identical(cuplyr_binding_libcudf_file(origin), normalizePath(file.path(own, "libcudf.so")))

  # none of the directories holds one: unknown
  empty <- file.path(base, "empty")
  dir.create(empty)
  none <- p179_cc(file.path(base, "none-cuplyr.so"), "cuplyr.so", rpath = NULL, runpath = empty)
  withr::local_envvar(LD_LIBRARY_PATH = file.path(base, "nowhere"))
  expect_null(cuplyr_binding_libcudf_file(none))
})

test_that("a libcudf that is a link in the runtime is the same library as the file it points to", {
  base <- withr::local_tempdir("p180s-")
  runtime <- file.path(base, "runtime")
  other <- file.path(base, "elsewhere")
  dir.create(file.path(runtime, "lib"), recursive = TRUE)
  dir.create(other)
  real <- file.path(other, "libcudf.so.26")
  file.create(real)
  file.symlink(real, file.path(runtime, "lib", "libcudf.so"))
  managed <- list(source = "managed", path = file.path(base, "b.so"), runtime = runtime)

  # /proc/self/maps names the real file
  local_mocked_bindings(loaded_libcudf_path = function(...) normalizePath(real))
  expect_null(cuplyr_libcudf_conflict(managed))
  local_mocked_bindings(loaded_libcudf_path = function(...) "/opt/other/libcudf.so.26")
  expect_match(cuplyr_libcudf_conflict(managed), "/opt/other/libcudf.so.26", fixed = TRUE)
})

# --- what a failed dyn.load() says -----------------------------------------------------------

# Keep the loader's error and failure as they were: cuplyr_load_one() makes a
# failure sticky, and this session's binding is not to be touched.
p180s_local_binding_state <- function(env = parent.frame()) {
  saved <- list(error = .cuplyr_binding$error, failure = .cuplyr_binding$failure)
  withr::defer({
    .cuplyr_binding$error <- saved$error
    .cuplyr_binding$failure <- saved$failure
  }, envir = env)
}

p180s_load_error <- function(res, path, text) {
  local_mocked_bindings(cuplyr_dyn_load = function(path, local = TRUE) stop(text, call. = FALSE))
  tryCatch(cuplyr_load_one(res, path, local = TRUE), error = identity)
}

p180s_managed_res <- list(source = "managed", path = "/r/b/lib/cuplyr.so", runtime = "/r/rt",
                          lock = list(min_driver = "580.65.06", cuda = "13.3"))
p180s_package_res <- list(source = "package", path = "/p/binding/cuplyr.so")

test_that("a library that needs a driver function libcuda.so.1 lacks is an old driver, not a damaged runtime", {
  p180s_local_binding_state()
  text <- paste0("unable to load shared object '/r/rt/lib/libcudf.so':\n",
                 "  /r/rt/lib/libcudf.so: undefined symbol: cuLibraryGetKernel")

  local_mocked_bindings(cuplyr_nvidia_driver_version = function() NA_character_)
  err <- p180s_load_error(p180s_managed_res, "/r/rt/lib/libcudf.so", text)
  expect_s3_class(err, "cuplyr_error_backend_old_driver")
  expect_s3_class(err, "cuplyr_binding_error")
  expect_match(conditionMessage(err), "cuLibraryGetKernel", fixed = TRUE)
  expect_match(conditionMessage(err), "580.65.06 or newer", fixed = TRUE)
  expect_match(conditionMessage(err), "CUDA 13.3", fixed = TRUE)
  expect_match(conditionMessage(err), "could not be read", fixed = TRUE)
  expect_match(conditionMessage(err), "restart R", fixed = TRUE)
  expect_no_match(conditionMessage(err), "cuplyr_runtime_audit", fixed = TRUE)
  # kept: a load was attempted
  expect_identical(.cuplyr_binding$failure, err)

  local_mocked_bindings(cuplyr_nvidia_driver_version = function() "535.104.05")
  err <- p180s_load_error(p180s_managed_res, "/r/rt/lib/libcudf.so", text)
  expect_s3_class(err, "cuplyr_error_backend_old_driver")
  expect_match(conditionMessage(err), "535.104.05", fixed = TRUE)

  # a binding of the package or CUPLYR_BINDING: its CUDA is not known before it loads
  err <- p180s_load_error(p180s_package_res, p180s_package_res$path, text)
  expect_s3_class(err, "cuplyr_error_backend_old_driver")
  expect_match(conditionMessage(err), "535.104.05", fixed = TRUE)
  expect_no_match(conditionMessage(err), "580.65.06", fixed = TRUE)
  expect_no_match(conditionMessage(err), "CUDA 1", fixed = TRUE)

  # a missing runtime-API or libcudf symbol is no driver's
  # (cuFile is libcufile's API, not the driver's)
  for (sym in c("cudaGraphInstantiateWithParams", "_ZN4cudf6detail3fooEv", "curandCreateGenerator",
                "cuFileDriverOpen")) {
    err <- p180s_load_error(p180s_managed_res, "/r/rt/lib/libcudf.so",
                            paste0("/r/rt/lib/libcudf.so: undefined symbol: ", sym))
    expect_s3_class(err, "cuplyr_error_backend_corrupt")
  }
})

test_that("a missing libcuda.so.1 names the CUDA and driver only for the managed runtime", {
  p180s_local_binding_state()
  text <- paste0("unable to load shared object '/x/cuplyr.so':\n",
                 "  libcuda.so.1: cannot open shared object file: No such file or directory")

  err <- p180s_load_error(p180s_managed_res, "/x/cuplyr.so", text)
  expect_s3_class(err, "cuplyr_error_backend_no_driver")
  expect_match(conditionMessage(err), "580.65.06 or newer, for CUDA 13.3", fixed = TRUE)

  err <- p180s_load_error(p180s_package_res, "/x/cuplyr.so", text)
  expect_s3_class(err, "cuplyr_error_backend_no_driver")
  expect_match(conditionMessage(err), "Install the NVIDIA driver", fixed = TRUE)
  expect_no_match(conditionMessage(err), "CUDA 1", fixed = TRUE)
  expect_no_match(conditionMessage(err), "580.65.06", fixed = TRUE)
})

test_that("the driver version is read from the kernel module's report, NA when there is none", {
  dir <- withr::local_tempdir("p180s-")
  f <- file.path(dir, "version")
  writeLines(c(
    "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.95.05  Release Build  (dvs-builder@U16-I1-N08-12-1)  Sat Sep 20 00:00:00 UTC 2025",
    "GCC version:  gcc version 14.2.1 20250207 (GCC)"
  ), f)
  expect_identical(cuplyr_nvidia_driver_version(f), "580.95.05")
  writeLines("NVRM version: NVIDIA UNIX x86_64 Kernel Module  535.104.05  Sat Aug 19 01:15:15 UTC 2023", f)
  expect_identical(cuplyr_nvidia_driver_version(f), "535.104.05")
  writeLines("something else", f)
  expect_true(is.na(cuplyr_nvidia_driver_version(f)))
  expect_true(is.na(cuplyr_nvidia_driver_version(file.path(dir, "absent"))))
})

# --- the managed runtime's libcudf in the reports ----------------------------------------

test_that("the libcudf row of the shipped lock gives the version of the runtime's libcudf", {
  skip_if(!identical(Sys.info()[["sysname"]], "Linux"), "the managed runtime is Linux only")
  withr::local_envvar(CUPLYR_CACHE_DIR = file.path(withr::local_tempdir("p180s-"), "cache"))
  # the package's own lock, as shipped (inst/runtime/)
  lock <- cuplyr_runtime_lock(quiet = TRUE)
  skip_if(is.na(lock$runtime_id), "this R can't name the runtime's directory")
  shipped <- utils::read.delim(file.path(cuplyr_runtime_lock_dir(), paste0(lock$platform, ".tsv")),
                               colClasses = "character")
  want <- shipped$version[grepl("^libcudf-cu[0-9]+$", shipped$package)]
  expect_length(want, 1L)

  lib <- file.path(cuplyr_runtime_dir(cuplyr_cache_dir(), lock), "lib")
  dir.create(lib, recursive = TRUE)
  file.create(file.path(lib, "libcudf.so"))
  file.create(file.path(lib, "librmm.so"))
  expect_identical(cuplyr_managed_libcudf_version(file.path(lib, "libcudf.so")),
                   cuplyr_format_rapids(want))
  expect_identical(cuplyr_managed_libcudf_version(file.path(lib, "libcudf.so")),
                   cuplyr_format_rapids(lock$rapids))
  # another file in that directory is not its libcudf
  expect_true(is.na(cuplyr_managed_libcudf_version(file.path(lib, "librmm.so"))))
})

test_that("the runtime's libcudf is found by the file it resolves to, not by its directory", {
  skip_if(!identical(Sys.info()[["sysname"]], "Linux"), "the managed runtime is Linux only")
  m <- p180s_local_managed()
  lib <- file.path(m$runtime, "lib")
  dir.create(lib, recursive = TRUE)
  # libcudf.so is a link to the versioned file, which /proc/self/maps names
  real <- file.path(lib, "libcudf.so.26")
  file.create(real)
  file.symlink(real, file.path(lib, "libcudf.so"))

  expect_identical(cuplyr_managed_libcudf_version(normalizePath(real)), "26.10.2")
  expect_identical(cuplyr_managed_libcudf_version(file.path(lib, "libcudf.so")), "26.10.2")
  # a libcudf.so elsewhere is not the runtime's, whatever its directory is called
  other <- file.path(withr::local_tempdir("p180s-"), "lib")
  dir.create(other)
  file.create(file.path(other, "libcudf.so"))
  expect_true(is.na(cuplyr_managed_libcudf_version(file.path(other, "libcudf.so"))))
})

test_that("check_libcudf() reports the lock's version for the managed runtime's libcudf", {
  skip_if(!identical(Sys.info()[["sysname"]], "Linux"), "the managed runtime is Linux only")
  m <- p180s_local_managed()
  withr::local_envvar(CUDF_HOME = NA, CONDA_PREFIX = NA)
  so <- file.path(m$runtime, "lib", "libcudf.so")
  dir.create(dirname(so), recursive = TRUE)
  file.create(so)
  local_mocked_bindings(loaded_libcudf_path = function(...) so)

  res <- check_libcudf()
  expect_true(res$ok)
  expect_identical(res$version, "26.10.2")
  expect_match(res$message, "from the managed runtime", fixed = TRUE)
  expect_match(res$message, "(libcudf 26.10.2)", fixed = TRUE)
})

test_that("check_cuda_toolkit() does not ask for a toolkit when the binding is the managed runtime's", {
  local_mocked_bindings(cuplyr_backend_state = function(load = FALSE) list(source = "managed"))
  res <- check_cuda_toolkit()
  expect_true(is.na(res$ok))
  expect_identical(res$name, "CUDA Toolkit")
  expect_match(res$message, "not needed", fixed = TRUE)
  expect_match(res$message, "from source", fixed = TRUE)
})

# An installed managed runtime and binding in `m`'s cache, with `libs` as
# 0-byte files in the runtime's lib/; the loader's state is a fresh one.
p180s_local_installed <- function(m, libs = character(), env = parent.frame()) {
  local_mocked_bindings(
    cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35"),
    loaded_libcudf_path = function(...) NA_character_,
    cuplyr_loaded_dll = function(path) NULL,
    .cuplyr_binding = new.env(),
    .env = env
  )
  dir.create(file.path(m$runtime, "lib"), recursive = TRUE)
  for (f in libs) file.create(file.path(m$runtime, "lib", f))
  writeLines("x", file.path(m$runtime, "COMPLETE"))
  dir.create(file.path(m$binding, "lib"), recursive = TRUE)
  file.create(file.path(m$binding, "lib", "cuplyr.so"))
  writeLines("x", file.path(m$binding, "COMPLETE"))
  invisible(m)
}

test_that("the state reports no libcudf conflict when the cuplyr DLL for the chosen path is already loaded", {
  skip_if(!identical(Sys.info()[["sysname"]], "Linux"), "the managed runtime is Linux only")
  m <- p180s_local_managed()
  p180s_local_installed(m)
  foreign <- file.path(withr::local_tempdir("p180s-"), "libcudf.so")
  local_mocked_bindings(loaded_libcudf_path = function(...) foreign)

  # nothing loaded: another libcudf is in the process, and that is the problem
  before <- cuplyr_backend_state()
  expect_false(before$loaded)
  expect_identical(before$class, "cuplyr_error_backend_libcudf_conflict")
  expect_match(before$problem, foreign, fixed = TRUE)

  # the cuplyr DLL of this path is there: the conflict is not looked at
  local_mocked_bindings(cuplyr_loaded_dll = function(path) structure(list(path = path), class = "DLLInfo"))
  after <- cuplyr_backend_state()
  expect_false(after$loaded)
  expect_true(is.na(after$problem))
  expect_true(is.na(after$class))
  expect_identical(after$source, "managed")
  expect_null(cuplyr_backend_plan()$problem)
})

test_that("the plan's problem and the loader's error are the same for a runtime library that can't be read", {
  skip_if(!identical(Sys.info()[["sysname"]], "Linux"), "the managed runtime is Linux only")
  m <- p180s_local_managed()
  p180s_local_installed(m, libs = "librmm.so")

  plan <- cuplyr_backend_plan()
  expect_identical(plan$problem$class, "cuplyr_error_backend_corrupt")
  expect_match(plan$problem$message, "could not be read", fixed = TRUE)
  expect_match(plan$problem$message, "cuplyr_runtime_audit()", fixed = TRUE)
  expect_match(plan$problem$message, "reinstall = TRUE", fixed = TRUE)

  err <- tryCatch(cuplyr_backend_load(), error = function(e) e)
  expect_s3_class(err, plan$problem$class)
  expect_identical(conditionMessage(err), plan$problem$message)

  state <- cuplyr_backend_state()
  expect_identical(state$problem, plan$problem$message)
  expect_identical(state$class, plan$problem$class)
  expect_identical(cuplyr_backend_info()$binding_error, plan$problem$message)
})
