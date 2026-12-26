# #310: the prebuilt binding links to libR.so, which an R built without
# --enable-R-shlib (the default of R's own ./configure) doesn't have.
#   1. cuplyr_r_shared_library() decides whether this R has libR.so: mapped into
#      the process first, then R.home("lib"), LD_LIBRARY_PATH and ldconfig; no
#      evidence (the maps can't be read) is not a refusal;
#   2. cuplyr_install() stops before anything is downloaded on an R without it,
#      naming the cause and the source build, which is not refused;
#   3. a test-load or a load that fails on libR.so gives the same explanation;
#   4. the compute-capability refusal says its floor once, and names the runtime
#      cuplyr_install() downloads only when that is what was loaded.
#
# There is no R without libR.so here, and nothing may be installed: an R without
# one is a mock of cuplyr_r_shared_library() or a dlopen message. Installs run on
# the fake wheels of helper-parity-179.R (a file:// lock, no mirror) and the fake
# source builds of helper-parity-183.R; loads happen in child processes.

# --- helpers ---------------------------------------------------------------------------

# No download, and no digest prompt (as on R 4.3 and 4.4 without digest): either
# stops the install with a message the tests can recognise.
p310_no_download <- function(env = parent.frame()) {
  testthat::local_mocked_bindings(
    cuplyr_tools_sha256 = function() NULL,
    cuplyr_has_digest = function() FALSE,
    cuplyr_sha256 = function(...) stop("p310: the digest package would be asked for"),
    cuplyr_download_file = function(...) stop("p310: a download was started"),
    .env = env
  )
}

# The message of `err` and of every parent.
p310_all_messages <- function(err) {
  out <- character()
  while (!is.null(err)) {
    out <- c(out, conditionMessage(err))
    err <- err$parent
  }
  paste(out, collapse = "\n")
}

# The texts every libR.so explanation has: the cause and the way out.
p310_expect_explained <- function(msg) {
  expect_match(msg, "libR.so", fixed = TRUE)
  expect_match(msg, "--enable-R-shlib", fixed = TRUE)
  expect_match(msg, "cuplyr_install(source = TRUE", fixed = TRUE)
}

# The test-load's dlopen message on an R without libR.so.
p310_dlopen_libr <- function(path = "/cache/bindings-v1/x/lib/cuplyr.so") {
  sprintf(paste0("unable to load shared object '%s':\n",
                 "  libR.so: cannot open shared object file: No such file or directory"), path)
}

# The message of the preflight's refusal on an R without libR.so (in its own
# frame: its mocks end when it returns).
p310_preflight_message <- function() {
  p179_start()
  p310_no_download()
  testthat::local_mocked_bindings(cuplyr_r_shared_library = function(...) FALSE)
  p310_all_messages(expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error"))
}

# --- 1. the evidence --------------------------------------------------------------------

p310_maps_without <- c("/usr/lib/R/bin/exec/R", "/usr/lib/x86_64-linux-gnu/libc.so.6",
                       "/usr/lib/R/lib/libRblas.so", "/usr/lib/R/lib/libRlapack.so")

test_that("libR.so mapped into the process is enough, and nothing else is asked", {
  empty <- withr::local_tempdir("p310-lib-")
  expect_true(cuplyr_r_shared_library(
    maps = c(p310_maps_without, "/opt/R/4.5.3/lib/R/lib/libR.so"),
    lib_dir = empty, ld_library_path = "",
    ldconfig = stop("ldconfig was asked although libR.so is mapped")
  ))
})

test_that("libR.so is looked for in R.home('lib'), on LD_LIBRARY_PATH and in ldconfig's cache", {
  empty <- withr::local_tempdir("p310-lib-")
  has <- withr::local_tempdir("p310-lib-")
  file.create(file.path(has, "libR.so"))

  expect_true(cuplyr_r_shared_library(maps = p310_maps_without, lib_dir = has,
                                      ld_library_path = "", ldconfig = character()))
  expect_true(cuplyr_r_shared_library(maps = p310_maps_without, lib_dir = empty,
                                      ld_library_path = paste("/no/such/dir", has, sep = ":"),
                                      ldconfig = character()))
  expect_true(cuplyr_r_shared_library(
    maps = p310_maps_without, lib_dir = empty, ld_library_path = "",
    ldconfig = c("1234 libs found in cache `/etc/ld.so.cache'",
                 "\tlibRblas.so (libc6,x86-64) => /usr/lib/libRblas.so",
                 "\tlibR.so (libc6,x86-64) => /usr/lib/libR.so")
  ))
})

test_that("with the maps read and libR.so nowhere, this R has no shared library", {
  empty <- withr::local_tempdir("p310-lib-")
  expect_false(cuplyr_r_shared_library(
    maps = p310_maps_without, lib_dir = empty, ld_library_path = paste(empty, "", sep = ":"),
    ldconfig = c("\tlibRblas.so (libc6,x86-64) => /usr/lib/libRblas.so",
                 "\tlibRlapack.so (libc6,x86-64) => /usr/lib/libRlapack.so")
  ))
})

test_that("maps that can't be read are no evidence: no refusal", {
  empty <- withr::local_tempdir("p310-lib-")
  expect_true(cuplyr_r_shared_library(maps = character(), lib_dir = empty,
                                      ld_library_path = "", ldconfig = character()))
})

test_that("this R has a shared library, and ldconfig's listing is a character vector", {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  expect_true(cuplyr_r_shared_library())
  expect_type(cuplyr_ldconfig_libs(), "character")
})

# --- 2. the install ---------------------------------------------------------------------

test_that("on an R without libR.so, cuplyr_install() stops before any download or digest prompt", {
  fx <- p179_start()
  p310_no_download()
  local_mocked_bindings(cuplyr_r_shared_library = function(...) FALSE)

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
  msg <- p310_all_messages(err)
  p310_expect_explained(msg)
  expect_no_match(msg, "p310:")
  expect_no_match(msg, "digest")
  expect_false(dir.exists(fx$cache))
})

test_that("on an R with libR.so the preflight lets the install through", {
  fx <- p179_start()
  local_mocked_bindings(cuplyr_r_shared_library = function(...) TRUE)

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
  expect_true(info$binding_installed)
})

test_that("a source build is not refused on an R without libR.so", {
  p183_skip_unless_tools()
  skip_if_no_source_tree()
  skip_if_not_installed("pkgload")
  src <- p183_fake_sources(code = p183_loadable_code())
  b <- p183_local_build(src)
  p179_use_lock(p183_lock(b$hash))
  local_mocked_bindings(cuplyr_package_binding_path = function() "",
                        cuplyr_r_shared_library = function(...) FALSE)

  info <- p183_install(p183_fake_prefix())

  expect_false(is.na(info$source_build_path))
  expect_true(file.exists(file.path(info$source_build_path, "lib", "cuplyr.so")))
})

# --- 3. the test-load and the loader ----------------------------------------------------

test_that("a test-load that fails on libR.so gives the preflight's explanation", {
  pre <- p310_preflight_message()

  fx <- p179_start()
  local_mocked_bindings(
    cuplyr_r_shared_library = function(...) TRUE,
    cuplyr_child_load = function(libs, binding = NULL) {
      if (is.null(binding)) list(ok = TRUE, message = "", routines = NULL)
      else list(ok = FALSE, message = p310_dlopen_libr(binding), routines = NULL)
    }
  )
  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
  msg <- p310_all_messages(err)

  p310_expect_explained(msg)
  # one text, from one place: the preflight's line naming the cause is in it word for word
  cause <- grep("--enable-R-shlib", strsplit(pre, "\n", fixed = TRUE)[[1L]], value = TRUE, fixed = TRUE)
  expect_true(length(cause) >= 1L)
  for (line in cause) {
    expect_match(msg, sub("^[^[:alnum:]`(]+", "", line), fixed = TRUE)
  }
  expect_false(cuplyr_backend_info()$binding_installed)
})

test_that("a downloaded binding that fails to load on libR.so is a platform error, not a damaged runtime", {
  res <- p180_run(m = p180_managed(p180_fake_binding()), mocks = list(
    cuplyr_dyn_load = function(path, ...) {
      stop(sprintf(paste0("unable to load shared object '%s':\n",
                          "  libR.so: cannot open shared object file: No such file or directory"),
                   path), call. = FALSE)
    }
  ))

  p180_expect_refused(res, "cuplyr_error_backend_platform",
                      "libR.so", "--enable-R-shlib", "cuplyr_install(source = TRUE",
                      not = "cuplyr_runtime_audit()")
  expect_false("cuplyr_error_backend_corrupt" %in% res$req$class)
})

test_that("a CUPLYR_BINDING that fails to load on libR.so gets the same explanation", {
  m <- p180_managed()
  so <- p180_fake_binding()
  res <- p180_run(m = m, env = c(CUPLYR_BINDING = so), mocks = list(
    cuplyr_dyn_load = function(path, ...) {
      stop(sprintf(paste0("unable to load shared object '%s':\n",
                          "  libR.so: cannot open shared object file: No such file or directory"),
                   path), call. = FALSE)
    }
  ))

  p180_expect_refused(res, "cuplyr_error_backend_platform",
                      "libR.so", "--enable-R-shlib", "cuplyr_install(source = TRUE")
})

# --- 4. the compute-capability refusal ----------------------------------------------------

p310_count <- function(text, pattern) {
  lengths(regmatches(text, gregexpr(pattern, text, fixed = TRUE)))
}

test_that("a CUDA 13 binding that is not the downloaded one refuses 7.0 once, without naming cuplyr_install()", {
  m <- p180_managed()
  so <- p180_fake_binding(cuda = "13.3")
  res <- p180_run(m = m, env = c(CUPLYR_BINDING = so),
                  mocks = list(cuplyr_device_compute_capability = p180_constant("7.0")))

  p180_expect_refused(res, "cuplyr_error_backend_unsupported_gpu",
                      "7.0", "7.5", "CUDA 13 dropped Volta",
                      not = c("cuplyr_install()", "download"))
  expect_identical(p310_count(res$req$message, "compute capability"), 1L, label = res$req$message)
})

test_that("the downloaded runtime's refusal of 7.0 names the runtime cuplyr_install() downloads, once", {
  res <- p180_run(m = p180_managed(p180_fake_binding(cuda = "13.3")),
                  mocks = list(cuplyr_device_compute_capability = p180_constant("7.0")))

  p180_expect_refused(res, "cuplyr_error_backend_unsupported_gpu",
                      "7.0", "7.5", "CUDA 13 dropped Volta", "cuplyr_install()")
  expect_identical(p310_count(res$req$message, "compute capability"), 1L, label = res$req$message)
  expect_identical(p310_count(res$req$message, "cuplyr_install()"), 1L, label = res$req$message)
})
