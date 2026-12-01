# Hardening of the runtime installer (#179), found in review: what a hostile or
# damaged file can do to the ELF reader and the library layout, what a download
# failure says, interrupts, and cleaning without a readable lock. Offline, with
# the fixtures of helper-parity-179.R.

# No scratch directory, no lock and no installed marker left in the cache.
expect_cache_untouched <- function(cache) {
  left <- p179_tree(cache)
  expect_false(any(grepl("^\\.cuplyr-(staging|trash)-|install\\.lock|COMPLETE", left)),
               info = paste(left, collapse = ", "))
}

test_that("a library whose SONAME is libcuda.so.1 is refused, whatever its file name", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  bad <- p179_cc(file.path(fx$build, "libbar-driver.so"), "libcuda.so.1",
                 needed = "libfoo.so.1.0", libdir = fx$build)
  files <- c("libbar/lib64/libbar.so" = bad)
  whl <- p179_make_zip(file.path(fx$srv, "libbar_cu13-1.0.0-py3-none-manylinux_2_28_x86_64.whl"),
                       files, "libbar_cu13-1.0.0.dist-info")
  rows <- fx$rows
  rows[1, ] <- p179_row("runtime", "bar", "libbar-cu13", "1.0.0", whl, files, "libbar/lib64/libbar.so")
  p179_use_lock(p179_lock_dir(fx, rows = rows))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = "libcuda\\.so\\.1.*never bundled")
  expect_cache_untouched(ev$cache)
})

test_that("a SONAME that is a path is refused", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  bad <- p179_cc(file.path(fx$build, "libbar-path.so"), "../escape.so.1",
                 needed = "libfoo.so.1.0", libdir = fx$build)
  files <- c("libbar/lib64/libbar.so" = bad)
  whl <- p179_make_zip(file.path(fx$srv, "libbar_cu13-1.0.0-py3-none-manylinux_2_28_x86_64.whl"),
                       files, "libbar_cu13-1.0.0.dist-info")
  rows <- fx$rows
  rows[1, ] <- p179_row("runtime", "bar", "libbar-cu13", "1.0.0", whl, files, "libbar/lib64/libbar.so")
  p179_use_lock(p179_lock_dir(fx, rows = rows))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = "plain file name")
  expect_cache_untouched(ev$cache)
  expect_false(file.exists(file.path(ev$cache, "escape.so.1")))
})

test_that("the ELF reader refuses sizes it should not allocate", {
  header <- function(phentsize, phnum) {
    h <- raw(64)
    h[1:4] <- as.raw(c(0x7f, 0x45, 0x4c, 0x46))
    h[5] <- as.raw(2L) # 64-bit
    h[6] <- as.raw(1L) # little-endian
    h[33:40] <- as.raw(c(64L, rep(0L, 7)))
    h[55:56] <- writeBin(as.integer(phentsize), raw(), size = 2L)
    h[57:58] <- writeBin(as.integer(phnum), raw(), size = 2L)
    h
  }
  path <- withr::local_tempfile()
  writeBin(c(header(56L, 60000L), raw(1000)), path)
  expect_error(cuplyr_elf_dynamic(path), "implausible")
  writeBin(c(header(9999L, 2L), raw(1000)), path)
  expect_error(cuplyr_elf_dynamic(path), "implausible")
})

test_that("a failed download says why: download.file()'s warnings are in the error", {
  local_mocked_bindings(
    download.file = function(...) {
      warning("cannot open URL 'https://example.invalid/x.whl': HTTP status was '404 Not Found'")
      stop("cannot open URL 'https://example.invalid/x.whl'")
    },
    .package = "utils"
  )
  err <- expect_error(cuplyr_download_file("https://example.invalid/x.whl", tempfile()))
  expect_match(conditionMessage(err), "404 Not Found", fixed = TRUE)
})

test_that("try() and error handlers let an interrupt out of cuplyr_install()", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  local_mocked_bindings(cuplyr_download_file = function(...) rlang::interrupt())

  got <- tryCatch(try(cuplyr_install(quiet = TRUE), silent = TRUE), interrupt = function(cnd) "interrupt")

  expect_identical(got, "interrupt")
  expect_cache_untouched(ev$cache)
})

test_that("a failure that is not the installer's own is still a cuplyr_install_error", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  local_mocked_bindings(cuplyr_child_load = function(...) stop("simulated bug in the loader"))

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")

  expect_match(conditionMessage(err), "simulated bug", fixed = TRUE)
  expect_s3_class(err$parent, "error")
  expect_cache_untouched(ev$cache)
})

test_that("cleaning removes nothing when this version's own lockfiles can't be read", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  info <- cuplyr_install(quiet = TRUE)
  broken <- withr::local_tempdir("p179-nolock-")
  p179_use_lock(broken)

  expect_error(cuplyr_cache_clean(), class = "cuplyr_install_error", regexp = "removes nothing")

  expect_true(dir.exists(info$runtime_path))
  expect_true(dir.exists(info$binding_path))
  expect_false(dir.exists(file.path(ev$cache, "install.lock")))
})

test_that("a lock moved aside by mistake is put back when its owner is not the dead one", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  lock <- file.path(ev$cache, "install.lock")
  dir.create(lock, recursive = TRUE)
  dead <- as.integer(system("sh -c 'echo $$'", intern = TRUE))
  host <- Sys.info()[["nodename"]]
  writeLines(c(paste("PID:", dead), paste("Host:", host)), file.path(lock, "owner"))
  # Between the stale judgement and the rename a faster waiter replaces the dead
  # owner's lock by its own (a live process: this one). The slower waiter's
  # rename takes that one, and must put it back.
  calls <- 0L
  real <- cuplyr_lock_owner
  local_mocked_bindings(cuplyr_lock_owner = function(lock_dir) {
    calls <<- calls + 1L
    if (calls == 1L) {
      owner <- real(lock_dir)
      writeLines(c(paste("PID:", Sys.getpid()), paste("Host:", host)), file.path(lock_dir, "owner"))
      return(owner)
    }
    real(lock_dir)
  })
  withr::local_options(cuplyr.install_lock_timeout = 1)

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = "gave up")

  expect_true(dir.exists(lock))
  expect_identical(real(lock)$pid, Sys.getpid())
})
