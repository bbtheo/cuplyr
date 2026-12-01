# #179: cuplyr_backend_info(), cuplyr_runtime_audit(), cuplyr_cache_clean(),
# and the ELF reader the installer validates with (no readelf needed on user
# machines). Fixture: helper-parity-179.R.

# --- cuplyr_backend_info() ------------------------------------------------------

test_that("backend info on an empty cache reports nothing installed and writes nothing", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))

  info <- cuplyr_backend_info()

  expect_s3_class(info, "cuplyr_backend_info")
  expect_identical(normalizePath(info$cache_dir, mustWork = FALSE),
                   normalizePath(ev$cache, mustWork = FALSE))
  expect_identical(info$platform, "linux-x86_64")
  expect_identical(info$r_version, p179_r_minor())
  expect_identical(info$rapids, "0.0.1")
  expect_identical(info$cuda, "13.3")
  expect_match(info$runtime_id, "^[0-9a-f]{16}$")
  expect_false(info$runtime_installed)
  expect_true(info$binding_available)
  expect_false(info$binding_installed)
  expect_true("loaded_binding" %in% names(info))
  expect_false(dir.exists(ev$cache))
  expect_length(p179_tree(ev$user), 0L)
  expect_output(print(info), "runtime", ignore.case = TRUE)
})

test_that("the cache defaults to tools::R_user_dir('cuplyr', 'cache')", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  withr::local_envvar(CUPLYR_CACHE_DIR = NA)

  info <- cuplyr_backend_info()

  expect_identical(normalizePath(info$cache_dir, mustWork = FALSE),
                   normalizePath(tools::R_user_dir("cuplyr", "cache"), mustWork = FALSE))
  expect_true(startsWith(normalizePath(info$cache_dir, mustWork = FALSE),
                         normalizePath(ev$user)))
  expect_false(dir.exists(info$cache_dir))
})

test_that("backend info reports the binding the session has loaded", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))

  info <- cuplyr_backend_info()

  loaded <- .cuplyr_binding$path
  if (is.null(loaded)) {
    expect_true(is.na(info$loaded_binding))
  } else {
    expect_identical(info$loaded_binding, loaded)
  }
})

test_that("backend info after an install points at the runtime and binding", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  cuplyr_install(quiet = TRUE)

  info <- cuplyr_backend_info()

  expect_true(info$runtime_installed)
  expect_true(info$binding_installed)
  expect_true(dir.exists(info$runtime_path))
  expect_true(file.exists(file.path(info$binding_path, "lib", "cuplyr.so")))
})

# --- cuplyr_runtime_audit() ---------------------------------------------------------

test_that("the audit of a fresh install is all ok", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  info <- cuplyr_install(quiet = TRUE)

  res <- cuplyr_runtime_audit()

  expect_s3_class(res, "data.frame")
  expect_true(all(c("path", "status") %in% names(res)))
  expect_true(nrow(res) >= 4L)
  expect_true(all(res$status == "ok"), info = paste(res$path[res$status != "ok"], collapse = ", "))
  expect_true(any(endsWith(res$path, "libbar.so")))
  expect_true(any(endsWith(res$path, "cuplyr.so")))
})

test_that("the audit finds modified, missing and unexpected files", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  info <- cuplyr_install(quiet = TRUE)
  lib <- file.path(info$runtime_path, "lib")
  con <- file(file.path(lib, "libbar.so"), "r+b")
  seek(con, 200L, rw = "write")
  writeBin(as.raw(0xff), con)
  close(con)
  unlink(file.path(lib, "libfoo.so.1.0"))
  writeLines("stray", file.path(lib, "libstray.so"))
  unlink(file.path(info$binding_path, "lib", "cuplyr.so"))

  res <- cuplyr_runtime_audit()

  status_of <- function(name) res$status[endsWith(res$path, paste0("/", name)) | res$path == name]
  expect_true("modified" %in% status_of("libbar.so"))
  expect_true("missing" %in% status_of("libfoo.so.1.0"))
  expect_true("unexpected" %in% status_of("libstray.so"))
  expect_true("missing" %in% status_of("cuplyr.so"))
})

test_that("the audit with nothing installed returns no rows", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))

  res <- suppressMessages(cuplyr_runtime_audit())

  expect_s3_class(res, "data.frame")
  expect_identical(nrow(res), 0L)
  expect_false(dir.exists(ev$cache))
})

# --- cuplyr_cache_clean() -----------------------------------------------------------

test_that("cleaning removes runtimes and bindings of another lock and keeps the current ones", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  old_rows <- fx$rows
  old_rows$version[old_rows$package == "libbar-cu13"] <- "0.9.0"
  old_lock <- p179_lock_dir(fx, rows = old_rows)
  new_lock <- p179_lock_dir(fx)
  old <- local({ p179_use_lock(old_lock); cuplyr_install(quiet = TRUE) })
  p179_use_lock(new_lock)
  new <- cuplyr_install(quiet = TRUE)
  expect_false(identical(old$runtime_id, new$runtime_id))
  dir.create(file.path(ev$cache, ".cuplyr-trash-0123abcd"))

  removed <- cuplyr_cache_clean()

  expect_false(dir.exists(old$runtime_path))
  expect_false(dir.exists(old$binding_path))
  expect_false(dir.exists(file.path(ev$cache, ".cuplyr-trash-0123abcd")))
  expect_true(dir.exists(new$runtime_path))
  expect_true(dir.exists(new$binding_path))
  expect_true(cuplyr_backend_info()$runtime_installed)
  expect_true(cuplyr_backend_info()$binding_installed)
  expect_true(normalizePath(old$runtime_path, mustWork = FALSE) %in%
                normalizePath(removed, mustWork = FALSE))
  expect_true(all(cuplyr_runtime_audit()$status == "ok"))
})

test_that("cleaning leaves bindings of other R versions and the runtime they use", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  old_rows <- fx$rows
  old_rows$version[old_rows$package == "libbar-cu13"] <- "0.9.0"
  old <- local({ p179_use_lock(p179_lock_dir(fx, rows = old_rows)); cuplyr_install(quiet = TRUE) })
  # pretend the old binding belongs to another R minor
  minor_dir <- dirname(dirname(old$binding_path))
  other_minor <- file.path(dirname(minor_dir), "r-3.9")
  expect_true(file.rename(minor_dir, other_minor))
  p179_use_lock(p179_lock_dir(fx))
  cuplyr_install(quiet = TRUE)

  cuplyr_cache_clean()

  expect_true(dir.exists(other_minor))
  expect_true(dir.exists(old$runtime_path))
})

test_that("cleaning with all = TRUE removes what it installed and nothing else", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  cuplyr_install(quiet = TRUE)
  keep <- file.path(ev$cache, "notes.txt")
  writeLines("not cuplyr's", keep)

  cuplyr_cache_clean(all = TRUE)

  expect_identical(list.files(ev$cache, all.files = TRUE, no.. = TRUE), "notes.txt")
  expect_identical(readLines(keep), "not cuplyr's")
  expect_false(cuplyr_backend_info()$runtime_installed)

  unlink(keep)
  cuplyr_cache_clean(all = TRUE)
  expect_false(dir.exists(ev$cache))
})

test_that("cleaning an empty or missing cache is a no-op", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))

  expect_length(cuplyr_cache_clean(), 0L)
  expect_false(dir.exists(ev$cache))
})

# --- the ELF reader -----------------------------------------------------------------

test_that("cuplyr_elf_dynamic() reads NEEDED, SONAME, RPATH and RUNPATH like readelf", {
  p179_skip_unless_tools()
  skip_if(!nzchar(Sys.which("readelf")), "readelf not available")
  fx <- p179_fixture()
  libs <- list(
    fx$libs$foo,
    fx$libs$bar,
    fx$libs$so,
    p179_cc(file.path(fx$build, "librp.so"), "librp.so.2", needed = "libfoo.so.1.0",
            libdir = fx$build, rpath = NULL, runpath = "$ORIGIN:/opt/x/lib"),
    p179_cc(file.path(fx$build, "libnone.so"), "libnone.so", rpath = NULL)
  )
  for (lib in libs) {
    dyn <- p179_readelf(lib)
    got <- cuplyr_elf_dynamic(lib)
    expect_identical(got$needed, p179_readelf_field(dyn, "NEEDED"), info = lib)
    sn <- p179_readelf_field(dyn, "SONAME")
    expect_identical(got$soname, if (length(sn)) sn else NA_character_, info = lib)
    rp <- p179_readelf_field(dyn, "RPATH")
    rn <- p179_readelf_field(dyn, "RUNPATH")
    expect_identical(got$rpath, if (length(rp)) rp else NA_character_, info = lib)
    expect_identical(got$runpath, if (length(rn)) rn else NA_character_, info = lib)
  }
})

test_that("cuplyr_elf_dynamic() refuses a file that is not a 64-bit ELF library", {
  p179_skip_unless_tools()
  f <- withr::local_tempfile()
  writeLines("not an ELF file", f)
  expect_error(cuplyr_elf_dynamic(f), "ELF")
  expect_error(cuplyr_elf_dynamic(file.path(tempdir(), "no-such-file.so")))
})

# CUPLYR_TEST_LIBCUDF: the path of a libcudf.so from the wheel (a large real
# library; the dynamic section sits far from the start of the file).
test_that("cuplyr_elf_dynamic() reads the real libcudf when one is given", {
  skip_if(!nzchar(Sys.which("readelf")), "readelf not available")
  lib <- Sys.getenv("CUPLYR_TEST_LIBCUDF")
  skip_if(!nzchar(lib) || !file.exists(lib), "no libcudf.so given (CUPLYR_TEST_LIBCUDF)")
  dyn <- p179_readelf(lib)
  got <- cuplyr_elf_dynamic(lib)
  expect_identical(got$needed, p179_readelf_field(dyn, "NEEDED"))
  expect_identical(got$soname, p179_readelf_field(dyn, "SONAME"))
  expect_identical(got$runpath, p179_readelf_field(dyn, "RUNPATH"))
})

test_that("cleaning an existing empty cache, or one holding only a runtime, works", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  dir.create(ev$cache)
  p179_use_lock(p179_lock_dir(fx))

  expect_length(cuplyr_cache_clean(), 0L)
  expect_true(dir.exists(ev$cache))

  # a failed binding download leaves the runtime alone in the cache
  old_rows <- fx$rows
  old_rows$version[old_rows$package == "libbar-cu13"] <- "0.9.0"
  bad_binding <- fx$binding_rows
  bad_binding$sha256 <- strrep("c", 64)
  old <- local({
    p179_use_lock(p179_lock_dir(fx, rows = old_rows, binding_rows = bad_binding))
    expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
    cuplyr_backend_info()
  })
  expect_true(old$runtime_installed)
  expect_false(old$binding_installed)

  removed <- cuplyr_cache_clean()

  expect_false(dir.exists(old$runtime_path))
  expect_true(normalizePath(old$runtime_path, mustWork = FALSE) %in%
                normalizePath(removed, mustWork = FALSE))
})

test_that("cleaning never removes the user's own files, even with all = TRUE", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  cuplyr_install(quiet = TRUE)
  dir.create(file.path(ev$cache, "staging-photos"))
  dir.create(file.path(ev$cache, "trash-20240115"))
  writeLines("mine", file.path(ev$cache, "staging-photos", "a.txt"))
  writeLines("mine", file.path(ev$cache, "trash-20240115", "b.txt"))

  cuplyr_cache_clean()
  expect_identical(readLines(file.path(ev$cache, "staging-photos", "a.txt")), "mine")
  expect_identical(readLines(file.path(ev$cache, "trash-20240115", "b.txt")), "mine")

  cuplyr_cache_clean(all = TRUE)
  expect_setequal(list.files(ev$cache, all.files = TRUE, no.. = TRUE),
                  c("staging-photos", "trash-20240115"))
  expect_identical(readLines(file.path(ev$cache, "staging-photos", "a.txt")), "mine")
  expect_false(cuplyr_backend_info()$runtime_installed)
})

test_that("cleaning a cache that can't be written fails at once, not as a busy lock", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  cuplyr_install(quiet = TRUE)
  Sys.chmod(ev$cache, "555")
  withr::defer(Sys.chmod(ev$cache, "755"))
  skip_if(file.access(ev$cache, 2L) == 0L, "the directory is writable anyway (running as root?)")
  withr::local_options(cuplyr.install_lock_timeout = 1)

  err <- expect_error(cuplyr_cache_clean(all = TRUE), class = "cuplyr_install_error")

  msg <- conditionMessage(err)
  expect_true(grepl(ev$cache, msg, fixed = TRUE) || grepl(normalizePath(ev$cache), msg, fixed = TRUE), info = msg)
  expect_no_match(msg, "another", ignore.case = TRUE)
})
