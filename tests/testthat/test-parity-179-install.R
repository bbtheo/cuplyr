# #179: cuplyr_install() against fake wheels served from file:// URLs (see
# helper-parity-179.R). Layout under CUPLYR_CACHE_DIR:
#   runtime-v1/linux-x86_64/<runtime_id>/{lib/, tools/patchelf, licenses/, inventory.tsv, COMPLETE}
#   bindings-v1/linux-x86_64/r-<minor>/<binding id>/<runtime_id>/{lib/cuplyr.so + links, inventory.tsv, COMPLETE}

p179_runtime_dir <- function(cache, info) {
  file.path(cache, "runtime-v1", "linux-x86_64", info$runtime_id)
}

# --- a good install --------------------------------------------------------------

test_that("an install lays out the runtime flat, with tools, licences, inventory and marker", {
  fx <- p179_start()

  info <- cuplyr_install(quiet = TRUE)

  expect_s3_class(info, "cuplyr_backend_info")
  expect_true(info$runtime_installed)
  expect_true(info$binding_installed)
  expect_match(info$runtime_id, "^[0-9a-f]{16}$")
  rt <- p179_runtime_dir(fx$cache, info)
  expect_identical(normalizePath(info$runtime_path), normalizePath(rt))
  lib <- file.path(rt, "lib")
  # the listed members, flat, plus the SONAME link; no build-only member
  expect_setequal(list.files(lib), c("libbar.so", "libfoo.so.1.0", "libfoo.so.1"))
  expect_identical(Sys.readlink(file.path(lib, "libfoo.so.1")), "libfoo.so.1.0")
  expect_identical(p179_sha256(file.path(lib, "libfoo.so.1.0")), p179_sha256(fx$libs$foo))
  expect_identical(p179_sha256(file.path(lib, "libbar.so")), p179_sha256(fx$libs$bar))
  expect_true(file.exists(file.path(rt, "tools", "patchelf")))
  expect_true(file.access(file.path(rt, "tools", "patchelf"), 1L) == 0L)
  # licence files are kept per package
  expect_identical(readLines(file.path(rt, "licenses", "libbar-cu13", "LICENSE")),
                   "fake licence for libbar")
  expect_identical(readLines(file.path(rt, "licenses", "nvidia-foo", "LICENSE")),
                   "fake licence for nvidia-foo")
  expect_true(file.exists(file.path(rt, "COMPLETE")))
  inv <- utils::read.delim(file.path(rt, "inventory.tsv"), colClasses = "character")
  expect_true(all(c("file", "size", "sha256") %in% names(inv)))
  expect_true(all(c("lib/libbar.so", "lib/libfoo.so.1.0", "tools/patchelf") %in% inv$file))
  for (i in seq_len(nrow(inv))) {
    expect_identical(inv$sha256[[i]], p179_sha256(file.path(rt, inv$file[[i]])), info = inv$file[[i]])
  }
  # no wheels, staging or lock left behind at the root
  expect_setequal(list.files(fx$cache, all.files = TRUE, no.. = TRUE), c("runtime-v1", "bindings-v1"))
  # nothing written to the R user cache
  expect_length(p179_tree(fx$user), 0L)
})

test_that("the binding goes under its R minor and runtime, next to links to the runtime", {
  fx <- p179_start()

  info <- cuplyr_install(quiet = TRUE)

  bdir <- normalizePath(info$binding_path)
  expect_true(startsWith(bdir, normalizePath(file.path(fx$cache, "bindings-v1", "linux-x86_64",
                                                      paste0("r-", p179_r_minor())))))
  expect_identical(basename(bdir), info$runtime_id)
  so <- file.path(bdir, "lib", "cuplyr.so")
  expect_identical(p179_sha256(so), p179_sha256(fx$libs$so))
  for (f in c("libbar.so", "libfoo.so.1", "libfoo.so.1.0")) {
    link <- file.path(bdir, "lib", f)
    expect_true(nzchar(Sys.readlink(link)), info = f)
    expect_identical(normalizePath(link), normalizePath(file.path(info$runtime_path, "lib", f)), info = f)
    # relative, so the cache directory can move
    expect_false(startsWith(Sys.readlink(link), "/"), info = f)
  }
  expect_true(file.exists(file.path(bdir, "COMPLETE")))
  expect_true(file.exists(file.path(bdir, "inventory.tsv")))
})

test_that("patchelf from the lock sets RPATH $ORIGIN on every library, the binding too", {
  fx <- p179_start()

  info <- cuplyr_install(quiet = TRUE)

  log <- readLines(fx$log)
  for (f in c(file.path("lib", "libbar.so"), file.path("lib", "libfoo.so.1.0"), file.path("lib", "cuplyr.so"))) {
    hit <- grep(paste0("/", f, "$"), log, value = TRUE)
    expect_length(hit, 1L)
    expect_match(hit, "^--force-rpath --set-rpath \\$ORIGIN ", info = f)
  }
})

test_that("a second call installs nothing and downloads nothing", {
  fx <- p179_start()
  first <- cuplyr_install(quiet = TRUE)
  stamp <- file.info(file.path(first$runtime_path, "COMPLETE"))$mtime
  unlink(fx$srv, recursive = TRUE) # any download would now fail

  second <- cuplyr_install(quiet = TRUE)

  expect_true(second$runtime_installed)
  expect_true(second$binding_installed)
  expect_identical(file.info(file.path(second$runtime_path, "COMPLETE"))$mtime, stamp)
})

test_that("reinstall = TRUE replaces an install only once the new one has passed", {
  fx <- p179_start()
  first <- cuplyr_install(quiet = TRUE)
  before <- p179_tree(fx$cache)
  unlink(fx$srv, recursive = TRUE)

  expect_error(cuplyr_install(reinstall = TRUE, quiet = TRUE), class = "cuplyr_install_error")

  # the working install is still there, unchanged
  expect_identical(p179_tree(fx$cache), before)
  expect_true(cuplyr_backend_info()$runtime_installed)
  expect_true(cuplyr_backend_info()$binding_installed)
})

test_that("the runtime id ignores URLs and build rows and follows the runtime rows", {
  fx <- p179_start(lock = FALSE)
  base_id <- local({ p179_use_lock(p179_lock_dir(fx)); cuplyr_backend_info()$runtime_id })

  moved <- fx$rows
  moved$url <- paste0("https://mirror.invalid/", moved$filename)
  moved$version[moved$role == "build"] <- "13.3.2"
  same_id <- local({ p179_use_lock(p179_lock_dir(fx, rows = moved)); cuplyr_backend_info()$runtime_id })

  bumped <- p179_old_rows(fx, "1.0.1")
  other_id <- local({ p179_use_lock(p179_lock_dir(fx, rows = bumped)); cuplyr_backend_info()$runtime_id })

  expect_match(base_id, "^[0-9a-f]{16}$")
  expect_identical(same_id, base_id)
  expect_false(identical(other_id, base_id))
})

test_that("CUPLYR_BACKEND_MIRROR (file://) serves every file by name, with the same checks", {
  fx <- p179_start(lock = FALSE)
  p179_use_lock(p179_unreachable_lock(fx))
  withr::local_envvar(CUPLYR_BACKEND_MIRROR = paste0("file://", fx$srv))

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
  expect_true(info$binding_installed)
})

test_that("the mirror argument wins over the variable, and http:// mirrors are refused", {
  fx <- p179_start(lock = FALSE)
  p179_use_lock(p179_unreachable_lock(fx))
  withr::local_envvar(CUPLYR_BACKEND_MIRROR = "file:///nonexistent-mirror")

  expect_error(cuplyr_install(mirror = "http://example.com/wheels", quiet = TRUE),
               class = "cuplyr_install_error", regexp = "http")
  expect_false(dir.exists(file.path(fx$cache, "runtime-v1")))

  info <- cuplyr_install(mirror = paste0("file://", fx$srv), quiet = TRUE)
  expect_true(info$runtime_installed)
})

# --- download failures -------------------------------------------------------------

test_that("a wheel whose size differs from the lock is rejected and not kept", {
  fx <- p179_start(lock = FALSE)
  rows <- fx$rows
  rows$size[[1]] <- as.character(as.numeric(rows$size[[1]]) + 1)
  p179_use_lock(p179_lock_dir(fx, rows = rows))

  p179_expect_refused(fx, paste0(rows$filename[[1]], ".*size|size.*", rows$filename[[1]]))
  expect_false(cuplyr_backend_info()$runtime_installed)
})

test_that("a wheel whose sha256 differs from the lock is rejected and not kept", {
  fx <- p179_start(lock = FALSE)
  rows <- fx$rows
  rows$sha256[[2]] <- strrep("0", 64)
  p179_use_lock(p179_lock_dir(fx, rows = rows))

  p179_expect_refused(fx, "sha256")
})

test_that("an extracted member whose sha256 differs from the lock is rejected", {
  fx <- p179_start(lock = FALSE)
  rows <- fx$rows
  rows$members[[1]] <- paste0("libbar/lib64/libbar.so=", strrep("a", 64))
  p179_use_lock(p179_lock_dir(fx, rows = rows))

  p179_expect_refused(fx, "libbar/lib64/libbar.so")
})

test_that("a member the wheel does not contain is an error", {
  fx <- p179_start(lock = FALSE)
  rows <- fx$rows
  rows$members[[1]] <- paste0(rows$members[[1]], ",libbar/lib64/libnothere.so=", strrep("b", 64))
  p179_use_lock(p179_lock_dir(fx, rows = rows))

  p179_expect_refused(fx, "libnothere")
})

test_that("a binding archive that fails its sha256 leaves the runtime but no binding", {
  fx <- p179_start(lock = FALSE)
  brows <- fx$binding_rows
  brows$sha256 <- strrep("c", 64)
  p179_use_lock(p179_lock_dir(fx, binding_rows = brows))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = "sha256")
  info <- cuplyr_backend_info()
  expect_false(info$binding_installed)
  expect_false(any(grepl("^\\.cuplyr-(staging|trash)-", list.files(fx$cache, all.files = TRUE))))
})

test_that("a THIRD-PARTY-LICENSES.txt whose sha256 differs from the row's pin is refused and nothing of the binding is kept", {
  fx <- p179_start(lock = FALSE)
  brows <- fx$binding_rows
  pinned <- strrep("e", 64L)
  expect_match(brows$members, "THIRD-PARTY-LICENSES.txt=", fixed = TRUE)
  brows$members <- sub("(THIRD-PARTY-LICENSES\\.txt=)[0-9a-f]{64}", paste0("\\1", pinned), brows$members)
  expect_match(brows$members, pinned, fixed = TRUE)
  p179_use_lock(p179_lock_dir(fx, binding_rows = brows))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = paste0("THIRD-PARTY-LICENSES.txt.*the lock says ", pinned))
  info <- cuplyr_backend_info()
  expect_true(info$runtime_installed)
  expect_false(info$binding_installed)
  expect_false(any(grepl("^\\.cuplyr-(staging|trash)-", list.files(fx$cache, all.files = TRUE))))
  # no binding directory, so no licence file of it either
  expect_length(list.files(file.path(fx$cache, "bindings-v1"), recursive = TRUE, all.files = TRUE), 0L)
})

test_that("plain http URLs in the lock are refused before anything is downloaded", {
  fx <- p179_start(lock = FALSE)
  rows <- fx$rows
  rows$url[[2]] <- sub("^file://", "http://", rows$url[[2]])
  p179_use_lock(p179_lock_dir(fx, rows = rows))
  calls <- 0L
  local_mocked_bindings(cuplyr_download_file = function(url, destfile, ...) {
    calls <<- calls + 1L
    stop("no download expected")
  })

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = "http")
  expect_identical(calls, 0L)
  expect_false(dir.exists(file.path(fx$cache, "runtime-v1")))
})

test_that("a failed download is tried three times with a timeout of at least 600 s", {
  fx <- p179_start()
  withr::local_options(timeout = 60)
  real <- cuplyr_download_file
  calls <- 0L
  timeouts <- numeric()
  local_mocked_bindings(cuplyr_download_file = function(url, destfile, ...) {
    calls <<- calls + 1L
    timeouts <<- c(timeouts, getOption("timeout"))
    if (calls <= 2L) stop("simulated network error")
    real(url, destfile)
  })

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
  expect_true(all(timeouts >= 600))
  # four files (two runtime wheels, patchelf, the binding) plus the two retries
  expect_identical(calls, 4L + 2L)
  # the caller's option is restored
  expect_identical(getOption("timeout"), 60)
})

test_that("a download that keeps failing stops after three tries, naming the URL", {
  fx <- p179_start()
  calls <- 0L
  local_mocked_bindings(cuplyr_download_file = function(url, destfile, ...) {
    calls <<- calls + 1L
    stop("simulated network error")
  })

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = fx$rows$filename[[1]], fixed = TRUE)
  expect_identical(calls, 3L)
  p179_expect_nothing_installed(fx$cache)
})

# --- validation ------------------------------------------------------------------

test_that("a NEEDED entry that is neither bundled nor allowed is an error naming both", {
  fx <- p179_start(lock = FALSE)
  other <- file.path(fx$build, "elsewhere")
  dir.create(other)
  p179_cc(file.path(other, "libmissing.so.7"), "libmissing.so.7")
  bad <- p179_cc(file.path(other, "libbar.so"), "libbar.so",
                 needed = c("libfoo.so.1.0", "libmissing.so.7"), libdir = c(fx$build, other))
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, bad)))

  p179_expect_refused(fx, "libbar\\.so.*libmissing\\.so\\.7|libmissing\\.so\\.7.*libbar\\.so")
})

test_that("a library on the system allowlist may be NEEDED", {
  fx <- p179_start(lock = FALSE)
  ok <- p179_cc(file.path(fx$build, "libbar-m.so"), "libbar.so",
                code = "#include <math.h>\ndouble bar_sqrt(double x) { return sqrt(x); }",
                needed = "libfoo.so.1.0", libdir = fx$build, extra = c("-Wl,--no-as-needed", "-lm"))
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, ok)))

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
})

test_that("a library that keeps a RUNPATH after patchelf is refused", {
  fx <- p179_start(lock = FALSE)
  bad <- p179_cc(file.path(fx$build, "libbar-runpath.so"), "libbar.so",
                 needed = "libfoo.so.1.0", libdir = fx$build, rpath = NULL, runpath = "$ORIGIN")
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, bad)))

  # the fake patchelf changes nothing, so the RUNPATH is still there
  p179_expect_refused(fx, "RUNPATH")
})

test_that("a library whose RPATH is not exactly $ORIGIN is refused", {
  fx <- p179_start(lock = FALSE)
  bad <- p179_cc(file.path(fx$build, "libbar-abs.so"), "libbar.so",
                 needed = "libfoo.so.1.0", libdir = fx$build, rpath = "$ORIGIN:/opt/elsewhere/lib")
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, bad)))

  p179_expect_refused(fx, "RPATH.*/opt/elsewhere/lib|/opt/elsewhere/lib.*RPATH")
})

test_that("a bundled CUDA driver or cuFile is refused (the CUDA runtime is bundled since #313)", {
  for (name in c("libcuda.so.1", "libcufile.so.0")) {
    fx <- p179_start(lock = FALSE)
    lib <- p179_cc(file.path(fx$build, name), name)
    files <- stats::setNames(lib, paste0("nvidia/cu13/lib/", name))
    whl <- p179_make_zip(file.path(fx$srv, "nvidia_driver-1.0-py3-none-manylinux_2_28_x86_64.whl"), files)
    rows <- rbind(fx$rows, p179_row("runtime", "drv", "nvidia-driver", "1.0", whl, files, names(files)))
    p179_use_lock(p179_lock_dir(fx, rows = rows))

    expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
                 regexp = name, fixed = TRUE)
    expect_false(dir.exists(file.path(fx$cache, "runtime-v1", "linux-x86_64", cuplyr_backend_info()$runtime_id)))
  }
})

test_that("a binding whose routines differ from the manifest is refused, naming the routine", {
  fx <- p179_start(lock = FALSE)
  drop <- p179_manifest()$symbol[[1]]
  dir.create(file.path(fx$build, "short"))
  so <- p179_cc(file.path(fx$build, "short", "cuplyr.so"), "cuplyr.so",
                code = p179_binding_code(drop = drop), needed = "libbar.so", libdir = fx$build,
                extra = shQuote(paste0("-I", R.home("include"))))
  licence <- p179_licence_file()
  whl <- p179_make_zip(file.path(fx$srv, "cuplyr-binding-short.zip"),
                       c("cuplyr.so" = so, "THIRD-PARTY-LICENSES.txt" = licence))
  p179_use_lock(p179_lock_dir(fx, binding_rows = p179_binding_row(whl, so, licence = licence)))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = drop, fixed = TRUE)
  expect_false(cuplyr_backend_info()$binding_installed)
})

test_that("a library that cannot be loaded fails the child-process test-load", {
  fx <- p179_start(lock = FALSE)
  bad <- p179_cc(file.path(fx$build, "libbar-undef.so"), "libbar.so",
                 code = "extern int p179_no_such_symbol(void); int barfn(void) { return p179_no_such_symbol(); }",
                 needed = "libfoo.so.1.0", libdir = fx$build)
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, bad)))

  p179_expect_refused(fx, "p179_no_such_symbol", fixed = TRUE)
})

test_that("when the test-load fails only for lack of the NVIDIA driver, the install warns and completes", {
  fx <- p179_start()
  local_mocked_bindings(cuplyr_child_load = function(...) {
    list(ok = FALSE, message = "unable to load shared object 'x/libbar.so':\n  libcuda.so.1: cannot open shared object file: No such file or directory")
  })

  expect_warning(info <- cuplyr_install(quiet = TRUE), regexp = "driver")

  expect_true(info$runtime_installed)
  expect_true(info$binding_installed)
})

test_that("with a real patchelf, RUNPATH libraries end with RPATH $ORIGIN and no RUNPATH", {
  p179_skip_unless_tools()
  skip_if(!nzchar(Sys.which("readelf")), "readelf not available")
  pe <- Sys.getenv("CUPLYR_TEST_PATCHELF", unname(Sys.which("patchelf")))
  skip_if(!nzchar(pe) || !file.exists(pe), "no patchelf binary (set CUPLYR_TEST_PATCHELF)")
  fx <- p179_start(lock = FALSE)
  bar <- p179_cc(file.path(fx$build, "libbar-rp.so"), "libbar.so",
                 needed = "libfoo.so.1.0", libdir = fx$build, rpath = NULL, runpath = "/opt/build/lib")
  rows <- p179_swap_bar(fx, bar)
  f_pe <- stats::setNames(pe, "patchelf-0.17.2.4.data/scripts/patchelf")
  w_pe <- p179_make_zip(file.path(fx$srv, "patchelf-real-py3-none-manylinux_2_5_x86_64.whl"), f_pe)
  rows[rows$role == "tool", ] <- p179_row("tool", "patchelf", "patchelf", "0.17.2.4", w_pe, f_pe, names(f_pe))
  p179_use_lock(p179_lock_dir(fx, rows = rows))

  info <- cuplyr_install(quiet = TRUE)

  for (f in c(file.path(info$runtime_path, "lib", c("libbar.so", "libfoo.so.1.0")),
              file.path(info$binding_path, "lib", "cuplyr.so"))) {
    dyn <- p179_readelf(f)
    expect_identical(p179_readelf_field(dyn, "RPATH"), "$ORIGIN", info = f)
    expect_length(p179_readelf_field(dyn, "RUNPATH"), 0L)
  }
})

# --- preflight -----------------------------------------------------------------------

test_that("an unsupported platform stops before anything is written or downloaded", {
  fx <- p179_start()
  cases <- list(
    list(p = list(os = "Darwin", arch = "x86_64", glibc = NA_character_), re = "Linux"),
    list(p = list(os = "Linux", arch = "aarch64", glibc = "2.39"), re = "x86_64"),
    list(p = list(os = "Linux", arch = "x86_64", glibc = "2.17"), re = "2.28"),
    list(p = list(os = "Linux", arch = "x86_64", glibc = NA_character_), re = "glibc")
  )
  for (case in cases) {
    local({
      local_mocked_bindings(cuplyr_platform = function() case$p,
                            cuplyr_download_file = function(...) stop("no download expected"))
      expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = case$re)
    })
    expect_false(dir.exists(fx$cache))
  }
})

test_that("no published binding for this R minor stops before any download", {
  fx <- p179_start(lock = FALSE)
  brows <- fx$binding_rows
  brows$r_version <- "3.9"
  p179_use_lock(p179_lock_dir(fx, binding_rows = brows))
  local_mocked_bindings(cuplyr_download_file = function(...) stop("no download expected"))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = p179_r_minor(), fixed = TRUE)
  expect_false(dir.exists(fx$cache))
  expect_false(cuplyr_backend_info()$binding_available)
})

test_that("a binding row for other binding sources does not count", {
  fx <- p179_start(lock = FALSE)
  brows <- fx$binding_rows
  brows$source_sha256 <- strrep("d", 64)
  p179_use_lock(p179_lock_dir(fx, binding_rows = brows))

  expect_false(cuplyr_backend_info()$binding_available)
  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
  expect_false(dir.exists(fx$cache))
})

# --- interrupted and concurrent installs --------------------------------------------

test_that("leftovers of an interrupted install are removed and don't count as installed", {
  fx <- p179_start()
  id <- cuplyr_backend_info()$runtime_id
  # a killed run: a staging directory, and a runtime directory with no marker
  dir.create(file.path(fx$cache, ".cuplyr-staging-deadbeef", "lib"), recursive = TRUE)
  writeLines("partial", file.path(fx$cache, ".cuplyr-staging-deadbeef", "lib", "libcudf.so"))
  half <- file.path(fx$cache, "runtime-v1", "linux-x86_64", id)
  dir.create(file.path(half, "lib"), recursive = TRUE)
  writeLines("partial", file.path(half, "lib", "libbar.so"))
  expect_false(cuplyr_backend_info()$runtime_installed)

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
  expect_false(dir.exists(file.path(fx$cache, ".cuplyr-staging-deadbeef")))
  expect_identical(p179_sha256(file.path(half, "lib", "libbar.so")), p179_sha256(fx$libs$bar))
  expect_setequal(list.files(fx$cache, all.files = TRUE, no.. = TRUE), c("runtime-v1", "bindings-v1"))
})

test_that("an interrupt during the download leaves no staging directory and no lock", {
  fx <- p179_start()
  real <- cuplyr_download_file
  calls <- 0L
  local_mocked_bindings(cuplyr_download_file = function(url, destfile, ...) {
    calls <<- calls + 1L
    if (calls == 2L) rlang::interrupt()
    real(url, destfile)
  })

  # tryCatch() unwinds, as a user's Ctrl-C does; a calling handler (what
  # expect_condition() uses) can't stop an interrupt from halting the run
  got <- tryCatch(cuplyr_install(quiet = TRUE), interrupt = function(cnd) "interrupted")
  expect_identical(got, "interrupted")

  p179_expect_nothing_installed(fx$cache)
  expect_false(cuplyr_backend_info()$runtime_installed)
})

test_that("an install waits for a live lock holder and then gives up", {
  fx <- p179_start()
  lock <- file.path(fx$cache, "install.lock")
  p179_own_lock(lock) # this R process is alive
  withr::local_options(cuplyr.install_lock_timeout = 1)

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = as.character(Sys.getpid()), fixed = TRUE)
  expect_true(dir.exists(lock)) # someone else's lock is not removed
  expect_false(cuplyr_backend_info()$runtime_installed)
})

test_that("a lock left by a process that is gone is taken over", {
  fx <- p179_start()
  lock <- file.path(fx$cache, "install.lock")
  p179_own_lock(lock, p179_dead_pid())

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
  expect_false(dir.exists(lock))
})

test_that("an interrupt stays an interrupt: error handlers and try() don't catch it", {
  fx <- p179_start()
  local_mocked_bindings(cuplyr_download_file = function(...) rlang::interrupt())

  got <- tryCatch(cuplyr_install(quiet = TRUE),
                  error = function(cnd) "error", interrupt = function(cnd) "interrupt")

  expect_identical(got, "interrupt")
  p179_expect_nothing_installed(fx$cache)
})

test_that("reinstall = TRUE with the files available installs afresh", {
  fx <- p179_start()
  first <- cuplyr_install(quiet = TRUE)
  unlink(fx$log)

  second <- cuplyr_install(reinstall = TRUE, quiet = TRUE)

  expect_true(second$runtime_installed)
  expect_true(second$binding_installed)
  expect_identical(second$runtime_path, first$runtime_path)
  # patchelf ran again, so the files were laid out again
  expect_true(any(grepl("/lib/libbar.so$", readLines(fx$log))))
  expect_setequal(list.files(fx$cache, all.files = TRUE, no.. = TRUE), c("runtime-v1", "bindings-v1"))
  expect_true(all(cuplyr_runtime_audit()$status == "ok"))
})

test_that("a cache directory that can't be written fails at once, not as a busy lock", {
  fx <- p179_start()
  ro <- file.path(fx$base, "ro")
  dir.create(ro)
  p179_read_only(ro)
  withr::local_options(cuplyr.install_lock_timeout = 1)
  withr::local_envvar(CUPLYR_CACHE_DIR = file.path(ro, "cache"))

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")

  msg <- conditionMessage(err)
  expect_true(grepl(ro, msg, fixed = TRUE) || grepl(normalizePath(ro), msg, fixed = TRUE), info = msg)
  expect_no_match(msg, "another", ignore.case = TRUE)
})

test_that("an install with nothing to do writes nothing, even to a read-only cache", {
  fx <- p179_start()
  cuplyr_install(quiet = TRUE)
  p179_read_only(fx$cache)
  withr::local_options(cuplyr.install_lock_timeout = 1)

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
  expect_true(info$binding_installed)
})

test_that("an install never removes the user's own files in the cache directory", {
  fx <- p179_start()
  dir.create(file.path(fx$cache, "staging-photos"), recursive = TRUE)
  dir.create(file.path(fx$cache, "trash-20240115"))
  writeLines("mine", file.path(fx$cache, "staging-photos", "a.txt"))
  writeLines("mine", file.path(fx$cache, "trash-20240115", "b.txt"))
  writeLines("mine", file.path(fx$cache, "notes.txt"))

  cuplyr_install(quiet = TRUE)

  expect_identical(readLines(file.path(fx$cache, "staging-photos", "a.txt")), "mine")
  expect_identical(readLines(file.path(fx$cache, "trash-20240115", "b.txt")), "mine")
  expect_identical(readLines(file.path(fx$cache, "notes.txt")), "mine")
})

test_that("a stale lock that can't be moved fails at once instead of spinning", {
  fx <- p179_start()
  lock <- file.path(fx$cache, "install.lock")
  p179_own_lock(lock, p179_dead_pid())
  p179_read_only(fx$cache)
  withr::local_options(cuplyr.install_lock_timeout = 1)
  # a spinning loop would hang the suite; the time limit turns it into a failure
  setTimeLimit(elapsed = 60, transient = FALSE)
  withr::defer(setTimeLimit(elapsed = Inf))

  err_clean <- expect_error(cuplyr_cache_clean(), class = "cuplyr_install_error")
  err_install <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")

  for (msg in c(conditionMessage(err_clean), conditionMessage(err_install))) {
    expect_match(msg, "install.lock", fixed = TRUE)
    expect_no_match(msg, "time limit", ignore.case = TRUE)
  }
  expect_true(dir.exists(lock))
})

test_that("a stale lock that another waiter replaced is waited for, not reported as unremovable", {
  fx <- p179_start()
  lock <- file.path(fx$cache, "install.lock")
  p179_own_lock(lock, p179_dead_pid())
  # Between this call's stale judgement and its move, another waiter breaks the
  # dead lock and takes a new one (a live process: this one, another token), and
  # this call's move fails.
  real <- cuplyr_scratch_name
  raced <- FALSE
  local_mocked_bindings(cuplyr_scratch_name = function(kind) {
    if (kind == "trash" && !raced) {
      raced <<- TRUE
      unlink(lock, recursive = TRUE)
      p179_own_lock(lock, extra = "Token: other")
      return(file.path("no-such-dir", real(kind)))
    }
    real(kind)
  })
  withr::local_options(cuplyr.install_lock_timeout = 1)

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = "gave up")
  expect_true(raced)
  expect_identical(cuplyr_lock_owner(lock)$token, "other")
})

# --- hostile or damaged files, download failures, interrupts, unreadable locks ----

test_that("a library whose SONAME is libcuda.so.1 is refused, whatever its file name", {
  fx <- p179_start(lock = FALSE)
  bad <- p179_cc(file.path(fx$build, "libbar-driver.so"), "libcuda.so.1",
                 needed = "libfoo.so.1.0", libdir = fx$build)
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, bad)))

  p179_expect_refused(fx, "libcuda\\.so\\.1.*never bundled")
})

test_that("a SONAME that is a path is refused", {
  fx <- p179_start(lock = FALSE)
  bad <- p179_cc(file.path(fx$build, "libbar-path.so"), "../escape.so.1",
                 needed = "libfoo.so.1.0", libdir = fx$build)
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, bad)))

  p179_expect_refused(fx, "plain file name")
  expect_false(file.exists(file.path(fx$cache, "escape.so.1")))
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
  fx <- p179_start()
  local_mocked_bindings(cuplyr_download_file = function(...) rlang::interrupt())

  got <- tryCatch(try(cuplyr_install(quiet = TRUE), silent = TRUE), interrupt = function(cnd) "interrupt")

  expect_identical(got, "interrupt")
  p179_expect_nothing_installed(fx$cache)
})

test_that("a failure that is not the installer's own is still a cuplyr_install_error", {
  fx <- p179_start()
  local_mocked_bindings(cuplyr_child_load = function(...) stop("simulated bug in the loader"))

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")

  expect_match(conditionMessage(err), "simulated bug", fixed = TRUE)
  expect_s3_class(err$parent, "error")
  p179_expect_nothing_installed(fx$cache)
})

test_that("cleaning removes nothing when this version's own lockfiles can't be read", {
  fx <- p179_start()
  info <- cuplyr_install(quiet = TRUE)
  broken <- withr::local_tempdir("p179-nolock-")
  p179_use_lock(broken)

  expect_error(cuplyr_cache_clean(), class = "cuplyr_install_error", regexp = "removes nothing")

  expect_true(dir.exists(info$runtime_path))
  expect_true(dir.exists(info$binding_path))
  expect_false(dir.exists(file.path(fx$cache, "install.lock")))
})

test_that("a lock moved aside by mistake is put back when its owner is not the dead one", {
  fx <- p179_start()
  lock <- file.path(fx$cache, "install.lock")
  p179_own_lock(lock, p179_dead_pid())
  # Between the stale judgement and the rename a faster waiter replaces the dead
  # owner's lock by its own (a live process: this one). The slower waiter's
  # rename takes that one, and must put it back.
  calls <- 0L
  real <- cuplyr_lock_owner
  local_mocked_bindings(cuplyr_lock_owner = function(lock_dir) {
    calls <<- calls + 1L
    if (calls == 1L) {
      owner <- real(lock_dir)
      p179_own_lock(lock_dir)
      return(owner)
    }
    real(lock_dir)
  })
  withr::local_options(cuplyr.install_lock_timeout = 1)

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = "gave up")

  expect_true(dir.exists(lock))
  expect_identical(real(lock)$pid, Sys.getpid())
})

# --- the lock, the cache root, the inventory, the hints ------------------------------

test_that("an interrupt just after the lock is taken still releases it", {
  fx <- p179_start()
  lock <- file.path(fx$cache, "install.lock")
  real <- cuplyr_lock_claim
  local_mocked_bindings(cuplyr_lock_claim = function(...) {
    real(...)
    rlang::interrupt()
  })

  got <- tryCatch(cuplyr_install(quiet = TRUE), interrupt = function(cnd) "interrupt")
  expect_identical(got, "interrupt")
  expect_false(dir.exists(lock))

  got <- tryCatch(cuplyr_cache_clean(), interrupt = function(cnd) "interrupt")
  expect_identical(got, "interrupt")
  expect_false(dir.exists(lock))
  expect_false(any(grepl("^\\.cuplyr-", p179_tree(fx$cache))), info = paste(p179_tree(fx$cache), collapse = ", "))
})

test_that("a lock without a readable owner is waited for, never taken over", {
  fx <- p179_start()
  lock <- file.path(fx$cache, "install.lock")
  dir.create(lock, recursive = TRUE)
  Sys.setFileTime(lock, as.POSIXct("2020-01-01", tz = "UTC"))
  withr::local_options(cuplyr.install_lock_timeout = 1)

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = "no readable owner")
  expect_true(dir.exists(lock))
})

test_that("cleaning says it waits behind a running install, unless quiet", {
  fx <- p179_start()
  lock <- file.path(fx$cache, "install.lock")
  p179_own_lock(lock) # this R process is alive
  withr::local_options(cuplyr.install_lock_timeout = 1)

  expect_message(
    expect_error(cuplyr_cache_clean(), class = "cuplyr_install_error", regexp = "gave up"),
    "Waiting for another cuplyr install"
  )
  expect_no_message(expect_error(cuplyr_cache_clean(quiet = TRUE), class = "cuplyr_install_error"))
  # a lock with this process's PID that the call didn't take is not released
  expect_true(dir.exists(lock))
})

test_that("a relative CUPLYR_CACHE_DIR is the same directory before and after an install", {
  fx <- p179_start()
  withr::local_dir(fx$base)
  withr::local_envvar(CUPLYR_CACHE_DIR = "relcache")

  before <- cuplyr_backend_info()$cache_dir
  info <- cuplyr_install(quiet = TRUE)

  expect_identical(before, file.path(normalizePath(fx$base), "relcache"))
  expect_identical(info$cache_dir, before)
  expect_true(info$runtime_installed)
})

test_that("cleaning everything keeps a cache root that is a symlink, and its target", {
  fx <- p179_start()
  target <- file.path(fx$base, "real-cache")
  dir.create(target)
  expect_true(file.symlink(target, fx$cache))
  cuplyr_install(quiet = TRUE)

  cuplyr_cache_clean(all = TRUE)

  expect_true(nzchar(Sys.readlink(fx$cache)))
  expect_true(dir.exists(target))
  expect_length(list.files(target, all.files = TRUE, no.. = TRUE), 0L)
})

test_that("the binding's inventory doesn't hash the runtime's libraries a second time", {
  fx <- p179_start()
  info <- cuplyr_install(quiet = TRUE)

  inv <- utils::read.delim(file.path(info$binding_path, "inventory.tsv"), colClasses = "character",
                           na.strings = character())
  links <- nzchar(inv$link)
  expect_true(any(links))
  expect_true(all(inv$sha256[links] == ""))
  expect_true(all(nzchar(inv$sha256[!links])))
  expect_true(all(cuplyr_runtime_audit()$status == "ok"))
})

test_that("after an upgrade the install says what cuplyr_cache_clean() would free, and deletes nothing", {
  fx <- p179_start(lock = FALSE)
  old_rows <- p179_old_rows(fx)
  old_lock <- p179_lock_dir(fx, rows = old_rows)
  new_lock <- p179_lock_dir(fx)
  local({
    p179_use_lock(old_lock)
    expect_no_message(cuplyr_install(), message = "cuplyr_cache_clean")
  })
  p179_use_lock(new_lock)

  expect_message(cuplyr_install(), "cuplyr_cache_clean\\(\\) removes them")

  old <- local({ p179_use_lock(old_lock); cuplyr_backend_info() })
  expect_true(old$runtime_installed)
  expect_true(old$binding_installed)
})
