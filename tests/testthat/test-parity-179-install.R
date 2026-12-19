# #179: cuplyr_install() against fake wheels served from file:// URLs (see
# helper-parity-179.R). Layout under CUPLYR_CACHE_DIR:
#   runtime-v1/linux-x86_64/<runtime_id>/{lib/, tools/patchelf, licenses/, inventory.tsv, COMPLETE}
#   bindings-v1/linux-x86_64/r-<minor>/<binding id>/<runtime_id>/{lib/cuplyr.so + links, inventory.tsv, COMPLETE}

p179_runtime_dir <- function(cache, info) {
  file.path(cache, "runtime-v1", "linux-x86_64", info$runtime_id)
}

# --- a good install --------------------------------------------------------------

test_that("an install lays out the runtime flat, with tools, licences, inventory and marker", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))

  info <- cuplyr_install(quiet = TRUE)

  expect_s3_class(info, "cuplyr_backend_info")
  expect_true(info$runtime_installed)
  expect_true(info$binding_installed)
  expect_match(info$runtime_id, "^[0-9a-f]{16}$")
  rt <- p179_runtime_dir(ev$cache, info)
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
  expect_setequal(list.files(ev$cache, all.files = TRUE, no.. = TRUE), c("runtime-v1", "bindings-v1"))
  # nothing written to the R user cache
  expect_length(p179_tree(ev$user), 0L)
})

test_that("the binding goes under its R minor and runtime, next to links to the runtime", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))

  info <- cuplyr_install(quiet = TRUE)

  bdir <- normalizePath(info$binding_path)
  expect_true(startsWith(bdir, normalizePath(file.path(ev$cache, "bindings-v1", "linux-x86_64",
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
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))

  info <- cuplyr_install(quiet = TRUE)

  log <- readLines(ev$log)
  for (f in c(file.path("lib", "libbar.so"), file.path("lib", "libfoo.so.1.0"), file.path("lib", "cuplyr.so"))) {
    hit <- grep(paste0("/", f, "$"), log, value = TRUE)
    expect_length(hit, 1L)
    expect_match(hit, "^--force-rpath --set-rpath \\$ORIGIN ", info = f)
  }
})

test_that("a second call installs nothing and downloads nothing", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  first <- cuplyr_install(quiet = TRUE)
  stamp <- file.info(file.path(first$runtime_path, "COMPLETE"))$mtime
  unlink(fx$srv, recursive = TRUE) # any download would now fail

  second <- cuplyr_install(quiet = TRUE)

  expect_true(second$runtime_installed)
  expect_true(second$binding_installed)
  expect_identical(file.info(file.path(second$runtime_path, "COMPLETE"))$mtime, stamp)
})

test_that("reinstall = TRUE replaces an install only once the new one has passed", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  first <- cuplyr_install(quiet = TRUE)
  before <- p179_tree(ev$cache)
  unlink(fx$srv, recursive = TRUE)

  expect_error(cuplyr_install(reinstall = TRUE, quiet = TRUE), class = "cuplyr_install_error")

  # the working install is still there, unchanged
  expect_identical(p179_tree(ev$cache), before)
  expect_true(cuplyr_backend_info()$runtime_installed)
  expect_true(cuplyr_backend_info()$binding_installed)
})

test_that("the runtime id ignores URLs and build rows and follows the runtime rows", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  base_id <- local({ p179_use_lock(p179_lock_dir(fx)); cuplyr_backend_info()$runtime_id })

  moved <- fx$rows
  moved$url <- paste0("https://mirror.invalid/", moved$filename)
  moved$version[moved$role == "build"] <- "13.3.2"
  same_id <- local({ p179_use_lock(p179_lock_dir(fx, rows = moved)); cuplyr_backend_info()$runtime_id })

  bumped <- fx$rows
  bumped$version[bumped$package == "libbar-cu13"] <- "1.0.1"
  other_id <- local({ p179_use_lock(p179_lock_dir(fx, rows = bumped)); cuplyr_backend_info()$runtime_id })

  expect_match(base_id, "^[0-9a-f]{16}$")
  expect_identical(same_id, base_id)
  expect_false(identical(other_id, base_id))
})

test_that("CUPLYR_BACKEND_MIRROR (file://) serves every file by name, with the same checks", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  rows <- fx$rows
  rows$url <- paste0("https://files.invalid/x/", rows$filename)
  brows <- fx$binding_rows
  brows$url <- paste0("https://files.invalid/y/", brows$filename)
  p179_use_lock(p179_lock_dir(fx, rows = rows, binding_rows = brows))
  withr::local_envvar(CUPLYR_BACKEND_MIRROR = paste0("file://", fx$srv))

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
  expect_true(info$binding_installed)
})

test_that("the mirror argument wins over the variable, and http:// mirrors are refused", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  rows <- fx$rows
  rows$url <- paste0("https://files.invalid/x/", rows$filename)
  brows <- fx$binding_rows
  brows$url <- paste0("https://files.invalid/y/", brows$filename)
  p179_use_lock(p179_lock_dir(fx, rows = rows, binding_rows = brows))
  withr::local_envvar(CUPLYR_BACKEND_MIRROR = "file:///nonexistent-mirror")

  expect_error(cuplyr_install(mirror = "http://example.com/wheels", quiet = TRUE),
               class = "cuplyr_install_error", regexp = "http")
  expect_false(dir.exists(file.path(ev$cache, "runtime-v1")))

  info <- cuplyr_install(mirror = paste0("file://", fx$srv), quiet = TRUE)
  expect_true(info$runtime_installed)
})

# --- download failures -------------------------------------------------------------

p179_expect_nothing_installed <- function(cache) {
  left <- p179_tree(cache)
  expect_false(any(grepl("^\\.cuplyr-(staging|trash)-|install\\.lock", left)), info = paste(left, collapse = ", "))
  expect_false(any(file.exists(file.path(cache, left[grepl("/COMPLETE$", left)]))))
}

test_that("a wheel whose size differs from the lock is rejected and not kept", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  rows <- fx$rows
  rows$size[[1]] <- as.character(as.numeric(rows$size[[1]]) + 1)
  p179_use_lock(p179_lock_dir(fx, rows = rows))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = paste0(rows$filename[[1]], ".*size|size.*", rows$filename[[1]]))
  p179_expect_nothing_installed(ev$cache)
  expect_false(cuplyr_backend_info()$runtime_installed)
})

test_that("a wheel whose sha256 differs from the lock is rejected and not kept", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  rows <- fx$rows
  rows$sha256[[2]] <- strrep("0", 64)
  p179_use_lock(p179_lock_dir(fx, rows = rows))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = "sha256")
  p179_expect_nothing_installed(ev$cache)
})

test_that("an extracted member whose sha256 differs from the lock is rejected", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  rows <- fx$rows
  rows$members[[1]] <- paste0("libbar/lib64/libbar.so=", strrep("a", 64))
  p179_use_lock(p179_lock_dir(fx, rows = rows))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = "libbar/lib64/libbar.so")
  p179_expect_nothing_installed(ev$cache)
})

test_that("a member the wheel does not contain is an error", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  rows <- fx$rows
  rows$members[[1]] <- paste0(rows$members[[1]], ",libbar/lib64/libnothere.so=", strrep("b", 64))
  p179_use_lock(p179_lock_dir(fx, rows = rows))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = "libnothere")
  p179_expect_nothing_installed(ev$cache)
})

test_that("a binding archive that fails its sha256 leaves the runtime but no binding", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  brows <- fx$binding_rows
  brows$sha256 <- strrep("c", 64)
  p179_use_lock(p179_lock_dir(fx, binding_rows = brows))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = "sha256")
  info <- cuplyr_backend_info()
  expect_false(info$binding_installed)
  expect_false(any(grepl("^\\.cuplyr-(staging|trash)-", list.files(ev$cache, all.files = TRUE))))
})

test_that("a THIRD-PARTY-LICENSES.txt whose sha256 differs from the row's pin is refused and nothing of the binding is kept", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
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
  expect_false(any(grepl("^\\.cuplyr-(staging|trash)-", list.files(ev$cache, all.files = TRUE))))
  # no binding directory, so no licence file of it either
  expect_length(list.files(file.path(ev$cache, "bindings-v1"), recursive = TRUE, all.files = TRUE), 0L)
})

test_that("plain http URLs in the lock are refused before anything is downloaded", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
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
  expect_false(dir.exists(file.path(ev$cache, "runtime-v1")))
})

test_that("a failed download is tried three times with a timeout of at least 600 s", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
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
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  calls <- 0L
  local_mocked_bindings(cuplyr_download_file = function(url, destfile, ...) {
    calls <<- calls + 1L
    stop("simulated network error")
  })

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = fx$rows$filename[[1]], fixed = TRUE)
  expect_identical(calls, 3L)
  p179_expect_nothing_installed(ev$cache)
})

# --- validation ------------------------------------------------------------------

# Replace the libbar wheel by one holding `lib` as libbar/lib64/libbar.so.
p179_swap_bar <- function(fx, lib) {
  files <- c("libbar/lib64/libbar.so" = lib)
  whl <- p179_make_zip(file.path(fx$srv, "libbar_cu13-1.0.0-py3-none-manylinux_2_28_x86_64.whl"),
                       files, "libbar_cu13-1.0.0.dist-info", "fake licence for libbar")
  rows <- fx$rows
  rows[1, ] <- p179_row("runtime", "bar", "libbar-cu13", "1.0.0", whl, files, "libbar/lib64/libbar.so")
  rows
}

test_that("a NEEDED entry that is neither bundled nor allowed is an error naming both", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  other <- file.path(fx$build, "elsewhere")
  dir.create(other)
  p179_cc(file.path(other, "libmissing.so.7"), "libmissing.so.7")
  bad <- p179_cc(file.path(other, "libbar.so"), "libbar.so",
                 needed = c("libfoo.so.1.0", "libmissing.so.7"), libdir = c(fx$build, other))
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, bad)))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = "libbar\\.so.*libmissing\\.so\\.7|libmissing\\.so\\.7.*libbar\\.so")
  p179_expect_nothing_installed(ev$cache)
})

test_that("a library on the system allowlist may be NEEDED", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  ok <- p179_cc(file.path(fx$build, "libbar-m.so"), "libbar.so",
                code = "#include <math.h>\ndouble bar_sqrt(double x) { return sqrt(x); }",
                needed = "libfoo.so.1.0", libdir = fx$build, extra = c("-Wl,--no-as-needed", "-lm"))
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, ok)))

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
})

test_that("a library that keeps a RUNPATH after patchelf is refused", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  bad <- p179_cc(file.path(fx$build, "libbar-runpath.so"), "libbar.so",
                 needed = "libfoo.so.1.0", libdir = fx$build, rpath = NULL, runpath = "$ORIGIN")
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, bad)))

  # the fake patchelf changes nothing, so the RUNPATH is still there
  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = "RUNPATH")
  p179_expect_nothing_installed(ev$cache)
})

test_that("a library whose RPATH is not exactly $ORIGIN is refused", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  bad <- p179_cc(file.path(fx$build, "libbar-abs.so"), "libbar.so",
                 needed = "libfoo.so.1.0", libdir = fx$build, rpath = "$ORIGIN:/opt/elsewhere/lib")
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, bad)))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = "RPATH.*/opt/elsewhere/lib|/opt/elsewhere/lib.*RPATH")
  p179_expect_nothing_installed(ev$cache)
})

test_that("a bundled CUDA driver or cuFile is refused (the CUDA runtime is bundled since #313)", {
  p179_skip_unless_tools()
  for (name in c("libcuda.so.1", "libcufile.so.0")) {
    fx <- p179_fixture()
    ev <- p179_local_env()
    lib <- p179_cc(file.path(fx$build, name), name)
    files <- stats::setNames(lib, paste0("nvidia/cu13/lib/", name))
    whl <- p179_make_zip(file.path(fx$srv, "nvidia_driver-1.0-py3-none-manylinux_2_28_x86_64.whl"), files)
    rows <- rbind(fx$rows, p179_row("runtime", "drv", "nvidia-driver", "1.0", whl, files, names(files)))
    p179_use_lock(p179_lock_dir(fx, rows = rows))

    expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
                 regexp = name, fixed = TRUE)
    expect_false(dir.exists(file.path(ev$cache, "runtime-v1", "linux-x86_64", cuplyr_backend_info()$runtime_id)))
  }
})

test_that("a binding whose routines differ from the manifest is refused, naming the routine", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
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
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  bad <- p179_cc(file.path(fx$build, "libbar-undef.so"), "libbar.so",
                 code = "extern int p179_no_such_symbol(void); int barfn(void) { return p179_no_such_symbol(); }",
                 needed = "libfoo.so.1.0", libdir = fx$build)
  p179_use_lock(p179_lock_dir(fx, rows = p179_swap_bar(fx, bad)))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = "p179_no_such_symbol", fixed = TRUE)
  p179_expect_nothing_installed(ev$cache)
})

test_that("when the test-load fails only for lack of the NVIDIA driver, the install warns and completes", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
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
  fx <- p179_fixture()
  ev <- p179_local_env()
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
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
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
    expect_false(dir.exists(ev$cache))
  }
})

test_that("no published binding for this R minor stops before any download", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  brows <- fx$binding_rows
  brows$r_version <- "3.9"
  p179_use_lock(p179_lock_dir(fx, binding_rows = brows))
  local_mocked_bindings(cuplyr_download_file = function(...) stop("no download expected"))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = p179_r_minor(), fixed = TRUE)
  expect_false(dir.exists(ev$cache))
  expect_false(cuplyr_backend_info()$binding_available)
})

test_that("a binding row for other binding sources does not count", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  brows <- fx$binding_rows
  brows$source_sha256 <- strrep("d", 64)
  p179_use_lock(p179_lock_dir(fx, binding_rows = brows))

  expect_false(cuplyr_backend_info()$binding_available)
  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")
  expect_false(dir.exists(ev$cache))
})

# --- interrupted and concurrent installs --------------------------------------------

test_that("leftovers of an interrupted install are removed and don't count as installed", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  id <- cuplyr_backend_info()$runtime_id
  # a killed run: a staging directory, and a runtime directory with no marker
  dir.create(file.path(ev$cache, ".cuplyr-staging-deadbeef", "lib"), recursive = TRUE)
  writeLines("partial", file.path(ev$cache, ".cuplyr-staging-deadbeef", "lib", "libcudf.so"))
  half <- file.path(ev$cache, "runtime-v1", "linux-x86_64", id)
  dir.create(file.path(half, "lib"), recursive = TRUE)
  writeLines("partial", file.path(half, "lib", "libbar.so"))
  expect_false(cuplyr_backend_info()$runtime_installed)

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
  expect_false(dir.exists(file.path(ev$cache, ".cuplyr-staging-deadbeef")))
  expect_identical(p179_sha256(file.path(half, "lib", "libbar.so")), p179_sha256(fx$libs$bar))
  expect_setequal(list.files(ev$cache, all.files = TRUE, no.. = TRUE), c("runtime-v1", "bindings-v1"))
})

test_that("an interrupt during the download leaves no staging directory and no lock", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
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

  p179_expect_nothing_installed(ev$cache)
  expect_false(cuplyr_backend_info()$runtime_installed)
})

test_that("an install waits for a live lock holder and then gives up", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  lock <- file.path(ev$cache, "install.lock")
  dir.create(lock, recursive = TRUE)
  # this R process is alive
  writeLines(c(paste("PID:", Sys.getpid()), paste("Host:", Sys.info()[["nodename"]])),
             file.path(lock, "owner"))
  withr::local_options(cuplyr.install_lock_timeout = 1)

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = as.character(Sys.getpid()), fixed = TRUE)
  expect_true(dir.exists(lock)) # someone else's lock is not removed
  expect_false(cuplyr_backend_info()$runtime_installed)
})

test_that("a lock left by a process that is gone is taken over", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  dead <- as.integer(system("sh -c 'echo $$'", intern = TRUE))
  lock <- file.path(ev$cache, "install.lock")
  dir.create(lock, recursive = TRUE)
  writeLines(c(paste("PID:", dead), paste("Host:", Sys.info()[["nodename"]])),
             file.path(lock, "owner"))

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
  expect_false(dir.exists(lock))
})

test_that("an interrupt stays an interrupt: error handlers and try() don't catch it", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  local_mocked_bindings(cuplyr_download_file = function(...) rlang::interrupt())

  got <- tryCatch(cuplyr_install(quiet = TRUE),
                  error = function(cnd) "error", interrupt = function(cnd) "interrupt")

  expect_identical(got, "interrupt")
  p179_expect_nothing_installed(ev$cache)
})

test_that("reinstall = TRUE with the files available installs afresh", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  first <- cuplyr_install(quiet = TRUE)
  unlink(ev$log)

  second <- cuplyr_install(reinstall = TRUE, quiet = TRUE)

  expect_true(second$runtime_installed)
  expect_true(second$binding_installed)
  expect_identical(second$runtime_path, first$runtime_path)
  # patchelf ran again, so the files were laid out again
  expect_true(any(grepl("/lib/libbar.so$", readLines(ev$log))))
  expect_setequal(list.files(ev$cache, all.files = TRUE, no.. = TRUE), c("runtime-v1", "bindings-v1"))
  expect_true(all(cuplyr_runtime_audit()$status == "ok"))
})

test_that("a cache directory that can't be written fails at once, not as a busy lock", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  ro <- file.path(ev$base, "ro")
  dir.create(ro)
  Sys.chmod(ro, "555")
  withr::defer(Sys.chmod(ro, "755"))
  skip_if(file.access(ro, 2L) == 0L, "the directory is writable anyway (running as root?)")
  withr::local_options(cuplyr.install_lock_timeout = 1)
  withr::local_envvar(CUPLYR_CACHE_DIR = file.path(ro, "cache"))

  err <- expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error")

  msg <- conditionMessage(err)
  expect_true(grepl(ro, msg, fixed = TRUE) || grepl(normalizePath(ro), msg, fixed = TRUE), info = msg)
  expect_no_match(msg, "another", ignore.case = TRUE)
})

test_that("an install with nothing to do writes nothing, even to a read-only cache", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  cuplyr_install(quiet = TRUE)
  Sys.chmod(ev$cache, "555")
  withr::defer(Sys.chmod(ev$cache, "755"))
  skip_if(file.access(ev$cache, 2L) == 0L, "the directory is writable anyway (running as root?)")
  withr::local_options(cuplyr.install_lock_timeout = 1)

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
  expect_true(info$binding_installed)
})

test_that("an install never removes the user's own files in the cache directory", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  dir.create(file.path(ev$cache, "staging-photos"), recursive = TRUE)
  dir.create(file.path(ev$cache, "trash-20240115"))
  writeLines("mine", file.path(ev$cache, "staging-photos", "a.txt"))
  writeLines("mine", file.path(ev$cache, "trash-20240115", "b.txt"))
  writeLines("mine", file.path(ev$cache, "notes.txt"))

  cuplyr_install(quiet = TRUE)

  expect_identical(readLines(file.path(ev$cache, "staging-photos", "a.txt")), "mine")
  expect_identical(readLines(file.path(ev$cache, "trash-20240115", "b.txt")), "mine")
  expect_identical(readLines(file.path(ev$cache, "notes.txt")), "mine")
})

test_that("a stale lock that can't be moved fails at once instead of spinning", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  dir.create(ev$cache)
  lock <- file.path(ev$cache, "install.lock")
  dir.create(lock)
  dead <- as.integer(system("sh -c 'echo $$'", intern = TRUE))
  writeLines(c(paste("PID:", dead), paste("Host:", Sys.info()[["nodename"]])),
             file.path(lock, "owner"))
  Sys.chmod(ev$cache, "555")
  withr::defer(Sys.chmod(ev$cache, "755"))
  skip_if(file.access(ev$cache, 2L) == 0L, "the directory is writable anyway (running as root?)")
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
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(fx))
  lock <- file.path(ev$cache, "install.lock")
  dir.create(lock, recursive = TRUE)
  dead <- as.integer(system("sh -c 'echo $$'", intern = TRUE))
  host <- Sys.info()[["nodename"]]
  writeLines(c(paste("PID:", dead), paste("Host:", host)), file.path(lock, "owner"))
  # Between this call's stale judgement and its move, another waiter breaks the
  # dead lock and takes a new one (a live process: this one, another token), and
  # this call's move fails.
  real <- cuplyr_scratch_name
  raced <- FALSE
  local_mocked_bindings(cuplyr_scratch_name = function(kind) {
    if (kind == "trash" && !raced) {
      raced <<- TRUE
      unlink(lock, recursive = TRUE)
      dir.create(lock)
      writeLines(c(paste("PID:", Sys.getpid()), paste("Host:", host), "Token: other"),
                 file.path(lock, "owner"))
      return(file.path("no-such-dir", real(kind)))
    }
    real(kind)
  })
  withr::local_options(cuplyr.install_lock_timeout = 1)

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = "gave up")
  expect_true(raced)
  expect_identical(cuplyr_lock_owner(lock)$token, "other")
})
