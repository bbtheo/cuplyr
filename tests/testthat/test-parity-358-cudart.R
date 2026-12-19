# Acceptance tests for #358: the loader notices a libcudart.so.13 already in the
# process that is not the managed runtime's own copy.
#
# Since #354 the downloaded binding links the CUDA runtime dynamically
# (NEEDED libcudart.so.13), and cuplyr_install() puts the runtime's copy in the
# runtime directory of the cache. When another libcudart.so.13 (from reticulate
# and a Python CUDA library, a conda environment, LD_PRELOAD) is mapped first,
# the dynamic linker binds libcudf and cuplyr.so to that one. The loader now
# reads the process's mapped files (/proc/self/maps):
#
#   - before loading the managed runtime: another libcudart.so.<N> mapped from
#     outside the runtime is an error of class
#     cuplyr_error_backend_cudart_conflict that names the file and says what to
#     do, and nothing is loaded (checked again on every call, like libcudf's);
#   - after loading its files, and before calling into the binding: every
#     libcudart.so.<N> mapped must be the runtime's copy, or the same error,
#     kept for the session (a load was done).
#
# Only the managed runtime is checked: the development build, the conda
# package's binding, a source build and CUPLYR_BINDING take their libcudart
# from the environment they were built against, and cuplyr has no copy of its
# own to compare with.
#
# The seams: cuplyr_mapped_files(maps_file) (the paths in a maps file) and
# cuplyr_cudart_conflict(res, mapped) (a message or NULL). The loads run in a
# fresh R process (gpu_child_r()) with fake libraries compiled by cc
# (helper-parity-179.R), so the maps file the loader reads is the real one. No
# GPU, no network; nothing is written outside temporary directories.

p358_root <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  ok <- file.exists(file.path(root, "DESCRIPTION")) && dir.exists(file.path(root, "R")) &&
    dir.exists(file.path(root, "inst", "binding"))
  if (ok) root else NULL
}

p358_skip_if_no_source <- function() {
  root <- p358_root()
  skip_if(is.null(root), "package source tree not available in this test context")
  skip_if_not_installed("pkgload")
  skip_if_not_installed("withr")
  root
}

p358_minor <- function() {
  v <- getRversion()
  paste(v$major, v$minor, sep = ".")
}

p358_hex <- function(ch) strrep(ch, 64L)

# A managed runtime: a directory with lib/ holding `files` (empty files) and
# COMPLETE; the `res` the loader would make for it.
p358_managed <- function(files = "libcudart.so.13", env = parent.frame()) {
  base <- withr::local_tempdir("p358-", .local_envir = env)
  runtime <- file.path(base, "runtime")
  dir.create(file.path(runtime, "lib"), recursive = TRUE)
  for (f in files) file.create(file.path(runtime, "lib", f))
  list(base = base, runtime = runtime,
       res = list(source = "managed", path = file.path(base, "binding", "lib", "cuplyr.so"),
                  runtime = runtime))
}

# --- reading the mapped files ---------------------------------------------------------------

test_that("cuplyr_mapped_files() lists the files of a maps file, paths with spaces and deleted files included", {
  maps <- tempfile("p358-maps-")
  writeLines(c(
    "55a4c8e00000-55a4c8e01000 r--p 00000000 103:02 1234                      /usr/lib/R/bin/exec/R",
    "7f0000000000-7f0000001000 r-xp 00000000 103:02 99                        /opt/my env/lib/libcudart.so.13.0.96",
    "7f0000001000-7f0000002000 r--p 00001000 103:02 99                        /opt/my env/lib/libcudart.so.13.0.96",
    "7f0000002000-7f0000003000 rw-p 00000000 00:00 0 ",
    "7f0000003000-7f0000004000 rw-p 00000000 00:00 0                          [heap]",
    "7f0000005000-7f0000006000 r-xp 00000000 103:02 77                        /tmp/x/libfoo.so (deleted)",
    "7ffd00000000-7ffd00001000 r-xp 00000000 00:00 0                          [vdso]"
  ), maps)
  got <- cuplyr_mapped_files(maps)
  expect_type(got, "character")
  expect_setequal(got, c("/usr/lib/R/bin/exec/R", "/opt/my env/lib/libcudart.so.13.0.96", "/tmp/x/libfoo.so"))
  expect_false(anyDuplicated(got) > 0L)

  # a maps file that can't be read: nothing, without a warning
  expect_identical(expect_silent(cuplyr_mapped_files(file.path(tempdir(), "p358-no-such-maps"))), character())
})

test_that("cuplyr_mapped_files() reads this process's maps by default", {
  skip_if_not(file.exists("/proc/self/maps"), "no /proc/self/maps (not Linux)")
  got <- cuplyr_mapped_files()
  expect_true(length(got) > 0L)
  expect_true(all(startsWith(got, "/")))
  # the R executable or libR is mapped in every R process
  expect_true(any(grepl("/(R|libR\\.so)$", got)))
})

# --- the comparison, with a fake list of mapped files -------------------------------------------

test_that("another libcudart.so.13 mapped from outside the managed runtime is a conflict that names it", {
  m <- p358_managed()
  own <- normalizePath(file.path(m$runtime, "lib", "libcudart.so.13"))
  other <- "/opt/venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13"

  msg <- cuplyr_cudart_conflict(m$res, mapped = c("/usr/lib/libc.so.6", other))
  expect_type(msg, "character")
  expect_length(msg, 1L)
  expect_match(msg, other, fixed = TRUE)
  expect_match(msg, own, fixed = TRUE)
  expect_match(msg, "libcudart", fixed = TRUE)
  expect_match(msg, "restart R", ignore.case = TRUE)

  # a real file name with the full version (what the maps file shows for a link)
  versioned <- "/opt/conda/envs/x/targets/x86_64-linux/lib/libcudart.so.13.5.37"
  expect_match(cuplyr_cudart_conflict(m$res, mapped = versioned), versioned, fixed = TRUE)

  # also next to the runtime's own copy
  expect_match(cuplyr_cudart_conflict(m$res, mapped = c(own, other)), other, fixed = TRUE)

  # the runtime of another cuplyr installation is another copy too
  older <- file.path(m$base, "other-runtime", "lib", "libcudart.so.13")
  expect_match(cuplyr_cudart_conflict(m$res, mapped = older), older, fixed = TRUE)
})

test_that("the managed runtime's own copy, another CUDA major, or nothing mapped is no conflict", {
  m <- p358_managed()
  own <- normalizePath(file.path(m$runtime, "lib", "libcudart.so.13"))
  expect_null(cuplyr_cudart_conflict(m$res, mapped = character()))
  expect_null(cuplyr_cudart_conflict(m$res, mapped = c("/usr/lib/libc.so.6", "/usr/lib/R/lib/libR.so")))
  expect_null(cuplyr_cudart_conflict(m$res, mapped = own))
  # a CUDA 12 runtime has another soname: it never satisfies the binding's NEEDED
  expect_null(cuplyr_cudart_conflict(m$res, mapped = "/opt/venv/lib/libcudart.so.12"))
  expect_null(cuplyr_cudart_conflict(m$res, mapped = "/opt/venv/lib/libcudart.so.12.8.90"))
  # a library whose name only starts like it
  expect_null(cuplyr_cudart_conflict(m$res, mapped = "/opt/venv/lib/libcudart_static.so"))
})

test_that("a runtime libcudart that is a link is the same library as the file it points to", {
  base <- withr::local_tempdir("p358-")
  runtime <- file.path(base, "runtime")
  dir.create(file.path(runtime, "lib"), recursive = TRUE)
  dir.create(file.path(base, "elsewhere"))
  real <- file.path(base, "elsewhere", "libcudart.so.13.3.29")
  file.create(real)
  file.symlink(real, file.path(runtime, "lib", "libcudart.so.13"))
  res <- list(source = "managed", path = file.path(base, "b.so"), runtime = runtime)
  # the maps file names the real file
  expect_null(cuplyr_cudart_conflict(res, mapped = normalizePath(real)))
  expect_match(cuplyr_cudart_conflict(res, mapped = "/opt/other/libcudart.so.13"),
               "/opt/other/libcudart.so.13", fixed = TRUE)
})

test_that("a runtime that ships no libcudart, and every source but the managed runtime, are not checked", {
  other <- "/opt/venv/lib/libcudart.so.13"
  none <- p358_managed(files = "libcudf.so")
  expect_null(cuplyr_cudart_conflict(none$res, mapped = other))

  m <- p358_managed()
  for (source in c("CUPLYR_BINDING", "package", "source")) {
    res <- list(source = source, path = file.path(m$base, "cuplyr.so"))
    expect_null(cuplyr_cudart_conflict(res, mapped = other), label = source)
  }
})

test_that("the comparison reads this process's mapped files by default", {
  m <- p358_managed()
  other <- "/opt/venv/lib/libcudart.so.13"
  local_mocked_bindings(cuplyr_mapped_files = function(...) other)
  expect_match(cuplyr_cudart_conflict(m$res), other, fixed = TRUE)
  local_mocked_bindings(cuplyr_mapped_files = function(...) character())
  expect_null(cuplyr_cudart_conflict(m$res))
})

# --- loading, in a fresh process -------------------------------------------------------------------

# A lock directory like inst/runtime/ with one runtime row and one binding row
# for this R and this package's binding sources.
p358_lock <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p358-lock-", .local_envir = env)
  writeLines(c("Schema: 1", "RAPIDS: 26.10.2", "CUDA: 13.3", "Minimum-Driver: 580.65.06",
               "Minimum-glibc: 2.28", "Platforms: linux-x86_64"),
             file.path(dir, "runtime.dcf"))
  rows <- data.frame(
    role = "runtime", component = "cudart", package = "nvidia-cuda-runtime", version = "13.3.29",
    filename = "nvidia_cuda_runtime-fake.whl", url = "file:///nonexistent/nvidia_cuda_runtime-fake.whl",
    size = "1000000", sha256 = p358_hex("a"),
    members = paste0("nvidia/cu13/lib/libcudart.so.13=", p358_hex("b")),
    stringsAsFactors = FALSE
  )
  utils::write.table(rows, file.path(dir, "linux-x86_64.tsv"), sep = "\t", quote = FALSE,
                     row.names = FALSE)
  brows <- data.frame(
    platform = "linux-x86_64", r_version = p358_minor(),
    cuplyr_version = as.character(utils::packageVersion("cuplyr")),
    source_sha256 = cuplyr_source_hash(), runtime_id = p179_runtime_id(rows),
    filename = "cuplyr-binding.zip", url = "file:///nonexistent/cuplyr-binding.zip",
    size = "35000000", sha256 = p358_hex("c"), members = paste0("cuplyr.so=", p358_hex("d")),
    stringsAsFactors = FALSE
  )
  utils::write.table(brows, file.path(dir, "binding.tsv"), sep = "\t", quote = FALSE,
                     row.names = FALSE)
  dir
}

# Lay out what cuplyr_install() leaves under `cache` for `lock_dir`: the
# runtime's lib/ with a fake libcudart.so.13 (a real ELF library, soname
# libcudart.so.13) unless `cudart = FALSE`, and the binding: `so` copied in as
# lib/cuplyr.so, or bytes that are not a library when NULL.
p358_install <- function(cache, lock_dir, so = NULL, cudart = TRUE) {
  lock <- cuplyr_runtime_lock(lock_dir, "linux-x86_64")
  row <- cuplyr_binding_row(lock, p358_minor())
  runtime <- cuplyr_runtime_dir(cache, lock)
  binding <- cuplyr_binding_dir(cache, lock, row, p358_minor())
  dir.create(file.path(runtime, "lib"), recursive = TRUE)
  if (cudart) p179_cc(file.path(runtime, "lib", "libcudart.so.13"), "libcudart.so.13")
  writeLines("cuplyr runtime", file.path(runtime, "COMPLETE"))
  dir.create(file.path(binding, "lib"), recursive = TRUE)
  so_path <- file.path(binding, "lib", "cuplyr.so")
  if (is.null(so)) writeLines("this is not a shared library", so_path) else file.copy(so, so_path)
  writeLines("cuplyr binding", file.path(binding, "COMPLETE"))
  list(runtime = runtime, binding = binding, so = so_path,
       cudart = file.path(runtime, "lib", "libcudart.so.13"))
}

# A fake libcudart.so.13 somewhere else (another package's CUDA runtime).
p358_foreign_cudart <- function(env = parent.frame()) {
  dir <- file.path(withr::local_tempdir("p358-venv-", .local_envir = env), "nvidia", "cu13", "lib")
  dir.create(dir, recursive = TRUE)
  p179_cc(file.path(dir, "libcudart.so.13"), "libcudart.so.13",
          code = "int p358_foreign_cudart(void) { return 13; }")
}

# A shared library named cuplyr.so that registers no routines: it loads, and
# then the routine check refuses it (class corrupt).
p358_plain_binding <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p358-bin-", .local_envir = env)
  p179_cc(file.path(dir, "cuplyr.so"), "cuplyr.so", code = "int p358_plain(void) { return 1; }")
}

# Run `func(ns, catch, cuplyr_dlls, ...)` in a fresh R process on this tree,
# with the managed runtime of `lock` under `cache` the only source: `ns` is the
# namespace, `catch(expr)` gives NULL or list(class, message), and
# `cuplyr_dlls()` the paths of the loaded DLLs named cuplyr.
p358_child <- function(func, cache, lock, args = list(), env = character()) {
  root <- p358_skip_if_no_source()
  wrapper <- function(root, lock, func, args) {
    suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE, attach = FALSE,
                                       export_all = TRUE, helpers = FALSE,
                                       attach_testthat = FALSE))
    ns <- asNamespace("cuplyr")
    testthat::local_mocked_bindings(
      cuplyr_runtime_lock_dir = function() lock,
      cuplyr_package_binding_path = function() "",
      .package = "cuplyr"
    )
    catch <- function(expr) {
      tryCatch({
        force(expr)
        NULL
      }, error = function(e) list(class = class(e), message = conditionMessage(e)))
    }
    cuplyr_dlls <- function() {
      d <- unclass(getLoadedDLLs())
      d <- d[names(d) == "cuplyr"]
      unname(vapply(d, function(x) unclass(x)[["path"]], ""))
    }
    do.call(func, c(list(ns = ns, catch = catch, cuplyr_dlls = cuplyr_dlls), args))
  }
  environment(func) <- globalenv()
  env <- c(env, CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache, CUPLYR_DISABLE_GPU = "")
  gpu_child_r(wrapper, args = list(root = root, lock = lock, func = func, args = args),
              env = env[!duplicated(names(env))])
}

p358_expect_conflict <- function(err, path) {
  expect_false(is.null(err), label = "an error of class cuplyr_error_backend_cudart_conflict")
  if (is.null(err)) return(invisible())
  expect_true("cuplyr_error_backend_cudart_conflict" %in% err$class,
              label = paste0("class cuplyr_error_backend_cudart_conflict in c(",
                             paste(err$class, collapse = ", "), ")"))
  expect_true("cuplyr_binding_error" %in% err$class)
  expect_match(err$message, path, fixed = TRUE)
  expect_match(err$message, "restart R", ignore.case = TRUE)
}

test_that("a libcudart.so.13 loaded before the managed runtime is refused before anything loads, on every call", {
  p179_skip_unless_tools()
  cache <- file.path(withr::local_tempdir("p358-"), "cache")
  lock <- p358_lock()
  p <- p358_install(cache, lock)
  foreign <- p358_foreign_cudart()

  res <- p358_child(function(ns, catch, cuplyr_dlls, foreign, runtime) {
    # another package's CUDA runtime, really mapped into this process
    dyn.load(foreign, local = TRUE, now = TRUE)
    mapped <- ns$cuplyr_mapped_files()
    first <- catch(ns$cuplyr_require_backend())
    info <- ns$cuplyr_backend_info()
    second <- catch(ns$cuplyr_require_backend())
    list(mapped = mapped, first = first, second = second, info_error = info$binding_error,
         gpu = ns$has_gpu(), dlls = cuplyr_dlls(),
         runtime_loaded = any(startsWith(
           normalizePath(unname(vapply(unclass(getLoadedDLLs()), function(x) unclass(x)[["path"]], "")),
                         mustWork = FALSE),
           paste0(normalizePath(runtime), "/"))))
  }, cache, lock, args = list(foreign = foreign, runtime = p$runtime))

  expect_true(normalizePath(foreign) %in% res$mapped)
  # the installed binding is not a library: had it been loaded, this would be "corrupt"
  p358_expect_conflict(res$first, normalizePath(foreign))
  # not kept: checked again (a restart in between is the fix, so the text is the same)
  p358_expect_conflict(res$second, normalizePath(foreign))
  expect_identical(res$first$message, res$second$message)
  # the reports say what the loader says, before and after
  expect_identical(res$info_error, res$first$message)
  expect_false(res$gpu)
  # nothing of cuplyr's was loaded: not the binding, not the runtime's libraries
  expect_length(res$dlls, 0L)
  expect_false(res$runtime_loaded)
})

test_that("the runtime's own libcudart already loaded, or a CUDA 12 runtime, is not refused", {
  p179_skip_unless_tools()
  cache <- file.path(withr::local_tempdir("p358-"), "cache")
  lock <- p358_lock()
  p <- p358_install(cache, lock)
  dir12 <- withr::local_tempdir("p358-cu12-")
  cu12 <- p179_cc(file.path(dir12, "libcudart.so.12"), "libcudart.so.12")

  res <- p358_child(function(ns, catch, cuplyr_dlls, own, cu12) {
    dyn.load(own, local = TRUE, now = TRUE)
    dyn.load(cu12, local = TRUE, now = TRUE)
    list(err = catch(ns$cuplyr_require_backend()))
  }, cache, lock, args = list(own = p$cudart, cu12 = cu12))

  # the load goes ahead, and the binding (not a library) is what fails
  expect_false(is.null(res$err))
  expect_false("cuplyr_error_backend_cudart_conflict" %in% res$err$class)
  expect_true("cuplyr_error_backend_corrupt" %in% res$err$class)
})

test_that("only the managed runtime is checked: a CUPLYR_BINDING load goes ahead beside another libcudart", {
  p179_skip_unless_tools()
  cache <- file.path(withr::local_tempdir("p358-"), "cache")
  lock <- p358_lock()
  p358_install(cache, lock)
  foreign <- p358_foreign_cudart()
  plain <- p358_plain_binding()

  res <- p358_child(function(ns, catch, cuplyr_dlls, foreign) {
    dyn.load(foreign, local = TRUE, now = TRUE)
    list(err = catch(ns$cuplyr_require_backend()), source = ns$cuplyr_backend_info()$binding_source)
  }, cache, lock, args = list(foreign = foreign), env = c(CUPLYR_BINDING = plain))

  expect_identical(res$source, "CUPLYR_BINDING")
  expect_false(is.null(res$err))
  expect_false("cuplyr_error_backend_cudart_conflict" %in% res$err$class)
  # the plain library has none of the routines
  expect_true("cuplyr_error_backend_corrupt" %in% res$err$class)
})

test_that("after loading, a libcudart the load pulled in from elsewhere is refused before the binding is called, and kept", {
  p179_skip_unless_tools()
  cache <- file.path(withr::local_tempdir("p358-"), "cache")
  lock <- p358_lock()
  plain <- p358_plain_binding()
  p <- p358_install(cache, lock, so = plain)
  foreign <- p358_foreign_cudart()

  res <- p358_child(function(ns, catch, cuplyr_dlls, foreign, own) {
    # the binding's load maps another libcudart.so.13 (as a dependency the
    # dynamic linker found elsewhere would)
    testthat::local_mocked_bindings(
      cuplyr_dyn_load = function(path, local = TRUE) {
        out <- dyn.load(path, local = local, now = TRUE)
        if (identical(basename(path), "cuplyr.so")) dyn.load(foreign, local = TRUE, now = TRUE)
        out
      },
      .package = "cuplyr"
    )
    before <- ns$cuplyr_backend_info()$binding_error
    first <- catch(ns$cuplyr_require_backend())
    dlls <- cuplyr_dlls()
    second <- catch(ns$cuplyr_require_backend())
    mapped <- ns$cuplyr_mapped_files()
    list(before = before, first = first, second = second, dlls = dlls, dlls_after = cuplyr_dlls(),
         own_mapped = normalizePath(own) %in% mapped, gpu = ns$has_gpu(),
         info_error = ns$cuplyr_backend_info()$binding_error)
  }, cache, lock, args = list(foreign = foreign, own = p$cudart))

  # nothing stood in the way before the load
  expect_true(is.null(res$before) || isTRUE(is.na(res$before)))
  # the runtime's copy was loaded, and the other one beside it: refused, and the
  # routine check (which calls into the binding) did not run first: a plain
  # library with no routines would otherwise be refused as corrupt
  expect_true(res$own_mapped)
  p358_expect_conflict(res$first, normalizePath(foreign))
  expect_false("cuplyr_error_backend_corrupt" %in% res$first$class)
  # a load was done: the failure is kept, and nothing is loaded again
  expect_identical(res$second$message, res$first$message)
  expect_identical(res$dlls_after, res$dlls)
  expect_false(res$gpu)
  expect_identical(res$info_error, res$first$message)
})

test_that("after loading, only the runtime's own libcudart mapped passes the check", {
  p179_skip_unless_tools()
  cache <- file.path(withr::local_tempdir("p358-"), "cache")
  lock <- p358_lock()
  plain <- p358_plain_binding()
  p <- p358_install(cache, lock, so = plain)

  res <- p358_child(function(ns, catch, cuplyr_dlls, own) {
    err <- catch(ns$cuplyr_require_backend())
    list(err = err, own_mapped = normalizePath(own) %in% ns$cuplyr_mapped_files())
  }, cache, lock, args = list(own = p$cudart))

  # the runtime's libcudart is the one mapped; the next check (the routines) refuses the plain library
  expect_true(res$own_mapped)
  expect_false(is.null(res$err))
  expect_false("cuplyr_error_backend_cudart_conflict" %in% res$err$class)
  expect_true("cuplyr_error_backend_corrupt" %in% res$err$class)
})

# --- documentation ------------------------------------------------------------------------------

test_that("the help page and the installation vignette explain the new loader error", {
  skip_if_no_source_tree()
  root <- cuplyr_source_root()
  cls <- "cuplyr_error_backend_cudart_conflict"
  rd <- paste(readLines(file.path(root, "man", "cuplyr_backend_info.Rd"), warn = FALSE), collapse = "\n")
  expect_match(rd, cls, fixed = TRUE)
  for (f in c("installation.Rmd.orig", "installation.Rmd")) {
    path <- file.path(root, "vignettes", f)
    skip_if_not(file.exists(path), paste("no", f))
    txt <- paste(readLines(path, warn = FALSE), collapse = "\n")
    expect_match(txt, cls, fixed = TRUE, label = f)
    expect_match(txt, "libcudart", fixed = TRUE, label = f)
  }
  news <- paste(readLines(file.path(root, "NEWS.md"), warn = FALSE), collapse = "\n")
  expect_match(news, "#358", fixed = TRUE)
})
