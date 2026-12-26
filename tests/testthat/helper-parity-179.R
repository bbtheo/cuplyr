# Fixture for the runtime installer tests (#179): cuplyr_install() downloads the
# wheels and the binding pinned in the lockfiles (inst/runtime/), checks them,
# lays them out under CUPLYR_CACHE_DIR and validates the result. These helpers
# build small fake wheels holding tiny real ELF libraries (compiled with cc),
# a fake patchelf (a shell script that logs its arguments) and a fake binding
# cuplyr.so that registers exactly the routines of inst/native-symbols.tsv, and
# serve them from file:// URLs. Nothing touches the network or the GPU, and
# nothing is written outside temporary directories.
#
# The installer's seams the tests replace with local_mocked_bindings():
#   cuplyr_runtime_lock_dir()  the directory holding runtime.dcf,
#                              linux-x86_64.tsv and binding.tsv
#   cuplyr_platform()          list(os, arch, glibc)
#   cuplyr_download_file(url, destfile)   one download attempt
#   cuplyr_child_load(...)     the child-process test-load, list(ok, message)

p179_skip_unless_tools <- function() {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in c("cc", "zip", "sh", "sha256sum")) {
    skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
  }
}

p179_r_minor <- function() {
  v <- getRversion()
  paste(v$major, v$minor, sep = ".")
}

p179_source_hash <- function() {
  readLines(system.file("binding-source.sha256", package = "cuplyr"), warn = FALSE)[[1]]
}

p179_manifest <- function() {
  m <- utils::read.delim(system.file("native-symbols.tsv", package = "cuplyr"),
                         colClasses = "character", quote = "", comment.char = "")
  m$nargs <- as.integer(m$nargs)
  m
}

# A fake ELF library needs GNU ld's -soname / --disable-new-dtags: Linux with cc.
p179_skip_unless_linux_cc <- function() {
  testthat::skip_if_not(identical(cuplyr_platform()$os, "Linux"),
                        "a fake ELF library is built on Linux only")
  testthat::skip_if_not(nzchar(Sys.which("cc")), "no C compiler (cc) on the PATH (Linux needed)")
}

# cc a shared library. `needed`: file names in `libdir` to link to (recorded by
# their SONAME). `rpath`/`runpath`: the search path to record, as DT_RPATH
# (--disable-new-dtags) or DT_RUNPATH (--enable-new-dtags). `code`: C source.
p179_cc <- function(path, soname, code = NULL, needed = NULL, libdir = NULL,
                    rpath = "$ORIGIN", runpath = NULL, extra = character()) {
  p179_skip_unless_linux_cc()
  src <- tempfile(fileext = ".c")
  if (is.null(code)) {
    code <- sprintf("int %s_fn(void) { return 1; }", gsub("[^a-z]", "", soname))
  }
  writeLines(code, src)
  args <- c("-shared", "-fPIC", "-o", shQuote(path), shQuote(src),
            shQuote(paste0("-Wl,-soname,", soname)), extra)
  if (length(needed)) {
    args <- c(args, "-Wl,--no-as-needed", shQuote(paste0("-L", libdir)),
              shQuote(paste0("-l:", needed)))
  }
  if (!is.null(rpath)) {
    args <- c(args, "-Wl,--disable-new-dtags", shQuote(paste0("-Wl,-rpath,", rpath)))
  }
  if (!is.null(runpath)) {
    args <- c(args, "-Wl,--enable-new-dtags", shQuote(paste0("-Wl,-rpath,", runpath)))
  }
  out <- suppressWarnings(system2("cc", args, stdout = TRUE, stderr = TRUE))
  if (!file.exists(path)) stop("cc failed: ", paste(out, collapse = "\n"))
  path
}

# C source of RMM's per-device resource map and its guard as GNU-unique symbols
# (nm type `u`, as in librmm.so and the CI build): what tools/binding/check-elf
# wants in a binding, so a fixture that is meant to pass or fail on something else
# (glibc, RPATH, NEEDED, stack) has them.
p179_rmm_map_code <- function() {
  map <- "_ZZN3rmm10_RMM_26_102mr6detail11get_ref_mapEvE21device_id_to_resource"
  guard <- "_ZGVZN3rmm10_RMM_26_102mr6detail11get_ref_mapEvE21device_id_to_resource"
  c(sprintf("char %s[64] = {0};", c(map, guard)),
    sprintf("__asm__(\".type %s, @gnu_unique_object\");", c(map, guard)))
}

# C source of a fake binding: R_init_cuplyr registers one .Call routine per
# manifest row (same name, same arity), minus `drop`.
p179_binding_code <- function(drop = character()) {
  m <- p179_manifest()
  m <- m[!m$symbol %in% drop, , drop = FALSE]
  fns <- vapply(seq_len(nrow(m)), function(i) {
    n <- m$nargs[[i]]
    params <- if (n == 0L) "void" else paste0("SEXP a", seq_len(n), collapse = ", ")
    sprintf("static SEXP f%d(%s) { return R_NilValue; }", i, params)
  }, "")
  entries <- sprintf('  {"%s", (DL_FUNC) &f%d, %d},', m$symbol, seq_len(nrow(m)), m$nargs)
  c("#include <R.h>", "#include <Rinternals.h>", "#include <R_ext/Rdynload.h>",
    fns,
    "static const R_CallMethodDef calls[] = {", entries, "  {NULL, NULL, 0}", "};",
    "void R_init_cuplyr(DllInfo *dll) {",
    "  R_registerRoutines(dll, NULL, calls, NULL, NULL);",
    "  R_useDynamicSymbols(dll, FALSE);",
    "}")
}

# A zip at `whl` holding `files` (named: path inside -> source file), plus a
# dist-info directory with RECORD and, when `licence` is given, a licence file.
p179_make_zip <- function(whl, files, dist_info = NULL, licence = NULL) {
  stage <- tempfile("p179-zip-")
  dir.create(stage)
  for (inside in names(files)) {
    dest <- file.path(stage, inside)
    dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
    file.copy(files[[inside]], dest)
  }
  if (!is.null(dist_info)) {
    dir.create(file.path(stage, dist_info, "licenses"), recursive = TRUE, showWarnings = FALSE)
    writeLines("RECORD,,", file.path(stage, dist_info, "RECORD"))
    if (!is.null(licence)) writeLines(licence, file.path(stage, dist_info, "licenses", "LICENSE"))
  }
  whl <- normalizePath(whl, mustWork = FALSE)
  unlink(whl)
  withr::with_dir(stage, system2("zip", c("-q", "-r", shQuote(whl), "."),
                                 stdout = FALSE, stderr = FALSE))
  unlink(stage, recursive = TRUE)
  if (!file.exists(whl)) stop("zip failed for ", whl)
  whl
}

p179_fake_patchelf <- function(path) {
  writeLines(c("#!/bin/sh",
               "printf '%s\\n' \"$*\" >> \"${CUPLYR_FAKE_PATCHELF_LOG:-/dev/null}\"",
               "exit 0"), path)
  Sys.chmod(path, "755")
  path
}

# One lock row (data frame) for a zip at `whl`; `members` are paths inside it,
# `files` the named list given to p179_make_zip().
p179_row <- function(role, component, package, version, whl, files, members) {
  data.frame(
    role = role, component = component, package = package, version = version,
    filename = basename(whl), url = paste0("file://", whl),
    size = as.character(file.size(whl)), sha256 = sha256_of(whl),
    members = paste(paste0(members, "=", vapply(files[members], sha256_of, "")),
                    collapse = ","),
    stringsAsFactors = FALSE
  )
}

# The runtime id of a wheel lock's rows (what a binding row records as the runtime
# it was built against).
p179_runtime_id <- function(rows) {
  cuplyr_runtime_id(rows[rows$role %in% c("runtime", "tool"), , drop = FALSE])
}

# A THIRD-PARTY-LICENSES.txt for a fake binding zip (#313: the installer requires
# one beside cuplyr.so).
p179_licence_file <- function(path = tempfile("p179-licence-")) {
  writeLines(c("cuplyr: Apache License 2.0", "A fake notice for the tests."), path)
  path
}

# A binding row. `licence`: the THIRD-PARTY-LICENSES.txt the zip holds, whose
# sha256 the row's members list after cuplyr.so's. Its runtime_id is a placeholder until the row goes into a lock:
# p179_fixture() and p179_lock_dir() set it to the id of the lock's own rows.
p179_binding_row <- function(whl, so, r_version = p179_r_minor(),
                             source_sha256 = p179_source_hash(),
                             runtime_id = strrep("0", 16L), licence = NULL) {
  data.frame(
    platform = "linux-x86_64", r_version = r_version,
    cuplyr_version = as.character(utils::packageVersion("cuplyr")),
    source_sha256 = source_sha256, runtime_id = runtime_id, filename = basename(whl),
    url = paste0("file://", whl), size = as.character(file.size(whl)),
    sha256 = sha256_of(whl),
    members = paste0("cuplyr.so=", sha256_of(so),
                     if (!is.null(licence)) paste0(",THIRD-PARTY-LICENSES.txt=", sha256_of(licence))),
    stringsAsFactors = FALSE
  )
}

# The fake runtime: wheel libbar (libbar.so, NEEDED libfoo.so.1), wheel
# nvidia-foo (libfoo.so.1.0 whose SONAME is libfoo.so.1, so the installer must
# create the libfoo.so.1 link), a build-only wheel and the patchelf tool wheel;
# a binding zip with cuplyr.so (NEEDED libbar.so) and its THIRD-PARTY-LICENSES.txt. Every library has RPATH
# $ORIGIN already, so a patchelf that does nothing leaves them valid.
# Returns paths and the lock rows; `srv` is the directory the URLs point into.
p179_fixture <- function(env = parent.frame()) {
  root <- withr::local_tempdir("p179-", .local_envir = env)
  build <- file.path(root, "build")
  srv <- file.path(root, "srv")
  dir.create(build)
  dir.create(srv)
  foo <- p179_cc(file.path(build, "libfoo.so.1.0"), "libfoo.so.1")
  bar <- p179_cc(file.path(build, "libbar.so"), "libbar.so",
                 code = "int foofn_dummy(void) { return 0; } int barfn_use(void) { return 2; }",
                 needed = "libfoo.so.1.0", libdir = build)
  so <- p179_cc(file.path(build, "cuplyr.so"), "cuplyr.so",
                code = p179_binding_code(), needed = "libbar.so", libdir = build,
                extra = shQuote(paste0("-I", R.home("include"))))
  patchelf <- p179_fake_patchelf(file.path(build, "patchelf"))
  header <- tempfile(fileext = ".h")
  writeLines("#pragma once", header)

  f_bar <- c("libbar/lib64/libbar.so" = bar, "libbar/include/bar.h" = header)
  w_bar <- p179_make_zip(file.path(srv, "libbar_cu13-1.0.0-py3-none-manylinux_2_28_x86_64.whl"),
                         f_bar, "libbar_cu13-1.0.0.dist-info", "fake licence for libbar")
  f_foo <- c("nvidia/cu13/lib/libfoo.so.1.0" = foo)
  w_foo <- p179_make_zip(file.path(srv, "nvidia_foo-13.3.1-py3-none-manylinux_2_28_x86_64.whl"),
                         f_foo, "nvidia_foo-13.3.1.dist-info", "fake licence for nvidia-foo")
  f_bld <- c("nvidia/cu13/lib/libcudart_static.a" = header)
  w_bld <- p179_make_zip(file.path(srv, "nvidia_cuda_runtime-13.3.1-py3-none-manylinux_2_28_x86_64.whl"),
                         f_bld, "nvidia_cuda_runtime-13.3.1.dist-info")
  pe_inside <- "patchelf-0.17.2.4.data/scripts/patchelf"
  f_pe <- stats::setNames(patchelf, pe_inside)
  w_pe <- p179_make_zip(file.path(srv, "patchelf-0.17.2.4-py3-none-manylinux_2_5_x86_64.whl"),
                        f_pe, "patchelf-0.17.2.4.dist-info", "fake licence for patchelf")
  licence <- p179_licence_file(file.path(build, "THIRD-PARTY-LICENSES.txt"))
  f_so <- c("cuplyr.so" = so, "THIRD-PARTY-LICENSES.txt" = licence)
  w_so <- p179_make_zip(file.path(srv, "cuplyr-binding-r-linux-x86_64.zip"), f_so)

  rows <- rbind(
    p179_row("runtime", "bar", "libbar-cu13", "1.0.0", w_bar, f_bar, "libbar/lib64/libbar.so"),
    p179_row("runtime", "foo", "nvidia-foo", "13.3.1", w_foo, f_foo, "nvidia/cu13/lib/libfoo.so.1.0"),
    p179_row("build", "cuda-runtime", "nvidia-cuda-runtime", "13.3.1", w_bld, f_bld,
             "nvidia/cu13/lib/libcudart_static.a"),
    p179_row("tool", "patchelf", "patchelf", "0.17.2.4", w_pe, f_pe, pe_inside)
  )
  list(root = root, build = build, srv = srv, rows = rows,
       binding_rows = p179_binding_row(w_so, so, runtime_id = p179_runtime_id(rows), licence = licence),
       libs = list(foo = foo, bar = bar, so = so, patchelf = patchelf),
       files = list(bar = f_bar, foo = f_foo, pe = f_pe, so = f_so))
}

p179_dcf <- function() {
  c("Schema: 1", "RAPIDS: 0.0.1", "CUDA: 13.3", "Minimum-Driver: 580.65.06",
    "Minimum-glibc: 2.28", "Platforms: linux-x86_64")
}

# A lock directory (runtime.dcf, linux-x86_64.tsv, binding.tsv) in a new temp dir.
p179_lock_dir <- function(fx, rows = fx$rows, binding_rows = fx$binding_rows,
                          dcf = p179_dcf(), env = parent.frame()) {
  dir <- withr::local_tempdir("p179-lock-", .local_envir = env)
  # the binding rows were built against the lock written next to them
  binding_rows$runtime_id <- p179_runtime_id(rows)
  writeLines(dcf, file.path(dir, "runtime.dcf"))
  utils::write.table(rows, file.path(dir, "linux-x86_64.tsv"), sep = "\t",
                     quote = FALSE, row.names = FALSE)
  utils::write.table(binding_rows, file.path(dir, "binding.tsv"), sep = "\t",
                     quote = FALSE, row.names = FALSE)
  dir
}

# A temporary cache (CUPLYR_CACHE_DIR), a temporary R user cache (so the
# default location can be checked without touching the real one), no mirror,
# the fake patchelf's log, a short install-lock timeout and an NVIDIA driver at the
# fixture's minimum (Linux CI has none, and an install warns about that).
p179_local_env <- function(env = parent.frame()) {
  base <- withr::local_tempdir("p179-env-", .local_envir = env)
  cache <- file.path(base, "cache")
  user <- file.path(base, "user-cache")
  dir.create(user)
  log <- file.path(base, "patchelf.log")
  withr::local_envvar(CUPLYR_CACHE_DIR = cache, R_USER_CACHE_DIR = user,
                      CUPLYR_BACKEND_MIRROR = "", CUPLYR_FAKE_PATCHELF_LOG = log,
                      .local_envir = env)
  withr::local_options(cuplyr.install_lock_timeout = 2, .local_envir = env)
  testthat::local_mocked_bindings(cuplyr_nvidia_driver_version = function(...) "580.65.06", .env = env)
  list(base = base, cache = cache, user = user, log = log)
}

p179_use_lock <- function(lock_dir, env = parent.frame()) {
  force(lock_dir) # made now, in the caller's frame, not when the mock is first called
  testthat::local_mocked_bindings(cuplyr_runtime_lock_dir = function() lock_dir, .env = env)
}

# Everything under `dir`, relative, including dot files.
p179_tree <- function(dir) {
  if (!dir.exists(dir)) return(character())
  sort(list.files(dir, recursive = TRUE, all.files = TRUE, include.dirs = TRUE, no.. = TRUE))
}

p179_readelf <- function(path) {
  system2("readelf", c("-d", shQuote(path)), stdout = TRUE, stderr = TRUE)
}

p179_readelf_field <- function(lines, tag) {
  sub(".*\\[(.*)\\].*", "\\1", grep(paste0("\\(", tag, "\\)"), lines, value = TRUE))
}

# How an installer test starts: the fake runtime, a temporary cache and, unless
# `lock = FALSE`, a lock with the fixture's rows in use. Returns the fields of
# p179_fixture() and p179_local_env() in one list.
p179_start <- function(lock = TRUE, env = parent.frame()) {
  p179_skip_unless_tools()
  fx <- c(p179_fixture(env), p179_local_env(env))
  if (lock) p179_use_lock(p179_lock_dir(fx, env = env), env)
  fx
}

# No scratch directory, no lock and no installed marker left in the cache.
p179_expect_nothing_installed <- function(cache) {
  left <- p179_tree(cache)
  expect_false(any(grepl("^\\.cuplyr-(staging|trash)-|install\\.lock|COMPLETE", left)),
               info = paste(left, collapse = ", "))
}

# cuplyr_install() stops with the installer's error and leaves nothing behind.
p179_expect_refused <- function(fx, regexp, fixed = FALSE) {
  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = regexp, fixed = fixed)
  p179_expect_nothing_installed(fx$cache)
}

# The fixture's wheel rows with another libbar version: another runtime id.
p179_old_rows <- function(fx, version = "0.9.0") {
  rows <- fx$rows
  rows$version[rows$package == "libbar-cu13"] <- version
  rows
}

# A lock whose URLs lead nowhere: only a mirror serves its files.
p179_unreachable_lock <- function(fx, env = parent.frame()) {
  rows <- fx$rows
  rows$url <- paste0("https://files.invalid/x/", rows$filename)
  brows <- fx$binding_rows
  brows$url <- paste0("https://files.invalid/y/", brows$filename)
  p179_lock_dir(fx, rows = rows, binding_rows = brows, env = env)
}

# Make `dir` read-only until the caller returns; root can write anyway, so skip then.
p179_read_only <- function(dir, env = parent.frame()) {
  Sys.chmod(dir, "555")
  withr::defer(Sys.chmod(dir, "755"), envir = env)
  skip_if(file.access(dir, 2L) == 0L, "the directory is writable anyway (running as root?)")
}

# Replace the libbar wheel by one holding `lib` as libbar/lib64/libbar.so.
p179_swap_bar <- function(fx, lib) {
  files <- c("libbar/lib64/libbar.so" = lib)
  whl <- p179_make_zip(file.path(fx$srv, "libbar_cu13-1.0.0-py3-none-manylinux_2_28_x86_64.whl"),
                       files, "libbar_cu13-1.0.0.dist-info", "fake licence for libbar")
  rows <- fx$rows
  rows[1, ] <- p179_row("runtime", "bar", "libbar-cu13", "1.0.0", whl, files, "libbar/lib64/libbar.so")
  rows
}

# The process id of a process that has ended.
p179_dead_pid <- function() as.integer(system("sh -c 'echo $$'", intern = TRUE))

# Write the owner file of an install lock directory held by process `pid`.
p179_own_lock <- function(lock, pid = Sys.getpid(), extra = character()) {
  dir.create(lock, recursive = TRUE, showWarnings = FALSE)
  writeLines(c(paste("PID:", pid), paste("Host:", Sys.info()[["nodename"]]), extra),
             file.path(lock, "owner"))
}
