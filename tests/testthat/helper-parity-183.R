# Fixtures for the source-build tests of #183 (test-parity-183-*.R):
# cuplyr_install(source = TRUE, prefix = ) builds the binding from the package's
# binding sources (the seam cuplyr_binding_source_dir()) against `prefix`. The
# real sources take minutes to compile against libcudf, so the tests use fake
# ones that keep their contract:
#   configure   a shell script, run in the build directory, that writes
#               src/Makevars; this one also records its environment and working
#               directory in $P183_LOG, and fails on purpose when
#               P183_FAIL_CONFIGURE is set
#   Makefile    plain make, `make R_BIN=<R>` builds cuplyr.so with
#               `$(R_BIN) CMD SHLIB` from the sources in src/; this one refuses
#               to build when stale objects or a Makevars configure did not
#               write are present, and fails on purpose when P183_FAIL_MAKE is set
#   src/fake.c  a binding that registers the manifest's routines
# and the package's source record (cuplyr_source_hash()) is replaced by the hash
# of the fake tree, computed here the way tools/binding/generate.R does. The
# prefix is a directory with libcudf's header and library names in it. Builds
# on helper-parity-179.R (p179_*). Nothing touches the network or the GPU.

p183_skip_unless_tools <- function() {
  p179_skip_unless_tools()
  skip_if(!nzchar(Sys.which("make")), "make not available")
  skip_if(!nzchar(Sys.which("bash")), "bash not available")
  skip_if(!file.exists(file.path(R.home("bin"), "R")), "R binary not found")
}

# The source hash of a binding directory: sha256 of one "<sha256>  <path>\n"
# line per file (non-hidden, not *.o/*.so/*.d, not src/Makevars or src/source_hash.cpp), C order.
p183_source_hash <- function(dir) {
  files <- list.files(dir, recursive = TRUE)
  files <- files[!grepl("\\.(o|so|d)$", files) & !files %in% c("src/Makevars", "src/source_hash.cpp")]
  files <- files[order(files, method = "radix")]
  sums <- vapply(file.path(dir, files), sha256_of, "", USE.NAMES = FALSE)
  txt <- tempfile()
  on.exit(unlink(txt), add = TRUE)
  writeBin(charToRaw(paste0(sums, "  ", files, "\n", collapse = "")), txt)
  sha256_of(txt)
}

# Fake binding sources in a new temporary directory. With P183_FAIL_CONFIGURE
# or P183_FAIL_MAKE set in the environment, that step prints a marker and exits
# 3 (the sources, and so their hash, stay the same); `drop` leaves routines
# out of the binding; `stale` adds the outputs a development build leaves (an
# object, a dependency file, a Makevars and a cuplyr.so), which a build must
# not use. The configure script has no exec bit, as after an install that drops
# modes.
p183_fake_sources <- function(drop = character(), stale = TRUE, code = NULL,
                              env = parent.frame()) {
  dir <- withr::local_tempdir("p183-src-", .local_envir = env)
  dir.create(file.path(dir, "src"))
  writeLines(c(
    "#!/bin/sh",
    "# fake configure: records what it was given, writes src/Makevars",
    'echo "run" >> "$P183_LOG/configure.count"',
    '{ echo "CONDA_PREFIX=$CONDA_PREFIX"; echo "CUDF_HOME=$CUDF_HOME";',
    '  echo "CUPLYR_WHEEL_PREFIX=${CUPLYR_WHEEL_PREFIX:-}"; echo "PWD=$(pwd -P)"; } > "$P183_LOG/configure.env"',
    'echo "fake configure: libcudf from $CUDF_HOME"',
    'if [ -n "${P183_FAIL_CONFIGURE:-}" ]; then echo "fake configure failed: marker-c7731" >&2; exit 3; fi',
    'echo "FAKE_MAKEVARS=configured" > src/Makevars',
    "exit 0"
  ), file.path(dir, "configure"))
  Sys.chmod(file.path(dir, "configure"), "0644")
  writeLines(c(
    "# fake Makefile (plain make)",
    "R_BIN =",
    "",
    "all:",
    "\t@echo \"R_BIN=$(R_BIN)\" > \"$$P183_LOG/make.env\"",
    "\t@test ! -e src/stale.o || { echo 'a stale object was copied' >&2; exit 4; }",
    "\t@grep -q FAKE_MAKEVARS=configured src/Makevars || { echo 'src/Makevars is not configure output' >&2; exit 4; }",
    "\t@test -z \"$$P183_FAIL_MAKE\" || { echo 'fake compile failed: marker-m4410' >&2; exit 3; }",
    "\tcd src && \"$(R_BIN)\" CMD SHLIB -o ../cuplyr.so fake.c",
    "",
    ".PHONY: all"
  ), file.path(dir, "Makefile"))
  writeLines(code %||% p179_binding_code(drop = drop), file.path(dir, "src", "fake.c"))
  writeLines("# fake Makevars.in", file.path(dir, "src", "Makevars.in"))
  # the generated file that holds the hash in a real binding: copied, never hashed
  writeLines("// fake source_hash.cpp", file.path(dir, "src", "source_hash.cpp"))
  if (stale) {
    writeLines("not an object", file.path(dir, "src", "stale.o"))
    writeLines("stale.o: fake.c", file.path(dir, "src", "stale.d"))
    writeLines("FAKE_MAKEVARS=stale", file.path(dir, "src", "Makevars"))
    writeLines("not a library", file.path(dir, "cuplyr.so"))
  }
  dir
}

# A RAPIDS prefix as far as the preflight looks: libcudf's header and library.
p183_fake_prefix <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p183-prefix-", .local_envir = env)
  dir.create(file.path(dir, "include", "cudf"), recursive = TRUE)
  dir.create(file.path(dir, "lib"))
  file.create(file.path(dir, "include", "cudf", "types.hpp"))
  file.create(file.path(dir, "lib", "libcudf.so"))
  # the CUDA compiler and headers the source preflight looks for (#252)
  dir.create(file.path(dir, "bin"))
  writeLines(c("#!/bin/sh", "exit 0"), file.path(dir, "bin", "nvcc"))
  Sys.chmod(file.path(dir, "bin", "nvcc"), "0755")
  dir.create(file.path(dir, "targets", "x86_64-linux", "include"), recursive = TRUE)
  file.create(file.path(dir, "targets", "x86_64-linux", "include", "cuda.h"))
  normalizePath(dir)
}

# Temporary cache and log directory, the fake sources and their hash in place
# of the package's, and no download possible. Returns list(cache, log, src, hash).
p183_local_build <- function(src, env = parent.frame()) {
  e <- p179_local_env(env = env)
  log <- file.path(e$base, "log")
  dir.create(log)
  hash <- p183_source_hash(src)
  # CUDA_HOME unset: the fake prefix's toolkit is the build's, whatever the host's (#252)
  withr::local_envvar(P183_LOG = log, CUPLYR_BINDING = "", P183_FAIL_CONFIGURE = NA,
                      P183_FAIL_MAKE = NA, CUDA_HOME = NA, .local_envir = env)
  testthat::local_mocked_bindings(
    cuplyr_binding_source_dir = function() src,
    cuplyr_source_hash = function() hash,
    cuplyr_download_file = function(url, destfile, quiet = TRUE) {
      stop("a source build must not download anything (", url, ")")
    },
    .env = env
  )
  list(cache = e$cache, log = log, src = src, hash = hash)
}

p183_read_env <- function(path) {
  lines <- readLines(path, warn = FALSE)
  stats::setNames(sub("^[^=]*=", "", lines), sub("=.*$", "", lines))
}

p183_configure_runs <- function(log) {
  f <- file.path(log, "configure.count")
  if (file.exists(f)) length(readLines(f, warn = FALSE)) else 0L
}

p183_staging_left <- function(cache) {
  list.files(cache, pattern = "^\\.cuplyr-(staging|trash|lock)-", all.files = TRUE)
}

p183_install <- function(prefix, ...) {
  suppressWarnings(cuplyr_install(source = TRUE, prefix = prefix, quiet = TRUE, ...))
}

# C source of a fake binding that loads all the way: the manifest's routines,
# cuplyr_build_versions() returning `versions`, gpu_driver_version() `driver`
# (1000 * major + 10 * minor) and gpu_is_available() FALSE; every other routine
# returns NULL.
p183_loadable_code <- function(versions = c(libcudf = "26.10.2", rmm = "26.10.0",
                                            cuda_runtime = "13.3",
                                            r = as.character(getRversion())),
                               driver = 13000L) {
  m <- p179_manifest()
  q <- function(x) paste0("\"", x, "\"")
  fns <- vapply(seq_len(nrow(m)), function(i) {
    n <- m$nargs[[i]]
    params <- if (n == 0L) "void" else paste0("SEXP a", seq_len(n), collapse = ", ")
    body <- switch(m$symbol[[i]],
      "_cuplyr_cuplyr_build_versions" = "return fake_versions();",
      "_cuplyr_gpu_driver_version" = sprintf("return ScalarInteger(%d);", as.integer(driver)),
      "_cuplyr_gpu_is_available" = "return ScalarLogical(0);",
      "return R_NilValue;"
    )
    sprintf("static SEXP f%d(%s) { %s }", i, params, body)
  }, "")
  entries <- sprintf('  {"%s", (DL_FUNC) &f%d, %d},', m$symbol, seq_len(nrow(m)), m$nargs)
  c("#include <R.h>", "#include <Rinternals.h>", "#include <R_ext/Rdynload.h>",
    "static SEXP fake_versions(void) {",
    sprintf("  const char *nm[] = {%s};", paste(q(names(versions)), collapse = ", ")),
    sprintf("  const char *val[] = {%s};", paste(q(versions), collapse = ", ")),
    sprintf("  int n = %d;", length(versions)),
    "  SEXP out = PROTECT(allocVector(STRSXP, n));",
    "  SEXP names = PROTECT(allocVector(STRSXP, n));",
    "  for (int i = 0; i < n; i++) {",
    "    SET_STRING_ELT(out, i, mkChar(val[i]));",
    "    SET_STRING_ELT(names, i, mkChar(nm[i]));",
    "  }",
    "  setAttrib(out, R_NamesSymbol, names);",
    "  UNPROTECT(2);",
    "  return out;",
    "}",
    fns,
    "static const R_CallMethodDef calls[] = {", entries, "  {NULL, NULL, 0}", "};",
    "void R_init_cuplyr(DllInfo *dll) {",
    "  R_registerRoutines(dll, NULL, calls, NULL, NULL);",
    "  R_useDynamicSymbols(dll, FALSE);",
    "}")
}

# A lock directory like inst/runtime/: runtime.dcf, linux-x86_64.tsv with one
# runtime row and binding.tsv with one row per R minor in `r_versions`, for the
# binding sources `source`.
p183_lock <- function(source, r_versions = p179_r_minor(), env = parent.frame()) {
  dir <- withr::local_tempdir("p183-lock-", .local_envir = env)
  hex <- function(ch) strrep(ch, 64L)
  writeLines(c("Schema: 1", "RAPIDS: 26.10.2", "CUDA: 13.3", "Minimum-Driver: 580.65.06",
               "Minimum-glibc: 2.28", "Platforms: linux-x86_64"),
             file.path(dir, "runtime.dcf"))
  runtime_rows <- data.frame(
    role = "runtime", component = "libcudf", package = "libcudf-cu13", version = "26.10.2",
    filename = "libcudf_cu13-fake.whl", url = "file:///nonexistent/libcudf_cu13-fake.whl",
    size = "400000000", sha256 = hex("a"),
    members = paste0("libcudf/lib64/libcudf.so=", hex("b")), stringsAsFactors = FALSE
  )
  utils::write.table(runtime_rows, file.path(dir, "linux-x86_64.tsv"), sep = "\t", quote = FALSE,
                     row.names = FALSE)
  utils::write.table(data.frame(
    platform = "linux-x86_64", r_version = r_versions,
    cuplyr_version = as.character(utils::packageVersion("cuplyr")),
    source_sha256 = source, runtime_id = p179_runtime_id(runtime_rows), filename = "cuplyr-binding.zip",
    url = "file:///nonexistent/cuplyr-binding.zip", size = "35000000",
    sha256 = hex("c"), members = paste0("cuplyr.so=", hex("d")), stringsAsFactors = FALSE
  ), file.path(dir, "binding.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  dir
}

# Lay out a complete managed runtime and binding of `lock_dir` under `cache`, as
# cuplyr_install() leaves them (the binding file is `so`, copied). Returns the
# binding's cuplyr.so path.
p183_lay_out_managed <- function(cache, lock_dir, so) {
  lock <- cuplyr_runtime_lock(lock_dir, "linux-x86_64")
  row <- cuplyr_binding_row(lock, p179_r_minor(), source = lock$binding_rows$source_sha256[[1L]])
  rt <- cuplyr_runtime_dir(cache, lock)
  bd <- cuplyr_binding_dir(cache, lock, row, p179_r_minor())
  dir.create(file.path(rt, "lib"), recursive = TRUE, showWarnings = FALSE)
  writeLines("cuplyr runtime", file.path(rt, "COMPLETE"))
  dir.create(file.path(bd, "lib"), recursive = TRUE, showWarnings = FALSE)
  file.copy(so, file.path(bd, "lib", "cuplyr.so"))
  writeLines("cuplyr binding", file.path(bd, "COMPLETE"))
  file.path(bd, "lib", "cuplyr.so")
}
