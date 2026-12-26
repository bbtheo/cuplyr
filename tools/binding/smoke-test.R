# smoke-test.R --tarball T --row ROW --zip Z --wheels DIR --lock LOCK --stub-dir DIR --work DIR
#
# The smoke test of one binding build (run by .github/workflows/binding.yaml
# in the build job, on a machine without a GPU): the zip Z and the row ROW
# (binding-row's output) are installed and loaded the way a user gets them.
#
#   --tarball    the pure-R package, as `R CMD build` made it
#   --row        the inst/runtime/binding.tsv row (10 tab-separated fields) of Z
#   --zip        the binding zip
#   --wheels     a directory holding the lock's wheels by file name
#   --lock       the wheel lock (inst/runtime/linux-x86_64.tsv)
#   --stub-dir   the directory holding libcuda.so.1 (tools/binding/stub-libcuda)
#   --work       an empty or new scratch directory
#
# What it does:
#   1. installs the package from the tarball with binding.tsv replaced by the
#      header and the row, so the row tested is the row the lockfile pull request
#      adds, into a library of its own
#   2. cuplyr_install(mirror = "file://...") on a mirror of the wheels and the
#      zip, with no libcuda.so.1 and no NVIDIA driver: exactly one warning, the
#      install's own, of class cuplyr_install_warning and naming the driver (the
#      machine has none, and the install says so before it downloads). The runtime
#      and the binding are installed. That warning would hide a test-load that
#      failed on libcuda.so.1 (the install warns about the driver once), so the
#      install's test-load is run again here, as the install runs it
#      (cuplyr_child_load() on the runtime's libraries and the installed binding):
#      it must succeed, since none of the runtime's libraries needs the driver to
#      load, and the binding's routines must match inst/native-symbols.tsv
#   3. the same with the stub libcuda.so.1 on LD_LIBRARY_PATH and
#      cuplyr_install(reinstall = TRUE): the one warning about the driver and no
#      other (a stub is no driver, the machine still has none), and the test-load
#      run again succeeds with matching routines
#   4. a fresh R, with CUPLYR_BINDING empty (so the loader has to find the
#      installed binding itself), loads cuplyr, once with no libcuda.so.1 and
#      once with the stub. Neither has a driver, and none of the runtime's
#      libraries needs one to load, so the binding LOADS and reports driver
#      version 0: cuplyr_backend_info()$binding_source is "managed", the first
#      GPU call fails with cuplyr_error_backend_no_driver, and the startup
#      message carries that message instead of "No GPU detected". The installed
#      binding is among the loaded DLLs (so dlopen, the manifest, the R version
#      and the libcudf pin passed: the pin is checked before the driver), the
#      libcudf and RMM it was built against (read by calling the loaded DLL's
#      routine directly, as the wrappers refuse after a failed load) are the
#      lock's, has_gpu() is FALSE, and cuplyr_runtime_audit() finds every
#      installed file "ok". After the first GPU call the child with no driver must
#      have no libcuda.so.1 mapped and no stub log (the stub was never reached); the
#      child with the stub must find "loaded" in the log the stub writes
#      (CUPLYR_STUB_LOG, see stub-libcuda), which proves the CUDA runtime took
#      the stub as the driver. The mapped libraries can't show that: the runtime
#      dlcloses a driver that fails. What each child saw, and the stub's calls,
#      are printed
#
# Exits with an error naming the first check that fails.

args <- commandArgs(trailingOnly = TRUE)
opt <- function(name) {
  i <- match(paste0("--", name), args)
  if (is.na(i) || i == length(args)) {
    stop("smoke-test.R: --", name, " is required", call. = FALSE)
  }
  normalizePath(args[[i + 1L]], mustWork = FALSE)
}
tarball <- opt("tarball")
row_file <- opt("row")
zip <- opt("zip")
wheels <- opt("wheels")
lock_file <- opt("lock")
stub_dir <- opt("stub-dir")
work <- opt("work")

step <- function(...) cat("\n== smoke test: ", ..., "\n", sep = "")
fail <- function(...) stop("smoke test failed: ", ..., call. = FALSE)
check <- function(ok, ...) if (!isTRUE(ok)) fail(...)

for (f in c(tarball, row_file, zip, lock_file, file.path(stub_dir, "libcuda.so.1"))) {
  check(file.exists(f), f, " does not exist")
}
check(dir.exists(wheels), wheels, " is not a directory")
dir.create(work, recursive = TRUE, showWarnings = FALSE)
check(length(list.files(work, all.files = TRUE, no.. = TRUE)) == 0L, work, " is not empty")

# --- 1. the package, with this build's row ---------------------------------------

step("installing the package with this build's binding.tsv row")
columns <- c("platform", "r_version", "cuplyr_version", "source_sha256", "runtime_id",
             "filename", "url", "size", "sha256", "members")
row_line <- readLines(row_file, warn = FALSE)
check(length(row_line) == 1L, row_file, " must hold exactly one row")
row <- stats::setNames(as.list(strsplit(row_line, "\t", fixed = TRUE)[[1L]]), columns)
check(length(row) == length(columns), row_file, " has the wrong number of fields")
check(identical(row$filename, basename(zip)), "the row names ", row$filename, ", the zip is ", basename(zip))
v <- getRversion()
check(identical(row$r_version, paste(v$major, v$minor, sep = ".")),
      "the row is for R ", row$r_version, ", this is R ", v)

src <- file.path(work, "src")
dir.create(src)
status <- system2("tar", c("-xzf", shQuote(tarball), "-C", shQuote(src)))
check(identical(status, 0L), "could not unpack ", tarball)
pkg <- list.files(src, full.names = TRUE)
check(length(pkg) == 1L && file.exists(file.path(pkg, "DESCRIPTION")), "the tarball holds no single package")
source_hash <- trimws(readLines(file.path(pkg, "inst", "binding-source.sha256"), n = 1L, warn = FALSE))
check(identical(source_hash, row$source_sha256),
      "the row's source hash ", row$source_sha256, " is not the package's ", source_hash)
# the runtime the binding was built against must be the one the package pins:
# the loader picks only a row of its own lock's runtime id
script_dir <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[[1L]])))
lock_id <- system2("bash", c(shQuote(file.path(script_dir, "runtime-id")),
                             shQuote(file.path(pkg, "inst", "runtime", "linux-x86_64.tsv"))), stdout = TRUE)
check(identical(attr(lock_id, "status"), NULL) && length(lock_id) == 1L, "tools/binding/runtime-id failed")
check(identical(row$runtime_id, lock_id),
      "the row was built against runtime ", row$runtime_id, ", the package's lock is ", lock_id)
writeLines(c(paste(columns, collapse = "\t"), row_line), file.path(pkg, "inst", "runtime", "binding.tsv"))

lib <- file.path(work, "lib")
dir.create(lib)
out <- system2(file.path(R.home("bin"), "R"),
               c("CMD", "INSTALL", "--no-docs", paste0("--library=", shQuote(lib)), shQuote(pkg)),
               stdout = TRUE, stderr = TRUE)
check(is.null(attr(out, "status")), "R CMD INSTALL failed:\n", paste(utils::tail(out, 20L), collapse = "\n"))
.libPaths(c(lib, .libPaths()))

# --- the mirror: the runtime's wheels and the zip, named as the lock names them ---

step("making the file:// mirror")
locked <- utils::read.delim(lock_file, colClasses = "character", quote = "", comment.char = "")
mirror_dir <- file.path(work, "mirror")
dir.create(mirror_dir)
for (f in c(locked$filename[locked$role %in% c("runtime", "tool")])) {
  check(file.exists(file.path(wheels, f)), "the wheel ", f, " is not in ", wheels)
  check(file.symlink(file.path(wheels, f), file.path(mirror_dir, f)), "could not link ", f)
}
check(file.symlink(zip, file.path(mirror_dir, basename(zip))), "could not link the zip")
mirror <- paste0("file://", mirror_dir)

cache <- file.path(work, "cache")
Sys.setenv(CUPLYR_CACHE_DIR = cache)
Sys.unsetenv(c("CUPLYR_BACKEND_MIRROR", "CUPLYR_DISABLE_GPU", "CUPLYR_BINDING"))

# cuplyr_install() with its warnings collected (and muffled); the install's own
# errors stop the test
install_collecting <- function(...) {
  warned <- list()
  withCallingHandlers(
    cuplyr::cuplyr_install(..., quiet = TRUE),
    warning = function(w) {
      warned[[length(warned) + 1L]] <<- list(class = class(w), message = conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  warned
}

# --- 2. without a driver ------------------------------------------------------------

# None of the runtime's libraries links libcuda.so.1 (libcudart.so.13 opens it lazily,
# the driver is looked up at run time), so the child test-load succeeds without a
# driver. The install itself warns once, before the download, that there is no driver
# (this machine has none, and a build on one is fine); that is the only warning.
only_driver_warning <- function(warned, what) {
  said <- paste(vapply(warned, `[[`, "", "message"), collapse = " | ")
  check(length(warned) == 1L, what, " should give exactly one warning (about the driver), got ",
        length(warned), if (length(warned) > 0L) paste0(": ", said))
  check("cuplyr_install_warning" %in% warned[[1L]]$class,
        what, " warned, but not with class cuplyr_install_warning: ", said)
  check(grepl("NVIDIA driver", warned[[1L]]$message, fixed = TRUE),
        what, " warned, but not about the NVIDIA driver: ", said)
}

# The install's child test-load of the runtime's libraries and the installed
# binding, run again: it must load (no library needs the driver) and the binding
# must register the routines of the package's manifest.
test_load_installed <- function(what) {
  info <- cuplyr::cuplyr_backend_info()
  rlib <- file.path(info$runtime_path, "lib")
  so <- file.path(info$binding_path, "lib", "cuplyr.so")
  check(dir.exists(rlib) && file.exists(so), what, ": the installed runtime or binding is missing")
  res <- cuplyr:::cuplyr_child_load(file.path(rlib, cuplyr:::cuplyr_load_order(rlib)), binding = so)
  check(isTRUE(res$ok), what, ": the test-load of the installed binding failed: ",
        paste(res$message, collapse = " "))
  routines <- stats::setNames(lapply(res$routines$nargs, function(n) list(numParameters = n)),
                              res$routines$name)
  differences <- cuplyr:::cuplyr_binding_differences(routines, cuplyr:::cuplyr_read_manifest())
  check(length(differences) == 0L, what, ": the binding's routines do not match inst/native-symbols.tsv: ",
        paste(differences, collapse = "; "))
  cat(what, ": test-load ok, ", nrow(res$routines), " routines as in the manifest\n", sep = "")
}

step("cuplyr_install() with no libcuda.so.1 and no driver: one warning, about the driver")
check(!nzchar(Sys.which("ldconfig")) ||
        !any(grepl("libcuda\\.so\\.1", system2("ldconfig", "-p", stdout = TRUE, stderr = FALSE))),
      "this machine has a libcuda.so.1; the smoke test needs one without")
check(is.na(cuplyr:::cuplyr_nvidia_driver_version()),
      "this machine has an NVIDIA driver; the smoke test needs one without")
warned <- install_collecting(mirror = mirror)
only_driver_warning(warned, "the install without a driver")
info <- cuplyr::cuplyr_backend_info()
check(info$runtime_installed && info$binding_installed, "the runtime and the binding are not both installed")
test_load_installed("the install without a driver")

# --- 3. with the stub driver -----------------------------------------------------------

step("cuplyr_install(reinstall = TRUE) with the stub libcuda.so.1: still the one warning about the driver")
ld <- Sys.getenv("LD_LIBRARY_PATH", "")
ld_stub <- paste(c(stub_dir, if (nzchar(ld)) ld), collapse = ":")
Sys.setenv(LD_LIBRARY_PATH = ld_stub)
warned <- install_collecting(mirror = mirror, reinstall = TRUE)
only_driver_warning(warned, "the install with the stub driver")
info <- cuplyr::cuplyr_backend_info()
check(info$runtime_installed && info$binding_installed, "the runtime and the binding are not both installed")
binding <- file.path(info$binding_path, "lib", "cuplyr.so")
check(file.exists(binding), binding, " does not exist")
test_load_installed("the install with the stub driver")
Sys.setenv(LD_LIBRARY_PATH = ld)

# --- 4. a fresh R loads it ---------------------------------------------------------------

built <- stats::setNames(
  c(locked$version[locked$package == "libcudf-cu13"], locked$version[locked$package == "librmm-cu13"]),
  c("libcudf", "rmm")
)
check(!anyNA(built) && length(built) == 2L, "the wheel lock has no libcudf-cu13 / librmm-cu13 row")
child <- file.path(work, "load.R")
writeLines(c(
  "args <- commandArgs(TRUE)",
  "fail <- function(...) { cat('FAIL:', ..., '\\n'); quit(save = 'no', status = 1L) }",
  "startup <- character()",
  "withCallingHandlers(",
  "  library(cuplyr),",
  "  packageStartupMessage = function(m) {",
  "    startup <<- c(startup, conditionMessage(m)); invokeRestart('muffleMessage')",
  "  },",
  "  message = function(m) {",
  "    startup <<- c(startup, conditionMessage(m)); invokeRestart('muffleMessage')",
  "  }",
  ")",
  "# no CUPLYR_BINDING and no binding in the package: the loader finds the install",
  "if (nzchar(Sys.getenv('CUPLYR_BINDING'))) fail('CUPLYR_BINDING is set in the child')",
  "info <- cuplyr_backend_info()",
  "if (!identical(info$binding_source, 'managed'))",
  "  fail('the binding source is', info$binding_source, ', not \"managed\"')",
  "# no driver: the first GPU call is refused, sticky, with the loader's message",
  "err <- tryCatch(cuplyr:::cuplyr_require_backend(), error = function(e) e)",
  "if (!inherits(err, 'cuplyr_error_backend_no_driver'))",
  "  fail('the first GPU call gave', if (inherits(err, 'error')) paste(class(err), collapse = '/') else 'no error',",
  "       ':', if (inherits(err, 'error')) conditionMessage(err) else '')",
  "msg <- conditionMessage(err)",
  "if (!grepl('NVIDIA driver', msg, fixed = TRUE) || !grepl('--gpus all', msg, fixed = TRUE))",
  "  fail('the no-driver message does not name the driver and the container fix:', msg)",
  "again <- tryCatch(cuplyr:::cuplyr_require_backend(), error = function(e) e)",
  "if (!inherits(again, 'cuplyr_error_backend_no_driver') || !identical(conditionMessage(again), msg))",
  "  fail('a second GPU call did not repeat the refusal')",
  "if (!identical(cuplyr_backend_info()$binding_error, msg))",
  "  fail('cuplyr_backend_info()$binding_error is not the loader message:', cuplyr_backend_info()$binding_error)",
  "# The binding is a loaded DLL: dlopen, the manifest, the R version and the libcudf",
  "# pin (all checked before the driver) passed. The wrappers are refused after the",
  "# failed first call, so the versions are read from the DLL's own routine.",
  "dlls <- unclass(getLoadedDLLs())",
  "mine <- Filter(function(d) identical(normalizePath(unclass(d)[['path']], mustWork = FALSE),",
  "                                      normalizePath(args[[1L]], mustWork = FALSE)), dlls)",
  "if (length(mine) != 1L) fail('the installed binding', args[[1L]], 'is not a loaded DLL')",
  "sym <- getNativeSymbolInfo('_cuplyr_cuplyr_build_versions', mine[[1L]])",
  "b <- do.call(.Call, list(sym))",
  "if (!identical(unname(b[['libcudf']]), args[[2L]]) || !identical(unname(b[['rmm']]), args[[3L]]))",
  "  fail('built against libcudf', b[['libcudf']], 'and RMM', b[['rmm']], ', the lock says', args[[2L]], 'and', args[[3L]])",
  "gpu <- has_gpu()",
  "if (gpu) fail('has_gpu() is TRUE on a machine without a GPU')",
  "# The CUDA runtime looked for the driver when the binding was checked. With no",
  "# driver offered, none may be mapped. With the stub on LD_LIBRARY_PATH the stub",
  "# must have been loaded: it says so in the file CUPLYR_STUB_LOG names, with every",
  "# call made. /proc/self/maps can't show that: the CUDA runtime dlcloses a driver",
  "# that reports CUDA_ERROR_STUB_LIBRARY, so the stub is gone again by now.",
  "maps <- readLines('/proc/self/maps')",
  "cuda <- unique(sub('^.* ', '', grep('libcuda[.]so[.]1', maps, value = TRUE)))",
  "stub_log <- character()",
  "if (nzchar(args[[4L]])) {",
  "  stub_log <- if (file.exists(args[[5L]])) readLines(args[[5L]]) else character()",
  "  if (!'loaded' %in% stub_log)",
  "    fail('the stub driver', args[[4L]], 'was never loaded by the first GPU call; its log', args[[5L]], 'says:',",
  "         if (length(stub_log)) paste(stub_log, collapse = ' / ') else 'nothing')",
  "} else {",
  "  if (length(cuda)) fail('a libcuda.so.1 is mapped, but none was offered:', cuda)",
  "  # a driver loaded and closed again leaves no mapping, but the stub logs its load",
  "  if (file.exists(args[[5L]]))",
  "    fail('the stub driver was reached, but none was offered; its log', args[[5L]], 'says:',",
  "         paste(readLines(args[[5L]]), collapse = ' / '))",
  "}",
  "audit <- cuplyr_runtime_audit()",
  "if (nrow(audit) == 0L || !all(audit$status == 'ok'))",
  "  fail('cuplyr_runtime_audit() is not all ok:', paste(audit$path, audit$status, collapse = '; '))",
  "# the startup message is the no-driver message, not \"No GPU detected\"",
  "if (!grepl(msg, paste(startup, collapse = ' '), fixed = TRUE))",
  "  fail('the startup message does not carry the no-driver message:', paste(startup, collapse = ' / '))",
  "if (any(grepl('No GPU detected', startup, fixed = TRUE)))",
  "  fail('the startup message says \"No GPU detected\": ', paste(startup, collapse = ' / '))",
  "cat('startup message:', gsub('\\n', ' | ', paste(startup, collapse = ' / ')), '\\n')",
  "cat('libcuda.so.1 mapped:', if (length(cuda)) paste(cuda, collapse = ', ') else 'no', '\\n')",
  "if (nzchar(args[[4L]])) cat('stub driver log:', paste(stub_log, collapse = ' / '), '\\n')",
  "cat('source', info$binding_source, '; first call:', class(err)[[1L]], '; loaded DLL', args[[1L]],",
  "    '; libcudf', b[['libcudf']], 'RMM', b[['rmm']], '; has_gpu()', gpu, ';', nrow(audit), 'files ok\\n')"
), child)

# CUPLYR_BINDING is empty: the child proves the loader finds the install without help.
stub_log <- file.path(work, "stub.log")
run_child <- function(ld_path, stub = "") {
  unlink(stub_log)
  system2(file.path(R.home("bin"), "Rscript"),
          c("--vanilla", shQuote(child), shQuote(binding), shQuote(built[["libcudf"]]),
            shQuote(built[["rmm"]]), shQuote(stub), shQuote(stub_log)),
          stdout = TRUE, stderr = TRUE,
          env = c("CUPLYR_BINDING=",
                  paste0("CUPLYR_STUB_LOG=", shQuote(stub_log)),
                  paste0("CUPLYR_CACHE_DIR=", shQuote(cache)),
                  paste0("LD_LIBRARY_PATH=", shQuote(ld_path)),
                  paste0("R_LIBS=", shQuote(paste(.libPaths(), collapse = ":")))))
}
stub_so <- normalizePath(file.path(stub_dir, "libcuda.so.1"))
for (case in list(list(label = "no libcuda.so.1", ld_path = ld, stub = ""),
                  list(label = "the stub libcuda.so.1", ld_path = ld_stub, stub = stub_so))) {
  step("a fresh R loads the installed binding with ", case$label)
  out <- run_child(case$ld_path, case$stub)
  cat(out, sep = "\n")
  check(is.null(attr(out, "status")), "the fresh R with ", case$label, " failed (status ",
        attr(out, "status"), ")")
}

step("passed")
