# smoke-test.R --tarball T --row ROW --zip Z --wheels DIR --lock LOCK --stub-dir DIR --work DIR
#
# The smoke test of one binding build (run by .github/workflows/binding.yaml
# in the build job, on a machine without a GPU): the zip Z and the row ROW
# (binding-row's output) are installed and loaded the way a user gets them.
#
#   --tarball    the pure-R package, as `R CMD build` made it
#   --row        the inst/runtime/binding.tsv row (9 tab-separated fields) of Z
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
#      zip, with no libcuda.so.1: the install must finish with one
#      cuplyr_install_warning that names libcuda.so.1 and the NVIDIA driver
#   3. with the stub libcuda.so.1 on LD_LIBRARY_PATH, cuplyr_install(reinstall =
#      TRUE) must finish with no warning: the child test-load ran, and the
#      binding's routines matched inst/native-symbols.tsv
#   4. a fresh R loads cuplyr with the installed binding: it is accepted, the
#      libcudf and RMM it was built against are the lock's, has_gpu() is FALSE
#      and cuplyr_runtime_audit() finds every installed file "ok"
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
columns <- c("platform", "r_version", "cuplyr_version", "source_sha256", "filename", "url",
             "size", "sha256", "members")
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

step("cuplyr_install() with no libcuda.so.1: the driver warning")
check(!nzchar(Sys.which("ldconfig")) ||
        !any(grepl("libcuda\\.so\\.1", system2("ldconfig", "-p", stdout = TRUE, stderr = FALSE))),
      "this machine has a libcuda.so.1; the smoke test needs one without")
warned <- install_collecting(mirror = mirror)
check(length(warned) == 1L, "expected one warning without a driver, got ", length(warned), ": ",
      paste(vapply(warned, `[[`, "", "message"), collapse = " | "))
check("cuplyr_install_warning" %in% warned[[1L]]$class, "the warning has class ",
      paste(warned[[1L]]$class, collapse = "/"), ", not cuplyr_install_warning")
check(grepl("libcuda.so.1", warned[[1L]]$message, fixed = TRUE) &&
        grepl("NVIDIA driver", warned[[1L]]$message, fixed = TRUE),
      "the warning does not name libcuda.so.1 and the NVIDIA driver: ", warned[[1L]]$message)
info <- cuplyr::cuplyr_backend_info()
check(info$runtime_installed && info$binding_installed, "the runtime and the binding are not both installed")

# --- 3. with the stub driver -----------------------------------------------------------

step("cuplyr_install(reinstall = TRUE) with the stub libcuda.so.1: no warning")
ld <- Sys.getenv("LD_LIBRARY_PATH", "")
ld_stub <- paste(c(stub_dir, if (nzchar(ld)) ld), collapse = ":")
Sys.setenv(LD_LIBRARY_PATH = ld_stub)
warned <- install_collecting(mirror = mirror, reinstall = TRUE)
check(length(warned) == 0L, "the install with the stub driver warned: ",
      paste(vapply(warned, `[[`, "", "message"), collapse = " | "))
info <- cuplyr::cuplyr_backend_info()
check(info$runtime_installed && info$binding_installed, "the runtime and the binding are not both installed")
binding <- file.path(info$binding_path, "lib", "cuplyr.so")
check(file.exists(binding), binding, " does not exist")
Sys.setenv(LD_LIBRARY_PATH = ld)

# --- 4. a fresh R loads it ---------------------------------------------------------------

step("a fresh R loads the installed binding")
built <- stats::setNames(
  c(locked$version[locked$package == "libcudf-cu13"], locked$version[locked$package == "librmm-cu13"]),
  c("libcudf", "rmm")
)
check(!anyNA(built) && length(built) == 2L, "the wheel lock has no libcudf-cu13 / librmm-cu13 row")
child <- file.path(work, "load.R")
writeLines(c(
  "args <- commandArgs(TRUE)",
  "fail <- function(...) { cat('FAIL:', ..., '\\n'); quit(save = 'no', status = 1L) }",
  "suppressPackageStartupMessages(library(cuplyr))",
  "info <- cuplyr_backend_info()",
  "if (is.na(info$loaded_binding) || normalizePath(info$loaded_binding) != normalizePath(args[[1L]]))",
  "  fail('the loaded binding is', info$loaded_binding, ', not', args[[1L]], ':', cuplyr:::.cuplyr_binding$error)",
  "b <- cuplyr:::cuplyr_build_versions()",
  "if (!identical(unname(b[['libcudf']]), args[[2L]]) || !identical(unname(b[['rmm']]), args[[3L]]))",
  "  fail('built against libcudf', b[['libcudf']], 'and RMM', b[['rmm']], ', the lock says', args[[2L]], 'and', args[[3L]])",
  "if (has_gpu()) fail('has_gpu() is TRUE on a machine without a GPU')",
  "audit <- cuplyr_runtime_audit()",
  "if (nrow(audit) == 0L || !all(audit$status == 'ok'))",
  "  fail('cuplyr_runtime_audit() is not all ok:', paste(audit$path, audit$status, collapse = '; '))",
  "cat('loaded', info$loaded_binding, '; libcudf', b[['libcudf']], 'RMM', b[['rmm']], '; has_gpu() FALSE;',",
  "    nrow(audit), 'files ok\\n')"
), child)
# TODO(#180): once the loader finds the managed binding itself, drop CUPLYR_BINDING
# here (the child then proves the install is found without help) and check the
# driver message #180 adds for a machine without libcuda.so.1.
out <- system2(file.path(R.home("bin"), "Rscript"),
               c("--vanilla", shQuote(child), shQuote(binding), shQuote(built[["libcudf"]]),
                 shQuote(built[["rmm"]])),
               stdout = TRUE, stderr = TRUE,
               env = c(paste0("CUPLYR_BINDING=", shQuote(binding)),
                       paste0("CUPLYR_CACHE_DIR=", shQuote(cache)),
                       paste0("LD_LIBRARY_PATH=", shQuote(ld_stub)),
                       paste0("R_LIBS=", shQuote(paste(.libPaths(), collapse = ":")))))
cat(out, sep = "\n")
check(is.null(attr(out, "status")), "the fresh R failed (status ", attr(out, "status"), ")")

step("passed")
