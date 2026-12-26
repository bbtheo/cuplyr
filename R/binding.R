# The binding: cuplyr's C++ (inst/binding/src/) is built separately as cuplyr.so and
# loaded here with dyn.load(); the wrappers in R/native.R call it through the
# NativeSymbolInfo objects cached in `.cuplyr_native`, at a registered symbol's cost.
#
# Nothing is loaded when the package loads. .onLoad gives every entry of
# `.cuplyr_native` an active binding whose getter runs cuplyr_require_backend() and
# returns the routine: the first wrapper call loads the binding, checks it, and
# replaces every entry by its plain NativeSymbolInfo, so later calls have no check.
# library(cuplyr) and has_gpu() load it too (not under CUPLYR_DISABLE_GPU).
#
# Which file is loaded, the first of:
#
#   1. $CUPLYR_BINDING, when set: exactly that path. A missing file is an
#      error naming the path, with no fallback to the next choice.
#   2. binding/cuplyr.so in the package directory (cuplyr_package_binding_path()):
#      shipped with the install (conda, an install from a checkout), or, under
#      pkgload::load_all(), the development build in inst/binding/.
#   3. a complete source build for this R minor and these binding sources
#      (cuplyr_install(source = TRUE, prefix = ), R/runtime.R): an explicit
#      choice for this R, so it comes before the download.
#   4. the managed runtime of this package's lock (what cuplyr_install() lays
#      out): the libraries in the runtime's lib/ are loaded first (local = TRUE,
#      in dependency order), then the installed binding. Only read: no write, no
#      network, no prompt, and no hashing of files (cuplyr_runtime_audit() does that).
#
# Every way it can fail is an error of class cuplyr_binding_error and one of
# cuplyr_error_backend_{not_installed, r_version, platform, no_driver,
# old_driver, unsupported_gpu, noexec, corrupt, system_library, libcudf_conflict,
# cudart_conflict}, with
# a message that names the fix. A failure before anything was dyn.load()ed (not
# installed, no binding for this R or platform, another libcudf or (managed
# runtime only) another libcudart in the process, a missing file) is checked
# again on every call, so a cuplyr_install() in the session is picked up. A
# failure after a load attempt is kept for the session: dlopen is not repeated,
# and the message says to restart R after the fix. .cuplyr_binding$error holds
# the last message either way.
#
# The one kept failure that must also outlive the namespace is a libcudart the
# load itself pulled in (cuplyr_cudart_conflict() after the load): the DLL stays
# in the process, bound to the wrong runtime, and a fresh namespace
# (unloadNamespace() and library(), load_all()) would otherwise accept it. It is
# recorded in the option cuplyr.binding_refusal (the DLL's path and the error) and
# signalled again whenever that DLL is the one in use.
#
# Before it is used, the routines the library registers are compared with the
# manifest the package ships (inst/native-symbols.tsv): same names, same number
# of arguments. A library that differs is refused (it stays loaded: see below).
#
# A copy of cuplyr.so is never unloaded and never loaded twice. Its column
# finalizers and the process's memory resource point into it (see
# inst/binding/src/memory_resource.cpp), and dyn.load() of an already loaded
# path unloads the old copy first. A second load of the package (load_all(),
# unloadNamespace() and library()) reuses the DLL named "cuplyr" already in the
# session.
#
# Seams the tests replace: cuplyr_package_binding_path(), cuplyr_dyn_load(),
# cuplyr_nvidia_driver_version(), cuplyr_device_compute_capability(), and, from
# R/runtime.R, cuplyr_runtime_lock_dir(), cuplyr_platform(), cuplyr_glibc_probe() and
# cuplyr_cache_can_execute().

# NativeSymbolInfo objects by symbol name. Active bindings (see above) until the
# binding is accepted, then the plain objects.
.cuplyr_native <- new.env(parent = emptyenv())

# The loader's state: `loaded` (TRUE once a binding was accepted), `path` and
# `source` of the DLL in use, `error` (the last failure's message, NULL after a
# success) and `failure` (the condition of a failure after a load attempt,
# which is signalled again instead of loading again).
.cuplyr_binding <- new.env(parent = emptyenv())

# --- seams ---------------------------------------------------------------------

# The binding shipped in the package directory, "" when there is none.
cuplyr_package_binding_path <- function() {
  system.file("binding", "cuplyr.so", package = "cuplyr")
}

# Every dyn.load() of the loader. `now = TRUE` so a missing symbol or library is
# an error here and not a crash at the first call.
cuplyr_dyn_load <- function(path, local = TRUE) {
  dyn.load(path, local = local, now = TRUE)
}

# The manifest as a data frame (symbol, nargs), or an error naming the file.
cuplyr_read_manifest <- function(path = system.file("native-symbols.tsv", package = "cuplyr")) {
  if (!nzchar(path) || !file.exists(path)) {
    stop("the package's symbol manifest (native-symbols.tsv) is missing", call. = FALSE)
  }
  lines <- readLines(path, warn = FALSE)
  if (!identical(lines[1L], "symbol\tnargs")) {
    stop("the symbol manifest ", path, " does not start with a 'symbol<TAB>nargs' header", call. = FALSE)
  }
  fields <- strsplit(lines[-1L][nzchar(lines[-1L])], "\t", fixed = TRUE)
  data.frame(symbol = vapply(fields, `[`, "", 1L),
             nargs = suppressWarnings(as.integer(vapply(fields, `[`, "", 2L))),
             stringsAsFactors = FALSE)
}

# How the routines a library registers differ from the manifest: a character
# vector of the differences (named symbols), empty when there are none.
cuplyr_binding_differences <- function(routines, manifest) {
  got <- vapply(routines, function(r) as.integer(r$numParameters), 1L)
  names(got) <- names(routines)
  some <- function(x) {
    paste0(paste(utils::head(x, 5L), collapse = ", "),
           if (length(x) > 5L) paste0(" and ", length(x) - 5L, " more") else "")
  }
  out <- character()
  absent <- setdiff(manifest$symbol, names(got))
  if (length(absent) > 0L) {
    out <- c(out, paste0("routines the package expects and the binding lacks: ", some(absent)))
  }
  extra <- setdiff(names(got), manifest$symbol)
  if (length(extra) > 0L) {
    out <- c(out, paste0("routines the binding registers and the package does not know: ", some(extra)))
  }
  both <- manifest[manifest$symbol %in% names(got), , drop = FALSE]
  changed <- both$symbol[!is.na(both$nargs) & both$nargs != got[both$symbol]]
  if (length(changed) > 0L) {
    out <- c(out, paste0("routines with another number of arguments: ",
                         some(paste0(changed, " (binding ", got[changed], ", package ",
                                     both$nargs[match(changed, both$symbol)], ")"))))
  }
  out
}

# The routine symbols the wrappers in R/native.R read, found in their code: what
# cuplyr_native_placeholders() uses when the manifest can't be read.
cuplyr_native_wrapper_symbols <- function() {
  ns <- topenv(environment())
  syms <- unlist(lapply(as.list(ns, all.names = TRUE), function(f) {
    if (is.function(f) && !is.primitive(f)) all.names(body(f)) else character()
  }), use.names = FALSE)
  unique(grep("^_cuplyr_", syms, value = TRUE))
}

# The loaded DLL named "cuplyr" that goes with `path`: the one at that path, else
# the most recently loaded one, else NULL.
cuplyr_loaded_dll <- function(path) {
  dlls <- unclass(getLoadedDLLs())
  dlls <- dlls[names(dlls) == "cuplyr"]
  if (length(dlls) == 0L) {
    return(NULL)
  }
  paths <- vapply(dlls, function(d) normalizePath(unclass(d)[["path"]], mustWork = FALSE), "")
  same <- which(paths == normalizePath(path, mustWork = FALSE))
  dlls[[if (length(same) > 0L) same[[1L]] else length(dlls)]]
}

# --- failures ------------------------------------------------------------------

# Stop with a classed error. `sticky` keeps it for the session (a load was
# attempted). The message is also the last .cuplyr_binding$error.
cuplyr_backend_fail <- function(class, message, sticky = FALSE) {
  cnd <- structure(
    class = c(class, "cuplyr_binding_error", "error", "condition"),
    list(message = message, call = NULL)
  )
  .cuplyr_binding$error <- message
  if (sticky) {
    .cuplyr_binding$failure <- cnd
  }
  stop(cnd)
}

cuplyr_restart_note <- " A failed load is not retried: restart R after fixing this."

# A field of the package's runtime lock, NA when the lock can't be read.
cuplyr_lock_field <- function(field) {
  tryCatch(cuplyr_runtime_lock(quiet = TRUE)[[field]], error = function(e) NA_character_)
}

# "13.3" or "4.6.1" as "13.3" / "4.6": its first two numbers.
cuplyr_major_minor <- function(version) {
  if (length(version) != 1L || is.na(version)) {
    return(NA_character_)
  }
  parts <- strsplit(version, ".", fixed = TRUE)[[1L]]
  if (length(parts) < 2L) NA_character_ else paste(as.integer(parts[1:2]), collapse = ".")
}

# A RAPIDS version as the headers write it ("26.10.2", "26.02.0": the minor has
# two digits): the lock gives it as PyPI does.
cuplyr_format_rapids <- function(version) {
  parts <- suppressWarnings(as.integer(strsplit(version, ".", fixed = TRUE)[[1L]]))
  if (length(parts) < 2L || anyNA(parts)) {
    return(version)
  }
  sprintf("%d.%02d.%d", parts[[1L]], parts[[2L]], if (length(parts) >= 3L) parts[[3L]] else 0L)
}

# --- choosing a binding, without loading it ---------------------------------------

# Where the binding would come from: list(source, path, problem). `source` is
# "CUPLYR_BINDING", "package", "source" (a cuplyr_install(source = TRUE) build) or
# "managed" (NA when there is none), `path` the file; for "source" also `prefix`
# (the RAPIDS it was built against), for "managed" `runtime` (its directory) and
# `lock`. `problem` is NULL, or list(class, message) of why nothing can be loaded.
# Read-only: it creates nothing and loads nothing.
cuplyr_resolve_binding <- function() {
  named <- Sys.getenv("CUPLYR_BINDING", "")
  if (nzchar(named)) {
    if (!file.exists(named)) {
      return(cuplyr_resolve_none("cuplyr_error_backend_corrupt", paste0(
        "the GPU binding ", named, " (named by CUPLYR_BINDING) does not exist. ",
        "Point CUPLYR_BINDING at a built cuplyr.so, or unset it to use the package's ",
        "own binding, a source build or the managed runtime (cuplyr_install())."
      )))
    }
    # The library's init routine is R_init_cuplyr, which R looks for by the file
    # name: under any other name it loads with no routines registered.
    if (!identical(basename(named), "cuplyr.so")) {
      return(cuplyr_resolve_none("cuplyr_error_backend_corrupt", paste0(
        "the GPU binding ", named, " (named by CUPLYR_BINDING) is not called cuplyr.so, ",
        "which the library's init routine (R_init_cuplyr) needs.", cuplyr_binding_env_fix
      )))
    }
    return(list(source = "CUPLYR_BINDING", path = named, problem = NULL))
  }
  shipped <- cuplyr_package_binding_path()
  if (nzchar(shipped)) {
    return(list(source = "package", path = shipped, problem = NULL))
  }
  built <- cuplyr_source_build()
  if (!is.null(built)) {
    return(list(source = "source", path = built$so, problem = NULL, prefix = built$prefix))
  }
  cuplyr_resolve_managed()
}

cuplyr_resolve_none <- function(class, message) {
  list(source = NA_character_, path = NA_character_, problem = list(class = class, message = message))
}

cuplyr_resolve_managed <- function() {
  p <- cuplyr_platform()
  lock <- tryCatch(cuplyr_runtime_lock(platform = cuplyr_platform_id(p), quiet = TRUE),
                   error = function(e) e)
  if (inherits(lock, "error")) {
    return(cuplyr_resolve_none("cuplyr_error_backend_corrupt", paste0(
      "cuplyr's runtime lock files could not be read (", conditionMessage(lock),
      "). Reinstall cuplyr."
    )))
  }

  found <- paste0(p$os, " ", p$arch, ", glibc ", if (is.na(p$glibc)) "not found" else p$glibc)
  platform_ok <- identical(p$os, "Linux") && p$arch %in% c("x86_64", "amd64") &&
    !is.na(p$glibc) && !is.na(lock$min_glibc) &&
    utils::compareVersion(p$glibc, lock$min_glibc) >= 0
  if (!platform_ok) {
    return(cuplyr_resolve_none("cuplyr_error_backend_platform", paste0(
      "cuplyr's GPU runtime needs Linux on x86_64 with glibc ", lock$min_glibc,
      " or newer; this machine is ", found, ". Use a supported machine, ",
      if (identical(p$os, "Linux")) {
        "build the binding against your own RAPIDS with cuplyr_install(source = TRUE, prefix = ...), "
      },
      "or point CUPLYR_BINDING at one."
    )))
  }
  # no wheel lock for this platform (a lock whose id this R can't hash has one)
  if (is.na(lock$runtime_id) && !isTRUE(lock$id_unavailable)) {
    return(cuplyr_resolve_none("cuplyr_error_backend_platform", paste0(
      "this version of cuplyr pins no GPU runtime for ", lock$platform, " (", found, ")"
    )))
  }

  minor <- cuplyr_r_minor()
  row <- cuplyr_binding_row(lock, minor)
  if (is.null(row)) {
    b <- lock$binding_rows
    published <- if (is.null(b)) character() else {
      sort(unique(b$r_version[b$platform == lock$platform & b$source_sha256 == cuplyr_source_hash() &
                                cuplyr_rows_same_runtime(b, lock)]))
    }
    return(cuplyr_resolve_none("cuplyr_error_backend_r_version", paste0(
      "cuplyr has no GPU binding for R ", minor, " on ", lock$platform, " (",
      if (length(published) > 0L) paste0("published for R ", paste(published, collapse = ", "))
      else "none is published for this version of cuplyr yet",
      "). Use R ", if (length(published) > 0L) "of one of those versions" else "with a build of cuplyr that has one",
      ", install a cuplyr release built for R ", minor, ", or build the binding against your own ",
      "RAPIDS with cuplyr_install(source = TRUE, prefix = ...)."
    )))
  }
  # Only now the runtime id matters: it names the cache directories, and this R makes
  # it only with the digest package. Whether a binding exists for this R is told
  # without it (above).
  if (isTRUE(lock$id_unavailable)) {
    return(cuplyr_resolve_none("cuplyr_error_backend_not_installed", paste0(
      "cuplyr's GPU runtime is not installed, and this R (", getRversion(), ") can't find where ",
      "it would be without the 'digest' package. Run install.packages(\"digest\"), then ",
      "cuplyr_install() to download the runtime once."
    )))
  }

  root <- cuplyr_cache_dir()
  runtime <- cuplyr_runtime_dir(root, lock)
  bdir <- cuplyr_binding_dir(root, lock, row, minor)
  need_runtime <- !cuplyr_is_complete(runtime)
  need_binding <- !cuplyr_is_complete(bdir)
  if (need_runtime || need_binding) {
    bytes <- (if (need_runtime) sum(as.numeric(lock$runtime_rows$size)) else 0) +
      (if (need_binding) as.numeric(row$size) else 0)
    return(cuplyr_resolve_none("cuplyr_error_backend_not_installed", paste0(
      "cuplyr's GPU runtime is not installed (looked in ", root, "). ",
      "Run cuplyr_install() to download it once: about ", round(bytes / 1e6), " MB."
    )))
  }
  list(source = "managed", path = file.path(bdir, "lib", "cuplyr.so"), problem = NULL,
       runtime = runtime, lock = lock)
}

# The libcudf.so in `dir` as a resolved path (the maps file lists real files, and
# a runtime's libcudf.so is often a link), NULL when there is none.
cuplyr_libcudf_in <- function(dir) {
  if (!dir.exists(dir)) {
    return(NULL)
  }
  files <- list.files(dir, pattern = "^libcudf\\.so(\\.[0-9]+)*$")
  if (length(files) == 0L) {
    return(NULL)
  }
  normalizePath(file.path(dir, if ("libcudf.so" %in% files) "libcudf.so" else files[[1L]]),
                mustWork = FALSE)
}

# The libcudf file a binding outside the managed runtime would resolve: the
# dynamic linker looks in the directories of its RPATH only when it has no
# RUNPATH, then in LD_LIBRARY_PATH; with a RUNPATH, LD_LIBRARY_PATH comes first
# and the RUNPATH after it ($ORIGIN is the binding's directory). NULL when the
# file can't be read or none of the directories holds one (the system's own
# directories are not searched: unknown means no refusal).
cuplyr_binding_libcudf_file <- function(path) {
  dyn <- tryCatch(cuplyr_elf_dynamic(path), error = function(e) NULL)
  if (is.null(dyn)) {
    return(NULL)
  }
  split <- function(x) if (is.na(x)) character() else strsplit(x, ":", fixed = TRUE)[[1L]]
  env <- strsplit(Sys.getenv("LD_LIBRARY_PATH", ""), ":", fixed = TRUE)[[1L]]
  dirs <- if (!is.na(dyn$runpath)) {
    c(env, split(dyn$runpath))
  } else {
    c(split(dyn$rpath), env)
  }
  origin <- dirname(normalizePath(path, mustWork = FALSE))
  dirs <- gsub("${ORIGIN}", origin, gsub("$ORIGIN", origin, dirs, fixed = TRUE), fixed = TRUE)
  for (d in dirs[nzchar(dirs)]) {
    found <- cuplyr_libcudf_in(d)
    if (!is.null(found)) {
      return(found)
    }
  }
  NULL
}

# A libcudf already mapped into the process that is not the one the binding
# would use: a message, or NULL (also when it can't be told). `mapped` is the
# process's mapped files, read once for this and the libcudart check.
cuplyr_libcudf_conflict <- function(res, mapped = cuplyr_mapped_files()) {
  lib <- loaded_libcudf_path(mapped = mapped)
  if (length(lib) != 1L || is.na(lib)) {
    return(NULL)
  }
  want <- if (identical(res$source, "managed")) {
    dir <- file.path(res$runtime, "lib")
    cuplyr_libcudf_in(dir) %||% file.path(dir, "libcudf.so")
  } else {
    cuplyr_binding_libcudf_file(res$path)
  }
  if (is.null(want)) {
    return(NULL)
  }
  if (identical(normalizePath(lib, mustWork = FALSE), normalizePath(want, mustWork = FALSE))) {
    return(NULL)
  }
  paste0(
    "another libcudf is already loaded in this R process (", lib, "), and cuplyr's GPU binding ",
    "(", res$path, ") uses ", want, ". Two copies of libcudf in a process are ",
    "not supported. Restart R and load cuplyr before the package that loads the other ",
    "libcudf, or remove it from LD_LIBRARY_PATH."
  )
}

# The files mapped into this process (the paths of /proc/self/maps, unique, a
# trailing " (deleted)" removed): character() when the file can't be read.
cuplyr_mapped_files <- function(maps_file = "/proc/self/maps") {
  lines <- tryCatch(
    suppressWarnings(readLines(maps_file, warn = FALSE)),
    error = function(e) character()
  )
  # address perms offset dev inode  pathname (the path may contain spaces)
  # useBytes: a path with a non-UTF-8 byte must not raise a warning.
  has_path <- grepl("^\\S+\\s+\\S+\\s+\\S+\\s+\\S+\\s+\\S+\\s+/", lines, useBytes = TRUE)
  paths <- sub("^\\S+\\s+\\S+\\s+\\S+\\s+\\S+\\s+\\S+\\s+", "",
               lines[has_path], useBytes = TRUE)
  unique(sub(" \\(deleted\\)$", "", paths, useBytes = TRUE))
}

# Another libcudart of the managed runtime's soname mapped into the process,
# one that is not the runtime's own file: a message, or NULL. The downloaded
# binding has NEEDED libcudart.so.<N>, and the dynamic linker takes the first
# object of that soname already loaded, so a copy mapped from elsewhere
# (reticulate and a CUDA Python wheel, a conda runtime, LD_PRELOAD) would serve
# libcudf and the binding instead of the runtime's. Only the managed runtime is
# checked: the other sources take their libcudart from the environment they
# were built against, and cuplyr has no copy of its own to compare with. Another
# soname major never satisfies the NEEDED, so it is no conflict.
# `after_load`: the check after the binding was loaded. The copy is then one cuplyr's
# own load pulled in, so "load cuplyr first" would not help and the advice differs.
cuplyr_cudart_conflict <- function(res, mapped = cuplyr_mapped_files(), after_load = FALSE) {
  if (!identical(res$source, "managed")) {
    return(NULL)
  }
  dir <- file.path(res$runtime, "lib")
  files <- list.files(dir, pattern = "^libcudart\\.so\\.[0-9]+$")
  if (length(files) == 0L) {
    return(NULL)
  }
  file <- files[[1L]]
  major <- sub("^libcudart\\.so\\.", "", file)
  own <- normalizePath(file.path(dir, file), mustWork = FALSE)
  # the file name by bytes, as the maps parser reads it: a path that is not valid
  # in this locale must not warn or give NA
  base <- sub("^.*/", "", mapped, useBytes = TRUE)
  cand <- mapped[grepl(paste0("^libcudart\\.so\\.", major, "(\\.|$)"), base, useBytes = TRUE)]
  other <- cand[normalizePath(cand, mustWork = FALSE) != own]
  if (length(other) == 0L) {
    return(NULL)
  }
  if (after_load) {
    return(paste0(
      "loading cuplyr's GPU binding mapped another CUDA runtime into this R process (",
      other[[1L]], "); the binding needs its own, ", own, ". Two copies of libcudart in a ",
      "process are not supported. cuplyr's own load pulled it in, so loading cuplyr first does ",
      "not help: find what leads the dynamic linker to it (LD_PRELOAD, LD_LIBRARY_PATH, or the ",
      "directory of another CUDA installation on the library path) and remove that."
    ))
  }
  paste0(
    "another CUDA runtime is already loaded in this R process (", other[[1L]],
    "), and cuplyr's GPU binding needs its own, ", own, ". Two copies of libcudart in a ",
    "process are not supported. Restart R and load cuplyr (any GPU call, or has_gpu()) before ",
    "the package that loads the other CUDA runtime, or remove it from LD_PRELOAD and ",
    "LD_LIBRARY_PATH."
  )
}

# The refusal of a binding bound to another libcudart outlives the namespace (see
# the top of this file): the option cuplyr.binding_refusal holds the DLL's path
# and the error. Like cuplyr.gpu_available it is load state that has to outlive
# the namespace, not an option a user sets, so it is not in the option registry
# (the diagnostics test's scan of option reads excludes both by name).
cuplyr_record_refusal <- function(path, class, message) {
  rec <- list(path = normalizePath(path, mustWork = FALSE), class = class, message = message)
  options(cuplyr.binding_refusal = rec)
}

# The recorded refusal when `path` is the DLL it was recorded for, else NULL.
cuplyr_recorded_refusal <- function(path) {
  rec <- getOption("cuplyr.binding_refusal")
  if (is.list(rec) && identical(rec$path, normalizePath(path, mustWork = FALSE))) rec else NULL
}

# --- loading -------------------------------------------------------------------------

# The installed NVIDIA driver's version as the kernel module reports it
# ("580.65.06"); where the module has no report file (WSL2 serves the GPU through
# /dev/dxg, with no nvidia.ko), what nvidia-smi says, as check_deps() reads it.
# NA_character_ when neither tells (no driver, or not Linux). Read only where
# libcuda.so.1 can't tell (it did not load) and by the install, never to load.
cuplyr_nvidia_driver_version <- function(path = "/proc/driver/nvidia/version") {
  lines <- tryCatch(suppressWarnings(readLines(path, n = 1L, warn = FALSE)),
                    error = function(e) NULL)
  if (is.null(lines)) {
    return(cuplyr_nvidia_smi_driver_version())
  }
  line <- lines[grepl("^NVRM version:", lines)]
  hit <- regmatches(line, regexpr("\\s[0-9]+\\.[0-9]+(\\.[0-9]+)?\\s", line))
  if (length(hit) == 0L) NA_character_ else trimws(hit[[1L]])
}

# The driver version nvidia-smi reports, as check_deps() reads it (the query form
# first, then its header), NA_character_ when it is missing or fails.
cuplyr_nvidia_smi_driver_version <- function() {
  check_nvidia_driver()$value
}

# The oldest compute capability the binding's CUDA supports: Turing (7.5) from CUDA 13,
# which dropped Volta, and Volta (7.0, what RAPIDS needs) before it. `cuda_major` is
# the binding's CUDA runtime major, NA when it doesn't say.
cuplyr_min_compute_capability <- function(cuda_major) {
  if (!is.na(cuda_major) && cuda_major >= 13L) "7.5" else "7.0"
}

# The compute capability of the current device ("8.9") as the loaded binding's gpu_info()
# reports it, NA_character_ when there is no device, the call fails or it returns
# anything else (the loader's tests load fakes). `routines` is the library's .Call table:
# the symbols of `.cuplyr_native` are not in place yet while the binding is being checked.
cuplyr_device_compute_capability <- function(routines) {
  info <- tryCatch(cuplyr_call_routine(routines[["_cuplyr_gpu_info"]]), error = function(e) NULL)
  cc <- if (is.list(info)) info[["compute_capability"]] else NULL
  if (is.character(cc) && length(cc) == 1L && grepl("^[0-9]+\\.[0-9]+$", cc)) cc else NA_character_
}

# What to do about files that can't be executed in `dir`: the mount is noexec.
cuplyr_noexec_fix <- function(dir) {
  paste0(
    "The filesystem holding ", dir, " is mounted noexec, so the libraries cuplyr keeps there ",
    "can't be mapped into R. Set CUPLYR_CACHE_DIR to a directory on a filesystem that allows ",
    "executing files (some systems mount /tmp noexec), then install again."
  )
}

# " (<driver> or newer, for CUDA <cuda>)", or "" when either is unknown. Said
# only of what is known: the managed runtime's lock, or a binding whose CUDA
# major is the lock's (the lock's minimum driver is for the lock's CUDA).
cuplyr_driver_need <- function(min_driver, cuda) {
  if (is.na(min_driver) || is.na(cuda)) "" else paste0(" (", min_driver, " or newer, for CUDA ", cuda, ")")
}

# The fix for a CUPLYR_BINDING file that won't do.
cuplyr_binding_env_fix <- paste0(
  " Point CUPLYR_BINDING at a cuplyr.so built for this version of cuplyr, or unset it to use ",
  "the package's own binding, a source build or the managed runtime (cuplyr_install())."
)

# A directory on LD_LIBRARY_PATH named `stubs` that holds a libcuda.so.1 (a CUDA
# toolkit's stub driver library, which hides the real one when it comes first),
# or NA.
cuplyr_stub_libcuda_dir <- function() {
  dirs <- strsplit(Sys.getenv("LD_LIBRARY_PATH", ""), ":", fixed = TRUE)[[1L]]
  dirs <- dirs[nzchar(dirs) & basename(dirs) == "stubs"]
  hit <- dirs[file.exists(file.path(dirs, "libcuda.so.1"))]
  if (length(hit) > 0L) hit[1L] else NA_character_
}

# What a failed dyn.load() says, as a classed error (sticky: a load was tried).
# The CUDA a binding outside the managed runtime needs is not known here (it is
# read from the loaded binding), so its messages name no driver version.
cuplyr_load_failure <- function(res, path, what) {
  text <- paste(what, collapse = " ")
  managed <- identical(res$source, "managed")
  need <- if (managed) cuplyr_driver_need(res$lock$min_driver, res$lock$cuda) else ""
  # A CUDA 13 library calling a driver API function (cuFoo; cuFile is
  # libcufile's) an older libcuda.so.1 lacks: the driver loaded and is too old.
  if (grepl("undefined symbol: cu(?!File)[A-Z]", text, perl = TRUE)) {
    found <- cuplyr_nvidia_driver_version()
    return(cuplyr_backend_fail("cuplyr_error_backend_old_driver", paste0(
      "the NVIDIA driver is too old for the CUDA runtime cuplyr's GPU binding needs (",
      text, "). The driver found is ",
      if (is.na(found)) "unknown (its version could not be read)" else found,
      if (managed && !is.na(res$lock$min_driver) && !is.na(res$lock$cuda)) {
        paste0("; the runtime (CUDA ", res$lock$cuda, ") needs driver ", res$lock$min_driver, " or newer")
      },
      ". Update the NVIDIA driver.", cuplyr_restart_note
    ), sticky = TRUE))
  }
  if (grepl("libR.so", text, fixed = TRUE)) {
    why <- cuplyr_libr_explanation(rebuild = identical(res$source, "source"))
    return(cuplyr_backend_fail("cuplyr_error_backend_platform", paste0(
      "the GPU binding ", path, " could not be loaded: ", why[[1L]], " ", why[[2L]],
      cuplyr_restart_note
    ), sticky = TRUE))
  }
  if (grepl("libcuda\\.so", text)) {
    return(cuplyr_backend_fail("cuplyr_error_backend_no_driver", paste0(
      "cuplyr could not find the NVIDIA driver (libcuda.so.1 failed to load: ", text, "). ",
      "Install the NVIDIA driver", need,
      " on this machine; a container needs the GPU passed in (--gpus all).",
      cuplyr_restart_note
    ), sticky = TRUE))
  }
  if (grepl("(GLIBCXX|CXXABI|GLIBC)_[0-9.]+' not found", text)) {
    which <- if (grepl("GLIBC_", text, fixed = TRUE) && !grepl("GLIBCXX_", text, fixed = TRUE)) {
      "libc (glibc)"
    } else {
      "libstdc++"
    }
    return(cuplyr_backend_fail("cuplyr_error_backend_system_library", paste0(
      "a system library is too old for cuplyr's GPU binding: ", text, ". The ", which,
      " the process found is older than the one the binding needs; an older copy ",
      "earlier on LD_LIBRARY_PATH (conda and module systems add one) usually shadows the ",
      "system one. Remove it from LD_LIBRARY_PATH or update ", which, ".",
      cuplyr_restart_note
    ), sticky = TRUE))
  }
  # dlopen's two ways of saying the file can't be mapped executable: a noexec mount
  if (grepl("failed to map segment from shared object|Operation not permitted", text)) {
    msg <- paste0(
      if (managed) {
        paste0("the GPU runtime in ", res$runtime, " could not be loaded: ", text, ". ",
               cuplyr_noexec_fix(cuplyr_cache_dir()))
      } else if (identical(res$source, "source")) {
        paste0("the GPU binding ", path, " (from a source build) could not be loaded: ", text, ". ",
               cuplyr_noexec_fix(cuplyr_cache_dir()))
      } else {
        # not in the cache: CUPLYR_CACHE_DIR would change nothing for it
        paste0("the GPU binding ", path, " (from ", res$source, ") could not be loaded: ", text, ". ",
               "Its directory is probably on a filesystem mounted noexec: ",
               if (identical(res$source, "CUPLYR_BINDING")) {
                 "move the file to one that allows executing files, and point CUPLYR_BINDING at it."
               } else {
                 "install cuplyr into a library on one that allows executing files."
               })
      },
      cuplyr_restart_note
    )
    return(cuplyr_backend_fail("cuplyr_error_backend_noexec", msg, sticky = TRUE))
  }
  if (managed) {
    msg <- paste0(
      "the GPU runtime in ", res$runtime, " could not be loaded: ", text, ". It may be damaged ",
      "or incomplete: run cuplyr_runtime_audit() to see which files differ, then ",
      "cuplyr_install(reinstall = TRUE).", cuplyr_restart_note
    )
  } else if (identical(res$source, "source")) {
    # a build whose prefix changed underneath it (RAPIDS moved or upgraded) fails here
    prefix <- res$prefix %||% NA_character_
    msg <- paste0(
      "the GPU binding ", path, " (from a source build",
      if (!is.na(prefix)) paste0(" against ", prefix), ") could not be loaded: ", text,
      ". Rebuild it with cuplyr_install(source = TRUE, reinstall = TRUE), or delete ",
      dirname(dirname(path)), " to use the managed runtime again.", cuplyr_restart_note
    )
  } else {
    msg <- paste0(
      "the GPU binding ", path, " (from ", res$source, ") could not be loaded: ", text, ".",
      if (identical(res$source, "CUPLYR_BINDING")) cuplyr_binding_env_fix,
      cuplyr_restart_note
    )
  }
  cuplyr_backend_fail("cuplyr_error_backend_corrupt", msg, sticky = TRUE)
}

# dyn.load() `path` through the seam; a failure is classified and kept.
cuplyr_load_one <- function(res, path, local) {
  out <- tryCatch(cuplyr_dyn_load(path, local), error = function(e) e)
  if (inherits(out, "error")) {
    cuplyr_load_failure(res, path, conditionMessage(out))
  }
  out
}

# What the loader finds out before it loads anything, read-only (loads nothing,
# writes nothing, keeps no failure): the source chosen, the cuplyr DLL already
# loaded for its path (then nothing else is looked at, but the refusal an earlier
# namespace recorded for that DLL, see the top of this file), else the problem
# that stands in the way (the resolution's, another libcudf or, for the managed
# runtime, another libcudart in the process, a runtime library that can't be
# read) and for the managed runtime the order its libraries load in. The
# process's mapped files are read once for both checks.
# list(res, dll, order, problem = NULL | list(class, message)).
# cuplyr_backend_load() fails with `problem`; the reports read it through
# cuplyr_backend_state(), so they can't disagree with the loader about it.
cuplyr_backend_plan <- function() {
  res <- cuplyr_resolve_binding()
  dll <- cuplyr_loaded_dll(if (is.na(res$path)) "" else res$path)
  plan <- list(res = res, dll = dll, order = NULL, problem = NULL)
  if (!is.null(dll)) {
    # a DLL an earlier namespace of this session found bound to another libcudart
    refusal <- cuplyr_recorded_refusal(unclass(dll)[["path"]])
    if (!is.null(refusal)) {
      plan$problem <- list(class = refusal$class, message = refusal$message)
    }
    return(plan)
  }
  if (!is.null(res$problem)) {
    plan$problem <- list(class = res$problem$class, message = res$problem$message)
    return(plan)
  }
  mapped <- cuplyr_mapped_files()
  conflict <- cuplyr_libcudf_conflict(res, mapped)
  if (!is.null(conflict)) {
    plan$problem <- list(class = "cuplyr_error_backend_libcudf_conflict", message = conflict)
    return(plan)
  }
  conflict <- cuplyr_cudart_conflict(res, mapped)
  if (!is.null(conflict)) {
    plan$problem <- list(class = "cuplyr_error_backend_cudart_conflict", message = conflict)
    return(plan)
  }
  if (identical(res$source, "managed")) {
    order <- tryCatch(cuplyr_load_order(file.path(res$runtime, "lib")), error = function(e) e)
    if (inherits(order, "error")) {
      plan$problem <- list(class = "cuplyr_error_backend_corrupt", message = paste0(
        "the GPU runtime in ", res$runtime, " could not be read: ", conditionMessage(order),
        ". Run cuplyr_runtime_audit() to see which files differ, then cuplyr_install(reinstall = TRUE)."
      ))
    } else {
      plan$order <- order
    }
  }
  plan
}

# Load the managed runtime's libraries (in the plan's order), then the binding.
# The DLL.
cuplyr_load_files <- function(plan) {
  res <- plan$res
  if (identical(res$source, "managed")) {
    lib <- file.path(res$runtime, "lib")
    # a second dyn.load() of a loaded path unloads the first
    have <- vapply(unclass(getLoadedDLLs()),
                   function(d) normalizePath(unclass(d)[["path"]], mustWork = FALSE), "")
    for (f in plan$order) {
      p <- file.path(lib, f)
      if (!normalizePath(p, mustWork = FALSE) %in% have) {
        cuplyr_load_one(res, p, local = TRUE)
      }
    }
  }
  cuplyr_load_one(res, res$path, local = FALSE)
}

# Call a routine of a library whose symbols are not committed yet, taking no
# arguments. Through do.call(): R CMD check evaluates the target of every literal
# .Call() in the namespace, and this one is a local value.
cuplyr_call_routine <- function(routine) {
  do.call(.Call, list(routine))
}

# Compare a loaded library with this package: the routines, then the versions
# it reports (R, the CUDA driver, and for the managed runtime libcudf).
# Signals a sticky error when the library can't be used.
cuplyr_check_loaded <- function(dll, res, path) {
  managed <- identical(res$source, "managed")
  advice <- if (managed) {
    " Run cuplyr_runtime_audit() to see which files differ, then cuplyr_install(reinstall = TRUE)."
  } else if (identical(res$source, "source")) {
    paste0(" The file is ", path, " (from a source build). Rebuild it with ",
           "cuplyr_install(source = TRUE, reinstall = TRUE).")
  } else {
    paste0(" The file is ", path, " (from ", res$source, ").",
           if (identical(res$source, "CUPLYR_BINDING")) cuplyr_binding_env_fix)
  }
  differences <- tryCatch({
    routines <- getDLLRegisteredRoutines(dll)$.Call
    cuplyr_binding_differences(routines, cuplyr_read_manifest())
  }, error = function(e) paste0("it could not be checked against the package's manifest: ", conditionMessage(e)))
  if (length(differences) > 0L) {
    cuplyr_backend_fail("cuplyr_error_backend_corrupt", paste0(
      path, " does not match this version of cuplyr (", paste(differences, collapse = "; "), ").",
      advice, cuplyr_restart_note
    ), sticky = TRUE)
  }

  versions <- tryCatch(cuplyr_call_routine(routines[["_cuplyr_cuplyr_build_versions"]]),
                       error = function(e) NULL)
  ver <- function(name) {
    if (is.null(versions) || !name %in% names(versions)) NA_character_ else unname(versions[[name]])
  }
  built_r <- cuplyr_major_minor(ver("r"))
  if (!is.na(built_r) && !identical(built_r, cuplyr_r_minor())) {
    cuplyr_backend_fail("cuplyr_error_backend_r_version", paste0(
      "the GPU binding ", path, " (from ", res$source, ") was built for R ", built_r,
      " and this session runs R ", cuplyr_r_minor(), ". ",
      if (managed) "Run cuplyr_runtime_audit(), then cuplyr_install(reinstall = TRUE). "
      else "Rebuild it for this R, or point CUPLYR_BINDING at a build for it. ",
      "A failed load is not retried: restart R after fixing this."
    ), sticky = TRUE)
  }

  # built from other sources than this package's (a stale development build, a
  # CUPLYR_BINDING from another checkout); NA (a binding from before it was recorded, or a
  # fake) is accepted
  built_from <- ver("source_sha256")
  want_hash <- cuplyr_source_hash()
  if (!is.na(built_from) && !is.na(want_hash) && !identical(built_from, want_hash)) {
    cuplyr_backend_fail("cuplyr_error_backend_corrupt", paste0(
      "the GPU binding ", path, " (from ", res$source, ") was built from other binding sources ",
      "(hash ", substr(built_from, 1L, 12L), ") than this version of cuplyr's (hash ",
      substr(want_hash, 1L, 12L), "): rebuild it from this version's sources.", advice,
      cuplyr_restart_note
    ), sticky = TRUE)
  }

  # the pin first: a refusal for the driver below then means the routines, the R
  # version and libcudf were all checked
  if (managed) {
    built_cudf <- cuplyr_major_minor(ver("libcudf"))
    pinned <- cuplyr_major_minor(res$lock$rapids)
    if (!is.na(built_cudf) && !is.na(pinned) && !identical(built_cudf, pinned)) {
      cuplyr_backend_fail("cuplyr_error_backend_corrupt", paste0(
        "the installed GPU binding was built for libcudf ", built_cudf, " but this version of ",
        "cuplyr pins RAPIDS ", pinned, " (", path, ").", advice, cuplyr_restart_note
      ), sticky = TRUE)
    }
  }

  driver <- tryCatch(as.integer(cuplyr_call_routine(routines[["_cuplyr_gpu_driver_version"]])),
                     error = function(e) NA_integer_)
  runtime <- cuplyr_major_minor(ver("cuda_runtime"))
  needs <- if (is.na(runtime)) NA_integer_ else as.integer(sub("\\..*", "", runtime))
  # The lock's minimum driver is for the lock's CUDA: named for another binding
  # only when it was built for the same CUDA major. Read only to say it (a
  # successful load reads no lock here).
  min_driver <- function() {
    if (managed) {
      return(res$lock$min_driver)
    }
    lock_cuda <- cuplyr_lock_field("cuda")
    same <- !is.na(lock_cuda) && identical(sub("\\..*", "", lock_cuda), as.character(needs))
    if (same) cuplyr_lock_field("min_driver") else NA_character_
  }
  if (!is.na(driver) && !is.na(needs)) {
    if (driver == 0L) {
      # The CUDA runtime (libcudart.so.13) opens libcuda.so.1 on first use,
      # so the binding loads without a driver and the version comes back 0. The
      # library may be absent, a stub, or a driver the kernel module doesn't serve.
      found <- cuplyr_nvidia_driver_version()
      stub <- cuplyr_stub_libcuda_dir()
      need_driver <- cuplyr_driver_need(min_driver(), runtime)
      cuplyr_backend_fail("cuplyr_error_backend_no_driver", paste0(
        if (is.na(found)) {
          paste0("cuplyr found no working NVIDIA driver. ",
                 if (!is.na(stub)) {
                   paste0("A stub libcuda.so.1 in ", stub, " is on LD_LIBRARY_PATH and may hide it: ",
                          "remove that directory from LD_LIBRARY_PATH. ")
                 },
                 "Install the NVIDIA driver", need_driver, " on this machine",
                 if (!is.na(stub)) " if it has none")
        } else {
          paste0("an NVIDIA driver (", found, ") is installed, but cuplyr cannot use it: the CUDA ",
                 "runtime got no CUDA version from libcuda.so.1. ",
                 if (!is.na(stub)) {
                   paste0("The stub libcuda.so.1 in ", stub, " is on LD_LIBRARY_PATH and hides the real ",
                          "one: remove that directory from LD_LIBRARY_PATH. ")
                 } else {
                   paste0("A stub libcuda.so.1 (from a CUDA toolkit's stubs directory, common in ",
                          "containers) earlier on LD_LIBRARY_PATH can cause this: remove that directory ",
                          "from LD_LIBRARY_PATH. ")
                 },
                 "Otherwise check that the NVIDIA kernel module is loaded and that nvidia-smi works. ",
                 "Install the NVIDIA driver", need_driver, " again if nvidia-smi fails")
        },
        "; a container needs the GPU passed in (--gpus all).", cuplyr_restart_note
      ), sticky = TRUE)
    }
    if (driver %/% 1000L < needs) {
      need_driver <- min_driver()
      cuplyr_backend_fail("cuplyr_error_backend_old_driver", paste0(
        "the NVIDIA driver is too old for cuplyr's GPU runtime: it supports CUDA ",
        driver %/% 1000L, ".", (driver %% 1000L) %/% 10L, " and the runtime needs CUDA ", needs,
        if (!is.na(need_driver)) paste0(" (driver ", need_driver, " or newer)"),
        ". Update the NVIDIA driver.", cuplyr_restart_note
      ), sticky = TRUE)
    }
  }

  # the device itself: below the floor of the binding's CUDA (CUDA 13 has no kernels
  # below Turing, and RAPIDS needs Volta or newer)
  if (!gpu_disabled()) {
    cc <- cuplyr_device_compute_capability(routines)
    min_cc <- cuplyr_min_compute_capability(needs)
    if (!is.na(cc) && utils::compareVersion(cc, min_cc) < 0L) {
      cuplyr_backend_fail("cuplyr_error_backend_unsupported_gpu", paste0(
        "this GPU has compute capability ", cc, ", and cuplyr's GPU binding needs ", min_cc,
        " or newer (",
        if (identical(min_cc, "7.5")) {
          paste0("Turing, such as an RTX 20 series or a T4: CUDA 13 dropped Volta",
                 if (identical(res$source, "managed")) {
                   "). The prebuilt GPU runtime that cuplyr_install() downloads uses CUDA 13"
                 } else ")")
        } else {
          "Volta, such as a V100: RAPIDS needs Volta or newer)"
        },
        ". Use a newer GPU.", cuplyr_restart_note
      ), sticky = TRUE)
    }
  }

  routines
}

# The source of the DLL at `path` among the ones this session would choose.
cuplyr_source_of <- function(path, res) {
  same <- function(x) !is.na(x) && nzchar(x) &&
    identical(normalizePath(x, mustWork = FALSE), normalizePath(path, mustWork = FALSE))
  if (same(res$path)) {
    return(res$source)
  }
  if (same(Sys.getenv("CUPLYR_BINDING", ""))) "CUPLYR_BINDING"
  else if (same(cuplyr_package_binding_path())) "package"
  else NA_character_
}

# Load and check the binding and fill .cuplyr_native. An error (see the top of
# this file) when there is no usable binding.
cuplyr_backend_load <- function() {
  plan <- cuplyr_backend_plan()
  res <- plan$res
  dll <- plan$dll
  # a problem of a plan with no DLL is the plan's (nothing was loaded: not kept); with
  # one it is a refusal recorded by an earlier namespace, kept again
  if (!is.null(plan$problem)) {
    cuplyr_backend_fail(plan$problem$class, plan$problem$message, sticky = !is.null(dll))
  }
  if (is.null(dll)) {
    # the managed runtime and a source build are 650 MB or more of libraries: a first load
    # takes a moment, and an interactive user sees why
    if (res$source %in% c("managed", "source") && rlang::is_interactive()) {
      packageStartupMessage("Loading cuplyr's GPU runtime from ",
                            if (identical(res$source, "managed")) res$runtime else dirname(dirname(res$path)),
                            " ...")
    }
    dll <- cuplyr_load_files(plan)
    loaded_path <- res$path
    # before anything calls into the binding: a libcudart the load itself pulled
    # in from elsewhere would already serve it
    conflict <- cuplyr_cudart_conflict(res, after_load = TRUE)
    if (!is.null(conflict)) {
      msg <- paste0(conflict, cuplyr_restart_note)
      cuplyr_record_refusal(loaded_path, "cuplyr_error_backend_cudart_conflict", msg)
      cuplyr_backend_fail("cuplyr_error_backend_cudart_conflict", msg, sticky = TRUE)
    }
  } else {
    loaded_path <- unclass(dll)[["path"]]
  }
  # what the file in use is: the source this session would choose when it is that
  # file, else the one it names (a DLL loaded before this namespace was)
  source <- cuplyr_source_of(loaded_path, res)
  res$source <- if (is.na(source)) "an earlier load in this session" else source
  routines <- cuplyr_check_loaded(dll, res, loaded_path)

  if (!is.na(res$path) &&
      !identical(normalizePath(loaded_path, mustWork = FALSE), normalizePath(res$path, mustWork = FALSE))) {
    packageStartupMessage("cuplyr: this session already has a binding loaded from ", loaded_path,
                          " and keeps using it instead of ", res$path, " (restart R to switch)")
  }
  # What the wrappers read from here on: the cheapest thing `.Call()` takes. The
  # active bindings .onLoad made are removed first.
  for (name in names(routines)) {
    if (exists(name, envir = .cuplyr_native, inherits = FALSE)) {
      rm(list = name, envir = .cuplyr_native)
    }
    assign(name, routines[[name]], envir = .cuplyr_native)
  }
  .cuplyr_binding$path <- loaded_path
  .cuplyr_binding$source <- source
  .cuplyr_binding$error <- NULL
  .cuplyr_binding$failure <- NULL
  # `loaded` is set last: an interrupt or an error in the set-up leaves it FALSE with
  # the symbols above already plain, so only an explicit cuplyr_require_backend()
  # (.onAttach, the reports) does the set-up again, never a wrapper. Memory stays safe
  # meanwhile: without the set-up libcudf allocates from RMM's default resource, and a
  # buffer is freed through the resource it came from.
  cuplyr_backend_setup()
  .cuplyr_binding$loaded <- TRUE
  invisible(TRUE)
}

# The first GPU need: load the binding unless it is loaded. Cheap when it is.
cuplyr_require_backend <- function() {
  if (isTRUE(.cuplyr_binding$loaded)) {
    return(invisible(TRUE))
  }
  if (!is.null(.cuplyr_binding$failure)) {
    stop(.cuplyr_binding$failure)
  }
  cuplyr_backend_load()
}

# Ask the device whether a GPU is usable (the option is informational: state, not a
# setting) and install the memory resource before anything allocates; neither under
# CUPLYR_DISABLE_GPU. Runs inside the first native call, after the routines are in
# place.
cuplyr_backend_setup <- function() {
  gpu_ok <- !gpu_disabled() && tryCatch(gpu_is_available(), error = function(e) FALSE)
  options(cuplyr.gpu_available = gpu_ok)
  if (gpu_ok) {
    tryCatch(
      memory_resource_install(),
      error = function(e) warning("cuplyr could not set up its GPU memory resource: ",
                                  conditionMessage(e), call. = FALSE)
    )
  }
  # The sorted fast paths' row thresholds, for tests: once per session, nothing
  # called when the option is unset.
  rows <- cuplyr_opt("sorted_min_rows")
  if (!is.na(rows)) {
    gpu_sorted_min_rows(as.integer(rows))
  }
  invisible()
}

# Whether `sym` can be called without loading anything: its `.cuplyr_native`
# entry is the plain routine (a load put it there), not the getter that loads.
cuplyr_routine_ready <- function(sym) {
  exists(sym, envir = .cuplyr_native, inherits = FALSE) && !bindingIsActive(sym, .cuplyr_native)
}

# The getter of one `.cuplyr_native` entry before the binding is loaded.
cuplyr_native_getter <- function(sym) {
  force(sym)
  function() {
    cuplyr_require_backend()
    if (bindingIsActive(sym, .cuplyr_native)) {
      cuplyr_backend_fail("cuplyr_error_backend_corrupt", paste0(
        "cuplyr's GPU binding does not provide the routine ", sym, "."
      ), sticky = TRUE)
    }
    get(sym, envir = .cuplyr_native, inherits = FALSE)
  }
}

# Give every routine the wrappers read an entry that loads the binding when it
# is first read. Loads nothing itself; entries already there (plain, after a
# load) stay.
cuplyr_native_placeholders <- function() {
  syms <- tryCatch(cuplyr_read_manifest()$symbol, error = function(e) cuplyr_native_wrapper_symbols())
  for (sym in syms) {
    if (!exists(sym, envir = .cuplyr_native, inherits = FALSE)) {
      makeActiveBinding(sym, cuplyr_native_getter(sym), .cuplyr_native)
    }
  }
  invisible()
}

# The one state the reports read: list(loaded, source, path, problem, class).
# Loaded: the binding in use (problem NA). Else why there is none: the failure
# kept for the session, or what the next load would find before it loads
# anything (cuplyr_backend_plan(): nothing installed, another libcudf, an
# unreadable runtime library), NA when nothing stands in the way. What only a
# load can show (no driver, an old driver, a file that isn't a library) is known
# once a load failed. `load = TRUE` first tries to load when nothing was tried
# and nothing is loaded (the reports that must say what a GPU call would).
cuplyr_backend_state <- function(load = FALSE) {
  if (load && !isTRUE(.cuplyr_binding$loaded) && is.null(.cuplyr_binding$failure)) {
    tryCatch(cuplyr_require_backend(), error = function(e) NULL)
  }
  if (isTRUE(.cuplyr_binding$loaded)) {
    return(list(loaded = TRUE, source = .cuplyr_binding$source %||% NA_character_,
                path = .cuplyr_binding$path %||% NA_character_,
                problem = NA_character_, class = NA_character_))
  }
  plan <- tryCatch(cuplyr_backend_plan(), error = function(e) {
    list(problem = list(class = NA_character_, message = conditionMessage(e)))
  })
  failure <- .cuplyr_binding$failure
  problem <- if (is.null(failure)) {
    plan$problem
  } else {
    list(class = class(failure)[[1L]], message = conditionMessage(failure))
  }
  list(loaded = FALSE, source = plan$res$source %||% NA_character_, path = plan$res$path %||% NA_character_,
       problem = problem$message %||% NA_character_, class = problem$class %||% NA_character_)
}

# The libcudf version the lock pins, when `path` is the libcudf in the managed
# runtime's lib/ (which ships no headers to read it from); else NA.
cuplyr_managed_libcudf_version <- function(path) {
  if (length(path) != 1L || is.na(path)) {
    return(NA_character_)
  }
  lock <- cuplyr_runtime_lock(quiet = TRUE)
  if (is.na(lock$runtime_id)) {
    return(NA_character_)
  }
  # the file the loader preloads from the runtime (resolved, as the maps file
  # lists it), not just any file in that directory
  ours <- cuplyr_libcudf_in(file.path(cuplyr_runtime_dir(cuplyr_cache_dir(), lock), "lib"))
  if (is.null(ours) || !identical(normalizePath(path, mustWork = FALSE), ours)) {
    return(NA_character_)
  }
  # the lock names the row "libcudf" (package libcudf-cu13)
  rows <- lock$runtime_rows
  hit <- rows$component == "libcudf" | grepl("^libcudf([-_]|$)", rows$package)
  row <- rows[hit, , drop = FALSE]
  if (nrow(row) == 0L) NA_character_ else cuplyr_format_rapids(row$version[[1L]])
}
