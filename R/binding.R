# The binding: cuplyr's C++ (inst/binding/src/) is not part of this package. It
# is built separately as cuplyr.so and loaded here with dyn.load(); the wrappers
# in R/native.R call it through the NativeSymbolInfo objects cached in
# `.cuplyr_native` (`.Call(.cuplyr_native$`_cuplyr_x`, ...)`, the same cost as a
# registered symbol). Which file is loaded:
#
#   1. $CUPLYR_BINDING, when set: exactly that path. A missing file is an error
#      naming the path, with no fallback to the next choice.
#   2. binding/cuplyr.so in the package directory: a binding shipped with the
#      install, and, under pkgload::load_all(), the development build in
#      inst/binding/.
#   3. none: the package still loads, has_gpu() is FALSE, and every native
#      wrapper stops with a message that says why there is no binding.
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

# NativeSymbolInfo objects by symbol name. Filled by cuplyr_binding_load() when
# the binding is accepted; otherwise each entry is an active binding whose
# getter stops with the reason.
.cuplyr_native <- new.env(parent = emptyenv())

# What the last cuplyr_binding_load() found: `path` of the DLL in use (NULL when
# none) and `error`, the reason there is no binding (NULL when there is one).
.cuplyr_binding <- new.env(parent = emptyenv())

# The binding's path and where it was named, or NULL when there is none.
cuplyr_binding_path <- function() {
  from_env <- Sys.getenv("CUPLYR_BINDING", "")
  if (nzchar(from_env)) {
    return(list(path = from_env, from = "CUPLYR_BINDING"))
  }
  shipped <- system.file("binding", "cuplyr.so", package = "cuplyr")
  if (nzchar(shipped)) {
    return(list(path = shipped, from = "the package's binding/ directory"))
  }
  NULL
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

# The routine symbols the wrappers in R/native.R read from .cuplyr_native, found
# in their code. Used only to give every one an entry that explains the missing
# binding.
cuplyr_native_wrapper_symbols <- function() {
  ns <- topenv(environment())
  syms <- unlist(lapply(as.list(ns, all.names = TRUE), function(f) {
    if (is.function(f) && !is.primitive(f)) all.names(body(f)) else character()
  }), use.names = FALSE)
  unique(grep("^_cuplyr_", syms, value = TRUE))
}

# Make every wrapper stop with `reason` (the binding is unavailable).
cuplyr_binding_refuse <- function(reason) {
  .cuplyr_binding$path <- NULL
  .cuplyr_binding$error <- reason
  msg <- paste0("cuplyr's GPU binding is not available: ", reason)
  stopper <- function() {
    rlang::abort(msg, class = "cuplyr_binding_error", call = NULL)
  }
  for (sym in cuplyr_native_wrapper_symbols()) {
    if (exists(sym, envir = .cuplyr_native, inherits = FALSE)) {
      rm(list = sym, envir = .cuplyr_native)
    }
    makeActiveBinding(sym, stopper, .cuplyr_native)
  }
  invisible(FALSE)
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

# Find, load and check the binding, and fill .cuplyr_native. Never an error: when
# there is no usable binding every wrapper says why instead. Returns whether a
# binding is in use.
cuplyr_binding_load <- function() {
  spec <- cuplyr_binding_path()
  if (is.null(spec)) {
    return(cuplyr_binding_refuse(paste0(
      "no binding was found. Set CUPLYR_BINDING to the path of cuplyr.so, ",
      "or install a build of cuplyr that ships binding/cuplyr.so."
    )))
  }
  path <- spec$path

  dll <- cuplyr_loaded_dll(path)
  loaded_path <- if (is.null(dll)) NULL else unclass(dll)[["path"]]
  if (is.null(dll)) {
    if (!file.exists(path)) {
      return(cuplyr_binding_refuse(paste0(
        "the file ", path, " (from ", spec$from, ") does not exist"
      )))
    }
    # The library's init routine is R_init_cuplyr, which R looks for by the file
    # name: under any other name it loads with no routines registered.
    if (!identical(basename(path), "cuplyr.so")) {
      return(cuplyr_binding_refuse(paste0(
        "the file ", path, " (from ", spec$from, ") is not named cuplyr.so, ",
        "which the library's init routine (R_init_cuplyr) needs"
      )))
    }
    dll <- tryCatch(
      dyn.load(path, local = FALSE, now = TRUE),
      error = function(e) e
    )
    if (inherits(dll, "error")) {
      return(cuplyr_binding_refuse(paste0(
        "loading ", path, " (from ", spec$from, ") failed: ", conditionMessage(dll)
      )))
    }
    loaded_path <- path
  }

  # A library is accepted only if its routines are the ones this package's
  # wrappers expect; one that isn't is refused and left loaded.
  differences <- tryCatch({
    manifest <- cuplyr_read_manifest()
    routines <- getDLLRegisteredRoutines(dll)$.Call
    cuplyr_binding_differences(routines, manifest)
  }, error = function(e) paste0("it could not be checked against the package's manifest: ", conditionMessage(e)))
  if (length(differences) > 0L) {
    return(cuplyr_binding_refuse(paste0(
      loaded_path, " does not match this version of cuplyr (",
      paste(differences, collapse = "; "), ")"
    )))
  }

  if (!identical(normalizePath(loaded_path, mustWork = FALSE), normalizePath(path, mustWork = FALSE))) {
    packageStartupMessage("cuplyr: this session already has a binding loaded from ", loaded_path,
                          " and keeps using it instead of ", path, " (restart R to switch)")
  }
  # After a refusal the entries are active bindings (their stopper takes no
  # argument), so remove them before assigning the routines.
  for (name in names(routines)) {
    if (exists(name, envir = .cuplyr_native, inherits = FALSE)) {
      rm(list = name, envir = .cuplyr_native)
    }
    assign(name, routines[[name]], envir = .cuplyr_native)
  }
  .cuplyr_binding$path <- loaded_path
  .cuplyr_binding$error <- NULL
  invisible(TRUE)
}
