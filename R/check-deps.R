#' Check cuplyr dependencies
#'
#' Performs a pre-flight check of all dependencies required to install and
#' run cuplyr. Reports status of NVIDIA driver, CUDA toolkit, libcudf,
#' R version, and required R packages.
#'
#' @param format Output format: `"text"` for human-readable console output,
#'   `"json"` for machine-readable JSON string.
#' @param verbose If `TRUE`, print additional details about each check.
#' @param source If `TRUE`, also check what building the binding from source
#'   (`cuplyr_install(source = TRUE)`) needs: the CUDA toolkit, and a libcudf
#'   with headers to build against. Without it, the toolkit is checked only
#'   when no binding is loaded and the binding cuplyr would use is a source
#'   build (a loaded binding needs none), and libcudf is reported whenever a
#'   binding is loaded and searched for in the same case.
#'
#' @return Invisibly returns a list with:
#' \describe{
#'   \item{ok}{Logical: `TRUE` if all required checks pass}
#'   \item{checks}{Named list of individual check results, each with
#'     `ok`, `value`, and `message` fields}
#' }
#'
#' @details
#' The following checks are performed:
#' \enumerate{
#'   \item **NVIDIA Driver**: Verifies `nvidia-smi` is available and reports
#'     the driver version, read with `nvidia-smi --query-gpu=driver_version`
#'     and, failing that, from the `Driver Version:` or `KMD Version:` header
#'   \item **CUDA Toolkit**: Looks for `nvcc` in `CUDA_HOME`, `CONDA_PREFIX`,
#'     the environment of the libcudf that cuplyr has loaded, the pixi
#'     environment (`PIXI_PROJECT_ROOT`, or `.pixi` in the working
#'     directory), the system CUDA directories and `PATH`, in that order.
#'     Validates CUDA >= 12.2 and reports the CUDA version. A toolkit only
#'     builds the binding from source, so this is not evaluated (`ok` is `NA`)
#'     when any binding is loaded, nor when none is and no source build is in
#'     use, unless `source = TRUE`. When it is evaluated and `CONDA_PREFIX`
#'     names a directory (the prefix a source build uses by default), the
#'     check is the one `cuplyr_install(source = TRUE)` makes before building:
#'     the toolkit the build's `configure` picks (`CUDA_HOME` when it is set
#'     to a directory; when `CUDA_HOME` is not set, the prefix's own if it has
#'     both `bin/nvcc` and `cuda.h`; else a system toolkit) must have both, and
#'     the message says how to fix it. With `source = TRUE`, no usable
#'     `CONDA_PREFIX` and `CUDA_HOME` set, the toolkit judged is the one
#'     `configure` picks then (`CUDA_HOME` when it is a directory, else the
#'     first system directory with `include/cuda.h`).
#'   \item **libcudf**: Reports the libcudf that cuplyr has loaded, if any
#'     (for the managed runtime, which ships no headers, with the version its
#'     lock pins).
#'     Otherwise looks for cudf headers and `libcudf.so` under `CUDF_HOME`,
#'     `CONDA_PREFIX`, the pixi environment (`PIXI_PROJECT_ROOT`, or `.pixi`
#'     in the working directory) and standard paths. A `CUDF_HOME` or
#'     `CONDA_PREFIX` that points to a missing directory is named in the
#'     message but does not fail the check by itself. The check reports the
#'     libcudf version it finds (from `cudf/version_config.hpp`) and fails for
#'     a libcudf older than 26.02; a version it can't read is not a failure.
#'     A loaded libcudf is always reported (every binding needs one at run
#'     time); the search for one with headers is, like the toolkit, for a
#'     source build, and not evaluated when no binding is loaded and no source
#'     build is in use, unless `source = TRUE`. With `source = TRUE` a loaded
#'     libcudf without headers (such as the managed runtime's) is not what is
#'     reported: a prefix with headers to build against is searched for. When
#'     `CONDA_PREFIX` names a directory, `source = TRUE` (and the check when
#'     the binding to load is an unloaded source build, see above) judges that
#'     prefix as `cuplyr_install(source = TRUE)` would (it builds with
#'     `CUDF_HOME` set to the prefix, so a `CUDF_HOME` elsewhere is not used):
#'     it needs the headers, a `libcudf.so` in `lib64/` or `lib/`, and libcudf
#'     26.02 or newer. A libcudf installed with pip fails the check, and so
#'     does a prefix whose path has a character the build cannot write into
#'     its `Makevars` (a space, for one: only letters, digits and `. _ / + - @
#'     ~` are accepted), as the build refuses both.
#'   \item **R Version**: Checks R >= 4.3.0
#'   \item **R Packages**: Verifies required R packages are installed
#'   \item **GPU Binding**: Loads the GPU binding if nothing has yet (before
#'     the other checks, so they see the libcudf it loaded) and reports where
#'     it comes from (see [cuplyr_backend_info()]) and its file, or why there
#'     is none and what to do
#'   \item **GPU Access**: Tests if a GPU device is accessible (if cuplyr
#'     is already installed); not evaluated when no GPU binding is loaded
#' }
#'
#' @seealso [verify_installation()] for post-install verification,
#'   [diagnostics()] for full system diagnostics
#'
#' @importFrom cli col_green col_red col_yellow symbol
#' @export
#' @examples
#' # Human-readable output
#' check_deps()
#'
#' # Machine-readable JSON
#' check_deps(format = "json")
#'
#' # Programmatic use
#' result <- check_deps()
#' if (!result$ok) {
#'   message("Some checks failed. See result$checks for details.")
#' }
check_deps <- function(format = c("text", "json"), verbose = FALSE, source = FALSE) {
  format <- match.arg(format)
  if (!(is.logical(source) && length(source) == 1L && !is.na(source))) {
    cli::cli_abort("{.arg source} must be {.code TRUE} or {.code FALSE}.")
  }

  # The GPU binding first (it loads the backend when nothing has): the toolkit
  # and libcudf checks report the libcudf cuplyr loaded and whether the binding
  # is the managed runtime's. Printed in the order below.
  binding <- check_gpu_binding()

  checks <- list()

  # 1. NVIDIA Driver
  checks$driver <- check_nvidia_driver()

  # The toolkit and libcudf search matter to a source build only: evaluated when
  # asked for, or when the binding this session would use is a source build and
  # none loaded. Read once, after the binding check loaded what it could.
  state <- cuplyr_backend_state()
  loaded <- isTRUE(state$loaded)
  build_checks <- source || (!loaded && identical(state$source, "source"))
  not_checked <- function(name, why) list(
    ok = NA, name = name, value = NA_character_,
    message = paste0("not checked: ", why, "; check_deps(source = TRUE) checks it")
  )

  # 2. CUDA Toolkit (a build asked for checks it even for the managed runtime)
  checks$cuda <- if (build_checks) {
    check_build_toolkit()
  } else if (loaded) {
    list(ok = NA, name = "CUDA Toolkit", value = NA_character_,
         message = paste0("not needed: a GPU binding is loaded; a CUDA toolkit is only needed ",
                          "to build the binding from source"))
  } else {
    not_checked("CUDA Toolkit", paste0("only a build from source (cuplyr_install(source = TRUE)) ",
                                       "needs a CUDA toolkit"))
  }

  # 3. libcudf (a loaded binding's libcudf is reported as it always was; a build
  # asked for needs headers, which the managed runtime's lacks, so it may search)
  checks$cudf <- if (build_checks || loaded) {
    check_libcudf(build = build_checks)
  } else {
    not_checked("libcudf", paste0("no GPU binding is loaded to say which libcudf it uses, and only a ",
                                  "build from source (cuplyr_install(source = TRUE)) needs the search ",
                                  "for a libcudf with headers"))
  }

  # 4. R version
  checks$r_version <- check_r_version()

  # 5. Required R packages
  checks$r_packages <- check_r_packages()

  # 6. The GPU binding
  checks$binding <- binding

  # 7. GPU access (only if cuplyr is loaded)
  checks$gpu <- if (loaded) {
    check_gpu_access()
  } else {
    list(ok = NA, name = "GPU Access", value = NA_character_,
         message = "not checked: no GPU binding is loaded")
  }

  # Treat NA checks as "not evaluated" (non-fatal), but fail on explicit FALSE.
  all_ok <- !any(vapply(checks, function(c) identical(c$ok, FALSE), logical(1)))

  result <- list(ok = all_ok, checks = checks)

  if (format == "json") {
    cat(deps_to_json(result), "\n")
  } else {
    print_deps_text(result, verbose = verbose)
  }

  invisible(result)
}


# --- Individual check functions ---

# The one place that shells out to nvidia-smi (tests mock it). NULL when the
# command is missing, errors, times out or exits non-zero.
run_nvidia_smi <- function(args = character()) {
  out <- tryCatch(
    suppressWarnings(system2("nvidia-smi", args, stdout = TRUE, stderr = TRUE,
                             timeout = 30)),
    error = function(e) NULL
  )
  if (is.null(out) || !is.null(attr(out, "status"))) {
    return(NULL)
  }
  out
}

# First driver version in nvidia-smi output: a bare version line (from
# --query-gpu csv output), `Driver Version: X` (old header) or
# `KMD Version: X` (new header). NA_character_ when none.
parse_nvidia_smi_driver_version <- function(lines) {
  version <- "[0-9]+(\\.[0-9]+)+"
  bare <- paste0("^\\s*(", version, ")\\s*$")
  labelled <- paste0("(Driver|KMD) Version:\\s*(", version, ")")

  for (line in lines) {
    if (is.na(line)) next
    if (grepl(bare, line)) {
      return(trimws(line))
    }
    m <- regmatches(line, regexpr(labelled, line))
    if (length(m) > 0) {
      return(sub("^.*Version:\\s*", "", m))
    }
  }
  NA_character_
}

check_nvidia_driver <- function() {
  # The query interface is stable across versions; the header format is not.
  queried <- run_nvidia_smi(c("--query-gpu=driver_version", "--format=csv,noheader"))
  version <- if (is.null(queried)) NA_character_ else parse_nvidia_smi_driver_version(queried)

  header <- NULL
  if (is.na(version)) {
    header <- run_nvidia_smi()
    if (!is.null(header)) {
      version <- parse_nvidia_smi_driver_version(header)
    }
  }

  if (is.null(queried) && is.null(header)) {
    return(list(
      ok = FALSE,
      name = "NVIDIA Driver",
      value = NA_character_,
      message = "nvidia-smi not found or failed. Install NVIDIA driver."
    ))
  }

  list(
    ok = TRUE,
    name = "NVIDIA Driver",
    value = version,
    message = if (is.na(version)) "nvidia-smi found (version unknown)" else paste0("Driver version ", version)
  )
}

parse_cuda_release_version <- function(version_out) {
  release_line <- grep("release", version_out, value = TRUE)
  if (length(release_line) == 0) {
    return(NA_character_)
  }

  m <- regmatches(release_line, regexpr("[0-9]+\\.[0-9]+", release_line))
  if (length(m) == 0) {
    return(NA_character_)
  }

  m[1]
}

is_cuda_version_supported <- function(version, required = "12.2") {
  if (is.na(version) || !nzchar(version)) {
    return(FALSE)
  }
  utils::compareVersion(version, required) >= 0
}

check_cuda_toolkit <- function() {
  # The managed runtime brings its CUDA libraries: a toolkit only builds the
  # binding from source. (check_deps(source = TRUE) searches anyway.)
  if (identical(cuplyr_backend_state()$source, "managed")) {
    return(list(
      ok = NA,
      name = "CUDA Toolkit",
      value = NA_character_,
      message = paste0("not needed: the managed GPU runtime (cuplyr_install()) brings its own ",
                       "CUDA libraries; a toolkit is only needed to build the binding from source")
    ))
  }
  find_cuda_toolkit()
}

# The toolkit check of check_deps(source = TRUE). With CONDA_PREFIX set (the
# build's prefix when none is given) it is the toolkit the build's configure
# would use for that prefix, judged as the source preflight judges it
# (cuplyr_source_toolkit()). With no usable CONDA_PREFIX and a CUDA_HOME, the
# toolkit configure picks does not depend on the prefix (CUDA_HOME, else a
# system directory), so that is judged the same way, without a prefix. With
# neither, the toolkit depends on the `prefix =` the user will pass: the search
# for nvcc.
check_build_toolkit <- function() {
  prefix <- Sys.getenv("CONDA_PREFIX", "")
  if (!nzchar(prefix) || !dir.exists(prefix)) {
    if (!nzchar(Sys.getenv("CUDA_HOME", ""))) {
      return(find_cuda_toolkit())
    }
    prefix <- NULL
  } else {
    prefix <- path.expand(prefix)
  }
  toolkit <- cuplyr_source_toolkit(prefix)
  if (!is.null(toolkit$problem)) {
    problem <- paste0(toupper(substr(toolkit$problem, 1L, 1L)), substring(toolkit$problem, 2L))
    return(list(
      ok = FALSE,
      name = "CUDA Toolkit",
      value = NA_character_,
      message = paste(problem, toolkit$fix)
    ))
  }
  cuda_toolkit_result(toolkit$nvcc)
}

# The search for a CUDA toolkit that builds the binding, whatever binding is loaded.
find_cuda_toolkit <- function() {
  # An explicit CUDA_HOME, the active conda/pixi environment, the environment
  # whose libcudf cuplyr has loaded (a pixi install used outside `pixi run`),
  # the guessed pixi environments, the system toolkit paths, then PATH.
  lib <- loaded_libcudf_path()
  homes <- c(
    Sys.getenv("CUDA_HOME", ""),
    Sys.getenv("CONDA_PREFIX", ""),
    if (!is.na(lib)) dirname(dirname(lib)),
    pixi_env_prefixes(),
    "/usr/local/cuda", "/opt/cuda", "/usr/lib/cuda"
  )
  candidates <- file.path(homes[nzchar(homes)], "bin", "nvcc")
  nvcc <- c(candidates[file.exists(candidates)], unname(Sys.which("nvcc")))[1]

  if (!nzchar(nvcc) || !file.exists(nvcc)) {
    return(list(
      ok = FALSE,
      name = "CUDA Toolkit",
      value = NA_character_,
      message = "nvcc not found. Install CUDA toolkit or set CUDA_HOME."
    ))
  }
  cuda_toolkit_result(nvcc)
}

# The toolkit check's result for the compiler `nvcc`: its CUDA version, which
# must be at least `required`.
cuda_toolkit_result <- function(nvcc, required = "12.2") {
  version_out <- tryCatch(
    system2(nvcc, "--version", stdout = TRUE, stderr = TRUE),
    error = function(e) NULL
  )

  version <- if (!is.null(version_out)) parse_cuda_release_version(version_out) else NA_character_

  if (is.na(version)) {
    return(list(
      ok = FALSE,
      name = "CUDA Toolkit",
      value = NA_character_,
      message = paste0("Could not parse CUDA version from nvcc output (need >= ", required, ").")
    ))
  }

  ok <- is_cuda_version_supported(version, required = required)

  list(
    ok = ok,
    name = "CUDA Toolkit",
    value = version,
    message = if (ok) {
      paste0("CUDA ", version, " at ", dirname(dirname(nvcc)))
    } else {
      paste0("CUDA ", version, " at ", dirname(dirname(nvcc)),
             " (need >= ", required, ")")
    }
  )
}

# The libcudf shared library mapped into this R process (cuplyr.so links it,
# so once the package DLL is loaded this is the library cuplyr really uses).
# NA_character_ when none is mapped or the maps file can't be read.
loaded_libcudf_path <- function(maps_file = "/proc/self/maps") {
  lines <- tryCatch(
    suppressWarnings(readLines(maps_file, warn = FALSE)),
    error = function(e) character()
  )
  # address perms offset dev inode  pathname (the path may contain spaces)
  # useBytes: a path with a non-UTF-8 byte must not raise a warning.
  has_path <- grepl("^\\S+\\s+\\S+\\s+\\S+\\s+\\S+\\s+\\S+\\s+/", lines, useBytes = TRUE)
  paths <- sub("^\\S+\\s+\\S+\\s+\\S+\\s+\\S+\\s+\\S+\\s+", "",
               lines[has_path], useBytes = TRUE)
  hits <- paths[grepl("/libcudf\\.so(\\.[0-9]+)*$", paths, useBytes = TRUE)]
  if (length(hits) == 0) NA_character_ else hits[1]
}

# The pixi environment prefixes a pixi install may live in: the one named by
# PIXI_PROJECT_ROOT / PIXI_ENVIRONMENT_NAME, and `.pixi/envs/default` under the
# working directory (plain R outside `pixi run` sets neither variable).
pixi_env_prefixes <- function() {
  pixi_root <- Sys.getenv("PIXI_PROJECT_ROOT", "")
  pixi_env <- Sys.getenv("PIXI_ENVIRONMENT_NAME", "")
  if (!nzchar(pixi_env)) pixi_env <- "default"

  c(
    if (nzchar(pixi_root)) file.path(pixi_root, ".pixi", "envs", pixi_env),
    file.path(getwd(), ".pixi", "envs", "default")
  )
}

default_cudf_search_paths <- function() {
  paths <- c(
    Sys.getenv("CUDF_HOME", ""),
    Sys.getenv("CONDA_PREFIX", ""),
    pixi_env_prefixes(),
    "/usr/local", "/opt/rapids", "/opt/conda", "/usr"
  )
  unique(paths[nzchar(paths)])
}

# The oldest libcudf cuplyr builds against and runs on (RAPIDS 26.02; 25.12 and
# older use RMM's legacy memory-resource interface, which cuplyr no longer
# supports). Used by check_deps(), diagnostics() and verify_installation(),
# and mirrored by configure.
cuplyr_min_libcudf <- "26.02"

# Whether a libcudf version such as "26.10.2" is new enough. An unknown version
# (NA: no version_config.hpp to read) is not a failure.
libcudf_version_ok <- function(version) {
  if (length(version) != 1L || is.na(version)) {
    return(TRUE)
  }
  numeric_version(version, strict = FALSE) >= numeric_version(cuplyr_min_libcudf)
}

# The version of the libcudf under `prefix`, from its headers.
libcudf_version_in <- function(prefix) {
  read_cudf_version_header(file.path(prefix, "include", "cudf", "version_config.hpp"))
}

# `res` (a libcudf check result for `prefix`) with the version found: `$version`,
# the version in the message, and ok = FALSE when it is older than the minimum.
# `version` is read from the headers under `prefix` unless given.
with_libcudf_version <- function(res, prefix, version = libcudf_version_in(prefix)) {
  res$version <- version
  if (is.na(version)) {
    return(res)
  }
  base <- sub("\\.$", "", res$message)
  if (libcudf_version_ok(version)) {
    res$message <- paste0(base, " (libcudf ", version, ")")
  } else {
    res$ok <- FALSE
    res$message <- paste0(
      base, ": libcudf ", version, " is too old, cuplyr needs libcudf >= ",
      cuplyr_min_libcudf, ". Use RAPIDS 26.10 (see ?cuplyr_install)."
    )
  }
  res
}

# `build`: the check is for a source build, which needs headers: a loaded
# libcudf without them (the managed runtime's ships none) is not reported as
# the one to build against, and one with headers is searched for instead. With
# CONDA_PREFIX set to a directory, the prefix a source build uses by default is
# judged as the build would (check_build_libcudf()); a libcudf found by the
# search is refused as the build refuses a pip install or an unusable path.
check_libcudf <- function(search_paths = NULL, build = FALSE) {
  if (!is.null(search_paths)) {
    return(find_libcudf_in(search_paths))
  }

  notes <- character()
  for (var in c("CUDF_HOME", "CONDA_PREFIX")) {
    value <- Sys.getenv(var, "")
    if (nzchar(value) && !dir.exists(value)) {
      notes <- c(notes, paste0(var, " is set to '", value, "', which does not exist"))
    }
  }

  # A source build runs against CONDA_PREFIX (the default `prefix`), with
  # CUDF_HOME overridden by it: judge that prefix as the build would.
  conda <- Sys.getenv("CONDA_PREFIX", "")
  if (build && nzchar(conda) && dir.exists(conda)) {
    res <- check_build_libcudf(path.expand(conda))
  } else {
    res <- check_found_libcudf(build)
    if (build && isTRUE(res$ok) && !is.na(res$value)) {
      res <- refused_libcudf_result(res$value) %||% res
    }
  }

  if (length(notes) > 0) {
    base <- sub("\\.$", "", res$message)
    res$message <- paste0(base, ". Note: ", paste(notes, collapse = "; "), ".")
  }
  res
}

# The libcudf that cuplyr has loaded, else one found by searching (see
# check_libcudf() for `build`).
check_found_libcudf <- function(build) {
  lib <- loaded_libcudf_path()
  # the managed runtime ships no headers: its libcudf has the lock's version
  managed <- if (is.na(lib)) NA_character_ else
    tryCatch(cuplyr_managed_libcudf_version(lib), error = function(e) NA_character_)
  headerless <- !is.na(lib) &&
    (!is.na(managed) || !file.exists(file.path(dirname(dirname(lib)), "include", "cudf", "types.hpp")))
  if (!is.na(lib) && !(build && headerless)) {
    prefix <- dirname(dirname(lib))
    with_libcudf_version(list(
      ok = TRUE,
      name = "libcudf",
      value = prefix,
      message = paste0("libcudf loaded by cuplyr from ",
                       if (!is.na(managed)) "the managed runtime, ", lib)
    ), prefix, version = if (is.na(managed)) libcudf_version_in(prefix) else managed)
  } else {
    find_libcudf_in(default_cudf_search_paths())
  }
}

# The libcudf check of a source build against the prefix `prefix`, as
# cuplyr_install(source = TRUE) judges it: it runs configure with CONDA_PREFIX
# and CUDF_HOME both set to the prefix, so a loaded libcudf elsewhere and the
# user's CUDF_HOME play no part.
check_build_libcudf <- function(prefix) {
  fail <- function(message) list(ok = FALSE, name = "libcudf", value = prefix, message = message)
  refused <- refused_libcudf_result(prefix)
  if (!is.null(refused)) {
    return(refused)
  }
  hint <- "Build against an environment with libcudf: cuplyr_install(source = TRUE, prefix = ...)."
  if (!file.exists(file.path(prefix, "include", "cudf", "types.hpp"))) {
    return(fail(paste0("CONDA_PREFIX (", prefix, "), the prefix a source build uses by default, has no ",
                       "libcudf headers (include/cudf/types.hpp). ", hint)))
  }
  libs <- file.path(prefix, c("lib64", "lib"), "libcudf.so")
  if (!any(file.exists(libs))) {
    return(fail(paste0("CONDA_PREFIX (", prefix, "), the prefix a source build uses by default, has the ",
                       "libcudf headers but no libcudf.so in lib64/ or lib/. ", hint)))
  }
  res <- with_libcudf_version(list(
    ok = TRUE,
    name = "libcudf",
    value = prefix,
    message = paste0("Found headers and libcudf.so at ", prefix, ", the prefix a source build uses by default")
  ), prefix)
  home <- Sys.getenv("CUDF_HOME", "")
  if (nzchar(home) && dir.exists(home) && !identical(normalizePath(home), normalizePath(prefix))) {
    res$message <- paste0(sub("\\.$", "", res$message), ". Note: CUDF_HOME (", home,
                          ") is not used: a source build is run with CUDF_HOME set to the prefix.")
  }
  res
}

# The failed libcudf check for a prefix a source build refuses (a pip-installed
# libcudf, or a path configure cannot write into src/Makevars), with the source
# preflight's text; NULL for any other prefix.
refused_libcudf_result <- function(prefix) {
  text <- cuplyr_source_prefix_refusal(prefix)
  if (is.null(text)) {
    return(NULL)
  }
  list(ok = FALSE, name = "libcudf", value = prefix, message = paste(text, collapse = " "))
}

find_libcudf_in <- function(search_paths) {
  search_paths <- unique(search_paths[nzchar(search_paths)])
  header_only_paths <- character()

  for (path in search_paths) {
    header <- file.path(path, "include", "cudf", "types.hpp")
    libcudf <- c(
      file.path(path, "lib", "libcudf.so"),
      file.path(path, "lib64", "libcudf.so")
    )

    has_header <- file.exists(header)
    has_library <- any(file.exists(libcudf))

    if (has_header && has_library) {
      return(with_libcudf_version(list(
        ok = TRUE,
        name = "libcudf",
        value = path,
        message = paste0("Found headers and libcudf.so at ", path)
      ), path))
    }

    if (has_header && !has_library) {
      header_only_paths <- c(header_only_paths, path)
    }
  }

  if (length(header_only_paths) > 0) {
    return(list(
      ok = FALSE,
      name = "libcudf",
      value = header_only_paths[1],
      message = paste0(
        "Found cuDF headers but libcudf.so is missing under: ",
        paste(unique(header_only_paths), collapse = ", "),
        ". Check RAPIDS runtime libraries and CONDA_PREFIX/CUDF_HOME."
      )
    ))
  }

  list(
    ok = FALSE,
    name = "libcudf",
    value = NA_character_,
    message = "libcudf headers/libraries not found. Install RAPIDS or set CUDF_HOME/CONDA_PREFIX."
  )
}

check_r_version <- function() {
  version <- getRversion()
  ok <- version >= "4.3.0"

  list(
    ok = ok,
    name = "R Version",
    value = as.character(version),
    message = if (ok) {
      paste0("R ", version)
    } else {
      paste0("R ", version, " (need >= 4.3.0)")
    }
  )
}

check_r_packages <- function() {
  required <- c("Rcpp", "dplyr", "rlang", "vctrs", "cli", "tidyselect", "tibble")

  missing <- character()
  for (pkg in required) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
      missing <- c(missing, pkg)
    }
  }

  if (length(missing) > 0) {
    return(list(
      ok = FALSE,
      name = "R Packages",
      value = paste(missing, collapse = ", "),
      message = paste0("Missing: ", paste(missing, collapse = ", "),
                       ". Run: install.packages(c(",
                       paste0('"', missing, '"', collapse = ", "), "))")
    ))
  }

  list(
    ok = TRUE,
    name = "R Packages",
    value = paste(required, collapse = ", "),
    message = paste0("All ", length(required), " required packages installed")
  )
}

check_gpu_binding <- function() {
  state <- cuplyr_backend_state(load = TRUE)
  if (state$loaded) {
    return(list(
      ok = TRUE,
      name = "GPU Binding",
      value = state$path,
      message = paste0(state$path, " (source: ", if (is.na(state$source)) "unknown" else state$source, ")")
    ))
  }
  list(
    ok = FALSE,
    name = "GPU Binding",
    value = NA_character_,
    message = if (is.na(state$problem)) "no GPU binding is loaded" else state$problem
  )
}

check_gpu_access <- function() {
  if (!requireNamespace("cuplyr", quietly = TRUE)) {
    return(list(
      ok = NA,
      name = "GPU Access",
      value = NA_character_,
      message = "cuplyr not yet installed (skipped)"
    ))
  }

  available <- tryCatch(cuplyr::has_gpu(), error = function(e) FALSE)

  if (available) {
    info <- tryCatch(cuplyr::gpu_details(), error = function(e) list())
    gpu_name <- info$name %||% "unknown"
    return(list(
      ok = TRUE,
      name = "GPU Access",
      value = gpu_name,
      message = paste0("GPU accessible: ", gpu_name)
    ))
  }

  list(
    ok = FALSE,
    name = "GPU Access",
    value = NA_character_,
    message = "GPU not accessible. Check driver and library paths."
  )
}


# --- Output formatters ---

print_deps_text <- function(result, verbose = FALSE) {
  cat("cuplyr dependency check\n")
  cat(strrep("-", 50), "\n")

  for (check in result$checks) {
    if (isTRUE(check$ok)) {
      status <- cli::col_green(cli::symbol$tick)
    } else if (is.na(check$ok)) {
      status <- cli::col_yellow("-")
    } else {
      status <- cli::col_red(cli::symbol$cross)
    }

    cat(status, " ", check$name, ": ", check$message, "\n", sep = "")
  }

  cat(strrep("-", 50), "\n")
  if (result$ok) {
    cat(cli::col_green("All checks passed."), "\n")
  } else {
    cat(cli::col_red("Some checks failed."), " Fix the issues above.\n", sep = "")
  }
}

# Escape a string for use inside JSON double quotes.
json_escape <- function(s) {
  # JSON text is UTF-8. A string that isn't valid UTF-8 (a path with a stray
  # byte, or text from a non-UTF-8 locale) is converted from the native
  # encoding, and a byte that still doesn't fit is written as "<xx>" (its hex
  # code). A valid UTF-8 string is left exactly as it is.
  bad <- !is.na(s) & !validUTF8(s)
  if (any(bad)) {
    s[bad] <- iconv(s[bad], from = "", to = "UTF-8", sub = "byte")
  }
  # Order matters: backslash first, then others. useBytes everywhere: a string
  # with non-UTF-8 bytes must not make gsub() fail.
  s <- gsub("\\", "\\\\", s, fixed = TRUE, useBytes = TRUE)   # \ -> \\
  s <- gsub('"', '\\"', s, fixed = TRUE, useBytes = TRUE)     # " -> \"
  s <- gsub("\n", "\\n", s, fixed = TRUE, useBytes = TRUE)    # newline -> \n
  s <- gsub("\r", "\\r", s, fixed = TRUE, useBytes = TRUE)    # CR -> \r
  s <- gsub("\t", "\\t", s, fixed = TRUE, useBytes = TRUE)    # tab -> \t
  # any other control character (JSON forbids them raw) -> \u00XX
  for (code in setdiff(1:31, c(9L, 10L, 13L))) {
    s <- gsub(intToUtf8(code), sprintf("\\u%04x", code), s, fixed = TRUE, useBytes = TRUE)
  }
  s
}

deps_to_json <- function(result) {
  checks_json <- vapply(result$checks, function(c) {
    val <- if (is.na(c$value)) "null" else paste0('"', json_escape(c$value), '"')
    ok_str <- if (is.na(c$ok)) "null" else if (c$ok) "true" else "false"
    sprintf('    "%s": {"ok": %s, "value": %s, "message": "%s"}',
            gsub(" ", "_", tolower(c$name)),
            ok_str, val, json_escape(c$message))
  }, character(1))

  paste0('{\n  "ok": ', if (result$ok) "true" else "false",
         ',\n  "checks": {\n',
         paste(checks_json, collapse = ",\n"),
         '\n  }\n}')
}
