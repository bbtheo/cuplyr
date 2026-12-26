#' Check cuplyr dependencies
#'
#' Performs a pre-flight check of all dependencies required to install and
#' run cuplyr. Reports status of NVIDIA driver, CUDA toolkit, libcudf,
#' R version, and required R packages.
#'
#' @param format Output format: `"text"` for human-readable console output,
#'   `"json"` for machine-readable JSON string.
#' @param verbose If `TRUE`, print under each check's line what the check
#'   looked at: the environment variables it read (`CUDA_HOME`, `CUDF_HOME`,
#'   `CONDA_PREFIX`, `CUPLYR_BINDING` and, where the search used them,
#'   `PIXI_PROJECT_ROOT` and `PIXI_ENVIRONMENT_NAME`, each as `NAME: value` or
#'   `NAME: not set`), the files and directories it tested in the order it
#'   tested them and whether each exists, the commands it ran (`nvidia-smi`,
#'   `nvcc --version`) and what they gave, the libcudf cuplyr has loaded, the
#'   version of each required R package, and, for a check that was not
#'   evaluated, why nothing was searched. It is the same information the
#'   checks used for their result: nothing is run for it. The default output,
#'   `format = "json"` and the returned list are the same with or without it.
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
  # and libcudf checks report what it loaded. Printed in the order below.
  binding <- check_gpu_binding()

  checks <- list()

  # 1. NVIDIA Driver
  checks$driver <- check_nvidia_driver()

  # The toolkit and the libcudf search matter to a source build only: evaluated when
  # asked for, or when the binding this session would use is a source build and
  # none loaded.
  state <- cuplyr_backend_state()
  loaded <- isTRUE(state$loaded)
  build_checks <- source || (!loaded && identical(state$source, "source"))
  not_checked <- function(name, why, what) {
    dep_check(name, NA, NA_character_,
              paste0("not checked: ", why, "; check_deps(source = TRUE) checks it"),
              deps_not_searched(state, source, what))
  }

  # 2. CUDA Toolkit
  checks$cuda <- if (build_checks) {
    check_build_toolkit()
  } else if (loaded) {
    dep_check("CUDA Toolkit", NA, NA_character_,
              paste0("not needed: a GPU binding is loaded; a CUDA toolkit is only needed ",
                     "to build the binding from source"),
              deps_not_searched(state, source, "a CUDA toolkit"))
  } else {
    not_checked("CUDA Toolkit", paste0("only a build from source (cuplyr_install(source = TRUE)) ",
                                       "needs a CUDA toolkit"), "a CUDA toolkit")
  }

  # 3. libcudf (the managed runtime's has no headers, so a build may search)
  checks$cudf <- if (build_checks || loaded) {
    check_libcudf(build = build_checks)
  } else {
    not_checked("libcudf", paste0("no GPU binding is loaded to say which libcudf it uses, and only a ",
                                  "build from source (cuplyr_install(source = TRUE)) needs the search ",
                                  "for a libcudf with headers"), "a libcudf with headers")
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
    dep_check("GPU Access", NA, NA_character_, "not checked: no GPU binding is loaded",
              c("no GPU binding is loaded (see GPU Binding above), so no device was asked",
                "nothing was run"))
  }

  # The details of each check are for verbose output only: they stay out of the
  # returned list and the JSON.
  details <- lapply(checks, function(check) check$details)
  checks <- lapply(checks, function(check) {
    check$details <- NULL
    check
  })

  # Treat NA checks as "not evaluated" (non-fatal), but fail on explicit FALSE.
  all_ok <- !any(vapply(checks, function(c) identical(c$ok, FALSE), logical(1)))

  result <- list(ok = all_ok, checks = checks)

  if (format == "json") {
    cat(deps_to_json(result), "\n")
  } else {
    print_deps_text(result, verbose = verbose, details = details)
  }

  invisible(result)
}


# --- Individual check functions ---

# One check's result. `ok` is NA for a check that was not evaluated; `details` are the
# lines verbose output prints for it.
dep_check <- function(name, ok, value, message, details) {
  list(ok = ok, name = name, value = value, message = message, details = details)
}

# Where nvidia-smi is: on the PATH, else where WSL2 puts it (/usr/lib/wsl/lib, which
# the PATH of a service or a non-login shell may lack). NULL when neither has it.
nvidia_smi_command <- function() {
  cmd <- unname(Sys.which("nvidia-smi"))
  if (nzchar(cmd)) {
    return(cmd)
  }
  wsl <- nvidia_smi_wsl_path()
  if (file.exists(wsl) && file.access(wsl, 1L) == 0L) wsl else NULL
}

# WSL2's nvidia-smi (a seam: tests point it elsewhere).
nvidia_smi_wsl_path <- function() "/usr/lib/wsl/lib/nvidia-smi"

# The one place that shells out to nvidia-smi (tests mock it). NULL when the
# command is missing, errors, times out or exits non-zero.
run_nvidia_smi <- function(args = character()) {
  cmd <- nvidia_smi_command()
  if (is.null(cmd)) {
    return(NULL)
  }
  out <- tryCatch(
    suppressWarnings(system2(cmd, args, stdout = TRUE, stderr = TRUE,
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
  # every nvidia-smi run, with what it gave (for verbose output)
  ran <- character()
  smi <- function(args = character()) {
    out <- run_nvidia_smi(args)
    got <- if (is.null(out)) "failed" else {
      v <- parse_nvidia_smi_driver_version(out)
      if (is.na(v)) "ran, no driver version in its output" else paste0("ran, driver version ", v)
    }
    ran <<- c(ran, paste0(paste(c("nvidia-smi", args), collapse = " "), ": ", got))
    out
  }

  # The query interface is stable across versions; the header format is not.
  queried <- smi(c("--query-gpu=driver_version", "--format=csv,noheader"))
  version <- if (is.null(queried)) NA_character_ else parse_nvidia_smi_driver_version(queried)

  header <- NULL
  if (is.na(version)) {
    header <- smi()
    if (!is.null(header)) {
      version <- parse_nvidia_smi_driver_version(header)
    }
  }

  if (is.null(queried) && is.null(header)) {
    return(dep_check("NVIDIA Driver", FALSE, NA_character_,
                     "nvidia-smi not found or failed. Install NVIDIA driver.", ran))
  }

  dep_check("NVIDIA Driver", TRUE, version,
            if (is.na(version)) "nvidia-smi found (version unknown)" else paste0("Driver version ", version),
            ran)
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

# The toolkit check of a source build. With CONDA_PREFIX set (the build's prefix when
# none is given) or CUDA_HOME, it is the toolkit the build's configure would use,
# judged as the source preflight judges it (cuplyr_source_toolkit()). With neither,
# the toolkit depends on the `prefix =` the user will pass: a search for nvcc.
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
  details <- c(
    deps_env_lines(c("CUDA_HOME", "CONDA_PREFIX")),
    paste0("judged as the source build's configure would, for the prefix: ",
           if (is.null(prefix)) "none" else prefix),
    deps_tested_lines(toolkit$tested)
  )
  if (!is.null(toolkit$problem)) {
    problem <- paste0(toupper(substr(toolkit$problem, 1L, 1L)), substring(toolkit$problem, 2L))
    return(dep_check("CUDA Toolkit", FALSE, NA_character_, paste(problem, toolkit$fix), details))
  }
  cuda_toolkit_result(toolkit$nvcc, details)
}

# A search for a CUDA toolkit that builds the binding: CUDA_HOME, the active conda or
# pixi environment, the environment whose libcudf cuplyr has loaded (a pixi install used
# outside `pixi run`), the guessed pixi environments, the system toolkit paths, then PATH.
# (check_build_toolkit() searches only when neither variable can name a toolkit; the
# places they name are still listed in the details.)
find_cuda_toolkit <- function() {
  lib <- loaded_libcudf_path()
  homes <- c(
    Sys.getenv("CUDA_HOME", ""),
    Sys.getenv("CONDA_PREFIX", ""),
    if (!is.na(lib)) dirname(dirname(lib)),
    pixi_env_prefixes(),
    "/usr/local/cuda", "/opt/cuda", "/usr/lib/cuda"
  )
  candidates <- unique(file.path(homes[nzchar(homes)], "bin", "nvcc"))
  found <- file.exists(candidates)
  on_path <- unname(Sys.which("nvcc"))
  nvcc <- c(candidates[found], on_path)[1]

  details <- c(
    deps_env_lines(c("CUDA_HOME", "CONDA_PREFIX")),
    deps_pixi_lines(),
    paste0("libcudf loaded in this process: ", if (is.na(lib)) "none" else lib),
    deps_mark(candidates, found, used = which(found)[1L]),
    paste0("nvcc on PATH: ", if (nzchar(on_path)) on_path else "none")
  )
  if (!nzchar(nvcc) || !file.exists(nvcc)) {
    return(dep_check("CUDA Toolkit", FALSE, NA_character_,
                     "nvcc not found. Install CUDA toolkit or set CUDA_HOME.", details))
  }
  cuda_toolkit_result(nvcc, details)
}

# The toolkit check's result for the compiler `nvcc`: its CUDA version, which
# must be at least 12.2. `details`: the lines of the search that found it.
cuda_toolkit_result <- function(nvcc, details) {
  version_out <- tryCatch(
    system2(nvcc, "--version", stdout = TRUE, stderr = TRUE),
    error = function(e) NULL
  )
  version <- if (!is.null(version_out)) parse_cuda_release_version(version_out) else NA_character_
  status <- attr(version_out, "status")
  details <- c(details, paste0(nvcc, " --version: ", if (is.null(version_out)) "failed" else
    if (!is.na(version)) paste0("ran, CUDA ", version) else
    if (!is.null(status)) paste0("exited with status ", status) else "ran, no CUDA release in its output"))
  if (is.na(version)) {
    return(dep_check("CUDA Toolkit", FALSE, NA_character_,
                     "Could not parse CUDA version from nvcc output (need >= 12.2).", details))
  }
  ok <- is_cuda_version_supported(version, required = "12.2")
  dep_check("CUDA Toolkit", ok, version,
            paste0("CUDA ", version, " at ", dirname(dirname(nvcc)), if (!ok) " (need >= 12.2)"),
            details)
}

# The libcudf shared library mapped into this R process (cuplyr.so links it,
# so once the package DLL is loaded this is the library cuplyr really uses).
# NA_character_ when none is mapped or the maps file can't be read. `mapped`:
# the mapped files when the caller has read them (cuplyr_mapped_files(), R/binding.R).
loaded_libcudf_path <- function(maps_file = "/proc/self/maps",
                                mapped = cuplyr_mapped_files(maps_file)) {
  hits <- mapped[grepl("/libcudf\\.so(\\.[0-9]+)*$", mapped, useBytes = TRUE)]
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

# The oldest libcudf cuplyr builds against and runs on (RAPIDS 26.02: older ones have
# RMM's legacy memory-resource interface). configure has the same minimum.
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
  res$details <- c(res$details, paste0("libcudf version: ",
    if (is.na(version)) "unknown (no cudf/version_config.hpp to read)" else version))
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

# `build`: the check is for a source build, which needs headers, so a loaded
# libcudf without them (the managed runtime's) is passed over for a search. With
# CONDA_PREFIX set to a directory, the prefix a source build uses by default, that
# prefix is judged as the build would (check_build_libcudf()); a libcudf found by
# the search is refused as the build refuses it.
check_libcudf <- function(build = FALSE) {
  # the variables the check itself reads, for verbose output
  env_lines <- deps_env_lines(c("CUDF_HOME", "CONDA_PREFIX"))
  notes <- character()
  for (var in c("CUDF_HOME", "CONDA_PREFIX")) {
    value <- Sys.getenv(var, "")
    if (nzchar(value) && !dir.exists(value)) {
      notes <- c(notes, paste0(var, " is set to '", value, "', which does not exist"))
    }
  }

  conda <- Sys.getenv("CONDA_PREFIX", "")
  if (build && nzchar(conda) && dir.exists(conda)) {
    res <- check_build_libcudf(path.expand(conda))
    loaded_lib <- loaded_libcudf_path()
    res$details <- c(paste0("libcudf loaded in this process: ", if (is.na(loaded_lib)) "none" else loaded_lib,
                            " (the build is judged against CONDA_PREFIX, not against the loaded libcudf)"),
                     res$details)
  } else {
    res <- check_found_libcudf(build)
    refused <- if (build && isTRUE(res$ok) && !is.na(res$value)) refused_libcudf_result(res$value)
    if (!is.null(refused)) {
      refused$details <- c(res$details, refused$details)
      res <- refused
    }
  }
  res$details <- c(env_lines, res$details)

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
  loaded_line <- paste0("libcudf loaded in this process: ", if (is.na(lib)) "none" else lib)
  if (!is.na(lib) && !(build && headerless)) {
    prefix <- dirname(dirname(lib))
    with_libcudf_version(dep_check(
      "libcudf", TRUE, prefix,
      paste0("libcudf loaded by cuplyr from ", if (!is.na(managed)) "the managed runtime, ", lib),
      c(loaded_line, "the loaded libcudf is the one reported: no search was made")
    ), prefix, version = if (is.na(managed)) libcudf_version_in(prefix) else managed)
  } else {
    res <- find_libcudf_in(default_cudf_search_paths())
    # the search reads the pixi project (when set) besides CUDF_HOME and CONDA_PREFIX
    res$details <- c(deps_pixi_lines(),
                     loaded_line,
                     if (!is.na(lib)) "the loaded libcudf has no headers to build against: searched instead",
                     res$details)
    res
  }
}

# The libcudf check of a source build against the prefix `prefix`, as
# cuplyr_install(source = TRUE) judges it: it runs configure with CONDA_PREFIX
# and CUDF_HOME both set to the prefix, so a loaded libcudf elsewhere and the
# user's CUDF_HOME play no part.
check_build_libcudf <- function(prefix) {
  details <- paste0("judged as the source build would, for the prefix: ", prefix)
  fail <- function(message) dep_check("libcudf", FALSE, prefix, message, details)
  refused <- refused_libcudf_result(prefix)
  if (!is.null(refused)) {
    return(refused)
  }
  hint <- "Build against an environment with libcudf: cuplyr_install(source = TRUE, prefix = ...)."
  header <- file.path(prefix, "include", "cudf", "types.hpp")
  details <- c(details, deps_mark(header, file.exists(header)))
  if (!file.exists(header)) {
    return(fail(paste0("CONDA_PREFIX (", prefix, "), the prefix a source build uses by default, has no ",
                       "libcudf headers (include/cudf/types.hpp). ", hint)))
  }
  libs <- file.path(prefix, c("lib64", "lib"), "libcudf.so")
  details <- c(details, deps_mark(libs, file.exists(libs)))
  if (!any(file.exists(libs))) {
    return(fail(paste0("CONDA_PREFIX (", prefix, "), the prefix a source build uses by default, has the ",
                       "libcudf headers but no libcudf.so in lib64/ or lib/. ", hint)))
  }
  res <- with_libcudf_version(dep_check(
    "libcudf", TRUE, prefix,
    paste0("Found headers and libcudf.so at ", prefix, ", the prefix a source build uses by default"),
    details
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
  dep_check("libcudf", FALSE, prefix, paste(text, collapse = " "),
            paste0("the source build refuses the prefix: ", prefix))
}

find_libcudf_in <- function(search_paths) {
  search_paths <- unique(search_paths[nzchar(search_paths)])
  header_only_paths <- character()
  tested <- character()

  for (path in search_paths) {
    header <- file.path(path, "include", "cudf", "types.hpp")
    libs <- file.path(path, c("lib", "lib64"), "libcudf.so")
    has_header <- file.exists(header)
    lib_found <- file.exists(libs)
    has_library <- any(lib_found)
    tested <- c(tested, deps_mark(c(header, libs), c(has_header, lib_found),
                                  used = if (has_header && has_library) 1L))

    if (has_header && has_library) {
      return(with_libcudf_version(
        dep_check("libcudf", TRUE, path, paste0("Found headers and libcudf.so at ", path), tested), path
      ))
    }
    if (has_header) {
      header_only_paths <- c(header_only_paths, path)
    }
  }

  if (length(header_only_paths) > 0) {
    return(dep_check(
      "libcudf", FALSE, header_only_paths[1],
      paste0("Found cuDF headers but libcudf.so is missing under: ",
             paste(header_only_paths, collapse = ", "),
             ". Check RAPIDS runtime libraries and CONDA_PREFIX/CUDF_HOME."),
      tested
    ))
  }

  dep_check("libcudf", FALSE, NA_character_,
            "libcudf headers/libraries not found. Install RAPIDS or set CUDF_HOME/CONDA_PREFIX.",
            c(tested, if (length(search_paths) == 0L) "no directory to search"))
}

check_r_version <- function() {
  version <- getRversion()
  ok <- version >= "4.3.0"
  dep_check("R Version", ok, as.character(version),
            paste0("R ", version, if (!ok) " (need >= 4.3.0)"),
            c(paste0("R ", version, " at ", R.home()), "needs R >= 4.3.0"))
}

check_r_packages <- function() {
  required <- c("Rcpp", "dplyr", "rlang", "vctrs", "cli", "tidyselect", "tibble")
  installed <- vapply(required, requireNamespace, logical(1), quietly = TRUE)
  missing <- required[!installed]
  details <- paste(required, vapply(required, function(pkg) {
    if (!installed[[pkg]]) return("not installed")
    tryCatch(as.character(utils::packageVersion(pkg)), error = function(e) "version unknown")
  }, character(1)))
  if (length(missing) > 0) {
    return(dep_check("R Packages", FALSE, paste(missing, collapse = ", "),
                     paste0("Missing: ", paste(missing, collapse = ", "),
                            ". Run: install.packages(c(",
                            paste0('"', missing, '"', collapse = ", "), "))"),
                     details))
  }
  dep_check("R Packages", TRUE, paste(required, collapse = ", "),
            paste0("All ", length(required), " required packages installed"), details)
}

check_gpu_binding <- function() {
  state <- cuplyr_backend_state(load = TRUE)
  # (the reason it is not loaded is the status line: not repeated here)
  details <- c(
    deps_env_lines("CUPLYR_BINDING", kind = "file"),
    paste0("loaded: ", if (state$loaded) "yes" else "no"),
    paste0("source: ", if (is.na(state$source)) "unknown" else state$source),
    paste0("path: ", if (is.na(state$path)) "none" else state$path)
  )
  if (state$loaded) {
    return(dep_check(
      "GPU Binding", TRUE, state$path,
      paste0(state$path, " (source: ", if (is.na(state$source)) "unknown" else state$source, ")"),
      details
    ))
  }
  dep_check("GPU Binding", FALSE, NA_character_,
            if (is.na(state$problem)) "no GPU binding is loaded" else state$problem,
            details)
}

check_gpu_access <- function() {
  failure <- NULL
  available <- tryCatch(has_gpu(), error = function(e) {
    failure <<- conditionMessage(e)
    FALSE
  })
  asked <- if (is.null(failure)) paste0("has_gpu(): ", available) else paste0("has_gpu() failed: ", failure)
  if (available) {
    info <- tryCatch(gpu_details(), error = function(e) list())
    gpu_name <- info$name %||% "unknown"
    return(dep_check("GPU Access", TRUE, gpu_name, paste0("GPU accessible: ", gpu_name),
                     c(asked, paste0("gpu_details()$name: ", gpu_name))))
  }
  dep_check("GPU Access", FALSE, NA_character_, "GPU not accessible. Check driver and library paths.",
            asked)
}

# --- Output formatters ---

# `details`: per check (named as `result$checks`), the lines verbose output
# prints under its status line, as the check recorded them.
print_deps_text <- function(result, verbose = FALSE, details = list()) {
  cat("cuplyr dependency check\n")
  cat(strrep("-", 50), "\n")

  for (key in names(result$checks)) {
    check <- result$checks[[key]]
    if (isTRUE(check$ok)) {
      status <- cli::col_green(cli::symbol$tick)
    } else if (is.na(check$ok)) {
      status <- cli::col_yellow("-")
    } else {
      status <- cli::col_red(cli::symbol$cross)
    }

    cat(status, " ", check$name, ": ", check$message, "\n", sep = "")
    if (isTRUE(verbose) && length(details[[key]]) > 0L) {
      cat(paste0("    ", deps_indent(details[[key]]), "\n"), sep = "")
    }
  }

  cat(strrep("-", 50), "\n")
  if (result$ok) {
    cat(cli::col_green("All checks passed."), "\n")
  } else {
    cat(cli::col_red("Some checks failed."), " Fix the issues above.\n", sep = "")
  }
}

# --- Details recorded by the checks (verbose output) ---

# `x` with every newline followed by the indent of a detail line (a message may
# hold newlines). Bytewise, and only where there is a newline: a path with a
# byte that is invalid in the locale is printed as it was set. gsub() drops a
# UTF-8 or latin1 mark from the strings it changes: only ASCII was added, so
# the mark is put back.
deps_indent <- function(x) {
  nl <- grepl("\n", x, fixed = TRUE, useBytes = TRUE)
  if (any(nl)) {
    out <- gsub("\n", "\n    ", x[nl], fixed = TRUE, useBytes = TRUE)
    Encoding(out) <- Encoding(x[nl])
    x[nl] <- out
  }
  x
}

# `<path> (exists)` / `<path> (missing)` lines for `paths` as tested (`ok`); the
# `used` one reads `(exists, used)`.
deps_mark <- function(paths, ok, used = NULL) {
  state <- ifelse(ok, "exists", "missing")
  state[used] <- "exists, used"
  paste0(paths, " (", state, ")")
}

# `<VAR>: <value>` as set, or `<VAR>: not set`. `kind`: what the value names, a
# directory or a file (a value that names none is followed by ` (does not
# exist)`, or ` (not a directory)` for a file where a directory is meant), or
# only a name (nothing follows it).
deps_env_lines <- function(vars, kind = c("dir", "file", "name")) {
  kind <- match.arg(kind)
  vapply(vars, function(var) {
    value <- Sys.getenv(var, "")
    if (!nzchar(value)) {
      return(paste0(var, ": not set"))
    }
    note <- if (kind == "name") "" else if (!file.exists(value)) " (does not exist)" else
      if (kind == "dir" && !dir.exists(value)) " (not a directory)" else ""
    paste0(var, ": ", value, note)
  }, character(1), USE.NAMES = FALSE)
}

# The pixi project variables, where a search read them: PIXI_ENVIRONMENT_NAME
# is read whenever PIXI_PROJECT_ROOT is set (pixi_env_prefixes()).
deps_pixi_lines <- function() {
  if (!nzchar(Sys.getenv("PIXI_PROJECT_ROOT", ""))) {
    return(character())
  }
  c(deps_env_lines("PIXI_PROJECT_ROOT"), deps_env_lines("PIXI_ENVIRONMENT_NAME", kind = "name"))
}

# One line per path cuplyr_source_toolkit() tested (`tested`: path, whether it
# was tested as a directory, exists, and whether it is executable where that
# was tested), in the order first tested: `<path> (missing)` when no test found
# it, else `<path> (exists...)` followed by what its other tests found,
# `executable` / `not executable`, and `not a directory` where a directory was
# looked for.
deps_tested_lines <- function(tested) {
  vapply(unique(tested$path), function(p) {
    at <- tested$path == p
    if (!any(tested$exists[at])) {
      return(paste0(p, " (missing)"))
    }
    runs <- tested$executable[at & !is.na(tested$executable)]
    state <- c("exists",
               if (length(runs) > 0L) if (runs[[1L]]) "executable" else "not executable",
               if (any(tested$dir[at] & !tested$exists[at])) "not a directory")
    paste0(p, " (", paste(state, collapse = ", "), ")")
  }, character(1), USE.NAMES = FALSE)
}

# Why a check that needs a source build was not evaluated.
deps_not_searched <- function(state, source, what) {
  c(
    paste0("check_deps(source = ", if (source) "TRUE" else "FALSE", ")"),
    paste0("a GPU binding is loaded: ", if (isTRUE(state$loaded)) "yes" else "no"),
    paste0("binding source: ", if (is.na(state$source)) "none" else state$source),
    paste0("nothing was searched: only a build from source needs ", what)
  )
}

# Escape a string for use inside JSON double quotes.
json_escape <- function(s) {
  # JSON text is UTF-8. A string that isn't valid UTF-8 (a path with a stray byte) is
  # converted from the native encoding, with a byte that still doesn't fit as "<xx>".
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
