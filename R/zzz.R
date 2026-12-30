# Imports that look unused but are not. dplyr evaluates `n()`, `n_distinct()` and
# `if_else()` (R/rows.R) in the calling namespace, and tidyselect brings its own
# selection helpers but not dplyr's `group_cols()`. `row_number` is for the
# unevaluated prototype in ir_parse_ntile(). The vendored rlang standalone files use
# `na_chr` and the `ffi_standalone_*` symbols unqualified. `sourceCpp` is there so
# that Rcpp's own library is loaded before the binding (R/binding.R).
#' @importFrom Rcpp sourceCpp
#' @importFrom rlang %||% obj_address is_reference
#' @importFrom rlang abort caller_arg caller_env is_call is_character is_closure
#' @importFrom rlang is_environment is_formula is_function is_list is_logical
#' @importFrom rlang is_missing is_na is_null is_string is_symbol is_vector
#' @importFrom rlang .data
#' @importFrom rlang :=
#' @importFrom utils head tail
#' @importFrom rlang env_get_list
#' @importFrom rlang na_chr ffi_standalone_is_bool_1.0.7 ffi_standalone_check_number_1.0.7
#' @importFrom dplyr n group_cols n_distinct if_else row_number
NULL

# Opts this namespace into {cli}-formatted rlang conditions, as dplyr does: rlang
# looks this name up from the frame that calls abort() or warn(). Without it long
# bullets are not wrapped and our join messages differ from dplyr's.
.__rlang_use_cli__. <- c(format = TRUE, inline = FALSE)
.onLoad <- function(libname, pkgname) {
  # A libcudf debug switch, read once when libcudf builds its stream pool, so set
  # before the backend loads: forked CUDA streams are all the default stream. Under
  # the async memory resource, the streams parquet reads and writes fork otherwise
  # slow later verbs in the process a few percent (bench/memory-resource.R), and
  # parquet itself is no slower with it. libcudf only tests whether the variable
  # exists, so a user's own setting, "0" included, is left alone and turns it on;
  # Sys.unsetenv() before the first parquet read or write turns it off.
  if (is.na(Sys.getenv("LIBCUDF_USE_DEBUG_STREAM_POOL", NA_character_))) {
    Sys.setenv(LIBCUDF_USE_DEBUG_STREAM_POOL = "1")
  }

  # No native code is loaded here: the entries the wrappers read load the GPU
  # backend when first used (cuplyr_require_backend(), R/binding.R).
  cuplyr_native_placeholders()

  invisible()
}

# Free the transfer layer's pinned staging buffers: the binding is never unloaded, so
# a load_all() reload would otherwise keep the old namespace's pinned memory. Never
# through the getter, which would load the binding on the way out.
.onUnload <- function(libpath) {
  if (cuplyr_routine_ready("_cuplyr_gpu_transfer_release_staging")) {
    tryCatch(gpu_transfer_release_staging(), error = function(e) NULL)
  }
  if (cuplyr_routine_ready("_cuplyr_gpu_parquet_host_pinned")) {
    tryCatch(gpu_parquet_host_pinned(TRUE), error = function(e) NULL)
  }
  invisible()
}

.onAttach <- function(libname, pkgname) {
  banner <- function(...) {
    packageStartupMessage("cuplyr: GPU-accelerated data manipulation\n", ...)
  }
  if (gpu_disabled()) {
    banner("The GPU is switched off by CUPLYR_DISABLE_GPU.")
    return(invisible())
  }

  # library(cuplyr) is a GPU need: it loads the backend, to show the banner or
  # to say what to do when it can't.
  failed <- tryCatch({
    cuplyr_require_backend()
    NULL
  }, error = function(e) e)
  if (!is.null(failed)) {
    banner("WARNING: ", conditionMessage(failed))
    return(invisible())
  }

  info <- tryCatch(gpu_info(), error = function(e) list(available = FALSE))

  if (isTRUE(info$available)) {
    total_gb <- round(info$total_memory / 1e9, 1)
    # What cuplyr can allocate (the free memory plus the pool's unused pages)
    free_gb <- round(tryCatch(
      gpu_allocatable_bytes(),
      error = function(e) info$free_memory
    ) / 1e9, 1)
    banner("GPU: ", info$name, " (", info$compute_capability, ")\n",
           "Memory: ", free_gb, " GB free / ", total_gb, " GB total")
  } else if (is.character(info$error) && length(info$error) == 1L) {
    banner("WARNING: A GPU was found but its memory could not be queried (", info$error,
           "). Package will not function correctly.")
  } else {
    banner("WARNING: No GPU detected. Package will not function correctly.")
  }
}
