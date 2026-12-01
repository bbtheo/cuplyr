# `@importFrom dplyr n` is load-bearing: dplyr evaluates `n()` inside
# group_by(df, n()) from the calling (package/test) namespace; without the
# import that lookup fails with `could not find function "n"`. `group_cols` is
# the same for selections such as ungroup(df, group_cols()): tidyselect brings
# its own helpers (starts_with(), ...) but not dplyr's group_cols().
# `n_distinct` is the same for summarise(d, k = n_distinct(x)) evaluated by
# dplyr itself (a pipeline run on a plain data frame from a test namespace).
# `na_chr` and the two `ffi_standalone_*` symbols are what the vendored rlang
# standalone files (import-standalone-types-check.R) reference unqualified:
# check_bool(), check_number_whole() and check_string(allow_na = TRUE) need them.
# `if_else` is the same for the expressions rows_patch()/rows_update() hand to a
# dplyr::mutate() that runs on the CPU (R/rows.R), `row_number` for the unevaluated
# prototype of ir_parse_ntile()'s call_match().
# `sourceCpp` is imported only so that Rcpp's own library is loaded before the
# binding, which is Rcpp code (R/binding.R).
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

# Opt this package's namespace into {cli}-formatted rlang conditions
# (bullet glyphs AND width-aware wrapping) -- rlang's `use_cli()`
# (`env_get(..., ".__rlang_use_cli__.", inherit = TRUE)`) looks for this
# exact binding name in the topenv of whichever frame calls
# `rlang::abort()`/`rlang::warn()`. Phase 7 J5's `check_join_cardinality()`
# (R/join.R) needs its conditions to wrap identically to dplyr's own
# (dplyr sets this same `c(format = TRUE, inline = FALSE)` value in its own
# namespace) -- without this, rlang defaults to `c(format = FALSE, inline =
# FALSE)` and never wraps long bullets, which would otherwise make
# `expect_snapshot()`'s dplyr-vs-cuplyr message comparisons diverge purely
# on line-wrapping, not any real content difference.
.__rlang_use_cli__. <- c(format = TRUE, inline = FALSE)
.onLoad <- function(libname, pkgname) {
  # The C++ binding (R/binding.R). Without a usable one the package still loads
  # and has_gpu() is FALSE; the native wrappers say why.
  tryCatch(
    cuplyr_binding_load(),
    error = function(e) cuplyr_binding_refuse(conditionMessage(e))
  )

  # libcudf reads this once, when it first builds its stream pool, so it comes
  # before anything below that touches libcudf. It is a libcudf debug switch:
  # with it, forked CUDA streams are all the default stream. Under the async
  # memory resource, the streams parquet reads and writes fork otherwise slowed
  # later arrange(), filter() and summarise() calls in the process a few percent
  # (RAPIDS 25.12; at most 1-2% on 26.10, see bench/memory-resource.R);
  # with it, reads with a warm page cache up to 1e8 rows and a cold one at 1e7
  # rows, and writes up to 1e8 rows, were no slower. libcudf only tests whether
  # the variable exists, so a user's own setting, whatever its value ("0"
  # included), is left alone and turns the switch on. Sys.unsetenv() after load
  # and before the first read_parquet_gpu() or write_parquet_gpu() call turns it
  # off (a lazy read counts: every read_parquet_gpu() runs libcudf's reader when
  # called); later, the pool exists and it has no effect.
  if (is.na(Sys.getenv("LIBCUDF_USE_DEBUG_STREAM_POOL", NA_character_))) {
    Sys.setenv(LIBCUDF_USE_DEBUG_STREAM_POOL = "1")
  }

  # Check GPU availability
  # (not under the CUPLYR_DISABLE_GPU testing switch: then the device is never
  # queried and no memory resource is set up)
  gpu_ok <- !gpu_disabled() && tryCatch(
    gpu_is_available(),
    error = function(e) FALSE
  )

  # Set package options
  op <- options()
  op.cuplyr <- list(
    cuplyr.gpu_available = gpu_ok
  )
  toset <- !(names(op.cuplyr) %in% names(op))
  if (any(toset)) options(op.cuplyr[toset])

  if (gpu_ok) memory_resource_install()

  invisible()
}

# Free the transfer layer's pinned staging buffers (#8). The binding is never
# unloaded (the shared object is kept, see inst/binding/src/memory_resource.cpp,
# and the next load reuses it), so a load_all() reload would otherwise keep the
# old namespace's pinned memory.
.onUnload <- function(libpath) {
  tryCatch(gpu_transfer_release_staging(), error = function(e) NULL)
  invisible()
}

.onAttach <- function(libname, pkgname) {
  if (gpu_disabled()) {
    packageStartupMessage(
      "cuplyr: GPU-accelerated data manipulation\n",
      "The GPU is switched off by CUPLYR_DISABLE_GPU."
    )
    return(invisible())
  }

  if (!is.null(.cuplyr_binding$error)) {
    packageStartupMessage(
      "cuplyr: GPU-accelerated data manipulation\n",
      "WARNING: cuplyr's GPU binding is not available: ", .cuplyr_binding$error, "\n",
      "Package will not function correctly."
    )
    return(invisible())
  }

  info <- tryCatch(gpu_info(), error = function(e) list(available = FALSE))

  if (isTRUE(info$available)) {
    # Format memory in GB
    total_gb <- round(info$total_memory / 1e9, 1)
    # What cuplyr can allocate (the free memory plus the pool's unused pages)
    free_gb <- round(tryCatch(
      gpu_allocatable_bytes(),
      error = function(e) info$free_memory
    ) / 1e9, 1)

    msg <- paste0(
      "cuplyr: GPU-accelerated data manipulation\n",
      "GPU: ", info$name, " (", info$compute_capability, ")\n",
      "Memory: ", free_gb, " GB free / ", total_gb, " GB total"
    )
  } else if (is.character(info$error) && length(info$error) == 1L) {
    msg <- paste0(
      "cuplyr: GPU-accelerated data manipulation\n",
      "WARNING: A GPU was found but its memory could not be queried (", info$error,
      "). Package will not function correctly."
    )
  } else {
    msg <- paste0(
      "cuplyr: GPU-accelerated data manipulation\n",
      "WARNING: No GPU detected. Package will not function correctly."
    )
  }

  packageStartupMessage(msg)
}
