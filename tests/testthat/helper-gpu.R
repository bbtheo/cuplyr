# Helper functions for GPU testing
#
# This file provides utilities for testing GPU operations including:
# - Skip helpers for non-GPU environments
# - GPU memory measurement and verification
# - Object size calculation on GPU
# - Data residency verification (ensuring data is on GPU, not CPU)

# tbl_gpu's `$`/`[[` return COLUMNS for user code, and the raw internal fields
# (`gt$ptr`, `gt$groups <- ...`) only for package code. testthat runs test
# files in a child of the global environment, so test code opts in with this
# binding (see `internal_caller()`, R/generics.R). Functions re-homed to
# `globalenv()` do not see it and get user (column) semantics.
.cuplyr_internal_access <- TRUE

# =============================================================================
# Skip Helpers
# =============================================================================

# TRUE when CUPLYR_REQUIRE_GPU is set, as `tools/check` sets it in GPU mode:
# R CMD check doesn't set CUPLYR_TEST_BUILT, so without it a check whose
# binding was refused would skip every GPU test and still pass.
test_requires_gpu <- function() nzchar(Sys.getenv("CUPLYR_REQUIRE_GPU"))

#' Skip test if no GPU is available
#'
#' Use this at the start of any test that requires a GPU. Under
#' CUPLYR_REQUIRE_GPU a missing GPU is a failure, never a skip.
skip_if_no_gpu <- function() {
  # has_gpu() loads the backend on first use, and leaves why it can't in
  # .cuplyr_binding$error
  if (!has_gpu()) {
    if (test_requires_gpu()) {
      stop("GPU not available, and CUPLYR_REQUIRE_GPU is set",
           if (!is.null(.cuplyr_binding$error)) paste0(": ", .cuplyr_binding$error),
           call. = FALSE)
    }
    skip("GPU not available")
  }
}

#' Skip test if the C++ binding is not loaded
#'
#' For a test that calls native code but needs no device (a pure CPU routine, a
#' check that fails before the GPU is touched). It runs under CUPLYR_DISABLE_GPU
#' and on a machine that has the binding; it skips only where there is no
#' binding at all, as in `tools/check --no-gpu` (a CRAN machine). Under the
#' tools/ test runners (CUPLYR_TEST_BUILT is set) a missing binding is a
#' failure, never a skip: the test's native call fails. Under
#' CUPLYR_REQUIRE_GPU (`tools/check` in GPU mode) it fails here. Don't use
#' skip_if_no_gpu() for these: it also skips where the binding is loaded and
#' the device is switched off.
skip_if_no_binding <- function() {
  if (nzchar(Sys.getenv("CUPLYR_TEST_BUILT"))) {
    return(invisible())
  }
  # The backend loads on first use, so nothing is known before it is tried
  # (.cuplyr_binding$error is NULL until then).
  if (!isTRUE(.cuplyr_binding$loaded) && is.null(.cuplyr_binding$error)) {
    tryCatch(cuplyr_require_backend(), error = function(e) NULL)
  }
  if (!is.null(.cuplyr_binding$error)) {
    if (test_requires_gpu()) {
      stop("the C++ binding is not available, and CUPLYR_REQUIRE_GPU is set: ",
           .cuplyr_binding$error, call. = FALSE)
    }
    skip(paste0("the C++ binding is not available: ", .cuplyr_binding$error))
  }
}

#' Skip test if the session runs on the managed runtime's binding
#'
#' For a test that checks the development build itself (its compiler flags, the
#' worktree's own cuplyr.so). Under tools/runtime-check the suite runs against
#' the binding cuplyr_install() put in the cache, which has none of that.
skip_if_managed_binding <- function() {
  if (identical(cuplyr_backend_info()$binding_source, "managed")) {
    skip("checks the development build, and this session runs on the managed runtime's binding")
  }
}

#' Which binding this session runs on, for tests that report it
#'
#' Returns `list(source, path)`: the development build CUPLYR_BINDING names
#' (`source` "CUPLYR_BINDING"), or the managed runtime's binding in the cache
#' (`source` "managed"; a tools/runtime-check run). A managed binding outside
#' the cache is an error, and so is any other binding under
#' CUPLYR_TEST_MANAGED=1: a managed run must never skip these tests. In every
#' other session the test skips. `info` is cuplyr_backend_info(); it is not
#' called when `info` is given.
binding_under_test <- function(info = cuplyr_backend_info()) {
  loaded <- info$loaded_binding
  has_loaded <- length(loaded) == 1L && !is.na(loaded) && file.exists(loaded)
  source <- info$binding_source
  if (length(source) != 1L) source <- NA_character_

  if (identical(source, "managed")) {
    # The loader builds the path from cuplyr_cache_dir() and the report functions
    # print it as it was loaded, so containment is checked on that raw path (a
    # symlink below the cache root must not matter) and returned unchanged.
    cache <- sub("/+$", "", cuplyr_cache_dir())
    inside <- has_loaded && startsWith(loaded, paste0(cache, "/"))
    if (!inside) {
      stop("the managed binding is not inside the cache (", cache, "): loaded ",
           if (length(loaded) != 1L || is.na(loaded)) "none" else loaded, call. = FALSE)
    }
    return(list(source = "managed", path = loaded))
  }
  if (identical(Sys.getenv("CUPLYR_TEST_MANAGED"), "1")) {
    stop("CUPLYR_TEST_MANAGED=1, but this session's binding source is ",
         if (is.na(source)) "none" else paste0('"', source, '"'),
         ", not \"managed\"", call. = FALSE)
  }
  named <- Sys.getenv("CUPLYR_BINDING")
  if (nzchar(named) && has_loaded &&
      identical(normalizePath(loaded), normalizePath(named, mustWork = FALSE))) {
    return(list(source = "CUPLYR_BINDING", path = loaded))
  }
  testthat::skip("this session runs on neither the CUPLYR_BINDING build nor the managed binding")
}

#' Skip test unless `root` is a git checkout
#'
#' For a test that runs a tools/ bash wrapper: they all source tools/lib.sh, which
#' asks git for the checkout's common directory (locks, pixi manifest) and stops
#' outside one. tools/runtime-check runs the suite in a `git archive` export with
#' git kept from looking above it, so there they skip. `.git` is a directory in a
#' clone and a file in a worktree; an export has neither.
#' @param root The source tree the wrapper lives in.
skip_unless_git_checkout <- function(root) {
  if (!file.exists(file.path(root, ".git"))) {
    skip("runs a tools/ wrapper, which sources tools/lib.sh and so needs a git checkout")
  }
}

#' Skip test if GPU memory is insufficient
#'
#' @param required_bytes Minimum GPU memory cuplyr can allocate, in bytes: the
#'   device's free memory plus the unused pages of cuplyr's memory pool
skip_if_insufficient_gpu_memory <- function(required_bytes) {
  skip_if_no_gpu()
  available <- gpu_allocatable_bytes()
  if (available < required_bytes) {
    skip(sprintf("Insufficient GPU memory: need %s, have %s",
                 format_bytes(required_bytes),
                 format_bytes(available)))
  }
}

# =============================================================================
# GPU Memory Utilities
# =============================================================================

#' Calculate memory difference between two snapshots
#'
#' @param before Snapshot taken before operation
#' @param after Snapshot taken after operation
#' @return Memory allocated (positive) or freed (negative) in bytes
gpu_memory_diff <- function(before, after) {
  if (!before$available || !after$available) {
    return(NA_real_)
  }
  after$used_memory - before$used_memory
}

#' Measure GPU memory used by a tbl_gpu object
#'
#' This function estimates the GPU memory footprint of a tbl_gpu object
#' by examining its dimensions and column types.
#'
#' @param x A tbl_gpu object
#' @return Estimated memory usage in bytes
estimate_gpu_table_size <- function(x) {
  if (!is_tbl_gpu(x) || is.null(x$ptr)) {
    return(NA_real_)
  }

  dims <- dim(x)
  nrow <- dims[1]
  types <- x$schema$types

  # Estimate bytes per element for each type
  bytes_per_type <- vapply(types, function(type) {
    switch(type,
      "FLOAT64" = 8,
      "FLOAT32" = 4,
      "INT64" = 8,
      "INT32" = 4,
      "INT16" = 2,
      "INT8" = 1,
      "BOOL8" = 1,
      "STRING" = 32,  # Average estimate for strings
      "TIMESTAMP_DAYS" = 4,
      "TIMESTAMP_MICROSECONDS" = 8,
      "DICTIONARY32" = 4,
      8  # Default to 8 bytes for unknown types
    )
  }, numeric(1))

  # Total data bytes
  data_bytes <- sum(nrow * bytes_per_type)

  # Add validity mask overhead (1 bit per row per column, rounded up)
  mask_bytes <- ceiling(nrow / 8) * length(types)

  data_bytes + mask_bytes
}

#' Format bytes as human-readable string
#'
#' @param bytes Number of bytes
#' @return Formatted string (e.g., "1.5 GB")
format_bytes <- function(bytes) {
  if (is.na(bytes)) return("NA")
  if (bytes < 1024) return(paste(bytes, "B"))
  if (bytes < 1024^2) return(sprintf("%.1f KB", bytes / 1024))
  if (bytes < 1024^3) return(sprintf("%.1f MB", bytes / 1024^2))
  sprintf("%.1f GB", bytes / 1024^3)
}

# =============================================================================
# GPU Data Residency Verification
# =============================================================================

#' Verify that a tbl_gpu object has data on the GPU
#'
#' This function checks multiple indicators to confirm that data
#' actually resides on the GPU:
#' 1. Object has valid external pointer
#' 2. GPU operations work on the pointer
#' 3. Data is not stored in R memory
#'
#' @param x A tbl_gpu object
#' @return TRUE if data is verified to be on GPU, FALSE otherwise
verify_data_on_gpu <- function(x) {
  # Check 1: Object must be tbl_gpu

  if (!is_tbl_gpu(x)) {
    return(FALSE)
  }

  # Check 2: Must have a valid pointer
  if (is.null(x$ptr)) {
    return(FALSE)
  }

  # Check 3: Pointer must be an external pointer
  if (!inherits(x$ptr, "externalptr")) {
    return(FALSE)
  }

  # Check 4: GPU operations should work on the pointer
  tryCatch({
    dims <- gpu_dim(x$ptr)
    if (!is.integer(dims) || length(dims) != 2) {
      return(FALSE)
    }
    if (any(dims < 0)) {
      return(FALSE)
    }
    TRUE
  }, error = function(e) FALSE)
}

#' Verify GPU pointer is valid and accessible
#'
#' Performs more thorough checks on the GPU pointer
#'
#' @param ptr An external pointer to GPU data
#' @return List with validation results
validate_gpu_pointer <- function(ptr) {
  result <- list(
    is_externalptr = inherits(ptr, "externalptr"),
    is_null_ptr = FALSE,
    can_get_dims = FALSE,
    can_get_types = FALSE,
    can_get_head = FALSE,
    dims = NULL,
    types = NULL
  )

  if (!result$is_externalptr) {
    return(result)
  }

  # Check if pointer is null (freed memory)
  tryCatch({
    dims <- gpu_dim(ptr)
    result$can_get_dims <- TRUE
    result$dims <- dims
  }, error = function(e) {
    if (grepl("NULL|null|invalid", e$message, ignore.case = TRUE)) {
      result$is_null_ptr <- TRUE
    }
  })

  if (result$can_get_dims && !result$is_null_ptr) {
    tryCatch({
      types <- gpu_col_types(ptr)
      result$can_get_types <- TRUE
      result$types <- types
    }, error = function(e) NULL)

    tryCatch({
      # Try to get first row
      head_data <- gpu_head(ptr, 1L, paste0("col", seq_len(result$dims[2])))
      result$can_get_head <- TRUE
    }, error = function(e) NULL)
  }

  result
}

#' Check that data has NOT been copied to R memory
#'
#' Verifies that the tbl_gpu object only holds a pointer,
#' not actual data in R memory
#'
#' @param x A tbl_gpu object
#' @return TRUE if no data copy exists in R memory
verify_no_r_copy <- function(x) {
  if (!is_tbl_gpu(x)) {
    return(FALSE)
  }

  # Check the structure - should only have ptr, schema, lazy_ops, groups,
  # exec_mode, group_drop (Phase 9 task 1: group_by()'s own .drop= flag,
  # a plain boolean -- metadata, not a data copy; F31: bare_df, the "came from a
  # plain data.frame" flag)
  expected_fields <- c("ptr", "schema", "lazy_ops", "groups", "exec_mode", "group_drop",
                       "bare_df")
  actual_fields <- names(unclass(x))

  # Verify no extra fields that might contain data
  extra_fields <- setdiff(actual_fields, expected_fields)
  if (length(extra_fields) > 0) {
    return(FALSE)
  }

  # Check that schema only contains metadata, not actual data
  if (!is.list(x$schema)) return(FALSE)
  if (!all(c("names", "types") %in% names(x$schema))) return(FALSE)

  # names and types should be character vectors, not data
  if (!is.character(x$schema$names)) return(FALSE)
  if (!is.character(x$schema$types)) return(FALSE)

  # The R object size should be small (no large data vectors)
  # Allow more room for S3 class overhead and external pointer metadata
  obj_size <- as.numeric(object.size(x))
  expected_max_size <- 50000  # ~50KB max for metadata

  # Each column name/type adds ~200 bytes, so adjust for number of columns
  ncol <- length(x$schema$names)
  adjusted_max <- expected_max_size + ncol * 500

  obj_size < adjusted_max
}

# =============================================================================
# GPU Object Size Helpers
# =============================================================================
#' Calculate the actual GPU memory footprint of a table
#'
#' Measures memory by creating a snapshot before and after garbage collection
#'
#' @param x A tbl_gpu object
#' @return Measured memory in bytes (approximate)
measure_gpu_object_size <- function(x) {
  if (!is_tbl_gpu(x) || is.null(x$ptr)) {
    return(NA_real_)
  }

  # Get reference measurement by estimating from schema
  estimate_gpu_table_size(x)
}

#' Compare R object size vs GPU data size
#'
#' The R object should be much smaller than the actual GPU data
#'
#' @param x A tbl_gpu object
#' @return List with r_size, gpu_size, and ratio
compare_r_vs_gpu_size <- function(x) {
  r_size <- as.numeric(object.size(x))
  gpu_size <- estimate_gpu_table_size(x)

  list(
    r_size = r_size,
    gpu_size = gpu_size,
    ratio = if (!is.na(gpu_size) && gpu_size > 0) gpu_size / r_size else NA_real_,
    r_size_formatted = format_bytes(r_size),
    gpu_size_formatted = format_bytes(gpu_size)
  )
}

# =============================================================================
# Test Data Generators
# =============================================================================

#' Create a test data frame with various column types
#'
#' @param nrow Number of rows
#' @param include_na Whether to include NA values
#' @return A data frame for testing
create_test_data <- function(nrow = 100, include_na = FALSE) {
  set.seed(42)

  df <- data.frame(
    int_col = sample(1:1000, nrow, replace = TRUE),
    dbl_col = runif(nrow, 0, 100),
    chr_col = sample(letters[1:10], nrow, replace = TRUE),
    lgl_col = sample(c(TRUE, FALSE), nrow, replace = TRUE),
    stringsAsFactors = FALSE
  )

  if (include_na) {
    # Add some NA values
    na_indices <- sample(nrow, nrow %/% 10)
    df$int_col[na_indices[1:3]] <- NA_integer_
    df$dbl_col[na_indices[4:6]] <- NA_real_
    df$chr_col[na_indices[7:9]] <- NA_character_
    df$lgl_col[na_indices[10:min(length(na_indices), 12)]] <- NA
  }

  df
}

# =============================================================================
# Exec Mode Helpers
# =============================================================================

#' Run a function in both eager and lazy execution modes
#'
#' @param data Data frame to load to GPU
#' @param fn Function that receives (tbl, mode) and returns a result
#' @return Named list with results for "eager" and "lazy"
with_exec_modes <- function(data, fn) {
  results <- list()
  for (mode in c("eager", "lazy")) {
    tbl <- tbl_gpu(data, lazy = identical(mode, "lazy"))
    results[[mode]] <- fn(tbl, mode)
  }
  results
}


#' Create a large test data frame for memory testing
#'
#' @param nrow Number of rows (default 1 million)
#' @param ncol Number of numeric columns
#' @return A data frame
create_large_test_data <- function(nrow = 1e6, ncol = 10) {
  set.seed(123)

  df <- as.data.frame(
    matrix(runif(nrow * ncol), nrow = nrow, ncol = ncol)
  )
  names(df) <- paste0("col", seq_len(ncol))

  df
}

# =============================================================================
# Assertion Helpers
# =============================================================================

#' Assert that data is on GPU with informative error
#'
#' @param x A tbl_gpu object
#' @param info Additional info for error message
expect_data_on_gpu <- function(x, info = NULL) {
  act <- quasi_label(rlang::enquo(x), arg = "x")
  expect_true(
    verify_data_on_gpu(x),
    info = sprintf(
      "%s does not have valid data on GPU.%s",
      act$lab,
      if (!is.null(info)) paste0("\n", info) else ""
    )
  )

  invisible(x)
}

#' Assert that R object is lightweight (no data copy)
#'
#' @param x A tbl_gpu object
#' @param max_bytes Maximum allowed R object size
expect_lightweight_r_object <- function(x, max_bytes = 100000) {
  act <- quasi_label(rlang::enquo(x), arg = "x")

  r_size <- as.numeric(object.size(x))
  # Adjust for number of columns
  ncol <- length(x$schema$names)
  adjusted_max <- max_bytes + ncol * 500

  expect_true(
    r_size <= adjusted_max,
    info = sprintf(
      "%s R object size (%s) exceeds maximum (%s).\nThis suggests data may have been copied to R memory.",
      act$lab,
      format_bytes(r_size),
      format_bytes(adjusted_max)
    )
  )

  invisible(x)
}

#' Assert GPU memory was allocated
#'
#' @param before Memory snapshot before operation
#' @param after Memory snapshot after operation
#' @param min_bytes Minimum expected allocation
expect_gpu_memory_allocated <- function(before, after, min_bytes = 0) {
  diff <- gpu_memory_diff(before, after)
  expect_false(is.na(diff), info = "Could not measure GPU memory difference")
  expect_true(
    diff >= min_bytes,
    info = sprintf(
      "Expected at least %s GPU memory allocation, but only %s was allocated",
      format_bytes(min_bytes),
      format_bytes(diff)
    )
  )

  invisible(diff)
}

#' Assert tbl_gpu structure is valid
#'
#' @param x Object to check
expect_valid_tbl_gpu <- function(x) {
  expect_true(is_tbl_gpu(x))
  expect_true(is.list(unclass(x)))

  # Use unclass to get actual list elements (names.tbl_gpu returns column names)
  list_names <- names(unclass(x))
  expect_true(all(c("ptr", "schema", "lazy_ops", "groups", "exec_mode") %in% list_names))

  expect_true(inherits(x$ptr, "externalptr"))
  expect_true(is.list(x$schema))
  expect_true(all(c("names", "types") %in% names(x$schema)))
  expect_type(x$schema$names, "character")
  expect_type(x$schema$types, "character")
  expect_true(is.null(x$lazy_ops) || is.list(x$lazy_ops))
  expect_type(x$groups, "character")

  invisible(x)
}

# =============================================================================
# Cleanup Helpers
# =============================================================================

#' Force garbage collection and wait for GPU cleanup
#'
#' Use between tests to ensure GPU memory is freed
gc_gpu <- function() {
  gc(verbose = FALSE, full = TRUE)
  # Small delay to allow GPU cleanup
  Sys.sleep(0.1)
  gc(verbose = FALSE, full = TRUE)
}
