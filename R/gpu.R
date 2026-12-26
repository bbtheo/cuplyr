#' Check GPU availability
#'
#' Tests whether a CUDA-capable GPU is available and accessible.
#' This function is useful for conditional code that should only
#' run when GPU acceleration is possible.
#'
#' @return `TRUE` if a GPU is available and CUDA is properly configured,
#'   `FALSE` otherwise (also when a device is found but its memory can't be
#'   queried: a GPU you can't use counts as no GPU, and [gpu_details()] says
#'   why). Returns `FALSE` (not an error) if CUDA libraries
#'   are not found.
#'
#' @details
#' This function checks:
#' \enumerate{
#'   \item CUDA driver is loaded
#'   \item At least one CUDA device is present
#'   \item Device is accessible: its memory can be queried (this fails when
#'     another process has it in exclusive mode, or it is busy or out of memory)
#' }
#'
#' ## Testing switch
#' Setting the environment variable `CUPLYR_DISABLE_GPU` to `"true"` or `"1"`
#' (case-insensitive) makes `has_gpu()` return `FALSE` without asking the
#' device or loading the GPU backend, makes [gpu_details()] and [show_gpu()]
#' report no GPU, and makes the backend, when something else loads it, skip the
#' device query and the memory resource set-up. Any other value, or leaving it
#' unset, leaves the check on. The variable is read on every call. It exists to
#' test code, examples and vignettes as they run where no GPU is present. It
#' changes what cuplyr reports and skips the set-up; it does not stop GPU code
#' that you call directly.
#'
#' ## The GPU backend
#' Attaching cuplyr (`library(cuplyr)`) loads the GPU backend, unless the
#' switch above is on. Loading only its namespace (`cuplyr::`,
#' `loadNamespace()`) loads no native code; then the first call that needs the
#' GPU (`has_gpu()` is one, unless the switch above is on) loads the backend.
#' See [cuplyr_backend_info()] for which binding it uses and what each failure
#' says. When the backend is not installed or can't be loaded, `has_gpu()`
#' returns `FALSE` and raises no error and prints nothing; it loads nothing when
#' nothing is installed. After a runtime is installed with [cuplyr_install()]
#' the next call finds it, without restarting R.
#'
#' @seealso
#' \code{\link{gpu_details}} for detailed GPU information,
#' \code{\link{show_gpu}} for formatted GPU info display
#'
#' @export
#' @examples
#' if (has_gpu()) {
#'   message("GPU acceleration available!")
#'   gpu_df <- tbl_gpu(mtcars)
#' } else {
#'   message("No GPU found, using CPU")
#' }
has_gpu <- function() {
  if (gpu_disabled()) {
    return(FALSE)
  }
  tryCatch(gpu_is_available(), error = function(e) FALSE)
}

# TRUE when the CUPLYR_DISABLE_GPU testing switch is on ("true" or "1", any
# case). Read on every call and never cached, so a switch set after the package
# loaded is honoured; has_gpu(), gpu_details(), the backend set-up and .onAttach all ask it.
gpu_disabled <- function() {
  # useBytes: an invalid UTF-8 value must not make this (and so the backend set-up) fail
  grepl("^(true|1)$", Sys.getenv("CUPLYR_DISABLE_GPU", ""),
        ignore.case = TRUE, useBytes = TRUE)
}

#' Get detailed GPU information
#'
#' Retrieves comprehensive information about the available GPU including
#' device name, compute capability, memory capacity, and multiprocessor count.
#'
#' @return A named list with GPU details:
#' \describe{
#'   \item{available}{Logical: TRUE if GPU is available}
#'   \item{device_count}{Number of CUDA devices}
#'   \item{device_id}{ID of the current device (0-indexed)}
#'   \item{name}{GPU model name (e.g., "NVIDIA GeForce RTX 4090")}
#'   \item{compute_capability}{CUDA compute capability (e.g., "8.9")}
#'   \item{total_memory}{Total GPU memory in bytes}
#'   \item{free_memory}{Currently available GPU memory in bytes}
#'   \item{multiprocessors}{Number of streaming multiprocessors (SMs)}
#'   \item{error}{Only when a device was found but can't be queried: the CUDA
#'     error, as `"<error name>: <message>"`. No size fields come with it.}
#'   \item{backend_error}{Only when the GPU backend can't be loaded (no runtime
#'     installed, no NVIDIA driver, ...): why, and what to do, such as running
#'     [cuplyr_install()]. See [cuplyr_backend_info()].}
#' }
#'
#' If no GPU is available, returns `list(available = FALSE, device_count = 0)`.
#' The same happens when the `CUPLYR_DISABLE_GPU` testing switch is on, see
#' [has_gpu()]. If a device exists but can't be queried (exclusive mode, busy,
#' out of memory), it returns `available = FALSE`, the `device_count` and the
#' `error`.
#'
#' @details
#' ## Compute capability
#' The compute capability indicates the GPU architecture and supported features:
#' \itemize{
#'   \item 7.0 - Volta (V100): not supported (CUDA 13 has no Volta code; a
#'     binding built from source against CUDA 12 is not refused, but untested)
#'   \item 7.5 - Turing (T4, RTX 20 series): the oldest supported
#'   \item 8.x - Ampere (A100, RTX 30 series)
#'   \item 8.9 - Ada Lovelace (RTX 40 series)
#'   \item 9.x - Hopper (H100)
#'   \item 10.x+ - Blackwell and newer
#' }
#'
#' ## Memory
#' The `free_memory` value reflects memory available at the time of the call.
#' Other applications or CUDA contexts may be using GPU memory. It is a
#' device-level number: memory that cuplyr's memory resource holds (see
#' [gpu_memory_state()]) counts as used, whether or not a table occupies it.
#'
#' @seealso
#' \code{\link{has_gpu}} for simple availability check,
#' \code{\link{show_gpu}} for formatted display
#'
#' @export
#' @examples
#' info <- gpu_details()
#' if (info$available) {
#'   cat("GPU:", info$name, "\n")
#'   cat("Memory:", round(info$total_memory / 1e9, 1), "GB\n")
#'   cat("Compute:", info$compute_capability, "\n")
#' }
gpu_details <- function() {
  if (gpu_disabled()) {
    return(list(available = FALSE, device_count = 0L))
  }
  tryCatch(gpu_info(), error = function(e) {
    out <- list(available = FALSE)
    # no GPU backend to ask (not installed, no driver, ...): the loader's reason
    if (inherits(e, "cuplyr_binding_error")) {
      out$backend_error <- conditionMessage(e)
    }
    out
  })
}

#' Display GPU information
#'
#' Prints formatted information about the available GPU to the console.
#' Useful for verifying GPU setup and checking available resources.
#'
#' @return Invisibly returns the GPU info list (same as [gpu_details()]).
#'
#' @details
#' Output includes:
#' \itemize{
#'   \item Device name and compute capability
#'   \item Total, free, and used memory (device level: includes the memory
#'     cuplyr's memory resource holds, see [gpu_memory_state()])
#'   \item Number of streaming multiprocessors
#' }
#'
#' @seealso
#' \code{\link{has_gpu}} for availability check,
#' \code{\link{gpu_details}} for programmatic access
#'
#' @export
#' @examples
#' show_gpu()
show_gpu <- function() {
  info <- gpu_details()

  if (isTRUE(info$available)) {
    total_gb <- round(info$total_memory / 1e9, 1)
    free_gb <- round(info$free_memory / 1e9, 1)
    used_gb <- round((info$total_memory - info$free_memory) / 1e9, 1)

    cat("GPU Information\n")
    cat(strrep("-", 40), "\n")
    cat("Device:      ", info$name, "\n")
    cat("Compute:     ", info$compute_capability, "\n")
    cat("Memory:      ", total_gb, "GB total\n")
    cat("             ", free_gb, "GB free\n")
    cat("             ", used_gb, "GB used\n")
    cat("SMs:         ", info$multiprocessors, "\n")
  } else {
    cat("No GPU available\n")
    if (is.character(info$error) && length(info$error) == 1L) {
      cat("\nThe device could not be queried:", info$error, "\n")
    }
    if (is.character(info$backend_error) && length(info$backend_error) == 1L) {
      # the backend that would ask the device is missing: the loader names the fix
      cat("\nThe GPU backend could not be loaded:", info$backend_error, "\n")
    } else if (is.character(info$error) && length(info$error) == 1L) {
      cat("\nA device exists but can't be used. Possible reasons:\n")
      cat("- GPU in use by another process (exclusive mode)\n")
      cat("- GPU in a bad state or out of memory\n")
    } else {
      cat("\nPossible reasons:\n")
      cat("- No NVIDIA GPU installed\n")
      cat("- CUDA drivers not installed\n")
      cat("- GPU in use by another process (exclusive mode)\n")
    }
  }

  invisible(info)
}
