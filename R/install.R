#' Install cuplyr from source (defunct)
#'
#' @description
#' `r lifecycle::badge("defunct")`
#'
#' `install_cuplyr()` is defunct as of cuplyr 0.3.0: it stops with an error
#' whatever its arguments, before it does anything. Install the package with
#' `install.packages("cuplyr")` and then run [cuplyr_install()], which
#' downloads the GPU runtime and needs no compiler. To build the binding
#' against your own RAPIDS, use `cuplyr_install(source = TRUE, prefix = ...)`;
#' it replaces `method` and `configure_args` here. `repo` and `ref` have no
#' counterpart: to get another version of cuplyr, install that version of the
#' package (from GitHub, say) and run `cuplyr_install()`.
#'
#' @param method,repo,ref,conda_prefix,configure_args,dry_run,verbose Ignored.
#'
#' @return Does not return; always an error.
#'
#' @seealso [cuplyr_install()] (the replacement), [check_deps()] for dependency
#'   checking, [verify_installation()] for post-install verification,
#'   [diagnostics()] for troubleshooting
#'
#' @export
install_cuplyr <- function(
  method = c("auto", "pixi", "conda", "system"),
  repo = NULL,
  ref = "main",
  conda_prefix = NULL,
  configure_args = character(),
  dry_run = FALSE,
  verbose = FALSE
) {
  lifecycle::deprecate_stop(
    "0.3.0", "install_cuplyr()", "cuplyr_install()",
    details = c(
      "Install the package with `install.packages(\"cuplyr\")`, then run `cuplyr_install()`.",
      "To build the binding against your own RAPIDS, use `cuplyr_install(source = TRUE, prefix = ...)` (it replaces `method` and `configure_args`).",
      "`repo` and `ref` have no counterpart: to get another version of cuplyr, install that version of the package and run `cuplyr_install()`."
    )
  )
}

#' Detect the runtime environment (defunct)
#'
#' @description
#' `r lifecycle::badge("defunct")`
#'
#' `detect_environment()` is defunct as of cuplyr 0.3.0: it stops with an error
#' whatever its arguments. It has no replacement: [cuplyr_install()] and the
#' binding loader need no environment-specific setup, and
#' [cuplyr_backend_info()] reports what is installed.
#'
#' @param override Ignored.
#'
#' @return Does not return; always an error.
#'
#' @export
detect_environment <- function(override = Sys.getenv("CUPLYR_ENV")) {
  lifecycle::deprecate_stop(
    "0.3.0", "detect_environment()",
    details = "`cuplyr_install()` and the loader need no environment-specific setup; `cuplyr_backend_info()` reports what is installed."
  )
}

#' Diagnose dynamic linker configuration for cuplyr (defunct)
#'
#' @description
#' `r lifecycle::badge("defunct")`
#'
#' `diagnose_loader()` is defunct as of cuplyr 0.3.0: it stops with an error
#' whatever its arguments. Use [cuplyr_backend_info()] to see which GPU binding
#' is loaded and why one is not, and [cuplyr_runtime_audit()] to check the
#' managed runtime.
#'
#' @param verbose Ignored.
#'
#' @return Does not return; always an error.
#'
#' @export
diagnose_loader <- function(verbose = FALSE) {
  lifecycle::deprecate_stop(
    "0.3.0", "diagnose_loader()", "cuplyr_backend_info()",
    details = "`cuplyr_runtime_audit()` checks the managed runtime."
  )
}
