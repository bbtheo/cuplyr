# Loud errors for tidyr's generics on a tbl_gpu. tidyr registers methods for
# data frames only, so without these a verb fails with "no applicable method"
# and tidyr::replace_na() (whose default method treats the table as a vector)
# returns the table unchanged. tidyr stays in Suggests: the methods are
# registered when tidyr loads. No method evaluates an argument or runs a plan;
# the formals match each generic's, up to `...`, for the S3 consistency check.
# Running tidyr on collected data and uploading the result is a possible
# follow-up.

# Hints shared by a verb and its underscore twin. Every other verb uses the
# default hint of unsupported_tidyr().
tidyr_hints <- list(
  drop_na = "use `filter(!is.na(x), ...)` to drop rows with missing values on the GPU (`na.omit()` for every column), or `collect()` first.",
  unite = "use `mutate()` with `paste()` on the GPU, or `collect()` first.",
  nest = "use `nest_by()` or `group_nest()` (they run on the CPU), or `collect()` first."
)

unsupported_tidyr <- function(fn, hint = "use `collect()` first.",
                              call = rlang::caller_env()) {
  rlang::abort(
    paste0("`", fn, "()` is not supported on a tbl_gpu; ", hint),
    class = c("cuplyr_error_unsupported_tidyr", "cuplyr_error_unsupported_generic"),
    call = call
  )
}

#' @exportS3Method tidyr::pivot_longer
pivot_longer.tbl_gpu <- function(data, cols, ...) {
  unsupported_tidyr("pivot_longer")
}

#' @exportS3Method tidyr::pivot_wider
pivot_wider.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("pivot_wider")
}

#' @exportS3Method tidyr::drop_na
drop_na.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("drop_na", tidyr_hints$drop_na)
}

#' @exportS3Method tidyr::drop_na_
drop_na_.tbl_gpu <- function(data, vars) {
  unsupported_tidyr("drop_na_", tidyr_hints$drop_na)
}

#' @exportS3Method tidyr::replace_na
replace_na.tbl_gpu <- function(data, replace, ...) {
  unsupported_tidyr("replace_na", "use `mutate()` with `coalesce()` on the GPU, or `collect()` first.")
}

#' @exportS3Method tidyr::fill
fill.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("fill")
}

#' @exportS3Method tidyr::fill_
fill_.tbl_gpu <- function(data, fill_cols, .direction = c("down", "up")) {
  unsupported_tidyr("fill_")
}

#' @exportS3Method tidyr::unite
unite.tbl_gpu <- function(data, col, ...) {
  unsupported_tidyr("unite", tidyr_hints$unite)
}

#' @exportS3Method tidyr::unite_
unite_.tbl_gpu <- function(data, col, from, sep = "_", remove = TRUE) {
  unsupported_tidyr("unite_", tidyr_hints$unite)
}

#' @exportS3Method tidyr::separate
separate.tbl_gpu <- function(data, col, into, sep = "[^[:alnum:]]+", remove = TRUE, convert = FALSE, extra = "warn", fill = "warn", ...) {
  unsupported_tidyr("separate")
}

#' @exportS3Method tidyr::separate_
separate_.tbl_gpu <- function(data, col, into, sep = "[^[:alnum:]]+", remove = TRUE, convert = FALSE, extra = "warn", fill = "warn", ...) {
  unsupported_tidyr("separate_")
}

#' @exportS3Method tidyr::extract
extract.tbl_gpu <- function(data, col, into, regex = "([[:alnum:]]+)", remove = TRUE, convert = FALSE, ...) {
  unsupported_tidyr("extract")
}

#' @exportS3Method tidyr::extract_
extract_.tbl_gpu <- function(data, col, into, regex = "([[:alnum:]]+)", remove = TRUE, convert = FALSE, ...) {
  unsupported_tidyr("extract_")
}

#' @exportS3Method tidyr::separate_rows
separate_rows.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("separate_rows")
}

#' @exportS3Method tidyr::separate_rows_
separate_rows_.tbl_gpu <- function(data, cols, sep = "[^[:alnum:].]+", convert = FALSE) {
  unsupported_tidyr("separate_rows_")
}

#' @exportS3Method tidyr::complete
complete.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("complete")
}

#' @exportS3Method tidyr::complete_
complete_.tbl_gpu <- function(data, cols, fill = list(), ...) {
  unsupported_tidyr("complete_")
}

#' @exportS3Method tidyr::expand
expand.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("expand")
}

#' @exportS3Method tidyr::expand_
expand_.tbl_gpu <- function(data, dots, ...) {
  unsupported_tidyr("expand_")
}

#' @exportS3Method tidyr::nest
nest.tbl_gpu <- function(.data, ...) {
  unsupported_tidyr("nest", tidyr_hints$nest)
}

#' @exportS3Method tidyr::nest_legacy
nest_legacy.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("nest_legacy", tidyr_hints$nest)
}

#' @exportS3Method tidyr::unnest
unnest.tbl_gpu <- function(data, cols, ...) {
  unsupported_tidyr("unnest")
}

#' @exportS3Method tidyr::unnest_legacy
unnest_legacy.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("unnest_legacy")
}

#' @exportS3Method tidyr::uncount
uncount.tbl_gpu <- function(data, weights, ...) {
  unsupported_tidyr("uncount")
}

#' @exportS3Method tidyr::gather
gather.tbl_gpu <- function(data, key = "key", value = "value", ...) {
  unsupported_tidyr("gather")
}

#' @exportS3Method tidyr::gather_
gather_.tbl_gpu <- function(data, key_col, value_col, gather_cols, na.rm = FALSE, convert = FALSE, factor_key = FALSE) {
  unsupported_tidyr("gather_")
}

#' @exportS3Method tidyr::spread
spread.tbl_gpu <- function(data, key, value, fill = NA, convert = FALSE, drop = TRUE, sep = NULL) {
  unsupported_tidyr("spread")
}

#' @exportS3Method tidyr::spread_
spread_.tbl_gpu <- function(data, key_col, value_col, fill = NA, convert = FALSE, drop = TRUE, sep = NULL) {
  unsupported_tidyr("spread_")
}
