# Loud errors for tidyr's generics on a tbl_gpu. tidyr registers methods for
# data frames only, so without these a verb fails with "no applicable method"
# and tidyr::replace_na() (whose default method treats the table as a vector)
# returns the table unchanged. tidyr stays in Suggests: the methods are
# registered when tidyr loads. No method evaluates an argument or runs a plan;
# the formals match each generic's, up to `...`, for the S3 consistency check.
# Running tidyr on collected data and uploading the result is a possible
# follow-up.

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
  unsupported_tidyr("pivot_longer", "use `collect()` first.")
}

#' @exportS3Method tidyr::pivot_wider
pivot_wider.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("pivot_wider", "use `collect()` first.")
}

#' @exportS3Method tidyr::drop_na
drop_na.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("drop_na", "use `filter(!is.na(x), ...)` to drop rows with missing values on the GPU (`na.omit()` for every column), or `collect()` first.")
}

#' @exportS3Method tidyr::drop_na_
drop_na_.tbl_gpu <- function(data, vars) {
  unsupported_tidyr("drop_na_", "use `filter(!is.na(x), ...)` to drop rows with missing values on the GPU (`na.omit()` for every column), or `collect()` first.")
}

#' @exportS3Method tidyr::replace_na
replace_na.tbl_gpu <- function(data, replace, ...) {
  unsupported_tidyr("replace_na", "use `mutate()` with `coalesce()` on the GPU (or `tidyr::replace_na()` on a column inside `mutate()`), or `collect()` first.")
}

#' @exportS3Method tidyr::fill
fill.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("fill", "use `collect()` first.")
}

#' @exportS3Method tidyr::fill_
fill_.tbl_gpu <- function(data, fill_cols, .direction = c("down", "up")) {
  unsupported_tidyr("fill_", "use `collect()` first.")
}

#' @exportS3Method tidyr::unite
unite.tbl_gpu <- function(data, col, ...) {
  unsupported_tidyr("unite", "use `mutate()` with `paste()` on the GPU, or `collect()` first.")
}

#' @exportS3Method tidyr::unite_
unite_.tbl_gpu <- function(data, col, from, sep = "_", remove = TRUE) {
  unsupported_tidyr("unite_", "use `mutate()` with `paste()` on the GPU, or `collect()` first.")
}

#' @exportS3Method tidyr::separate
separate.tbl_gpu <- function(data, col, into, sep = "[^[:alnum:]]+", remove = TRUE, convert = FALSE, extra = "warn", fill = "warn", ...) {
  unsupported_tidyr("separate", "use `collect()` first.")
}

#' @exportS3Method tidyr::separate_
separate_.tbl_gpu <- function(data, col, into, sep = "[^[:alnum:]]+", remove = TRUE, convert = FALSE, extra = "warn", fill = "warn", ...) {
  unsupported_tidyr("separate_", "use `collect()` first.")
}

#' @exportS3Method tidyr::extract
extract.tbl_gpu <- function(data, col, into, regex = "([[:alnum:]]+)", remove = TRUE, convert = FALSE, ...) {
  unsupported_tidyr("extract", "use `collect()` first.")
}

#' @exportS3Method tidyr::extract_
extract_.tbl_gpu <- function(data, col, into, regex = "([[:alnum:]]+)", remove = TRUE, convert = FALSE, ...) {
  unsupported_tidyr("extract_", "use `collect()` first.")
}

#' @exportS3Method tidyr::separate_rows
separate_rows.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("separate_rows", "use `collect()` first.")
}

#' @exportS3Method tidyr::separate_rows_
separate_rows_.tbl_gpu <- function(data, cols, sep = "[^[:alnum:].]+", convert = FALSE) {
  unsupported_tidyr("separate_rows_", "use `collect()` first.")
}

#' @exportS3Method tidyr::complete
complete.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("complete", "use `collect()` first.")
}

#' @exportS3Method tidyr::complete_
complete_.tbl_gpu <- function(data, cols, fill = list(), ...) {
  unsupported_tidyr("complete_", "use `collect()` first.")
}

#' @exportS3Method tidyr::expand
expand.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("expand", "use `collect()` first.")
}

#' @exportS3Method tidyr::expand_
expand_.tbl_gpu <- function(data, dots, ...) {
  unsupported_tidyr("expand_", "use `collect()` first.")
}

#' @exportS3Method tidyr::nest
nest.tbl_gpu <- function(.data, ...) {
  unsupported_tidyr("nest", "use `nest_by()` or `group_nest()`, or `collect()` first.")
}

#' @exportS3Method tidyr::nest_legacy
nest_legacy.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("nest_legacy", "use `nest_by()` or `group_nest()`, or `collect()` first.")
}

#' @exportS3Method tidyr::unnest
unnest.tbl_gpu <- function(data, cols, ...) {
  unsupported_tidyr("unnest", "use `collect()` first.")
}

#' @exportS3Method tidyr::unnest_legacy
unnest_legacy.tbl_gpu <- function(data, ...) {
  unsupported_tidyr("unnest_legacy", "use `collect()` first.")
}

#' @exportS3Method tidyr::uncount
uncount.tbl_gpu <- function(data, weights, ...) {
  unsupported_tidyr("uncount", "use `collect()` first.")
}

#' @exportS3Method tidyr::gather
gather.tbl_gpu <- function(data, key = "key", value = "value", ...) {
  unsupported_tidyr("gather", "use `collect()` first.")
}

#' @exportS3Method tidyr::gather_
gather_.tbl_gpu <- function(data, key_col, value_col, gather_cols, na.rm = FALSE, convert = FALSE, factor_key = FALSE) {
  unsupported_tidyr("gather_", "use `collect()` first.")
}

#' @exportS3Method tidyr::spread
spread.tbl_gpu <- function(data, key, value, fill = NA, convert = FALSE, drop = TRUE, sep = NULL) {
  unsupported_tidyr("spread", "use `collect()` first.")
}

#' @exportS3Method tidyr::spread_
spread_.tbl_gpu <- function(data, key_col, value_col, fill = NA, convert = FALSE, drop = TRUE, sep = NULL) {
  unsupported_tidyr("spread_", "use `collect()` first.")
}
