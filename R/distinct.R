#' Keep distinct rows
#'
#' `distinct()` keeps the first row of each distinct combination of values,
#' in their original order, as `dplyr::distinct()` does. It runs on the GPU.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Optional variables to use when determining uniqueness. When
#'   every dot is an unnamed column reference (`distinct(df, x, .data$y)`) the
#'   keys are those columns, looked up by name without evaluating anything.
#'   When any dot is named or computed (`distinct(df, z = x + 1)`), the
#'   computed keys are added as in [mutate.tbl_gpu()] before the duplicates
#'   are dropped; a key expression the GPU can't compute runs the whole call
#'   in dplyr on the CPU. If omitted, uniqueness is determined using all
#'   columns.
#' @param .keep_all If `TRUE`, keeps all columns (in their original order,
#'   with any newly computed key columns appended at the end, as `mutate()`
#'   adds them). If `FALSE` (the default), only the columns used for the
#'   uniqueness check are kept, in the order given in `...`.
#'
#' @return A `tbl_gpu` object with duplicate rows removed.
#'
#' @details
#' ## Column selection and order
#' With no `...`, every column is the key and every column is kept
#' (`.keep_all` makes no difference then).
#' With `...`, the output's columns (when `.keep_all = FALSE`) are exactly
#' the `...` expressions, in the order given: `distinct(df, y, x)` returns
#' columns `y, x`, not `x, y`.
#'
#' ## Grouped tables
#' If `.data` is grouped, the grouping columns are always part of the key
#' and always appear in the result, even if not named in `...`: as in dplyr,
#' grouping columns missing from `...` come first, ahead of the `...`
#' columns (a grouping column already in `...` keeps its position). The
#' result keeps the grouping of `.data`.
#'
#' ## NA and NaN
#' Two `NA` key values are equal (one `NA` row survives), and so are two
#' `NaN` key values, as in `dplyr::distinct()`.
#'
#' @seealso
#' \code{\link{mutate.tbl_gpu}} for creating new columns,
#' \code{\link{group_by.tbl_gpu}} for grouping,
#' \code{\link{collect.tbl_gpu}} for retrieving results
#'
#' @export
#' @importFrom dplyr distinct
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#'
#' # All columns as key, original row order preserved
#' result <- gpu_mtcars |> distinct() |> collect()
#'
#' # Key on specific columns, only those columns in the result
#' result <- gpu_mtcars |> distinct(cyl, gear) |> collect()
#'
#' # Key on specific columns, but keep every column (first row per key)
#' result <- gpu_mtcars |> distinct(cyl, .keep_all = TRUE) |> collect()
distinct.tbl_gpu <- function(.data, ..., .keep_all = FALSE) {
  if (!is.null(.subset2(.data, "col_attrs")) && col_names_move(.data)) {
    return(rowwise_cpu(.data, "distinct", reason = col_names_reason(.data)))
  }
  if (is_rowwise_gpu(.data)) {
    return(rowwise_cpu(.data, "distinct"))
  }
  dots <- rlang::enquos(...)
  orig_dots <- dots
  group_vars <- .subset2(.data, "groups")

  if (length(dots) == 0) {
    # (every column is the key, so `.keep_all` changes nothing)
    schema <- current_schema(.data)
    if (length(schema$names) == 0L) {
      # every row of a zero-column table is the same row
      return(zero_column_result(.data, "distinct",
                                n = min(zero_column_nrow(.data, "distinct"), 1L)))
    }
    node <- ast_distinct(input_node(.data), schema$names, keep_all = TRUE,
                         key_positions = distinct_key_positions(schema$names, schema$names))
    return(push_op(.data, node))
  }

  # dplyr's branch is decided over every dot, a NULL (not a variable
  # reference) included; NULL dots are then dropped after the "no dots" check
  # above, as in dplyr.
  needs_mutate <- dots_need_mutate(dots)
  dots <- dots[!vapply(dots, rlang::quo_is_null, logical(1))]
  if (length(dots) == 0) {
    # dplyr runs these through mutate(), which refuses duplicated names
    check_unique_input_names(.data)
    # Only the grouping columns are keys.
    if (length(group_vars) > 0L) {
      if (isTRUE(.keep_all)) {
        return(distinct_fallback(.data, orig_dots, .keep_all,
                                 reason = "`.keep_all = TRUE` with only the grouping columns as keys is dplyr's."))
      }
      node <- ast_distinct(input_node(.data), group_vars, keep_all = FALSE)
      return(push_op(.data, node))
    }
    if (isTRUE(.keep_all)) {
      return(distinct_fallback(.data, orig_dots, .keep_all,
                               reason = "`.keep_all = TRUE` with only NULL keys is dplyr's."))
    }
    return(zero_column_result(.data, "distinct",
                              n = min(zero_column_nrow(.data, "distinct"), 1L)))
  }

  # A call whose head resolves to a function of the user's rather than the
  # native op (a local `abs()`) is dplyr's to run, whole.
  shadowed <- shadow_screen_text(dots)
  if (!is.null(shadowed)) {
    return(distinct_fallback(.data, orig_dots, .keep_all, reason = shadowed))
  }
  # (the reasons the key parses record for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)

  # dplyr's two branches (distinct_prepare() -> add_computed_columns()): when
  # every dot is an unnamed variable reference (`x`, `.data$x`,
  # `.data[["x"]]`) the keys are the columns called as_label(dot), nothing is
  # evaluated, and a name the table lacks is an error (an environment variable
  # is not a column). Otherwise every dot is evaluated like mutate()'s.
  if (!needs_mutate) {
    schema <- current_schema(.data)
    labels <- variable_reference_names(dots, schema, distinct = TRUE)
    key_cols <- unique(c(set_diff(group_vars, labels), labels))
    node <- ast_distinct(input_node(.data), key_cols, keep_all = .keep_all,
                         key_positions = distinct_key_positions(key_cols, schema$names))
    return(push_op(.data, node))
  }

  keyed <- compute_key_dots(
    .data, dots, verb = "distinct",
    factor_reason = "a factor key outside the places the GPU handles is resolved through its labels by dplyr.",
    window_reason = "the computed keys could not be built on the GPU.",
    screen_named = TRUE
  )
  if (is.null(keyed)) {
    return(distinct_fallback(
      .data, orig_dots, .keep_all,
      reason = fallback_failed_reason(orig_dots, "a key has a form the GPU engine does not support.")
    ))
  }
  .data <- keyed$data

  # The group columns are always keys: one missing from `...` comes first, one
  # named there keeps its position.
  key_cols <- unique(c(set_diff(group_vars, keyed$names), keyed$names))
  node <- ast_distinct(input_node(.data), key_cols, keep_all = .keep_all,
                       key_positions = distinct_key_positions(key_cols, current_schema(.data)$names))
  push_op(.data, node)
}

# Key positions for a distinct node over a table named `names`: `NULL` (key by
# name) unless the names are duplicated. Then an all-columns key is every
# position, and a bare-name key is its first match, which is the column
# dplyr's own distinct(dd, x) keys on. (A computed key went through mutate(),
# which already refused the table.)
distinct_key_positions <- function(key_cols, names) {
  if (!anyDuplicated(names)) {
    return(NULL)
  }
  if (identical(key_cols, names)) seq_along(names) else match(key_cols, names)
}

# Whole-call CPU fallback with the user's original dots.
distinct_fallback <- function(.data, dots, .keep_all, reason) {
  gpu_fallback("distinct", .data, function(tbl) {
    dplyr::distinct(tbl, !!!dots, .keep_all = .keep_all)
  }, reason = reason)
}

#' Unique rows of a GPU table
#'
#' `unique(x)` is `distinct(x)`: duplicate rows over all columns are dropped.
#'
#' @param x A `tbl_gpu` object.
#' @param incomparables Only `FALSE`, as in `unique.data.frame()`.
#' @param ... Only `fromLast = FALSE` is supported (a GPU `distinct()` keeps
#'   the first occurrence); `fromLast = TRUE` and other arguments are errors
#'   rather than silently ignored.
#' @return A `tbl_gpu` with duplicate rows removed (groups are kept).
#' @export
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_df <- tbl_gpu(data.frame(x = c(1, 1, 2), y = c("a", "a", "b")))
#' unique(gpu_df) |> collect()
unique.tbl_gpu <- function(x, incomparables = FALSE, ...) {
  if (!isFALSE(incomparables)) {
    stop("`incomparables` is not supported for tbl_gpu; use `FALSE`.", call. = FALSE)
  }
  args <- list(...)
  from_last <- args[["fromLast"]]
  args[["fromLast"]] <- NULL
  if (length(args) > 0L) {
    stop("`unique()` on a tbl_gpu only supports `fromLast = FALSE`; other arguments are not supported.",
         call. = FALSE)
  }
  if (!is.null(from_last) && !isFALSE(from_last)) {
    stop("`fromLast = TRUE` is not supported for tbl_gpu.", call. = FALSE)
  }
  dplyr::distinct(x)
}
