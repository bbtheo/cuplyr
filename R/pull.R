# pull(): a terminal verb, so it has no AST node. As in dplyr, `var` and `name` go
# through tidyselect::vars_pull(), whose data mask maps each name to its POSITION
# (`pull(df, x + 1)` is the column after x), and grouping is ignored.

#' Pull a single column from a GPU table
#'
#' Extracts one column as a plain R vector, similar to `dplyr::pull()`.
#' Materializes any pending lazy operations first via [compute()], then
#' [collect()]s the table and picks out the requested column.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param var A variable, as a name, position (positive or negative,
#'   counting from the end), or expression evaluated against column
#'   *positions* (see `dplyr::pull()`'s own contract). Defaults to the
#'   last column.
#' @param name An optional column (by the same rules as `var`) whose
#'   values become the names of the returned vector.
#' @param ... Not used; for extensibility, must be empty.
#'
#' @return A plain R vector (not a `tbl_gpu`), named if `name` was
#'   supplied. Grouping (if any) is ignored, matching `dplyr::pull()`.
#'
#' @export
#' @importFrom dplyr pull
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#' gpu_mtcars |> pull(mpg)
pull.tbl_gpu <- function(.data, var = -1, name = NULL, ...) {
  var_quo <- rlang::enquo(var)
  name_quo <- rlang::enquo(name)
  if (anyDuplicated(.data$schema$names) > 0L) {
    # dplyr: tidyselect's vars_pull() refuses them (`[[` by name would take the
    # first of the same-named columns)
    rlang::abort("`data` must be uniquely named but has duplicate columns.")
  }

  materialized <- if (has_pending_ops(.data)) compute(.data) else .data
  schema <- materialized$schema

  var_name <- rlang::inject(tidyselect::vars_pull(schema$names, !!var_quo))

  # Only the pulled column(s) are collected: another column that R cannot hold
  # must not make pull() fail.
  values <- fetch_column(materialized, match(var_name, schema$names))

  if (rlang::quo_is_null(name_quo)) {
    return(values)
  }

  name_col <- rlang::inject(tidyselect::vars_pull(schema$names, !!name_quo))
  stats::setNames(values, as.character(fetch_column(materialized, match(name_col, schema$names))))
}
