# relocate(): a select node, plus a rename node when the selection renames
# (`relocate(df, a = x)`), as select(). eval_relocate_dplyr() is a
# copy of dplyr's eval_relocate(), so the semantics are dplyr's.

#' Reorder columns of a GPU table
#'
#' Moves columns of a GPU table to a new position, similar to
#' `dplyr::relocate()`. The reorder runs on the GPU as a column selection,
#' like [select.tbl_gpu()]; a rename (`relocate(df, a = x)`) only changes the
#' column names, like [rename.tbl_gpu()]. Like `select()` and `rename()`,
#' `relocate()` shares the input's columns: it allocates no new column data.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Columns to move (tidyselect syntax; may include `new = old`
#'   renames).
#' @param .before,.after Destination, as a tidyselect specification of an
#'   existing column; the selected columns are placed immediately before/
#'   after it. At most one of `.before`/`.after` may be supplied; if
#'   neither is given, selected columns move to the front.
#'
#' @return A `tbl_gpu` object with columns reordered (and any requested
#'   columns renamed).
#'
#' @export
#' @importFrom dplyr relocate
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#'
#' result <- gpu_mtcars |>
#'   relocate(hp, .after = mpg) |>
#'   collect()
relocate.tbl_gpu <- function(.data, ..., .before = NULL, .after = NULL) {
  before_quo <- rlang::enquo(.before)
  after_quo <- rlang::enquo(.after)

  schema <- current_schema(.data)

  quos <- rlang::enquos(...)
  call <- rlang::current_env()
  sel <- resolve_selection(
    .data, schema, c(as.list(quos), list(before_quo, after_quo)), "relocate",
    function(data) {
      eval_relocate_dplyr(
        expr = rlang::expr(c(!!!quos)), data = data,
        before = before_quo, after = after_quo,
        before_arg = ".before", after_arg = ".after", error_call = call
      )
    }
  )
  loc <- sel$loc
  .data <- sel$data

  if (length(schema$names) == 0L) {
    # nothing to move; the selection above was still validated
    return(.data)
  }

  out <- push_select_rename(.data, schema$names, loc)

  if (length(.subset2(.data, "groups")) > 0L) {
    out <- set_groups_by_position(out, .data, loc, schema$names)
  }
  if (is_rowwise_gpu(.data) && !is_rowwise_gpu(out)) {
    out <- rowwise_mark(out, character())  # (a rowwise table with duplicated names, no vars)
  }
  rowwise_column_order(out)
}
