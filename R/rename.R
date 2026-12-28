# rename()/rename_with(): one ast_rename node, no GPU work (column names live in
# the R-side schema).

# Raise dplyr's "Names must be unique." when the full (renamed + untouched) name
# vector has a duplicate. tidyselect only catches collisions among the renamed
# dots, not with an un-renamed column; a same-call swap (`x = y, y = x`) is valid.
check_rename_unique <- function(names) {
  vctrs::vec_as_names(names, repair = "check_unique")
  invisible(NULL)
}

#' Rename columns of a GPU table
#'
#' Renames columns of a GPU table, similar to `dplyr::rename()`. Runs
#' entirely as a schema-only operation -- no GPU work at all, since column
#' names are R-side metadata, never part of the underlying GPU table data.
#'
#' Like [select.tbl_gpu()] and [relocate.tbl_gpu()], `rename()` shares the
#' input's columns: it allocates no new column data.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Use `new_name = old_name` to rename columns. Supports
#'   tidyselect renaming helpers, e.g. `rename(df, all_of(c(a = "x")))`.
#'
#' @return A `tbl_gpu` object with the requested columns renamed. Column
#'   order, data, and types are unchanged. If `.data` is grouped and a
#'   group column is renamed, `group_vars()` reflects the new name.
#'
#' @details
#' Renaming a column to a name already used by a different, un-renamed
#' column errors, matching `dplyr::rename()`. A same-call swap (e.g.
#' `rename(df, x = y, y = x)`) is valid, since both original names are
#' replaced at once.
#'
#' @export
#' @importFrom dplyr rename
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#'
#' result <- gpu_mtcars |>
#'   rename(miles_per_gallon = mpg) |>
#'   collect()
rename.tbl_gpu <- function(.data, ...) {
  schema <- current_schema(.data)

  quos <- rlang::enquos(...)
  call <- rlang::current_env()
  sel <- resolve_selection(.data, schema, quos, "rename", function(data) {
    tidyselect::eval_rename(rlang::expr(c(!!!quos)), data, error_call = call)
  })
  loc <- sel$loc
  .data <- sel$data

  if (length(loc) == 0) {
    # (a rename node would only block lazy optimization for nothing)
    return(.data)
  }

  old_names <- schema$names[loc]
  new_names <- names(loc)

  full_names <- schema$names
  full_names[loc] <- new_names
  check_rename_unique(full_names)

  node <- ast_rename(input_node(.data), old_names, new_names,
                     positions = rename_positions(schema$names, loc))
  push_op(.data, node)
}

# Positions a rename node must use, or `NULL` for the by-name rule: only a table
# with duplicated names needs them.
rename_positions <- function(names, loc) {
  if (anyDuplicated(names) > 0L) unname(loc) else NULL
}

#' Rename columns of a GPU table with a function
#'
#' Renames columns of a GPU table by applying a function to their names,
#' similar to `dplyr::rename_with()`. Runs entirely as a schema-only
#' operation, like [rename.tbl_gpu()].
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param .fn A function (or one-sided formula, e.g. `~ paste0(.x, "_2")`)
#'   applied once to the character vector of selected (old) names; must
#'   return a character vector of the same length.
#' @param .cols Tidyselect specification of which columns to rename
#'   (default: all columns). Does not itself support renaming.
#' @param ... Additional arguments passed to `.fn`.
#'
#' @return A `tbl_gpu` object with the selected columns renamed via `.fn`.
#'   Column order, data, and types are unchanged.
#'
#' @export
#' @importFrom dplyr rename_with
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#'
#' result <- gpu_mtcars |>
#'   rename_with(toupper) |>
#'   collect()
rename_with.tbl_gpu <- function(.data, .fn, .cols = dplyr::everything(), ...) {
  cols_quo <- rlang::enquo(.cols)
  fn <- rlang::as_function(.fn)

  schema <- current_schema(.data)

  call <- rlang::current_env()
  resolved <- resolve_selection(.data, schema, cols_quo, "rename_with", function(data) {
    tidyselect::eval_select(cols_quo, data, allow_rename = FALSE, error_call = call)
  })
  sel <- resolved$loc
  .data <- resolved$data
  old_names <- schema$names[sel]

  new_names <- fn(old_names, ...)
  if (!is.character(new_names)) {
    stop("`.fn` must return a character vector, not ", class(new_names)[1],
         ".", call. = FALSE)
  }
  if (length(new_names) != length(old_names)) {
    stop("`.fn` must return a vector of length ", length(old_names),
         ", not ", length(new_names), ".", call. = FALSE)
  }

  full_names <- schema$names
  full_names[sel] <- new_names
  check_rename_unique(full_names)

  if (length(sel) == 0 || identical(old_names, new_names)) {
    return(.data)
  }

  node <- ast_rename(input_node(.data), old_names, new_names,
                     positions = rename_positions(schema$names, sel))
  push_op(.data, node)
}
