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
    # dplyr: "If omitted, will use all variables" -- this is already
    # equivalent to `.keep_all = TRUE` with every column as the key (dplyr
    # itself produces byte-identical output for both), so there is nothing
    # `.keep_all` could change here.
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

  # F77: a call whose head resolves to a function of the user's rather than the
  # native op (a local `abs()`) is dplyr's to run, whole.
  shadowed <- shadow_screen_text(dots)
  if (!is.null(shadowed)) {
    return(distinct_fallback(.data, orig_dots, .keep_all, reason = shadowed))
  }
  # (F88: the reasons the key parses record for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  # (#72: the warnings the computed keys' folds raise leave as dplyr's one
  # condition, below)
  fold_warn_begin()

  # dplyr's two branches (distinct_prepare() -> add_computed_columns()): when
  # every dot is an unnamed variable reference (`x`, `.data$x`,
  # `.data[["x"]]`) the keys are the columns called as_label(dot), nothing is
  # evaluated, and a name the table lacks is an error (an environment variable
  # is not a column). Otherwise every dot is evaluated like mutate()'s, an
  # unnamed one named by dot_label() (silently, unlike mutate()'s
  # auto_name_dots()).
  if (!needs_mutate) {
    schema <- current_schema(.data)
    labels <- variable_reference_names(dots, schema, distinct = TRUE)
    key_cols <- unique(c(set_diff(group_vars, labels), labels))
    node <- ast_distinct(input_node(.data), key_cols, keep_all = .keep_all,
                         key_positions = distinct_key_positions(key_cols, schema$names))
    return(push_op(.data, node))
  }
  dot_names <- names(dots)
  if (is.null(dot_names)) {
    dot_names <- rep("", length(dots))
  }
  # (the names the user gave, for an error in a key)
  user_names <- dot_names
  for (i in seq_along(dots)) {
    if (is.na(dot_names[i]) || dot_names[i] == "") {
      dot_names[i] <- dot_label(dots[[i]])
    }
  }
  names(dots) <- dot_names

  # Parse each dot through the same IR mutate() uses, accumulating a running
  # schema exactly like mutate.tbl_gpu() so a later dot could (in principle)
  # reference an earlier one's output. Some dot here is named or computed (an
  # all-reference call returned above). A dot that's nothing but a reference
  # to an existing column under its own name (the `x` of `distinct(df, x, z =
  # y + 1)`) contributes no mutate expression at all: it's already present in
  # the input schema, so there's nothing to compute. Only genuine renames
  # (`x = y`) or computed expressions (`z = x + 1`) need the mutate step.
  schema <- current_schema(.data)
  # (#74, narm_screen(): the loop below may give a key up after parsing it)
  impure <- narm_screen(dots, schema)
  if (!is.null(impure)) {
    return(distinct_fallback(.data, orig_dots, .keep_all, reason = impure))
  }
  expressions <- list()
  computed <- logical(length(dots))
  any_window <- FALSE
  frame <- environment()

  # (#72: a key's fold that warns is recorded for the verb's one condition,
  # R/fold-warn.R; a key the user did not name is shown without a name. The
  # collector reads `i` (and no `provenance` or `origin`) from this frame)
  fold_warn_dots(dots, labels = user_names)
  fold_warn_arm(frame)
  on.exit(fold_warn_disarm(), add = TRUE)
  for (i in seq_along(dots)) {
    new_name <- dot_names[i]
    expr <- dots[[i]]

    ir <- parse_key_ir(expr, schema, user_names[[i]], frame)

    # Not in the expression IR (a user function, a column-free call that only
    # works inside the data mask, ...): dplyr evaluates it, or raises its own
    # error. Same for a factor outside the places F18's rule allows
    # (ir_factor_rule()): dplyr resolves it through the labels.
    if (is.null(ir) || ir_factor_rule(ir, schema) == "cpu") {
      # (F88: the parse's cause; a factor key has its own)
      fallback_dot_failed(expr, if (is.null(ir)) fallback_cause_take() else {
        "a factor key outside the places the GPU handles is resolved through its labels by dplyr."
      })
      return(distinct_fallback(
        .data, orig_dots, .keep_all,
        reason = fallback_failed_reason(orig_dots, "a key has a form the GPU engine does not support.")
      ))
    }

    # (#74, narm_key_reason: no later key is parsed)
    if (ir_has_narm_minmax(ir)) {
      fallback_dot_failed(expr, narm_key_reason)
      return(distinct_fallback(
        .data, orig_dots, .keep_all,
        reason = fallback_failed_reason(orig_dots, narm_key_reason)
      ))
    }

    is_trivial_copy <- identical(ir$kind, "col") && identical(ir$name, new_name)

    if (!is_trivial_copy) {
      step <- make_mutate_expr(new_name, ir, schema)
      expressions <- c(expressions, list(step))
      schema <- update_schema_for_expr(schema, step)
      computed[i] <- TRUE
      any_window <- any_window || ir_has_window(ir)
    }
  }

  fold_warn_disarm()
  if (any_window) {
    # A window or aggregate key needs mutate()'s window planning, which a
    # hand-built ast_mutate lacks. dplyr evaluates the keys over the whole
    # table even when it is grouped (#29).
    # (#72: that mutate() folds the keys again: its folds replace this loop's)
    fold_warn_drop()
    keyed <- mutate_keys_ungrouped(.data, dots[computed], "distinct", at = which(computed))
    if (is.null(keyed)) {
      return(distinct_fallback(
        .data, orig_dots, .keep_all,
        reason = "the computed keys could not be built on the GPU."
      ))
    }
    .data <- keyed
    schema <- current_schema(.data)
  } else if (length(expressions) > 0) {
    # Push the key mutate as its own op (as count() does) so push_op() carries
    # factor levels onto renamed/copied factor keys in eager mode too.
    .data <- push_op(.data, ast_mutate(input_node(.data), expressions))
  }
  .data <- regroup_for_keys(.data, dot_names)
  fold_warn_signal("distinct", sys.nframe())

  # Group columns are always part of the key and the result; any group
  # column already named in `...` keeps its given position instead of being
  # duplicated at the front (verified against dplyr 1.2.1: `distinct(gdf, x,
  # y)` with `y` grouped returns columns `x, y` -- not `y, x` -- while
  # `distinct(gdf, x)` returns `y, x`, prepending the *missing* group column).
  key_cols <- unique(c(set_diff(group_vars, dot_names), dot_names))

  node <- ast_distinct(input_node(.data), key_cols, keep_all = .keep_all,
                       key_positions = distinct_key_positions(key_cols, schema$names))
  push_op(.data, node)
}

# Key positions for a distinct node over a table named `names`: `NULL` (key by
# name) unless the names are duplicated. Then an all-columns key is every
# position, and a bare-name key is its first match, which is the column
# dplyr's own distinct(dd, x) keys on. (A computed key went through mutate(),
# which already refused the table.)
# @keywords internal
distinct_key_positions <- function(key_cols, names) {
  if (!anyDuplicated(names)) {
    return(NULL)
  }
  if (identical(key_cols, names)) seq_along(names) else match(key_cols, names)
}

# Whole-call CPU fallback with the user's original dots.
# @keywords internal
distinct_fallback <- function(.data, dots, .keep_all, detail = NULL, reason = detail) {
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
