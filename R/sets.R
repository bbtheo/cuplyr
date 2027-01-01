# Set operations: union(), union_all(), intersect(), setdiff(), setequal(),
# symdiff(), composed from this package's own verbs on `x` and `y` aligned to one
# schema:
#   union(x, y)      = distinct(bind_rows(x, y))
#   union_all(x, y)  = bind_rows(x, y)
#   intersect(x, y)  = distinct(semi_join(x, y, by = <all cols>))
#   setdiff(x, y)    = distinct(anti_join(x, y, by = <all cols>))
#   symdiff(x, y)    = bind_rows(setdiff(x, y), setdiff(y, x))
#   setequal(x, y)   = nrow(anti_join(x, y)) == 0 && nrow(anti_join(y, x)) == 0
# The compositions give dplyr's row order: `x`'s rows first, in their own order,
# then `y`'s. The filtering joins keep `x`'s duplicates, hence the distinct().
#
# `x` and `y` need the same column names; `y`'s columns are reordered to `x`'s and
# each column takes the common type of bind_rows() (resolve_common_col_type(),
# R/bind.R).

# How a two-table verb leaves the GPU before any check: NULL to go on, else a list
# with the fallback notice's `reason` (NULL for a rowwise `x`).
two_table_cpu_route <- function(x, y) {
  if (is_rowwise_gpu(x)) {
    return(list(reason = NULL))
  }
  reason <- col_bind_reason(list(x, y))
  if (!is.null(reason)) list(reason = reason)
}

# dplyr's own "`x` and `y` are not compatible." error, laid out by cli as dplyr's
# is (R/zzz.R opts this namespace in; bind_rows()'s error opts out, as vctrs
# does). The elements of `bullets` dplyr shows as bullets are named `x`. `call` is
# the frame of the set-operation method, so the error names the verb.
abort_set_op_incompatible <- function(bullets, call) {
  rlang::abort(c("`x` and `y` are not compatible.", bullets), call = call)
}

# `y` as a tbl_gpu: a data frame is uploaded (the set operations have no `copy`
# argument), anything else is dplyr's error.
resolve_set_op_other_side <- function(y, call) {
  if (is_tbl_gpu(y)) {
    return(y)
  }
  if (is.data.frame(y)) {
    return(upload_other_side(y, lazy = FALSE))
  }
  abort_set_op_incompatible("`y` must be a data frame.", call = call)
}

# dplyr's column checks for a set operation (is_compatible()): the same number of
# columns, the same names in any order, and a common type for each. Returns
# `target_schema`, the schema both sides are aligned to (`x`'s column order),
# `fallback_reason`, non-NULL when dplyr has to run the call on the CPU, and `x`
# and `y`, the tables to align.
#
# A logical column against a character, factor, Date or POSIXct one is compatible
# when it is all NA (vctrs' "unspecified"), which only its values say. Only then a
# side with pending ops is computed here, as dplyr raises its error at the verb
# (plan-break notice as joins do); `x` and `y` are the computed sides, so the
# alignment does not compute them again.
check_set_op_compatible <- function(x, y, call, verb) {
  x_schema <- current_schema(x)
  y_schema <- current_schema(y)
  names_x <- x_schema$names
  names_y <- y_schema$names
  # dplyr runs the whole call (union_all() repairs the names, the others keep them)
  if (anyDuplicated(names_x) > 0L || anyDuplicated(names_y) > 0L) {
    return(list(fallback_reason = "the tables have duplicated column names, and the GPU matches columns by name."))
  }
  if (length(names_x) != length(names_y)) {
    abort_set_op_incompatible(c(x = sprintf(
      "Different number of columns: %d vs %d.", length(names_x), length(names_y)
    )), call = call)
  }

  only_in <- function(text, cols) {
    if (length(cols) > 0L) c(x = sprintf(text, paste0("`", cols, "`", collapse = ", ")))
  }
  bullets <- c(
    only_in("Cols in `y` but not `x`: %s.", setdiff(names_y, names_x)),
    only_in("Cols in `x` but not `y`: %s.", setdiff(names_x, names_y))
  )
  if (length(bullets) > 0L) {
    abort_set_op_incompatible(bullets, call = call)
  }

  types_x <- unname(x_schema$types)
  types_y <- unname(y_schema$types)
  tz_x <- tz_by_position(x_schema)
  tz_y <- tz_by_position(y_schema)
  promoted_types <- character(length(names_x))
  factor_levels <- list()
  zones <- rep("UTC", length(names_x))
  fallback_reason <- NULL
  incompatible <- character()  # one bullet per column, as dplyr collects them

  for (i in seq_along(names_x)) {
    nm <- names_x[i]
    j <- match(nm, names_y)
    tx <- types_x[i]
    ty <- types_y[j]
    lvls_x <- x_schema$factor_levels[[nm]]
    lvls_y <- y_schema$factor_levels[[nm]]
    fx <- !is.null(lvls_x)
    fy <- !is.null(lvls_y)

    res <- resolve_common_col_type(tx, ty, fx, fy, lvls_x, lvls_y)
    if (!isTRUE(res$ok) && (identical(tx, "BOOL8") || identical(ty, "BOOL8"))) {
      bool_x <- identical(tx, "BOOL8")
      if (unspecified_partner_type(if (bool_x) ty else tx, if (bool_x) lvls_y else lvls_x)) {
        # a `vctrs::unspecified()` column is known to be all NA: no values to read
        side <- if (bool_x) x else y
        idx <- if (bool_x) i else j
        unspecified <- nm %in% .subset2(side, "unspecified")
        if (!unspecified) {
          side <- set_op_side_computed(side, if (bool_x) "x" else "y", verb)
          unspecified <- bool_column_unspecified(side$ptr, idx - 1L, FALSE)
          if (bool_x) x <- side else y <- side
        }
        if (unspecified) {
          res <- list(ok = TRUE, type = if (bool_x) ty else tx,
                      factor_levels = if (bool_x) lvls_y else lvls_x)
        }
      }
    }
    if (!isTRUE(res$ok)) {
      incompatible <- c(incompatible, x = sprintf(
        "Incompatible types for column `%s`: %s vs %s.", nm,
        join_key_type_label(if (fx) "DICTIONARY32" else tx, lvls_x, tz_x[[i]]),
        join_key_type_label(if (fy) "DICTIONARY32" else ty, lvls_y, tz_y[[j]])
      ))
      next
    }
    promoted_types[i] <- res$type
    if (identical(res$type, "TIMESTAMP_MICROSECONDS")) {
      # vctrs' common tzone. A Date next to a non-UTC POSIXct becomes local
      # midnight of that zone, which the GPU's cast (UTC midnight) is not.
      zones[[i]] <- tz_fold(
        if (identical(tx, "TIMESTAMP_MICROSECONDS")) tz_x[[i]],
        if (identical(ty, "TIMESTAMP_MICROSECONDS")) tz_y[[j]]
      ) %||% "UTC"
      if ((identical(tx, "TIMESTAMP_DAYS") || identical(ty, "TIMESTAMP_DAYS")) &&
          !tz_is_utc(zones[[i]])) {
        fallback_reason <- "a Date next to a non-UTC POSIXct is cast to local midnight, which only the CPU computes exactly."
      }
    }
    if (!is.null(res$factor_levels)) {
      factor_levels[[nm]] <- res$factor_levels
    }
  }

  if (length(incompatible) > 0L) {
    abort_set_op_incompatible(incompatible, call = call)
  }

  list(
    target_schema = list(
      names = names_x,
      types = promoted_types,
      factor_levels = if (length(factor_levels) > 0) factor_levels else NULL,
      tz = tz_from_positions(names_x, promoted_types, tz_localize(zones))
    ),
    fallback_reason = fallback_reason,
    x = x,
    y = y
  )
}

# `tbl` computed, with a plan-break notice when it has pending ops. A computed
# table is returned as is, with its `$unspecified`.
set_op_side_computed <- function(tbl, side, verb) {
  if (!has_pending_ops(tbl)) {
    return(tbl)
  }
  cuplyr_plan_break_notify(
    verb,
    sprintf("a logical column of `%s` against a column of another type is only compatible when it is all NA, which dplyr checks at the verb", side),
    data = tbl
  )
  compute(tbl)
}

# `tbl` with `target_schema` and no groups. Its pending plan is computed (which
# align_to_schema() needs) only when something has to change.
align_set_op_side <- function(tbl, target_schema) {
  schema <- current_schema(tbl)
  needs_align <- !identical(schema$names, target_schema$names) ||
    !identical(unname(schema$types), target_schema$types) ||
    !factor_levels_match_target(schema$factor_levels, target_schema$factor_levels,
                                target_schema$names, target_schema$types) ||
    !tz_matches_target(schema, target_schema)

  if (needs_align) {
    tbl <- align_to_schema(fallback_materialize(tbl), target_schema)
  }

  tbl$groups <- character()
  # A table that still has pending ops keeps its stored schema: that is the
  # plan's output schema, which already matches the target here, and rewriting it
  # would leave the table's schema and its lazy_ops disagreeing.
  if (has_pending_ops(tbl)) {
    return(tbl)
  }
  tbl$schema$factor_levels <- target_schema$factor_levels
  # Unnamed on both sides: resolve_join_key_types() (R/join.R) compares them with
  # identical(), and tbl_gpu() names them by column.
  tbl$schema$types <- unname(tbl$schema$types)
  tbl
}

# Two zero-column tables: the rows are all the same (empty) row, so every
# answer follows from whether each side has any row. `NULL` unless BOTH sides
# have no columns (a zero-column and a wider table fail the compatibility check
# first). Only the counts are read; no semi/anti join runs, which would be
# dplyr's deprecated `by = character()` join.
zero_set_op_has_rows <- function(x, y, verb) {
  if (length(current_schema(x)$names) > 0L || length(current_schema(y)$names) > 0L) {
    return(NULL)
  }
  c(x = zero_column_nrow(x, verb) > 0L, y = zero_column_nrow(y, verb) > 0L)
}

# The body of the set operation `verb`, after its own checks. `native(xa, ya, by)`
# gives the result from both tables aligned to one schema (columns `by`) and
# ungrouped. `zero(x_has_rows, y_has_rows)`, for the verbs built on filtering
# joins, says whether two zero-column tables give a row (for setequal(), whether
# they are equal). `call` is the verb's own frame, for the errors. The result is
# lazy when `x` or `y` is.
run_set_op <- function(verb, x, y, native, zero = NULL, call = rlang::caller_env()) {
  y <- resolve_set_op_other_side(y, call)
  chk <- check_set_op_compatible(x, y, call, verb)

  if (!is.null(chk$fallback_reason)) {
    # a side the check computed is not computed again
    x_computed <- chk$x
    y <- fallback_materialize(chk$y %||% y)
    dplyr_call <- rlang::call2(verb, quote(tbl), quote(collect_other_side(y)), .ns = "dplyr")
    result <- gpu_fallback(verb, x, function(tbl) eval(dplyr_call),
                           as_is = identical(verb, "setequal"),
                           reason = chk$fallback_reason, also = y,
                           computed = if (!is.null(x_computed) && !has_pending_ops(x_computed)) x_computed)
    return(result_mode_of_inputs(result, list(x, y)))
  }

  rows <- if (!is.null(zero)) zero_set_op_has_rows(x, y, verb)
  if (!is.null(rows)) {
    result <- zero(rows[["x"]], rows[["y"]])
    if (!identical(verb, "setequal")) {
      result <- zero_column_result(x, verb, n = as.integer(result))
    }
  } else {
    result <- native(align_set_op_side(chk$x, chk$target_schema),
                     align_set_op_side(chk$y, chk$target_schema),
                     chk$target_schema$names)
  }
  result_mode_of_inputs(result, list(x, y))
}

# `result` (the ungrouped rows of a set operation) regrouped like `x`, `.drop`
# included, with `x`'s frame class and attributes and no fixed group keys: set
# operations regroup, as dplyr's dplyr_reconstruct() does.
regroup_set_op <- function(result, x) {
  result <- drop_fixed_keys(result)
  result$groups <- x$groups
  if (length(x$groups) > 0L) result$group_drop <- x$group_drop
  reset_frame_meta(result, x)
}

#' Set operations on `tbl_gpu` tables
#'
#' dplyr's row-set operations on GPU tables, run on the GPU:
#' \itemize{
#'   \item `union()`: the distinct rows of `x`, in `x`'s order, then the rows
#'     of `y` not already in `x`, in `y`'s order.
#'   \item `union_all()`: the rows of `x` (duplicates kept), then those of
#'     `y`.
#'   \item `intersect()` and `setdiff()`: distinct rows of `x`, in `x`'s
#'     order, that are (or are not) in `y`.
#'   \item `symdiff()`: the rows of `setdiff(x, y)`, then those of
#'     `setdiff(y, x)`.
#'   \item `setequal()`: `TRUE` or `FALSE`, ignoring row order and duplicates
#'     on both sides.
#' }
#' As in dplyr, `x` and `y` must have the same column names (the order may
#' differ: `y` is reordered to `x`'s), and each column must have a common
#' type: logical, integer and double columns combine to the wider type, a
#' logical or integer column with an integer64 one gives integer64 (integer64
#' and double have no common type: an error, as in dplyr), a `Date` and a
#' `POSIXct` combine to `POSIXct`, two factors
#' with different levels combine to a factor with the union of the levels (two
#' ordered factors with different levels, or an ordered and a plain one, are an
#' error, as in dplyr),
#' and a factor next to a character column gives a character column. A
#' column-type mix that dplyr refuses (integer vs. character, factor vs.
#' integer, ...) is an error naming the column and both types. A logical
#' column that is all `NA` (or a `vctrs::unspecified()` one) is compatible with a
#' character, factor, `Date` or `POSIXct` column and takes its type; a
#' logical column with a `TRUE` or `FALSE`, or with no rows, is not.
#'
#' These run in dplyr on the CPU: tables with duplicated column names; a
#' `Date` column next to a `POSIXct` column in a zone other than UTC (the
#' `Date` becomes local midnight of that zone); a column with element names
#' or a one-column matrix column, which dplyr combines by its own rules
#' (except in `setequal()`); and a rowwise `x`.
#'
#' @seealso [tbl_gpu-rbind] for `dplyr::bind_rows()` and `dplyr::bind_cols()`
#'   on GPU tables.
#'
#' @param x,y `tbl_gpu` objects. `y` may also be a plain `data.frame`
#'   (uploaded automatically via [tbl_gpu()]) -- unlike the join verbs,
#'   these generics have no `copy=` argument.
#' @param ... Not used; must be empty (dplyr itself requires this too).
#' @return A `tbl_gpu` with `x`'s column order and grouping (`.drop`
#'   included, whichever the operation), with the rows in
#'   the order described above, except `setequal()`, which returns `TRUE` or
#'   `FALSE`.
#' @name set-ops
#' @rdname set-ops
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' a <- tbl_gpu(data.frame(x = c(1, 2, 3), y = c("p", "q", "r")))
#' b <- tbl_gpu(data.frame(x = c(3, 4), y = c("r", "s")))
#'
#' union(a, b) |> collect()
#' union_all(a, b) |> collect()
#' intersect(a, b) |> collect()
#' setdiff(a, b) |> collect()
#' setequal(a, b)
NULL

#' @rdname set-ops
#' @export
#' @importFrom dplyr union
union.tbl_gpu <- function(x, y, ...) {
  if (!is.null(route <- two_table_cpu_route(x, y))) {
    return(rowwise_cpu(x, "union", tables = "y", reason = route$reason, values = list(y = y)))
  }
  rlang::check_dots_empty()
  call <- rlang::current_env()
  run_set_op("union", x, y, function(xa, ya, by) {
    regroup_set_op(dplyr::distinct(bind_rows_list(list(xa, ya), call = call)), x)
  })
}

#' @rdname set-ops
#' @export
#' @importFrom dplyr union_all
union_all.tbl_gpu <- function(x, y, ...) {
  if (!is.null(route <- two_table_cpu_route(x, y))) {
    return(rowwise_cpu(x, "union_all", tables = "y", reason = route$reason, values = list(y = y)))
  }
  rlang::check_dots_empty()
  call <- rlang::current_env()
  run_set_op("union_all", x, y, function(xa, ya, by) {
    regroup_set_op(bind_rows_list(list(xa, ya), call = call), x)
  })
}

#' @rdname set-ops
#' @export
#' @importFrom dplyr intersect
intersect.tbl_gpu <- function(x, y, ...) {
  if (!is.null(route <- two_table_cpu_route(x, y))) {
    return(rowwise_cpu(x, "intersect", tables = "y", reason = route$reason, values = list(y = y)))
  }
  rlang::check_dots_empty()
  run_set_op("intersect", x, y, function(xa, ya, by) {
    regroup_set_op(dplyr::distinct(dplyr::semi_join(xa, ya, by = by, na_matches = "na")), x)
  }, zero = function(x_has_rows, y_has_rows) x_has_rows && y_has_rows)
}

#' @rdname set-ops
#' @export
#' @importFrom dplyr setdiff
setdiff.tbl_gpu <- function(x, y, ...) {
  if (!is.null(route <- two_table_cpu_route(x, y))) {
    return(rowwise_cpu(x, "setdiff", tables = "y", reason = route$reason, values = list(y = y)))
  }
  rlang::check_dots_empty()
  run_set_op("setdiff", x, y, function(xa, ya, by) {
    regroup_set_op(dplyr::distinct(dplyr::anti_join(xa, ya, by = by, na_matches = "na")), x)
  }, zero = function(x_has_rows, y_has_rows) x_has_rows && !y_has_rows)
}

#' @rdname set-ops
#' @export
#' @importFrom dplyr symdiff
symdiff.tbl_gpu <- function(x, y, ...) {
  if (!is.null(route <- two_table_cpu_route(x, y))) {
    return(rowwise_cpu(x, "symdiff", tables = "y", reason = route$reason, values = list(y = y)))
  }
  rlang::check_dots_empty()
  call <- rlang::current_env()
  run_set_op("symdiff", x, y, function(xa, ya, by) {
    x_minus_y <- dplyr::distinct(dplyr::anti_join(xa, ya, by = by, na_matches = "na"))
    y_minus_x <- dplyr::distinct(dplyr::anti_join(ya, xa, by = by, na_matches = "na"))
    regroup_set_op(bind_rows_list(list(x_minus_y, y_minus_x), call = call), x)
  }, zero = function(x_has_rows, y_has_rows) x_has_rows != y_has_rows)
}

#' @rdname set-ops
#' @export
#' @importFrom dplyr setequal
setequal.tbl_gpu <- function(x, y, ...) {
  if (is_rowwise_gpu(x)) {
    return(rowwise_cpu(x, "setequal", tables = "y"))
  }
  rlang::check_dots_empty()
  run_set_op("setequal", x, y, function(xa, ya, by) {
    x_not_in_y <- compute(dplyr::anti_join(xa, ya, by = by, na_matches = "na"))
    if (nrow(x_not_in_y) > 0) {
      return(FALSE)
    }
    y_not_in_x <- compute(dplyr::anti_join(ya, xa, by = by, na_matches = "na"))
    nrow(y_not_in_x) == 0
  }, zero = function(x_has_rows, y_has_rows) x_has_rows == y_has_rows)
}
