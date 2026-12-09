# Set operations: union(), union_all(), intersect(), setdiff(), setequal(),
# symdiff() (Phase 8).
#
# Composed entirely from existing GPU-native primitives -- no new C++:
#   union(x, y)      = distinct(bind_rows(x_aligned, y_aligned))
#   union_all(x, y)  = bind_rows(x_aligned, y_aligned)
#   intersect(x, y)  = distinct(semi_join(x_aligned, y_aligned, by = <all cols>))
#   setdiff(x, y)    = distinct(anti_join(x_aligned, y_aligned, by = <all cols>))
#   symdiff(x, y)    = bind_rows(setdiff(x_aligned, y_aligned), setdiff(y_aligned, x_aligned))
#   setequal(x, y)   = nrow(anti_join(x, y)) == 0 && nrow(anti_join(y, x)) == 0
# (`bind_rows()`/`bind_cols()` are this package's own top-level functions,
# R/bind.R; `distinct()`/`semi_join()`/`anti_join()` are dplyr generics this
# package registers `tbl_gpu` S3 methods for, R/distinct.R/R/join.R.)
#
# `semi_join()`/`anti_join()` were verified (Phase 7 J2) to keep only *x*'s
# duplicate rows that match *y* -- they do NOT collapse x's own internal
# duplicates, hence the `distinct()` after every one of them (verified
# empirically against dplyr 1.2.1: `intersect(tibble(a = c(2, 2, 3)),
# tibble(a = c(2, 4)))` returns ONE row, not two).
#
# Row-order contract (verified empirically against dplyr 1.2.1, see
# scratchpad/workflow_state.md Phase 8 kickoff note):
#   - union(): x's own distinct rows (in x's row order) first, then any
#     row from y not already present in x, in y's row order -- exactly what
#     `distinct(bind_rows(x, y))` (keep-first dedup) produces for free.
#   - union_all(): x's rows (as-is, including x's own duplicates) then y's.
#   - intersect()/setdiff(): x's row order (rows are always a subset of x).
#   - symdiff(): setdiff(x, y)'s rows, then setdiff(y, x)'s rows.
#   - setequal(): TRUE/FALSE, ignoring both row order and duplicates on
#     both sides (`vec_in()`-style membership check, not a literal
#     `identical()`).
#
# Column-compatibility contract (ported from dplyr's internal `is_compatible()` /
# `check_compatible()`, verified via `body()` against dplyr 1.2.1 + vctrs
# 0.6+ `vec_ptype2()` common-type rules -- NOT the same, and deliberately
# STRICTER, than this package's own `bind_rows()` type promotion, see
# `check_set_op_compatible()` below for why):
#   - Same column count, same column NAME SET; column ORDER may differ
#     between x and y (y is silently reordered to x's order) but a
#     different column set (extra/missing names) is a hard error naming
#     the offending column(s) on each side.
#   - Per-column common type: identical types are always fine; the numeric
#     ladder (logical < integer < integer64 < double) and the timestamp
#     ladder (date < ... < datetime) promote to the wider member; anything
#     else (e.g. integer vs. character, or a numeric vs. a date) is a hard
#     error naming the column and both types. Factor columns get their own
#     handling (see `check_set_op_compatible()`).
#   - Output type/column order always follows x's (`vec_ptype2(x_col,
#     y_col)` order, `dplyr_reconstruct(out, x)`'s column order) --
#     verified empirically (swapping y's column order changes nothing
#     about the result).
#
# `...` must be empty for every one of these six verbs (verified via
# the body of dplyr's internal `union.data.frame()` et al: `check_dots_empty()` is the
# first statement in every one) -- `rlang::check_dots_empty()` produces a
# byte-identical error (same function dplyr itself calls).

#' Friendly type label for set-op incompatible-type error messages
#'
#' cuplyr's GPU type strings (`INT32`, `FLOAT64`, ...) don't correspond
#' 1:1 to R's/vctrs' own type vocabulary (`vec_ptype_full()`), so this is a
#' hand-picked "close enough" label used only in error text. A plain factor
#' is labelled `factor` (existing tests pin that); an ordered factor gets
#' vctrs' exact `ordered<hash>` label from `join_key_type_label()` (R/join.R),
#' so two ordered factors don't read as "factor vs factor".
#' @param lvls The factor's level vector
#' @keywords internal
set_op_type_label <- function(type, is_factor = FALSE, lvls = NULL) {
  if (isTRUE(is_factor)) {
    if (isTRUE(attr(lvls, "ordered"))) {
      return(join_key_type_label("DICTIONARY32", lvls))
    }
    return("factor")
  }
  switch(type,
    BOOL8 = "logical",
    INT32 = "integer",
    INT64 = "integer64",
    FLOAT64 = "double",
    STRING = "character",
    TIMESTAMP_DAYS = "date",
    TIMESTAMP_SECONDS = ,
    TIMESTAMP_MILLISECONDS = ,
    TIMESTAMP_MICROSECONDS = ,
    TIMESTAMP_NANOSECONDS = "datetime",
    type
  )
}

#' Is `name` a factor column in this schema?
#' @keywords internal
set_op_is_factor <- function(schema, name) {
  !is.null(schema$factor_levels) && !is.null(schema$factor_levels[[name]])
}

#' Raise dplyr's own "`x` and `y` are not compatible." error
#'
#' `bullets` is pre-formatted, final display text (already `"✖ "`-
#' prefixed where dplyr itself would show a bullet, plain otherwise -- see
#' the "`y` must be a data frame." case, which dplyr renders with NO
#' bullet marker at all). Joined into a single pre-formatted string rather
#' than handed to `rlang::abort()` as a named (`x = ...`) character vector:
#' verified empirically that `rlang::abort()`'s automatic cli bullet
#' decoration for an UNNAMED continuation line depends on the calling
#' package/frame context in ways this package can't reliably control, so
#' bullets are embedded literally instead of relying on that formatting --
#' this reproduces dplyr's exact `conditionMessage()` byte-for-byte
#' regardless of context.
#' @keywords internal
abort_set_op_incompatible <- function(bullets) {
  rlang::abort(paste(c("`x` and `y` are not compatible.", bullets), collapse = "\n"))
}

#' Resolve `y` for a set operation: must be a `tbl_gpu` or a `data.frame`
#'
#' Unlike the join verbs, dplyr's own set-op generics have no `copy=`
#' argument at all (verified via `args(dplyr::union)`: `x, y, ...`) -- a
#' plain `data.frame` `y` is uploaded automatically (mirrors
#' `collect_other_side()`'s inverse, R/fallback.R), and anything else
#' (e.g. a bare vector) gets dplyr's own exact error text (verified
#' empirically: `union(tibble(a = 1), 1:3)` errors with "`y` must be a
#' data frame.", no bullet marker).
#' @keywords internal
resolve_set_op_other_side <- function(y) {
  if (is_tbl_gpu(y)) {
    return(y)
  }
  if (is.data.frame(y)) {
    return(upload_other_side(y, lazy = FALSE))
  }
  abort_set_op_incompatible("`y` must be a data frame.")
}

#' Check column-set/type compatibility for a set operation, dplyr-style
#'
#' Mirrors dplyr's internal `is_compatible()` (checked against dplyr 1.2.1 + vctrs
#' `vec_ptype2()`): same column count, same column name set (order
#' tolerated), and a per-column common type, via
#' `resolve_common_col_type()` (R/bind.R), the same ladder `bind_rows()`'s
#' own `compute_unified_schema()` uses. That ladder follows vctrs'
#' `vec_ptype2()`, which refuses a numeric/date column against a character
#' one (`vec_ptype2(1L, "a")` errors), so neither verb coerces such a pair
#' to a string.
#'
#' Factor columns get a four-way split (as `vec_ptype2()` treats factors,
#' see inline comments): both-factor with identical levels runs on the GPU
#' as is (same underlying INT32 codes, safe to compare/concatenate
#' directly); both-factor with differing levels runs on the GPU through
#' `gpu_remap_codes()` (`src/ops_bind.cpp`), which remaps each side's codes
#' onto the level union, as `bind_rows()` does; factor-vs-character runs on
#' the GPU through `gpu_decode_factor()`, which decodes the factor side to
#' its labels, as `bind_rows()` does. Factor vs. anything else (numeric,
#' date, ...) is a genuine vctrs error, reproduced here directly.
#'
#' This function adds the column-count/name-set checks and its own
#' verb-specific ("`x` and `y` are not compatible.", bulleted) error
#' formatting on top of the shared ladder. A `Date`-vs-`POSIXct` column
#' promotes to `POSIXct` on the GPU (`gpu_cast_column()`'s timestamp
#' targets; a `Date` outside years 0-9999 becomes `NA`, as in vctrs), except
#' next to a non-UTC `POSIXct`, where the `Date` becomes local midnight of
#' that zone: `$needs_fallback` is then `TRUE`, as it is for duplicated column
#' names.
#'
#' @param x_schema,y_schema Schemas (`current_schema()`) of `x`/`y`.
#' @return A list with `$target_schema` (unified schema, x's names/order),
#'   `$needs_fallback` (logical: `TRUE` for duplicated column names, or a
#'   `Date` next to a non-UTC `POSIXct`) and `$fallback_reason`.
#' @keywords internal
check_set_op_compatible <- function(x_schema, y_schema) {
  # Duplicated names: the GPU paths match columns by name, so dplyr runs the
  # whole call (union_all() repairs the names, the others keep them).
  if (anyDuplicated(x_schema$names) > 0L || anyDuplicated(y_schema$names) > 0L) {
    return(list(target_schema = NULL, needs_fallback = TRUE,
                fallback_reason = "the tables have duplicated column names, and the GPU matches columns by name."))
  }
  nx <- length(x_schema$names)
  ny <- length(y_schema$names)
  if (nx != ny) {
    abort_set_op_incompatible(sprintf(
      "\u2716 Different number of columns: %d vs %d.", nx, ny
    ))
  }

  names_x <- x_schema$names
  names_y <- y_schema$names
  y_not_in_x <- setdiff(names_y, names_x)
  x_not_in_y <- setdiff(names_x, names_y)
  if (length(y_not_in_x) > 0 || length(x_not_in_y) > 0) {
    bullets <- character()
    if (length(y_not_in_x) > 0) {
      bullets <- c(bullets, sprintf(
        "\u2716 Cols in `y` but not `x`: %s.",
        paste(sprintf("`%s`", y_not_in_x), collapse = ", ")
      ))
    }
    if (length(x_not_in_y) > 0) {
      bullets <- c(bullets, sprintf(
        "\u2716 Cols in `x` but not `y`: %s.",
        paste(sprintf("`%s`", x_not_in_y), collapse = ", ")
      ))
    }
    abort_set_op_incompatible(bullets)
  }

  promoted_types <- character(nx)
  factor_levels <- list()
  zones <- rep("UTC", nx)
  tz_x <- tz_by_position(x_schema)
  tz_y <- tz_by_position(y_schema)
  needs_fallback <- FALSE
  fallback_reason <- NULL

  for (i in seq_len(nx)) {
    nm <- names_x[i]
    tx <- unname(x_schema$types[match(nm, x_schema$names)])
    ty <- unname(y_schema$types[match(nm, y_schema$names)])
    fx <- set_op_is_factor(x_schema, nm)
    fy <- set_op_is_factor(y_schema, nm)
    lvls_x <- if (fx) x_schema$factor_levels[[nm]] else NULL
    lvls_y <- if (fy) y_schema$factor_levels[[nm]] else NULL

    res <- resolve_common_col_type(tx, ty, fx, fy, lvls_x, lvls_y)
    if (!isTRUE(res$ok)) {
      abort_set_op_incompatible(sprintf(
        "\u2716 Incompatible types for column `%s`: %s vs %s.",
        nm, set_op_type_label(tx, fx, lvls_x), set_op_type_label(ty, fy, lvls_y)
      ))
    }
    promoted_types[i] <- res$type
    if (identical(res$type, "TIMESTAMP_MICROSECONDS")) {
      # F32: vctrs' common tzone; a Date next to a non-UTC POSIXct is cast to
      # local midnight of that zone, which only the CPU computes exactly.
      zones[[i]] <- tz_fold(
        if (identical(tx, "TIMESTAMP_MICROSECONDS")) tz_x[[match(nm, x_schema$names)]],
        if (identical(ty, "TIMESTAMP_MICROSECONDS")) tz_y[[match(nm, y_schema$names)]]
      ) %||% "UTC"
      if ((identical(tx, "TIMESTAMP_DAYS") || identical(ty, "TIMESTAMP_DAYS")) &&
          !tz_is_utc(zones[[i]])) {
        needs_fallback <- TRUE
        fallback_reason <- "a Date next to a non-UTC POSIXct is cast to local midnight, which only the CPU computes exactly."
      }
    }
    if (!is.null(res$factor_levels)) {
      factor_levels[[nm]] <- res$factor_levels
    }
  }

  list(
    target_schema = list(
      names = names_x,
      types = promoted_types,
      factor_levels = if (length(factor_levels) > 0) factor_levels else NULL,
      tz = tz_from_positions(names_x, promoted_types, tz_localize(zones))
    ),
    needs_fallback = needs_fallback,
    fallback_reason = fallback_reason
  )
}

#' Align one side of a set operation to the unified target schema
#'
#' A thin, laziness-preserving wrapper over `align_to_schema()`
#' (R/bind.R): that function assumes an already-*materialized* table (it
#' reads/casts `tbl$ptr`/`tbl$schema` directly, with no AST awareness --
#' the same reason `bind_rows_gpu()` materializes every lazy input before
#' calling it), so this only materializes (and only then calls
#' `align_to_schema()`) when `current_schema()` (the lazy-AST-aware
#' schema, unlike `tbl$schema`) actually differs from the target -- the
#' common case (x/y already schema-identical) skips both entirely,
#' preserving whatever laziness `tbl` already had. Names/types alone don't
#' catch every case that needs a real align pass: two `DICTIONARY32`
#' columns can share the type string while their level vectors differ
#' (the level-union remap path), so `factor_levels_match_target()`
#' (R/bind.R) is checked too. `align_to_schema()`'s own return also
#' resets `$groups` to `character()` -- restored here from the
#' caller-supplied `groups`; its `$schema$factor_levels` is reset to
#' whatever it computed on its own slow path (unset on the fast-path
#' passthrough), so it's overwritten unconditionally here with the
#' already-computed `target_schema$factor_levels` for consistency either way.
#' @keywords internal
align_set_op_side <- function(tbl, target_schema, groups = character()) {
  schema <- current_schema(tbl)
  needs_align <- !identical(schema$names, target_schema$names) ||
    !identical(unname(schema$types), unname(target_schema$types)) ||
    !factor_levels_match_target(schema$factor_levels, target_schema$factor_levels,
                                target_schema$names, unname(target_schema$types)) ||
    !tz_matches_target(schema, target_schema)

  if (needs_align) {
    if (identical(tbl$exec_mode, "lazy") && has_pending_ops(tbl)) {
      tbl <- compute(tbl)
    }
    tbl <- align_to_schema(tbl, target_schema)
  }

  tbl$groups <- groups
  # A table that still has pending ops keeps its stored schema: that is the
  # plan's output schema (current_schema()), which already matches the target
  # here (otherwise the plan was computed above), and rewriting it would
  # leave the table's schema and its lazy_ops disagreeing.
  if (has_pending_ops(tbl)) {
    return(tbl)
  }
  tbl$schema$factor_levels <- target_schema$factor_levels
  # `align_to_schema()`'s slow path always returns an unnamed `$types`
  # (its own `unname()` calls), but a fast-path passthrough (schema
  # already matched, `tbl` untouched) keeps whatever naming the ORIGINAL
  # table's `$schema$types` had -- `tbl_gpu()` builds it via `vapply()`,
  # which names it by column by default. Left inconsistent, one side
  # ending up named and the other not makes `identical(lt, rt)` in
  # `resolve_join_key_types()` (R/join.R) see a spurious mismatch even when
  # the actual type strings match (an attribute-only difference) --
  # unnamed unconditionally here so both sides are always comparably
  # unnamed downstream.
  tbl$schema$types <- unname(tbl$schema$types)
  tbl
}

#' Reattach factor levels after `bind_rows()`
#'
#' `bind_rows()` (R/bind.R) already computes and attaches the unioned
#' `schema$factor_levels` on its own result -- since `x_aligned`/`y_aligned`
#' are already aligned to the exact same `target_schema`,
#' `bind_rows_gpu()`'s own internal `compute_unified_schema()` call
#' recomputes the identical schema `check_set_op_compatible()` already
#' computed here, so this is a belt-and-braces re-assignment (kept for
#' clarity rather than trusting that invariant to hold silently at a
#' distance). `intersect()`/`setdiff()` (built from `semi_join()`/
#' `anti_join()` + `distinct()`, which already preserve `factor_levels` via
#' `propagate_factor_levels()`, R/execute.R) don't need this at all.
#' @keywords internal
restore_set_op_factor_levels <- function(result, target_schema) {
  result$schema$factor_levels <- target_schema$factor_levels
  result$schema$tz <- target_schema$tz
  result
}

# A set operation's result is lazy when `x` or `y` is a lazy GPU table (the
# push_join() rule), eager otherwise. The verbs built from bind_rows() and
# align_to_schema() materialize their inputs, whose helpers return eager
# tables, so the mode is put back here.
# @keywords internal
set_op_mode <- function(result, x, y) {
  result_mode_of_inputs(result, list(x, y))
}

# Two zero-column tables: the rows are all the same (empty) row, so every
# answer follows from whether each side has any row. `NULL` unless BOTH sides
# have no columns (a zero-column and a wider table fail the compatibility check
# first). Only the counts are read; no semi/anti join runs, which would be
# dplyr's deprecated `by = character()` join.
# @keywords internal
zero_set_op_has_rows <- function(x, y, verb) {
  if (length(current_schema(x)$names) > 0L || length(current_schema(y)$names) > 0L) {
    return(NULL)
  }
  c(x = zero_column_nrow(x, verb) > 0L, y = zero_column_nrow(y, verb) > 0L)
}

# The 1 x 0 or 0 x 0 result of a set operation of two zero-column tables.
# @keywords internal
zero_set_op_result <- function(x, y, verb, keep_one) {
  set_op_mode(zero_column_result(x, verb, n = as.integer(keep_one)), x, y)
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
#' with different levels combine to a factor with the union of the levels,
#' and a factor next to a character column gives a character column. A
#' column-type mix that dplyr refuses (integer vs. character, factor vs.
#' integer, ...) is an error naming the column and both types.
#'
#' These run in dplyr on the CPU: tables with duplicated column names; a
#' `Date` column next to a `POSIXct` column in a zone other than UTC (the
#' `Date` becomes local midnight of that zone); a column with element names
#' or a one-column matrix column, which dplyr combines by its own rules
#' (except in `setequal()`); and a rowwise `x`.
#'
#' @param x,y `tbl_gpu` objects. `y` may also be a plain `data.frame`
#'   (uploaded automatically via [tbl_gpu()]) -- unlike the join verbs,
#'   these generics have no `copy=` argument.
#' @param ... Not used; must be empty (dplyr itself requires this too).
#' @return A `tbl_gpu` with `x`'s column order and grouping, with the rows in
#'   the order described above, except `setequal()`, which returns `TRUE` or
#'   `FALSE`.
#' @name set-ops
#' @rdname set-ops
NULL

#' @rdname set-ops
#' @export
#' @importFrom dplyr union
union.tbl_gpu <- function(x, y, ...) {
  if (is_rowwise_gpu(x)) {
    return(rowwise_cpu(x, "union", tables = "y"))
  }
  if (!is.null(reason <- col_bind_reason(list(x, y)))) {
    return(rowwise_cpu(x, "union", tables = "y", reason = reason, values = list(y = y)))
  }
  rlang::check_dots_empty()
  y <- resolve_set_op_other_side(y)
  chk <- check_set_op_compatible(current_schema(x), current_schema(y))

  if (chk$needs_fallback) {
    y <- fallback_materialize(y)
    return(set_op_mode(gpu_fallback("union", x, function(tbl) {
      dplyr::union(tbl, collect_other_side(y))
    }, reason = chk$fallback_reason, also = y), x, y))
  }

  x_aligned <- align_set_op_side(x, chk$target_schema, groups = x$groups)
  y_aligned <- align_set_op_side(y, chk$target_schema, groups = character())

  # bind_rows() keeps x's groups; distinct() runs on the ungrouped rows.
  combined <- dplyr::ungroup(bind_rows(x_aligned, y_aligned))
  result <- dplyr::distinct(combined)
  result$groups <- x$groups
  set_op_mode(
    reset_frame_meta(restore_set_op_factor_levels(result, chk$target_schema), x),
    x, y
  )
}

#' @rdname set-ops
#' @export
#' @importFrom dplyr union_all
union_all.tbl_gpu <- function(x, y, ...) {
  if (is_rowwise_gpu(x)) {
    return(rowwise_cpu(x, "union_all", tables = "y"))
  }
  if (!is.null(reason <- col_bind_reason(list(x, y)))) {
    return(rowwise_cpu(x, "union_all", tables = "y", reason = reason, values = list(y = y)))
  }
  rlang::check_dots_empty()
  y <- resolve_set_op_other_side(y)
  chk <- check_set_op_compatible(current_schema(x), current_schema(y))

  if (chk$needs_fallback) {
    y <- fallback_materialize(y)
    return(set_op_mode(gpu_fallback("union_all", x, function(tbl) {
      dplyr::union_all(tbl, collect_other_side(y))
    }, reason = chk$fallback_reason, also = y), x, y))
  }

  x_aligned <- align_set_op_side(x, chk$target_schema, groups = x$groups)
  y_aligned <- align_set_op_side(y, chk$target_schema, groups = character())

  result <- bind_rows(x_aligned, y_aligned)
  result$groups <- x$groups
  set_op_mode(
    reset_frame_meta(restore_set_op_factor_levels(result, chk$target_schema), x),
    x, y
  )
}

# `result` (the ungrouped rows of a set operation) regrouped like `x`, `.drop`
# included, with no fixed group keys: set operations regroup, as dplyr's
# dplyr_reconstruct() does.
# @keywords internal
regroup_set_op <- function(result, x) {
  result <- drop_fixed_keys(result)
  result$groups <- x$groups
  if (length(x$groups) > 0L) result$group_drop <- x$group_drop
  result
}

#' @rdname set-ops
#' @export
#' @importFrom dplyr intersect
intersect.tbl_gpu <- function(x, y, ...) {
  if (is_rowwise_gpu(x)) {
    return(rowwise_cpu(x, "intersect", tables = "y"))
  }
  if (!is.null(reason <- col_bind_reason(list(x, y)))) {
    return(rowwise_cpu(x, "intersect", tables = "y", reason = reason, values = list(y = y)))
  }
  rlang::check_dots_empty()
  y <- resolve_set_op_other_side(y)
  chk <- check_set_op_compatible(current_schema(x), current_schema(y))

  if (chk$needs_fallback) {
    y <- fallback_materialize(y)
    return(set_op_mode(gpu_fallback("intersect", x, function(tbl) {
      dplyr::intersect(tbl, collect_other_side(y))
    }, reason = chk$fallback_reason, also = y), x, y))
  }

  rows <- zero_set_op_has_rows(x, y, "intersect")
  if (!is.null(rows)) {
    return(zero_set_op_result(x, y, "intersect", rows[["x"]] && rows[["y"]]))
  }

  target_names <- chk$target_schema$names
  # set operations regroup (dplyr_reconstruct()): the filtering join runs on
  # ungrouped rows, so it takes no group keys (F71), and x's groups are put back
  x_aligned <- align_set_op_side(x, chk$target_schema, groups = character())
  y_aligned <- align_set_op_side(y, chk$target_schema, groups = character())

  matched <- dplyr::semi_join(x_aligned, y_aligned, by = target_names, na_matches = "na")
  set_op_mode(
    reset_frame_meta(regroup_set_op(dplyr::distinct(matched), x), x),
    x, y
  )
}

#' @rdname set-ops
#' @export
#' @importFrom dplyr setdiff
setdiff.tbl_gpu <- function(x, y, ...) {
  if (is_rowwise_gpu(x)) {
    return(rowwise_cpu(x, "setdiff", tables = "y"))
  }
  if (!is.null(reason <- col_bind_reason(list(x, y)))) {
    return(rowwise_cpu(x, "setdiff", tables = "y", reason = reason, values = list(y = y)))
  }
  rlang::check_dots_empty()
  y <- resolve_set_op_other_side(y)
  chk <- check_set_op_compatible(current_schema(x), current_schema(y))

  if (chk$needs_fallback) {
    y <- fallback_materialize(y)
    return(set_op_mode(gpu_fallback("setdiff", x, function(tbl) {
      dplyr::setdiff(tbl, collect_other_side(y))
    }, reason = chk$fallback_reason, also = y), x, y))
  }

  rows <- zero_set_op_has_rows(x, y, "setdiff")
  if (!is.null(rows)) {
    return(zero_set_op_result(x, y, "setdiff", rows[["x"]] && !rows[["y"]]))
  }

  target_names <- chk$target_schema$names
  x_aligned <- align_set_op_side(x, chk$target_schema, groups = character())
  y_aligned <- align_set_op_side(y, chk$target_schema, groups = character())

  unmatched <- dplyr::anti_join(x_aligned, y_aligned, by = target_names, na_matches = "na")
  set_op_mode(
    reset_frame_meta(regroup_set_op(dplyr::distinct(unmatched), x), x),
    x, y
  )
}

#' @rdname set-ops
#' @export
#' @importFrom dplyr symdiff
symdiff.tbl_gpu <- function(x, y, ...) {
  if (is_rowwise_gpu(x)) {
    return(rowwise_cpu(x, "symdiff", tables = "y"))
  }
  if (!is.null(reason <- col_bind_reason(list(x, y)))) {
    return(rowwise_cpu(x, "symdiff", tables = "y", reason = reason, values = list(y = y)))
  }
  rlang::check_dots_empty()
  y <- resolve_set_op_other_side(y)
  chk <- check_set_op_compatible(current_schema(x), current_schema(y))

  if (chk$needs_fallback) {
    y <- fallback_materialize(y)
    return(set_op_mode(gpu_fallback("symdiff", x, function(tbl) {
      dplyr::symdiff(tbl, collect_other_side(y))
    }, reason = chk$fallback_reason, also = y), x, y))
  }

  rows <- zero_set_op_has_rows(x, y, "symdiff")
  if (!is.null(rows)) {
    return(zero_set_op_result(x, y, "symdiff", rows[["x"]] != rows[["y"]]))
  }

  target_names <- chk$target_schema$names
  x_aligned <- align_set_op_side(x, chk$target_schema, groups = character())
  y_aligned <- align_set_op_side(y, chk$target_schema, groups = character())

  # `y_aligned` is already reordered to `target_names` (x's column order)
  # by `align_set_op_side()`, so `anti_join(y_aligned, x_aligned, ...)`'s
  # verbatim-y_aligned-schema output needs no further reordering before
  # concatenating with the x-side setdiff -- both are already the same
  # (target) schema.
  x_minus_y <- dplyr::distinct(
    dplyr::anti_join(x_aligned, y_aligned, by = target_names, na_matches = "na"))
  y_minus_x <- dplyr::distinct(dplyr::anti_join(y_aligned, x_aligned, by = target_names, na_matches = "na"))

  result <- regroup_set_op(bind_rows(x_minus_y, y_minus_x), x)
  set_op_mode(
    reset_frame_meta(restore_set_op_factor_levels(result, chk$target_schema), x),
    x, y
  )
}

#' @rdname set-ops
#' @export
#' @importFrom dplyr setequal
setequal.tbl_gpu <- function(x, y, ...) {
  if (is_rowwise_gpu(x)) {
    return(rowwise_cpu(x, "setequal", tables = "y"))
  }
  rlang::check_dots_empty()
  y <- resolve_set_op_other_side(y)
  chk <- check_set_op_compatible(current_schema(x), current_schema(y))

  if (chk$needs_fallback) {
    y <- fallback_materialize(y)
    return(gpu_fallback("setequal", x, function(tbl) {
      dplyr::setequal(tbl, collect_other_side(y))
    }, as_is = TRUE, reason = chk$fallback_reason, also = y))
  }

  rows <- zero_set_op_has_rows(x, y, "setequal")
  if (!is.null(rows)) {
    return(rows[["x"]] == rows[["y"]])
  }

  target_names <- chk$target_schema$names
  x_aligned <- align_set_op_side(x, chk$target_schema, groups = character())
  y_aligned <- align_set_op_side(y, chk$target_schema, groups = character())

  # Mirrors dplyr's internal `setequal.data.frame()`'s own
  # `all(vec_in(x, y)) && all(vec_in(y, x))`: every row of x (duplicates
  # included) must have a match somewhere in y, and vice versa -- exactly
  # "both anti-joins are empty" (short-circuits like dplyr's `&&`, no need
  # to compute the second anti-join if the first already proves FALSE).
  x_not_in_y <- compute(dplyr::anti_join(x_aligned, y_aligned, by = target_names, na_matches = "na"))
  if (nrow(x_not_in_y) > 0) {
    return(FALSE)
  }
  y_not_in_x <- compute(dplyr::anti_join(y_aligned, x_aligned, by = target_names, na_matches = "na"))
  nrow(y_not_in_x) == 0
}
