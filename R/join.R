# Join operations for tbl_gpu

#' Is a `join_by()` object non-equi?
#'
#' `TRUE` only for a real `dplyr_join_by` object (class from `dplyr::join_by()`)
#' with at least one condition other than `"=="` (an inequality/rolling
#' condition, e.g. `join_by(a >= b)`, `join_by(between(...))`) or any
#' `filter` other than `"none"` (a `closest()` join). Empirically verified
#' against dplyr 1.2.1 (`str(join_by(...))` for `join_by(a)`, `join_by(a ==
#' b, c >= d)`, `join_by(x$a == y$b)`, `join_by(between(a, lo, hi))`,
#' `join_by(closest(a >= b))`, `join_by(within(...))`, `join_by(overlaps(...))`):
#' the object is a PRE-NORMALIZED `list(exprs, condition, filter, x, y)`
#' where `condition`/`filter`/`x`/`y` are already parallel, per-condition
#' character vectors (NOT a single scalar `filter` -- `between()`/`within()`/
#' `overlaps()` each pre-expand to two `condition` entries with `filter =
#' c("none", "none")`, and mixing `closest()` with a plain equi condition in
#' the same call, e.g. `join_by(closest(a >= b), c == d)`, produces `filter =
#' c("max", "none")`). This function's "any" check is deliberate: a `join_by()`
#' call mixing an equi condition with even ONE non-equi/closest condition
#' must route the WHOLE join to the CPU fallback (see the callers in this
#' file), since there is no such thing as a partially-equi join in this
#' package's hash-join path.
#' @keywords internal
join_by_is_non_equi <- function(by) {
  inherits(by, "dplyr_join_by") &&
    (any(by$condition != "==") || any(by$filter != "none"))
}

#' The non-equi operators the native `mixed_join`/`conditional_join`
#' lowering understands
#'
#' `join_by()`'s own infix parser only ever produces one of these five for
#' a condition (verified empirically: `==`, `>=`, `>`, `<=`, `<`; `!=` isn't
#' reachable via any of `join_by()`'s own helpers -- `between()`/`within()`/
#' `overlaps()` all pre-expand to `>=`/`<=` pairs, `closest()` wraps one of
#' the five -- but is included here defensively since `ast_op_from_name()`
#' (`src/expr_eval.hpp`) already has an entry for it and nothing about this
#' set is dplyr-specific).
#' @keywords internal
join_native_non_equi_ops <- c("==", "!=", ">=", ">", "<=", "<")

#' Is this `by=` spec natively lowerable end to end?
#'
#' `TRUE` for everything [join_by_is_non_equi()] already called equi (no
#' change there -- the native hash-join path). For a genuinely non-equi
#' `join_by()` object, native lowering additionally requires one of:
#'   * A plain non-equi join (every condition's `filter` is `"none"`): every
#'     operator is one this package's AST lowering understands
#'     ([join_native_non_equi_ops]). A non-equi condition comparing two STRING
#'     columns is native too: `lower_join()` maps both sides onto INT32
#'     codes of one shared order (`apply_join_key_casts()`), because cudf's
#'     AST evaluator can't compare strings. A STRING against anything else
#'     stays on the CPU fallback.
#'   * A rolling join ([join_by_rolling_native()]): exactly one
#'     `closest()` condition plus `==` conditions.
#' A missing/misspelled column name is NOT checked here -- left to
#' `validate_join_cols()`'s own proper error downstream on the native path
#' (safer than silently routing an outright user typo to a fallback that
#' would just re-raise the same error one layer later).
#' @keywords internal
join_by_natively_supported <- function(by, x, y) {
  if (!join_by_is_non_equi(by)) {
    return(TRUE)
  }

  if (any(by$filter != "none")) {
    return(join_by_rolling_native(by, x, y))
  }
  if (!all(by$condition %in% join_native_non_equi_ops)) {
    return(FALSE)
  }

  is_non_equi <- by$condition != "=="
  if (!any(is_non_equi)) {
    return(TRUE)
  }

  left_idx <- match(by$x[is_non_equi], x$schema$names)
  right_idx <- match(by$y[is_non_equi], y$schema$names)
  if (anyNA(left_idx) || anyNA(right_idx)) {
    return(TRUE)  # let validate_join_cols() raise its own error natively
  }

  left_types <- x$schema$types[left_idx]
  right_types <- y$schema$types[right_idx]
  is_str <- left_types == "STRING" | right_types == "STRING"
  all(left_types[is_str] == "STRING" & right_types[is_str] == "STRING")
}

# Why join_by_natively_supported() said no (F88): the reason of the CPU
# fallback notice. Runs on the fallback path only.
# @keywords internal
join_by_fallback_reason <- function(by, x, y) {
  if (any(by$filter != "none")) {
    return("this join_by() has a `closest()`, `overlaps()` or `within()` filter outside the native rolling shape (one `closest()` plus `==` conditions on searchable key types).")
  }
  if (!all(by$condition %in% join_native_non_equi_ops)) {
    return(paste0("the join_by() operator ", paste0("`", setdiff(by$condition, join_native_non_equi_ops), "`", collapse = ", "),
                  " is not a GPU join condition."))
  }
  "a non-equi join_by() compares a string column with a column of another type."
}

# Does the join have to read its data to be right (an all-NA check on a logical
# key against a string/Date/POSIXct/factor one), so dplyr's error is the verb's?
# A `vctrs::unspecified()` key is known all-NA and needs none.
# @keywords internal
join_key_check_reads_data <- function(join_spec) {
  !is.null(join_spec$key_abort) ||
    any(vapply(join_spec$key_casts, function(cast) {
      isTRUE(cast$unspecified) && !isTRUE(cast$marker)
    }, logical(1)))
}

# The reason a join's resolved keys go to the CPU (factor levels that differ, a
# Date against a POSIXct), or NULL (F88).
# @keywords internal
join_key_fallback_reason <- function(x_schema, y_schema, join_spec) {
  # A logical key against a string/Date/POSIXct/factor key in a non-equi or
  # rolling condition: whether it is "unspecified" (all NA) is a matter of its
  # values, which dplyr decides.
  for (cast in join_spec$key_casts) {
    if (isTRUE(cast$unspecified) &&
        (join_spec$op[cast$idx] != "==" || join_spec$filter[cast$idx] != "none")) {
      return("a logical key in a non-equi join_by() condition is joined to a key of another type only when it is all NA, which dplyr decides.")
    }
  }
  if (join_factor_key_levels_conflict(x_schema, y_schema, join_spec)) {
    return("factor join keys with different levels are combined by dplyr.")
  }
  if (join_date_posixct_needs_cpu(x_schema, y_schema, join_spec)) {
    return("a Date key joined to a POSIXct key is compared by dplyr (local midnight of the zone).")
  }
  NULL
}

# Types `gpu_rolling_join()` can sort and binary-search (plus STRING, whose
# cudf order is bytewise UTF-8, i.e. vctrs' C-locale order).
join_rolling_types <- c("INT32", "FLOAT64", "TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS",
                        "STRING")

#' Can this `closest()` join run on `gpu_rolling_join()`?
#'
#' A POSITIVE allowlist; everything else (several `closest()`, `closest()`
#' next to another inequality, an unknown operator, factor/logical/Date-vs-
#' POSIXct rolling keys) takes the CPU fallback:
#'   * exactly one condition has `filter != "none"`, its operator is one of
#'     `>=`, `>`, `<=`, `<`, and every other condition is `==` with
#'     `filter == "none"`;
#'   * the rolling pair is two columns of one type in `join_rolling_types`, or
#'     INT32 against FLOAT64 (compared as FLOAT64 through `key_casts`).
#' A column missing from a schema is left to `validate_join_cols()`.
#' @keywords internal
join_by_rolling_native <- function(by, x, y) {
  rolling <- which(by$filter != "none")
  if (length(rolling) != 1L || !by$condition[rolling] %in% c(">=", ">", "<=", "<")) {
    return(FALSE)
  }
  if (!all(by$condition[-rolling] == "==" & by$filter[-rolling] == "none")) {
    return(FALSE)
  }
  li <- match(by$x[rolling], x$schema$names)
  ri <- match(by$y[rolling], y$schema$names)
  if (anyNA(li) || anyNA(ri)) {
    return(TRUE)
  }
  lt <- unname(x$schema$types[li])
  rt <- unname(y$schema$types[ri])
  (identical(lt, rt) && lt %in% join_rolling_types) ||
    setequal(c(lt, rt), c("INT32", "FLOAT64"))
}

#' Parse a join specification into a 4-vector spec
#'
#' Returns `list(left, right, op, filter)`: four parallel character vectors,
#' one entry per key/condition pair. `op` is each condition's operator
#' (`"=="` for every key of a character/`NULL` `by`), `filter` its `join_by()`
#' filter: `"none"`, or `"max"`/`"min"` for a `closest()` condition.
#' Callers run [join_by_natively_supported()] first, so a `join_by()` that
#' reaches here is one the native lowering handles: [join_equi_spec()] and
#' [join_cond_spec()] split it into its equi/non-equi halves at lowering time
#' (`R/lower.R::lower_join()`), and a `closest()` condition goes to
#' `gpu_rolling_join()`.
#' @keywords internal
parse_join_by <- function(by, x, y) {
  if (is.null(by)) {
    common <- intersect(x$schema$names, y$schema$names)
    if (length(common) == 0) {
      stop("No common columns for natural join. Specify `by` argument.",
           call. = FALSE)
    }
    return(list(left = common, right = common,
                op = rep("==", length(common)),
                filter = rep("none", length(common))))
  }

  if (inherits(by, "dplyr_join_by")) {
    return(list(left = by$x, right = by$y,
                op = by$condition, filter = by$filter))
  }

  if (is.character(by) && is.null(names(by))) {
    return(list(left = by, right = by,
                op = rep("==", length(by)), filter = rep("none", length(by))))
  }

  if (is.character(by) && !is.null(names(by))) {
    left_cols <- names(by)
    right_cols <- unname(by)
    empty_names <- left_cols == ""
    left_cols[empty_names] <- right_cols[empty_names]
    return(list(left = left_cols, right = right_cols,
                op = rep("==", length(left_cols)),
                filter = rep("none", length(left_cols))))
  }

  stop("Invalid `by` specification. Use NULL, character vector, or named vector.",
       call. = FALSE)
}

#' Is a join spec entirely equi (`==`)?
#'
#' A spec with no condition pairs at all (`length(spec$op) == 0`) counts as
#' equi -- vacuously true, and matches `join_is_equi()`'s only current caller
#' ([resolve_join_keep()]) needing a sensible answer for the natural-join
#' (`by = NULL`, zero common columns already rejected earlier) edge case.
#' @keywords internal
join_is_equi <- function(spec) {
  length(spec$op) == 0 || all(spec$op == "==")
}

#' The equi (`==`) subset of a join spec
#'
#' The `==` entries of `spec` (all of it for a plain equi join): the
#' hash-join keys of a mixed join. Kept as a named subsetting helper (rather
#' than inlining `spec$op == "=="` at call sites) so the hash-join key
#' selection has one place to read the equi subset from.
#' @keywords internal
join_equi_spec <- function(spec) {
  is_eq <- spec$op == "=="
  list(left = spec$left[is_eq], right = spec$right[is_eq],
       op = spec$op[is_eq], filter = spec$filter[is_eq])
}

#' The non-equi subset of a join spec
#'
#' Feeds `join_cond_ir_from_spec()` below: the residual AST condition
#' `gpu_cond_join()` (`src/ops_join.cpp`) evaluates via `mixed_join`'s
#' `binary_predicate` argument (equi entries are handled entirely by
#' `mixed_join`'s own equality-key hashing, via [join_equi_spec()] instead --
#' re-including them in the AST condition too would be redundant, not
#' wrong, but this package's `gpu_cond_join()` never does).
#' @keywords internal
join_cond_spec <- function(spec) {
  is_eq <- spec$op == "=="
  list(left = spec$left[!is_eq], right = spec$right[!is_eq],
       op = spec$op[!is_eq], filter = spec$filter[!is_eq])
}

#' Build a single, `&`-folded IR condition tree from a join spec's non-equi
#' subset
#'
#' One `ir_call(op, list(x_col, y_col))` comparison node per condition
#' entry (`cond_spec$left[i] <op> cond_spec$right[i]`), each column tagged
#' with its side via [ir_col_join()] (`0L` = left/x, `1L` = right/y --
#' straight from `cond_spec`'s own parallel `left`/`right` vectors, which
#' `parse_join_by()` populated from `join_by()`'s own `x`/`y` fields; see
#' [ir_bind_join()]'s docs for why this explicit tag -- not a lookup-order
#' convention -- is required for a self-join to bind correctly), folded
#' together with `"&"` exactly like `lower_filter()` folds a filter node's
#' predicate list into one expression. `cond_spec` must be non-empty
#' (callers only invoke this when `length(cond_spec$op) > 0`, i.e. the
#' join_by() has at least one genuinely non-equi condition -- see
#' `lower_join()`, R/lower.R).
#' @param cond_spec The non-equi subset of a join spec, as returned by
#'   [join_cond_spec()]
#' @return An unbound IR node (run [ir_bind_join()] before lowering)
#' @keywords internal
join_cond_ir_from_spec <- function(cond_spec) {
  n <- length(cond_spec$op)
  combined <- NULL
  for (i in seq_len(n)) {
    node <- ir_call(cond_spec$op[i], list(
      ir_col_join(cond_spec$left[i], 0L),
      ir_col_join(cond_spec$right[i], 1L)
    ))
    combined <- if (is.null(combined)) node else ir_call("&", list(combined, node))
  }
  combined
}

#' Resolve `keep`'s `NULL` default against a join spec
#'
#' Ported directly from dplyr's internal `join_cols()` (checked via `body()` against
#' dplyr 1.2.1): `keep = NULL`'s real resolution is not a single whole-join
#' TRUE/FALSE decision -- it is per condition.
#' `join_cols()`'s own `is_null(keep)` branch drops the right key column
#' (and coalesces, no suffix distinction) only for conditions whose
#' `by$condition == "=="`; a genuinely non-equi condition (`join_by(a >=
#' b)`) always keeps BOTH sides' key columns, suffixed like any other
#' colliding column: `join_by(c == d, a >= b)` drops `d` (the equi pair)
#' but keeps both `a` and `b` (the non-equi pair). An all-equi spec's
#' per-condition resolution collapses to "drop every right key" (the `FALSE`
#' result); an all-non-equi spec's collapses to "keep every column, suffixed
#' uniformly" (the `TRUE` result) -- only a mixed equi/non-equi spec needs
#' the per-condition machinery to differ from either extreme.
#'
#' Both `NULL` and a *legal* explicit `FALSE` resolve to the same
#' `FALSE` return value here: `build_join_output_info()`'s own `keep !=
#' TRUE` branch always applies the per-condition (`join_spec$op == "=="`)
#' logic, which -- per dplyr's internal `join_cols()`'s own `is_null`/`is_false`
#' branches -- are byte-identical whenever `is_false(keep)` is even legal
#' (i.e. an all-equi spec, where `by$x[equi] == by$x` and `by$y[equi] ==
#' by$y` make the two branches' cross-sets identical); explicit `keep =
#' FALSE` on any spec with a genuinely non-equi condition is a hard error
#' with dplyr's own text.
#' @param keep `NULL`, `TRUE`, or `FALSE`, as passed by the user
#' @param spec A join spec as returned by [parse_join_by()]
#' @return `TRUE`/`FALSE`
#' @keywords internal
resolve_join_keep <- function(keep, spec) {
  if (is.null(keep)) {
    return(FALSE)
  }

  if (isFALSE(keep) && !join_is_equi(spec)) {
    stop("Can't set `keep = FALSE` when using an inequality, rolling, or overlap join.",
         call. = FALSE)
  }

  keep
}

#' Validate a join spec's per-side column list exists in that side's schema
#'
#' Deliberately does not require `cols` to be unique: a
#' repeated column IS a legitimate non-equi shape --
#' `join_by(between(a, lo, hi))` compares the SAME left column `a` against
#' TWO different right columns (`lo` via `>=`, `hi` via `<=`), so
#' `join_spec$left` is `c("a", "a")` by construction (`within()`/
#' `overlaps()` similarly duplicate a column across their pre-expanded
#' condition pairs) -- this is exactly what `between()`/`within()`/
#' `overlaps()` need on the native path, not a user error to reject.
#' @keywords internal
validate_join_cols <- function(cols, tbl, side) {
  missing <- setdiff(cols, tbl$schema$names)
  if (length(missing) > 0) {
    stop(side, " join columns not found: ", paste(missing, collapse = ", "),
         call. = FALSE)
  }
}

#' dplyr's "Join columns must be unique" check (`check_join_vars()`)
#'
#' Per side, equi columns plus the UNIQUE non-equi columns must not repeat: a
#' column may appear in several non-equi conditions
#' (`join_by(a >= lo, a <= hi)`) but not twice among the equi ones, nor in both
#' an equi and a non-equi condition. dplyr raises a plain `rlang_error`; x is
#' checked before y. Runs on the raw `by` at the verb call (before routing to
#' the fallback), so eager, lazy and fallback joins all fail the same way.
#' Also raises dplyr's `keep = FALSE` + non-equi error first, and, per side after
#' its duplicates, dplyr's "Join columns in `x` must be present in the data." (so
#' x's missing column precedes y's duplicates, as in dplyr's `join_cols()`).
#' @param by The user's `by=` (`NULL`, character, `join_by()`)
#' @param x The left table
#' @param y The right table, or `NULL` to leave its columns unchecked
#' @param keep The user's `keep=` (`NULL` for filtering joins)
#' @param call The verb's frame, reported as the error call
#' @keywords internal
check_join_cols_unique <- function(by, x, keep = NULL, call = rlang::caller_env(), y = NULL) {
  if (is.null(by) || is_cross_by(by)) {
    return(invisible())
  }
  if (inherits(by, "dplyr_join_by")) {
    cols <- list(x = by$x, y = by$y)
    op <- by$condition
  } else if (is.character(by)) {
    right <- unname(by)
    left <- names(by) %||% right
    left[left == ""] <- right[left == ""]
    cols <- list(x = left, y = right)
    op <- rep("==", length(by))
  } else {
    return(invisible())
  }
  non_equi <- op != "=="
  # dplyr's join_cols() order: `keep = FALSE` with a non-equi condition first,
  # then per side unique-then-present (all of x before y). The errors report the
  # join verb the user called, as dplyr's do.
  if (isFALSE(keep) && any(non_equi)) {
    rlang::abort(
      "Can't set `keep = FALSE` when using an inequality, rolling, or overlap join.",
      call = verb_error_call(call)
    )
  }
  # dplyr's err_vars(): "`a`", "`a` and `b`", "`a`, `b`, and `c`"
  listed <- function(vars) {
    q <- encodeString(vars, quote = "`")
    if (length(q) <= 2L) {
      paste(q, collapse = " and ")
    } else {
      paste0(paste(q[-length(q)], collapse = ", "), ", and ", q[[length(q)]])
    }
  }
  for (side in c("x", "y")) {
    vars <- cols[[side]]
    vars <- c(vars[!non_equi], unique(vars[non_equi]))
    dup <- unique(vars[duplicated(vars)])
    if (length(dup) > 0L) {
      rlang::abort(c(
        sprintf("Join columns in `%s` must be unique.", side),
        x = sprintf("Problem with %s.", listed(dup))
      ), call = verb_error_call(call))
    }
    tbl <- if (side == "x") x else y
    if (!is.null(tbl)) {
      missing <- setdiff(vars, if (is_tbl_gpu(tbl)) current_schema(tbl)$names else names(tbl))
      if (length(missing) > 0L) {
        rlang::abort(c(
          sprintf("Join columns in `%s` must be present in the data.", side),
          x = sprintf("Problem with %s.", listed(missing))
        ), call = verb_error_call(call))
      }
    }
  }
  invisible()
}

#' Is a mutating join's default `relationship` allowed to warn?
#'
#' dplyr's `compute_join_relationship()` returns "none" (no advisory
#' many-to-many warning) when any condition is not `==` (inequality, overlap,
#' mixed equi + non-equi), for `by = character()`, and when the verb was not
#' called directly (`is_direct(user_env)`: the caller's top env is the global
#' env, or the package under test). Decided at the verb call; a lazy node
#' carries the decision as `relationship = "many-to-many"` (a no-op check).
#' @param spec Parsed `join_by` spec (`op`)
#' @param user_env The environment that called the join verb
#' @keywords internal
join_may_warn_many_to_many <- function(spec, user_env) {
  length(spec$op) > 0L && all(spec$op == "==") && join_is_direct(user_env)
}

# Port of dplyr's is_direct() (R/join-rows.R): the caller is the global env's
# code, or code of the package under test (testthat clones the namespace, so
# compare namespace names).
join_is_direct <- function(env) {
  if (identical(env, emptyenv())) {
    return(FALSE)
  }
  top <- topenv(env)
  if (identical(top, globalenv())) {
    return(TRUE)
  }
  tested <- Sys.getenv("TESTTHAT_PKG")
  nzchar(tested) && isNamespace(top) && identical(rlang::ns_env_name(top), tested)
}

#' Is `by` one of the three spellings dplyr treats as a cross join?
#'
#' Mirrors dplyr's internal `is_cross_by()`: `character()`, a named `character(0)`, or
#' `list(x = character(), y = character())`.
#' @keywords internal
is_cross_by <- function(by) {
  if (is.character(by) && length(by) == 0L) {
    return(TRUE)
  }
  is.list(by) && !inherits(by, "dplyr_join_by") && length(by) == 2L &&
    is.character(by[["x"]]) && length(by[["x"]]) == 0L &&
    is.character(by[["y"]]) && length(by[["y"]]) == 0L
}

#' The empty join spec used by `by = character()` cross joins
#' @keywords internal
join_cross_spec <- function() {
  list(left = character(0), right = character(0), op = character(0),
       filter = character(0))
}

#' dplyr's lifecycle warning for `by = character()`
#'
#' `lifecycle` derives the package named in "was deprecated in dplyr 1.1.0"
#' from `env`, so `env` is dplyr's namespace (not cuplyr's), the same call
#' dplyr's internal `warn_join_cross_by()` makes. `user_env` is the user's calling
#' frame (the frame that called the join verb).
#' @keywords internal
warn_join_cross_by <- function(user_env) {
  lifecycle::deprecate_warn(
    when = "1.1.0",
    what = I("Using `by = character()` to perform a cross join"),
    with = "cross_join()",
    env = asNamespace("dplyr"),
    user_env = user_env,
    id = "dplyr-by-for-cross-join"
  )
}

#' vctrs-style type label for a join key, as in dplyr's incompatible-type error
#'
#' Built from `vctrs::vec_ptype_full()` on a zero-length prototype so labels
#' (including the levels hash in `<factor<4d52a>>`) match dplyr's exactly.
#' `tz` is a POSIXct key's zone (`""` is local time, as vctrs labels it).
#'
#' The hash covers the levels as stored: `tbl_gpu()` converts them to UTF-8
#' (R/tbl-gpu.R), so levels marked "unknown" or latin1 in the source factor
#' hash differently from dplyr's label of the original column.
#' @keywords internal
join_key_type_label <- function(type, levels = NULL, tz = "UTC") {
  if (identical(type, "INT64")) {
    return("integer64")  # vctrs' label for bit64::integer64()
  }
  ordered <- isTRUE(attr(levels, "ordered"))
  proto <- switch(type,
    # not factor(): it drops an NA level and stops on duplicated levels, which
    # vctrs keeps (and hashes) in the label
    DICTIONARY32 = structure(
      integer(), levels = as.character(levels),
      class = if (ordered) c("ordered", "factor") else "factor"
    ),
    BOOL8 = logical(),
    INT32 = integer(),
    FLOAT64 = double(),
    STRING = character(),
    TIMESTAMP_DAYS = as.Date(character()),
    TIMESTAMP_SECONDS = ,
    TIMESTAMP_MILLISECONDS = ,
    TIMESTAMP_MICROSECONDS = ,
    TIMESTAMP_NANOSECONDS = as.POSIXct(character(), tz = tz_localize(tz %||% "UTC")),
    NULL
  )
  if (is.null(proto)) {
    return(tolower(type))
  }
  vctrs::vec_ptype_full(proto)
}

#' Raise dplyr's `dplyr_error_join_incompatible_type`
#' @keywords internal
abort_join_incompatible_type <- function(x_name, y_name, x_type, y_type,
                                         x_levels = NULL, y_levels = NULL,
                                         x_tz = "UTC", y_tz = "UTC") {
  abort_join(
    c(
      sprintf("Can't join `x$%s` with `y$%s` due to incompatible types.",
              x_name, y_name),
      i = sprintf("`x$%s` is a <%s>.", x_name, join_key_type_label(x_type, x_levels, x_tz)),
      i = sprintf("`y$%s` is a <%s>.", y_name, join_key_type_label(y_type, y_levels, y_tz))
    ),
    class = "dplyr_error_join_incompatible_type"
  )
}

# Types an all-NA logical ("unspecified") key can take from the other side.
join_unspecified_partner_types <- c("STRING", "DICTIONARY32", "TIMESTAMP_DAYS",
                                    "TIMESTAMP_MICROSECONDS")

# Numeric types the join-condition AST evaluator widens by itself
# (src/expr_eval.hpp, `ast_cast_op_for_type()`).
join_ast_numeric_types <- c("INT32", "INT64", "FLOAT64")

#' Resolve every join key pair's common type
#'
#' Schema-only (no GPU work). dplyr casts each key pair to its common type
#' (`vctrs::vec_ptype2()`) before matching and errors when a pair has none;
#' the ladder is `resolve_common_col_type()` (R/bind.R), shared with
#' `bind_rows()` and the set operations. Walks equi AND non-equi pairs so an
#' incompatible pair raises at verb time, in eager and lazy mode.
#'
#' Pairs whose types already match (the common, benchmarked case) cost one
#' vector comparison and leave `join_spec` untouched. Equi pairs with
#' compatible-but-different types are recorded in `join_spec$key_casts`:
#' `idx` (position in the spec), `type` (the common type), `cast_left`/
#' `cast_right`, the source types, and a factor side's levels (needed to
#' decode it to `STRING`). Non-equi numeric pairs are only validated (the
#' expression evaluator widens their operands itself); a rolling INT32/FLOAT64
#' pair is recorded (it is searched, not evaluated) and so is a non-equi
#' STRING pair (`string_codes = TRUE`, see below).
#'
#' A BOOL8 key against a STRING, factor, Date or POSIXct key is not an error
#' here: dplyr (vctrs) gives an all-`NA` logical the other side's type, but
#' only the data can say whether the column is one. Such a pair is recorded
#' with `unspecified = TRUE`; `apply_join_key_casts()` checks the values when
#' the join runs and raises the incompatible-type error then. A verb that
#' records one without `marker` computes the join at once (a plan break in
#' lazy mode, see `join_key_check_reads_data()`), so dplyr's error is raised
#' at the verb. `marker` is `TRUE` for a `vctrs::unspecified()` column (named
#' in the tbl's `$unspecified`): known all-`NA`, no data check.
#'
#' A pair that has no common type and comes after such an unchecked pair is
#' not raised at once: dplyr names the first bad pair in `by` order, and the
#' earlier one is only known from the data. The resolver stores it as
#' `join_spec$key_abort` (the arguments of the error) and stops; the join
#' raises it after the earlier pairs' checks.
#'
#' `lower_join()` applies the plan; `build_join_output_info()` reads it for
#' the merged key's output type.
#' @param x_schema,y_schema Schemas of the two inputs
#' @param x_unspecified,y_unspecified Names of each side's `vctrs::unspecified()`
#'   columns (the tbls' `$unspecified`)
#' @param join_spec A join spec from [parse_join_by()]
#' @return `join_spec`, with `key_casts` set when any equi pair needs a cast
#'   (and `key_abort`, see above)
#' @keywords internal
resolve_join_key_types <- function(x_schema, y_schema, join_spec,
                                   x_unspecified = NULL, y_unspecified = NULL) {
  lt <- unname(x_schema$types[match(join_spec$left, x_schema$names)])
  rt <- unname(y_schema$types[match(join_spec$right, y_schema$names)])
  mismatch <- which(lt != rt)

  # Non-equi STRING pairs (F24): cudf's AST evaluator can't compare strings,
  # so both sides are replaced by INT32 codes of one shared order
  # (`apply_join_key_casts()`). A closest() pair is searched on the strings
  # themselves and needs no codes.
  casts <- list()
  for (i in which(lt == "STRING" & rt == "STRING" & join_spec$op != "==" &
                  join_spec$filter == "none")) {
    casts[[length(casts) + 1L]] <- list(
      idx = i, type = "INT32", left_type = "STRING", right_type = "STRING",
      cast_left = TRUE, cast_right = TRUE, string_codes = TRUE
    )
  }
  if (length(mismatch) == 0L) {
    if (length(casts) > 0L) {
      join_spec$key_casts <- casts
    }
    return(join_spec)
  }

  zone_of <- function(schema, types, name) {
    if (identical(types, "TIMESTAMP_MICROSECONDS")) {
      tz_by_position(schema)[[match(name, schema$names)]]
    } else {
      "UTC"
    }
  }
  unchecked <- FALSE # an unspecified pair whose values are not known yet
  for (i in mismatch) {
    fx <- identical(lt[i], "DICTIONARY32")
    fy <- identical(rt[i], "DICTIONARY32")
    lvls_x <- if (fx) x_schema$factor_levels[[join_spec$left[i]]]
    lvls_y <- if (fy) y_schema$factor_levels[[join_spec$right[i]]]
    res <- resolve_common_col_type(lt[i], rt[i], fx, fy, lvls_x, lvls_y)
    if (!isTRUE(res$ok)) {
      # A logical key against a string / Date / POSIXct / factor key: dplyr
      # joins it when the logical side is all NA ("unspecified" to vctrs, which
      # is a matter of the VALUES). That is decided when the join runs
      # (`apply_join_key_casts()`); a `vctrs::unspecified()` column is known to
      # be one.
      other <- if (identical(lt[i], "BOOL8")) rt[i] else if (identical(rt[i], "BOOL8")) lt[i]
      tz_x <- zone_of(x_schema, lt[i], join_spec$left[i])
      tz_y <- zone_of(y_schema, rt[i], join_spec$right[i])
      if (!is.null(other) && other %in% join_unspecified_partner_types &&
          !(identical(other, "DICTIONARY32") &&
            is.null(if (fx) lvls_x else lvls_y))) {
        left_unspec <- identical(lt[i], "BOOL8")
        marker <- if (left_unspec) join_spec$left[i] %in% x_unspecified
                  else join_spec$right[i] %in% y_unspecified
        casts[[length(casts) + 1L]] <- list(
          idx = i, type = other,
          left_type = lt[i], right_type = rt[i],
          cast_left = left_unspec, cast_right = !left_unspec,
          left_levels = lvls_x, right_levels = lvls_y,
          left_tz = tz_x, right_tz = tz_y,
          unspecified = TRUE, marker = marker
        )
        unchecked <- unchecked || !marker
        next
      }
      args <- list(join_spec$left[i], join_spec$right[i], lt[i], rt[i],
                   lvls_x, lvls_y, tz_x, tz_y)
      if (!unchecked) {
        do.call(abort_join_incompatible_type, args)
      }
      # an earlier pair may fail first: raised after its check
      join_spec$key_abort <- args
      break
    }
    # (A rolling pair is searched, not evaluated as an AST: it needs the copy.)
    if (join_spec$op[i] != "==" && join_spec$filter[i] == "none" &&
        lt[i] %in% join_ast_numeric_types && rt[i] %in% join_ast_numeric_types) {
      next
    }
    casts[[length(casts) + 1L]] <- list(
      idx = i, type = res$type,
      left_type = lt[i], right_type = rt[i],
      cast_left = !identical(lt[i], res$type),
      cast_right = !identical(rt[i], res$type),
      left_levels = lvls_x, right_levels = lvls_y
    )
  }
  if (length(casts) > 0L) {
    join_spec$key_casts <- casts
  }
  join_spec
}

#' Port of dplyr's internal `add_suffixes()`
#'
#' The real column-naming primitive behind every dplyr join's suffix
#' handling (verified via the body of dplyr's internal `add_suffixes()` against dplyr 1.2.1)
#' -- not a one-shot "does this name collide with the other side" check.
#' `x` is the set of
#' names to (maybe) suffix; `y` is the "cross" name set to disambiguate
#' against (the other side's names, plus, for the ignore-aware caller below,
#' this side's own ignored/key names); `suffix` is appended to any entry of
#' `x` that collides with `c(y, x)`, and the check is REPEATED (each
#' iteration re-checks the whole combined vector for duplicates) until every
#' entry is unique -- so an "already-taken suffixed name" (e.g. left already
#' has a literal `val.y` column when `val` needs a `.y` suffix from a
#' collision with the right table) gets a SECOND suffix (`val.y.y`),
#' matching dplyr exactly rather than silently producing a duplicate output
#' column name. `suffix` equal to the literal empty string `""` is dplyr's
#' own escape hatch: `identical(suffix, "")` short-circuits to `x`
#' unchanged, even when that leaves a genuine name collision -- dplyr
#' resolves that downstream via a name-keyed column *overwrite*
#' (`join_mutate()`'s `out[names(y_out)] <- vec_slice(y_out, ...)`, which
#' replaces same-named columns in place rather than erroring or renaming);
#' see `join_output_would_collide()` below for how cuplyr detects
#' this specific degenerate case and routes around it (CPU fallback) instead
#' of trying to reproduce a column-count-changing overwrite in the native
#' gather path.
#' @keywords internal
add_suffixes <- function(x, y, suffix) {
  if (length(x) == 0) {
    return(x)
  }
  if (identical(suffix, "")) {
    return(x)
  }

  combined <- c(y, x)
  dup <- duplicated(combined)
  while (any(dup)) {
    combined[dup] <- paste0(combined[dup], suffix)
    dup <- duplicated(combined)
  }

  n_y <- length(y)
  combined[seq.int(n_y + 1L, n_y + length(x))]
}

#' Compute a join's output column names/types/origin, mirroring
#' dplyr's internal `join_cols()` exactly
#'
#' Ported directly from dplyr 1.2.1's own `join_cols()` (verified via
#' the body of dplyr's internal `join_cols()`), specialized to this package's always-resolved
#' `keep` (never `NULL` here -- every join verb calls `resolve_join_keep()`
#' first, which returns `FALSE` for both the real
#' `NULL` default AND a legal explicit `FALSE`; see its own roxygen for why
#' those two collapse to one value here).
#'
#' `keep = TRUE`: every column on both sides is suffixed uniformly via
#' `add_suffixes()` (no column is "ignored"), and nothing is dropped from
#' the right table -- reproduces e.g. `join_by(a)` + `keep = TRUE` giving
#' `a.x`/`a.y` for BOTH copies of the shared key.
#'
#' `keep != TRUE` (the `NULL`-default/legal-`FALSE` case): PER CONDITION,
#' mirroring dplyr's internal `join_cols()`'s own `is_null(keep)` branch exactly
#' (this branch, not a whole-join TRUE/FALSE collapse, governs the real
#' `keep = NULL` default in dplyr 1.2.1: `join_by(c == d, a >= b)` drops `d`
#' but keeps both `a` and `b`). `is_eq <- join_spec$op == "=="` selects which condition PAIRS
#' collapse to one coalesced column (the join KEY columns for those pairs
#' specifically are excluded from suffixing -- they keep their bare
#' original name -- and the right table's key column for that pair is
#' dropped from the output) versus which pairs are kept verbatim on BOTH
#' sides, suffixed like any other colliding column (a genuinely non-equi
#' condition, e.g. `join_by(a >= b)`, has no single shared key value to
#' collapse to -- there IS no "coalesced" column for it). An all-equi spec
#' (`is_eq` all `TRUE`) collapses to the `keep = FALSE` output exactly; an
#' all-non-equi spec (`is_eq` all `FALSE`)
#' collapses to byte-identical output to the `keep = TRUE` branch above
#' (every column suffixed against the full cross set, nothing dropped) --
#' verified algebraically: `x_ignore`/`y_ignore` are both `character(0)`,
#' so `y_aux` becomes all of `right_names` and every column check is
#' unconditional, exactly reproducing `add_suffixes(left_names,
#' right_names, ...)`/`add_suffixes(right_names, left_names, ...)`. Only a
#' MIXED equi/non-equi spec actually needs this per-condition machinery to
#' diverge from either extreme.
#' @keywords internal
build_join_output_info <- function(left_schema, right_schema, join_spec,
                                   suffix = c(".x", ".y"), keep = FALSE) {
  left_names <- left_schema$names
  right_names <- right_schema$names

  if (isTRUE(keep)) {
    left_out_names <- add_suffixes(left_names, right_names, suffix[1])
    right_out_names <- add_suffixes(right_names, left_names, suffix[2])
    right_keep <- right_names
  } else {
    is_eq <- join_spec$op == "=="
    x_ignore <- join_spec$left[is_eq]
    y_ignore <- join_spec$right[is_eq]

    y_aux <- setdiff(right_names, c(x_ignore, y_ignore))
    x_check <- !left_names %in% x_ignore

    left_out_names <- left_names
    left_out_names[x_check] <- add_suffixes(left_names[x_check],
                                            c(x_ignore, y_aux), suffix[1])

    right_out_all <- add_suffixes(right_names, left_names, suffix[2])
    keep_idx <- !right_names %in% y_ignore
    right_keep <- right_names[keep_idx]
    right_out_names <- right_out_all[keep_idx]
  }

  out_names <- c(left_out_names, right_out_names)
  origin <- c(rep("left", length(left_out_names)), rep("right", length(right_out_names)))
  source_names <- c(left_names, right_keep)

  types <- c(left_schema$types, right_schema$types[match(right_keep, right_names)])
  factor_levels <- join_output_factor_levels(left_schema, right_schema,
                                             out_names, origin, source_names)

  # A merged equi key (keep != TRUE) whose two sides had different types
  # leaves the join as ONE column of the common type (A3, `key_casts`
  # recorded by resolve_join_key_types()); a factor + character key becomes
  # plain STRING. With keep = TRUE both originals survive untouched.
  cast_keys <- character(0)
  if (!isTRUE(keep) && !is.null(join_spec$key_casts)) {
    for (cast in join_spec$key_casts) {
      # Non-equi columns keep their own types (matched on cast copies).
      if (join_spec$op[cast$idx] != "==") next
      pos <- match(join_spec$left[cast$idx], left_names)
      types[pos] <- cast$type
      cast_keys <- c(cast_keys, left_out_names[pos])
      if (!identical(cast$type, "DICTIONARY32")) {
        factor_levels[[left_out_names[pos]]] <- NULL
      } else if (isTRUE(cast$unspecified)) {
        # the factor side's levels, whichever side that is
        if (is.null(factor_levels)) factor_levels <- list()
        factor_levels[[left_out_names[pos]]] <- cast$left_levels %||% cast$right_levels
      }
    }
    if (length(factor_levels) == 0) factor_levels <- NULL
  }

  # POSIXct zones (F32): every column keeps its own side's zone; a merged
  # equi key takes vctrs' common tzone of the two sides (a Date side has none).
  zones <- c(tz_by_position(left_schema),
             tz_by_position(right_schema)[match(right_keep, right_names)])
  if (!isTRUE(keep)) {
    for (i in which(is_eq)) {
      pos <- match(join_spec$left[i], left_names)
      if (!identical(unname(types[pos]), "TIMESTAMP_MICROSECONDS")) next
      lpos <- pos
      rpos <- match(join_spec$right[i], right_names)
      zones[pos] <- tz_fold(
        if (identical(unname(left_schema$types[lpos]), "TIMESTAMP_MICROSECONDS")) zones[pos],
        if (identical(unname(right_schema$types[rpos]), "TIMESTAMP_MICROSECONDS")) {
          tz_by_position(right_schema)[[rpos]]
        }
      ) %||% "UTC"
    }
  }

  list(
    names = out_names,
    types = types,
    origin = origin,
    source_names = source_names,
    factor_levels = factor_levels,
    tz = tz_from_positions(out_names, types, tz_localize(zones)),  # vec_slice(): absent -> ""
    cast_keys = cast_keys
  )
}

#' Propagate `factor_levels` through a join's output-name mapping
#'
#' `build_join_schema()`/`build_join_output_info()` compute each output
#' column's post-suffix NAME and which side's SOURCE column it came from
#' (`origin`/`source_names`, parallel to `names`) -- this reattaches
#' `factor_levels`, keyed by that post-suffix output name, by looking up
#' each output column's own origin schema's `factor_levels` under its
#' pre-suffix source name. Without it, `build_join_schema()` returns only
#' `names`/`types`, so every mutating join (`left_join()`/`inner_join()`/
#' `full_join()`/`right_join()`, and `cross_join()`) would drop the factor
#' metadata and `collect()` would show a factor column as raw integer codes.
#'
#' A coalesced equi-join KEY column (kept unsuffixed under `keep = FALSE`,
#' see `build_join_output_info()`'s `is_eq` branch) always has `origin ==
#' "left"` here (the right-side copy of that key is dropped, never part of
#' `out_names`) -- correct, since the join's native gather always keeps the
#' LEFT key column's own physical data for a coalesced key (see
#' `src/ops_join.cpp`), so its levels are always the left side's.
#' `join_factor_key_levels_conflict()` (below) is the correctness guard for
#' the case this alone can't resolve: an equi key that's factor-typed on
#' BOTH sides with DIFFERENT level sets would still coalesce to "the left
#' side's levels" here, but the native GPU join itself compares the two
#' sides' raw INT32 codes directly -- which would silently mismatch two
#' logically-equal labels encoded under different codes. That case is
#' caught and routed to the CPU fallback before ever reaching this
#' function (every join verb calls it right after `resolve_join_key_types()`).
#' @keywords internal
join_output_factor_levels <- function(left_schema, right_schema, out_names, origin, source_names) {
  factor_levels <- list()
  for (i in seq_along(out_names)) {
    src_schema <- if (identical(origin[i], "left")) left_schema else right_schema
    lvls <- src_schema$factor_levels[[source_names[i]]]
    if (!is.null(lvls)) {
      factor_levels[[out_names[i]]] <- lvls
    }
  }
  if (length(factor_levels) == 0) NULL else factor_levels
}

#' Would this join's equi keys compare two factor columns with different
#' level sets?
#'
#' Native GPU joins match equi keys by comparing their PHYSICAL INT32 codes
#' directly (`resolve_join_key_types()` only checks `identical()`/numeric-
#' compatible type strings, never level compatibility) -- if both sides of
#' an equi condition are factor columns whose level VECTORS differ, two
#' logically-equal labels can be encoded under different codes (e.g. `"a"`
#' is code 1 on the left but code 2 on the right), so comparing raw codes
#' would silently produce wrong matches. This is detectable from schemas
#' alone, before any GPU op runs -- every join verb (`left_join()`/
#' `inner_join()`/`full_join()`/`right_join()`/`semi_join()`/`anti_join()`)
#' calls this right after `resolve_join_key_types()` and routes the WHOLE join
#' to the CPU fallback when it's `TRUE`, mirroring
#' `join_output_would_collide()`'s existing pattern.
#' Both-factor-with-IDENTICAL-levels keys compare correctly natively (same
#' code domain) and are not flagged here.
#' @keywords internal
join_factor_key_levels_conflict <- function(x_schema, y_schema, join_spec) {
  if (length(join_spec$op) == 0) {
    return(FALSE)
  }
  is_eq <- join_spec$op == "=="
  if (!any(is_eq)) {
    return(FALSE)
  }

  left_keys <- join_spec$left[is_eq]
  right_keys <- join_spec$right[is_eq]

  for (i in seq_along(left_keys)) {
    lvls_x <- x_schema$factor_levels[[left_keys[i]]]
    lvls_y <- y_schema$factor_levels[[right_keys[i]]]
    if (!is.null(lvls_x) && !is.null(lvls_y) && !identical(lvls_x, lvls_y)) {
      return(TRUE)
    }
  }

  FALSE
}

#' Does a key pair unify a Date with a non-UTC POSIXct?
#'
#' dplyr casts such a Date to local midnight of the POSIXct's zone
#' (`vec_cast(<Date>, <POSIXct tz>)`), which moves with DST. The native cast
#' is the UTC midnight, exact only for a UTC-equivalent zone; any other pair
#' (equi or non-equi) routes the whole join to the CPU.
#' @keywords internal
join_date_posixct_needs_cpu <- function(x_schema, y_schema, join_spec) {
  if (length(join_spec$left) == 0L) {
    return(FALSE)
  }
  li <- match(join_spec$left, x_schema$names)
  ri <- match(join_spec$right, y_schema$names)
  lt <- unname(x_schema$types[li])
  rt <- unname(y_schema$types[ri])
  pair <- (lt == "TIMESTAMP_DAYS" & rt == "TIMESTAMP_MICROSECONDS") |
    (lt == "TIMESTAMP_MICROSECONDS" & rt == "TIMESTAMP_DAYS")
  if (!any(pair)) {
    return(FALSE)
  }
  zone <- ifelse(lt == "TIMESTAMP_MICROSECONDS",
                 tz_by_position(x_schema)[li], tz_by_position(y_schema)[ri])
  any(pair & !vapply(zone, tz_is_utc, logical(1)))
}

#' Would this join's output have a duplicate column name?
#'
#' With the `add_suffixes()` port above, this can only happen when at least
#' one `suffix` element is the literal empty string `""` AND that side's
#' would-be-suffixed name genuinely collides with the other side (see
#' `add_suffixes()`'s own roxygen for why `""` is special: dplyr itself
#' resolves the resulting name clash via a name-keyed column *overwrite*
#' downstream in `join_mutate()`, not a rename or an error) -- with any
#' other suffix value, `add_suffixes()`'s iterate-until-unique loop
#' guarantees `build_join_output_info()`'s `names` has no duplicates.
#' Callers use this to detect the degenerate case up front (computable from
#' schemas alone, no GPU work needed) and route the whole join to the CPU
#' fallback instead, since cuplyr's fixed-column-count gather has no native
#' way to reproduce "the later column's data silently replaces the earlier
#' same-named column, and the total column count drops by one".
#' @keywords internal
join_output_would_collide <- function(left_schema, right_schema, join_spec,
                                      suffix, keep) {
  info <- build_join_output_info(left_schema, right_schema, join_spec,
                                 suffix = suffix, keep = keep)
  anyDuplicated(info$names) > 0
}

build_join_schema <- function(left_schema, right_schema, join_spec,
                              suffix = c(".x", ".y"), keep = FALSE) {
  info <- build_join_output_info(left_schema, right_schema, join_spec,
                                 suffix = suffix, keep = keep)
  list(names = info$names, types = info$types, factor_levels = info$factor_levels,
       tz = info$tz)
}

estimate_gpu_bytes <- function(nrow, types) {
  bytes_per_type <- vapply(types, function(type) {
    switch(type,
      "FLOAT64" = 8,
      "FLOAT32" = 4,
      "INT64" = 8,
      "INT32" = 4,
      "INT16" = 2,
      "INT8" = 1,
      "BOOL8" = 1,
      "STRING" = 32,
      "TIMESTAMP_DAYS" = 4,
      "TIMESTAMP_MICROSECONDS" = 8,
      "TIMESTAMP_NANOSECONDS" = 8,
      "DICTIONARY32" = 4,
      8
    )
  }, numeric(1))

  data_bytes <- sum(nrow * bytes_per_type)
  mask_bytes <- ceiling(nrow / 8) * length(types)

  data_bytes + mask_bytes
}

warn_if_join_too_large <- function(join_type, x, y, join_spec, suffix, keep) {
  dims_x <- tryCatch(base_dim(x), error = function(e) NULL)
  dims_y <- tryCatch(base_dim(y), error = function(e) NULL)
  if (is.null(dims_x) || is.null(dims_y)) {
    return(invisible(NULL))
  }

  n_left <- dims_x[1]
  n_right <- dims_y[1]

  est_rows <- switch(join_type,
    "left" = n_left,
    "right" = n_right,
    "inner" = min(n_left, n_right),
    "full" = n_left + n_right,
    "semi" = n_left,
    "anti" = n_left,
    "cross" = n_left * n_right,
    n_left
  )

  # semi/anti never merge columns (output is x's own schema verbatim, see
  # node_schema.ast_join's semi/anti branch) -- build_join_output_info()'s
  # merged-schema estimate would be wrong here (and keep/suffix are unused
  # for these join types), so estimate straight from x's own schema.
  schema <- if (join_type %in% c("semi", "anti")) {
    x$schema
  } else {
    build_join_schema(x$schema, y$schema, join_spec,
                      suffix = suffix, keep = keep)
  }
  est_bytes <- estimate_gpu_bytes(est_rows, schema$types)

  # What cuplyr can allocate, not the device's free memory: a memory pool that
  # grew holds pages the device no longer reports as free.
  mem <- gpu_memory_state()
  free_bytes <- gpu_allocatable_bytes(mem)
  if (!isTRUE(mem$available) || is.na(free_bytes)) {
    return(invisible(NULL))
  }

  if (est_bytes > free_bytes * 0.8) {
    warning(
      sprintf(
        "Join output is estimated at ~%.2f GB with only %.2f GB free on GPU. ",
        est_bytes / 1e9,
        free_bytes / 1e9
      ),
      "Many-to-many joins can exceed this estimate; consider filtering or ",
      "calling gpu_gc() before joining.",
      call. = FALSE
    )
  }
}

#' Format a scalar value for a "not one of ..." style error message
#'
#' Strings render quoted (`"bogus"`); anything else falls back to `deparse()`
#' so the message stays readable without crashing on non-character input.
#' @keywords internal
format_join_arg_value <- function(value) {
  if (is.character(value) && length(value) == 1) {
    return(paste0('"', value, '"'))
  }
  paste(deparse(value), collapse = " ")
}

#' Validate `multiple=`, replicating dplyr's exact bad-value text
#'
#' Note dplyr's own message (from `vctrs::vec_locate_matches()`) omits the
#' offending value for this argument specifically (unlike `unmatched=`/
#' `relationship=`/`na_matches=`, which all name it) -- this is dplyr's
#' actual behavior, verified empirically against dplyr 1.2.1, not an
#' oversight here.
#' @keywords internal
validate_join_multiple <- function(multiple) {
  if (!is.character(multiple) || length(multiple) != 1) {
    stop("`multiple` must be a string.", call. = FALSE)
  }
  if (!multiple %in% c("all", "any", "first", "last")) {
    stop('`multiple` must be one of "all", "any", "first", or "last".',
         call. = FALSE)
  }
  multiple
}

#' Validate `unmatched=`, replicating dplyr's exact bad-value text
#'
#' `max_length` is 2 only for `inner_join()` (independent x-side/y-side
#' checks); every other join type allows length 1 only. `full_join()` has no
#' `unmatched=` parameter at all in dplyr (it never drops rows), so it never
#' calls this.
#' @keywords internal
validate_join_unmatched <- function(unmatched, max_length = 1L) {
  if (!is.character(unmatched)) {
    stop(sprintf("`unmatched` must be a character vector, not %s.",
                 format_join_arg_value(unmatched)), call. = FALSE)
  }
  if (length(unmatched) < 1 || length(unmatched) > max_length) {
    expected <- if (max_length == 1L) "length 1" else paste0("length 1 or ", max_length)
    stop(sprintf("`unmatched` must be %s, not %d.", expected, length(unmatched)),
         call. = FALSE)
  }
  bad <- setdiff(unmatched, c("drop", "error"))
  if (length(bad) > 0) {
    stop(sprintf('`unmatched` must be one of "drop" or "error", not "%s".', bad[1]),
         call. = FALSE)
  }
  unmatched
}

#' Validate `relationship=`, replicating dplyr's exact bad-value text
#' @keywords internal
validate_join_relationship <- function(relationship) {
  if (is.null(relationship)) {
    return(relationship)
  }
  if (!is.character(relationship) || length(relationship) != 1) {
    stop("`relationship` must be a string or character vector.", call. = FALSE)
  }
  valid <- c("one-to-one", "one-to-many", "many-to-one", "many-to-many")
  if (!relationship %in% valid) {
    stop(sprintf(
      '`relationship` must be one of "one-to-one", "one-to-many", "many-to-one", or "many-to-many", not "%s".',
      relationship
    ), call. = FALSE)
  }
  relationship
}

#' Validate `na_matches=`, replicating dplyr's exact bad-value text
#' @keywords internal
validate_join_na_matches <- function(na_matches) {
  if (!is.character(na_matches) || length(na_matches) != 1) {
    stop("`na_matches` must be a string or character vector.", call. = FALSE)
  }
  if (!na_matches %in% c("na", "never")) {
    stop(sprintf('`na_matches` must be one of "na" or "never", not "%s".', na_matches),
         call. = FALSE)
  }
  na_matches
}

#' Describe a `suffix=` value the way dplyr's own bad-value message would
#'
#' A minimal, purpose-built port of just enough of dplyr's
#' `obj_type_friendly()`-driven text (walked via
#' the body of dplyr's internal `standardise_join_suffix()`, empirically verified against
#' dplyr 1.2.1's actual message for `character(0)`/a length-1 string/a
#' length-3 vector/a bare `NA`) to reproduce `validate_join_suffix()`'s
#' messages exactly -- not a general-purpose friendly-type formatter.
#' @keywords internal
describe_suffix_value <- function(x) {
  if (!is.character(x)) {
    if (length(x) == 1 && is.na(x)) {
      return("`NA`")
    }
    kind <- if (is.logical(x)) "logical" else if (is.integer(x)) "integer" else
      if (is.double(x)) "double" else typeof(x)
    return(sprintf("a %s vector", kind))
  }
  if (length(x) == 0) {
    return("an empty character vector")
  }
  if (length(x) == 1) {
    return(sprintf('the string "%s"', x))
  }
  "a character vector"
}

#' Validate `suffix=`, replicating dplyr's exact bad-value text
#'
#' Mirrors dplyr's internal `standardise_join_suffix()` exactly (verified empirically
#' against dplyr 1.2.1): must be a length-2 character vector with no `NA`
#' element. A single literal `""` element is legal (it means "don't suffix
#' this side at all" -- see `add_suffixes()`'s own roxygen) and is NOT
#' rejected here.
#' @keywords internal
validate_join_suffix <- function(suffix) {
  if (!is.character(suffix) || length(suffix) != 2) {
    rlang::abort(sprintf(
      "`suffix` must be a character vector of length 2, not %s of length %d.",
      describe_suffix_value(suffix), length(suffix)
    ))
  }
  if (anyNA(suffix)) {
    rlang::abort("`suffix` can't be `NA`.")
  }
  suffix
}

# =============================================================================
# check_join_cardinality(): multiple=/relationship=/unmatched= activation
# (Phase 7 J5, scratchpad/phase7_joins_design.md).
#
# Every rlang class + message/bullet text below was empirically transcribed
# against dplyr 1.2.1 (`Rscript`, system R, dplyr 1.2.1/rlang 1.2.0 --
# matches this package's declared dependency) by walking dplyr's own
# internal condition-building functions (dplyr's internal `stop_join_matches_multiple`,
# dplyr's internal `rethrow_error_join_relationship_one_to_one`/`_one_to_many`/
# `_many_to_one`, dplyr's internal `rethrow_warning_join_relationship_many_to_many`,
# dplyr's internal `rethrow_error_join_matches_nothing`/`_remaining`, dplyr's internal `warn_join`/
# `stop_join`/`warn_dplyr`/`stop_dplyr` for the class-vector assembly) and
# cross-checking every text/class/first-offender-row claim against live
# `left_join()`/`inner_join()`/`full_join()`/`right_join()` calls (see
# tests/testthat/test-dplyr-join-rows.R for the pinned expect_snapshot()
# comparisons). dplyr's own machinery ultimately delegates to
# `vctrs::vec_locate_matches()`, which this package does not reimplement --
# only the four first-offender diagnostics `join_map_stats()`
# (src/ops_join.cpp) already computes are needed to reconstruct dplyr's
# exact observable behavior (message text, class, offending row number).
#
# `diag` (`list(left_multi_first, right_multi_at, right_multi_first,
# left_unmatched_first, right_unmatched_first)`, all 0-based C++ row indices
# with -1 meaning "no such row"; the y row `right_multi_first` and the x row
# `right_multi_at` where it is met are only worked out when the relationship
# or the many-to-many warning will read them) is computed by `join_map_stats()` on the sanitized join maps
# AFTER the `multiple=` filter (vctrs resolves `multiple` first, so
# `relationship=` and the "remaining y rows" of `unmatched = "error"` see
# only the matches `multiple` kept; empirically verified: with y = (1, 1) and
# x = 1, `multiple = "first"` still fails `unmatched = "error"` for y row 2
# and passes `relationship = "many-to-one"`). "x" always means
# `ast$left`/left_map and "y" always means `ast$right`/right_map here,
# regardless of `join_type` -- dplyr's own `join_rows()` never swaps the
# x/y ("needles"/"haystack") roles based on join type either, including for
# `right_join()` (verified: `gpu_right_join()`'s own diag is computed with
# left_view = x, right_view = y, same as every other join type).
#
# Precedence (empirically verified, all four combinations of "does a
# multiplicity violation exist" x "does an unmatched violation exist"):
# multiplicity (relationship=/auto many-to-many) always checked BEFORE
# unmatched=, and within unmatched=, x-side (no_match) always checked before
# y-side (remaining).
# =============================================================================

#' Raise a `dplyr_error_join*` condition with dplyr's own class-vector shape
#'
#' Mirrors dplyr's internal `stop_join()`/dplyr's internal `stop_dplyr()`: the final class
#' vector is `c(class, "dplyr_error_join", "dplyr_error")`, with
#' `rlang::abort()` appending `"rlang_error"`/`"error"`/`"condition"`.
#' No `call` is threaded through (unlike dplyr's own `error_call` -- the
#' user's `left_join()`/etc. call) -- this package's `lower_join()` call
#' chain doesn't preserve that frame the way dplyr's own `error_call =
#' caller_env()` threading does, and `rlang::abort()`'s own default (`call =
#' NULL`, no call shown) is fine here: `conditionMessage()`/`cnd_message()`
#' (what every test in test-dplyr-join-rows.R compares) are unaffected
#' either way -- the call only ever shows in the *printed* "Error in ...:"
#' header, never the message text itself.
#' @keywords internal
abort_join <- function(message, class) {
  rlang::abort(message, class = c(class, "dplyr_error_join", "dplyr_error"))
}

#' Raise a `dplyr_warning_join*` condition with dplyr's own class-vector shape
#'
#' Mirrors dplyr's internal `warn_join()`/dplyr's internal `warn_dplyr()`: the final class
#' vector is `c(class, "dplyr_warning_join", "dplyr_warning")`, with
#' `rlang::warn()` appending `"rlang_warning"`/`"warning"`/`"condition"`.
#' `rlang::warn()` has no `call` parameter at all (unlike `rlang::abort()`),
#' so there's nothing to suppress here.
#' @keywords internal
warn_join <- function(message, class) {
  rlang::warn(message, class = c(class, "dplyr_warning_join", "dplyr_warning"))
}

#' The shared "Each row in X must match at most 1 row in Y" error
#'
#' Mirrors dplyr's internal `stop_join_matches_multiple()` exactly -- the single
#' message-template function backing all three relationship-cardinality
#' violations below (one-to-one's two directions, one-to-many, many-to-one)
#' plus the (unreachable from any join verb this package implements --
#' dplyr's own `multiple=` never resolves to `vctrs::vec_locate_matches()`'s
#' "error"/"warning" values from any join verb; confirmed empirically by
#' grepping dplyr's whole namespace source for a literal `multiple =
#' "error"`/`"warning"`, found only in `rows_*()`, out of scope here)
#' `dplyr_error_join_matches_multiple` class dplyr itself defines for the
#' same template.
#' @param i 1-based row number to report
#' @param x_name,y_name Which table name each half of the message names
#' @param class The specific `dplyr_error_join_relationship_*` class
#' @keywords internal
stop_join_matches_multiple <- function(i, x_name, y_name, class) {
  abort_join(
    c(
      sprintf("Each row in `%s` must match at most 1 row in `%s`.", x_name, y_name),
      i = sprintf("Row %d of `%s` matches multiple rows in `%s`.", i, x_name, y_name)
    ),
    class = class
  )
}

#' May vctrs split a join's y keys into several nesting containers? (#263)
#'
#' `vctrs::vec_locate_matches()` (compute_nesting_container_info(), `src/match.c`)
#' orders y's keys into containers of nested ranges whenever more than one key
#' column remains from the first condition that is not `==` onward: two
#' inequalities (`between()`, `within()`, `overlaps()`), an inequality written
#' before an equality, `closest()` written before one. A row's matches are then visited
#' container by container, which the first-offender rule of `join_map_stats()`
#' (one ordering of y's keys) doesn't follow. `TRUE` is the conservative answer.
#' @param by A join spec as returned by [parse_join_by()]
#' @keywords internal
join_by_may_split <- function(by) {
  first <- which(by$op != "==" | by$filter != "none")
  length(first) > 0L && length(by$op) - first[[1L]] >= 1L
}

#' Does the GPU's diag say a `relationship` is violated?
#'
#' Only the existence of a violation, which doesn't depend on the order vctrs
#' visits the rows in: `many-to-one` is exact on any shape (the first x row with
#' more than one match in total) and `many-to-many` raises nothing, so neither
#' needs a second opinion.
#' @param diag The diag of `join_map_stats()`
#' @param relationship The validated `relationship`, or `NULL`
#' @keywords internal
join_relationship_violated <- function(diag, relationship) {
  switch(relationship %||% "",
    "one-to-one" = diag$left_multi_first >= 0 || diag$right_multi_first >= 0,
    "one-to-many" = diag$right_multi_first >= 0,
    FALSE
  )
}

#' The `join_by()` of a join spec
#'
#' Rebuilt from its conditions: `between()` and the like expand to the same
#' `>=`/`<=` pairs in dplyr, so vctrs sees what the user's call gave it.
#' @param by A join spec as returned by [parse_join_by()]
#' @keywords internal
join_by_from_spec <- function(by) {
  conds <- lapply(seq_along(by$op), function(i) {
    cond <- rlang::call2(by$op[[i]],
                         rlang::call2("$", quote(x), rlang::sym(by$left[[i]])),
                         rlang::call2("$", quote(y), rlang::sym(by$right[[i]])))
    if (by$filter[[i]] != "none") cond <- rlang::call2("closest", cond)
    cond
  })
  rlang::inject(dplyr::join_by(!!!conds))
}

#' Raise dplyr's own relationship error for a join the GPU found one in
#'
#' Collects the key columns of the two input tables the join ran on and joins
#' them with the real dplyr verb, the user's `by`, `multiple`, `na_matches` and
#' `relationship` and `unmatched = "drop"`: dplyr stops at the first violation,
#' in vctrs' order, and its relationship error (class, message) is raised again
#' here without a call, as the GPU's own are.
#'
#' Nothing is raised when dplyr raises no relationship error: it finds no
#' violation (the GPU kept other matches than vctrs would, e.g. with
#' `multiple = "any"`, whose pick dplyr leaves unspecified), or it fails for
#' another reason. The caller's GPU check then raises the GPU's own error,
#' naming the GPU's row.
#'
#' Cost, on this error path only: both inputs' full key columns are copied to
#' the host, and vctrs computes and allocates all the matches of the join
#' before it raises (when it finds no violation, dplyr builds the whole joined
#' key table, which is then dropped).
#' @param ast The join node
#' @param input_ptrs `list(left, right)`: the input tables
#' @param relationship The validated `relationship`
#' @keywords internal
join_relationship_recheck <- function(ast, input_ptrs, relationship) {
  by <- ast$by
  keys <- function(side) {
    plan <- .subset2(ast, side)
    cols <- unique.default(by[[side]])
    schema <- infer_schema_memo(plan)
    ptr <- gpu_select(input_ptrs[[side]], match(cols, schema$names) - 1L)
    collect_frame(new_tbl_gpu(ptr, schema = infer_schema_memo(ast_select(plan, cols))))
  }
  x <- keys("left")
  y <- keys("right")
  verb <- getExportedValue("dplyr", paste0(ast$join_type, "_join"))
  args <- list(x, y, by = join_by_from_spec(by), multiple = ast$multiple,
               na_matches = ast$na_matches, relationship = relationship)
  if (ast$join_type != "full") args$unmatched <- "drop"
  # raised outside tryCatch(), whose `error` handler would catch it again
  e <- tryCatch({
    suppressWarnings(rlang::exec(verb, !!!args))
    NULL
  }, error = function(e) e)
  relationship_classes <- paste0("dplyr_error_join_relationship_",
                                 c("one_to_one", "one_to_many", "many_to_one"))
  # any other failure: the GPU's own error stands
  if (inherits(e, relationship_classes)) {
    abort_join(c(rlang::cnd_header(e), rlang::cnd_body(e)), class = class(e)[[1L]])
  }
  invisible(NULL)
}

#' `relationship = "one-to-one"` violation
#'
#' Checks BOTH directions (unlike one-to-many/many-to-one, which each check
#' only one), in the order `vctrs::vec_locate_matches()` meets them (#263): it
#' visits the x rows in increasing order, and at x row i the x check comes
#' first (i has more than one match: the "x" error at i); only then are i's
#' matches taken in y's key order, and the first y row an earlier x row already
#' matched is the "y" error. So the "x" error wins when the first x row with
#' several matches (`left_multi`) is not after the x row at which a y row is
#' first seen matched twice (`right_multi_at`); otherwise the "y" error names
#' the y row met there (`right_multi_first`). All 0-based, -1 for none.
#' This is vctrs' order when y's keys fall into one nesting container. For a
#' join they can split into several (`join_by_may_split()`),
#' `check_nonequi_cardinality()` has dplyr raise the error first; such a join
#' gets here with a violation only when dplyr raises none
#' (`join_relationship_recheck()`), and then names the GPU's row.
#' @keywords internal
check_relationship_one_to_one <- function(left_multi, right_multi_at, right_multi_first) {
  if (left_multi < 0 && right_multi_first < 0) {
    return(invisible(NULL))
  }
  left_wins <- right_multi_first < 0 ||
    (left_multi >= 0 && left_multi <= right_multi_at)
  if (left_wins) {
    stop_join_matches_multiple(left_multi + 1L, "x", "y",
                               "dplyr_error_join_relationship_one_to_one")
  } else {
    stop_join_matches_multiple(right_multi_first + 1L, "y", "x",
                               "dplyr_error_join_relationship_one_to_one")
  }
}

#' `relationship = "one-to-many"` violation: forbids a `y` row matching
#' multiple `x` rows -- the y row vctrs meets again (`right_multi_first`, see
#' `check_relationship_one_to_one()`) -- ALWAYS reported as
#' "y matches multiple in x", regardless of any `x`-side duplication that
#' may also exist (dplyr's own `rethrow_error_join_relationship_one_to_many()`
#' hardcodes this direction, no `which`-based branch, unlike one-to-one).
#' @keywords internal
check_relationship_one_to_many <- function(right_multi_first) {
  if (right_multi_first < 0) return(invisible(NULL))
  stop_join_matches_multiple(right_multi_first + 1L, "y", "x",
                             "dplyr_error_join_relationship_one_to_many")
}

#' `relationship = "many-to-one"` violation: forbids an `x` row matching
#' multiple `y` rows (i.e. `left_multi_first`) -- ALWAYS reported as
#' "x matches multiple in y" (mirror image of one-to-many above).
#' @keywords internal
check_relationship_many_to_one <- function(left_multi) {
  if (left_multi < 0) return(invisible(NULL))
  stop_join_matches_multiple(left_multi + 1L, "x", "y",
                             "dplyr_error_join_relationship_many_to_one")
}

#' The many-to-many auto-warning (`relationship = NULL`, the default)
#'
#' Fires only when BOTH directions have a genuine duplicate (an x row
#' matching multiple y rows, AND a y row matching multiple x rows) --
#' verified empirically: a one-directional duplication pattern (e.g. many
#' x-rows sharing a key that matches a single y-row) is a many-to-one
#' pattern, not many-to-many, and does NOT warn. Mirrors
#' dplyr's internal `rethrow_warning_join_relationship_many_to_many()`'s exact
#' message (3 `i` bullets) and class.
#' @keywords internal
warn_relationship_many_to_many <- function(left_multi, right_multi_first) {
  if (left_multi < 0 || right_multi_first < 0) return(invisible(NULL))
  warn_join(
    c(
      "Detected an unexpected many-to-many relationship between `x` and `y`.",
      i = sprintf("Row %d of `x` matches multiple rows in `y`.", left_multi + 1L),
      i = sprintf("Row %d of `y` matches multiple rows in `x`.", right_multi_first + 1L),
      i = paste0("If a many-to-many relationship is expected, set `relationship = ",
                '"many-to-many"` to silence this warning.')
    ),
    class = "dplyr_warning_join_relationship_many_to_many"
  )
}

#' `unmatched = "error"`, x-side: "Each row of x must have a match in y"
#'
#' Mirrors dplyr's internal `rethrow_error_join_matches_nothing()` exactly (also the
#' handler for `na_matches`-driven "incomplete" x-side violations --
#' `rethrow_error_join_matches_incomplete()` just delegates to this same
#' function, so no separate na_matches-specific class/text is needed here).
#' @keywords internal
abort_join_matches_nothing <- function(left_unmatched) {
  abort_join(
    c(
      "Each row of `x` must have a match in `y`.",
      i = sprintf("Row %d of `x` does not have a match.", left_unmatched + 1L)
    ),
    class = "dplyr_error_join_matches_nothing"
  )
}

#' `unmatched = "error"`, y-side: "Each row of y must be matched by x"
#'
#' Mirrors dplyr's internal `rethrow_error_join_matches_remaining()` exactly.
#' @keywords internal
abort_join_matches_remaining <- function(right_unmatched) {
  abort_join(
    c(
      "Each row of `y` must be matched by `x`.",
      i = sprintf("Row %d of `y` was not matched.", right_unmatched + 1L)
    ),
    class = "dplyr_error_join_matches_remaining"
  )
}

#' Split a validated `unmatched=` value into its x-side/y-side components
#'
#' Mirrors dplyr's internal `check_unmatched()`'s own splitting (validation itself
#' already happened in `validate_join_unmatched()`): length 1 applies
#' identically to both sides (even though, per join type, only one side may
#' ever actually be consulted -- see `check_join_cardinality()`); length 2
#' (only ever passed for `inner_join()`) assigns positionally, `c(x, y)`.
#' @keywords internal
resolve_unmatched_sides <- function(unmatched) {
  if (length(unmatched) == 1) {
    list(x = unmatched, y = unmatched)
  } else {
    list(x = unmatched[[1]], y = unmatched[[2]])
  }
}

#' Raise dplyr's exact `multiple=`/`relationship=`/`unmatched=` conditions
#'
#' Called from `lower_join()` (R/lower.R)
#' immediately after a mutating join (`left`/`inner`/`full`/`right`) returns
#' its `list(ptr, diag)` result, using the `diag` from `join_map_stats()`
#' (`src/ops_join.cpp`), computed after the `multiple=` filter. Never called for
#' `semi`/`anti`/`cross` -- those join types have no `multiple=`/
#' `unmatched=`/`relationship=` in dplyr's own signatures at all.
#'
#' Precedence (empirically verified against dplyr 1.2.1, all pairwise
#' combinations of "multiplicity violation present" x "unmatched violation
#' present"): multiplicity (`relationship=` or the auto many-to-many
#' warning) is ALWAYS evaluated before `unmatched=`, and within
#' `unmatched=`, the x-side check (`no_match`, "each row of x must have a
#' match") always fires before the y-side check (`remaining`, "each row of
#' y must be matched"). Per-join-type applicability of the unmatched checks
#' mirrors dplyr's internal `standardise_join_no_match()`/
#' `standardise_join_remaining()`: x-side applies to `inner`/`right` (the
#' join types where a genuinely-unmatched x row can be silently dropped),
#' y-side applies to `inner`/`left` (where a genuinely-unmatched y row can
#' be silently dropped); `full` never reaches either branch in practice
#' since `full_join()` doesn't expose `unmatched=` at all (always passes
#' `"drop"`/`"drop"` from `full_join.tbl_gpu()`, R/join.R).
#'
#' The many-to-many auto-warning only fires when `relationship` is `NULL`
#' AND `multiple` is `"all"` (both defaults) -- explicitly verified against
#' dplyr 1.2.1: passing any non-default `multiple=` (the user is already
#' handling duplicates deliberately) or any explicit `relationship=`
#' suppresses the auto-warning entirely (an explicit `relationship=` runs
#' its own check instead, which may itself pass silently, e.g.
#' `relationship = "many-to-many"`).
#' @param diag `list(left_multi_first, right_multi_at, right_multi_first,
#'   left_unmatched_first, right_unmatched_first)` from `join_map_stats()`
#' @param join_type One of `"left"`, `"inner"`, `"full"`, `"right"`
#' @param multiple,relationship,unmatched As validated by
#'   `validate_join_multiple()`/`validate_join_relationship()`/
#'   `validate_join_unmatched()`
#' @return `invisible(NULL)`; called for its error/warning side effects only
#' @keywords internal
check_join_cardinality <- function(diag, join_type, multiple, relationship, unmatched) {
  left_multi <- diag$left_multi_first
  right_multi_at <- diag$right_multi_at
  right_multi_first <- diag$right_multi_first
  left_unmatched <- diag$left_unmatched_first
  right_unmatched <- diag$right_unmatched_first

  # ---- 1. multiplicity: relationship= (if set) or the auto many-to-many
  # warning (relationship = NULL, multiple = "all" only) -- always evaluated
  # ahead of any unmatched= check below.
  if (!is.null(relationship)) {
    switch(relationship,
      "one-to-one" = check_relationship_one_to_one(left_multi, right_multi_at, right_multi_first),
      "one-to-many" = check_relationship_one_to_many(right_multi_first),
      "many-to-one" = check_relationship_many_to_one(left_multi),
      "many-to-many" = invisible(NULL)
    )
  } else if (identical(multiple, "all")) {
    warn_relationship_many_to_many(left_multi, right_multi_first)
  }

  # ---- 2. unmatched= (x-side before y-side, applicability per join type).
  sides <- resolve_unmatched_sides(unmatched)
  check_x <- join_type %in% c("inner", "right")
  check_y <- join_type %in% c("inner", "left")

  if (check_x && identical(sides$x, "error") && left_unmatched >= 0) {
    abort_join_matches_nothing(left_unmatched)
  }
  if (check_y && identical(sides$y, "error") && right_unmatched >= 0) {
    abort_join_matches_remaining(right_unmatched)
  }

  invisible(NULL)
}

#' Route a join call to the transparent CPU fallback
#'
#' Shared by every join verb for the shapes the native GPU path doesn't
#' handle, among them:
#'   1. A `join_by()` that [join_by_natively_supported()] rejects (several
#'      `closest()` conditions, a string compared with a non-string, ...):
#'      collect the other table, then run the real dplyr verb on `.data`'s
#'      own materialized/grouped tibble via `gpu_fallback()` (the same
#'      two-table shape as `nest_join()`'s fallback, `R/fallback.R`).
#'   2. The `suffix = c("", ...)` degenerate name-collision case detected by
#'      `join_output_would_collide()` -- dplyr resolves this via a
#'      name-keyed column overwrite this package's fixed-column-count gather
#'      can't reproduce natively; falls back rather than emitting a wrong or
#'      duplicate-named result.
#' `args` is the full named-argument list the corresponding `dplyr::<verb>()`
#' call needs (using the ORIGINAL, not yet `resolve_join_keep()`-resolved,
#' user-facing values where relevant, e.g. `by`/`keep`, so dplyr's own
#' defaulting/validation runs exactly as it would for a bare call) --
#' `y_tbl` is collected once and reused across every retry-shaped caller.
#' @keywords internal
join_route_to_fallback <- function(verb_name, verb_fn, x, y, args, user_env = NULL,
                                   reason = "this join has a shape the GPU join does not support.") {
  y_plan <- y
  y <- fallback_materialize(y)
  y_tbl <- collect_other_side(y)
  # `by = character()`: dplyr's own deprecation warning would blame the
  # calling package (cuplyr) and add lifecycle's "report the issue" bullets, so
  # warn here with the user's frame and mute the copy dplyr raises inside the
  # fallback -- exactly one warning (nest_join() does the same).
  mute <- !is.null(user_env) && is_cross_by(args$by)
  if (mute) {
    warn_join_cross_by(user_env)
  }
  run <- function(tbl) {
    mute_cross_by_warning(rlang::inject(verb_fn(tbl, y_tbl, !!!args)), mute)
  }
  # dplyr's advisory many-to-many warning (relationship = NULL) fires only for
  # a call it sees as direct (`is_direct(caller_env())`, R/join-rows.R). When
  # the user's call was direct, run dplyr from a frame whose top environment
  # is the global env instead of cuplyr's namespace, so the warning survives
  # the fallback (e.g. `multiple = "warning"` on an equi join).
  if (!is.null(user_env) && join_is_direct(user_env)) {
    environment(run) <- rlang::env(
      globalenv(), verb_fn = verb_fn, y_tbl = y_tbl, args = args, mute = mute,
      mute_cross_by_warning = mute_cross_by_warning
    )
  }
  # (x the same table as y: it runs once, #110)
  gpu_fallback(verb_name, x, run, reason = reason, also = y,
               computed = fallback_same_side(x, y_plan, y))
}

#' Evaluate `expr`, muting dplyr's `by = character()` deprecation warning
#' @param expr Evaluated lazily, inside the handler.
#' @param mute When `FALSE`, `expr` is just evaluated.
#' @keywords internal
mute_cross_by_warning <- function(expr, mute = TRUE) {
  if (!mute) {
    return(expr)
  }
  withCallingHandlers(expr, lifecycle_warning_deprecated = function(w) {
    rlang::cnd_muffle(w)
  })
}

#' Coerce `y` to a `tbl_gpu` (shared by every join verb)
#'
#' Goes through [dplyr::auto_copy()]: a `tbl_gpu` `y` is returned as is, a
#' non-GPU `y` is uploaded when `copy = TRUE`, and with `copy = FALSE` dplyr's
#' "`x` and `y` must share the same src" error is raised.
#' @keywords internal
join_coerce_y <- function(x, y, copy) {
  dplyr::auto_copy(x, y, copy = copy)
}

#' Shared body of `left_join()`/`inner_join()`/`full_join()`/`right_join()`
#'
#' `unmatched = NULL` means the verb has no `unmatched=` argument
#' (`full_join()`): it is not validated, not forwarded to the CPU fallback,
#' and the node gets `"drop"`.
#'
#' Order of checks: the unsupported-`by` CPU fallback; argument validation;
#' key-type resolution (raises `dplyr_error_join_incompatible_type`);
#' the factor-level-conflict and suffix-collision fallbacks; then, for
#' `by = character()` only, dplyr's deprecation warning (emitted last so a
#' fallback, whose dplyr call warns by itself, never warns twice).
#' @keywords internal
mutating_join <- function(join_type, x, y, by, copy, suffix, keep, na_matches,
                          multiple, unmatched, relationship, user_env) {
  y <- join_coerce_y(x, y, copy)
  check_unique_join_inputs(x, y, call = rlang::caller_env())
  check_join_cols_unique(by, x, keep = keep, call = rlang::caller_env(), y = y)
  verb <- paste0(join_type, "_join")
  verb_fn <- getExportedValue("dplyr", verb)
  fallback_args <- function(reason) {
    args <- list(by = by, suffix = suffix, keep = keep, na_matches = na_matches,
                 multiple = multiple)
    if (!is.null(unmatched)) args$unmatched <- unmatched
    args$relationship <- relationship
    join_route_to_fallback(verb, verb_fn, x, y, args, user_env = user_env, reason = reason)
  }

  # element names follow dplyr's row gathering (`""` for null-extended rows)
  if (join_names_need_cpu(x, y, join_type)) {
    return(fallback_args(join_names_reason(x, y, join_type)))
  }

  # `multiple = "error"`/`"warning"` are undocumented (defunct in dplyr's NEWS)
  # but still reach vctrs and work: dplyr's CPU path is exact for every join
  # shape, so the native code only ever sees all/any/first/last.
  if (is.character(multiple) && length(multiple) == 1 &&
      multiple %in% c("error", "warning")) {
    return(fallback_args("`multiple = \"error\"`/`\"warning\"` is defunct in dplyr but still works; dplyr runs it."))
  }

  if (!join_by_natively_supported(by, x, y)) {
    return(fallback_args(join_by_fallback_reason(by, x, y)))
  }

  suffix <- validate_join_suffix(suffix)
  na_matches <- validate_join_na_matches(na_matches)
  multiple <- validate_join_multiple(multiple)
  if (!is.null(unmatched)) {
    unmatched <- validate_join_unmatched(unmatched,
                                         max_length = if (join_type == "inner") 2L else 1L)
  }
  relationship <- validate_join_relationship(relationship)

  cross_by <- is_cross_by(by)
  join_spec <- if (cross_by) join_cross_spec() else parse_join_by(by, x, y)
  # The default relationship only warns for direct all-equi calls (decided
  # here, where the verb was called, not when a lazy plan finally runs).
  if (is.null(relationship) && !join_may_warn_many_to_many(join_spec, user_env)) {
    relationship <- "many-to-many"
  }
  validate_join_cols(join_spec$left, x, "Left")
  validate_join_cols(join_spec$right, y, "Right")
  join_spec <- resolve_join_key_types(x$schema, y$schema, join_spec,
                                        x$unspecified, y$unspecified)

  key_reason <- join_key_fallback_reason(x$schema, y$schema, join_spec)
  if (!is.null(key_reason)) {
    return(fallback_args(key_reason))
  }

  # `by = character()` suffixes every common name whatever `keep` says, which
  # is what an empty spec with keep = TRUE does.
  keep_resolved <- if (cross_by) TRUE else resolve_join_keep(keep, join_spec)

  if (join_output_would_collide(x$schema, y$schema, join_spec, suffix, keep_resolved)) {
    return(fallback_args("`suffix` would give two output columns the same name; dplyr resolves the clash."))
  }

  if (cross_by) {
    warn_join_cross_by(user_env)
  }

  push_join(join_type, x, y, join_spec, suffix = suffix, keep = keep_resolved,
            na_matches = na_matches, multiple = multiple,
            unmatched = unmatched %||% "drop", relationship = relationship,
            cross_by = cross_by)
}

#' Shared body of `semi_join()`/`anti_join()` (see [mutating_join()])
#' @keywords internal
filtering_join <- function(join_type, x, y, by, copy, na_matches, user_env) {
  y <- join_coerce_y(x, y, copy)
  check_unique_join_inputs(x, y, call = rlang::caller_env())
  check_join_cols_unique(by, x, call = rlang::caller_env(), y = y)
  verb <- paste0(join_type, "_join")
  verb_fn <- getExportedValue("dplyr", verb)
  fallback_args <- function(reason) {
    join_route_to_fallback(verb, verb_fn, x, y, list(by = by, na_matches = na_matches),
                           user_env = user_env, reason = reason)
  }

  # x's rows are gathered, and so are their names (a constant name stays)
  if (!is.null(.subset2(x, "col_attrs")) && col_names_move(x)) {
    return(fallback_args(join_names_reason(x, NULL, join_type)))
  }

  if (!join_by_natively_supported(by, x, y)) {
    return(fallback_args(join_by_fallback_reason(by, x, y)))
  }

  na_matches <- validate_join_na_matches(na_matches)

  cross_by <- is_cross_by(by)
  join_spec <- if (cross_by) join_cross_spec() else parse_join_by(by, x, y)
  validate_join_cols(join_spec$left, x, "Left")
  validate_join_cols(join_spec$right, y, "Right")
  join_spec <- resolve_join_key_types(x$schema, y$schema, join_spec,
                                        x$unspecified, y$unspecified)

  key_reason <- join_key_fallback_reason(x$schema, y$schema, join_spec)
  if (!is.null(key_reason)) {
    return(fallback_args(key_reason))
  }

  if (cross_by) {
    warn_join_cross_by(user_env)
  }

  push_join(join_type, x, y, join_spec, suffix = c(".x", ".y"), keep = FALSE,
            na_matches = na_matches, cross_by = cross_by)
}

#' Mutating joins for `tbl_gpu` (`left_join()`, `inner_join()`, `full_join()`,
#' `right_join()`)
#'
#' Equi and non-equi joins on the GPU, with dplyr's `by=`/`keep=`/
#' `na_matches=`/`multiple=`/`unmatched=`/`relationship=` semantics. Row
#' order, key coalescing, suffixing and every cardinality check follow
#' `dplyr::left_join()` and friends. See "Details" for what runs on the GPU
#' and what runs in dplyr on the CPU.
#'
#' @param x,y `tbl_gpu` objects to join. If `y` is not a `tbl_gpu`, set
#'   `copy = TRUE` to upload it automatically (`tbl_gpu(y)`).
#' @param by Join specification: `NULL` (natural join on every common column
#'   name), an unnamed character vector (`c("a", "b")`, matched by identical
#'   name on both sides), a named character vector (`c("lx" = "ry")`, for
#'   differently-named keys), or a [dplyr::join_by()] spec. Key columns whose
#'   types differ are cast to their common type for matching, as in dplyr
#'   (integer/double/logical, factor/character, Date/POSIXct), and a pair
#'   with no common type raises `dplyr_error_join_incompatible_type` when the
#'   verb is called. `by = character()` (deprecated in dplyr 1.1.0, warns
#'   once) is a cross join with the usual `multiple=`/`relationship=`/
#'   `unmatched=` rules. `join_by()` conditions run on the GPU: equality
#'   (`a`, `a == b`), inequality (`>=`, `>`, `<=`, `<`, and the
#'   `between()`/`within()`/`overlaps()` helpers built from them), one
#'   `closest()` rolling condition next to any number of `==` conditions,
#'   and inequalities between two string columns. Two `closest()`
#'   conditions, `closest()` next to another inequality, and
#'   factor/logical/Date-vs-POSIXct rolling keys run in dplyr on the CPU
#'   (see `options(cuplyr.fallback = )` to be told), with the same result
#'   as dplyr.
#' @param copy Whether to upload a non-`tbl_gpu` `y` via `tbl_gpu()`.
#' @param suffix Length-2 character vector used to disambiguate colliding
#'   non-key column names (default `c(".x", ".y")`). As in dplyr, an
#'   already-taken suffixed name gets suffixed again (`val.y.y`) rather than
#'   silently colliding. A `suffix` with an empty element (`c("", "")`)
#'   that still leaves two columns with the same name runs in dplyr on the
#'   CPU, which gives dplyr's result (the right column replaces the left
#'   one, and the output has one column fewer).
#' @param ... Not used; dplyr itself requires these to be empty.
#' @param keep Whether to keep both sides' join key columns in the output.
#'   `NULL` (the default) resolves per condition, as in dplyr: an equi
#'   condition's key columns coalesce to one (the right-side copy is
#'   dropped), while a non-equi condition's columns are always kept on both
#'   sides (there is no single coalesced value for an inequality). Explicit
#'   `keep = FALSE` is only allowed when every condition is equi (otherwise
#'   it is dplyr's error); explicit `keep = TRUE` keeps and suffixes every
#'   key column on both sides.
#' @param na_matches `"na"` (default): an `NA` key matches another `NA` key,
#'   like `base::merge()`. `"never"`: `NA` keys never match anything,
#'   including another `NA`.
#' @param multiple How to resolve a left/right row matching more than one row
#'   on the other side: `"all"` (default, every match kept), `"any"`,
#'   `"first"`, or `"last"`, all on the GPU (the undocumented `"error"` and
#'   `"warning"` run in dplyr on the CPU). The default `"all"` costs nothing
#'   extra. Under right/full joins a y row that no kept pair uses is listed
#'   once as unmatched.
#' @param unmatched How to handle rows with no match: `"drop"` (default) or
#'   `"error"` (raises dplyr's `dplyr_error_join_matches_nothing`/
#'   `dplyr_error_join_matches_remaining` conditions, including the
#'   offending row number). `full_join()` has no `unmatched=` parameter,
#'   as in dplyr (it never drops a row).
#' @param relationship Optional cardinality assertion: `NULL` (default --
#'   emits dplyr's own many-to-many advisory warning whenever *both* sides
#'   have a genuine duplicate, for equality joins called directly; never for
#'   inequality/overlap joins or indirect calls, as in dplyr), `"one-to-one"`, `"one-to-many"`,
#'   `"many-to-one"`, or `"many-to-many"` (silences the advisory warning).
#'   A violation raises dplyr's `dplyr_error_join_relationship_*`
#'   condition, with its class vector and first-offending-row bullet.
#' @return A `tbl_gpu` with dplyr's own row/column contract for the given
#'   join type. `right_join()`'s row order is x-matched rows (in `x`'s own
#'   order) followed by any unmatched `y` rows appended last.
#'
#' @details
#' ## On the GPU
#' - Equi joins (`join_by(a)`, `by = "col"`, `by = c(a = "b")`): a hash
#'   join, with the rows put in dplyr's order.
#' - Non-equi and mixed `join_by()` conditions (`>=`, `>`, `<=`, `<`, and
#'   their `between()`/`within()`/`overlaps()` forms).
#' - `na_matches=`, `multiple=`, `unmatched=` and `relationship=`, with
#'   dplyr's condition classes and message text.
#' - `join_by(closest(...))` rolling joins: exactly one `closest()`
#'   condition (`>=`, `>`, `<=`, `<`) plus `==` conditions, on integer,
#'   double, Date, POSIXct or string rolling keys. Each row of `x` finds its
#'   closest rows of `y` without building the whole inequality join. Every
#'   y row tied at the closest value is returned, and
#'   `multiple=`/`unmatched=`/`relationship=` act on those matches, as in
#'   dplyr.
#' - A non-equi condition comparing two string columns: strings compare in
#'   byte (C locale) order.
#'
#' ## In dplyr on the CPU
#' These, among others, run in dplyr and the result comes back to the GPU
#' (with a notice under `options(cuplyr.fallback = "warn")`):
#' - Two `closest()` conditions, `closest()` next to another inequality, and
#'   rolling keys that are factors, logicals or a Date against a POSIXct.
#' - A non-equi condition comparing a string with a non-string column.
#' - Factor keys whose levels differ between `x` and `y`.
#' - A `Date` key joined to a `POSIXct` key in a zone other than UTC (dplyr
#'   compares the date as local midnight of that zone).
#' - `suffix = c("", ...)` when it would still produce a genuine duplicate
#'   output column name.
#' - `nest_join()` (not one of the four verbs documented here) always runs
#'   on the CPU: its result holds a list column, which a GPU table can't hold.
#'
#' @name mutating-joins
#' @rdname mutating-joins
#' @export
#' @importFrom dplyr left_join
left_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE,
                              suffix = c(".x", ".y"), ..., keep = NULL,
                              na_matches = "na", multiple = "all",
                              unmatched = "drop", relationship = NULL) {
  rlang::check_dots_empty0(...)
  mutating_join("left", x, y, by, copy, suffix, keep, na_matches, multiple,
                unmatched, relationship, user_env = rlang::caller_env())
}

#' @rdname mutating-joins
#' @export
#' @importFrom dplyr inner_join
inner_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE,
                               suffix = c(".x", ".y"), ..., keep = NULL,
                               na_matches = "na", multiple = "all",
                               unmatched = "drop", relationship = NULL) {
  rlang::check_dots_empty0(...)
  mutating_join("inner", x, y, by, copy, suffix, keep, na_matches, multiple,
                unmatched, relationship, user_env = rlang::caller_env())
}

#' @rdname mutating-joins
#' @export
#' @importFrom dplyr full_join
full_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE,
                              suffix = c(".x", ".y"), ..., keep = NULL,
                              na_matches = "na", multiple = "all",
                              relationship = NULL) {
  rlang::check_dots_empty0(...)
  # full_join() has no `unmatched=` in dplyr (every row, matched or not, is
  # always kept), so passing it lands in `...` and errors, as in dplyr.
  mutating_join("full", x, y, by, copy, suffix, keep, na_matches, multiple,
                unmatched = NULL, relationship, user_env = rlang::caller_env())
}

#' @rdname mutating-joins
#' @export
#' @importFrom dplyr right_join
right_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE,
                               suffix = c(".x", ".y"), ..., keep = NULL,
                               na_matches = "na", multiple = "all",
                               unmatched = "drop", relationship = NULL) {
  rlang::check_dots_empty0(...)
  # right_join(x, y) is native (Phase 7 J4): gpu_right_join()
  # (src/ops_join.cpp) computes matched (x, y) pairs via cudf::inner_join()
  # plus unmatched-y rows via a filtered_join anti-join, assembled so the
  # shared stable-sort/gather/coalesce pipeline (build_join_result(), used
  # by every mutating join type) reproduces dplyr's row-order contract:
  # x-matched rows in x's order, then unmatched-y rows appended last.
  mutating_join("right", x, y, by, copy, suffix, keep, na_matches, multiple,
                unmatched, relationship, user_env = rlang::caller_env())
}

#' Filtering joins for `tbl_gpu` (`semi_join()`, `anti_join()`)
#'
#' `semi_join()` keeps the rows of `x` that have a match in `y`, and
#' `anti_join()` the rows that have none, as in dplyr. Both run on the GPU.
#' As in dplyr, they take no `suffix`/`keep`/`multiple`/`unmatched`/
#' `relationship` arguments: nothing from `y` is added, so the result has
#' `x`'s columns and a subset of its rows (each kept row once, duplicates of
#' `x` included), and keeps `x`'s `group_by()` grouping.
#'
#' `by` accepts the same forms as the mutating joins (see `?mutating-joins`):
#' `NULL`, a character vector, or a [dplyr::join_by()] spec, including
#' non-equi conditions (`>=`, `>`, `<=`, `<`, `between()`/`within()`/
#' `overlaps()`). A single `closest()` condition runs on the GPU (it asks
#' whether an x row has a closest match), as do non-equi conditions over two
#' string columns; other shapes run in dplyr on the CPU, as for the mutating
#' joins (set `options(cuplyr.fallback = "warn")` to be told when; see
#' [cuplyr-fallback]).
#'
#' @param x,y `tbl_gpu` objects to join. If `y` is not a `tbl_gpu`, set
#'   `copy = TRUE` to upload it automatically.
#' @param by Join specification -- see "Details" above and `?mutating-joins`.
#' @param copy Whether to upload a non-`tbl_gpu` `y` via `tbl_gpu()`.
#' @param ... Not used; dplyr itself requires these to be empty.
#' @param na_matches `"na"` (default, `NA` keys match each other) or
#'   `"never"` (`NA` keys never match anything).
#' @return A `tbl_gpu` with `x`'s own schema, filtered to the rows that
#'   (`semi_join()`) or don't (`anti_join()`) have a match in `y`. `x`'s
#'   `group_by()` grouping is preserved; on a `.drop = FALSE` table every group
#'   of `x` is kept, including the ones the join empties, like dplyr.
#' @name semi-anti-joins
#' @rdname semi-anti-joins
#' @export
#' @importFrom dplyr semi_join
semi_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE, ...,
                              na_matches = "na") {
  rlang::check_dots_empty0(...)
  filtering_join("semi", x, y, by, copy, na_matches, user_env = rlang::caller_env())
}

#' `anti_join()` keeps the rows of `x` with no match in `y`; see
#' `?semi-anti-joins`.
#' @rdname semi-anti-joins
#' @export
#' @importFrom dplyr anti_join
anti_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE, ...,
                              na_matches = "na") {
  rlang::check_dots_empty0(...)
  filtering_join("anti", x, y, by, copy, na_matches, user_env = rlang::caller_env())
}

#' Cross join for `tbl_gpu`
#'
#' `cross_join()` pairs every row of `x` with every row of `y`, on the GPU,
#' as `dplyr::cross_join()` does. As in dplyr, there are no keys, so it takes
#' no `by`/`keep`/`na_matches`/`multiple`/`unmatched`/`relationship`
#' arguments. Also as in dplyr:
#' - All of `x`'s columns come first (in their original order), then all of
#'   `y`'s.
#' - Every column name the two tables share gets both suffixes: two tables
#'   that both have `id` and `val` give `id.x`, `val.x`, `id.y`, `val.y`,
#'   never a bare shared name.
#' - `x`'s grouping columns keep grouping the result, except a grouping
#'   column whose name gets a suffix (`"g"` -> `"g.x"`), which drops out.
#'   `y`'s grouping is ignored.
#' - A 0-row `x` or `y` gives a 0-row result with the merged columns.
#' - `copy = TRUE` with a plain `data.frame` `y` works like every other join.
#' - A side with rows but no columns repeats each row of the other side once
#'   per row it has, and two such tables give a table of
#'   `nrow(x) * nrow(y)` rows and no columns.
#'
#' @param x,y `tbl_gpu` objects. If `y` is not a `tbl_gpu`, set
#'   `copy = TRUE` to upload it automatically.
#' @param ... Not used; dplyr itself requires these to be empty.
#' @param copy Whether to upload a non-`tbl_gpu` `y` via `tbl_gpu()`.
#' @param suffix Length-2 character vector disambiguating every common
#'   column name (every shared name gets both suffixes, since there are no
#'   join keys to coalesce). A `suffix = c("", ...)` that still leaves two
#'   columns with the same name runs in dplyr on the CPU, as for the
#'   mutating joins.
#' @return A `tbl_gpu` with every row of `x` paired with every row of `y`
#'   (`nrow(x) * nrow(y)` rows), columns from `x` first then `y`. `x`'s
#'   `group_by()` grouping is preserved for any group column whose name
#'   survives suffixing unchanged.
#' @export
#' @importFrom dplyr cross_join
cross_join.tbl_gpu <- function(x, y, ..., copy = FALSE, suffix = c(".x", ".y")) {
  rlang::check_dots_empty0(...)
  y <- join_coerce_y(x, y, copy)
  check_unique_join_inputs(x, y)

  if (join_names_need_cpu(x, y, "cross")) {
    return(join_route_to_fallback("cross_join", dplyr::cross_join, x, y, list(suffix = suffix),
                                  reason = join_names_reason(x, y, "cross")))
  }

  suffix <- validate_join_suffix(suffix)

  # No keys at all -- an empty spec, `keep = TRUE` so build_join_output_info()
  # suffixes every common name (see roxygen above).
  join_spec <- list(left = character(0), right = character(0),
                    op = character(0), filter = character(0))

  # Phase 7 J6: the same `suffix = c("", ...)` degenerate name-collision
  # case the mutating joins guard against (see `join_output_would_collide()`)
  # -- computable from schemas alone, routed to the CPU fallback rather than
  # emitting a wrong/duplicate-named result.
  if (join_output_would_collide(x$schema, y$schema, join_spec, suffix, TRUE)) {
    return(join_route_to_fallback("cross_join", dplyr::cross_join, x, y, list(
      suffix = suffix
    ), reason = "`suffix` would give two output columns the same name; dplyr resolves the clash."))
  }

  push_join("cross", x, y, join_spec, suffix = suffix, keep = TRUE,
           na_matches = "na")
}
