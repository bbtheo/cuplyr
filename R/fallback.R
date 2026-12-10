# Transparent CPU fallback layer (Phase 2)
#
# Goal: every dplyr generic that doesn't yet have a GPU-native tbl_gpu method
# should still *work* on a tbl_gpu, by collecting to a tibble, running the
# real dplyr verb on the CPU, and re-uploading the result. This makes the
# entire dplyr API surface usable today; later phases replace individual
# fallbacks with GPU-native implementations one verb at a time (see
# scratchpad/todo.md Phase 3+).
#
# `gpu_fallback()` below is the single shared implementation every method in
# this file is built on -- mirroring the "one shared helper, many thin verb
# wrappers" shape used by `push_op()` (R/execute.R) for GPU-native verbs.

#' Run a dplyr verb on the CPU and re-upload the result
#'
#' The core CPU fallback primitive. Materializes any pending lazy
#' operations, collects `.data` to a tibble (restoring `group_by()` structure
#' from `.data$groups` so grouped semantics apply on the CPU exactly as they
#' would on a real `grouped_df`; a rowwise table becomes dplyr's `rowwise_df`
#' of its rowwise vars), applies `expr_fn` (which should call the
#' real dplyr verb), and re-uploads the result via [tbl_gpu()] (a `rowwise_df`
#' result goes back up as a rowwise table).
#'
#' The lazy result of a lazy `.data` carries the step's history as its `origin`
#' field (`fallback_record_origin()`), which `explain()` and `show_query()` print.
#'
#' @param verb_name Character, the verb name to use in the fallback
#'   notification (e.g. `"transmute"`, `"slice_min"`), gated by
#'   `options(cuplyr.fallback = )` (see [cuplyr_fallback_notify()]).
#' @param .data A `tbl_gpu` object.
#' @param expr_fn A function of one argument (a tibble, already grouped if
#'   `.data` was grouped) that calls the corresponding real dplyr verb and
#'   returns its result.
#' @param reason Text saying why the call runs on the CPU: the `reason` of the
#'   notice ([cuplyr_fallback_notify()], [cuplyr-fallback]). Every caller gives
#'   one; a reason made by `fallback_failed_reason()` or `shadow_screen_text()`
#'   carries the offending expression as its `"expr"` attribute. On a rowwise
#'   table it is prefixed with "rowwise table: " (`rowwise_rerun()` passes the
#'   reason its native attempt recorded).
#' @param detail Older spelling of `reason`.
#' @param expr The offending expression as text, when the whole call is not at
#'   fault (`NA`: the call as a whole goes).
#' @param also A second `tbl_gpu` (the `y` of a join, set operation or
#'   `rows_*()`; or a list of them) the fallback collects too: its size is added
#'   to the notice. It must not have pending operations (compute it first).
#' @param computed `.data` with its pending operations already run, or `NULL`
#'   (the default: they run here). A two-table route whose `y` is the same table
#'   as `.data` passes `y`'s computed table (`fallback_same_side()`), so the
#'   table's steps run once; `.data` itself still gives the result's history.
#' @param as_is Logical. If `TRUE`, `expr_fn`'s return value is always
#'   returned unchanged, never re-uploaded -- for a verb that returns
#'   metadata *about* the grouping/data rather than a transformed dataset,
#'   even when that metadata happens to be a small data frame (dplyr's own
#'   grouping-metadata queries, e.g. `group_data()`/`group_keys()`, are
#'   GPU-native and don't use it; the parameter is for any
#'   fallback verb with the same "always a plain R object" shape).
#' @return Either a new `tbl_gpu` (grouping, execution mode, and factor
#'   levels restored/round-tripped), or `expr_fn`'s raw return value
#'   unchanged when: `as_is = TRUE`; the result isn't a data frame at all
#'   (e.g. `group_map()`'s list); or the result is a
#'   data frame that contains list-columns (e.g. `nest_by()`/`group_nest()`/
#'   `nest_join()`'s nested-tibble columns), which have no GPU representation.
#'
#'   When the result is a grouped data frame whose `group_data()` keeps groups
#'   with no row that a plain regroup of its data would not have (dplyr's
#'   `dplyr_col_modify.grouped_df()` does this for a verb that leaves the group
#'   columns alone, after `filter()`/`slice()` with `.preserve = TRUE`), the
#'   returned `tbl_gpu` carries those keys as `$fixed_keys` (see
#'   `fixed_keys_of()`); verbs that regroup get none.
#' @keywords internal
gpu_fallback <- function(verb_name, .data, expr_fn, ..., as_is = FALSE, detail = NULL,
                         reason = detail, expr = NA_character_, also = NULL,
                         computed = NULL) {
  if (!is_tbl_gpu(.data)) {
    stop("gpu_fallback() requires a tbl_gpu object.", call. = FALSE)
  }

  # F49: a native rowwise attempt (rowwise_attempt()) abandons itself instead
  # of running dplyr on part of the call: bail before anything is computed.
  if (rowwise_state$depth > 0L) {
    # (the attempt's error is reported by the rerun's notice: say what is missing)
    rowwise_bail(if (is.null(reason)) "a CPU fallback was requested" else as.character(reason))
  }

  # #72: dplyr evaluates the dots again and raises its own warnings; the ones
  # this verb call's folds collected are not said twice
  fold_warn_drop()

  was_lazy <- identical(.data$exec_mode, "lazy")

  # Materialize any pending lazy ops first, per Phase 2 design: the fallback
  # always operates on a real, fully-computed GPU table.
  materialized <- if (!is.null(computed)) {
    computed
  } else if (has_pending_ops(.data)) {
    compute(.data)
  } else {
    .data
  }

  if (is.na(expr) && !is.null(attr(reason, "expr"))) {
    expr <- attr(reason, "expr")
  }
  if (!is.null(reason)) {
    attr(reason, "expr") <- NULL
  }
  if (is_rowwise_gpu(materialized)) {
    reason <- paste0("rowwise table: ", reason %||% "this call has no native rowwise form.")
  }
  size <- do.call(fallback_size, c(list(materialized), if (is_tbl_gpu(also)) list(also) else unname(also)))
  note <- cuplyr_fallback_notify(verb_name, expr, reason,
                                 rows = size$rows, cols = size$cols, bytes = size$bytes)

  # dplyr sees the frame it would have: the input's attributes and class
  # (a bare data.frame stays one), so its own result carries them (F31). A
  # rowwise table is dplyr's rowwise_df of its vars (F49): never grouped by
  # them.
  tbl <- if (is_rowwise_gpu(materialized)) {
    collect(materialized)
  } else {
    restore_frame_meta(collect_frame(materialized), materialized)
  }

  # Restore dplyr grouping metadata on the CPU side so grouped semantics
  # (per-group aggregation, grouped slice_min/slice_max, etc.) work exactly
  # as they would on a real grouped_df.
  if (length(materialized$groups) > 0 && !is_rowwise_gpu(materialized)) {
    drop <- isTRUE(materialized$group_drop %||% TRUE)
    keys <- fixed_keys_of(materialized)
    tbl <- if (is.null(keys)) {
      dplyr::group_by(tbl, !!!rlang::syms(materialized$groups), .drop = drop)
    } else {
      # (the fixed keys with their columns' attributes, as dplyr's group data
      # has them; no names, #21)
      if (!is.null(.subset2(materialized, "col_attrs"))) {
        keys <- group_keys_col_attrs(keys, materialized, fixed = TRUE)
      }
      with_fixed_groups(tbl, keys, drop)
    }
  }

  # (dplyr's errors and warnings name the user's call, not the one made here)
  result <- fallback_error_call(expr_fn, environment())(tbl)

  if (as_is || !is.data.frame(result) || has_list_column(result)) {
    return(result)
  }

  # A column with no GPU type (a difftime from `Date - Date`) can't go back up:
  # say which verb made it, not the upload's advice for an input table (#29)
  # (as the notice does, a verb built on another reports as itself)
  check_result_column_classes(result, fallback_reasons$as$verb %||% verb_name)

  # A rowwise_df result goes back up as a rowwise table (F49), like every
  # other result, so a later native verb stays on the GPU.
  if (inherits(result, "rowwise_df")) {
    new_tbl <- tbl_gpu(result, lazy = FALSE)
    return(if (was_lazy) fallback_record_origin(as_lazy(new_tbl), .data, note) else new_tbl)
  }

  # The verb may change grouping (e.g. summarise()-like verbs drop it,
  # reframe()/rowwise() may set it) -- read it back from the actual result
  # rather than assuming it's preserved.
  new_groups <- dplyr::group_vars(result)

  new_tbl <- tbl_gpu(dplyr::ungroup(result), lazy = FALSE)
  # dplyr's own result decides the attributes and class; ungroup() of a
  # grouped one would have dropped them (F31). The class rides on the upload.
  if (length(new_groups) > 0) {
    new_tbl <- with_frame_attrs(strip_frame_attrs(new_tbl), frame_attrs(result))
  }

  # `.drop` is read back the same way: a verb that keeps x's grouping (joins,
  # filter, ...) keeps its `.drop = FALSE` too.
  if (length(new_groups) > 0) {
    new_tbl <- dplyr::group_by(new_tbl, !!!rlang::syms(new_groups),
                               .drop = dplyr::group_by_drop_default(result))
    new_tbl$fixed_keys <- result_fixed_keys(result, new_groups)
  }

  if (was_lazy) {
    new_tbl <- fallback_record_origin(as_lazy(new_tbl), .data, note)
  }

  new_tbl
}

# Stop with a classed error when the CPU `result` of `verb_name` has a column
# with no GPU representation (same class rule as tbl_gpu()'s upload check, a
# subclass of its error), naming `verb_name`. A cheap class scan of the columns.
# @keywords internal
check_result_column_classes <- function(result, verb_name) {
  bad <- unsupported_column_labels(result)
  if (length(bad) == 0L) {
    return(invisible())
  }
  rlang::abort(
    c(
      paste0("`", verb_name, "()` ran on the CPU and returned column(s) ",
             paste(bad, collapse = ", "), ", which have no GPU type."),
      i = paste0("Convert them in the same call, e.g. wrap the expression in `as.numeric()` ",
                 "(`as.numeric(x, units = \"days\")` for a difftime), or return one column per matrix column.")
    ),
    class = c("cuplyr_error_unsupported_result_class", "cuplyr_error_unsupported_class"),
    call = NULL
  )
}

# #10: the lazy result of a CPU step carries what the step was, why it ran
# there and the plan it computed, as plain text (plan_origin(), R/plan-text.R),
# so explain() can still show them: the result is a fresh table whose plan
# starts at the re-upload. Set on the result's `origin` field, which the next
# verb hands to its source node (input_node()). compute() results carry none.
# @param result The lazy `tbl_gpu` the fallback returns
# @param .data The lazy `tbl_gpu` the verb was called on
# @param note What cuplyr_fallback_notify() reported
# @keywords internal
fallback_record_origin <- function(result, .data, note) {
  set_tbl_gpu_field(result, "origin", plan_origin(.data, note, result))
}

# The group keys of the grouped_df `result` when dplyr kept groups a plain
# regroup of its data would not have (the empty groups of `filter()`/`slice()`
# `.preserve = TRUE`, which `dplyr_col_modify.grouped_df()` leaves in
# `group_data()` for a verb that doesn't write a group column), else NULL.
# dplyr's own result is the oracle, so a verb that regroups (writing a group
# column, rows_*, and on a `.drop = TRUE` table arrange() or a join) yields
# NULL and `.drop = FALSE` factor expansion is not mistaken for fixed keys.
# Skipped when no group is empty.
# @keywords internal
result_fixed_keys <- function(result, new_groups) {
  gd <- dplyr::group_data(result)
  if (!any(lengths(gd$.rows) == 0L)) {
    return(NULL)
  }
  keys <- tibble::as_tibble(gd[new_groups])
  plain <- dplyr::grouped_df(dplyr::ungroup(result), new_groups,
                             drop = dplyr::group_by_drop_default(result))
  plain_keys <- tibble::as_tibble(dplyr::group_data(plain)[new_groups])
  if (nrow(keys) == nrow(plain_keys) && all(vctrs::vec_equal(keys, plain_keys, na_equal = TRUE))) {
    return(NULL)
  }
  keys
}

# TRUE if any column of `df` is a list-column (e.g. nest_by()/group_nest()'s
# nested-tibble column, nest_join()'s nested-match column). List columns have
# no cuDF representation, so gpu_fallback() returns these results as a plain
# data frame instead of attempting (and failing) to re-upload.
# @keywords internal
has_list_column <- function(df) {
  any(vapply(df, is.list, logical(1)))
}

# -----------------------------------------------------------------------------
# Why a dot goes to the CPU (F88): the reason is recorded by the decision that
# sends the dot there, never worked out afterwards.
#
# A verb call opens a collector (fallback_reasons_open(), restored by on.exit,
# so it lives exactly as long as the call). Inside it:
# - the expression parser records a cause where it gives up on the dot it is
#   parsing (fallback_cause(): a call head with no GPU handler, a type the GPU
#   hands to the CPU). ir_parse_quo() starts every dot with no cause and drops
#   the cause of a parse that succeeded (a sub-attempt that recovered);
# - the code that judges a dot claims the failure for it when it decides the
#   dot goes to the CPU (fallback_dot_failed(): the dot's index in the dots the
#   verb reports, and the pending cause or its own reason);
# - the fallback reads that claim (fallback_failed_reason()).
# A pending cause belongs to one dot: every per-dot judge loop starts a dot
# with fallback_dot_begin(), and a parse made only to test something (a type,
# a rewrite) runs inside fallback_probe(), which leaves the pending cause as
# it found it. "`f()` has no GPU implementation." is built only by
# fallback_no_gpu_text(), which says it only of a head cuplyr has no GPU
# handler for anywhere (fallback_has_gpu_handler()).
# The collector holds strings, integers and flags only (no quosure, no environment),
# and nothing is left of it once the verb returns. Recording happens only on
# failure paths; a native call pays the open/close.
# -----------------------------------------------------------------------------

fallback_reasons <- new.env(parent = emptyenv())
fallback_reasons$cur <- NULL
fallback_reasons$as <- NULL

# Open a fresh collector for a verb call; returns the one it replaces, which the
# caller restores on exit: `prev <- fallback_reasons_open()`,
# `on.exit(fallback_reasons_close(prev), add = TRUE)`.
# @keywords internal
fallback_reasons_open <- function() {
  prev <- fallback_reasons$cur
  fallback_reasons$cur <- new.env(parent = emptyenv())
  prev
}

# A warning queued on the call (fallback_queue_warning()) is raised here, once the
# call is over and its collector gone, as the bare warning R itself raised: out of
# every handler of ours, so options(warn = 2) turns it into an error as it would
# in dplyr.
# @keywords internal
fallback_reasons_close <- function(prev) {
  queued <- fallback_reasons$cur$queued
  fallback_reasons$cur <- prev
  if (!is.null(queued)) {
    for (w in queued) {
      warning(w)
    }
  }
  invisible(NULL)
}

# A plain warning R raised while it forced a promise inside an evaluation of ours,
# which no later evaluation (our parse, dplyr's rerun) will raise again (rule P,
# ir_fold_eval()): kept on the verb call's collector, raised bare when the call
# ends (fallback_reasons_close()). Outside a verb call, raised at once.
# @keywords internal
fallback_queue_warning <- function(w) {
  col <- fallback_reasons$cur
  if (is.null(col)) {
    warning(w)
  } else {
    queued <- col$queued %||% list()
    queued[[length(queued) + 1L]] <- w
    col$queued <- queued
  }
  invisible(NULL)
}

# F83: the verb call has screened its dots with impure_const_call_text() and
# every column-free call in them is pure. The mark lives on the call's collector,
# so it ends with the call and a verb nested inside a dot has none of its own
# (ir_fold_eval() reads it). No collector, no mark.
# @keywords internal
fallback_mark_screened <- function() {
  col <- fallback_reasons$cur
  if (!is.null(col)) {
    col$screened <- TRUE
  }
  invisible(NULL)
}

# @keywords internal
fallback_is_screened <- function() {
  col <- fallback_reasons$cur
  !is.null(col) && isTRUE(col$screened)
}

# Record `reason` as the cause the parse in progress gives up for (the first one
# recorded since the dot's parse began wins: the innermost failing call).
# @keywords internal
fallback_cause <- function(reason) {
  col <- fallback_reasons$cur
  if (!is.null(col) && is.null(col$cause)) {
    col$cause <- reason
  }
  invisible(NULL)
}

# A judge starts dot `i`: whatever cause is pending belongs to an earlier dot
# (or a probe) and is dropped, so only this dot's own parse can supply its
# reason. Every per-dot judge loop calls it first (ir_parse_quo() does the
# same for the dot it parses).
# @keywords internal
fallback_dot_begin <- function() {
  col <- fallback_reasons$cur
  if (!is.null(col)) {
    col$cause <- NULL
  }
  invisible(NULL)
}

# Evaluate `expr`, a parse made only to test something (a type, a shape),
# leaving the pending cause as it was: a probe never supplies a reason.
# @keywords internal
fallback_probe <- function(expr) {
  col <- fallback_reasons$cur
  if (is.null(col)) {
    return(expr)
  }
  saved <- col$cause
  on.exit(col$cause <- saved, add = TRUE)
  expr
}

# A verb built on another (count()'s `wt` is summed by a summarise() it
# calls) reports a fallback of the inner verb as its own: `verb`, and `expr`
# (the user's argument text) for a notice that names an expression, which can
# only be the one it built from that argument. Returns the setting it
# replaces, for the caller's on.exit(fallback_notice_restore(prev)).
# @keywords internal
fallback_notice_as <- function(verb, expr) {
  prev <- fallback_reasons$as
  fallback_reasons$as <- list(verb = verb, expr = expr)
  prev
}

# @keywords internal
fallback_notice_restore <- function(prev) {
  fallback_reasons$as <- prev
  invisible(NULL)
}

# The cause pending since the last parse began, removed from the collector.
# @keywords internal
fallback_cause_take <- function() {
  col <- fallback_reasons$cur
  if (is.null(col)) {
    return(NULL)
  }
  cause <- col$cause
  col$cause <- NULL
  cause
}

# The verb judged its dot `dot` to go to the CPU, for `reason` (by default the
# cause the parse just recorded; NULL when nothing is known). `dot` is the index
# of the dot in the list the verb reports (NA: the dots as a whole), or the dot
# itself (a quosure, kept as its text). The last claim of the call is the one
# read: a judge claims for the dot it stops at.
# @keywords internal
fallback_dot_failed <- function(dot, reason = fallback_cause_take()) {
  col <- fallback_reasons$cur
  if (is.null(col)) {
    return(invisible(NULL))
  }
  if (rlang::is_quosure(dot)) {
    dot <- notice_expr_text(dot)
  }
  col$failed <- list(dot = dot, reason = reason)
  col$cause <- NULL
  invisible(NULL)
}

# The claim of the call (`list(dot, reason)`), or NULL.
# @keywords internal
fallback_failed <- function() {
  col <- fallback_reasons$cur
  if (is.null(col)) NULL else col$failed
}

# Re-index the claim through `origin` (the user's dot each judged dot comes
# from, as in the "provenance" of expand_across_dots()).
# @keywords internal
fallback_failed_remap <- function(origin) {
  col <- fallback_reasons$cur
  rec <- if (!is.null(col)) col$failed
  if (!is.null(rec) && is.numeric(rec$dot) && !is.na(rec$dot) && rec$dot <= length(origin)) {
    col$failed$dot <- origin[[rec$dot]]
  }
  invisible(NULL)
}

#' The reason a verb call's dot goes to the CPU
#'
#' Reads what the call's own decision recorded (see the collector notes in
#' `R/fallback.R`): the reason claimed for the failing dot, with that dot's text
#' as the `"expr"` attribute (which `gpu_fallback()` takes as the notice's
#' `expr`). Call it only right after the judge of the dots said one fails.
#'
#' @param dots The dots the claim's index refers to (the user's)
#' @param default The verb's own reason, used when the call claimed no dot or
#'   the claim names no cause (then without, or with, an `expr`)
#' @return A reason string, with an `"expr"` attribute when a dot is known
#' @keywords internal
fallback_failed_reason <- function(dots, default) {
  rec <- fallback_failed()
  if (is.null(rec)) {
    return(default)
  }
  expr <- if (is.character(rec$dot)) {
    rec$dot
  } else if (!is.na(rec$dot) && rec$dot >= 1L && rec$dot <= length(dots)) {
    notice_expr_text(dots[[rec$dot]])
  } else {
    NA_character_
  }
  structure(rec$reason %||% default, expr = expr)
}

# Call heads that are syntax or helpers some verb runs on the GPU without an
# expression-engine op of their own: sort and pronoun syntax, the across()
# family and its selection helpers, the context helpers some verb rewrites.
fallback_syntax_heads <- c(
  "desc", "$", "[[", "(", "~", "function", "c", "c_across",
  "across", "if_any", "if_all", "pick", "where", "everything", "all_of",
  "any_of", "contains", "matches", "num_range", "last_col",
  "cur_group_id", "cur_group", "cur_group_rows", "cur_column", "n", "range"
)

# TRUE when cuplyr runs `name()` on the GPU somewhere: an expression-engine op
# (not one only cuplyr's own rewrites build, ir_internal_ops), a head the
# parser treats before the registry, a summarise() reducer, or syntax
# (fallback_syntax_heads). Fallback paths only.
# @keywords internal
fallback_has_gpu_handler <- function(name) {
  op <- ir_op_alias(name)
  (!is.null(ir_call_registry[[op]]) && match(op, ir_internal_ops, 0L) == 0L) ||
    match(name, c(ir_pre_registry_fns, agg_functions, fallback_syntax_heads), 0L) > 0L
}

# The one builder of "`f()` has no GPU implementation." (F88). It is said only
# of a function cuplyr has no GPU handler for anywhere
# (fallback_has_gpu_handler()); for one it has, the dot fell back for its
# shape, which `shape` says (the caller knows it), else a generic text that is
# true of any such head.
# @keywords internal
fallback_no_gpu_text <- function(name, shape = NULL) {
  if (!fallback_has_gpu_handler(name)) {
    return(sprintf("`%s()` has no GPU implementation.", name))
  }
  shape %||% sprintf("`%s()` runs on the GPU, but not in this form here; dplyr evaluates it.", name)
}

# The reason the parser records for a type signal it turns into "unsupported".
# @keywords internal
fallback_type_text <- function(cnd) {
  paste0("unsupported type: ", sub("\\.$", "", trimws(conditionMessage(cnd))), ".")
}

# The other side `y` of a two-table fallback, computed if it holds pending ops,
# so the notice can size it from the table it is about to collect (collect()
# would run the plan anyway; the closure then reads the computed table).
# @keywords internal
fallback_materialize <- function(y) {
  if (has_pending_ops(y)) compute(y) else y
}

# `x` computed for gpu_fallback()'s `computed` when it is the same table as the
# other side (same_pending_plan() of x and `y_plan`, the other side before
# fallback_materialize() made `y` of it): y's computed table with x's own
# metadata, so a table joined with itself runs once, as in dplyr (#110). Else
# NULL.
# @keywords internal
fallback_same_side <- function(x, y_plan, y) {
  if (same_pending_plan(x, y_plan)) {
    computed_tbl(x, .subset2(y, "ptr"), .subset2(y, "schema"))
  }
}

# Collect the "other side" of a two-table verb (join, set operation, rows_*)
# to a plain data frame if it's a tbl_gpu (materializing pending lazy ops via
# collect()'s own compute() call), or pass a plain data.frame through as-is.
# @keywords internal
collect_other_side <- function(y) {
  if (is_tbl_gpu(y)) {
    return(restore_frame_meta(collect_frame(y), y))
  }
  y
}

# =============================================================================
# rowwise()
#
# rowwise() itself is native, see R/rowwise.R (F49).
#
# reframe() moved to R/reframe.R (native for the quantile()/range()/literal
# shapes, F22; the rest is the whole-call fallback there).
#
# distinct() moved to R/distinct.R (GPU-native, Phase 3) -- see ast_distinct
# (R/ast.R), lower_distinct() (R/lower.R), gpu_distinct() (src/ops_distinct.cpp).
# transmute() moved to R/mutate.R, and glimpse() to R/glimpse.R (both
# GPU-native, Phase 3 task 4) -- see transmute.tbl_gpu()/parse_mutate_dots()
# (R/mutate.R) and glimpse.tbl_gpu() (R/glimpse.R).
# =============================================================================

#' CPU fallback methods for dplyr verbs without a GPU-native implementation
#'
#' `cuplyr` implements every dplyr generic on `tbl_gpu`, but not every one of
#' them runs natively on the GPU. The methods documented here provide a
#' *transparent CPU fallback*: they materialize any pending lazy operations,
#' [collect()] `.data` to a tibble (restoring `group_by()` structure from
#' `.data`'s grouping so grouped semantics apply exactly as on a real
#' `grouped_df`), run the real dplyr verb on the CPU, and re-upload the
#' result via [tbl_gpu()] -- restoring grouping (read back from the verb's
#' actual result, since some verbs change it), execution mode (lazy stays
#' lazy), and factor levels.
#'
#' Verbs whose result isn't a data frame at all (e.g. [dplyr::group_map()]'s
#' list), or whose result is a data frame
#' containing list-columns with no GPU representation (e.g.
#' [dplyr::nest_by()], [dplyr::group_nest()], [dplyr::nest_join()]'s nested
#' match column), are returned as plain R objects rather than re-uploaded.
#'
#' A GPU key match for `nest_join()`/`group_nest()`/`nest_by()` was measured and
#' does not pay (the time is building the nested tibbles on the host), so they
#' stay CPU fallbacks.
#'
#' Every fallback calls [cuplyr_fallback_notify()], so
#' `options(cuplyr.fallback = "warn")` (or `"error"`) can be used to surface
#' (or forbid) accidental fallbacks in code that's expected to stay fully
#' GPU-native. The notice names the verb, the expression, the reason and the
#' size collected; see [cuplyr-fallback].
#'
#' @param .data,x,y,tbl,.tbl A `tbl_gpu` object (or, for `y`/two-table verbs,
#'   optionally a plain `data.frame`).
#' @param ... Passed through to the corresponding dplyr verb.
#' @name fallback-verbs
#' @keywords internal
NULL

#' @rdname fallback-verbs
#' @export
#' @importFrom dplyr do
#
# Phase 11 L7: do() IS an ordinary S3 generic (dplyr exports do.data.frame/
# do.grouped_df/do.rowwise_df/do.NULL, but no do.default) -- confirmed
# empirically (test-first, per the repo's STRICT mandate) that calling
# dplyr::do() on a tbl_gpu before this method existed hard-errored with "no
# applicable method for 'do' applied to an object of class \"c('tbl_gpu',
# 'tbl')\"", never reaching any fallback at all. gpu_fallback() already
# restores group_by() structure on the collected tibble when `.data` was
# grouped, so dispatching through it here is enough to route to real
# dplyr's do.grouped_df for a grouped tbl_gpu, or do.data.frame for an
# ungrouped one -- no bespoke per-group logic needed.
#
# `do()`'s named-dots form (e.g. `do(models = lm(y ~ x, data = .))`)
# produces a data frame with LIST columns (one model object per group) --
# `gpu_fallback()`'s existing `has_list_column()` check already returns
# that as a plain tibble rather than attempting (and failing) to re-upload
# it, exactly like `nest_by()`/`group_nest()`.
do.tbl_gpu <- function(.data, ...) {
  dots <- rlang::enquos(...)
  gpu_fallback("do", .data, function(tbl) {
    dplyr::do(tbl, !!!dots)
  }, reason = "do() runs arbitrary R code on each group's data frame.")
}

# =============================================================================
# slice() family
#
# slice()/slice_head()/slice_tail()/slice_min()/slice_max()/slice_sample()
# moved to R/slice.R (GPU-native for ungrouped input, Phase 3 task 2;
# grouped/`by=` Phase 5 task W7; slice_sample() Phase 5 task W8) -- see
# ast_slice (R/ast.R), lower_slice() (R/lower.R), src/ops_slice.cpp, and
# (for slice_sample()) slice_sample_native() in R/slice.R, which has no
# AST node at all. Each of those verbs still calls through to
# gpu_fallback() itself for the cases that remain out of scope: grouped
# input, on-the-fly `by=`/`.by=` grouping, and (for slice()) index
# expressions the GPU-native path can't evaluate without a data mask;
# slice_sample() falls back only for `weight_by=` (needs arbitrary R-side
# probability weighting `sample.int()` doesn't need to reproduce here,
# since gpu_fallback() re-runs real dplyr, which already gets it right).
# =============================================================================

# =============================================================================
# rename() / rename_with() / relocate() / pull()
#
# Moved to R/rename.R, R/relocate.R, R/pull.R (GPU-native/schema-only,
# Phase 3 task 3) -- see ast_rename (R/ast.R), lower_rename() (R/lower.R).
# rename()/rename_with() build an ast_rename node directly; relocate()
# reuses ast_select (a plain column reorder) and stacks an ast_rename node
# on top only when the relocate also renamed a column; pull() is a
# terminal verb with no AST node (materializes + collects, then picks out
# the requested column in R).
# =============================================================================

# =============================================================================
# count() / tally() / add_count() / add_tally()
#
# Moved to R/count.R (GPU-native, Phase 3 task 5) -- see count.tbl_gpu(),
# tally.tbl_gpu(), add_count.tbl_gpu() (all sugar over group_by()/
# summarise()/mutate()/arrange(), no CPU round-trip). add_count()'s
# per-row broadcast is mutate()'s general window/aggregate machinery
# (Phase 5; the narrow join-back-based grouped_aggregate_mutate() this used
# to route through was deleted in Phase 5 task W9). add_tally() is a plain
# (non-generic) dplyr function and needs no tbl_gpu method at all:
# R/group-by.R's tbl_vars.tbl_gpu() plus mutate()'s window/aggregate
# support are enough for the real dplyr::add_tally() to work transparently.
# =============================================================================
# Two-table verbs: joins without a GPU-native path, set operations, rows_*
#
# semi_join()/anti_join() moved to R/join.R (GPU-native via
# cudf::filtered_join, Phase 7 J2) -- see semi_join.tbl_gpu()/
# anti_join.tbl_gpu(), ast_join()'s "semi"/"anti" join_type (R/ast.R),
# lower_join() (R/lower.R), gpu_semi_anti_join() (src/ops_join.cpp).
# cross_join() moved to R/join.R (GPU-native via cudf::cross_join,
# Phase 7 J3) -- see cross_join.tbl_gpu(), ast_join()'s "cross" join_type
# (R/ast.R), lower_join() (R/lower.R), gpu_cross_join() (src/ops_join.cpp).
# union()/union_all()/intersect()/setdiff()/setequal()/symdiff() moved to
# R/sets.R (GPU-native, composed from bind_rows()/distinct()/semi_join()/
# anti_join(), Phase 8) -- see union.tbl_gpu() et al., and
# check_set_op_compatible() for the dplyr-mirrored column-compatibility
# checks. Each still falls back to CPU evaluation (via gpu_fallback(),
# same shape as every verb below) for the narrow factor-column edge cases
# R/sets.R's own docs describe.
# =============================================================================

#' @rdname fallback-verbs
#' @export
#' @importFrom dplyr nest_join
nest_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE, keep = NULL,
                               name = NULL, ...,
                               na_matches = c("na", "never"), unmatched = "drop") {
  rlang::check_dots_empty0(...)
  # dplyr names the list column after the `y` expression (`as_label(enexpr(y))`);
  # taken before `y` is collected so it isn't the collected copy's name.
  name <- name %||% rlang::as_label(rlang::enexpr(y))
  user_env <- rlang::caller_env()
  # (dplyr's own error would name its internal call, `dplyr::nest_join(tbl, ...)`)
  check_join_cols_unique(by, x, keep = keep, call = rlang::current_env(), y = y)
  # The copy rule of every GPU join: a host `y` needs `copy = TRUE`, else
  # dplyr's auto_copy() error. Only the check is wanted here (the result is
  # discarded): nest_join() pieces keep y's own class, so a host `y` is not
  # round-tripped through the GPU.
  if (!is_tbl_gpu(y) && !isTRUE(copy)) {
    join_coerce_y(x, y, copy)
  }
  # dplyr nests pieces of y's own class (dplyr_reconstruct(template = y)): a
  # grouped or rowwise tbl_gpu y is collected with its grouping (F49).
  y_plan <- y
  y <- fallback_materialize(y)
  y_tbl <- if (is_tbl_gpu(y)) collect(y) else collect_other_side(y)
  # `by = character()`: dplyr's own deprecation warning would blame the
  # calling package (cuplyr), so warn here with the user's frame and mute
  # the copy dplyr raises inside the fallback -- exactly one warning.
  cross_by <- is_cross_by(by)
  if (cross_by) {
    warn_join_cross_by(user_env)
  }
  gpu_fallback("nest_join", x, function(tbl) {
    mute_cross_by_warning(
      dplyr::nest_join(tbl, y_tbl, by = by, copy = copy, keep = keep, name = name,
                       na_matches = na_matches, unmatched = unmatched),
      cross_by
    )
  }, reason = "nest_join() builds a list column of data frames, which has no GPU form.", also = y,
     computed = fallback_same_side(x, y_plan, y))
}

# rows_insert()/rows_append()/rows_update()/rows_patch()/rows_upsert()/
# rows_delete() moved to R/rows.R (GPU-native, F26); their data-dependent errors
# and shapes outside the native allowlist still run through gpu_fallback().

# =============================================================================
# Grouping introspection & iteration
#
# group_data()/group_keys()/group_rows()/group_indices()/group_size()/
# n_groups() moved to R/group-by.R (GPU-native, Phase 9 task 1) -- see
# compute_group_data() (the shared `gpu_group_info()`-backed query) and
# each verb's own method there. The iteration family below
# (group_map()/group_modify()/group_nest()/nest_by())
# inherently produces R-side objects (a user-function's arbitrary return
# value, or a list-column data frame) and stays on the CPU fallback --
# group_map()'s .f needs real data frames, group_nest()'s list-column is
# caught by has_list_column(). group_split() is GPU-native (below).
# group_trim() is GPU-native (F27, R/group-by.R).
# =============================================================================

#' Split a GPU table into one GPU table per group (dplyr backend method)
#'
#' [dplyr::group_split()] on a `tbl_gpu` runs on the GPU. It groups by `...`
#' (or uses the existing groups), finds the rows of each group (groups in
#' sorted key order, `NA` last, as [group_data()] gives them, empty groups
#' included), puts the rows in group order and cuts the table into one piece
#' per group. The pieces are `tbl_gpu` tables, as dplyr's pieces have the
#' class of the ungrouped input, and the `list_of` prototype is a 0-row
#' `tbl_gpu`. A table left with no columns (every column dropped by `.keep =
#' FALSE`) runs in dplyr on the CPU.
#'
#' @inheritParams dplyr::group_split
#' @param keep Defunct, use `.keep`.
#' @return A [vctrs::list_of()] of `tbl_gpu` tables.
#' @export
#' @importFrom dplyr group_split
group_split.tbl_gpu <- function(.tbl, ..., .keep = TRUE, keep = lifecycle::deprecated()) {
  if (lifecycle::is_present(keep)) {
    lifecycle::deprecate_stop("1.0.0", "group_split(keep = )", "group_split(.keep = )",
                              env = asNamespace("dplyr"))
  }
  if (is_rowwise_gpu(.tbl)) {
    return(rowwise_cpu(.tbl, "group_split"))
  }

  if (length(.tbl$groups) > 0L) {
    if (...length() > 0L) {
      # same call dplyr's warn_ignores_dots() makes, so the text matches
      cli::cli_warn(paste(
        "Calling {.fn group_split} on a {.cls grouped_df} ignores `...`.",
        "Please use {.code group_by(..., .add = TRUE) |> group_split()}."
      ))
    }
    data <- .tbl
  } else {
    data <- group_by(.tbl, ...)
  }
  if (has_pending_ops(data)) {
    data <- compute(data)
  }

  out <- ungroup(data)
  if (!isTRUE(.keep) && length(data$groups) > 0L) {
    out <- dplyr::select(out, -dplyr::all_of(data$groups))
    if (has_pending_ops(out)) {
      out <- compute(out)
    }
  }
  if (length(out$schema$names) == 0L) {
    return(gpu_fallback("group_split", .tbl, function(tbl) {
      dplyr::group_split(tbl, ..., .keep = .keep)
    }, reason = "the table has no columns left to split."))
  }

  rows <- compute_group_data(data)$.rows
  sizes <- lengths(rows)
  # no reordering needed when everything is one group (ungrouped input)
  idx0 <- if (length(data$groups) == 0L) integer() else as.integer(unlist(rows, use.names = FALSE)) - 1L
  ptrs <- wrap_gpu_call("group_split", gpu_split_rows(out$ptr, idx0, as.integer(sizes)))

  # vctrs::unspecified() columns: the select() above and group_by()'s
  # computed-key mutate both drop the marker, so take it from before them.
  # A computed key that overwrites an unspecified column is no longer one.
  unspecified <- union(
    data[["unspecified"]],
    setdiff(.tbl[["unspecified"]], data$groups)
  )
  wrap <- function(ptr) {
    carry_frame_meta(
      new_tbl_gpu(ptr = ptr, schema = out$schema, exec_mode = .tbl$exec_mode,
                  unspecified = unspecified),
      out
    )
  }
  ptype <- wrap(wrap_gpu_call("group_split", gpu_slice_head(out$ptr, 0, FALSE)))
  # Every chunk is the ptype with its own pointer (F61): wrap() once per call,
  # not once per group.
  template <- unclass(ptype)
  chunk_class <- class(ptype)
  chunks <- lapply(ptrs, function(ptr) {
    chunk <- template
    chunk[["ptr"]] <- ptr
    class(chunk) <- chunk_class
    chunk
  })
  vctrs::new_list_of(chunks, ptype = ptype)
}

#' @rdname fallback-verbs
#' @export
#' @importFrom dplyr group_map
group_map.tbl_gpu <- function(.data, .f, ..., .keep = FALSE) {
  gpu_fallback("group_map", .data, function(tbl) {
    dplyr::group_map(tbl, .f, ..., .keep = .keep)
  }, reason = "group_map() calls your function on each group's data frame.")
}

#' @rdname fallback-verbs
#' @export
#' @importFrom dplyr group_modify
group_modify.tbl_gpu <- function(.data, .f, ..., .keep = FALSE) {
  gpu_fallback("group_modify", .data, function(tbl) {
    dplyr::group_modify(tbl, .f, ..., .keep = .keep)
  }, reason = "group_modify() calls your function on each group's data frame.")
}

#' @rdname fallback-verbs
#' @export
#' @importFrom dplyr group_nest
group_nest.tbl_gpu <- function(.tbl, ..., .key = "data", keep = FALSE) {
  # `...` is forwarded as is (not enquos()+inject()) so `.drop = TRUE` reaches
  # group_by() as a value; dplyr itself raises the grouped-input dots warning.
  gpu_fallback("group_nest", .tbl, function(tbl) {
    dplyr::group_nest(tbl, ..., .key = .key, keep = keep)
  }, reason = "group_nest() builds a list column of data frames, which has no GPU form.")
}

#' @rdname fallback-verbs
#' @export
#' @importFrom dplyr nest_by
nest_by.tbl_gpu <- function(.data, ..., .key = "data", .keep = FALSE) {
  # `...` forwarded unchanged, see group_nest.tbl_gpu().
  gpu_fallback("nest_by", .data, function(tbl) {
    dplyr::nest_by(tbl, ..., .key = .key, .keep = .keep)
  }, reason = "nest_by() builds a list column of data frames, which has no GPU form.")
}
