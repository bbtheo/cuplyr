# GPU-native slice() family (Phase 3 task 2: ungrouped; Phase 5 task W7:
# grouped/`by=`/`.by=`; Phase 5 task W8: slice_sample())
#
# Covers slice()/slice_head()/slice_tail()/slice_min()/slice_max()/
# slice_sample(), for ungrouped input, `group_by()`-grouped input, and
# on-the-fly `by=`/`.by=` grouping. `slice_sample()`'s native path
# (bottom of this file) is architecturally different from the other four:
# there is no AST node at all -- indices are generated on the CPU (to
# reproduce dplyr's own R-level RNG stream bit-for-bit) and only the
# final gather runs on the GPU, via the existing `gpu_slice_indices()`
# primitive. `weight_by=` still always falls back to CPU (R/fallback.R
# no longer defines `slice_sample.tbl_gpu` -- it moved here).
#
# `slice_group_mode()` below is the single place that classifies a call's
# grouping ("none" / "group_by" / "by"), shared by all four verbs. "none"
# keeps using the dedicated ungrouped C++ kernels (`gpu_slice_head()`/
# `gpu_slice_tail()`/`gpu_slice_indices()`/`gpu_slice_rank()`,
# `src/ops_slice.cpp`) unchanged from Phase 3.2. "group_by"/"by" route
# through `slice_grouped_native()`, a pure-R *desugar* built with ZERO new
# GPU primitives: it composes the existing window/mutate/filter/arrange/
# select AST machinery (Phase 5 W1-W6) into the same handful of ops for
# every grouped slice_* shape (see that function's own docs for the full
# node sequence). Only genuinely unsupported grouped shapes -- an
# `order_by` expression the IR can't parse, or a `slice(i)` index vector
# with duplicates/reordering (dplyr's own arbitrary per-group gather can't
# be expressed as a single membership predicate) -- still fall back to CPU.
#
# Grouped slice_min()/slice_max() on a numeric or date key (the types in
# `topk_key_types`; F115) skip that desugar: `slice_rank_grouped()` pushes one
# `ast_slice(mode = "rank_grouped")` node, which `lower_slice()` runs as
# `gpu_slice_rank_grouped()` (src/ops_slice.cpp): stable radix sorts of the row
# positions (key, missing-key flag, group), in-group ranks from a sorted
# groupby scan, one mask for the survivors and one gather. Same rows and order
# as the desugar (group order, or first appearance for `by=`; rank order inside
# a group). Any other key type (strings, factors, logicals) and the option
# `cuplyr.topk_path = "sort"` keep the desugar.
#
# Row-count-dependent resolution (the n=/prop= clamp for head/tail/rank,
# and slice()'s index-vector validation/negative-index handling) is
# deliberately NOT done here in R for the UNGROUPED path: for a lazy
# pipeline, the input's actual row count isn't known until upstream ops
# actually execute, so it can't be computed at parse time. Instead the
# *raw*, unresolved amount/indices are stored on the AST node (see
# R/ast.R::ast_slice()) and resolved in C++ at lowering time, once the real
# input table (and its real row count) exists -- see R/lower.R::lower_slice()
# and src/ops_common.hpp::compute_slice_size(). The GROUPED path (below)
# can't reuse that C++ resolution (there is no single scalar `nrow` -- every
# group has its own size), so it expresses the identical clamp rule as a
# per-row IR expression instead (`slice_grouped_native()`'s "size" mutate
# step), broadcasting each group's own row count (a real window-computed
# column, not a compile-time scalar) through the same formula.
#
# Semantics (verified empirically against dplyr 1.2.1 before implementation,
# cross-checked against dplyr's own `get_slice_size()`/`slice_rank_idx()`
# source):
#   - slice(1:3), slice(c(3,1,1)) (duplicates + reordering both allowed),
#     slice(-(1:2)) (negative = drop), slice(0) (empty), out-of-range
#     indices silently dropped, mixing positive/negative errors, NA dropped,
#     fractional indices error, slice() with no dots returns 0 rows (dplyr's
#     own behavior: `vec_c()` of zero chunks is `integer(0)`). This full
#     generality (arbitrary reordering/duplication of positive indices) is
#     ungrouped-only; the grouped desugar (below) only handles a strictly
#     increasing, duplicate-free positive index vector, or any set of
#     negative indices (order/duplicates never matter for a "drop these"
#     set) -- anything else falls back to CPU.
#   - slice_head()/slice_tail(): `n=`/`prop=` resolve via
#     clamp(0, floor(amount), nrow) when amount >= 0, else
#     clamp(0, ceiling(nrow + amount), nrow) -- prop is `amount * nrow`
#     substituted into that same rule. Default (neither given) is n = 1.
#     Grouped: `nrow` is each GROUP's own row count, not the whole table's.
#   - slice_min()/slice_max(): same n=/prop= rule as above (confirmed
#     negative `n` is accepted, not just for head/tail). `with_ties = TRUE`
#     (default) uses SQL-RANK()-style tie cutoff (the result can exceed
#     `n`); `with_ties = FALSE` uses first-occurrence/stable-position
#     cutoff (result is exactly `n`, or fewer if the table is smaller).
#     `na_rm = FALSE` (default): NA rows in `order_by` always sort *last*
#     regardless of min/max direction and can appear in the result once
#     `n`/`prop` reaches past the non-NA count. Result row order follows
#     `order_by` (ascending for min, descending for max), NOT original row
#     order -- confirmed empirically. A computed `order_by` (e.g.
#     `slice_min(df, x + y)`) never appears as an output column, matching
#     dplyr.
#   - Grouped (`group_by()`) output for EVERY slice_* variant is reordered
#     into ascending GROUP-KEY order (NA-key group sorted last -- matching
#     `arrange(group_cols)`'s own ascending-NA-last convention), with each
#     group's own surviving rows kept in their original relative order (or,
#     for slice_min()/slice_max(), in `order_by` order, NA last regardless
#     of direction). This is a genuine reordering relative to the input's
#     physical row order (confirmed empirically: unsorted/interleaved group
#     values still come back sorted 1, 2, 3, NA).
#   - `by=`/`.by=` output for EVERY slice_* variant -- including
#     slice_min()/slice_max(), NOT just the positional variants -- is
#     ordered by each GROUP's FIRST-APPEARANCE position in the original
#     (pre-slice) table, NOT ascending group-key order, and NOT the literal
#     original row order of the surviving rows either (confirmed
#     empirically with a case where a group's surviving row is physically
#     LATER in the table than another group's, yet the first group still
#     comes first in the output because ITS group label appeared earlier)
#     -- exactly analogous to `summarise(.by=)`'s already-documented
#     first-appearance rule (section 6 of
#     `scratchpad/phase5_window_design.md`), extended here to `slice()`.
#     This is a correction to that design doc's own assumption ("`.by`
#     preserves original row order") for the min/max case, and clarifies it
#     for the positional case: the row order that's "preserved" is the
#     group's first-appearance order, which only happens to coincide with
#     literal original row order when a `by=` column's groups are already
#     contiguous in the input (the common case, but not the general rule).
#     Result is always ungrouped, matching `.by=`'s general contract.
#   - (Historical note, resolved in Phase 6 task 6.1) `arrange(desc(x))` in
#     cuplyr used to diverge from real dplyr 1.2.1 (which sorts NA last for
#     BOTH directions) by sorting NA FIRST for descending order --
#     `slice_grouped_native()` was written against that buggy behavior and
#     so builds its OWN NA-last sort key for `order_by` (an `is.na()`
#     indicator column, `..slice_na..`, as an explicit sort key ahead of
#     `order_by` itself) rather than relying on a plain `desc(order_by)`
#     arrange. Phase 6 task 6.1 fixed `gpu_arrange()`
#     (src/ops_arrange.cpp) to flip `null_order` with direction, so a plain
#     `arrange(order_col, descending = descending)` now ALSO places NA last
#     on its own -- making the explicit `..slice_na..` sort key redundant
#     for ordering purposes (its presence ahead of `order_col` no longer
#     changes the result: `order_col`'s own null placement already groups
#     every NA row last, in original relative order, before this key would
#     even apply). It is deliberately NOT removed from `sort_specs` here:
#     `..slice_na..` is still independently required (unchanged) to build
#     `..slice_valid..`/`..slice_nn..` for the `with_ties` rank-boundary
#     count below, and folding the sort-key removal into this fix would
#     touch tie-breaking behavior in a hand-built multi-stage desugar with
#     no oracle coverage isolating that specific change -- lower risk to
#     leave the now-redundant key in place than to verify its removal is
#     truly a no-op across every mode/with_ties/na_rm combination.

#' Classify a call's effective grouping for the slice() family
#'
#' Shared by the slice() verbs: resolves `by=`/`.by=` via
#' `resolve_by()` (which itself raises dplyr's own "Can't supply `by`..."
#' error when `.data` is already grouped) and returns which of three
#' dispatch paths applies.
#'
#' @param .data A `tbl_gpu` object
#' @param by_quo A quosure for the verb's `by=`/`.by=` argument
#' @param arg_name Character scalar, `"by"` or `".by"` (interpolated into
#'   `resolve_by()`'s grouped-`.data` error message, see its own docs)
#' @return `list(mode = "none"|"group_by"|"by", group_cols = <chr>)`:
#'   `"none"` when `.data` is ungrouped and no `by=`/`.by=` was supplied
#'   (the ungrouped GPU kernels apply); `"group_by"`
#'   when `.data` is `group_by()`-grouped; `"by"` when `by=`/`.by=` was
#'   supplied (which implies `.data` itself is ungrouped, since
#'   `resolve_by()` would otherwise have already errored)
#' @param call The calling verb's frame, for the `by`-on-grouped error
#' @keywords internal
slice_group_mode <- function(.data, by_quo, arg_name, call = rlang::caller_env()) {
  by_cols <- resolve_by(.data, by_quo, arg_name, call = call)
  if (length(by_cols) > 0) {
    return(list(mode = "by", group_cols = by_cols))
  }
  if (length(.data$groups) > 0) {
    return(list(mode = "group_by", group_cols = .data$groups))
  }
  list(mode = "none", group_cols = character())
}

# Resolve a verb's `n=`/`prop=` pair into `list(amount, is_prop)`, running
# dplyr's `check_slice_n_prop()` rules (same messages, an `rlang_error` raised
# from `call`): `n` a round number (Inf allowed, NA not), `prop` a number, not
# both. Shared by slice_head()/slice_tail()/slice_min()/slice_max()/
# slice_sample(); the verbs call it first, before they look at the data, so
# lazy and 0-row tables error at call time like dplyr. Arguments may be
# missing (the caller's own missing `n`/`prop` pass straight through).
# Verified that slice_min()/slice_max() accept a negative `n` just like
# slice_head()/slice_tail() do.
#
# @param n,prop The verb's `n`/`prop` (possibly missing)
# @param call Environment of the user-facing verb
# @return `list(amount, is_prop)`; `n = 1` if both are missing
# @keywords internal
resolve_slice_amount <- function(n, prop, call = rlang::caller_env()) {
  if (missing(n) && missing(prop)) {
    return(list(amount = 1, is_prop = FALSE))
  }
  if (!missing(n) && missing(prop)) {
    n <- slice_constant(n, "n", call)
    if (!rlang::is_integerish(n, n = 1) || is.na(n)) {
      slice_amount_error(list(n = n), call)
    }
    return(list(amount = as.double(n), is_prop = FALSE))
  }
  if (!missing(prop) && missing(n)) {
    prop <- slice_constant(prop, "prop", call)
    if (!is.numeric(prop) || length(prop) != 1 || is.na(prop)) {
      slice_amount_error(list(prop = prop), call)
    }
    return(list(amount = as.double(prop), is_prop = TRUE))
  }
  rlang::abort("Must supply `n` or `prop`, but not both.", call = call)
}

# Raise dplyr's own n=/prop= message from `call`. The text (which describes the
# offending value with rlang's non-exported obj_type_friendly()) is taken from
# dplyr itself: its check runs before it looks at the data, so a zero-row
# stand-in produces exactly the error the user would get.
# @keywords internal
slice_amount_error <- function(args, call) {
  cnd <- tryCatch(
    rlang::inject(dplyr::slice_head(tibble::tibble(), !!!args)),
    error = function(e) e
  )
  msg <- if (inherits(cnd, "error")) {
    conditionMessage(cnd)
  } else {
    "`n` and `prop` must be a single number."
  }
  rlang::abort(msg, call = call)
}

# dplyr's check_constant(): forcing `x` must not fail.
# @keywords internal
slice_constant <- function(x, name, call) {
  withCallingHandlers(force(x), error = function(e) {
    rlang::abort(paste0("`", name, "` must be a constant."), parent = e, call = call)
  })
}

# The `n`/`prop` the user gave, as a list for re-calling dplyr (a NULL stays
# NULL so dplyr reports it).
# @keywords internal
slice_np <- function(n, prop) {
  np <- list()
  if (!missing(n)) np["n"] <- list(n)
  if (!missing(prop)) np["prop"] <- list(prop)
  np
}

# Evaluate slice()'s dots into a single raw (unresolved) numeric index
# vector, or throw if any dot can't be evaluated as a plain, data-independent
# index expression.
#
# A dot that reads a column of `schema` is dplyr's: its data mask reads the
# column before an environment variable of the same name (`slice(df, n)` with a
# column `n`). The rest is evaluated against an empty data mask, so a bare
# symbol resolves against the quosure's own captured environment and
# `.env$n` reads it too. Ordinary R variables in scope (`slice(df, my_idx)`)
# resolve fine, but anything the environment cannot resolve (dplyr's own
# `n()`) raises an R error, which the caller catches and routes to the CPU
# fallback.
#
# @param dots A list of quosures (from `rlang::enquos(...)`)
# @param schema The running schema
# @return A numeric vector (possibly empty), matching dplyr's own
#   `vec_c()`-concatenation-of-dots contract
# @keywords internal
resolve_slice_dots <- function(dots, schema) {
  if (length(dots) == 0) {
    return(numeric(0))
  }

  vals <- lapply(dots, function(d) {
    # a dot that reaches the data mask by name (`exists("flag")`) has no value
    # out here; dplyr evaluates it
    if (expr_reaches_mask(rlang::quo_get_expr(d))) {
      stop("slice() index reaches the data mask; dplyr evaluates it.", call. = FALSE)
    }
    # dplyr's mask reads a column before an environment variable of that name
    # (`slice(df, n)` with a column `n`), so a dot that reads one is dplyr's
    if (expr_has_column_ref(rlang::quo_get_expr(d), schema)) {
      stop("slice() index reads a column; dplyr evaluates it.", call. = FALSE)
    }
    # an empty mask, so `.env$n` reads the environment
    v <- rlang::eval_tidy(d, data = list())
    # A Period/Duration index is dplyr's error to raise (F48): the stop
    # sends the call to the CPU fallback like any non-numeric index (an
    # integer64 index too: its bits are not a number, and dplyr rejects it)
    if (!is.numeric(v) || is_timespan_value(v) || inherits(v, "integer64")) {
      stop("slice() only supports plain numeric index expressions in the ",
           "GPU-native path.", call. = FALSE)
    }
    as.double(v)
  })

  unlist(vals, use.names = FALSE)
}

# Generate a column name guaranteed not to collide with `existing_names`,
# for the synthetic order_by column slice_min()/slice_max() add when
# `order_by` is a computed expression (mirrors distinct()'s identical need
# for computed key columns, though distinct keeps its temp columns around
# under the user's own name -- this one is always dropped again before the
# result is returned, see R/lower.R::lower_slice()'s `mode == "rank"` case).
#
# A thin wrapper around unique_temp_name() (R/window.R), which generalizes
# this exact collision-avoidance scheme (Phase 5 task W1: window
# decomposition needs the identical logic for its own `..win*..`/
# `..winarg*..` temp columns, so the one implementation now lives there).
#
# @param existing_names Character vector of names already in use
# @return A character scalar not in `existing_names`
# @keywords internal
unique_slice_order_name <- function(existing_names) {
  unique_temp_name("..slice_order_by..", existing_names)
}

# (#72) The warnings of slice_min()/slice_max()'s folds. dplyr's slice()
# evaluates `order_by` once per group and passes its warnings on as they are.
# The verb opens the fold collector (fold_warn_begin(), R/fold-warn.R) and
# resolve_slice_order() arms it, so a fold that warns is held, raised as it was
# once the native route stands (fold_warn_signal(): no dots are registered, so
# nothing is wrapped) and dropped when the call runs in dplyr, which raises its
# own (gpu_fallback()). A grouped or `by` call is F75's: one whose `order_by`
# holds a column-free call not known to be pure (impure_const_call_text()) goes
# to dplyr whole, which evaluates it per group (the reason is returned, NULL
# otherwise); when every one is pure the call is screened
# (fallback_mark_screened()), so a fold that warns gives the call up for dplyr's
# warning per group.
# @keywords internal
slice_order_screen <- function(order_quo, .data, grouped) {
  if (!grouped) {
    return(NULL)
  }
  impure <- impure_const_call_text(list(order_quo), current_schema(.data), grouped = TRUE)
  if (is.null(impure)) {
    fallback_mark_screened()
  }
  impure
}

# Resolve slice_min()/slice_max()'s `order_by` quosure against the IR
# (the same expression IR mutate()/distinct() use, see R/ir.R). A bare
# column reference is used directly (no extra mutate node); anything else
# recognized by the IR (arithmetic, function calls, ...) is computed via a
# wrapping `ast_mutate()` under a synthetic temp column name, matching
# distinct()'s pattern for computed key expressions (R/distinct.R).
#
# @param order_quo A quosure for `order_by`
# @param schema The current input schema (`list(names, types, ...)`)
# @return `list(extra_mutate = NULL or list(one mutate expr struct),
#   order_col = <character>)`, or `NULL` if the IR doesn't recognize the
#   expression (caller falls back to the CPU path)
# @keywords internal
resolve_slice_order <- function(order_quo, schema) {
  # (#72: a fold's warning goes to the verb's collector, slice_order_screen())
  fold_warn_arm(environment())
  on.exit(fold_warn_disarm(), add = TRUE)
  ir <- ir_parse_quo(order_quo, schema)
  # A factor outside the places F18's rule allows needs dplyr's labels
  if (is.null(ir)) {
    fallback_dot_failed(1L)  # (F88: the parse's cause, for `order_by`)
    return(NULL)
  }
  if (ir_factor_rule(ir, schema) == "cpu") {
    fallback_dot_failed(1L, "a factor `order_by` needs its labels, which dplyr orders (the GPU holds codes).")
    return(NULL)
  }

  if (identical(ir$kind, "col")) {
    return(list(extra_mutate = NULL, order_col = ir$name))
  }
  # A window op is only legal after mutate()'s window planning; one in a bare
  # ast_mutate dies at lowering, so dplyr runs it (#29)
  if (ir_has_window(ir)) {
    fallback_dot_failed(1L, "a window call in `order_by` is evaluated by dplyr.")
    return(NULL)
  }

  temp_name <- unique_slice_order_name(schema$names)
  step <- make_mutate_expr(temp_name, ir, schema)
  list(extra_mutate = list(step), order_col = temp_name)
}

# -----------------------------------------------------------------------------
# Grouped/`by=` slice() family (Phase 5, task W7)
# -----------------------------------------------------------------------------

# Classify slice()'s raw (unresolved) index vector for the GROUPED/`by=`
# native path. Unlike the ungrouped path (`gpu_slice_indices()`, which
# supports ANY combination of duplicates/reordering for positive indices
# via a direct per-row gather), the grouped desugar expresses "keep these
# positions" as an IR predicate over a per-group `row_number()` column
# (`rn %in% i` / `!(rn %in% -i)`), which can only reproduce a
# SUBSET-membership test, never an arbitrary reordering/duplication of the
# kept rows. So only two shapes are supported natively here: a strictly
# increasing, duplicate-free positive index vector (`rn %in% i` alone
# already preserves per-group row order -- identical to what dplyr
# produces for this shape), and any set of negative indices (order/
# duplicates never matter for a "drop these" set). Anything else --
# unsorted/duplicated positive indices, mixed signs, non-whole numbers --
# returns `NULL`, the caller's "fall back to CPU" signal: `gpu_fallback()`
# re-runs the real `dplyr::slice()` call, which raises the identical
# mixed-sign/fractional errors dplyr itself would, so this function does
# not need to replicate those error messages itself.
#
# @param raw_indices A numeric vector (may contain 0/NA/fractional/mixed
#   sign values), as returned by `resolve_slice_dots()`
# @return `list(kind = "positive"|"negative", vals = <integer>)`, or `NULL`
# @keywords internal
classify_slice_indices <- function(raw_indices) {
  vals <- raw_indices[!is.na(raw_indices) & raw_indices != 0]

  if (any(vals != floor(vals))) {
    return(NULL)
  }
  if (length(vals) == 0) {
    # Nothing left after dropping 0/NA (including the "no dots at all"
    # case): always native, regardless of sign convention -- `rn %in%
    # integer(0)` is FALSE for every row, giving the 0-row result dplyr's
    # own `vec_c()`-of-zero-chunks contract produces.
    return(list(kind = "positive", vals = integer(0)))
  }

  has_pos <- any(vals > 0)
  has_neg <- any(vals < 0)
  if (has_pos && has_neg) {
    return(NULL)
  }

  if (has_neg) {
    return(list(kind = "negative", vals = as.integer(-vals)))
  }

  if (length(vals) > 1 && !all(diff(vals) > 0)) {
    return(NULL)
  }

  list(kind = "positive", vals = as.integer(vals))
}

#' Grouped/`by=` slice() family desugar on the GPU
#'
#' Implements a `group_by()`-grouped or `by=`/`.by=` on-the-fly-grouped
#' `slice()`/`slice_head()`/`slice_tail()`/`slice_min()`/`slice_max()` call
#' by composing the existing window/mutate/filter/arrange/select AST
#' machinery, with no GPU primitive of its own. (Grouped `slice_min()`/
#' `slice_max()` on a key in `topk_key_types` takes `slice_rank_grouped()`
#' instead.) It reproduces dplyr's group order, NA handling and `by=`'s
#' first-appearance rule (see the comment at the top of the file).
#'
#' The node sequence, in order (only the parts relevant to `mode`/
#' `group_mode` are actually emitted):
#' \enumerate{
#'   \item (`mode == "rank"`, computed `order_by`) `ast_mutate`: materialize
#'     the computed `order_by` expression under a temp name.
#'   \item (`mode == "rank"`) `ast_mutate`: `..slice_na.. = is.na(order_col)`
#'     -- an NA-last sort key for `order_by` (redundant for the order, since
#'     `gpu_arrange()` already sorts NA last in both directions, but still
#'     needed to build `..slice_valid..`/`..slice_nn..` below).
#'   \item (`group_mode == "by"`) `ast_window` (UNGROUPED): `..slice_rowid..
#'     = row_number()` over the whole table, then `ast_window` (grouped):
#'     `..slice_first.. = min(..slice_rowid..)` -- each group's own
#'     first-appearance position, broadcast to every row of that group.
#'   \item `ast_arrange`: group order key first (`group_cols` ascending for
#'     `group_mode == "group_by"`; `..slice_first..` ascending for `"by"`),
#'     then (`mode == "rank"` only) `..slice_na..` ascending, then
#'     `order_col` in the requested direction.
#'   \item (`mode == "rank" && with_ties`) `ast_mutate`:
#'     `..slice_valid.. = if_else(..slice_na.., 0L, 1L)`.
#'   \item `ast_window` (grouped by `group_cols`): whichever of
#'     `..slice_gs.. = n()`, `..slice_rn.. = row_number()` (frame:
#'     `group_cols`, no order -- physically pre-arranged above, so bare
#'     `row_number()` already reproduces `order_col`'s ranking for rank
#'     mode), `..slice_mr.. = min_rank(order_col)` (frame: `group_cols`,
#'     `order_col` in the requested direction), `..slice_nn.. =
#'     sum(..slice_valid..)` are needed for this `mode`/`with_ties`
#'     combination.
#'   \item (needs `..slice_gs..`) `ast_mutate`: `..slice_size.. =` the same
#'     `n=`/`prop=` clamp rule `compute_slice_size()` (C++) uses for the
#'     ungrouped path, expressed as IR (`gs` is a real per-group column
#'     here, not a compile-time scalar).
#'   \item `ast_filter`: the mode-specific predicate over the temp
#'     columns above.
#'   \item `ast_select`: back down to the ORIGINAL column set (captured
#'     before any of the above), dropping every `..slice_*..`/computed-
#'     `order_by` temp column in one step.
#' }
#'
#' Two-pass (plan, then emit): every failure mode that triggers a CPU
#' fallback (`order_by` the IR can't parse, an unsupported `slice()` index
#' shape) is checked BEFORE any `push_op()` call, so a rejected call never
#' partially executes GPU work ("never half-lower").
#'
#' @param .data A `tbl_gpu` object (grouped, or ungrouped with `by=`/`.by=`
#'   already resolved by the caller)
#' @param group_mode `"group_by"` or `"by"`, as returned by
#'   `slice_group_mode()`
#' @param group_cols Character vector of group column names
#' @param mode One of `"head"`, `"tail"`, `"index"`, `"rank"`
#' @param amount,is_prop For `mode` `"head"`/`"tail"`/`"rank"`: as resolved
#'   by `resolve_slice_amount()`
#' @param raw_indices For `mode == "index"`: as returned by
#'   `resolve_slice_dots()`
#' @param order_quo For `mode == "rank"`: a quosure for `order_by`
#' @param descending For `mode == "rank"`: `FALSE` for `slice_min()`,
#'   `TRUE` for `slice_max()`
#' @param with_ties,na_rm For `mode == "rank"`: as documented on
#'   `slice_min()`/`slice_max()`
#' @return A new `tbl_gpu`, or `NULL` if this call needs the CPU fallback
#'   (caller's responsibility to re-run the real dplyr verb)
#' @keywords internal
slice_grouped_native <- function(.data, group_mode, group_cols, mode,
                                  amount = NULL, is_prop = NULL,
                                  raw_indices = NULL,
                                  order_quo = NULL, descending = NULL,
                                  with_ties = NULL, na_rm = NULL) {
  orig_names <- current_schema(.data)$names

  # ---- Plan phase: resolve everything that can fail, before any push_op() ----
  order_col <- NULL
  order_extra_mutate <- NULL
  if (identical(mode, "rank")) {
    resolved <- tryCatch(resolve_slice_order(order_quo, current_schema(.data)),
                         error = function(e) NULL)
    if (is.null(resolved)) {
      return(NULL)
    }
    order_col <- resolved$order_col
    order_extra_mutate <- resolved$extra_mutate
  }

  idx_plan <- NULL
  if (identical(mode, "index")) {
    idx_plan <- classify_slice_indices(raw_indices)
    if (is.null(idx_plan)) {
      return(NULL)
    }
  }

  # ---- Emit phase ----
  result <- .data

  if (identical(mode, "rank") && !is.null(order_extra_mutate)) {
    result <- push_op(result, ast_mutate(input_node(result), order_extra_mutate))
  }

  na_key_name <- NULL
  sort_key_name <- order_col
  if (identical(mode, "rank")) {
    schema <- current_schema(result)
    na_key_name <- unique_temp_name("..slice_na..", schema$names)
    # dplyr ranks NaN as missing (vec_rank(nan_distinct = FALSE), and
    # vec_detect_complete() for na_rm); is.na() reads a NaN as missing (F55).
    is_float <- schema$types[[match(order_col, schema$names)]] %in% c("FLOAT32", "FLOAT64")
    na_ir <- ir_call("is.na", list(ir_col(order_col)))
    steps <- list(make_mutate_expr(na_key_name, na_ir, schema))
    # The arrange's value key must also tie NaN with NA, so the missing rows
    # keep their row order (dplyr's stable order() over tied ranks); cudf
    # sorts NaN and null apart. Every missing row gets the same constant.
    if (is_float) {
      sort_key_name <- unique_temp_name("..slice_key..", c(schema$names, na_key_name))
      key_ir <- ir_call("if_else", list(na_ir, ir_lit_from_r(0), ir_col(order_col)))
      steps <- c(steps, list(make_mutate_expr(sort_key_name, key_ir, schema)))
    }
    result <- push_op(result, ast_mutate(input_node(result), steps))
  }

  # Group-order key: group_by() sorts by group_cols ascending (NA-key group
  # last); by=/.by= sorts by each group's FIRST-APPEARANCE position instead
  # (verified empirically -- see module docs) via min(row_number()) per
  # group, never the raw group-key value.
  order_key_name <- NULL
  if (identical(group_mode, "by")) {
    schema <- current_schema(result)
    rowid_name <- unique_temp_name("..slice_rowid..", schema$names)
    rowid_spec <- window_spec(rowid_name, fn = "row_number", output_type = "INT32")
    result <- push_op(result, ast_window(input_node(result), list(rowid_spec), character()))

    schema <- current_schema(result)
    first_name <- unique_temp_name("..slice_first..", schema$names)
    first_spec <- window_spec(first_name, fn = "min", value_col = rowid_name, output_type = "INT32")
    result <- push_op(result, ast_window(input_node(result), list(first_spec), group_cols))

    order_key_name <- first_name
  }

  sort_specs <- if (!is.null(order_key_name)) {
    list(list(col_name = order_key_name, descending = FALSE))
  } else {
    lapply(group_cols, function(g) list(col_name = g, descending = FALSE))
  }

  if (identical(mode, "rank")) {
    sort_specs <- c(sort_specs,
                    list(list(col_name = na_key_name, descending = FALSE)),
                    list(list(col_name = sort_key_name, descending = isTRUE(descending))))
  }

  result <- push_op(result, ast_arrange(input_node(result), sort_specs, groups = character()))

  # Window stage: n()/row_number() (frame: group_cols, no order) cover
  # head/tail/index/rank(with_ties=FALSE); min_rank(order_col)/count-valid
  # cover rank(with_ties=TRUE). Physically pre-arranging (above) rather
  # than passing order_col into THIS frame is what makes bare
  # row_number() reproduce order_col's ranking for rank mode.
  need_gs <- mode %in% c("head", "tail", "rank")
  need_rn <- mode %in% c("head", "tail", "index") || (identical(mode, "rank") && !isTRUE(with_ties))
  need_mr_nn <- identical(mode, "rank") && isTRUE(with_ties)

  schema <- current_schema(result)
  gs_name <- if (need_gs) unique_temp_name("..slice_gs..", schema$names) else NULL
  rn_name <- if (need_rn) {
    unique_temp_name("..slice_rn..", c(schema$names, gs_name))
  } else {
    NULL
  }

  valid_name <- NULL
  if (need_mr_nn) {
    schema <- current_schema(result)
    valid_name <- unique_temp_name("..slice_valid..", schema$names)
    valid_ir <- ir_call("if_else", list(ir_col(na_key_name), ir_lit_from_r(0L), ir_lit_from_r(1L)))
    valid_step <- make_mutate_expr(valid_name, valid_ir, schema)
    result <- push_op(result, ast_mutate(input_node(result), list(valid_step)))
  }

  window_specs <- list()
  if (need_gs) {
    window_specs <- c(window_specs, list(window_spec(gs_name, fn = "n", output_type = "INT32")))
  }
  if (need_rn) {
    window_specs <- c(window_specs, list(window_spec(rn_name, fn = "row_number", output_type = "INT32")))
  }

  mr_name <- NULL
  nn_name <- NULL
  if (need_mr_nn) {
    schema <- current_schema(result)
    mr_name <- unique_temp_name("..slice_mr..", schema$names)
    nn_name <- unique_temp_name("..slice_nn..", c(schema$names, mr_name))
    window_specs <- c(window_specs, list(
      window_spec(mr_name, fn = "min_rank", value_col = order_col,
                  order_cols = order_col, order_desc = isTRUE(descending),
                  output_type = "INT32"),
      window_spec(nn_name, fn = "sum", value_col = valid_name,
                  output_type = "INT32")  # a row count
    ))
  }

  result <- push_op(result, ast_window(input_node(result), window_specs, group_cols))

  # Size (IR, per group): the same n=/prop= clamp rule
  # src/ops_common.hpp::compute_slice_size() uses for the ungrouped path,
  # expressed here as a real mutate expression since each group's own size
  # (`gs`) is a real per-row (broadcast) column, not a scalar known at plan
  # time.
  size_name <- NULL
  if (need_gs) {
    schema <- current_schema(result)
    size_name <- unique_temp_name("..slice_size..", schema$names)
    amount_lit <- ir_lit_from_r(as.double(amount))
    raw_ir <- if (isTRUE(is_prop)) {
      ir_call("*", list(amount_lit, ir_col(gs_name)))
    } else {
      amount_lit
    }
    size_ir <- ir_call("if_else", list(
      ir_call(">=", list(raw_ir, ir_lit_from_r(0))),
      ir_call("floor", list(raw_ir)),
      ir_call("+", list(ir_col(gs_name), ir_call("ceil", list(raw_ir))))
    ))
    size_step <- make_mutate_expr(size_name, size_ir, schema)
    result <- push_op(result, ast_mutate(input_node(result), list(size_step)))
  }

  # Filter predicate, per mode (module docs' desugar table).
  pred <- switch(mode,
    "head" = ir_call("<=", list(ir_col(rn_name), ir_col(size_name))),
    "tail" = ir_call(">", list(ir_col(rn_name), ir_call("-", list(ir_col(gs_name), ir_col(size_name))))),
    "index" = {
      if (identical(idx_plan$kind, "positive")) {
        ir_call("%in%", list(ir_col(rn_name), ir_lit_from_r(idx_plan$vals, allow_vector = TRUE)))
      } else {
        ir_call("!", list(ir_call("%in%", list(ir_col(rn_name), ir_lit_from_r(idx_plan$vals, allow_vector = TRUE)))))
      }
    },
    "rank" = {
      base_pred <- if (isTRUE(with_ties)) {
        ir_call("<=", list(
          ir_call("coalesce", list(ir_col(mr_name), ir_call("+", list(ir_col(nn_name), ir_lit_from_r(1L))))),
          ir_col(size_name)
        ))
      } else {
        ir_call("<=", list(ir_col(rn_name), ir_col(size_name)))
      }
      if (isTRUE(na_rm)) {
        ir_call("&", list(base_pred, ir_call("!", list(ir_col(na_key_name)))))
      } else {
        base_pred
      }
    }
  )

  schema <- current_schema(result)
  result <- push_op(result, ast_filter(input_node(result), list(make_predicate(pred, schema)),
                                       grouped = TRUE))

  push_op(result, ast_select(input_node(result), orig_names))
}

#' Slice a zero-column tbl_gpu by running dplyr on a stand-in
#'
#' A zero-column table has no cudf rows to gather (its row count lives in
#' `$nrow`), so the kept positions are computed by dplyr itself on a
#' zero-column tibble of that height, and only the count is carried over.
#' A lazy zero-column table's pending ops are computed first. Returns `NULL`
#' when `.data` is not an ungrouped, known-height, zero-column table, so the
#' caller falls through to its usual path (which errors for a zero-column
#' table with rows).
#'
#' @param .data A `tbl_gpu`
#' @param fn Function of one tibble, running the dplyr verb
#' @keywords internal
slice_zero_column <- function(.data, fn) {
  if (length(current_schema(.data)$names) > 0L || length(.data$groups) > 0L) {
    return(NULL)
  }
  if (has_pending_ops(.data)) {
    .data <- compute(.data)
  }
  n <- .data[["nrow"]]
  if (is.null(n)) {
    return(NULL)
  }
  kept <- nrow(fn(tibble::new_tibble(list(), nrow = n)))
  copy_frame_meta(
    new_tbl_gpu(ptr = .data$ptr, schema = .data$schema, groups = .data$groups,
                group_drop = .data$group_drop, exec_mode = .data$exec_mode,
                nrow = kept),
    .data
  )
}

#' Select rows by position
#'
#' Keeps rows of a GPU table by integer position, as `dplyr::slice()` does.
#' Constant positions run on the GPU, ungrouped, after `group_by()` and with
#' `.by`. With groups, only a strictly increasing positive index vector or a
#' set of negative indices runs on the GPU (an ungrouped table also takes
#' duplicated and reordered positions; see `...` below). Anything else runs
#' in dplyr on the CPU (see [cuplyr-fallback]): an index expression that
#' needs the data, e.g. one that reads a column or `n()`, or a grouped or
#' `.by` index vector with duplicated or reordered positions.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Integer row positions, e.g. `slice(df, 1:3)`. Duplicates and
#'   reordering are allowed for positive indices when `.data` is ungrouped
#'   and `.by=` isn't supplied (`slice(df, c(3, 1, 1))`); grouped or `.by`
#'   calls run on the GPU only for a strictly increasing, duplicate-free
#'   positive index vector (and on the CPU otherwise); negative
#'   indices drop those rows instead (order/duplicates never matter here,
#'   grouped or not); `0`/`NA` are silently dropped; out-of-range positions
#'   are silently dropped; positive and negative indices cannot be mixed.
#' @param .by Optional grouping columns for this call only, run on the GPU.
#'   As in dplyr, the result has the groups in the order each one first
#'   appears in `.data`, and it is ungrouped. Supplying `.by` when `.data` is
#'   already grouped (via `group_by()`) is an error, as in dplyr.
#' @param .preserve Whether to keep the groups the slice emptied. With `TRUE`,
#'   a `group_by()`-grouped result keeps the input's group keys (empty groups
#'   included) for `group_data()`, `collect()` and `summarise()`, like dplyr
#'   (see [group_by.tbl_gpu()] for what carries them on). On a `.drop = FALSE`
#'   table every group is kept whatever `.preserve` says, as in dplyr (also for
#'   `slice_head()`, `slice_tail()`, `slice_min()` and `slice_max()`).
#'
#' @details
#' ## Row order
#' As in dplyr: ungrouped, the rows come in the order of the positions. After
#' `group_by()` the result comes group by group, in ascending group-key order
#' (an `NA` key last), and each group's rows keep their order. With `.by` the
#' groups come in the order each first appears in `.data`.
#'
#' @return A `tbl_gpu` object with the selected rows.
#'
#' @export
#' @importFrom dplyr slice
slice.tbl_gpu <- function(.data, ..., .by = NULL, .preserve = FALSE) {
  # dplyr's slice.data.frame() starts with this, on the names written in the
  # call; here it covers the native route too, and the CPU route's direct
  # splice hides the names from dplyr's own (the splice rule after
  # pronoun_call_name(), R/ir.R)
  rlang::check_dots_unnamed()
  if (!is.null(.subset2(.data, "col_attrs")) && col_names_move(.data)) {
    return(rowwise_cpu(.data, "slice", reason = col_names_reason(.data)))
  }
  if (is_rowwise_gpu(.data)) {
    return(rowwise_cpu(.data, "slice"))
  }
  dots <- rlang::enquos(...)
  check_unique_input_names(.data)
  by_quo <- rlang::enquo(.by)
  gm <- slice_group_mode(.data, by_quo, ".by", call = rlang::current_env())

  # .preserve = TRUE, or a `.drop = FALSE` table, on a group_by()-grouped table
  # fixes the input's group keys on the result (see row_slice_prepare()).
  prep <- row_slice_prepare(.data, .preserve, eligible = identical(gm$mode, "group_by"))
  .data <- prep$data
  with_keys <- function(result) row_slice_finish(result, prep)

  if (identical(gm$mode, "none")) {
    zero <- slice_zero_column(.data, function(tbl) {
      dplyr::slice(tbl, !!!dots, .preserve = .preserve)
    })
    if (!is.null(zero)) return(zero)
  }

  # F77: a call whose head resolves to a function of the user's rather than the
  # native op is dplyr's to run
  shadowed <- shadow_screen_text(dots)
  idx <- if (is.null(shadowed)) tryCatch(resolve_slice_dots(dots, .data$schema), error = function(e) NULL)
  if (!is.null(idx)) {
    result <- if (identical(gm$mode, "none")) {
      push_op(.data, ast_slice(input_node(.data), mode = "index", raw_indices = idx))
    } else {
      slice_grouped_native(.data, gm$mode, gm$group_cols, mode = "index", raw_indices = idx)
    }
    if (!is.null(result)) return(with_keys(result))
  }

  with_keys(gpu_fallback("slice", .data, function(tbl) {
    dplyr::slice(tbl, !!!dots, .by = !!by_quo, .preserve = .preserve)
  }, reason = shadowed %||%
    "the row indices are not constants the GPU can resolve, or this slice has no native grouped form."))
}

# --- Fixed group keys of a row slice (F71) -------------------------------------
#
# dplyr's dplyr_row_slice() keeps a `group_by()`-grouped table's whole group
# structure when `preserve` is TRUE and always when `.drop = FALSE` (it trims
# the emptied groups only for `.drop = TRUE`). Every cuplyr verb that ends in
# a row slice of such a table (filter(), the slice family, semi_join()/
# anti_join(), dplyr_row_slice()) shares this rule:
#
#   row_slice_prepare(x, preserve)    before the slice: is x eligible? (a lazy
#                                     x is computed first, its keys and null
#                                     counts need the data; for filter(), a
#                                     plan over a parquet scan stays lazy and
#                                     only its keys are computed)
#   row_slice_finish(result, prep)    on the result: fix the keys, if needed
#
# Fixed keys are a cost (a later summarise()/count()/tally() downloads the
# observed keys and matches them, reframe()/rows_*() run on the CPU), so they
# are set only when a plain regroup of the result would differ from dplyr's
# group_data(), i.e. when a group can have been lost (row_slice_keys()).

# @param x a `tbl_gpu`; @param preserve dplyr's `preserve`/`.preserve`
# @param eligible FALSE for a call that never keeps groups (`.by`)
# @param lazy_keys TRUE for a verb that works on a lazy `x` (filter()): a plan
#   over a parquet scan is then not run at the verb (that reads the file whole,
#   and its warnings would come at the verb, not when the plan runs, F80); only
#   its group keys are, by a quiet pruned query (plan_group_keys()), which is
#   all row_slice_keys() reads of it
# @return list(data = x (computed if keys may be taken), keep, preserve, keys
#   (NULL, or the computed keys of a lazy `x`))
# @keywords internal
row_slice_prepare <- function(x, preserve = FALSE, eligible = TRUE, lazy_keys = FALSE) {
  keep <- eligible && (isTRUE(preserve) || isFALSE(.subset2(x, "group_drop"))) &&
    length(.subset2(x, "groups")) > 0L && !is_rowwise_gpu(x)
  keys <- NULL
  if (keep && has_pending_ops(x)) {
    if (lazy_keys && plan_has_scan(.subset2(x, "lazy_ops"))) {
      keys <- plan_group_keys(x)
    } else {
      x <- compute(x)
    }
  }
  list(data = x, keep = keep, preserve = isTRUE(preserve), keys = keys)
}

# `result` with the keys of row_slice_keys() fixed on it, or with its fixed
# keys dropped when none are needed (or its groups are not the input's).
# @keywords internal
row_slice_finish <- function(result, prep) {
  if (!is_tbl_gpu(result)) return(result)
  keys <- if (prep$keep && identical(result$groups, prep$data$groups)) {
    row_slice_keys(prep$keys %||% prep$data, result)
  }
  if (!is.null(keys)) {
    result$fixed_keys <- keys
  } else if (!is.null(.subset2(result, "fixed_keys"))) {
    result <- drop_fixed_keys(result)
  }
  result
}

# The group keys to fix on `result`, a row slice of `x` (computed, eligible per
# row_slice_prepare(); or the computed distinct keys of a lazy one, which have
# its groups, `.drop`, fixed keys and key nulls), or NULL when `result`'s own
# groups already match dplyr's:
# - keys `x` already has are carried (they are its groups);
# - `.drop = FALSE` with only factor keys and no NA: dplyr's groups are every
#   level combination, which group_data() rebuilds for any subset of rows;
# - an eager `result`: its observed groups are a subset of x's, so equal
#   counts mean the same set and the same group_data(); fewer means a group
#   was lost and x's keys are captured;
# - a lazy `result` cannot say, so x's keys are captured now.
# @keywords internal
row_slice_keys <- function(x, result) {
  fixed <- fixed_keys_of(x)
  if (!is.null(fixed)) {
    return(fixed)
  }
  group_names <- x$groups
  if (isFALSE(x$group_drop) &&
      all(group_names %in% names(x$schema$factor_levels)) &&
      !any(gpu_null_counts(x$ptr, group_col_index0(x)) > 0L)) {
    return(NULL)
  }
  if (!has_pending_ops(result) &&
      distinct_group_count(result) == distinct_group_count(x)) {
    return(NULL)
  }
  slice_group_keys(x)
}

# The group keys of a grouped `tbl_gpu` (the fixed ones if it has them), as a
# plain tibble in group_data() order.
# @keywords internal
slice_group_keys <- function(.data) {
  materialized <- if (has_pending_ops(.data)) compute(.data) else .data
  fixed <- fixed_keys_of(materialized)
  if (!is.null(fixed)) {
    return(fixed)
  }
  if (is_rowwise_gpu(materialized) || length(materialized$groups) == 0L) {
    return(slice_group_keys_of(compute_group_data(materialized)))
  }
  group_keys_expanded(materialized)$keys
}

# The group_data() keys of an eager, grouped, non-rowwise `tbl_gpu` with no
# fixed keys, without row indices: the observed keys (one GPU groupby, k rows
# downloaded), then compute_group_data()'s level expansion, under its test
# (`.drop` not TRUE: dplyr's compute_groups() expands for `.drop = NA` too).
# Returns list(keys = <plain tibble>, n_observed = <the number of observed
# groups, i.e. of non-empty ones>).
# @keywords internal
group_keys_expanded <- function(x) {
  keys_schema <- group_keys_schema(x)
  gd <- group_keys_frame(
    wrap_gpu_call("group_data", gpu_group_keys(x$ptr, group_col_index0(x))),
    keys_schema
  )
  n_observed <- nrow(gd)
  if (!isTRUE(x$group_drop %||% TRUE)) {
    gd$.rows <- vctrs::new_list_of(rep(list(integer()), n_observed), ptype = integer())
    gd <- expand_dropped_groups(gd, x$groups, keys_schema$factor_levels)
  }
  list(keys = slice_group_keys_of(gd), n_observed = n_observed)
}

# The key columns of a group_data() tibble, as a plain tibble.
# @keywords internal
slice_group_keys_of <- function(gd) {
  keys <- gd[setdiff(names(gd), ".rows")]
  attr(keys, ".drop") <- NULL
  keys
}

#' Select the first rows
#'
#' Keeps the first `n` (or `prop` fraction of) rows of a GPU table, as
#' `dplyr::slice_head()` does. It runs on the GPU, ungrouped, after
#' `group_by()` and with `by`. Grouped results come group by group, as in
#' dplyr: in ascending group-key order (an `NA` key last) after `group_by()`,
#' and in the order each group first appears in `.data` with `by`.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Not used; for extensibility, must be empty.
#' @param n Number of rows to keep. Negative `n` keeps all but the last
#'   `abs(n)` rows. Clamped to `[0, nrow(.data)]` (grouped: `[0,
#'   group_size]`, per group). Default `1` if neither `n` nor `prop` is
#'   supplied.
#' @param prop Proportion of rows to keep (`floor(prop * nrow(.data))`,
#'   clamped like `n`; grouped: `floor(prop * group_size)`, per group).
#'   Exactly one of `n`/`prop` may be supplied.
#' @param by Optional grouping columns for this call only, run on the GPU.
#'   As in dplyr, the result has the groups in the order each one first
#'   appears in `.data`, and it is ungrouped. Supplying `by` when `.data` is
#'   already grouped (via `group_by()`) is an error, as in dplyr.
#'
#' @return A `tbl_gpu` object with the first rows selected.
#'
#' @export
#' @importFrom dplyr slice_head
slice_head.tbl_gpu <- function(.data, ..., n, prop, by = NULL) {
  if (!is.null(.subset2(.data, "col_attrs")) && col_names_move(.data)) {
    return(rowwise_cpu(.data, "slice_head", reason = col_names_reason(.data)))
  }
  if (is_rowwise_gpu(.data)) {
    return(rowwise_cpu(.data, "slice_head"))
  }
  dots <- rlang::enquos(...)
  by_quo <- rlang::enquo(by)
  amt <- resolve_slice_amount(n, prop, call = rlang::current_env())
  check_unique_input_names(.data)
  gm <- slice_group_mode(.data, by_quo, "by", call = rlang::current_env())
  np <- slice_np(n, prop)
  prep <- row_slice_prepare(.data, eligible = identical(gm$mode, "group_by"))
  .data <- prep$data
  with_keys <- function(result) row_slice_finish(result, prep)

  if (identical(gm$mode, "none")) {
    zero <- slice_zero_column(.data, function(tbl) {
      rlang::inject(dplyr::slice_head(tbl, !!!dots, !!!np))
    })
    if (!is.null(zero)) return(zero)
  }

  if (length(dots) == 0) {
    result <- if (identical(gm$mode, "none")) {
      push_op(.data, ast_slice(input_node(.data), mode = "head",
                               amount = amt$amount, is_prop = amt$is_prop))
    } else {
      slice_grouped_native(.data, gm$mode, gm$group_cols, mode = "head",
                            amount = amt$amount, is_prop = amt$is_prop)
    }
    if (!is.null(result)) return(with_keys(result))
  }

  with_keys(gpu_fallback("slice_head", .data, function(tbl) {
    rlang::inject(dplyr::slice_head(tbl, !!!dots, !!!np, by = !!by_quo))
  }, reason = "this slice_head() has extra arguments or a grouped shape with no native GPU form."))
}

#' Select the last rows
#'
#' Keeps the last `n` (or `prop` fraction of) rows of a GPU table, as
#' `dplyr::slice_tail()` does. It runs on the GPU, ungrouped, after
#' `group_by()` and with `by`; see [slice_head.tbl_gpu()] for the order of
#' the groups in the result.
#'
#' @inheritParams slice_head.tbl_gpu
#'
#' @return A `tbl_gpu` object with the last rows selected.
#'
#' @export
#' @importFrom dplyr slice_tail
slice_tail.tbl_gpu <- function(.data, ..., n, prop, by = NULL) {
  if (!is.null(.subset2(.data, "col_attrs")) && col_names_move(.data)) {
    return(rowwise_cpu(.data, "slice_tail", reason = col_names_reason(.data)))
  }
  if (is_rowwise_gpu(.data)) {
    return(rowwise_cpu(.data, "slice_tail"))
  }
  dots <- rlang::enquos(...)
  by_quo <- rlang::enquo(by)
  amt <- resolve_slice_amount(n, prop, call = rlang::current_env())
  check_unique_input_names(.data)
  gm <- slice_group_mode(.data, by_quo, "by", call = rlang::current_env())
  np <- slice_np(n, prop)
  prep <- row_slice_prepare(.data, eligible = identical(gm$mode, "group_by"))
  .data <- prep$data
  with_keys <- function(result) row_slice_finish(result, prep)

  if (identical(gm$mode, "none")) {
    zero <- slice_zero_column(.data, function(tbl) {
      rlang::inject(dplyr::slice_tail(tbl, !!!dots, !!!np))
    })
    if (!is.null(zero)) return(zero)
  }

  if (length(dots) == 0) {
    result <- if (identical(gm$mode, "none")) {
      push_op(.data, ast_slice(input_node(.data), mode = "tail",
                               amount = amt$amount, is_prop = amt$is_prop))
    } else {
      slice_grouped_native(.data, gm$mode, gm$group_cols, mode = "tail",
                            amount = amt$amount, is_prop = amt$is_prop)
    }
    if (!is.null(result)) return(with_keys(result))
  }

  with_keys(gpu_fallback("slice_tail", .data, function(tbl) {
    rlang::inject(dplyr::slice_tail(tbl, !!!dots, !!!np, by = !!by_quo))
  }, reason = "this slice_tail() has extra arguments or a grouped shape with no native GPU form."))
}

#' Select rows with the smallest values of a variable
#'
#' Keeps the `n` (or `prop` fraction of) rows with the smallest `order_by`
#' values, as `dplyr::slice_min()` does. It runs on the GPU, ungrouped,
#' after `group_by()` and with `by`, when `order_by` is a column or an
#' expression [mutate.tbl_gpu()] runs on the GPU; any other `order_by` runs
#' in dplyr on the CPU (see [cuplyr-fallback]). Grouped results come group by
#' group, as for [slice_head.tbl_gpu()]: in ascending group-key order after
#' `group_by()`, and in the order each group first appears in `.data` with
#' `by`.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param order_by Column, or expression of columns, to rank by.
#' @param ... Not used; for extensibility, must be empty.
#' @param n,prop As for [slice_head.tbl_gpu()].
#' @param by Optional grouping columns for this call only, run on the GPU;
#'   see [slice_head.tbl_gpu()]'s `by`.
#' @param with_ties If `TRUE` (the default), ties at the cutoff are all
#'   kept (the result can have more than `n` rows); if `FALSE`, ties are
#'   broken by original row position and the result has exactly `n` rows
#'   (or fewer if `.data` is smaller).
#' @param na_rm If `FALSE` (the default), `NA` values in `order_by` sort
#'   last (for both `slice_min()` and `slice_max()`) and can appear in the
#'   result once `n`/`prop` reaches past the non-`NA` count. If `TRUE`,
#'   `NA` rows are always excluded.
#'
#' @return A `tbl_gpu` object with the selected rows, in ascending
#'   `order_by` order (grouped: ascending `order_by` order within each
#'   group's own block).
#'
#' @export
#' @importFrom dplyr slice_min
slice_min.tbl_gpu <- function(.data, order_by, ..., n, prop, by = NULL,
                               with_ties = TRUE, na_rm = FALSE) {
  if (!is.null(.subset2(.data, "col_attrs")) && col_names_move(.data)) {
    return(rowwise_cpu(.data, "slice_min", reason = col_names_reason(.data)))
  }
  if (is_rowwise_gpu(.data)) {
    return(rowwise_cpu(.data, "slice_min"))
  }
  order_quo <- rlang::enquo(order_by)
  dots <- rlang::enquos(...)
  by_quo <- rlang::enquo(by)
  amt <- resolve_slice_amount(n, prop, call = rlang::current_env())
  check_unique_input_names(.data)
  gm <- slice_group_mode(.data, by_quo, "by", call = rlang::current_env())
  np <- slice_np(n, prop)
  prep <- row_slice_prepare(.data, eligible = identical(gm$mode, "group_by"))
  .data <- prep$data
  with_keys <- function(result) row_slice_finish(result, prep)
  # (F88: the reason the `order_by` parse records for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  fold_warn_begin()

  # F77: an `order_by` whose call head resolves to a function of the user's
  # rather than the native op (a local `abs()`) is dplyr's to run, and so (#74)
  # is one that writes min()/max() with na.rm next to a column-free call not
  # known to be pure: its parse may be given up after the fold (narm_screen()),
  # and (F75, #72) a grouped or `by` one with such a call (slice_order_screen())
  shadowed <- shadow_screen_text(list(order_quo)) %||%
    narm_screen(list(order_quo), current_schema(.data),
                grouped = !identical(gm$mode, "none")) %||%
    slice_order_screen(order_quo, .data, grouped = !identical(gm$mode, "none"))
  if (length(dots) == 0 && is.null(shadowed)) {
    result <- if (identical(gm$mode, "none")) {
      slice_rank_native(.data, order_quo, amt, descending = FALSE,
                        with_ties = with_ties, na_rm = na_rm)
    } else {
      slice_rank_grouped(.data, gm, order_quo, amt, descending = FALSE,
                         with_ties = with_ties, na_rm = na_rm)
    }
    if (!is.null(result)) {
      out <- with_keys(result)
      fold_warn_signal("slice_min")
      return(out)
    }
  }

  with_keys(gpu_fallback("slice_min", .data, function(tbl) {
    # (`!!quote(!!order_quo)` leaves the splice to slice_min()'s own capture: an
    # inlined quosure would have its raw `.data[[k]]` read in this frame, see
    # the splice rule after pronoun_call_name(), R/ir.R)
    rlang::inject(dplyr::slice_min(tbl, order_by = !!quote(!!order_quo), !!!dots, !!!np,
                                    by = !!by_quo, with_ties = with_ties, na_rm = na_rm))
  }, reason = shadowed %||% fallback_failed_reason(
    list(order_quo),
    "the order_by expression, its type or the grouping has no native GPU slice_min()/slice_max() form."
  )))
}

#' Select rows with the largest values of a variable
#'
#' Keeps the `n` (or `prop` fraction of) rows with the largest `order_by`
#' values, as `dplyr::slice_max()` does. It works as [slice_min.tbl_gpu()]
#' does (what runs on the GPU, `order_by`, `with_ties`, `na_rm`), except for
#' the ranking direction and the result's row order, which is descending
#' here.
#'
#' @inheritParams slice_min.tbl_gpu
#'
#' @return A `tbl_gpu` object with the selected rows, in descending
#'   `order_by` order.
#'
#' @export
#' @importFrom dplyr slice_max
slice_max.tbl_gpu <- function(.data, order_by, ..., n, prop, by = NULL,
                               with_ties = TRUE, na_rm = FALSE) {
  if (!is.null(.subset2(.data, "col_attrs")) && col_names_move(.data)) {
    return(rowwise_cpu(.data, "slice_max", reason = col_names_reason(.data)))
  }
  if (is_rowwise_gpu(.data)) {
    return(rowwise_cpu(.data, "slice_max"))
  }
  order_quo <- rlang::enquo(order_by)
  dots <- rlang::enquos(...)
  by_quo <- rlang::enquo(by)
  amt <- resolve_slice_amount(n, prop, call = rlang::current_env())
  check_unique_input_names(.data)
  gm <- slice_group_mode(.data, by_quo, "by", call = rlang::current_env())
  np <- slice_np(n, prop)
  prep <- row_slice_prepare(.data, eligible = identical(gm$mode, "group_by"))
  .data <- prep$data
  with_keys <- function(result) row_slice_finish(result, prep)

  # (F88: the reason the `order_by` parse records for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  fold_warn_begin()

  # F77: an `order_by` whose call head resolves to a function of the user's
  # rather than the native op (a local `abs()`) is dplyr's to run, and so (#74)
  # is one that writes min()/max() with na.rm next to a column-free call not
  # known to be pure: its parse may be given up after the fold (narm_screen()),
  # and (F75, #72) a grouped or `by` one with such a call (slice_order_screen())
  shadowed <- shadow_screen_text(list(order_quo)) %||%
    narm_screen(list(order_quo), current_schema(.data),
                grouped = !identical(gm$mode, "none")) %||%
    slice_order_screen(order_quo, .data, grouped = !identical(gm$mode, "none"))
  if (length(dots) == 0 && is.null(shadowed)) {
    result <- if (identical(gm$mode, "none")) {
      slice_rank_native(.data, order_quo, amt, descending = TRUE,
                        with_ties = with_ties, na_rm = na_rm)
    } else {
      slice_rank_grouped(.data, gm, order_quo, amt, descending = TRUE,
                         with_ties = with_ties, na_rm = na_rm)
    }
    if (!is.null(result)) {
      out <- with_keys(result)
      fold_warn_signal("slice_max")
      return(out)
    }
  }

  with_keys(gpu_fallback("slice_max", .data, function(tbl) {
    # (`!!quote(!!order_quo)` leaves the splice to slice_max()'s own capture: an
    # inlined quosure would have its raw `.data[[k]]` read in this frame, see
    # the splice rule after pronoun_call_name(), R/ir.R)
    rlang::inject(dplyr::slice_max(tbl, order_by = !!quote(!!order_quo), !!!dots, !!!np,
                                    by = !!by_quo, with_ties = with_ties, na_rm = na_rm))
  }, reason = shadowed %||% fallback_failed_reason(
    list(order_quo),
    "the order_by expression, its type or the grouping has no native GPU slice_min()/slice_max() form."
  )))
}

# Shared grouped/`by=` native-path builder for slice_min()/slice_max() (F115).
# A numeric or date `order_by` (the types in `topk_key_types`) gets one
# `ast_slice(mode = "rank_grouped")` node, run by `gpu_slice_rank_grouped()`
# (sorted positions, in-group ranks, one gather). Any other key type, or the
# option `cuplyr.topk_path = "sort"`, delegates to
# `slice_grouped_native(mode = "rank")` (the window desugar) with the already-
# resolved `amt` (see resolve_slice_amount()). Returns `NULL` (caller falls
# back to CPU) when `order_by` is not something the IR parses.
#
# @keywords internal
slice_rank_grouped <- function(.data, gm, order_quo, amt, descending, with_ties, na_rm) {
  if (!identical(cuplyr_opt("topk_path"), "sort")) {
    schema <- current_schema(.data)
    resolved <- tryCatch(resolve_slice_order(order_quo, schema), error = function(e) NULL)
    if (is.null(resolved)) {
      return(NULL)
    }
    input <- input_node(.data)
    if (!is.null(resolved$extra_mutate)) {
      input <- ast_mutate(input, resolved$extra_mutate)
    }
    in_schema <- infer_schema_memo(input)
    key_type <- in_schema$types[[match(resolved$order_col, in_schema$names)]]
    if (key_type %in% topk_key_types) {
      node <- ast_slice(input, mode = "rank_grouped",
                        order_col = resolved$order_col,
                        order_is_temp = !is.null(resolved$extra_mutate),
                        descending = descending,
                        amount = amt$amount, is_prop = amt$is_prop,
                        with_ties = with_ties, na_rm = na_rm,
                        group_cols = gm$group_cols,
                        by_first = identical(gm$mode, "by"))
      return(push_op(.data, node))
    }
  }
  slice_grouped_native(.data, gm$mode, gm$group_cols, mode = "rank",
                       amount = amt$amount, is_prop = amt$is_prop,
                       order_quo = order_quo, descending = descending,
                       with_ties = with_ties, na_rm = na_rm)
}

# Shared ungrouped native-path builder for slice_min()/slice_max(): resolves
# order_by and builds+pushes the `ast_slice(mode = "rank")` node, or
# returns `NULL` (caller falls back to CPU) if `order_by` isn't something
# the IR recognizes.
#
# @keywords internal
slice_rank_native <- function(.data, order_quo, amt, descending, with_ties, na_rm) {
  schema <- current_schema(.data)
  resolved <- tryCatch(resolve_slice_order(order_quo, schema), error = function(e) NULL)
  if (is.null(resolved)) {
    return(NULL)
  }

  input <- input_node(.data)
  if (!is.null(resolved$extra_mutate)) {
    input <- ast_mutate(input, resolved$extra_mutate)
  }

  node <- ast_slice(input, mode = "rank",
                    order_col = resolved$order_col,
                    order_is_temp = !is.null(resolved$extra_mutate),
                    descending = descending,
                    amount = amt$amount, is_prop = amt$is_prop,
                    with_ties = with_ties, na_rm = na_rm)

  push_op(.data, node)
}

#' First rows of a GPU table
#'
#' `utils::head()` method for `tbl_gpu`. Keeps the same rows as
#' `utils::head.data.frame()`: implemented as `slice_head(n = floor(n))` on the
#' ungrouped table (see [slice_head.tbl_gpu()]), with the grouping put back
#' on the result.
#'
#' @param x A `tbl_gpu` object.
#' @param n Number of rows to keep (default `6`, matching `utils::head()`).
#'   Negative `n` keeps all but the last `abs(n)` rows. A fractional `n` is
#'   rounded down, as in base. Groups are ignored: the rows are the first `n`
#'   of the whole table, and the result keeps the grouping of `x`.
#' @param ... Not used.
#'
#' @return A `tbl_gpu` object with the first `n` rows.
#'
#' @export
head.tbl_gpu <- function(x, n = 6L, ...) {
  # base keeps floor(min(n, nrow)) rows for n >= 0 and floor(max(nrow + n, 0))
  # for n < 0, i.e. min(floor(n), nrow) and max(nrow + floor(n), 0): exactly
  # slice_head(n = floor(n)), including +-Inf and floor(-0.5) = -1
  head_tail_ungrouped(x, floor(n), slice_head.tbl_gpu)
}

#' Last rows of a GPU table
#'
#' `utils::tail()` method for `tbl_gpu`. Keeps the same rows as
#' `utils::tail.data.frame()`: implemented as `slice_tail(n = ceiling(n))` on
#' the ungrouped table (see [slice_tail.tbl_gpu()]), with the grouping put
#' back on the result.
#'
#' @param x A `tbl_gpu` object.
#' @param n Number of rows to keep (default `6`, matching `utils::tail()`).
#'   Negative `n` keeps all but the first `abs(n)` rows. A fractional `n` is
#'   rounded up, as in base, so `-1 < n < 0` keeps every row. Groups are
#'   ignored: the rows are the last `n` of the whole table, and the result
#'   keeps the grouping of `x`.
#' @param ... Not used.
#'
#' @return A `tbl_gpu` object with the last `n` rows.
#'
#' @export
tail.tbl_gpu <- function(x, n = 6L, ...) {
  # base keeps length.out = min(n, nrow) rows for n >= 0 and max(nrow + n, 0)
  # for n < 0, and seq.int() rounds length.out up: min(ceiling(n), nrow) and
  # max(nrow + ceiling(n), 0). That is slice_tail(n = ceiling(n)), except that
  # for -1 < n < 0 ceiling(n) is -0 ("drop no rows"), which slice_tail() reads
  # as n = 0; keeping every row is n = Inf there. (n = -0 itself is not < 0,
  # and keeps 0 rows in base too.)
  m <- ceiling(n)
  if (isTRUE(n < 0 && m == 0)) m <- Inf
  head_tail_ungrouped(x, m, slice_tail.tbl_gpu)
}

# head.data.frame()/tail.data.frame() select rows with `[`, which ignores the
# grouping and then regroups the result (`[.grouped_df`): same groups and
# `.drop`, keys recomputed from the rows kept, so slice(.preserve = TRUE)'s
# fixed keys are not carried over. Slice the ungrouped table, then put the
# grouping back as metadata.
#
# slice_head()/slice_tail() refuse duplicated names as dplyr's do, but `[`
# (and so head()/tail()) accepts them: such a table gets the row-only slice
# node directly (it has no groups, group_by() refuses it too).
head_tail_ungrouped <- function(x, n, slicer) {
  if (is_rowwise_gpu(x)) {
    # `[.rowwise_df`: the first/last rows of the table, still rowwise (F49)
    return(rowwise_column_order(rowwise_mark(head_tail_ungrouped(ungrouped(x), n, slicer), x$groups)))
  }
  groups <- x$groups
  if (length(groups) == 0L && anyDuplicated(current_schema(x)$names) > 0L) {
    amt <- resolve_slice_amount(n = n)
    mode <- if (identical(slicer, slice_head.tbl_gpu)) "head" else "tail"
    return(push_op(x, ast_slice(input_node(x), mode = mode,
                                amount = amt$amount, is_prop = FALSE)))
  }
  if (length(groups) == 0L) {
    return(slicer(x, n = n))
  }
  drop <- group_by_drop_default(x)
  out <- slicer(group_by.tbl_gpu(x), n = n)
  # head()/tail() go through `[.grouped_df`, which keeps the attributes
  copy_frame_meta(new_tbl_gpu(
    ptr = out$ptr,
    schema = out$schema,
    lazy_ops = out$lazy_ops,
    groups = groups,
    group_drop = drop,
    exec_mode = out$exec_mode,
    nrow = out[["nrow"]],
    col_attrs = out[["col_attrs"]]
  ), x, bare = FALSE)
}

# -----------------------------------------------------------------------------
# slice_sample() (Phase 5, task W8)
# -----------------------------------------------------------------------------

# Resolve `slice_sample()`'s per-table/per-group sample size, matching
# dplyr's own `get_slice_size(allow_outsize = replace)` contract exactly
# (dplyr's internal `get_slice_size`, verified empirically against dplyr 1.2.1):
# for a NON-NEGATIVE `amount`, `replace = TRUE` skips the `[0, n]` clamp
# entirely (oversampling with replacement is allowed to produce a result
# LARGER than `n`); for a NEGATIVE `amount`, the clamp always applies,
# `replace` or not -- this asymmetry is real dplyr behavior, not a cuplyr
# simplification (`get_slice_size()`'s `n < 0`/`prop < 0` branches never
# consult `allow_outsize` at all). `prop`'s raw amount is `prop * n`
# (computed against the SAME `n` that gets clamped against, matching
# dplyr's `!!slice_input$prop * n` substitution); `n`'s raw amount is
# `amount` itself.
#
# @param amount Numeric scalar, as resolved by `resolve_slice_amount()`
# @param is_prop Logical scalar, as resolved by `resolve_slice_amount()`
# @param n Integer scalar: the table's (or group's) actual row count
# @param replace Logical scalar, `slice_sample()`'s own `replace=` argument
# @return An integer scalar, the number of rows to draw for this
#   table/group
# @keywords internal
compute_slice_sample_size <- function(amount, is_prop, n, replace) {
  raw <- if (isTRUE(is_prop)) amount * n else amount

  if (amount >= 0) {
    if (isTRUE(replace)) {
      floor(raw)
    } else {
      max(0, min(floor(raw), n))
    }
  } else {
    max(0, min(ceiling(n + raw), n))
  }
}

#' GPU `slice_sample()`: indices drawn in R, rows gathered on the GPU
#'
#' Reproduces dplyr's own RNG stream bit-for-bit by generating row indices
#' on the CPU with the exact same `sample.int()` call sequence real dplyr
#' makes, then gathering those indices on the GPU via the existing
#' `gpu_slice_indices()` primitive -- there is no AST node for
#' `slice_sample()` at all, unlike every other verb in this package: the
#' index vector is the whole point (it must be generated on the CPU to
#' consume R's global RNG state the same way real dplyr does), so there is
#' nothing left for a lazy AST/optimizer to defer.
#'
#' Semantics checked against dplyr 1.2.1 (dplyr's internal `slice_sample.data.frame`,
#' dplyr's internal `sample_int`, dplyr's internal `get_slice_size`,
#' dplyr's internal `compute_by_groups`):
#'   - Ungrouped: exactly one `sample.int(nrow, size, replace = replace)`
#'     call (dplyr's internal `sample_int`'s own body: `if (size == 0L) integer(0)
#'     else sample.int(n, size, prob = wt, replace = replace)`, `wt` always
#'     `NULL` here since `weight_by=` never reaches this function -- see
#'     below).
#'   - `group_by()`-grouped: dplyr iterates groups in ascending group-key
#'     order (NA-key group last) -- the same order `dplyr::group_by()`
#'     itself produces (taken from `dplyr::group_by()`/`dplyr::group_rows()`
#'     on the collected group columns, so it can't drift from dplyr's
#'     ordering). One `sample.int()` call per group, in that order,
#'     consuming the RNG stream in that same order; the resulting rows are
#'     concatenated in the same (group-key) order, as dplyr's output is: a
#'     reordering relative to input row order, as for the other grouped
#'     `slice_*()` verbs. Output stays grouped by the same columns.
#'   - `by=`: dplyr's own `compute_by_groups()` groups via
#'     `vctrs::vec_group_loc()`, which orders groups by first-appearance
#'     position in the input, not ascending group-key order: the RNG draw
#'     order and the output row order both follow first-appearance order
#'     (not ascending key, and not a final sort by original row position
#'     either), as for `summarise(.by=)` and the grouped `slice()` desugar.
#'     Implemented with `vctrs::vec_group_loc()` directly (the function
#'     `compute_by_groups()` itself calls), so the group order can't
#'     diverge. Output is always ungrouped, as `by=` always is.
#'   - `n=`/`prop=` resolution: see `compute_slice_sample_size()`'s own
#'     docs for the exact (and slightly asymmetric) `replace=`-dependent
#'     clamp rule, checked against dplyr's internal `get_slice_size()`'s source.
#'     Oversampling `n` without `replace` does not error -- it silently
#'     clamps to the table's (or group's) own row count, same as
#'     `slice_head()`/`slice_tail()`.
#'   - `weight_by=` always falls back to CPU (see `slice_sample.tbl_gpu()`)
#'     -- `gpu_fallback()` re-runs the real `dplyr::slice_sample()`
#'     call, which already reproduces the identical `sample.int(...,
#'     prob = wt)` behavior, so there is nothing to gain (and real
#'     complexity to lose, since `wt` needs the actual data values, not
#'     just group columns) from a native path for this case.
#'
#' @param .data A `tbl_gpu` object. Pending lazy ops are computed first:
#'   the CPU-side index generation needs a real row count/grouping, which a
#'   lazy AST doesn't have.
#' @param gm A `list(mode, group_cols)` as returned by `slice_group_mode()`
#' @param amount,is_prop As resolved by `resolve_slice_amount()`
#' @param replace Logical scalar, `slice_sample()`'s own `replace=`
#' @param fallback `function(tbl)` running dplyr's `slice_sample()` on the
#'   CPU. Used when a group is empty and `replace = TRUE` still asks for
#'   rows: `sample.int(0, size, replace = TRUE)` fails, and dplyr raises that
#'   from slice(), after drawing the groups before it, so dplyr runs it.
#' @return A new (always eager) `tbl_gpu`, or `fallback()`'s result
#' @keywords internal
slice_sample_native <- function(.data, gm, amount, is_prop, replace, fallback) {
  materialized <- if (has_pending_ops(.data)) compute(.data) else .data
  groups <- slice_sample_groups(materialized, gm)
  if (any(lengths(groups$rows) == 0L) &&
      compute_slice_sample_size(amount, is_prop, 0L, replace) > 0) {
    return(fallback(materialized, "an empty group still asks for rows with replace = TRUE; sample.int() fails and dplyr reports it."))
  }
  slice_sample_gather(materialized, gm, groups, function(gsize) {
    size <- compute_slice_sample_size(amount, is_prop, gsize, replace)
    if (size == 0L) integer(0) else sample.int(gsize, size, replace = replace)
  })
}

# The groups of `materialized` as `list(rows =, keys =)`: `rows` holds the row
# indices of each group in the order dplyr draws and concatenates them (see
# slice_sample_native()), an ungrouped table being one group of every row;
# `keys` is the group keys in that order (NULL unless group_by()-grouped).
# A group_by()-grouped table takes both from compute_group_data(), so the
# empty groups that `.drop = FALSE` and filter()/slice() `.preserve = TRUE`
# keep are listed too: dplyr draws (or fails to draw) from them as well.
# @keywords internal
slice_sample_groups <- function(materialized, gm) {
  schema <- materialized$schema
  if (identical(gm$mode, "none")) {
    return(list(rows = list(seq_len(gpu_dim(materialized$ptr)[1])), keys = NULL))
  }
  if (identical(gm$mode, "group_by")) {
    gd <- compute_group_data(materialized)
    return(list(rows = as.list(gd$.rows), keys = slice_group_keys_of(gd)))
  }
  group_cols <- gm$group_cols

  # "select() + collect() ONLY the group columns" -- built directly from
  # the existing gpu_select()/collect() primitives rather than routing
  # through the dplyr::select() S3 generic, since this is an internal
  # projection with no user-facing meaning of its own.
  key_col_idx <- match(group_cols, schema$names) - 1L
  key_ptr <- wrap_gpu_call("slice_sample", gpu_select(materialized$ptr, key_col_idx))
  key_schema <- list(names = group_cols, types = schema$types[key_col_idx + 1L])
  key_schema$factor_levels <- schema$factor_levels[intersect(group_cols, names(schema$factor_levels))]
  key_tbl <- collect_frame(new_tbl_gpu(ptr = key_ptr, schema = key_schema))
  list(rows = vctrs::vec_group_loc(key_tbl)$loc, keys = NULL)
}

# Draw each group's rows with `draw(group_size)` (the local indices dplyr's
# sample.int() call for that group returns), in group order, and gather them
# on the GPU. The grouping of `materialized` stays on the result, as dplyr's
# slice() leaves it: a `.drop = FALSE` table keeps every group, so when a
# group ends up empty its keys are fixed on the result (see fixed_keys_of());
# a `.drop = TRUE` table loses its empty groups.
# @param groups slice_sample_groups()'s result
# @keywords internal
slice_sample_gather <- function(materialized, gm, groups, draw) {
  rows_list <- groups$rows
  idx <- vector("list", length(rows_list))
  for (k in seq_along(rows_list)) {
    rows <- rows_list[[k]]
    idx[[k]] <- rows[draw(length(rows))]
  }
  emptied <- any(lengths(idx) == 0L)
  idx <- as.integer(unlist(idx))

  out_groups <- if (identical(gm$mode, "group_by")) gm$group_cols else character()
  group_drop <- if (length(out_groups) > 0L) materialized$group_drop %||% TRUE else TRUE
  # Only the gather is wrapped (and so retried on an OOM): the rows above are
  # drawn once, a second draw would move the RNG and change the sample.
  new_ptr <- wrap_gpu_call("slice_sample", gpu_slice_indices(materialized$ptr, as.double(idx)))
  carry_frame_meta(
    new_tbl_gpu(ptr = new_ptr, schema = materialized$schema, groups = out_groups,
                group_drop = group_drop,
                fixed_keys = if (emptied && isFALSE(group_drop)) groups$keys,
                col_attrs = col_attrs_without_names(materialized[["col_attrs"]])),
    materialized
  )
}

# --- sample_n() / sample_frac() (F29) -----------------------------------------
#
# dplyr: `slice(tbl, local({ size <- check_size(size, n(), replace);
# sample.int(n(), size, replace = replace) }))` per group (sample_frac: `size
# <- round(n() * check_frac(size, replace))`), the same group order and output
# order as slice_sample(). Native when dplyr's calls can be reproduced without
# the data mask: no `weight`, a constant `size`, and no group that would make
# dplyr raise (it raises from inside slice(), after drawing earlier groups, so
# those calls run on the CPU and dplyr gives the error and the RNG state).

# The size of sample_n()/sample_frac() when it is a non-negative constant that
# evaluating leaves the RNG untouched, else NULL.
# @keywords internal
sample_const_size <- function(size_quo, schema) {
  size <- top_n_const(size_quo, rlang::quo_get_env(size_quo), schema)
  if (is.null(size) || size < 0) NULL else size
}

# Shared body of sample_n.tbl_gpu() and sample_frac.tbl_gpu().
# @param frac TRUE for sample_frac()
# @param fallback function(tbl) running dplyr's verb on the CPU, with the size
#   and weight quosures injected and `.env` forwarded
# @keywords internal
sample_rows_impl <- function(tbl, size_quo, replace, weight_quo, env, frac, fallback) {
  verb <- if (frac) "sample_frac" else "sample_n"
  cpu <- function(x, reason) gpu_fallback(verb, x, fallback, reason = reason)
  was_lazy <- identical(tbl$exec_mode, "lazy")

  if (!rlang::quo_is_null(weight_quo) || !(isTRUE(replace) || isFALSE(replace)) ||
      length(current_schema(tbl)$names) == 0L) {
    return(cpu(tbl, "weights, a non-logical `replace` or a table with no columns are sampled by dplyr."))
  }
  size <- sample_const_size(size_quo, current_schema(tbl))
  if (is.null(size)) return(cpu(tbl, "the sample size is not a constant the GPU can resolve without side effects."))

  materialized <- if (has_pending_ops(tbl)) compute(tbl) else tbl
  gm <- list(mode = if (length(materialized$groups) > 0L) "group_by" else "none",
             group_cols = materialized$groups)
  groups <- slice_sample_groups(materialized, gm)
  gsizes <- lengths(groups$rows)
  ok <- if (frac) {
    size <= 1 || replace
  } else {
    # sample.int() cannot draw from an empty group with replacement
    all(size <= gsizes | replace) && !(replace && size > 0 && any(gsizes == 0L))
  }
  if (!ok) {
    res <- cpu(materialized, "the sample is larger than a group without replacement, or draws from an empty group; dplyr handles it.")
    return(if (was_lazy && is_tbl_gpu(res)) as_lazy(res) else res)
  }

  if (!is.null(env)) {
    rlang::inform(if (frac) {
      "`.env` is deprecated and no longer has any effect"
    } else {
      "`sample_n()` argument `.env` is deprecated and no longer has any effect."
    })
  }
  result <- slice_sample_gather(materialized, gm, groups, function(gsize) {
    n_draw <- if (frac) round(gsize * size) else size
    sample.int(gsize, n_draw, replace = replace)
  })
  if (was_lazy) as_lazy(result) else result
}

#' Sample rows by number or fraction
#'
#' `sample_n()` and `sample_frac()` (superseded by [slice_sample()] in dplyr)
#' on a GPU table. Without `weight` they draw row indices on the CPU with the
#' exact `sample.int()` calls dplyr makes, so the same `set.seed()` gives the
#' same rows, and gather them on the GPU like [slice_sample.tbl_gpu()]. A
#' `weight`, a `size` that reads the data (a column, `n()`) or draws random
#' numbers, and any call dplyr would raise an error for (e.g. a `size` larger
#' than a group without `replace`) run in dplyr on the CPU (see [cuplyr-fallback]),
#' where dplyr raises the error and consumes the RNG itself.
#'
#' @param tbl A `tbl_gpu` object.
#' @param size Number of rows (`sample_n()`) or fraction of rows
#'   (`sample_frac()`) to sample, per group.
#' @param replace Whether to sample with replacement.
#' @param weight Sampling weights; always run on the CPU.
#' @param .env Deprecated, as in dplyr.
#' @param ... Passed on to dplyr when the call runs on the CPU.
#' @return A `tbl_gpu` object with the sampled rows, grouped like `tbl`.
#' @name sample_n.tbl_gpu
#' @export
#' @importFrom dplyr sample_n
sample_n.tbl_gpu <- function(tbl, size, replace = FALSE, weight = NULL,
                              .env = NULL, ...) {
  if (!is.null(.subset2(tbl, "col_attrs")) && col_names_move(tbl)) {
    return(rowwise_cpu(tbl, "sample_n", reason = col_names_reason(tbl)))
  }
  if (is_rowwise_gpu(tbl)) {
    return(rowwise_cpu(tbl, "sample_n"))
  }
  size_quo <- rlang::enquo(size)
  weight_quo <- rlang::enquo(weight)
  sample_rows_impl(tbl, size_quo, replace, weight_quo, .env, frac = FALSE, function(t) {
    dplyr::sample_n(t, !!size_quo, replace = replace, weight = !!weight_quo, .env = .env, ...)
  })
}

#' @rdname sample_n.tbl_gpu
#' @export
#' @importFrom dplyr sample_frac
sample_frac.tbl_gpu <- function(tbl, size = 1, replace = FALSE, weight = NULL,
                                 .env = NULL, ...) {
  if (!is.null(.subset2(tbl, "col_attrs")) && col_names_move(tbl)) {
    return(rowwise_cpu(tbl, "sample_frac", reason = col_names_reason(tbl)))
  }
  if (is_rowwise_gpu(tbl)) {
    return(rowwise_cpu(tbl, "sample_frac"))
  }
  size_quo <- rlang::enquo(size)
  weight_quo <- rlang::enquo(weight)
  sample_rows_impl(tbl, size_quo, replace, weight_quo, .env, frac = TRUE, function(t) {
    dplyr::sample_frac(t, !!size_quo, replace = replace, weight = !!weight_quo, .env = .env, ...)
  })
}

#' Sample rows
#'
#' Keeps a random sample of rows of a GPU table, as `dplyr::slice_sample()`
#' does. The row numbers are drawn in R with the same `sample.int()` calls
#' dplyr makes, so the same `set.seed()` gives the same rows as dplyr; the
#' rows are then gathered on the GPU. This works ungrouped, after
#' `group_by()` and with `by`. A lazy table's pending steps run first, since
#' the draw needs the row count. `weight_by` runs in dplyr on the CPU (see
#' [cuplyr-fallback]), since the weights are values of the data.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Not used; for extensibility, must be empty.
#' @param n Number of rows to sample. Default `1` if neither `n` nor
#'   `prop` is supplied. Negative values are clamped like
#'   [slice_head.tbl_gpu()]'s `n`. With `replace = TRUE`, a non-negative
#'   `n`/`prop` is not clamped to the table's (or group's) row count:
#'   oversampling with replacement is allowed and gives a larger result;
#'   without `replace`, oversampling silently clamps (no error).
#' @param prop Proportion of rows to sample (`n = prop * nrow(.data)`,
#'   subject to the same clamp rule as `n`).
#' @param by Optional grouping columns for this call only, run on the GPU.
#'   As in dplyr, the groups are drawn (and appear in the result) in the
#'   order each one first appears in `.data`, and the result is ungrouped.
#'   Supplying `by` when `.data` is already grouped (via `group_by()`) is an
#'   error, as in dplyr.
#' @param weight_by Sampling weights. A call with `weight_by` runs in dplyr
#'   on the CPU.
#' @param replace Whether to sample with replacement.
#'
#' @return A `tbl_gpu` object with the sampled rows.
#'
#' @export
#' @importFrom dplyr slice_sample
slice_sample.tbl_gpu <- function(.data, ..., n, prop, by = NULL,
                                  weight_by = NULL, replace = FALSE) {
  if (!is.null(.subset2(.data, "col_attrs")) && col_names_move(.data)) {
    return(rowwise_cpu(.data, "slice_sample", reason = col_names_reason(.data)))
  }
  if (is_rowwise_gpu(.data)) {
    return(rowwise_cpu(.data, "slice_sample"))
  }
  dots <- rlang::enquos(...)
  by_quo <- rlang::enquo(by)
  weight_quo <- rlang::enquo(weight_by)
  amt <- resolve_slice_amount(n, prop, call = rlang::current_env())
  check_unique_input_names(.data)
  np <- slice_np(n, prop)

  # resolve_by() (via slice_group_mode()) raises dplyr's own
  # "Can't supply `by`..." error when `.data` is already grouped -- that
  # error is real, correct behavior and must propagate, not be swallowed
  # into a fallback, so this call is deliberately OUTSIDE any tryCatch()
  # (same pattern as slice_head.tbl_gpu() etc.).
  gm <- slice_group_mode(.data, by_quo, "by", call = rlang::current_env())

  # Zero columns: the sample is only a row count, drawn by dplyr itself on a
  # stand-in of that height (same RNG use, see slice_zero_column()).
  if (identical(gm$mode, "none")) {
    zero <- slice_zero_column(.data, function(tbl) {
      # (`!!quote(!!weight_quo)`: as slice_min())
      rlang::inject(dplyr::slice_sample(tbl, !!!dots, !!!np, weight_by = !!quote(!!weight_quo),
                                         replace = replace))
    })
    if (!is.null(zero)) return(zero)
  }

  cpu <- function(x, reason) {
    gpu_fallback("slice_sample", x, function(tbl) {
      rlang::inject(dplyr::slice_sample(tbl, !!!dots, !!!np, by = !!by_quo,
                                         weight_by = !!quote(!!weight_quo), replace = replace))
    }, reason = reason)
  }

  if (length(dots) == 0 && rlang::quo_is_null(weight_quo)) {
    was_lazy <- identical(.data$exec_mode, "lazy")
    result <- slice_sample_native(.data, gm, amt$amount, amt$is_prop, replace, cpu)
    if (was_lazy && is_tbl_gpu(result)) result <- as_lazy(result)
    return(result)
  }

  cpu(.data, if (!rlang::quo_is_null(weight_quo)) {
    "`weight_by` samples with probabilities that need the column values on the host."
  } else {
    "slice_sample() with extra arguments is evaluated by dplyr."
  })
}
