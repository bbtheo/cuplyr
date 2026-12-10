# GPU-native count()/tally()/add_count() (Phase 3, task 5)
#
# All three are sugar over the existing group_by()/summarise()/mutate()/
# arrange() machinery -- no new AST node, no new C++ binding. `add_tally()`
# is NOT implemented here at all: it's a plain (non-generic) function in
# dplyr 1.2 that calls tbl_vars()/group_vars()/mutate()/arrange() internally
# (all generics/functions tbl_gpu already supports, see R/group-by.R's
# tbl_vars.tbl_gpu() and mutate()'s general window/aggregate machinery,
# Phase 5, which natively handles its internal `mutate(x, name := n()-or-
# sum(wt))` call), so the real `dplyr::add_tally()` works transparently on a
# tbl_gpu with no tbl_gpu-specific code at all.
#
# Semantics verified empirically against dplyr 1.2.1 (see
# tests/testthat/test-dplyr-count.R and the session notes in
# scratchpad/workflow_state.md) before writing this file:
#
#   - count(x, ...) = group_by(x, ..., .add = TRUE) |> tally() |>
#     <restore x's ORIGINAL grouping>. The "restore" step is NOT tally()'s
#     own summarise()-style "drop the last grouping level" rule -- it's
#     dplyr_reconstruct(out, x), which recomputes
#     intersect(group_vars(x), names(out)). Since x's own group columns are
#     always still present in the output (group_by(.add=TRUE) never removes
#     them), this intersect is *always* exactly x's original groups --
#     i.e. count() unconditionally restores the pre-call grouping in full,
#     even when x was grouped by more than one column (verified:
#     count(group_by(df, a, b), g) restores groups = c("a","b"), not
#     drop-last-style c("a")).
#   - tally(x) (called directly, no dots) has NO such reconstruction step:
#     it's exactly one summarise(x, name := n()-or-sum(wt)) call, so it
#     inherits summarise()'s default `.groups` behavior of dropping only
#     the LAST grouping level (verified: tally(group_by(df, a, b)) has
#     groups = "a"; tally(group_by(df, g)) is ungrouped). Phase 6, task 3
#     implemented real `.groups=` semantics in summarise() itself (see
#     R/summarise.R's `resolve_summarise_groups()`), so tally.tbl_gpu()'s
#     plain `summarise()` call now returns the correctly drop-last-grouped
#     result on its own -- the manual `orig_groups[-length(orig_groups)]`
#     restoration this file used to need (back when summarise() always
#     dropped ALL groups, a known tracked gap) is gone; only a defensive
#     `dplyr.summarise.inform = FALSE` override remains, matching real
#     dplyr's own `tally.data.frame()`.
#   - Name collisions (no explicit `name=`): dplyr's default name is "n",
#     bumped to "nn"/"nnn"/... only while it collides -- but the vars it
#     checks against differ between the two entry points, a genuinely
#     non-obvious empirical asymmetry:
#       - tally()'s check (used by count() too, via its internal tally()
#         call) is against `group_vars()` of the (post-.add) grouped table
#         ONLY -- an existing ordinary data column named "n" does NOT
#         trigger the bump (verified: count(tibble(g=.., n=..), g) still
#         names the output column "n", silently dropping the original "n"
#         data column, since summarise() only keeps group + aggregate
#         columns anyway).
#       - add_tally()'s check (used by add_count() too) is against
#         `tbl_vars()`, i.e. ALL columns -- an existing ordinary data
#         column named "n" DOES trigger the bump to "nn" (verified:
#         add_count(tibble(g=.., n=..), g) produces columns g, n, nn).
#   - wt = : `tally_n()` is `sum(wt, na.rm = TRUE)` when `wt` is given,
#     `n()` otherwise -- our own aggregation already always excludes NA
#     (see R/summarise.R), so a bare `sum(<wt-expr>)` (no na.rm needed) is
#     the exact equivalent; verified with NA in the weight column.
#   - Expression dots (`count(df, g = x %/% 10)`): dplyr's group_by()
#     supports both tidyselect-style column selection AND creating a new
#     column via a data-masked expression in the same `...` -- but our own
#     group_by.tbl_gpu() only supports the former (the old parse_group_cols() had
#     no mutate step). count()/add_count() need the latter, so this file
#     resolves dots the same way distinct.tbl_gpu() does (R/distinct.R):
#     parse each dot through the mutate IR, only emitting an actual
#     ast_mutate step for genuinely new/computed columns, leaving bare
#     existing-column references as a no-op. (Also verified: dplyr's own
#     count()/group_by() do NOT support tidyselect helpers like
#     starts_with() in this position -- group_by()'s `...` is data-masked,
#     not selecting, so `count(df, starts_with("x"))` errors in real dplyr
#     too. Not supported here either, for the same reason.)
#   - add_count()'s per-row broadcast goes through mutate()'s general
#     window/aggregate machinery (Phase 5, R/window.R/src/ops_window.cpp) --
#     as of Phase 5 task W9, this REPLACED the narrow join-back-based
#     `grouped_aggregate_mutate()` this used to route through, once the
#     general window path covered the exact same `n()`/`sum(<expr>)` shape
#     natively. NA keys are grouped together correctly (cudf's groupby uses
#     `null_policy::INCLUDE`, see src/ops_groupby.cpp) and original row
#     order is preserved (the window kernel's scatter-back step,
#     src/ops_window.cpp). See test-dplyr-count.R's dedicated NA-key tests.
#   - `.drop` (count()'s factor-levels arg): defaults to
#     group_by_drop_default(x) and is passed to group_by(); with `.drop =
#     FALSE` the result gets zero-count rows for empty factor groups (summarise()
#     adds them, F33).
#     add_count()'s `.drop` was deprecated in dplyr 1.0.0 and errors if
#     supplied at all (replicated here without a `lifecycle` dependency).

# Resolve dplyr:count()'s `...` dots into concrete grouping column names,
# building an ast_mutate step for any dot that isn't already a bare
# existing-column reference under its own name (mirrors distinct.tbl_gpu()'s
# own dot-resolution loop, R/distinct.R -- see that file for the identical
# pattern applied to distinct()'s key columns).
#
# @param .data A tbl_gpu object
# @param dots A list of quosures, as returned by rlang::enquos(...)
#   (NOT yet named -- this function names unnamed dots itself, silently,
#   matching dplyr's count()/group_by(), which don't warn for an unnamed
#   computed grouping expression)
# @param call The verb's frame, which a missing-column error reports
# @param notice_verb The verb a CPU fallback of the key mutate() reports as
# @return `list(data = <tbl_gpu, with any needed mutate step applied>,
#   names = <character vector of resolved column names, in dot order>)`, or
#   `NULL` when a dot is not in the expression IR (a user function, a
#   column-free call that needs the data mask, ...): the caller then re-runs
#   the whole call through dplyr (`gpu_fallback()`)
# @keywords internal
resolve_grouping_dots <- function(.data, dots, call = rlang::caller_env(),
                                  notice_verb = "count") {
  # dplyr's branch is decided over every dot, a NULL (not a variable
  # reference) included
  needs_mutate <- dots_need_mutate(dots)
  # count(df, NULL) is count(df): NULL dots are dropped
  dots <- dots[!vapply(dots, rlang::quo_is_null, logical(1))]
  if (length(dots) == 0) {
    return(list(data = .data, names = character(0)))
  }

  schema <- current_schema(.data)
  # dplyr's add_computed_columns(): all-variable-reference dots just name
  # existing columns (a missing one is an error), nothing is evaluated
  if (!needs_mutate) {
    return(list(data = .data,
                names = unique(variable_reference_names(dots, schema, distinct = FALSE,
                                                        call = call))))
  }
  # (#74, narm_screen(): the loop below may give a key up after parsing it)
  impure <- narm_screen(dots, schema)
  if (!is.null(impure)) {
    fallback_dot_failed(attr(impure, "expr"), as.character(impure))
    return(NULL)
  }
  # (the names the user gave, for an error in a key)
  user_names <- names(dots) %||% rep("", length(dots))
  dots <- name_dots_silently(dots)
  expressions <- list()
  names_out <- character(length(dots))
  computed <- logical(length(dots))
  any_window <- FALSE

  # (#72: a key's fold that warns is recorded for the verb's one condition,
  # R/fold-warn.R; a key the user did not name is shown without a name. The
  # collector reads `i` (and no `provenance` or `origin`) from this frame, and is
  # disarmed on every way out)
  fold_warn_dots(dots, labels = user_names)
  fold_warn_arm(environment())
  on.exit(fold_warn_disarm(), add = TRUE)
  for (i in seq_along(dots)) {
    new_name <- names(dots)[i]
    expr <- dots[[i]]

    ir <- parse_key_ir(expr, schema, user_names[[i]], call)

    # Not in the expression IR, or a factor outside the places F18's rule
    # allows (ir_factor_rule()): the caller hands the whole call to dplyr
    # (F88: claimed for the dot, with the parse's cause or the factor's)
    if (is.null(ir)) {
      fallback_dot_failed(expr)
      return(NULL)
    }
    if (ir_factor_rule(ir, schema) == "cpu") {
      fallback_dot_failed(expr, "a factor in this grouping expression needs its labels, which dplyr combines.")
      return(NULL)
    }
    # (#74, narm_key_reason: no later key is parsed)
    if (ir_has_narm_minmax(ir)) {
      fallback_dot_failed(expr, narm_key_reason)
      return(NULL)
    }

    is_trivial_copy <- identical(ir$kind, "col") && identical(ir$name, new_name)

    if (!is_trivial_copy) {
      step <- make_mutate_expr(new_name, ir, schema)
      expressions <- c(expressions, list(step))
      schema <- update_schema_for_expr(schema, step)
      computed[i] <- TRUE
      any_window <- any_window || ir_has_window(ir)
    }

    names_out[i] <- new_name
  }

  fold_warn_disarm()
  result <- .data
  if (any_window) {
    # As distinct(): a window or aggregate key is computed by mutate() over
    # the whole table, grouped or not (#29)
    # (#72: that mutate() folds the keys again: its folds replace this loop's,
    # and are the verb's, named by the user's labels)
    fold_warn_drop()
    result <- mutate_keys_ungrouped(.data, dots[computed], notice_verb, at = which(computed))
    if (is.null(result)) {
      fallback_dot_failed(NA_integer_, "the computed grouping columns could not be built on the GPU.")
      return(NULL)
    }
  } else if (length(expressions) > 0) {
    result <- push_op(.data, ast_mutate(input_node(.data), expressions))
  }
  result <- regroup_for_keys(result, names_out)

  list(data = result, names = unique(names_out))
}

# (#74) A key's (or `wt`'s) min()/max(na.rm = TRUE), for a group with no value
# left, warns in dplyr with the verb that evaluates it (`count()`,
# `distinct()`, `group_by()`, `add_count()`). The GPU computes the call in the
# key's mutate(), whose warning would name `mutate()` and label a key the user
# left unnamed by its column name: such a key is the verb's to run whole. Only
# a key whose parse holds the call (ir_has_narm_minmax()) is: one that folds to
# a constant, or with `na.rm = FALSE`, stays on the GPU.
narm_key_reason <- "dplyr's warning for a min()/max(na.rm = TRUE) over a group with no value left names this verb."

# The first of the quosures `dots` that holds a min()/max(na.rm = TRUE) the GPU
# would compute, judged on its parse (0L for none). Each dot is parsed against
# the running schema `schema` plus the columns the dots before it make, as the
# verb evaluates them (a key reading an earlier key reads that key's column,
# not a variable of its name). A dot that calls min()/max() with `na.rm` but
# does not parse, or comes after a dot that does not, counts too: the GPU can't
# say what it does. Parses only when some dot calls min()/max() with `na.rm`,
# and the verb has screened the call then (narm_screen()): every column-free
# call is pure, so parsing it here and again in the verb's own parse is the
# same. A pure fold that warns gives the dot up (the screen's mark), and any
# other plain warning is muffled: the verb's own parse, or dplyr, raises it (one
# that a second run does not raise again, a promise's, is queued for the end of
# the call).
# @keywords internal
narm_minmax_dot <- function(dots, schema) {
  # (all.names() first: a call that names neither min nor max, nearly every
  # call, pays one C-level walk and nothing more)
  if (!minmax_dots_mention(dots) || !expr_has_minmax_na_rm(dots)) {
    return(0L)
  }
  nms <- rlang::names2(dots)
  for (i in seq_along(dots)) {
    # (#72: a plain warning is muffled; one of a promise the dot forces is raised
    # when the call ends, ir_probe_run())
    ir <- ir_probe_run(function() ir_parse_quo(dots[[i]], schema), all = FALSE)
    if (is.null(ir)) {
      later <- which(vapply(dots[i:length(dots)], expr_has_minmax_na_rm, logical(1)))
      return(if (length(later) > 0L) i - 1L + later[[1L]] else 0L)
    }
    if (ir_has_narm_minmax(ir)) {
      return(i)
    }
    nm <- if (nzchar(nms[[i]])) nms[[i]] else rlang::as_label(dots[[i]])
    schema <- update_schema_for_expr(schema, make_mutate_expr(nm, ir, schema))
  }
  0L
}

# (#74) The screen of a verb call whose dots call min()/max() with `na.rm`: the
# verb may parse such a dot and then give the call to dplyr (narm_key_reason,
# filter()'s predicate, mutate()'s window stages), and the parse has folded the
# dots' column-free calls by then, which dplyr evaluates again. So a call that
# holds a column-free call not known to be pure (impure_const_call_text(), the
# rule of summarise(), F75) goes to dplyr before anything is parsed: the
# reason, or NULL. When every one is pure the call is marked screened
# (fallback_mark_screened()), so a fold that warns is given up for dplyr's
# one warning rather than raised by the fold and again by dplyr.
# @param dots the verb's quosures (`wt` included)
# @param schema the schema they are evaluated against
# @param mentions whether a dot names min or max at all (minmax_dots_mention()),
#   when the verb has that answer already from a scan it makes anyway
# @param grouped whether the verb evaluates the dots once per group (the notice's text)
# @keywords internal
narm_screen <- function(dots, schema, mentions = minmax_dots_mention(dots), grouped = FALSE) {
  # (the common call names neither: nothing is walked in R)
  if (!mentions || !expr_has_minmax_na_rm(dots)) {
    return(NULL)
  }
  impure <- impure_const_call_text(dots, schema, grouped = grouped)
  if (is.null(impure)) {
    fallback_mark_screened()
  }
  impure
}

# Does any of the quosures (or one expression) call min()/max() with a `na.rm`
# argument anywhere? (The cheap syntactic screen before narm_minmax_dot()'s parse.)
# One walk, linear in the size of the expression: it prunes nothing itself, the
# callers gate on minmax_dots_mention() (one C-level all.names() per dot) first.
# @keywords internal
expr_has_minmax_na_rm <- function(x) {
  # (base checks, per node. An element is passed on unforced and tested first:
  # an empty argument, an unsupplied `{{ arg }}` and a lambda's formal with no
  # default are the missing arg, which must not be assigned or looped over.)
  if (identical(x, quote(expr = ))) {
    return(FALSE)
  }
  if (inherits(x, "quosure")) {
    return(expr_has_minmax_na_rm(.subset2(x, 2L)))
  }
  if (is.call(x)) {
    head <- call_head_name(x)
    if (!is.null(head) && head %in% c("min", "max") && "na.rm" %in% names(x)) {
      return(TRUE)
    }
    # (as.list(): x[[i]] on a call walks its argument list from the head)
    args <- as.list(x)
    for (i in seq_along(args)[-1L]) {
      if (expr_has_minmax_na_rm(args[[i]])) {
        return(TRUE)
      }
    }
    return(FALSE)
  }
  if (is.list(x)) {
    # (by index: `for (el in x)` would force a formals pairlist's missing arg)
    for (i in seq_along(x)) {
      if (expr_has_minmax_na_rm(.subset2(x, i))) {
        return(TRUE)
      }
    }
  }
  FALSE
}

# Compute the computed grouping keys `comp_dots` (a named list of quosures) of
# count()/add_count()/distinct() with mutate()'s own window planning, on the
# table with its grouping removed (dplyr's add_computed_columns() evaluates
# them on ungroup(.data), #5598), then give the table back its grouping:
# mutate() keeps every row, so groups and `.drop` stay valid; the fixed keys
# stay too and are the caller's to drop (regroup_for_keys()).
# Same pattern as group_by()'s computed dots. A CPU fallback of the inner
# mutate() reports as `verb`.
#
# (#72: the warnings its folds raise are the verb's, not mutate()'s: the keys'
# folds go to the verb's collector as the dots `at` of the verb's, R/fold-warn.R)
# @param at the verb's dot index of each of `comp_dots`
# @return The table with the key columns, or `NULL` when mutate() did not
#   return a tbl_gpu (the caller falls back whole)
# @keywords internal
mutate_keys_ungrouped <- function(.data, comp_dots, verb, at = seq_along(comp_dots)) {
  prev_as <- fallback_notice_as(verb, paste(vapply(comp_dots, notice_expr_text, character(1)),
                                            collapse = ", "))
  on.exit(fallback_notice_restore(prev_as), add = TRUE)
  inner <- fold_warn_inner_begin()
  on.exit(fold_warn_delegate(NULL), add = TRUE)
  out <- dplyr::mutate(dplyr::ungroup(.data), !!!comp_dots)
  fold_warn_inner_end(inner, at)
  if (!is_tbl_gpu(out)) {
    return(NULL)
  }
  if (length(.subset2(.data, "groups")) == 0L) {
    return(out)
  }
  copy_frame_meta(new_tbl_gpu(
    ptr = .subset2(out, "ptr"),
    schema = .subset2(out, "schema"),
    lazy_ops = .subset2(out, "lazy_ops"),
    groups = .subset2(.data, "groups"),
    group_drop = .subset2(.data, "group_drop") %||% TRUE,
    exec_mode = .subset2(out, "exec_mode"),
    nrow = out[["nrow"]],
    fixed_keys = .subset2(.data, "fixed_keys"),
    unspecified = out[["unspecified"]],
    col_attrs = out[["col_attrs"]]
  ), .data, bare = FALSE)
}

# dplyr's add_computed_columns() runs dplyr_col_modify() over every dot of the
# mutate branch, which regroups the table when any dot is named like a group
# column (a bare `g` next to a computed key included). With `.drop = FALSE`
# the regroup keeps a factor's unused levels and loses the empty groups an
# earlier filter()/slice() kept, i.e. the fixed keys.
# @keywords internal
regroup_for_keys <- function(.data, dot_names) {
  if (any(dot_names %in% .subset2(.data, "groups")) && !is.null(.subset2(.data, "fixed_keys"))) {
    drop_fixed_keys(.data)
  } else {
    .data
  }
}

# Pick the aggregation's output column name: the user's explicit `name=` if
# given, else "n" bumped to "nn"/"nnn"/... while it collides with `vars`
# (dplyr's own n_name()/check_n_name() rule). Callers pass different `vars`
# for count()/tally() (group columns only) vs add_count() (every column) --
# see this file's header comment for the empirically-verified asymmetry.
#
# @param name Character or `NULL` (the user's `name=` argument)
# @param vars Character vector to avoid colliding with
# @param arg,call The argument name and the call (or environment) a bad `name`
#   is reported against. The default is the calling verb's frame (`tally()`);
#   count() and add_count() pass the call dplyr reports, `tally()` and
#   `add_tally()`, because dplyr checks `name` inside those.
# @return Character, the resolved column name
# @keywords internal
resolve_agg_name <- function(name, vars, arg = rlang::caller_arg(name),
                             call = rlang::caller_env()) {
  if (!is.null(name)) {
    # dplyr's check_n_name(): a single string, with rlang's standalone message
    check_string(name, arg = arg, call = call)
    return(name)
  }
  candidate <- "n"
  while (candidate %in% vars) {
    candidate <- paste0("n", candidate)
  }
  # dplyr's check_n_name()
  if (candidate != "n") {
    rlang::inform(c(
      paste0("Storing counts in `", candidate, "`, as `n` already present in input"),
      i = "Use `name = \"new_name\"` to pick a new name."
    ))
  }
  candidate
}

# Build the (unevaluated) aggregation call for count()/tally()/add_count():
# `n()` if no weight column, `sum(<wt-expr>, na.rm = TRUE)` otherwise.
#
# `for_mutate` is now a no-op kept only for call-site clarity/back-compat:
# BOTH `count()`/`tally()` (via `summarise()`) and `add_count()` (via
# `mutate()`'s window/aggregate machinery) need na.rm=TRUE spelled out
# explicitly -- this is the exact equivalent of dplyr's own
# `tally_n()`'s unconditional `sum(wt, na.rm = TRUE)`. Before Phase
# 6 task 6.1 (Fix A), `summarise()`'s own real groupby aggregation always
# excluded NA unconditionally (a bug -- it didn't honor R's na.rm = FALSE
# default at all), so a bare `sum(<wt-expr>)` happened to already behave
# like na.rm=TRUE for the `count()`/`tally()` call site; now that
# `summarise()` honors na.rm=FALSE by default (matching R and dplyr), that
# implicit behavior is gone, and na.rm=TRUE must be explicit here too, same
# as `add_count()` already required (see `ir_parse_sum_call()`, R/ir.R, for
# the mutate()-side na.rm=TRUE desugar this exercises there).
#
# @param wt_quo A quosure, as returned by rlang::enquo(wt) -- possibly NULL
#   (rlang::quo_is_null())
# @param schema The schema `wt` is evaluated against (the grouped table's)
# @param for_mutate Logical, unused (kept for call-site clarity) -- both
#   branches now build the identical `sum(<wt-expr>, na.rm = TRUE)` call
# @return A language object: `dplyr::n()`, or `base::sum(<wt-expr>, na.rm = TRUE)`
# @keywords internal
build_count_agg_call <- function(wt_quo, schema, for_mutate = FALSE) {
  # (qualified, as dplyr's tally_n() builds them: a function of the caller's
  # named `sum` or `n` is never what count() calls)
  if (rlang::quo_is_null(wt_quo)) {
    return(quote(dplyr::n()))
  }
  # The quosure itself, as dplyr's tally_n() splices it, so `wt` keeps the
  # caller's environment (`wt = y * k` with a local `k`, a call to a local
  # function). A bare name that is a column stays a symbol: `sum(<column>)` is
  # the summarise fast path. Any other name is the caller's variable, which a
  # symbol would look up in the wrong frame.
  expr <- rlang::quo_get_expr(wt_quo)
  rlang::call2(quote(base::sum), if (is.symbol(expr) && as.character(expr) %in% schema$names) expr else wt_quo,
               na.rm = TRUE)
}

#' Count observations by group
#'
#' Counts the number of rows (or sums a weight column) for each combination
#' of `...`, as `dplyr::count()` does. It is [group_by.tbl_gpu()] followed by
#' [summarise.tbl_gpu()] (and [arrange.tbl_gpu()] with `sort = TRUE`), and
#' runs on the GPU. A grouping expression the GPU can't compute runs the whole
#' call in dplyr on the CPU. A `.drop = FALSE` grouping with a factor key, or
#' a table with fixed group keys (after `filter()`, `semi_join()`, ... on a
#' `.drop = FALSE` table), also reads the (small) set of group keys back into
#' R to add the empty groups.
#'
#' @param x A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Column names or expressions to group by (e.g. `count(df, x)`
#'   or `count(df, g = x %/% 10)`). A computed expression is evaluated as in
#'   [mutate.tbl_gpu()]. If `x` is already grouped, these are added to the
#'   existing grouping (as `group_by(x, ..., .add = TRUE)`).
#' @param wt Optional weight column/expression. If supplied, each group's
#'   count is `sum(wt, na.rm = TRUE)` instead of the row count.
#' @param sort If `TRUE`, sorts the result in descending order of the count
#'   column.
#' @param name The name of the count column in the output. If `NULL`
#'   (default), uses `"n"`, or `"nn"`/`"nnn"`/... if `"n"` already names one
#'   of the grouping columns (those of `x` and those in `...`).
#' @param .drop Passed to [group_by.tbl_gpu()]; with `.drop = FALSE` the result
#'   has a zero-count row for every empty factor-level group, in `group_data()`
#'   order. Defaults to `group_by_drop_default(x)`.
#'
#' @return A `tbl_gpu` object with one row per group, containing the
#'   grouping columns and the count column. If `x` was ungrouped, the result
#'   is ungrouped; if `x` was grouped, the result keeps all of `x`'s grouping,
#'   as in dplyr (not one level less, as after `summarise()`).
#'
#' @seealso
#' \code{\link{tally.tbl_gpu}}, \code{\link{group_by.tbl_gpu}},
#' \code{\link{summarise.tbl_gpu}}
#'
#' @export
#' @importFrom dplyr count
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#' gpu_mtcars |> count(cyl) |> collect()
#' gpu_mtcars |> count(cyl, sort = TRUE) |> collect()
count.tbl_gpu <- function(x, ..., wt = NULL, sort = FALSE, name = NULL,
                          .drop = dplyr::group_by_drop_default(x)) {
  # (dplyr's group_by() checks of the names written in `...`, before anything
  # is captured; see check_group_by_dots())
  check_regroup_dots(..., .add = TRUE)
  if (is_rowwise_gpu(x)) {
    return(rowwise_cpu(x, "count"))
  }
  dots <- rlang::enquos(...)
  wt_quo <- rlang::enquo(wt)
  orig_groups <- x$groups

  # F77: a grouping expression whose call head resolves to a function of the
  # user's rather than the native op is dplyr's to run (`wt` is screened by the
  # summarise() that sums it)
  shadowed <- shadow_screen_text(dots)
  # (F88: the reasons the grouping parses record for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  fold_warn_begin()
  resolved <- if (is.null(shadowed)) resolve_grouping_dots(x, dots)
  if (is.null(resolved)) {
    return(gpu_fallback("count", x, function(tbl) {
      dplyr::count(tbl, !!!dots, wt = !!wt_quo, sort = sort, name = name, .drop = .drop)
    }, reason = shadowed %||% fallback_failed_reason(
      dots, "a grouping expression has a form the GPU engine does not support."
    )))
  }
  # (#72: dplyr's one condition for the warnings the keys' folds raised)
  fold_warn_signal("count", sys.nframe())
  working <- resolved$data
  dot_names <- resolved$names

  # like count.data.frame(), `.drop` only applies when `...` regroups
  grouped <- if (length(dot_names) > 0) {
    dplyr::group_by(working, !!!rlang::syms(dot_names), .add = TRUE, .drop = .drop)
  } else {
    working
  }

  # dplyr's count.data.frame() hands over to tally(), whose check_n_name()
  # raises the error: "Error in `tally()`"
  agg_name <- resolve_agg_name(name, grouped$groups, call = quote(tally()))
  agg_call <- build_count_agg_call(wt_quo, current_schema(grouped))
  # (F88: a fallback of the summarise() below is count()'s, for `wt`)
  # (and of a CPU route for column names, which has no expression to name)
  if (!rlang::quo_is_null(wt_quo) || !is.null(.subset2(x, "col_attrs"))) {
    prev_as <- fallback_notice_as("count", if (!rlang::quo_is_null(wt_quo)) notice_expr_text(wt_quo) else NA_character_)
    on.exit(fallback_notice_restore(prev_as), add = TRUE)
  }

  # Defensive `dplyr.summarise.inform = FALSE` override (Phase 6, task 3),
  # matching real dplyr's own count()->tally() path (see
  # tally.tbl_gpu()'s identical guard below): count()'s own grouping
  # restoration is unconditional (the `new_tbl_gpu()` call just below always
  # overrides whatever `summarise()` itself computed for `$groups`), so this
  # is purely about not emitting a spurious regroup message when the
  # underlying summarise() peels a multi-column grouping.
  old_opt <- getOption("dplyr.summarise.inform")
  on.exit(options(dplyr.summarise.inform = old_opt), add = TRUE)
  options(dplyr.summarise.inform = FALSE)

  # (spliced by summarise()'s own capture, as dplyr's tally() does: `wt` is not
  # walked again in this frame, see the splice rule after pronoun_call_name(), R/ir.R)
  result <- dplyr::summarise(grouped, !!agg_name := !!agg_call)
  out_groups <- set_intersect(orig_groups, result$schema$names)

  if (isTRUE(sort)) {
    result <- dplyr::arrange(result, dplyr::desc(!!rlang::sym(agg_name)))
  }

  # The transient grouping above dropped the input's attributes and class;
  # dplyr_reconstruct(out, x) gives x's (ungrouped x only) back.
  carry_frame_meta(new_tbl_gpu(
    ptr = result$ptr,
    schema = result$schema,
    lazy_ops = result$lazy_ops,
    groups = out_groups,
    group_drop = if (length(out_groups) > 0L) x$group_drop %||% TRUE else TRUE,
    exec_mode = result$exec_mode,
    col_attrs = result[["col_attrs"]]
  ), x)
}

#' Count the rows in each group (no additional grouping)
#'
#' Like [count.tbl_gpu()], but without any `...`: counts the rows of the
#' groups `x` already has (or of the whole table, if it is ungrouped). It is
#' one [summarise.tbl_gpu()] call and runs on the GPU.
#'
#' @param x A `tbl_gpu` object created by [tbl_gpu()].
#' @param wt Optional weight column/expression, as [count.tbl_gpu()].
#' @param sort If `TRUE`, sorts the result in descending order of the count
#'   column.
#' @param name The name of the count column. If `NULL` (default), uses
#'   `"n"`, or `"nn"`/`"nnn"`/... if `"n"` already names one of `x`'s
#'   grouping columns. As in dplyr, only the grouping columns are checked,
#'   where [add_count.tbl_gpu()] and `dplyr::add_tally()` check every column.
#'
#' @return A `tbl_gpu` with one row per group: the grouping columns and the
#'   count column. As after `summarise()`, the result drops the last
#'   grouping column and keeps the others; this differs from
#'   [count.tbl_gpu()], which keeps `x`'s grouping in full.
#'
#' @seealso \code{\link{count.tbl_gpu}}
#'
#' @export
#' @importFrom dplyr tally
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#' gpu_mtcars |> group_by(cyl) |> tally() |> collect()
tally.tbl_gpu <- function(x, wt = NULL, sort = FALSE, name = NULL) {
  if (is_rowwise_gpu(x)) {
    return(rowwise_cpu(x, "tally"))
  }
  wt_quo <- rlang::enquo(wt)
  orig_groups <- x$groups

  agg_name <- resolve_agg_name(name, orig_groups)
  agg_call <- build_count_agg_call(wt_quo, current_schema(x))
  # (F88: a fallback of the summarise() below is tally()'s, for `wt`)
  # (and of a CPU route for column names, which has no expression to name)
  if (!rlang::quo_is_null(wt_quo) || !is.null(.subset2(x, "col_attrs"))) {
    prev_as <- fallback_notice_as("tally", if (!rlang::quo_is_null(wt_quo)) notice_expr_text(wt_quo) else NA_character_)
    on.exit(fallback_notice_restore(prev_as), add = TRUE)
  }

  # Matches real dplyr's own `tally.data.frame()`, which wraps its internal
  # `summarise()` call in `local_options(dplyr.summarise.inform = FALSE)` --
  # a defensive suppression regardless of the caller's own
  # `dplyr.summarise.inform` setting (verified against dplyr 1.2.1's actual
  # source). Phase 6, task 3: now that `summarise()` itself implements the
  # real `.groups = "drop_last"` default, this plain `summarise()` call
  # ALREADY returns the correctly drop-last-grouped result (peeling only the
  # LAST grouping level) with no extra group-restoration step needed here --
  # unlike before this task, when `summarise()` always dropped ALL groups
  # and `tally()` had to manually recompute
  # `orig_groups[-length(orig_groups)]` itself.
  old_opt <- getOption("dplyr.summarise.inform")
  on.exit(options(dplyr.summarise.inform = old_opt), add = TRUE)
  options(dplyr.summarise.inform = FALSE)

  result <- dplyr::summarise(x, !!agg_name := !!agg_call)

  if (isTRUE(sort)) {
    result <- dplyr::arrange(result, dplyr::desc(!!rlang::sym(agg_name)))
  }

  result
}

#' Add a count column without collapsing rows
#'
#' Like [count.tbl_gpu()], but keeps every row and column of `x` and adds
#' the group's count (or weighted sum) as a new column on every row of the
#' group, as `dplyr::add_count()` does. It runs on the GPU: rows keep their
#' original order, and `NA` keys form one group, as in dplyr.
#'
#' @param x A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Column names or expressions to group by, as
#'   [count.tbl_gpu()]. If `x` is already grouped, they are added to its
#'   grouping for the count; the result keeps `x`'s own grouping.
#' @param wt Optional weight column/expression, as [count.tbl_gpu()].
#' @param sort If `TRUE`, sorts the result in descending order of the count
#'   column. No rows are collapsed, so every row of a group ties with the
#'   others; the sort is stable and keeps their order.
#' @param name The name of the count column. If `NULL` (default), uses
#'   `"n"`, or `"nn"`/`"nnn"`/... if `"n"` already names any column of `x`
#'   (where [count.tbl_gpu()] and [tally.tbl_gpu()] look at the grouping
#'   columns only), as in dplyr.
#' @param .drop Deprecated in dplyr 1.0.0; supplying it is an error, as in
#'   dplyr.
#'
#' @return A `tbl_gpu` with the same rows as `x`, plus the count column,
#'   grouped as `x` is.
#'
#' @seealso \code{\link{count.tbl_gpu}}
#'
#' @export
#' @importFrom dplyr add_count
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#' gpu_mtcars |> add_count(cyl) |> collect()
add_count.tbl_gpu <- function(x, ..., wt = NULL, sort = FALSE, name = NULL, .drop = NULL) {
  if (is_rowwise_gpu(x)) {
    return(rowwise_cpu(x, "add_count"))
  }
  if (!is.null(.drop)) {
    stop("`add_count(.drop = )` was deprecated in dplyr 1.0.0 and is no ",
         "longer accepted.", call. = FALSE)
  }
  # (as count(), after `.drop` as in dplyr's add_count_impl())
  check_regroup_dots(..., .add = TRUE)

  dots <- rlang::enquos(...)
  wt_quo <- rlang::enquo(wt)
  orig_groups <- x$groups

  # F77: as count()
  shadowed <- shadow_screen_text(dots)
  # (F88: the reasons the grouping parses record for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  add_count_cpu <- function(reason, expr = NA_character_) {
    gpu_fallback("add_count", x, function(tbl) {
      dplyr::add_count(tbl, !!!dots, wt = !!wt_quo, sort = sort, name = name)
    }, reason = reason, expr = expr)
  }
  # (#74) `wt` too is parsed, and given up for a min()/max(na.rm = TRUE)
  # (narm_key_reason: the mutate() below would name itself): screened with the
  # keys (narm_screen()), and judged before the keys are computed, on the
  # columns they make (narm_minmax_dot()), so nothing runs that dplyr reruns.
  if (is.null(shadowed) && minmax_dots_mention(list(wt_quo)) && expr_has_minmax_na_rm(wt_quo)) {
    # (the notice's text: dplyr evaluates the keys once, on ungroup(x), and `wt`
    # once per group of the table, or of the keys when there are some)
    # (narm_screen()'s two steps, split to word each: the same calls are judged)
    impure <- impure_const_call_text(as.list(dots), current_schema(x), grouped = FALSE) %||%
      impure_const_call_text(list(wt_quo), current_schema(x),
                             grouped = length(x$groups) > 0L || length(dots) > 0L)
    if (!is.null(impure)) {
      return(add_count_cpu(impure))
    }
    fallback_mark_screened()
    keys <- dots[!vapply(dots, rlang::quo_is_null, logical(1))]
    narm_dot <- narm_minmax_dot(c(as.list(name_dots_silently(keys)), list(wt_quo)), current_schema(x))
    if (narm_dot > 0L) {
      return(add_count_cpu(narm_key_reason,
                           notice_expr_text(if (narm_dot > length(keys)) wt_quo else keys[[narm_dot]])))
    }
  }
  fold_warn_begin()
  resolved <- if (is.null(shadowed)) resolve_grouping_dots(x, dots, notice_verb = "add_count")
  if (is.null(resolved)) {
    return(gpu_fallback("add_count", x, function(tbl) {
      dplyr::add_count(tbl, !!!dots, wt = !!wt_quo, sort = sort, name = name)
    }, reason = shadowed %||% fallback_failed_reason(
      dots, "a grouping expression has a form the GPU engine does not support."
    )))
  }
  # (#72: as count())
  fold_warn_signal("add_count", sys.nframe())
  working <- resolved$data
  dot_names <- resolved$names

  grouped <- if (length(dot_names) > 0) {
    dplyr::group_by(working, !!!rlang::syms(dot_names), .add = TRUE)
  } else {
    working
  }

  all_cols <- current_schema(grouped)$names
  # (dplyr's add_count() hands over to add_tally(), as count() does to tally())
  agg_name <- resolve_agg_name(name, all_cols, call = quote(add_tally()))
  agg_call <- build_count_agg_call(wt_quo, current_schema(grouped), for_mutate = TRUE)
  # (F88: a fallback of the mutate() below is add_count()'s, for `wt`)
  # (and of a CPU route for column names, which has no expression to name)
  if (!rlang::quo_is_null(wt_quo) || !is.null(.subset2(x, "col_attrs"))) {
    prev_as <- fallback_notice_as("add_count", if (!rlang::quo_is_null(wt_quo)) notice_expr_text(wt_quo) else NA_character_)
    on.exit(fallback_notice_restore(prev_as), add = TRUE)
  }

  # (#72: dplyr's add_tally() evaluates `wt` in this mutate() and the warning it
  # raises names add_count(): the mutate() reports into a sink of its own, which
  # is signalled here, named add_count())
  inner <- fold_warn_inner_begin()
  on.exit(fold_warn_delegate(NULL), add = TRUE)
  result <- dplyr::mutate(grouped, !!agg_name := !!agg_call)
  inner <- fold_warn_inner_end(inner)
  if (!is.null(inner)) {
    fold_warn_signal_sink(inner, "add_count", sys.nframe())
  }

  if (isTRUE(sort)) {
    result <- dplyr::arrange(result, dplyr::desc(!!rlang::sym(agg_name)))
  }

  out_groups <- set_intersect(orig_groups, result$schema$names)
  # The transient grouping above dropped the input's attributes and class;
  # dplyr_reconstruct(out, x) gives x's (ungrouped x only) back.
  carry_frame_meta(new_tbl_gpu(
    ptr = result$ptr,
    schema = result$schema,
    lazy_ops = result$lazy_ops,
    groups = out_groups,
    group_drop = if (length(out_groups) > 0L) x$group_drop %||% TRUE else TRUE,
    exec_mode = result$exec_mode,
    col_attrs = result[["col_attrs"]]
  ), x)
}
