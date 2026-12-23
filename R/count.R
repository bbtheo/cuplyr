# count(), tally() and add_count(), on group_by(), summarise(), mutate() and
# arrange(). `dplyr::add_tally()` is a plain function made of verbs tbl_gpu has
# (tbl_vars.tbl_gpu() is there for its name check): it needs no method.
#
# dplyr's rules, where they are easy to get wrong:
# - count(x, ...) gives x's own grouping back in full (dplyr_reconstruct(out, x)
#   keeps every group column still in the output); tally() is one summarise() and
#   drops the last group.
# - The default name "n" is bumped to "nn", "nnn", ... while it collides: with a
#   group column (`...` included) in count() and tally(), with any column in
#   add_count()/add_tally().
# - The count is `n()`, or `sum(wt, na.rm = TRUE)`.
# - `...` is data-masking (`count(df, g = x %/% 10)`), so tidyselect helpers are not
#   supported in it.
# - `.drop = FALSE` gives a zero-count row for every empty factor group (summarise()
#   adds them); add_count()'s `.drop` is defunct.

# Resolve count()'s and add_count()'s `...` into grouping column names, computing
# the ones that are not columns yet.
#
# @param dots Quosures, as captured
# @param call The verb's frame, which a missing-column error reports
# @param notice_verb The verb a CPU fallback of the key mutate() reports as
# @return `list(data, names)`: the table with the computed columns and the resolved
#   names in dot order, or `NULL` when a dot is not in the expression IR: the
#   caller re-runs the whole call through dplyr, with the reason claimed here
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

  # dplyr's add_computed_columns(): all-variable-reference dots just name
  # existing columns (a missing one is an error), nothing is evaluated
  if (!needs_mutate) {
    return(list(data = .data,
                names = unique(variable_reference_names(dots, current_schema(.data), distinct = FALSE,
                                                        call = call))))
  }
  compute_key_dots(
    .data, dots, call, notice_verb,
    factor_reason = "a factor in this grouping expression needs its labels, which dplyr combines.",
    window_reason = "the computed grouping columns could not be built on the GPU."
  )
}

# The keys of count(), add_count() and distinct() when some dot is named or
# computed: every dot is evaluated like mutate()'s, against a running schema so a
# later one can read an earlier one's column, and an unnamed one is named silently.
#
# @param dots Quosures, no NULL one
# @param call,verb As resolve_grouping_dots()'s `call` and `notice_verb`
# @param factor_reason,window_reason The verb's fallback reasons for a factor
#   expression, and for window keys mutate() could not build
# @param screen_named Are the dots named before narm_screen()? It words its reason for an
#   unnamed across() differently, and distinct() has always named its dots first.
# @return As resolve_grouping_dots()
compute_key_dots <- function(.data, dots, call = rlang::caller_env(), verb,
                             factor_reason, window_reason, screen_named = FALSE) {
  schema <- current_schema(.data)
  # (the loop below may give a key up after parsing it)
  impure <- narm_screen(if (screen_named) name_dots_silently(dots) else dots, schema)
  if (!is.null(impure)) {
    fallback_dot_failed(attr(impure, "expr"), as.character(impure))
    return(NULL)
  }
  # (the names the user gave, for an error in a key)
  user_names <- names(dots) %||% rep("", length(dots))
  dots <- name_dots_silently(dots)
  key_names <- names(dots)
  expressions <- list()
  computed <- logical(length(dots))
  any_window <- FALSE

  for (i in seq_along(dots)) {
    expr <- dots[[i]]
    ir <- parse_key_ir(expr, schema, user_names[[i]], call)

    # Not in the expression IR (a user function, a column-free call that needs the
    # data mask, ...), or a factor dplyr resolves through its labels.
    if (is.null(ir)) {
      fallback_dot_failed(expr)
      return(NULL)
    }
    if (ir_factor_rule(ir, schema) == "cpu") {
      fallback_dot_failed(expr, factor_reason)
      return(NULL)
    }
    # (no later key is parsed)
    if (ir_has_narm_minmax(ir)) {
      fallback_dot_failed(expr, narm_key_reason)
      return(NULL)
    }

    # (a reference to an existing column under its own name computes nothing)
    if (!(identical(ir$kind, "col") && identical(ir$name, key_names[i]))) {
      step <- make_mutate_expr(key_names[i], ir, schema)
      expressions <- c(expressions, list(step))
      schema <- update_schema_for_expr(schema, step)
      computed[i] <- TRUE
      any_window <- any_window || ir_has_window(ir)
    }
  }

  result <- .data
  if (any_window) {
    # A window or aggregate key needs mutate()'s window planning, which a
    # hand-built ast_mutate lacks.
    result <- mutate_keys_ungrouped(.data, dots[computed], verb)
    if (is.null(result)) {
      fallback_dot_failed(NA_integer_, window_reason)
      return(NULL)
    }
  } else if (length(expressions) > 0) {
    # (its own op: push_op() carries factor levels onto a renamed factor key)
    result <- push_op(.data, ast_mutate(input_node(.data), expressions))
  }

  list(data = regroup_for_keys(result, key_names), names = unique(key_names))
}

# A key's (or `wt`'s) min()/max(na.rm = TRUE), for a group with no value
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
# other plain warning is muffled: the verb's own parse, or dplyr, raises it.
narm_minmax_dot <- function(dots, schema) {
  # (all.names() first: a call that names neither min nor max, nearly every
  # call, pays one C-level walk and nothing more)
  if (!minmax_dots_mention(dots) || !expr_has_minmax_na_rm(dots)) {
    return(0L)
  }
  nms <- rlang::names2(dots)
  for (i in seq_along(dots)) {
    ir <- tryCatch(
      withCallingHandlers(
        ir_parse_quo(dots[[i]], schema),
        warning = function(w) {
          if (identical(class(w), ir_plain_warning_class)) invokeRestart("muffleWarning")
        }
      ),
      error = function(e) NULL
    )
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

# The screen of a verb call whose dots call min()/max() with `na.rm`: the verb may
# parse such a dot and then give the call to dplyr (narm_key_reason, filter()'s
# predicate, mutate()'s window stages), and the parse has folded the dots'
# column-free calls by then, which dplyr evaluates again. So a call that holds a
# column-free call not known to be pure goes to dplyr before anything is parsed: the
# reason (impure_const_call_text()), or NULL. When every one is pure the call is
# marked screened, so a fold that warns is given up for dplyr's one warning.
# @param dots the verb's quosures (`wt` included)
# @param schema the schema they are evaluated against
# @param mentions minmax_dots_mention(dots), when the verb has that answer already
#   from a scan it makes anyway
# @param grouped whether the verb evaluates the dots once per group (the notice's text)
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
# argument anywhere? One walk that prunes nothing itself: the callers gate on
# minmax_dots_mention() (one C-level all.names() per dot) first.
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

# Compute the grouping keys `comp_dots` (a named list of quosures) with mutate()'s
# own window planning, on the table with its grouping removed (dplyr evaluates them
# on ungroup(.data)), then give the table back its grouping: mutate() keeps every
# row, so groups, `.drop` and the fixed keys stay valid (regroup_for_keys() drops the
# fixed keys where dplyr does). A CPU fallback of the inner mutate() reports as `verb`.
# `NULL` when mutate() did not return a tbl_gpu (the caller falls back whole).
mutate_keys_ungrouped <- function(.data, comp_dots, verb) {
  prev_as <- fallback_notice_as(verb, paste(vapply(comp_dots, notice_expr_text, character(1)),
                                            collapse = ", "))
  on.exit(fallback_notice_restore(prev_as), add = TRUE)
  out <- dplyr::mutate(dplyr::ungroup(.data), !!!comp_dots)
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
regroup_for_keys <- function(.data, dot_names) {
  if (any(dot_names %in% .subset2(.data, "groups")) && !is.null(.subset2(.data, "fixed_keys"))) {
    drop_fixed_keys(.data)
  } else {
    .data
  }
}

# The count column's name: the user's `name`, else "n" bumped to "nn"/"nnn"/...
# while it collides with `vars` (dplyr's check_n_name()).
# @param arg,call The argument name and the call (or environment) a bad `name`
#   is reported against: the calling verb's frame (`tally()`), or the call dplyr
#   reports, `tally()` and `add_tally()`, for count() and add_count()
resolve_agg_name <- function(name, vars, arg = rlang::caller_arg(name),
                             call = rlang::caller_env()) {
  if (!is.null(name)) {
    check_string(name, arg = arg, call = call)
    return(name)
  }
  candidate <- "n"
  while (candidate %in% vars) {
    candidate <- paste0("n", candidate)
  }
  if (candidate != "n") {
    rlang::inform(c(
      paste0("Storing counts in `", candidate, "`, as `n` already present in input"),
      i = "Use `name = \"new_name\"` to pick a new name."
    ))
  }
  candidate
}

# The aggregation call of count()/tally()/add_count(): `n()`, or
# `sum(<wt>, na.rm = TRUE)` with a weight, as dplyr's tally_n() builds it. Qualified:
# a function of the caller's named `sum` or `n` is never what count() calls.
# @param schema The schema `wt` is evaluated against (the grouped table's)
build_count_agg_call <- function(wt_quo, schema) {
  if (rlang::quo_is_null(wt_quo)) {
    return(quote(dplyr::n()))
  }
  # The quosure itself, so `wt` keeps the caller's environment (`wt = y * k` with a
  # local `k`). A bare name that is a column stays a symbol: `sum(<column>)` is the
  # summarise fast path. Any other name is the caller's variable, which a symbol
  # would look up in the wrong frame.
  expr <- rlang::quo_get_expr(wt_quo)
  rlang::call2(quote(base::sum), if (is.symbol(expr) && as.character(expr) %in% schema$names) expr else wt_quo,
               na.rm = TRUE)
}

# The step count(), tally() and add_count() share: `grouped` with its count column
# `agg_name`, sorted by it with `sort`. `x` is the verb's input.
count_aggregate <- function(verb, x, grouped, agg_name, wt_quo, sort) {
  agg_call <- build_count_agg_call(wt_quo, current_schema(grouped))
  # A CPU fallback of the summarise()/mutate() below is the verb's, for `wt` (or for
  # column names, a route with no expression to name).
  has_wt <- !rlang::quo_is_null(wt_quo)
  if (has_wt || !is.null(.subset2(x, "col_attrs"))) {
    prev_as <- fallback_notice_as(verb, if (has_wt) notice_expr_text(wt_quo) else NA_character_)
    on.exit(fallback_notice_restore(prev_as), add = TRUE)
  }

  # (spliced by the verb's own capture, as dplyr's tally() does: `wt` is not walked
  # again in this frame, see the splice rule after pronoun_call_name(), R/ir.R)
  result <- if (identical(verb, "add_count")) {
    dplyr::mutate(grouped, !!agg_name := !!agg_call)
  } else {
    # no regroup message whatever the caller's option, as in dplyr's tally()
    old_opt <- options(dplyr.summarise.inform = FALSE)
    on.exit(options(old_opt), add = TRUE)
    dplyr::summarise(grouped, !!agg_name := !!agg_call)
  }
  if (isTRUE(sort)) {
    result <- dplyr::arrange(result, dplyr::desc(!!rlang::sym(agg_name)))
  }
  result
}

# `result` with the grouping, attributes and class of the verb's input `x`, which
# the transient grouping dropped, as dplyr_reconstruct(result, x) gives them back.
count_reconstruct <- function(result, x) {
  groups <- set_intersect(x$groups, result$schema$names)
  carry_frame_meta(new_tbl_gpu(
    ptr = result$ptr,
    schema = result$schema,
    lazy_ops = result$lazy_ops,
    groups = groups,
    group_drop = if (length(groups) > 0L) x$group_drop %||% TRUE else TRUE,
    exec_mode = result$exec_mode,
    col_attrs = result[["col_attrs"]]
  ), x)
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

  # A grouping expression whose call head resolves to a function of the user's
  # rather than the native op is dplyr's to run (`wt` is screened by the
  # summarise() that sums it).
  shadowed <- shadow_screen_text(dots)
  # (the reasons the grouping parses record for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  resolved <- if (is.null(shadowed)) resolve_grouping_dots(x, dots)
  if (is.null(resolved)) {
    return(gpu_fallback("count", x, function(tbl) {
      dplyr::count(tbl, !!!dots, wt = !!wt_quo, sort = sort, name = name, .drop = .drop)
    }, reason = shadowed %||% fallback_failed_reason(
      dots, "a grouping expression has a form the GPU engine does not support."
    )))
  }

  # like count.data.frame(), `.drop` only applies when `...` regroups
  grouped <- if (length(resolved$names) > 0) {
    dplyr::group_by(resolved$data, !!!rlang::syms(resolved$names), .add = TRUE, .drop = .drop)
  } else {
    resolved$data
  }

  # dplyr's count.data.frame() hands over to tally(), whose check_n_name()
  # raises the error: "Error in `tally()`"
  agg_name <- resolve_agg_name(name, grouped$groups, call = quote(tally()))
  count_reconstruct(count_aggregate("count", x, grouped, agg_name, wt_quo, sort), x)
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
  agg_name <- resolve_agg_name(name, x$groups)
  count_aggregate("tally", x, x, agg_name, wt_quo, sort)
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

  # (as count())
  shadowed <- shadow_screen_text(dots)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  cpu <- function(reason, expr = NA_character_) {
    gpu_fallback("add_count", x, function(tbl) {
      dplyr::add_count(tbl, !!!dots, wt = !!wt_quo, sort = sort, name = name)
    }, reason = reason, expr = expr)
  }
  # `wt` too is parsed, and given up for a min()/max(na.rm = TRUE) (the mutate()
  # below would name itself): screened with the keys, and judged before the keys are
  # computed, on the columns they make, so nothing runs that dplyr reruns.
  if (is.null(shadowed) && minmax_dots_mention(list(wt_quo)) && expr_has_minmax_na_rm(wt_quo)) {
    # (narm_screen()'s two steps, split to word each: dplyr evaluates the keys once,
    # on ungroup(x), and `wt` once per group of the table, or of the keys)
    impure <- impure_const_call_text(as.list(dots), current_schema(x), grouped = FALSE) %||%
      impure_const_call_text(list(wt_quo), current_schema(x),
                             grouped = length(x$groups) > 0L || length(dots) > 0L)
    if (!is.null(impure)) {
      return(cpu(impure))
    }
    fallback_mark_screened()
    keys <- dots[!vapply(dots, rlang::quo_is_null, logical(1))]
    narm_dot <- narm_minmax_dot(c(as.list(name_dots_silently(keys)), list(wt_quo)), current_schema(x))
    if (narm_dot > 0L) {
      return(cpu(narm_key_reason,
                 notice_expr_text(if (narm_dot > length(keys)) wt_quo else keys[[narm_dot]])))
    }
  }
  resolved <- if (is.null(shadowed)) resolve_grouping_dots(x, dots, notice_verb = "add_count")
  if (is.null(resolved)) {
    return(cpu(shadowed %||% fallback_failed_reason(
      dots, "a grouping expression has a form the GPU engine does not support."
    )))
  }

  grouped <- if (length(resolved$names) > 0) {
    dplyr::group_by(resolved$data, !!!rlang::syms(resolved$names), .add = TRUE)
  } else {
    resolved$data
  }

  # (dplyr's add_count() hands over to add_tally(), as count() does to tally())
  agg_name <- resolve_agg_name(name, current_schema(grouped)$names, call = quote(add_tally()))
  count_reconstruct(count_aggregate("add_count", x, grouped, agg_name, wt_quo, sort), x)
}
