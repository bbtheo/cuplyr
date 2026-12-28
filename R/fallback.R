# CPU fallback: a verb without a GPU form collects the table, runs dplyr itself and
# uploads the result

# Run a dplyr verb on the CPU and re-upload the result. `expr_fn` gets the
# collected table, grouped or rowwise as dplyr would have it, and calls the real
# verb. The result is returned as it is when it is no data frame or holds list
# columns, which have no GPU form.
#
# reason    Why the call runs on the CPU, for the notice (cuplyr_fallback_notify()).
#           One made by fallback_failed_reason() or shadow_screen_text() carries
#           the offending expression as its "expr" attribute.
# expr      The offending expression as text; NA when the whole call goes.
# also      A second `tbl_gpu` the fallback collects too (or a list of them),
#           counted in the notice's size. It must have no pending operations.
# computed  `.data` with its pending operations already run (fallback_same_side());
#           `.data` still gives the result's history.
# as_is     Return `expr_fn`'s value unchanged, even a data frame.
gpu_fallback <- function(verb_name, .data, expr_fn, ..., as_is = FALSE, reason = NULL,
                         expr = NA_character_, also = NULL, computed = NULL) {
  if (!is_tbl_gpu(.data)) {
    stop("gpu_fallback() requires a tbl_gpu object.", call. = FALSE)
  }

  # A native rowwise attempt (rowwise_attempt()) abandons itself instead of
  # running dplyr on part of the call
  if (rowwise_state$depth > 0L) {
    # (the attempt's error is reported by the rerun's notice: say what is missing)
    rowwise_bail(if (is.null(reason)) "a CPU fallback was requested" else as.character(reason))
  }

  was_lazy <- identical(.data$exec_mode, "lazy")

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
  size <- fallback_size_of(c(list(materialized), if (is_tbl_gpu(also)) list(also) else unname(also)))
  note <- cuplyr_fallback_notify(verb_name, expr, reason,
                                 rows = size$rows, cols = size$cols, bytes = size$bytes)

  # dplyr sees the frame it would have, with the input's attributes and class, so
  # its own result carries them. A rowwise table is never grouped by its vars.
  tbl <- if (is_rowwise_gpu(materialized)) {
    collect(materialized)
  } else {
    restore_frame_meta(collect_frame(materialized), materialized)
  }

  if (length(materialized$groups) > 0 && !is_rowwise_gpu(materialized)) {
    drop <- isTRUE(materialized$group_drop %||% TRUE)
    keys <- fixed_keys_of(materialized)
    tbl <- if (is.null(keys)) {
      dplyr::group_by(tbl, !!!rlang::syms(materialized$groups), .drop = drop)
    } else {
      # (dplyr's group data keeps the key columns' attributes)
      if (!is.null(.subset2(materialized, "col_attrs"))) {
        keys <- group_keys_col_attrs(keys, materialized, fixed = TRUE)
      }
      with_fixed_groups(tbl, keys, drop)
    }
  }

  # (dplyr's conditions name the user's call, not the one made here)
  result <- fallback_error_call(expr_fn, environment())(tbl)

  if (as_is || !is.data.frame(result) || has_list_column(result)) {
    return(result)
  }

  # A column with no GPU type (a difftime from `Date - Date`) can't go back up:
  # name the verb that made it (a verb built on another reports as itself)
  check_result_column_classes(result, fallback_reasons$as$verb %||% verb_name)

  if (inherits(result, "rowwise_df")) {
    new_tbl <- tbl_gpu(result, lazy = FALSE)
    return(if (was_lazy) fallback_record_origin(as_lazy(new_tbl), .data, note) else new_tbl)
  }

  # The verb may change the grouping: read it back from the result
  new_groups <- dplyr::group_vars(result)

  new_tbl <- tbl_gpu(dplyr::ungroup(result), lazy = FALSE)
  if (length(new_groups) > 0) {
    # The attributes ungroup() of a grouped result dropped (the class rides on the
    # upload)
    new_tbl <- with_frame_attrs(strip_frame_attrs(new_tbl), frame_attrs(result))
    new_tbl <- dplyr::group_by(new_tbl, !!!rlang::syms(new_groups),
                               .drop = dplyr::group_by_drop_default(result))
    new_tbl$fixed_keys <- result_fixed_keys(result, new_groups)
  }

  if (was_lazy) {
    new_tbl <- fallback_record_origin(as_lazy(new_tbl), .data, note)
  }

  new_tbl
}

# Stop with a classed error when the CPU `result` of `verb_name` has a column with
# no GPU type (the class rule of tbl_gpu()'s upload check).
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

# The lazy `result` of a CPU step carries what the step was, why it ran there and
# the plan it computed, as plain text (plan_origin()), for explain(). The next
# verb hands it to its source node (input_node()).
fallback_record_origin <- function(result, .data, note) {
  set_tbl_gpu_field(result, "origin", plan_origin(.data, note, result))
}

# The group keys of the grouped_df `result` when dplyr kept empty groups a plain
# regroup of its data would not have (dplyr_col_modify.grouped_df() does, after
# filter()/slice() with `.preserve = TRUE`), else NULL. Comparing with a regroup
# keeps `.drop = FALSE` factor expansion from being mistaken for fixed keys.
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

# Does `df` hold a list column (nest_by()'s nested tibbles, say)?
has_list_column <- function(df) {
  any(vapply(df, is.list, logical(1)))
}

# -----------------------------------------------------------------------------
# Why a dot goes to the CPU: the reason is recorded by the decision that sends the
# dot there, never worked out afterwards.
#
# A verb call opens a collector (fallback_reasons_open(), closed by on.exit).
# - The parser records a cause where it gives up on a dot (fallback_cause()).
#   ir_parse_quo() starts every dot with no cause and drops the cause of a parse
#   that succeeded.
# - The code that decides a dot goes to the CPU claims the failure for it
#   (fallback_dot_failed()): the dot's index in the dots the verb reports, and
#   the pending cause or its own reason.
# - The fallback reads that claim (fallback_failed_reason()).
# A pending cause belongs to one dot: every per-dot loop starts with
# fallback_dot_begin(), and a parse made only to test something runs inside
# fallback_probe().
# The collector holds strings, integers and flags only, no quosure or environment.
# -----------------------------------------------------------------------------

fallback_reasons <- new.env(parent = emptyenv())
fallback_reasons$cur <- NULL
fallback_reasons$as <- NULL

# Open a fresh collector for a verb call. Returns the one it replaces, for the
# caller's on.exit(fallback_reasons_close(prev)).
fallback_reasons_open <- function() {
  prev <- fallback_reasons$cur
  fallback_reasons$cur <- new.env(parent = emptyenv())
  prev
}

fallback_reasons_close <- function(prev) {
  fallback_reasons$cur <- prev
  invisible(NULL)
}

# The verb call has screened its dots with impure_const_call_text(): every
# column-free call in them is pure (ir_fold_eval() reads the mark). It lives on the
# call's collector, so a verb nested inside a dot has none.
fallback_mark_screened <- function() {
  col <- fallback_reasons$cur
  if (!is.null(col)) {
    col$screened <- TRUE
  }
  invisible(NULL)
}

fallback_is_screened <- function() {
  col <- fallback_reasons$cur
  !is.null(col) && isTRUE(col$screened)
}

# Record `reason` as the cause the parse in progress gives up for. The first one
# wins: the innermost failing call.
fallback_cause <- function(reason) {
  col <- fallback_reasons$cur
  if (!is.null(col) && is.null(col$cause)) {
    col$cause <- reason
  }
  invisible(NULL)
}

# A judge starts a dot: drop a cause pending from an earlier dot or a probe
fallback_dot_begin <- function() {
  col <- fallback_reasons$cur
  if (!is.null(col)) {
    col$cause <- NULL
  }
  invisible(NULL)
}

# Evaluate `expr`, a parse made only to test something, leaving the pending cause
# as it was
fallback_probe <- function(expr) {
  col <- fallback_reasons$cur
  if (is.null(col)) {
    return(expr)
  }
  saved <- col$cause
  on.exit(col$cause <- saved, add = TRUE)
  expr
}

# A verb built on another (count()'s `wt` is summed by a summarise()) reports a
# fallback of the inner verb as its own: `verb`, and `expr` (the user's argument
# text). Returns the setting it replaces, for fallback_notice_restore().
fallback_notice_as <- function(verb, expr) {
  prev <- fallback_reasons$as
  fallback_reasons$as <- list(verb = verb, expr = expr)
  prev
}

fallback_notice_restore <- function(prev) {
  fallback_reasons$as <- prev
  invisible(NULL)
}

# The pending cause, removed from the collector
fallback_cause_take <- function() {
  col <- fallback_reasons$cur
  if (is.null(col)) {
    return(NULL)
  }
  cause <- col$cause
  col$cause <- NULL
  cause
}

# The verb judged its dot `dot` to go to the CPU, for `reason` (NULL when nothing
# is known). `dot`: its index in the list the verb reports (NA: the dots as a
# whole), or the dot itself (a quosure, kept as text). The last claim is read.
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

# The claim of the call (`list(dot, reason)`), or NULL
fallback_failed <- function() {
  col <- fallback_reasons$cur
  if (is.null(col)) NULL else col$failed
}

# Re-index the claim through `origin`: the user's dot each judged dot comes from
# (the "provenance" of expand_across_dots())
fallback_failed_remap <- function(origin) {
  col <- fallback_reasons$cur
  rec <- if (!is.null(col)) col$failed
  if (!is.null(rec) && is.numeric(rec$dot) && !is.na(rec$dot) && rec$dot <= length(origin)) {
    col$failed$dot <- origin[[rec$dot]]
  }
  invisible(NULL)
}

# The reason claimed for the failing dot of `dots` (the user's), with the dot's text
# as the "expr" attribute; `default` when the call claimed no dot or no cause. Call
# it right after the judge of the dots said one fails.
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
# expression-engine op of their own
fallback_syntax_heads <- c(
  "desc", "$", "[[", "(", "~", "function", "c", "c_across",
  "across", "if_any", "if_all", "pick", "where", "everything", "all_of",
  "any_of", "contains", "matches", "num_range", "last_col",
  "cur_group_id", "cur_group", "cur_group_rows", "cur_column", "n", "range"
)

# Does cuplyr run `name()` on the GPU somewhere: an expression-engine op (not one
# only its own rewrites build), a head the parser treats before the registry, a
# summarise() reducer, or syntax?
fallback_has_gpu_handler <- function(name) {
  op <- ir_op_alias(name)
  (!is.null(ir_call_registry[[op]]) && match(op, ir_internal_ops, 0L) == 0L) ||
    match(name, c(ir_pre_registry_fns, agg_functions, fallback_syntax_heads), 0L) > 0L
}

# "`f()` has no GPU implementation." is said only of a function cuplyr has no GPU
# handler for anywhere. For one it has, the dot fell back for its shape: `shape`,
# else a text true of any such head.
fallback_no_gpu_text <- function(name, shape = NULL) {
  if (!fallback_has_gpu_handler(name)) {
    return(sprintf("`%s()` has no GPU implementation.", name))
  }
  shape %||% sprintf("`%s()` runs on the GPU, but not in this form here; dplyr evaluates it.", name)
}

# The reason the parser records for a type signal it turns into "unsupported"
fallback_type_text <- function(cnd) {
  paste0("unsupported type: ", sub("\\.$", "", trimws(conditionMessage(cnd))), ".")
}

# The other side `y` of a two-table fallback, computed if it holds pending ops, so
# the notice can size it before it is collected
fallback_materialize <- function(y) {
  if (has_pending_ops(y)) compute(y) else y
}

# gpu_fallback()'s `computed` when `x` is the same table as the other side
# (`y_plan`, computed as `y`): y's computed table with x's own metadata, so a
# table joined with itself runs once. Else NULL.
fallback_same_side <- function(x, y_plan, y) {
  if (same_pending_plan(x, y_plan)) {
    computed_tbl(x, .subset2(y, "ptr"), .subset2(y, "schema"))
  }
}

# The other side of a two-table verb as a data frame
collect_other_side <- function(y) {
  if (is_tbl_gpu(y)) {
    return(restore_frame_meta(collect_frame(y), y))
  }
  y
}

# -----------------------------------------------------------------------------
# Verbs that always run on the CPU
# -----------------------------------------------------------------------------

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
#' Every fallback sends a notice, so
#' `options(cuplyr.fallback = "warn")` (or `"error"`) can be used to surface
#' (or forbid) accidental fallbacks in code that's expected to stay fully
#' GPU-native. The notice names the verb, the expression, the reason and the
#' size collected; see [cuplyr-fallback].
#'
#' @param .data,x,y,tbl,.tbl A `tbl_gpu` object (or, for `y`/two-table verbs,
#'   optionally a plain `data.frame`).
#' @param ... Passed through to the corresponding dplyr verb.
#' @param by,copy,keep,name,na_matches,unmatched,.f,.keep,.key As in the dplyr
#'   verb of the same name.
#' @return What the dplyr verb returns for the same input. A result that is a
#'   plain table goes back to the GPU as a `tbl_gpu`. A result with list columns
#'   (`nest_join()`, `nest_by()`, `group_nest()`) or one that is not a table
#'   comes back as a plain R object.
#' @examplesIf has_gpu()
#' library(dplyr)
#' x <- tbl_gpu(data.frame(g = c("a", "a", "b"), v = 1:3))
#' y <- data.frame(g = c("a", "b"), w = c(10, 20))
#'
#' # runs in dplyr on the CPU; the nested column has no GPU form
#' x |> nest_join(y, by = "g", copy = TRUE)
#' @name fallback-verbs
NULL

#' @rdname fallback-verbs
#' @export
#' @importFrom dplyr do
do.tbl_gpu <- function(.data, ...) {
  dots <- rlang::enquos(...)
  gpu_fallback("do", .data, function(tbl) {
    dplyr::do(tbl, !!!dots)
  }, reason = "do() runs arbitrary R code on each group's data frame.")
}

#' @rdname fallback-verbs
#' @export
#' @importFrom dplyr nest_join
nest_join.tbl_gpu <- function(x, y, by = NULL, copy = FALSE, keep = NULL,
                               name = NULL, ...,
                               na_matches = c("na", "never"), unmatched = "drop") {
  rlang::check_dots_empty0(...)
  # dplyr names the list column after the `y` expression
  name <- name %||% rlang::as_label(rlang::enexpr(y))
  user_env <- rlang::caller_env()
  # (dplyr's own error would name its internal call, `dplyr::nest_join(tbl, ...)`)
  check_join_cols_unique(by, x, keep = keep, call = rlang::current_env(), y = y)
  # A host `y` needs `copy = TRUE`, as in every GPU join. Only the check is wanted:
  # the pieces keep y's own class, so a host `y` is not uploaded.
  if (!is_tbl_gpu(y) && !isTRUE(copy)) {
    dplyr::auto_copy(x, y, copy = copy)
  }
  # dplyr nests pieces of y's own class: a grouped or rowwise y is collected with
  # its grouping
  y_plan <- y
  y <- fallback_materialize(y)
  y_tbl <- if (is_tbl_gpu(y)) collect(y) else collect_other_side(y)
  # `by = character()`: dplyr's own deprecation warning would blame cuplyr, so
  # warn here with the user's frame and mute dplyr's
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
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' df <- data.frame(g = c("a", "a", "b", "b", "c"), x = c(5, 3, 8, 1, 6), y = 1:5)
#' # a list with one GPU table per group
#' tbl_gpu(df) |> group_by(g) |> group_split()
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
      # (the call dplyr's warn_ignores_dots() makes, so the text matches)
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
  # (no reordering when everything is one group)
  idx0 <- if (length(data$groups) == 0L) integer() else as.integer(unlist(rows, use.names = FALSE)) - 1L
  ptrs <- wrap_gpu_call("group_split", gpu_split_rows(out$ptr, idx0, as.integer(sizes)))

  # vctrs::unspecified() columns: the select() above and group_by()'s computed-key
  # mutate drop the marker, so take it from before them, unless a computed key
  # overwrote the column.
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
  # Every chunk is the ptype with its own pointer: wrap() once per call, not once
  # per group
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
