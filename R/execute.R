# One node, two schedules: every verb builds an AST node over `input_node(.data)` and
# hands it to push_op(), the only place that branches on `exec_mode`. A lazy table
# stores the node in `$lazy_ops`; an eager one lowers and runs it at once
# (lower_and_execute()). Lowering (R/lower.R) and schema inference (R/ast.R) are shared.

# The output schema of a whole plan (or NULL) with the metadata node_schema() drops
# above a source: factor levels and time zones, reapplied node by node from the source
# up, as push_op() does for one node.
infer_schema_full <- function(node) {
  if (is.null(node)) {
    return(list(names = character(0), types = character(0)))
  }
  if (identical(node$type, "source")) {
    return(node$schema)
  }
  if (identical(node$type, "join")) {
    return(node_schema(node))  # (carries its own metadata)
  }

  input_schema <- infer_schema_full(node$input)
  propagate_schema_meta(node, input_schema, infer_schema_from(node, input_schema))
}

# The schema a new op is built against: the stored `$schema`, O(1) whatever the plan's
# depth. For a lazy table with pending ops it equals infer_schema_full(lazy_ops): every
# writer of `lazy_ops` stores the schema it implies. `options(cuplyr.check_schema_cache
# = TRUE)` or CUPLYR_CHECK_SCHEMA_CACHE=1 checks that on every call (for test runs;
# aborts with `cuplyr_error_internal`).
current_schema <- function(.data) {
  schema <- .subset2(.data, "schema")
  # (called a few times per node: has_pending_ops() and check_schema_cache_on() are
  # inline, the cheap tests first)
  if (identical(.subset2(.data, "exec_mode"), "lazy") &&
      inherits(.subset2(.data, "lazy_ops"), "ast_node") && inherits(.data, "tbl_gpu")) {
    on <- getOption("cuplyr.check_schema_cache")
    if (is.null(on)) {
      on <- .schema_memo$check_env
      if (is.null(on)) on <- check_schema_cache_on()
    } else {
      on <- isTRUE(on)
    }
  } else {
    on <- FALSE
  }
  if (on) {
    expected <- infer_schema_full(.subset2(.data, "lazy_ops"))
    if (!identical(schema, expected)) {
      rlang::abort(c(
        "Internal error: a lazy table's stored schema differs from its pending plan's.",
        i = paste0("stored: ", paste0(schema$names, collapse = ", "), " (",
                   paste0(unname(schema$types), collapse = ", "), ")"),
        i = paste0("plan:   ", paste0(expected$names, collapse = ", "), " (",
                   paste0(unname(expected$types), collapse = ", "), ")"),
        i = paste0("difference: ", paste(
          if (isTRUE(d <- all.equal(schema, expected))) {
            "none up to representation (storage type, NULL slots; see waldo::compare())"
          } else {
            d
          }, collapse = "; "))
      ), class = "cuplyr_error_internal")
    }
  }
  schema
}

# The debug switch of current_schema(): the option, else the environment variable, read
# once per session. Off unless asked for.
check_schema_cache_on <- function() {
  opt <- getOption("cuplyr.check_schema_cache")
  if (!is.null(opt)) {
    return(isTRUE(opt))
  }
  on <- .schema_memo$check_env
  if (is.null(on)) {
    on <- Sys.getenv("CUPLYR_CHECK_SCHEMA_CACHE") %in% cuplyr_check_env_on
    .schema_memo$check_env <- on
  }
  on
}

# dplyr's verbs that read columns refuse a data frame with duplicated names (select(),
# relocate() and rename() are what repair them). Verbs call this first so dplyr's message
# comes before any other check; push_op() enforces the rule on every node
# (node_is_position_safe()).
check_unique_input_names <- function(.data, call = rlang::caller_env()) {
  nms <- current_schema(.data)$names
  # in the order of dplyr's DataMask: a repeated NA or "" gets the missing/empty message
  if (anyNA(nms)) {
    rlang::abort("Can't transform a data frame with missing names.", call = call)
  }
  if (any(nms == "")) {
    rlang::abort("Can't transform a data frame with `NA` or `\"\"` names.", call = call)
  }
  if (anyDuplicated.default(nms) > 0L) {
    abort_duplicate_names(call)
  }
  invisible(.data)
}

abort_duplicate_names <- function(call = rlang::caller_env()) {
  rlang::abort("Can't transform a data frame with duplicate names.", call = call)
}

# A table may carry duplicated column names only while it is ungrouped: group columns
# (and the fixed keys of `slice(.preserve = TRUE)`) are identified by name. Every writer
# that could put duplicated names on a grouped table calls this first.
check_dup_names_ungrouped <- function(names, groups, call = rlang::caller_env()) {
  if (length(groups) > 0L && anyDuplicated.default(names) > 0L) {
    rlang::abort(c(
      "Can't give a grouped tbl_gpu duplicated column names.",
      i = "`ungroup()` first, or pick unique names."
    ), class = "cuplyr_error_duplicate_names", call = call)
  }
  invisible()
}

# dplyr's join_cols() check: every join refuses duplicated names on either side.
check_unique_join_inputs <- function(x, y, call = rlang::caller_env()) {
  for (side in c("x", "y")) {
    nms <- current_schema(if (side == "x") x else y)$names
    dup <- anyDuplicated(nms)
    if (dup > 0L) {
      rlang::abort(c(
        sprintf("Input columns in `%s` must be unique.", side),
        x = sprintf("Problem with `%s`.", nms[[dup]])
      ), call = call)
    }
  }
  invisible()
}

# Can `node` run on a table with duplicated column names? Only a node that addresses
# columns by position or touches rows alone: one that finds a column by name would
# silently take the first of the same-named ones. push_op() refuses every other node, so
# a new node type fails closed.
node_is_position_safe <- function(node) {
  switch(node$type,
    select = ,
    rename = !is.null(node$positions),
    distinct = !is.null(node$key_positions),
    slice = is.null(node$order_col),
    barrier = TRUE,
    FALSE
  )
}

# The node a new op goes on top of: the pending plan, or a fresh source. The source of a
# lazy table has no pointer (compute() hands `.data$ptr` to the lowering as the fallback)
# but carries the CPU step that made the table, for explain().
input_node <- function(.data) {
  if (identical(.subset2(.data, "exec_mode"), "lazy")) {
    if (has_pending_ops(.data)) {
      return(.subset2(.data, "lazy_ops"))
    }
    if (!is.null(.subset2(.data, "origin"))) {
      return(ast_source(.subset2(.data, "schema"), origin = table_origin(.data)))
    }
    return(ast_source(.subset2(.data, "schema")))
  }

  ast_source(.subset2(.data, "schema"), source_ptr = .subset2(.data, "ptr"))
}

# The levels of each column, by position: a list as long as `schema$names`, NULL for a
# column that is no factor. `schema$factor_levels` is a list named by column. Under
# duplicated names a name identifies no column, so an entry belongs to the n-th
# DICTIONARY32 column of its name; only a list levels_from_positions() laid out in column
# order (and tagged `by_position`) can be read that way, and an untagged one is an error,
# not a guess.
levels_by_position <- function(schema) {
  nms <- schema$names
  fl <- schema$factor_levels
  if (is.null(fl)) {
    return(vector("list", length(nms)))
  }
  # A blank name can't be looked up by name either: such a table goes by position when
  # its levels are tracked that way, else its blank-named factors have no levels.
  by_pos <- isTRUE(attr(fl, "by_position"))
  if (!anyDuplicated(nms) && !(by_pos && any(nms == ""))) {
    return(unname(fl[nms]))
  }
  dict <- which(unname(schema$types) == "DICTIONARY32")
  if (!by_pos || length(fl) != length(dict)) {
    rlang::abort(c(
      "Internal error: factor levels of duplicated column names are not tracked by position.",
      i = "Please report this to the cuplyr maintainers."
    ), class = "cuplyr_error_internal")
  }
  out <- vector("list", length(nms))
  fl_names <- names(fl)
  # (counted by position: `seen[[nm]]` would find no blank name)
  dict_names <- nms[dict]
  for (j in seq_along(dict)) {
    i <- dict[[j]]
    nm <- dict_names[[j]]
    k <- sum(dict_names[seq_len(j)] == nm)
    hit <- which(fl_names == nm)[k]
    if (is.na(hit)) {
      rlang::abort(c(
        "Internal error: factor levels of duplicated column names are not tracked by position.",
        i = "Please report this to the cuplyr maintainers."
      ), class = "cuplyr_error_internal")
    }
    out[i] <- list(fl[[hit]])
  }
  out
}

# The inverse of levels_by_position(): `schema$factor_levels` from per-position level
# vectors (`by_pos`), in column order, tagged when the names repeat. NULL when no column
# is a factor.
levels_from_positions <- function(names, by_pos) {
  keep <- !vapply(by_pos, is.null, logical(1))
  if (!any(keep)) {
    return(NULL)
  }
  out <- stats::setNames(by_pos[keep], names[keep])
  if (names_need_position(names)) {
    attr(out, "by_position") <- TRUE
  }
  out
}

# The factor levels of `node`'s output (NULL: none): the input schema's, for the columns
# that survive, under their new names.
propagate_factor_levels <- function(node, input_schema, surviving_names) {
  factor_levels <- input_schema$factor_levels
  if (is.null(factor_levels) || length(factor_levels) == 0) {
    return(NULL)
  }

  # By position under duplicated or blank names. A select always: `select(x = y)` drops
  # the old `x`, and a by-name filter would hand the new `x` the dropped factor's levels.
  if (identical(node$type, "select") ||
      (node$type %in% c("rename", "distinct", "slice", "barrier") &&
       (names_need_position(input_schema$names) || names_need_position(surviving_names)))) {
    by_pos <- levels_by_position(input_schema)
    idx <- switch(node$type,
      select = node$positions %||% match(node$columns, input_schema$names),
      distinct = if (!isTRUE(node$keep_all)) {
        node$key_positions %||% match(node$key_cols, input_schema$names)
      },
      NULL
    )
    if (!is.null(idx)) by_pos <- by_pos[idx]
    return(levels_from_positions(surviving_names, by_pos))
  }

  if (identical(node$type, "rename")) {
    nm <- names(factor_levels)
    idx <- match(nm, node$old_names)
    renamed <- !is.na(idx)
    nm[renamed] <- node$new_names[idx[renamed]]
    names(factor_levels) <- nm
  }

  if (identical(node$type, "summarise")) {
    # An aggregate keeps a factor's levels only when it is that column carried through
    # first()/last()/nth(); one named like a factor (a key it replaced) is a plain column.
    for (agg in node$aggregations) {
      carries <- agg$fn %in% c("first", "last", "nth") &&
        identical(agg$input_col, agg$output_col)
      if (!carries) {
        factor_levels[[agg$output_col]] <- NULL
      }
    }
  }

  # A bare copy of a factor (`mutate(h = f)`) carries its levels to the output name; any
  # other expression stops a replaced column being a factor (mutate_output_levels()).
  if (identical(node$type, "mutate")) {
    for (expr in node$expressions) {
      factor_levels[[expr$output_col]] <- mutate_output_levels(factor_levels, expr)
    }
  }

  factor_levels <- factor_levels[names(factor_levels) %in% surviving_names]

  if (length(factor_levels) == 0) {
    return(NULL)
  }

  factor_levels
}

# TRUE when levels can only be followed by position: a duplicated or blank name
names_need_position <- function(nms) {
  anyDuplicated(nms) > 0L || any(nms == "")
}

# The group columns of `node`'s output: those of the input that are still in `schema`, the
# output schema (a renamed one under its new name). summarise() says itself which it keeps
# (resolve_summarise_groups()).
propagate_groups <- function(node, groups, schema) {
  abort_positional_rename_with_groups(node, groups)
  type <- .subset2(node, "type")
  if (identical(type, "summarise")) {
    return(set_intersect(node$result_groups, schema$names))
  }
  # always ungrouped
  if (identical(type, "reframe")) {
    return(character())
  }

  # (an ungrouped table: what set_intersect() gives for no groups)
  if (length(groups) == 0L && is.character(groups) && is.character(schema$names)) {
    return(character())
  }

  if (identical(type, "rename")) {
    idx <- match(groups, node$old_names)
    renamed <- !is.na(idx)
    groups[renamed] <- node$new_names[idx[renamed]]
  }

  set_intersect(groups, schema$names)
}

# A positional rename (duplicated names) can't map group columns by name. Grouped tables
# never have duplicated names, so this is unreachable.
abort_positional_rename_with_groups <- function(node, groups) {
  if (length(groups) > 0L && identical(.subset2(node, "type"), "rename") &&
      !is.null(node$positions)) {
    rlang::abort("Internal error: positional rename on a grouped tbl_gpu.",
                 class = "cuplyr_error_internal")
  }
  invisible()
}

# Refuse a verb on a zero-column table that has rows: cudf sees 0 rows in it (the count
# lives in `x$nrow`), so the result would silently have the wrong row count. `verb` is the
# node type, for the message. summarise() and the slice() family handle such an input
# before they push.
check_zero_column_input <- function(.data, input_schema, verb) {
  if (length(input_schema$names) == 0) {
    n <- .subset2(.data, "nrow")
    if (is.null(n)) {
      stop("`", verb, "()` is not supported on a tbl_gpu with no columns ",
           "and an unknown number of rows.", call. = FALSE)
    }
    if (n > 0) {
      stop("`", verb, "()` is not supported on a tbl_gpu with no columns but ",
           n, " rows.", call. = FALSE)
    }
  }
  invisible(NULL)
}

# The result of a verb that ends with no columns: an ungrouped (or varless rowwise)
# zero-column table of `n` rows in the input's mode. `n` defaults to the input's row count;
# getting it runs the pending plan. `verb` is for the plan-break notice.
zero_column_result <- function(.data, verb, n = NULL) {
  if (is.null(n)) {
    n <- zero_column_nrow(.data, verb)
  }
  out <- carry_frame_meta(
    tbl_gpu(tibble::tibble(.rows = n), lazy = identical(.subset2(.data, "exec_mode"), "lazy")),
    .data
  )
  if (is_rowwise_gpu(.data)) rowwise_mark(out, character()) else out
}

# Row count of `.data`, running its pending steps to get it
zero_column_nrow <- function(.data, verb) {
  .data <- zero_column_compute(.data, verb)
  n <- base_dim(.data)[1]
  if (is.na(n)) {
    stop("`", verb, "()` is not supported on a tbl_gpu with no columns ",
         "and an unknown number of rows.", call. = FALSE)
  }
  n
}

zero_column_compute <- function(.data, verb) {
  if (!has_pending_ops(.data)) {
    return(.data)
  }
  cuplyr_plan_break_notify(
    verb, "a result with no columns keeps only its row count, so the pending steps run first",
    data = .data
  )
  compute(.data)
}

# The output schema of `node`, a verb's node over `input_node(.data)`, from the schema of
# that input alone. A verb may push a short chain of fresh nodes: the walk goes down those
# only, to `base` (the pending plan, by reference, or NULL) or a source, so it costs the
# chain's length, never the plan's depth.
infer_push_schema <- function(node, input_schema, base) {
  input <- .subset2(node, "input")
  if (!is.null(input) && !(!is.null(base) && is_reference(input, base))) {
    if (identical(.subset2(input, "type"), "source")) {
      # (a source other than input_node()'s: a node built over another table's plan)
      if (!identical(.subset2(.subset2(input, "schema"), "names"), input_schema$names)) {
        return(node_schema(node))
      }
    } else {
      input_schema <- infer_push_schema(input, input_schema, base)
    }
  }
  infer_schema_from(node, input_schema)
}

# Apply `node` (over `input_node(.data)`) to a table: a lazy one stores it, an eager one
# runs it. Schema, groups and metadata are derived the same way in both modes, from the
# input's schema alone.
# @param input_schema `current_schema(.data)`, when the caller already has it
# @param carry FALSE leaves the frame metadata (attributes, bare class) off the result:
#   for the steps of a push_chain(), which carries it once at the end
push_op <- function(.data, node, input_schema = current_schema(.data), carry = TRUE) {
  type <- .subset2(node, "type")
  check_zero_column_input(.data, input_schema, type)
  if (anyDuplicated.default(input_schema$names) > 0L && !node_is_position_safe(node)) {
    abort_duplicate_names(rlang::caller_env())
  }

  base <- if (has_pending_ops(.data)) .subset2(.data, "lazy_ops")
  new_schema <- propagate_schema_meta(node, input_schema, infer_push_schema(node, input_schema, base))

  new_groups <- propagate_groups(node, .subset2(.data, "groups"), new_schema)
  check_dup_names_ungrouped(new_schema$names, new_groups)
  # `.drop` belongs to the grouping: back to the default once the table is ungrouped
  new_group_drop <- if (length(new_groups) > 0L) .subset2(.data, "group_drop") %||% TRUE else TRUE
  new_keys <- carry_fixed_keys(node, .data, new_groups)
  new_col_attrs <- if (!is.null(.subset2(.data, "col_attrs")) || identical(type, "summarise") ||
                       (identical(type, "mutate") && isTRUE(attr(.subset2(node, "expressions"), "const_names")))) {
    carry_col_attrs(node, .subset2(.data, "col_attrs"), input_schema$names, new_schema$names)
  }
  if (!is.null(new_col_attrs) && identical(type, "summarise") && isFALSE(.subset2(.data, "group_drop"))) {
    new_col_attrs <- col_attrs_rebuilt_keys(new_col_attrs, .data,
                                            setdiff(.subset2(node, "groups"), summarise_output_names(node)),
                                            input_schema)
  }
  new_unspec <- .subset2(.data, "unspecified")
  if (!is.null(new_unspec) && !type %in% c("filter", "arrange", "slice", "barrier")) {
    new_unspec <- if (type %in% c("select", "rename", "mutate", "window")) {
      carry_unspecified(node, new_unspec, input_schema$names, new_schema$names)
    }
  }
  # A rowwise table stays rowwise, except through the nodes that rebuild the rows or
  # their grouping (whose verbs never push one for a rowwise input).
  new_rowwise <- is_rowwise_gpu(.data) && !type %in% c("summarise", "reframe", "distinct")

  # summarise() rebuilds the frame, so only the bare data.frame class survives it; every
  # other node is dplyr_reconstruct(out, .data)
  keep_attrs <- !identical(type, "summarise")

  # (fast path: a table with only its names and class as attributes hands over nothing but
  # the bare data.frame class, which new_tbl_gpu() sets itself: one copy less than
  # carry_frame_meta())
  plain_frame <- carry && identical(names(attributes(.data)), c("names", "class"))
  bare_df <- plain_frame && isTRUE(.subset2(.data, "bare_df")) &&
    length(.subset2(.data, "groups")) == 0L && !isTRUE(.subset2(.data, "rowwise"))

  if (identical(.subset2(.data, "exec_mode"), "lazy")) {
    out <- new_tbl_gpu(
      ptr = .subset2(.data, "ptr"),
      schema = new_schema,
      lazy_ops = node,
      groups = new_groups,
      exec_mode = "lazy",
      group_drop = new_group_drop,
      nrow = .subset2(.data, "nrow"),
      fixed_keys = new_keys,
      unspecified = new_unspec,
      bare_df = bare_df,
      rowwise = new_rowwise,
      col_attrs = new_col_attrs
    )
    return(if (carry && !plain_frame) carry_frame_meta(out, .data, attrs = keep_attrs) else out)
  }

  new_ptr <- wrap_gpu_call(type, lower_and_execute(node, .subset2(.data, "ptr")))

  out <- new_tbl_gpu(
    ptr = new_ptr,
    schema = new_schema,
    lazy_ops = NULL,
    groups = new_groups,
    exec_mode = .subset2(.data, "exec_mode"),
    group_drop = new_group_drop,
    nrow = .subset2(.data, "nrow"),
    fixed_keys = new_keys,
    unspecified = new_unspec,
    bare_df = bare_df,
    rowwise = new_rowwise,
    col_attrs = new_col_attrs
  )
  if (plain_frame) out else carry_frame_meta(out, .data, attrs = keep_attrs)
}

# The columns of a node's output that are still vctrs::unspecified(): those the node passes
# through unchanged (col_origin(), R/col-attrs.R), under their new names. A duplicated name
# can't be addressed, so it loses the marker.
carry_unspecified <- function(node, unspecified, old_names, new_names) {
  origin <- col_origin(node, old_names, new_names)
  out <- new_names[old_names[origin] %in% unspecified]
  out <- set_diff(out, new_names[duplicated(new_names)])
  if (length(out) > 0L) out
}

# Run a verb's node chain (a window mutate is window -> mutate -> select) as one eager
# execution, instead of building a full table per node. `build(x)` pushes nodes on `x` with
# `push_op(carry = FALSE)`; it gets a lazy view of `.data`, so the pushes only do schema
# work, and the chain is lowered once, with no optimizer. The frame metadata is carried
# once, from `.data`, at the end.
push_chain <- function(.data, build) {
  if (!identical(.subset2(.data, "exec_mode"), "eager")) {
    return(carry_frame_meta(build(.data), .data))
  }
  view <- set_tbl_gpu_field(.data, "exec_mode", "lazy")
  res <- build(view)
  node <- .subset2(res, "lazy_ops")
  new_ptr <- .subset2(.data, "ptr")
  if (inherits(node, "ast_node")) {
    memo_prev <- .schema_memo$plain
    on.exit(.schema_memo$plain <- memo_prev, add = TRUE)
    schema_memo_open()
    ops <- character()
    n <- node
    while (!is.null(n) && !identical(n$type, "source")) {
      ops <- c(n$type, ops)
      n <- n$input
    }
    new_ptr <- wrap_gpu_call(paste(ops, collapse = "+"), lower_and_execute(node, new_ptr))
  }
  out <- unclass(res)
  out$ptr <- new_ptr
  out["lazy_ops"] <- list(NULL)
  out$exec_mode <- "eager"
  class(out) <- oldClass(res)
  carry_frame_meta(out, .data)
}

# The fixed group keys (`slice(.preserve = TRUE)`, fixed_keys_of()) that survive `node`: one
# that leaves the group columns and the grouping alone (select, rename, mutate, window), or
# an arrange/distinct of a `.drop = FALSE` table, whose group structure dplyr's
# dplyr_row_slice() keeps whole. NULL for anything else, so the keys never end up on a table
# with other groups.
carry_fixed_keys <- function(node, .data, new_groups) {
  abort_positional_rename_with_groups(node, .subset2(.data, "groups"))
  keys <- fixed_keys_of(.data)
  if (is.null(keys)) {
    return(NULL)
  }
  if (node$type %in% c("arrange", "distinct")) {
    if (!isFALSE(.subset2(.data, "group_drop"))) return(NULL)
  } else if (!node$type %in% c("select", "rename", "mutate", "window")) {
    return(NULL)
  }
  old <- .subset2(.data, "groups")
  outputs <- switch(node$type,
    mutate = vapply(node$expressions, function(e) e$output_col, character(1)),
    window = vapply(node$specs, function(s) s$output_col, character(1)),
    character()
  )
  if (any(outputs %in% old)) {
    return(NULL)
  }
  expected <- old
  if (identical(node$type, "rename")) {
    idx <- match(old, node$old_names)
    expected[!is.na(idx)] <- node$new_names[idx[!is.na(idx)]]
  }
  if (!identical(new_groups, expected)) {
    return(NULL)
  }
  names(keys) <- new_groups
  keys
}

# The plan of one side of a join. As a plan has one fallback pointer and a join two inputs,
# a table with nothing pending gives a source that holds its own pointer. A pending plan is
# given as it is, the same object every time, so a table joined with itself is one plan
# that appears twice (R/plan-share.R runs it once).
join_input_node <- function(tbl) {
  if (has_pending_ops(tbl)) {
    tbl$lazy_ops
  } else {
    ast_source(tbl$schema, source_ptr = tbl$ptr, origin = table_origin(tbl))
  }
}

# Does a join's `unmatched`/`relationship` check need the joined rows? ("many-to-many" and
# NULL, the advisory default, raise nothing.)
join_check_reads_data <- function(unmatched, relationship) {
  any(unmatched != "drop") ||
    (!is.null(relationship) &&
       relationship %in% c("one-to-one", "one-to-many", "many-to-one"))
}

# push_op() for a join: it has two inputs, either of which being lazy makes the result lazy.
# Every dplyr join ends with dplyr_reconstruct(out, x), so the result has x's attributes and
# class, those of x's groups that survive (a suffixed-away one doesn't) and x's `.drop`.
# @param join_spec From parse_join_by()/resolve_join_key_types(): `left`, `right`, `op`,
#   `filter` and, when key types differ, `key_casts`
# @param cross_by TRUE for dplyr's deprecated `by = character()` spelling: a join of
#   `join_type` over a constant key (lower_cross_by_join())
push_join <- function(join_type, x, y, join_spec, suffix, keep, na_matches,
                      multiple = "all", unmatched = "drop", relationship = NULL,
                      cross_by = FALSE) {
  verb <- paste0(join_type, "_join")
  check_unique_join_inputs(x, y, rlang::caller_env())
  if (length(current_schema(x)$names) == 0L || length(current_schema(y)$names) == 0L) {
    return(push_join_zero_column(
      join_type, x, y, join_spec, suffix, keep, na_matches, multiple, unmatched,
      relationship, cross_by
    ))
  }

  # A filtering join slices x's rows, so (dplyr_row_slice()) a grouped `.drop = FALSE` x
  # keeps its emptied groups: row_slice_finish() fixes x's keys on the result when a group
  # can be lost. That reads x's data, so x's pending ops are computed first.
  prep <- row_slice_prepare(x, eligible = join_type %in% c("semi", "anti"))
  if (!is_reference(prep$data, x)) {
    # where y holds x's plan (y is x, or a step on it) it reads the computed table, so x's
    # steps run once
    y <- join_side_reuse(y, x, prep$data)
  }
  x <- prep$data

  join_ast <- ast_join(
    join_type,
    join_input_node(x),
    join_input_node(y),
    join_spec,
    keep = keep,
    suffix = suffix,
    na_matches = na_matches,
    multiple = multiple,
    unmatched = unmatched,
    relationship = relationship,
    cross_by = cross_by,
    left_ptr = .subset2(x, "ptr"),
    right_ptr = .subset2(y, "ptr")
  )

  new_schema <- infer_join_schema(join_ast, current_schema(x), current_schema(y))

  new_groups <- set_intersect(x$groups, new_schema$names)
  new_group_drop <- if (length(new_groups) > 0L) x$group_drop %||% TRUE else TRUE

  # (a filtering join returns x's columns as they are)
  join_unspec <- if (join_type %in% c("semi", "anti")) x[["unspecified"]]
  join_attrs <- if (!is.null(x[["col_attrs"]]) || !is.null(y[["col_attrs"]])) {
    join_col_attrs(join_type, x, y, join_spec, suffix, keep, new_schema)
  }

  if (identical(x$exec_mode, "lazy") || identical(y$exec_mode, "lazy")) {
    # (the row counts of a pending plan are not known yet)
    if (!has_pending_ops(x) && !has_pending_ops(y)) {
      warn_if_join_too_large(if (cross_by) "cross" else join_type, x, y, join_spec,
                             suffix, keep)
    }
    out <- new_tbl_gpu(
      ptr = NULL,
      schema = new_schema,
      lazy_ops = join_ast,
      groups = new_groups,
      exec_mode = "lazy",
      group_drop = new_group_drop,
      unspecified = join_unspec,
      rowwise = is_rowwise_gpu(x),
      col_attrs = join_attrs
    )
    out <- row_slice_finish(carry_frame_meta(out, x), prep)
    # A stated `unmatched`/`relationship` check stays in the plan and raises its error when
    # it runs. A `by = character()` join has no key to read the check from, so it runs now.
    if (cross_by && join_check_reads_data(unmatched, relationship)) {
      cuplyr_plan_break_notify(
        verb, "its unmatched = \"error\" / relationship check reads the joined rows, which dplyr raises at the verb",
        data = out, own_step = TRUE
      )
      out <- compute(out)
    } else if (join_key_check_reads_data(join_spec)) {
      # A logical key against a key of another type is typed by its values (all NA or
      # not), and dplyr raises its error at the verb.
      cuplyr_plan_break_notify(
        verb, "a logical join key against a key of another type is only joinable when it is all NA, which dplyr checks at the verb",
        data = out, own_step = TRUE
      )
      out <- compute(out)
    }
    return(out)
  }

  warn_if_join_too_large(if (cross_by) "cross" else join_type, x, y, join_spec,
                         suffix, keep)

  new_ptr <- wrap_gpu_call(
    paste0(join_type, "_join"),
    lower_and_execute(join_ast, x$ptr)
  )

  out <- new_tbl_gpu(
    ptr = new_ptr,
    schema = new_schema,
    lazy_ops = NULL,
    groups = new_groups,
    exec_mode = "eager",
    group_drop = new_group_drop,
    unspecified = join_unspec,
    rowwise = is_rowwise_gpu(x),
    col_attrs = join_attrs
  )
  row_slice_finish(carry_frame_meta(out, x), prep)
}

# `y` with x's pending plan replaced by `computed`, x's computed table: y itself when it is
# the same table as x (same_pending_plan()), else each place of y's plan that holds x's plan
# over x's pointer reads a source of the computed table.
join_side_reuse <- function(y, x, computed) {
  if (!has_pending_ops(y)) {
    return(y)
  }
  if (same_pending_plan(x, y)) {
    return(computed_tbl(y, .subset2(computed, "ptr"), .subset2(computed, "schema")))
  }
  ops <- .subset2(y, "lazy_ops")
  source <- ast_source(current_schema(x), source_ptr = .subset2(computed, "ptr"))
  new_ops <- plan_replace(ops, .subset2(y, "ptr"), .subset2(x, "lazy_ops"),
                          .subset2(x, "ptr"), source)
  if (!is_reference(new_ops, ops)) {
    y$lazy_ops <- new_ops
  }
  y
}

# A join with a zero-column side (a cross join, or `by = character()`): cudf sees no rows in
# it, so such a side is replaced by a one-column stand-in of its row count under a name
# neither side has, which is dropped from the result.
push_join_zero_column <- function(join_type, x, y, join_spec, suffix, keep, na_matches,
                                  multiple, unmatched, relationship, cross_by) {
  verb <- paste0(join_type, "_join")
  # a table joined with itself runs once
  if (same_pending_plan(x, y)) {
    x <- zero_column_compute(x, verb)
    y <- computed_tbl(y, .subset2(x, "ptr"), .subset2(x, "schema"))
  }

  # Two zero-column sides: the answer is a row count, no GPU join needed, unless a
  # cardinality argument could raise an error or change the count.
  if (length(current_schema(x)$names) == 0L && length(current_schema(y)$names) == 0L) {
    nx <- zero_column_nrow(x, verb)
    ny <- zero_column_nrow(y, verb)
    # the outer kinds keep an unmatched side's rows (lower_cross_by_join())
    n <- switch(
      join_type,
      semi = if (ny > 0L) nx else 0L,
      anti = if (ny > 0L) 0L else nx,
      if (identical(join_type, "cross") ||
          (identical(multiple, "all") && identical(unmatched, "drop") &&
           (is.null(relationship) || identical(relationship, "many-to-many")))) {
        keep_x <- join_type %in% c("left", "full") && ny == 0L
        keep_y <- join_type %in% c("right", "full") && nx == 0L
        if (keep_x) nx else if (keep_y) ny else as.numeric(nx) * ny
      }
    )
    if (!is.null(n) && n <= .Machine$integer.max) {
      return(result_mode_of_inputs(zero_column_result(x, verb, n = as.integer(n)), list(x, y)))
    }
  }

  taken <- c(current_schema(x)$names, current_schema(y)$names)
  # one name per side: two stand-ins must not collide (and get suffixed)
  base_name <- ".cuplyr_zero_column"
  while (any(startsWith(taken, base_name))) {
    base_name <- paste0(base_name, "_")
  }
  stand_ins <- paste0(base_name, c("x", "y"))
  # (all null, made on the device; it keeps the side's rowwise marker)
  stand_in <- function(side, stand_in_name) {
    if (length(current_schema(side)$names) > 0L) {
      return(side)
    }
    n <- zero_column_nrow(side, verb)
    ptr <- wrap_gpu_call("join", gpu_make_null_column(n, "INT32"))
    col <- new_tbl_gpu(
      ptr = ptr,
      schema = list(names = stand_in_name, types = "INT32"),
      exec_mode = .subset2(side, "exec_mode"),
      rowwise = is_rowwise_gpu(side)
    )
    copy_frame_meta(col, side)
  }
  out <- push_join(
    join_type, stand_in(x, stand_ins[[1L]]), stand_in(y, stand_ins[[2L]]), join_spec, suffix, keep, na_matches,
    multiple, unmatched, relationship, cross_by
  )
  keep_names <- current_schema(out)$names
  keep_names <- keep_names[!keep_names %in% stand_ins]
  if (length(keep_names) == 0L) {
    return(zero_column_result(out, verb))
  }
  if (length(keep_names) == length(current_schema(out)$names)) {
    return(out)
  }
  push_op(out, ast_select(input_node(out), keep_names))
}

# Name the unnamed dots of mutate()/summarise() (`verb`) by their label, as dplyr does,
# with a warning that an explicit name would be clearer.
auto_name_dots <- function(dots, verb) {
  dot_names <- names(dots)
  if (is.null(dot_names)) {
    dot_names <- rep("", length(dots))
  }

  for (i in seq_along(dots)) {
    new_name <- dot_names[i]

    if (is.na(new_name) || new_name == "") {
      new_name <- dot_label(dots[[i]])
      # (a `.data$x` / `.data[["x"]]` dot is a column reference: no warning)
      if (!is_data_pronoun_call(rlang::quo_get_expr(dots[[i]]))) {
        warning("Unnamed ", verb, " expression '", new_name, "' will use expression as column name.\n",
                "Consider using explicit names: ", verb, "(name = ", new_name, ")",
                call. = FALSE)
      }
      dot_names[i] <- new_name
    }
  }

  names(dots) <- dot_names
  dots
}

# The name dplyr gives an unnamed dot (a quosure or a bare expression): as_label() with
# rlang's infix labelling off (a long `b + b + ...` is `+...`, not `... + b`). A symbol is
# its own label (fast path). An empty dot is `<empty>`: its expression is the empty symbol,
# which must not be assigned (reading the variable would raise "argument is missing").
dot_label <- function(quo) {
  expr <- if (!rlang::is_quosure(quo)) {
    quo
  } else if (!rlang::quo_is_missing(quo)) {
    rlang::quo_get_expr(quo)
  }
  if (is.symbol(expr)) {
    return(as.character(expr))
  }
  rlang::with_options("rlang:::use_as_label_infix" = FALSE, rlang::as_label(quo))
}

# dplyr's quo_is_variable_reference(): a bare symbol, or `.data$<symbol or string>` /
# `.data[[<symbol or string>]]`. An empty dot is a symbol too.
quo_is_variable_reference <- function(quo) {
  if (is.symbol(.subset2(quo, 2L))) {
    return(TRUE)
  }
  expr <- .subset2(quo, 2L)
  if (!is_data_pronoun_call(expr)) {
    return(FALSE)
  }
  param <- expr[[3L]]
  is.symbol(param) || (is.character(param) && length(param) == 1L && !is.na(param))
}

# Whether a variable reference reads the column its `label` names. `.data$"x"` and a raw
# `.data[[v]]` don't: as_label() gives `<unknown>` for them.
reference_reads_label <- function(quo, label) {
  if (is.symbol(.subset2(quo, 2L))) {
    return(TRUE)
  }
  identical(pronoun_call_name(.subset2(quo, 2L)), label)
}

# Whether a variable reference is a bare `name` bound where the dot was written.
# (exists() forces no promise.)
quo_symbol_is_bound <- function(quo, name) {
  is.symbol(.subset2(quo, 2L)) && exists(name, envir = rlang::quo_get_env(quo), inherits = TRUE)
}

# dplyr's add_computed_columns() decision for group_by()/count()/distinct(): TRUE when some
# dot is named or is not a variable reference, so mutate() evaluates every dot; FALSE when
# each just names an existing column. A NULL dot is no variable reference, so the caller
# passes NULLs too, even if it drops them afterwards.
dots_need_mutate <- function(dots) {
  nms <- names(dots)
  if (!is.null(nms) && any(!is.na(nms) & nzchar(nms))) {
    return(TRUE)
  }
  !all(vapply(dots, quo_is_variable_reference, logical(1), USE.NAMES = FALSE))
}

# The names of an all-variable-reference dot list; one that is no column of `schema` is
# dplyr's error, in distinct()'s wording or group_by()/count()'s.
variable_reference_names <- function(dots, schema, distinct, call = rlang::caller_env()) {
  labels <- vapply(dots, dot_label, character(1), USE.NAMES = FALSE)
  missing <- unique(labels[!labels %in% schema$names])
  if (length(missing) > 0L) {
    if (distinct) {
      rlang::abort(c("Must use existing variables.",
                     stats::setNames(paste0("`", missing, "` not found in `.data`."),
                                     rep("x", length(missing)))),
                   call = call)
    }
    # (dplyr's own `c(x = glue(...))`: two or more are named x1, x2, ..., which
    # rlang prints without a bullet)
    rlang::abort(c("Must group by variables found in `.data`.",
                   x = paste0("Column `", missing, "` is not found.")),
                 call = call)
  }
  labels
}

# The columns a verb's `.by`/`by` (a quosure, not evaluated) selects, in selection order;
# character() for NULL. An error, dplyr's, on a grouped table.
# @param arg_name The argument as the verb spells it, for the error
# @param verb The verb for the CPU-fallback notice, when it is not `call`'s frame's name
resolve_by <- function(.data, by_quo, arg_name = ".by", call = rlang::caller_env(), verb = NULL) {
  if (quo_is_null_fast(by_quo)) {
    return(character())
  }

  if (length(.subset2(.data, "groups")) > 0) {
    rlang::abort(paste0("Can't supply `", arg_name,
                        "` when `.data` is a grouped data frame."), call = call)
  }

  # As in select(): a selection made of names and base type tests is answered by the typed
  # proxy; anything that may read values runs on the collected data (only the names come
  # back, so the verb itself stays native).
  schema <- current_schema(.data)
  if (selection_is_type_only(by_quo, NULL, schema$names)) {
    loc <- tidyselect::eval_select(by_quo, tidyselect_proxy(schema), error_call = call)
  } else {
    verb <- verb %||% tryCatch(rlang::call_name(rlang::frame_call(call)), error = function(e) NULL)
    data <- if (has_pending_ops(.data)) compute(.data) else .data
    size <- fallback_size(data)
    cuplyr_fallback_notify(
      verb %||% arg_name, reason = selection_fallback_reason,
      rows = size$rows, cols = size$cols, bytes = size$bytes
    )
    loc <- tidyselect::eval_select(by_quo, collect_frame(data), error_call = call)
  }
  names(loc)
}

# Run `attempt()`, whose verb pushes may raise an overflow of an integer sum(), and
# `on_overflow()` instead if one does. The attempt's warnings are held back: re-raised when
# it succeeds, dropped when it overflows (the rerun raises its own), except a notice about an
# invalid option, which is said once per session. `class` is the condition to catch.
retry_on_sum_overflow <- function(attempt, on_overflow, class = "cuplyr_error_sum_overflow") {
  held <- list()
  on.exit(if (length(held)) opt_reraise(held), add = TRUE)
  overflowed <- FALSE
  on_class <- function(e) {
    overflowed <<- TRUE
    NULL
  }
  # (the class is spelled out: a computed handler name needs rlang::inject(), which costs
  # more than the verb's own wrapping)
  result <- if (identical(class, "cuplyr_error_sum_overflow")) {
    tryCatch(
      withCallingHandlers(attempt(), warning = function(w) {
        held[[length(held) + 1L]] <<- w
        invokeRestart("muffleWarning")
      }),
      cuplyr_error_sum_overflow = on_class
    )
  } else if (identical(class, "cuplyr_summarise_rerun")) {
    tryCatch(
      withCallingHandlers(attempt(), warning = function(w) {
        held[[length(held) + 1L]] <<- w
        invokeRestart("muffleWarning")
      }),
      cuplyr_summarise_rerun = on_class
    )
  } else {
    handlers <- list(on_class)
    names(handlers) <- class
    rlang::inject(tryCatch(
      withCallingHandlers(attempt(), warning = function(w) {
        held[[length(held) + 1L]] <<- w
        invokeRestart("muffleWarning")
      }),
      !!!handlers
    ))
  }
  if (overflowed) {
    held <- Filter(function(w) inherits(w, "cuplyr_warning_invalid_option"), held)
    return(on_overflow())
  }
  result
}

#' CPU fallbacks and plan breaks: what cuplyr tells you, and how to hear it
#'
#' cuplyr runs a dplyr verb on the GPU whenever it can. Two things can happen
#' that you may want to know about. Both are silent by default, and both are
#' always *signalled* as conditions, so a calling handler sees them whatever the
#' options say.
#'
#' @section CPU fallbacks:
#' A verb (or part of one) that has no GPU implementation runs in dplyr on the
#' host: cuplyr collects the table, runs the real dplyr verb and uploads the
#' result. This is correct but slow for a big table. The condition has class
#' `cuplyr_cpu_fallback` and the fields
#' * `verb`: the verb, as you wrote it (`"mutate"`);
#' * `expr`: the expression that forced the fallback (`"qnorm(x / 10)"`), or
#'   `NA` when the call as a whole goes;
#' * `reason`: why (`` "`qnorm()` has no GPU implementation." ``, a rowwise
#'   table, a function of yours that shadows a native one, an unsupported
#'   type, ...);
#' * `rows`, `cols`, `bytes`: what is collected to the host (the table's
#'   dimensions and an estimate of its size; a two-table verb adds both
#'   tables).
#'
#' `options(cuplyr.fallback = )` decides what happens next: `"silent"` (the
#' default), `"warn"` (a warning of class `cuplyr_warning_cpu_fallback`) or
#' `"error"` (an error of class `cuplyr_error_fallback`, for a script that must
#' stay on the GPU). `"warning"` is accepted as an alias of `"warn"`. The
#' message reads
#'
#' ```
#' cuplyr: mutate() fell back to CPU evaluation for: qnorm(x / 10)
#' i Reason: `qnorm()` has no GPU implementation.
#' i Collected 1,000 rows x 3 cols (about 24.4 kB) to run on the CPU.
#' ```
#'
#' @section Plan breaks:
#' A lazy table (the default, `tbl_gpu(df)`) collects its verbs into a plan and
#' runs it when you `compute()` or `collect()`. A few steps need the result of
#' the pending plan before it is asked for (a `summarise()` of an integer
#' `sum(i + j)` or `max()`, a verb that leaves no column).
#' cuplyr then computes the plan early. This stays on the GPU and nothing is
#' collected, but the plan is not fused across that step. The condition has
#' class `cuplyr_plan_break` and the fields `verb`, `expr`, `reason` and
#' `steps` (the number of pending steps that ran early).
#'
#' `options(cuplyr.plan_break = )` is `"silent"` (the default) or `"warn"` (a
#' warning of class `cuplyr_warning_plan_break`); `"warning"` is an alias of
#' `"warn"`. A plan break is never an error: nothing left the GPU.
#'
#' @section Invalid option values:
#' Any other value of either option (including `"error"` for
#' `cuplyr.plan_break`) warns once per session and value, with class
#' `cuplyr_warning_invalid_option` (fields `option` and `value`), and the
#' default (`"silent"`) is used. All cuplyr options are listed on
#' [cuplyr-options].
#'
#' @examples
#' \dontrun{
#' # Count the fallbacks of a pipeline without changing its behaviour
#' n <- 0L
#' res <- withCallingHandlers(
#'   my_pipeline(),
#'   cuplyr_cpu_fallback = function(cnd) {
#'     message("fallback in ", cnd$verb, ": ", cnd$reason)
#'     n <<- n + 1L
#'   }
#' )
#'
#' options(cuplyr.fallback = "warn", cuplyr.plan_break = "warn")
#' }
#' @name cuplyr-fallback
#' @aliases cuplyr-fallback
#' @seealso [cuplyr-options] for every cuplyr option, and [fallback-verbs]
#'   for the verbs that have no GPU implementation.
NULL

# "silent", "warn" or "error": what `option` ("cuplyr.fallback", "cuplyr.plan_break") asks
# for. An unknown value warns once per session and means "silent" (R/options.R).
cuplyr_notice_mode <- function(option) {
  cuplyr_opt(sub("^cuplyr\\.", "", option))
}

# Estimated bytes per element of each GPU column type (gpu_memory_usage() uses it too)
gpu_type_bytes <- function(types) {
  vapply(types, function(type) {
    switch(type,
      "FLOAT64" = 8,
      "FLOAT32" = 4,
      "INT64" = 8,
      "INT32" = 4,
      "INT16" = 2,
      "INT8" = 1,
      "BOOL8" = 1,
      "STRING" = 32,  # Average estimate
      "TIMESTAMP_DAYS" = 4,
      "TIMESTAMP_MICROSECONDS" = 8,
      "TIMESTAMP_NANOSECONDS" = 8,
      "DICTIONARY32" = 4,
      8  # Default
    )
  }, numeric(1), USE.NAMES = FALSE)
}

# What a CPU fallback collects: rows, columns and estimated bytes of the tables in `...`,
# summed, from metadata alone. A table with pending ops counts 0 rows (callers compute first).
fallback_size <- function(...) {
  rows <- 0
  cols <- 0
  bytes <- 0
  for (tbl in list(...)) {
    if (!is_tbl_gpu(tbl)) {
      next
    }
    types <- current_schema(tbl)$types
    n <- if (has_pending_ops(tbl)) NA_real_ else tryCatch(base_dim(tbl)[1L], error = function(e) NA_real_)
    if (is.na(n)) {
      n <- 0
    }
    rows <- rows + n
    cols <- cols + length(types)
    bytes <- bytes + sum(n * gpu_type_bytes(types)) + ceiling(n / 8) * length(types)
  }
  list(rows = rows, cols = cols, bytes = bytes)
}

# "1,000 rows x 3 cols (about 24.4 kB)"
fallback_size_text <- function(rows, cols, bytes) {
  sprintf("%s rows x %s cols (about %s)",
          format(rows, big.mark = ",", scientific = FALSE, trim = TRUE),
          format(cols, big.mark = ",", scientific = FALSE, trim = TRUE),
          format(structure(bytes, class = "object_size"), units = "auto", standard = "SI"))
}

# One-line form of a quosure's text, the `expr` of a notice
notice_expr_text <- function(x) {
  if (rlang::is_quosure(x)) {
    x <- rlang::quo_squash(x)
  }
  if (!is.character(x)) {
    x <- rlang::expr_deparse(x, width = Inf)
  }
  trimws(gsub("\\s+", " ", paste(x, collapse = " ")))
}

# "This ran on the CPU": signals a `cuplyr_cpu_fallback` condition with the fields below,
# before any CPU work, and warns or errors as `options(cuplyr.fallback = )` says (see
# ?`cuplyr-fallback`).
# @param expr The offending expression as text, or NA when the call as a whole goes
# @param rows,cols,bytes What is collected (fallback_size())
# @param nothing_collected TRUE when the CPU only evaluates an expression that reads no column
# @return The notice's fields, invisibly, as reported (a verb built on another one reports as
#   itself); gpu_fallback() records them for explain()
cuplyr_fallback_notify <- function(verb, expr = NA_character_, reason = NULL,
                                   rows = 0, cols = 0, bytes = 0,
                                   nothing_collected = FALSE) {
  if (is.null(reason) || length(reason) != 1L || is.na(reason) || !nzchar(reason)) {
    reason <- "this operation has no GPU implementation here."
  }
  expr <- if (is.null(expr) || length(expr) != 1L) NA_character_ else as.character(expr)
  # A verb built on another one reports as itself (fallback_notice_as())
  as <- fallback_reasons$as
  if (!is.null(as)) {
    verb <- as$verb
    if (!is.na(expr)) expr <- as$expr
  }
  head <- sprintf("cuplyr: %s() fell back to CPU evaluation for: %s",
                  verb, if (is.na(expr)) sprintf("%s()", verb) else expr)
  msg <- paste0(
    head,
    "\ni Reason: ", reason,
    "\ni ", if (nothing_collected) {
      "Nothing was collected: the expression reads no column."
    } else {
      sprintf("Collected %s to run on the CPU.", fallback_size_text(rows, cols, bytes))
    }
  )
  fields <- list(verb = verb, expr = expr, reason = reason,
                 rows = rows, cols = cols, bytes = bytes)

  # (a caller that can do without the CPU may catch it: summarise()'s cur_group_id() path)
  rlang::cnd_signal(rlang::cnd("cuplyr_cpu_fallback", message = msg, !!!fields,
                               use_cli_format = FALSE))
  mode <- cuplyr_notice_mode("cuplyr.fallback")
  switch(mode,
    "warn" = rlang::exec(rlang::warn, msg, class = "cuplyr_warning_cpu_fallback", !!!fields),
    # (classed, so wrap_gpu_call() lets it through unworded: nothing failed on the GPU)
    "error" = rlang::exec(rlang::abort, msg, class = "cuplyr_error_fallback", call = NULL, !!!fields),
    NULL
  )
  invisible(fields)
}

# Run a lazy table's pending plan at the verb (a plan break, notified with `reason`) and
# hand it on as an eager one: for a verb whose result type depends on the data (an integer
# sum() that can leave R's integer range), which a plan's fixed schema can't hold.
# plan_back_to_lazy() turns the verb's result lazy again. `notice_data` is the verb's input
# as the user gave it, when `.data` holds steps of the verb's own.
plan_run_now <- function(.data, verb, reason, notice_data = .data) {
  if (has_pending_ops(notice_data)) {
    cuplyr_plan_break_notify(verb, reason, data = notice_data)
  }
  set_tbl_gpu_field(compute(.data), "exec_mode", "eager")
}

# plan_run_now()'s result without the helper columns the verb added before the break, for a
# CPU rerun: a lazy select, run only if the rerun happens.
plan_now_columns <- function(now, names) {
  now <- set_tbl_gpu_field(now, "exec_mode", "lazy")
  push_op(now, ast_select(input_node(now), names))
}

# The lazy form of plan_run_now()'s eager result (anything but a tbl_gpu is returned as is)
plan_back_to_lazy <- function(result) {
  if (is_tbl_gpu(result) && identical(.subset2(result, "exec_mode"), "eager") &&
      !has_pending_ops(result)) {
    result <- set_tbl_gpu_field(result, "exec_mode", "lazy")
  }
  result
}

# "The pending plan ran early, on the GPU": signals a `cuplyr_plan_break` condition and, with
# `options(cuplyr.plan_break = "warn")`, warns. Call it before the plan of `data` is computed:
# `steps` counts its pending nodes. `own_step = TRUE` when `data` already holds the verb's own
# step (a join that has to check its rows at the verb).
cuplyr_plan_break_notify <- function(verb, reason, expr = NA_character_, data, own_step = FALSE) {
  steps <- max(1L, ast_count_ops(.subset2(data, "lazy_ops")))
  expr <- if (is.null(expr) || length(expr) != 1L) NA_character_ else as.character(expr)
  # (as in cuplyr_fallback_notify(): count()/tally() report their own wt)
  as <- fallback_reasons$as
  if (!is.null(as)) {
    verb <- as$verb
    if (!is.na(expr)) expr <- as$expr
  }
  earlier <- if (own_step) steps - 1L else steps
  msg <- paste0(
    if (own_step && earlier == 0L) {
      sprintf("cuplyr: %s() ran on the GPU at the verb (a plan break)", verb)
    } else if (own_step) {
      sprintf("cuplyr: %s() ran on the GPU at the verb, with %d pending step%s (a plan break)",
              verb, earlier, if (earlier == 1L) "" else "s")
    } else {
      sprintf("cuplyr: %s() ran %d pending step%s on the GPU early (a plan break)",
              verb, steps, if (steps == 1L) "" else "s")
    },
    "\ni Reason: ", reason, if (!is.na(expr)) paste0(" (", expr, ")"), "."
  )
  fields <- list(verb = verb, expr = expr, reason = reason, steps = steps)
  rlang::cnd_signal(rlang::cnd("cuplyr_plan_break", message = msg, !!!fields,
                               use_cli_format = FALSE))
  if (identical(cuplyr_notice_mode("cuplyr.plan_break"), "warn")) {
    rlang::exec(rlang::warn, msg, class = "cuplyr_warning_plan_break", !!!fields)
  }
  invisible(NULL)
}
