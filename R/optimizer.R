# AST optimizer. The passes of a segment, in the order they must run:
# 1. projection pruning (selects pushed down)
# 2. mutate fusion
# 3. dead column pruning (unused mutate outputs)
# 4. filter pushdown (across a mutate, select or join when safe)
# 5. filter reordering
# lower_filter() evaluates all predicates of a filter node as one expression,
# so filters need no fusion pass.

# Set helpers of the passes: base union()/setdiff()/intersect() for character
# vectors (or NULL), with the same values and order, but without the
# as.vector()/class dispatch the passes would pay at every node.
opt_union <- function(x, y) unique.default(c(x, y))
opt_diff <- function(x, y) {
  x <- unique.default(x)
  x[match(x, y, 0L) == 0L]
}
opt_intersect <- function(x, y) {
  if (is.null(x) || is.null(y)) return(NULL)
  x <- unique.default(x)
  x[match(x, y, 0L) > 0L]
}
# The output column names of a mutate node's expressions.
mutate_output_cols <- function(expressions) {
  if (length(expressions) == 1L) {
    .subset2(.subset2(expressions, 1L), "output_col")
  } else {
    vapply(expressions, `[[`, character(1), "output_col")
  }
}
# unique(unlist(lapply(items, `[[`, field))): the columns a node's predicates or
# expressions read. One item is the common case.
node_field_union <- function(items, field) {
  if (length(items) == 1L) {
    unique.default(.subset2(.subset2(items, 1L), field))
  } else {
    unique.default(unlist(lapply(items, `[[`, field)))
  }
}

# Options of the optimizer run in progress, set by whoever runs it
# (`prune_unread`: see keep_unread_mutates()).
.optimizer_opts <- new.env(parent = emptyenv())

# Internal switch, for tests and benchmarks: off, a filter stops after its
# first step below a mutate or select (sink_filter()) and no predicate crosses
# a barrier (cross_barrier_filters()). NULL reads the setting; TRUE/FALSE sets
# it and returns the previous one.
barrier_filter_pushdown <- function(enable = NULL) {
  current <- .optimizer_opts$barrier_filter_pushdown
  if (is.null(current)) current <- TRUE
  if (is.null(enable)) return(current)
  if (!is.logical(enable) || length(enable) != 1L || is.na(enable)) {
    stop("`enable` must be TRUE, FALSE or NULL.", call. = FALSE)
  }
  .optimizer_opts$barrier_filter_pushdown <- enable
  invisible(current)
}

# Apply all optimization passes to a plan (NULL: no pending ops).
optimize_ast <- function(ast) {
  if (is.null(ast)) return(NULL)
  if (!inherits(ast, "ast_node")) {
    stop("Invalid lazy_ops: expected an AST node or NULL.", call. = FALSE)
  }

  # The passes ask for the same nodes' schemas again and again. compute() has
  # already opened a memo, which lowering shares.
  if (is.null(.schema_memo$plain)) {
    on.exit(.schema_memo$plain <- NULL, add = TRUE)
    schema_memo_open()
  }

  # Handle barriers: optimize segments separately
  optimize_with_barriers(ast)
}

# Does a segment under a barrier's narrower requirement keep the mutate
# expressions nothing reads? Yes (they can warn, as in dplyr), unless the plan is
# a query whose warnings nobody sees (the facts query of a min()/max() verb).
keep_unread_mutates <- function(required) {
  !is.null(required) && !isTRUE(.optimizer_opts$prune_unread)
}

# Optimize a plan one segment at a time: the nodes above a barrier, the
# barrier, then what is below it as a plan of its own. `required`: the columns
# the consumer of `ast` reads from its output (NULL: all), so columns a barrier
# does not need are pruned below it as well.
optimize_with_barriers <- function(ast, required = NULL) {
  if (is.null(ast)) return(NULL)

  # As names of ast's own output, in its order (a barrier's input requirement may
  # name others). Everything, or a duplicated name, is NULL.
  if (!is.null(required)) {
    out <- infer_schema_memo(ast)$names
    required <- if (anyDuplicated(out) > 0L) NULL else opt_intersect(out, required)
    if (length(required) == length(out)) required <- NULL
  }

  if (is_barrier(ast)) {
    is_slice <- identical(.subset2(ast, "type"), "slice")
    if (is_slice) ast <- rewrite_slice_over_arrange(ast)
    # (an unchanged input is not assigned again: the node stays the same object)
    input <- .subset2(ast, "input")
    if (!is.null(input)) {
      optimized <- optimize_with_barriers(input, barrier_input_required(ast, required))
      if (!is_reference(optimized, input)) {
        ast$input <- optimized
        # A filter that crossed an arrange leaves the slice on it
        if (is_slice && barrier_filter_pushdown()) ast <- rewrite_slice_over_arrange(ast)
      }
    }
    return(ast)
  }

  # settled_chain() == 2L means filters and mutates down to the source: no
  # barrier, and optimize_segment() would return settled_prune() of it.
  if (is.null(required) && settled_chain(ast, NULL) == 2L) {
    return(settled_prune(ast))
  }

  barrier_node <- find_next_barrier(ast)

  if (is.null(barrier_node)) {
    optimize_segment(ast, required, keep_mutates = keep_unread_mutates(required))
  } else {
    # The segment ends in a stub source with the barrier's output schema, so
    # every schema lookup inside it works. What the segment reads of the stub,
    # mapped through the barrier, is what the barrier's input has to deliver.
    stub <- ast_source(infer_schema_memo(barrier_node)[c("names", "types")])
    segment_root <- extract_segment_above_barrier(ast, barrier_node, stub)
    optimized_segment <- optimize_segment(segment_root, required, keep_mutates = keep_unread_mutates(required))

    # (after the extraction, which finds the barrier by identity)
    if (identical(.subset2(barrier_node, "type"), "slice")) {
      barrier_node <- rewrite_slice_over_arrange(barrier_node)
    }
    input <- .subset2(barrier_node, "input")
    # Predicates at the segment's bottom that commute with the barrier go below
    # it. The pruning select on the stub keeps naming their columns, so the
    # requirement below still delivers them.
    if (.subset2(barrier_node, "type") %in% barrier_crossing_types && barrier_filter_pushdown()) {
      crossed <- cross_barrier_filters(optimized_segment, barrier_node)
      if (!is.null(crossed)) {
        optimized_segment <- .subset2(crossed, "segment")
        input_below <- input
        for (moved in .subset2(crossed, "filters")) {
          input_below <- ast_filter_like(.subset2(moved, "like"), input_below, .subset2(moved, "predicates"))
        }
        input <- input_below
      }
    }
    optimized <- optimize_with_barriers(
      input,
      barrier_input_required(barrier_node, segment_stub_requirement(optimized_segment))
    )
    if (!is_reference(optimized, .subset2(barrier_node, "input"))) {
      barrier_node$input <- optimized
      # (as above: `head(n)` directly on an arrange after a filter crossed it)
      if (identical(.subset2(barrier_node, "type"), "slice") && barrier_filter_pushdown()) {
        barrier_node <- rewrite_slice_over_arrange(barrier_node)
      }
    }

    replace_segment_stub(optimized_segment, barrier_node)
  }
}

# Turn `arrange(x) |> head(n)` into a top-k slice, `slice_min(x, n, with_ties =
# FALSE)` (slice_max() for desc()): both sort stably with NA last, but
# gpu_slice_rank() can select the cut value instead of sorting the table. Only
# for a head slice directly on an ungrouped one-key arrange of a type in
# `topk_key_types` (strings need collation; factors and logicals have no top-k
# route). Called before the slice's input is optimized, and again when the input
# changed: a filter between the two may have crossed the arrange.
rewrite_slice_over_arrange <- function(node) {
  if (!identical(.subset2(node, "mode"), "head")) return(node)
  arr <- .subset2(node, "input")
  if (!identical(.subset2(arr, "type"), "arrange")) return(node)
  specs <- .subset2(arr, "sort_specs")
  if (length(specs) != 1L || length(.subset2(arr, "groups")) > 0L) return(node)

  spec <- .subset2(specs, 1L)
  below <- .subset2(arr, "input")
  schema <- infer_schema_memo(below)
  col <- .subset2(spec, "col_name")
  pos <- match(col, schema$names)
  if (is.na(pos) || anyDuplicated(schema$names) > 0L) return(node)
  if (!(schema$types[[pos]] %in% topk_key_types)) return(node)

  ast_slice(below, mode = "rank", amount = .subset2(node, "amount"),
            is_prop = .subset2(node, "is_prop"), order_col = col,
            order_is_temp = FALSE, descending = isTRUE(.subset2(spec, "descending")),
            with_ties = FALSE, na_rm = FALSE, top_k = TRUE)
}

# The key types gpu_slice_rank() has a top-k route for
topk_key_types <- c("INT32", "INT64", "FLOAT32", "FLOAT64",
                    "TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS")

# The columns a barrier's input has to deliver: what the consumer reads of the
# barrier's output (`required`, NULL: all) and what the node itself reads. NULL
# means all the input's columns (the node reads positions or the whole table,
# or names are duplicated). The result may name columns the input does not have
# (a window's outputs, a mutate's intermediates): harmless where a source
# intersects with its names, but a select must be built from real names only.
barrier_input_required <- function(node, required) {
  type <- .subset2(node, "type")
  if (!(type %in% c("summarise", "arrange", "distinct", "window", "rename", "slice"))) {
    return(NULL)  # collapse(), reframe(), a positional select
  }
  # (summarise and distinct read only their own columns whatever is above)
  if (is.null(required) && type != "summarise" && type != "distinct") {
    return(NULL)
  }
  if (anyDuplicated(infer_schema_memo(.subset2(node, "input"))$names) > 0L) {
    return(NULL)
  }
  if (identical(type, "summarise")) {
    agg_inputs <- unique.default(unlist(lapply(.subset2(node, "aggregations"), `[[`, "input_col")))
    return(opt_union(.subset2(node, "groups"), agg_inputs[!is.na(agg_inputs)]))
  }
  if (identical(type, "distinct")) {
    if (isTRUE(.subset2(node, "keep_all")) || !is.null(.subset2(node, "key_positions"))) {
      return(NULL)
    }
    return(opt_union(character(), .subset2(node, "key_cols")))
  }
  switch(type,
    # `.by_group = TRUE` sorts by the groups too (lower_arrange())
    arrange = {
      sort_cols <- vapply(.subset2(node, "sort_specs"), `[[`, character(1), "col_name")
      opt_union(opt_union(required, sort_cols), .subset2(node, "groups"))
    },
    window = {
      spec_cols <- unique.default(unlist(
        lapply(.subset2(node, "specs"), function(s) c(s$value_col, s$order_cols)),
        use.names = FALSE
      ))
      opt_union(opt_union(required, .subset2(node, "group_cols")), spec_cols[!is.na(spec_cols)])
    },
    # Every old name stays: infer_schema_from() looks them up in the input. A
    # positional rename (duplicated names) can't be translated by name.
    rename = {
      if (!is.null(.subset2(node, "positions"))) return(NULL)
      idx <- match(required, .subset2(node, "new_names"))
      hit <- !is.na(idx)
      required[hit] <- .subset2(node, "old_names")[idx[hit]]
      opt_union(required, .subset2(node, "old_names"))
    },
    # rank modes read order_col even when nothing above does (it may be a temp
    # column that is not in the output)
    slice = opt_union(opt_union(required, .subset2(node, "order_col")),
                      .subset2(node, "group_cols"))
  )
}

# The columns an optimized segment reads of the stub at its bottom: those of
# the pruning select projection pushdown put directly on it, or NULL (all) when
# another node is on the stub. A select higher up does not count: one above a
# filter keeps fewer columns than the filter reads.
segment_stub_requirement <- function(segment) {
  node <- segment
  while (!identical(.subset2(.subset2(node, "input"), "type"), "source")) {
    node <- .subset2(node, "input")
    if (is.null(node)) return(NULL)  # (the segment is the stub)
  }
  if (isTRUE(.subset2(node, "pruned")) && is.null(.subset2(node, "positions"))) {
    .subset2(node, "columns")
  }
}

# Optimize a segment (no barriers) for the columns its consumer reads (NULL:
# all). `keep_mutates`: `required_cols` is a barrier's narrower requirement, so
# mutate expressions nothing reads stay (keep_unread_mutates()).
optimize_segment <- function(ast, required_cols = NULL, keep_mutates = FALSE) {
  if (is.null(ast)) return(NULL)

  # The output columns for `required_cols = NULL` are inferred from the tree as
  # given, and only when a pass needs them.
  root <- ast
  own <- is.null(required_cols)

  # A facts query drops unread mutate expressions first (checked integer ones
  # too), so that projection pushdown does not keep the columns they read.
  if (!own && isTRUE(.optimizer_opts$prune_unread)) {
    ast <- prune_dead_columns(ast, required_cols)
  }

  # On a settled chain projection pushdown changes nothing, and dead-column
  # pruning is settled_prune().
  settled <- settled_chain(ast, required_cols)
  if (settled == 2L) {
    return(if (keep_mutates) ast else settled_prune(ast))
  }
  settled <- settled == 1L
  if (!settled) {
    if (own) required_cols <- infer_schema_memo(root)$names
    ast <- push_down_projections(ast, required_cols)
  }

  # Skip the passes that cannot change this plan (they would rebuild the same
  # tree). A pass can create what the next one looks for: scan again after each.
  feats <- segment_features(ast)
  if (feats[["mutate_pair"]]) {
    ast <- fuse_mutates(ast)
    if (settled) {
      if (own) required_cols <- infer_schema_memo(root)$names
      settled <- settled_chain(ast, required_cols) > 0L
    }
  }
  if (feats[["column_nodes"]] && !keep_mutates) {
    if (settled) {
      ast <- settled_prune(ast)
    } else {
      if (is.null(required_cols)) required_cols <- infer_schema_memo(root)$names
      ast <- prune_dead_columns(ast, required_cols)
      feats <- segment_features(ast)
    }
  }
  if (feats[["filter_over"]]) {
    ast <- push_down_filters(ast)
    feats <- segment_features(ast)
  }
  if (feats[["filter_pair"]]) {
    ast <- reorder_filters(ast)
  }
  # Move what a parquet reader can decide of a filter on a scan into the scan
  if (segment_filters_on_scan(ast) && scan_pushdown_enabled()) {
    ast <- push_into_scan(ast)
  }
  ast
}

# What a segment holds, so that passes that cannot apply are skipped: a mutate
# directly over a mutate (fuse_mutates()), any mutate or select
# (prune_dead_columns()), a filter directly over a mutate, select or join
# (push_down_filters()), a filter directly over a filter (reorder_filters()).
segment_features <- function(ast) {
  mutate_pair <- column_nodes <- filter_over <- filter_pair <- FALSE
  pending <- list(ast)
  while (length(pending) > 0L) {
    node <- pending[[length(pending)]]
    pending[[length(pending)]] <- NULL
    while (!is.null(node)) {
      type <- .subset2(node, "type")
      if (identical(type, "join")) {
        pending[[length(pending) + 1L]] <- .subset2(node, "right")
        node <- .subset2(node, "left")
        next
      }
      input <- .subset2(node, "input")
      input_type <- .subset2(input, "type")
      if (identical(type, "mutate")) {
        column_nodes <- TRUE
        if (identical(input_type, "mutate")) mutate_pair <- TRUE
      } else if (identical(type, "select")) {
        column_nodes <- TRUE
      } else if (identical(type, "filter") && !is.null(input_type)) {
        if (input_type == "filter") {
          filter_pair <- TRUE
        } else if (input_type %in% c("mutate", "select", "join")) {
          filter_over <- TRUE
        }
      }
      node <- input
    }
  }
  c(mutate_pair = mutate_pair, column_nodes = column_nodes,
    filter_over = filter_over, filter_pair = filter_pair)
}

# Is a segment a chain that projection pushdown and dead-column pruning cannot
# change? 0L: no. 1L: yes. 2L: yes, and no mutate or filter sits directly on a
# mutate or filter, so the later passes have nothing to do either.
#
# Settled: filter and mutate nodes (each mutate with an expression) down to a
# source, predicates that read only columns of their filter's input, and
# `required_cols` covering every output column (NULL). By induction from the
# top, each node's required set then covers its input's columns, so no select is
# inserted and no expression is dead. A narrower `required_cols` is settled when
# walking it down the chain needs no select above a filter, finds no dead
# expression and keeps every source column.
settled_chain <- function(ast, required_cols) {
  # First walk: the node types, the pairs, and a filter on the source
  pair <- FALSE
  node <- ast
  repeat {
    type <- .subset2(node, "type")
    if (is.null(type)) {
      return(0L)
    }
    input <- .subset2(node, "input")
    input_type <- .subset2(input, "type")
    switch(type,
      source = break,
      mutate = {
        if (length(.subset2(node, "expressions")) == 0L) return(0L)
        if (identical(input_type, "mutate")) pair <- TRUE
      },
      filter = {
        if (identical(input_type, "source")) {
          cols <- node_field_union(.subset2(node, "predicates"), "cols")
          if (!all(match(cols, .subset2(.subset2(input, "schema"), "names"), 0L) > 0L)) return(0L)
        } else {
          # (on a mutate or a filter; anything else ends the walk below)
          pair <- TRUE
        }
      },
      return(0L)
    )
    node <- input
  }
  # A scan can take projections and predicates: never settled
  if (!is.null(.subset2(node, "scan")) && scan_pushdown_enabled()) {
    return(0L)
  }
  if (!pair && is.null(required_cols)) {
    return(2L)
  }

  # A narrower requirement, walked down from the root
  if (!is.null(required_cols)) {
    need <- required_cols
    node <- ast
    repeat {
      type <- .subset2(node, "type")
      if (type == "source") break
      if (type == "filter") {
        if (!all(node_field_union(.subset2(node, "predicates"), "cols") %in% need)) return(0L)
      } else {
        exprs <- .subset2(node, "expressions")
        for (j in rev(seq_along(exprs))) {
          expr <- .subset2(exprs, j)
          if (!(.subset2(expr, "output_col") %in% need)) return(0L)
          need <- opt_union(need, .subset2(expr, "input_cols"))
        }
      }
      node <- .subset2(node, "input")
    }
    if (!all(.subset2(.subset2(node, "schema"), "names") %in% need)) return(0L)
  }

  # Every predicate must read columns of its filter's input: built bottom-up (a
  # filter on the source was checked in the first walk)
  if (!pair) {
    return(2L)
  }
  chain <- list()
  node <- ast
  while (!identical(.subset2(node, "type"), "source")) {
    chain[[length(chain) + 1L]] <- node
    node <- .subset2(node, "input")
  }
  cols <- .subset2(.subset2(node, "schema"), "names")
  for (i in rev(seq_along(chain))) {
    node <- chain[[i]]
    if (identical(.subset2(node, "type"), "filter")) {
      if (!all(node_field_union(.subset2(node, "predicates"), "cols") %in% cols)) return(0L)
    } else {
      cols <- opt_union(cols, mutate_output_cols(.subset2(node, "expressions")))
    }
  }
  1L
}

# prune_dead_columns() on a settled chain: only drops the parse-time attributes
# of each mutate's expression list (all but the names), as `exprs[keep]` does. A
# node nothing changes is returned as it is.
settled_prune <- function(ast) {
  if (identical(.subset2(ast, "type"), "source")) {
    return(ast)
  }
  input <- .subset2(ast, "input")
  pruned <- settled_prune(input)
  if (!is_reference(pruned, input)) {
    ast$input <- pruned
  }
  if (identical(.subset2(ast, "type"), "mutate")) {
    exprs <- .subset2(ast, "expressions")
    attrs <- names(attributes(exprs))
    if (!(is.null(attrs) || identical(attrs, "names"))) {
      ast$expressions <- exprs[rep(TRUE, length(exprs))]
    }
  }
  ast
}

# The first barrier node walking down from the root, or NULL
find_next_barrier <- function(ast) {
  while (!is.null(ast)) {
    if (is_barrier(ast)) return(ast)
    ast <- .subset2(ast, "input")
  }
  NULL
}

# Copy of the nodes above a barrier, with `stub` in the barrier's place
extract_segment_above_barrier <- function(ast, barrier, stub) {
  if (identical(ast, barrier)) {
    return(stub)
  }
  # Shallow copy the node
  new_node <- ast
  new_node$input <- extract_segment_above_barrier(ast$input, barrier, stub)
  new_node
}

# Put the barrier back where the segment's stub source is
replace_segment_stub <- function(segment, barrier) {
  if (identical(.subset2(segment, "type"), "source")) {
    return(barrier)
  }
  segment$input <- replace_segment_stub(.subset2(segment, "input"), barrier)
  segment
}

# -----------------------------------------------------------------------------
# Pass 1: Projection Pruning
# -----------------------------------------------------------------------------

# Insert selects (or narrow a parquet scan) as low as possible, so that nodes
# carry only the columns read above them. `group_cols` are always kept.
push_down_projections <- function(ast, required_cols = NULL, group_cols = character()) {
  if (is.null(ast)) return(NULL)

  if (is.null(required_cols)) {
    required_cols <- infer_schema_memo(ast)$names
  }

  # Always preserve group columns. (Without any, `required_cols` may hold
  # duplicates, but only for a segment root with duplicated output names, which
  # only positional barrier nodes produce.)
  if (length(group_cols) > 0L) required_cols <- opt_union(required_cols, group_cols)

  switch(ast$type,
    "source" = {
      # a source with duplicated names can't be pruned by name
      if (anyDuplicated(ast$schema$names) > 0L) {
        return(ast)
      }
      keep <- opt_intersect(ast$schema$names, required_cols)
      # A zero-column table has no row count to broadcast a constant
      # `mutate(a = TRUE)` over: keep one column (one a parquet scan can read)
      into_scan <- !is.null(ast$scan) && scan_pushdown_enabled()
      if (length(keep) == 0 && length(ast$schema$names) > 0) {
        keep <- if (into_scan) scan_row_count_column(ast) else ast$schema$names[1]
      }
      if (length(keep) < length(ast$schema$names)) {
        # (in the schema's order either way)
        if (into_scan) scan_project(ast, keep) else ast_select(ast, keep, pruned = TRUE)
      } else {
        ast
      }
    },
    "filter" = {
      pred_cols <- node_field_union(.subset2(ast, "predicates"), "cols")
      needed <- opt_union(required_cols, pred_cols)
      ast$input <- push_down_projections(ast$input, needed, group_cols)

      extra_cols <- opt_diff(pred_cols, required_cols)
      if (length(extra_cols) > 0) {
        # Keep the input's column order, and only names it has:
        # `required_cols` is in the parent's order and may name columns made
        # above, and in a join side the order decides which column gets which
        # stacked suffix (`v.x.x` or `v.x`).
        keep <- if (input_chain_complete(ast$input)) {
          opt_intersect(infer_schema_memo(ast$input)$names, required_cols)
        } else {
          required_cols
        }
        # (never zero columns, as for "source")
        if (length(keep) == 0L) {
          keep <- if (input_chain_complete(ast$input)) {
            opt_intersect(infer_schema_memo(ast$input)$names, pred_cols)[1]
          } else {
            pred_cols[1]
          }
          if (is.na(keep)) keep <- pred_cols[1]
        }
        ast_select(ast, keep)
      } else {
        ast
      }
    },
    "mutate" = {
      expr_inputs <- node_field_union(.subset2(ast, "expressions"), "input_cols")
      outputs <- mutate_output_cols(.subset2(ast, "expressions"))
      # Only NEW outputs leave the requirement. One that replaces an input
      # column must still find it there, at its position, or
      # gpu_mutate_expr() appends the new column at the end instead.
      input_schema_names <- infer_schema_memo(ast$input)$names
      new_outputs <- opt_diff(outputs, input_schema_names)
      needed <- opt_union(opt_diff(required_cols, new_outputs), expr_inputs)
      ast$input <- push_down_projections(ast$input, needed, group_cols)
      ast
    },
    "select" = {
      # a positional select (duplicated names) can't be translated by name
      needed <- NULL
      if (is.null(ast$positions)) {
        # (a select nothing reads from keeps its columns)
        needed <- opt_intersect(ast$columns, required_cols)
        if (length(needed) == 0L) needed <- ast$columns
        ast$columns <- needed
      }
      inner <- push_down_projections(ast$input, needed, group_cols)
      # (a select over the pruning select just inserted for the same columns is
      # redundant; one that holds a filter is not `pruned` and stays)
      if (isTRUE(inner$pruned) && identical(inner$columns, needed)) return(inner)
      ast$input <- inner
      ast
    },
    "join" = {
      if (ast$join_type %in% c("semi", "anti")) {
        # The output is x's columns; y only needs its keys
        left_needed <- opt_union(required_cols, ast$by$left)
        right_needed <- unique(ast$by$right)
      } else {
        needed <- join_side_requirements(ast, required_cols)
        left_needed <- needed$left
        right_needed <- needed$right
      }

      left_needed <- join_keep_a_column(ast, ast$left, left_needed)
      right_needed <- join_keep_a_column(ast, ast$right, right_needed)
      # (`group_cols` are output names, already mapped to source names through
      # `required_cols`: not forwarded into the sides)
      ast$left <- push_down_projections(ast$left, left_needed)
      ast$right <- push_down_projections(ast$right, right_needed)
      ast
    },
    # A segment holds no barrier of its own, but a join side is walked here
    # without a barrier split, so its barrier nodes are reached
    "arrange" = {
      ast$input <- push_down_projections(ast$input, barrier_input_required(ast, required_cols), group_cols)
      ast
    },
    "summarise" = {
      ast$input <- push_down_projections(ast$input, barrier_input_required(ast, required_cols), ast$groups)
      ast
    },
    "reframe" = {
      # reads every column of its input
      ast$input <- push_down_projections(ast$input, infer_schema_memo(ast$input)$names)
      ast
    },
    "window" = {
      ast$input <- push_down_projections(ast$input, barrier_input_required(ast, required_cols), ast$group_cols)
      ast
    },
    "rename" = , "distinct" = , "slice" = {
      ast$input <- push_down_projections(ast$input, barrier_input_required(ast, required_cols), group_cols)
      ast
    },
    {
      if (!is.null(ast$input)) {
        ast$input <- push_down_projections(ast$input, required_cols, group_cols)
      }
      ast
    }
  )
}

# -----------------------------------------------------------------------------
# Pass 2: Mutate Fusion
# -----------------------------------------------------------------------------

# Fuse consecutive mutate nodes when safe
fuse_mutates <- function(ast) {
  if (is.null(ast)) return(NULL)

  if (ast$type == "join") {
    ast$left <- fuse_mutates(ast$left)
    ast$right <- fuse_mutates(ast$right)
    return(ast)
  }

  if (ast$type != "mutate") {
    if (!is.null(ast$input)) {
      ast$input <- fuse_mutates(ast$input)
    }
    return(ast)
  }

  ast$input <- fuse_mutates(ast$input)

  if (!is.null(ast$input) && ast$input$type == "mutate") {
    combined <- try_fuse_mutate_pair(ast$input, ast)
    if (!is.null(combined)) {
      return(combined)
    }
  }

  ast
}

# Does a mutate node hold a vector-literal expression?
mutate_has_vector_literal <- function(node) {
  any(vapply(node$expressions, function(e) identical(e$ir$kind, "vec"), logical(1)))
}

# Does `ir` (an IR node or a list of them) hold a rowwise aggregate that checks
# the rows it sees (check_rowwise_flags()): an integer sum()/min()/max()
# (overflow, all-NA and zero-row checks change dplyr's type) or a double
# min()/max() (base R's warnings)? dplyr computes it on every row its verb gets,
# so no filter may move below a mutate holding one, or merge with the filters
# under one that holds one.
ir_has_rw_flag_agg <- function(ir) {
  if (!is.list(ir)) {
    return(FALSE)
  }
  if (inherits(ir, "cuplyr_ir")) {
    if (!identical(ir$kind, "call")) {
      return(FALSE)
    }
    if (identical(ir$op, "rw_agg_i32") ||
        (identical(ir$op, "rw_agg_f64") && isTRUE(ir$meta$fn %in% c("min", "max")))) {
      return(TRUE)
    }
    return(ir_has_rw_flag_agg(ir$args))
  }
  any(vapply(ir, ir_has_rw_flag_agg, logical(1)))
}

# Does a mutate node hold a checked integer expression? dplyr evaluates it on
# every row its verb gets and warns on overflow, so no filter may move below it
# and it may not be pruned as dead.
mutate_has_checked_int <- function(node) {
  any(vapply(.subset2(node, "expressions"), record_checked_int, logical(1)))
}

pred_checked_int <- function(pred) record_checked_int(pred)

# The fused node of two consecutive mutates (`lower` is evaluated first), or NULL
try_fuse_mutate_pair <- function(lower, upper) {
  combined_exprs <- c(lower$expressions, upper$expressions)

  if (length(combined_exprs) > 8) {
    return(NULL)
  }

  # Nothing is reordered: lower_mutate() binds each expression against the
  # columns as the earlier ones left them, so overwrites fuse correctly.
  lower_outputs <- vapply(lower$expressions, `[[`, character(1), "output_col")
  upper_inputs <- unique(unlist(lapply(upper$expressions, `[[`, "input_cols")))

  # Intermediate columns: lower outputs the upper reads
  if (length(opt_intersect(upper_inputs, lower_outputs)) > 4) {
    return(NULL)
  }

  ast_mutate(lower$input, combined_exprs)
}

# -----------------------------------------------------------------------------
# Pass 3: Dead Column Pruning
# -----------------------------------------------------------------------------

# Drop mutate expressions whose output nothing reads (and mutates left empty).
# Arguments as for push_down_projections().
prune_dead_columns <- function(ast, required_cols = NULL, group_cols = character()) {
  if (is.null(ast)) return(NULL)

  if (is.null(required_cols)) {
    required_cols <- infer_schema_memo(ast)$names
  }

  # (as in push_down_projections())
  if (length(group_cols) > 0L) required_cols <- opt_union(required_cols, group_cols)

  switch(ast$type,
    "source" = {
      ast
    },
    "filter" = {
      pred_cols <- node_field_union(.subset2(ast, "predicates"), "cols")
      needed <- opt_union(required_cols, pred_cols)
      ast$input <- prune_dead_columns(ast$input, needed, group_cols)
      ast
    },
    "mutate" = {
      exprs <- ast$expressions
      if (length(exprs) == 0) {
        return(prune_dead_columns(ast$input, required_cols, group_cols))
      }

      required <- required_cols
      keep <- logical(length(exprs))

      for (i in rev(seq_along(exprs))) {
        expr <- exprs[[i]]
        # Kept even when dead: dplyr checks a vector's length regardless of use
        if (identical(expr$ir$kind, "vec")) {
          keep[i] <- TRUE
        }
        # Likewise the warning of a checked integer expression or a rowwise
        # min()/max(). The inputs stay required.
        if ((record_checked_int(expr) || ir_has_rw_flag_agg(expr$ir)) &&
              !isTRUE(.optimizer_opts$prune_unread)) {
          keep[i] <- TRUE
          required <- opt_union(required, expr$input_cols)
        }
        if (expr$output_col %in% required) {
          keep[i] <- TRUE
          # The name stays required: an earlier writer of it may be the one that
          # CREATES the column, and new columns are appended in order of first
          # writing. Dropping that writer would move the column while the
          # result is still named by the unoptimized schema. The cost: dead
          # overwrites are computed (`mutate(a = x) |> mutate(a = y)`).
          required <- opt_union(required, expr$input_cols)
        }
      }

      if (!any(keep)) {
        return(prune_dead_columns(ast$input, required, group_cols))
      }

      ast$expressions <- exprs[keep]
      ast$input <- prune_dead_columns(ast$input, required, group_cols)
      ast
    },
    "summarise" = {
      ast$input <- prune_dead_columns(ast$input, barrier_input_required(ast, required_cols), ast$groups)
      ast
    },
    "select" = {
      if (!is.null(ast$positions)) {
        ast$input <- prune_dead_columns(ast$input, NULL, group_cols)
        return(ast)
      }
      keep <- opt_intersect(ast$columns, required_cols)
      if (length(keep) == 0) {
        keep <- ast$columns
      }
      ast$columns <- keep
      ast$input <- prune_dead_columns(ast$input, keep, group_cols)
      ast
    },
    "join" = {
      if (ast$join_type %in% c("semi", "anti")) {
        left_needed <- opt_union(required_cols, ast$by$left)
        right_needed <- unique(ast$by$right)
      } else {
        needed <- join_side_requirements(ast, required_cols)
        left_needed <- needed$left
        right_needed <- needed$right
      }

      left_needed <- join_keep_a_column(ast, ast$left, left_needed)
      right_needed <- join_keep_a_column(ast, ast$right, right_needed)
      ast$left <- prune_dead_columns(ast$left, left_needed)
      ast$right <- prune_dead_columns(ast$right, right_needed)
      ast
    },
    "arrange" = {
      ast$input <- prune_dead_columns(ast$input, barrier_input_required(ast, required_cols), group_cols)
      ast
    },
    "reframe" = {
      ast$input <- prune_dead_columns(ast$input, infer_schema_memo(ast$input)$names)
      ast
    },
    "window" = {
      ast$input <- prune_dead_columns(ast$input, barrier_input_required(ast, required_cols), ast$group_cols)
      ast
    },
    "rename" = , "distinct" = , "slice" = {
      ast$input <- prune_dead_columns(ast$input, barrier_input_required(ast, required_cols), group_cols)
      ast
    },
    {
      if (!is.null(ast$input)) {
        ast$input <- prune_dead_columns(ast$input, required_cols, group_cols)
      }
      ast
    }
  )
}

# Columns each side of a mutating join must keep for `required_cols`: the keys,
# the source column of each required output, and the collision partner of a
# suffixed one (`v.x` would come out as `v` if the other `v` were pruned). The
# result is verified by recomputing the output names on the pruned schemas; both
# sides stay whole if they differ (e.g. double suffixes).
# The names depend on column order, so a pass that prunes a side must keep its
# schema order: `intersect(<input names>, needed)`, never `needed` itself.
join_side_requirements <- function(ast, required_cols) {
  left_schema <- infer_schema_memo(ast$left)
  right_schema <- infer_schema_memo(ast$right)
  info <- build_join_output_info(left_schema, right_schema, ast$by,
                                 suffix = ast$suffix, keep = ast$keep)
  idx <- match(opt_intersect(required_cols, info$names), info$names)
  idx <- idx[!is.na(idx)]
  is_left <- info$origin[idx] == "left"
  src <- info$source_names[idx]
  left_needed <- unique(c(ast$by$left, src[is_left]))
  right_needed <- unique(c(ast$by$right, src[!is_left]))

  renamed <- info$names[idx] != src
  left_needed <- unique(c(left_needed, opt_intersect(src[renamed & !is_left], left_schema$names)))
  right_needed <- unique(c(right_needed, opt_intersect(src[renamed & is_left], right_schema$names)))

  prune <- function(schema, keep) {
    k <- schema$names %in% keep
    list(names = schema$names[k], types = schema$types[k])
  }
  pinfo <- build_join_output_info(prune(left_schema, left_needed),
                                  prune(right_schema, right_needed), ast$by,
                                  suffix = ast$suffix, keep = ast$keep)
  key <- function(i) paste(i$origin, i$source_names)
  m <- match(key(info)[idx], key(pinfo))
  if (anyNA(m) || !identical(pinfo$names[m], info$names[idx])) {
    return(list(left = left_schema$names, right = right_schema$names))
  }
  list(left = left_needed, right = right_needed)
}

# Does an input chain reach a leaf ("source" and "join" have no `$input`)? Only
# a chain cut by hand (a test) does not.
input_chain_complete <- function(node) {
  if (is.null(node)) return(FALSE)
  while (!is.null(node$input)) node <- node$input
  node$type %in% c("source", "join")
}

# Keep at least one column on each side of a keyless join (`cross`, or
# `by = character()`): a zero-column table has lost the row count the join needs.
join_keep_a_column <- function(ast, side, needed) {
  if (length(needed) > 0L || !(isTRUE(ast$cross_by) || identical(ast$join_type, "cross"))) {
    return(needed)
  }
  infer_schema_memo(side)$names[1L]
}

# -----------------------------------------------------------------------------
# Pass 4: Filter Pushdown
# -----------------------------------------------------------------------------

# A predicate pushed below a join, rewritten from the join's output names
# (`v.x`, `k.y`) to the side's source names. Only IR `col` nodes are renamed.
join_source_predicate <- function(pred, info, side) {
  map <- info$source_names[info$origin == side]
  names(map) <- info$names[info$origin == side]
  rename_ir <- function(ir) {
    if (ir$kind == "col") {
      if (ir$name %in% names(map)) ir$name <- unname(map[[ir$name]])
    } else if (ir$kind == "call") {
      ir$args <- lapply(ir$args, rename_ir)
    }
    ir
  }
  pred$ir <- rename_ir(pred$ir)
  pred$cols <- ir_cols(pred$ir)
  pred
}

# Can a filter move below this mutate at all? Not when it holds a vector
# literal (tied to row positions), a rowwise aggregate's flags or a checked
# integer expression: each must see dplyr's rows.
mutate_lets_filter_through <- function(node) {
  !mutate_has_vector_literal(node) &&
    !any(vapply(.subset2(node, "expressions"), function(e) ir_has_rw_flag_agg(e$ir), logical(1))) &&
    !mutate_has_checked_int(node)
}

# Which predicates read an output of the mutate `node` (a replaced column
# included)? A logical per predicate.
preds_read_mutate_outputs <- function(preds, node) {
  outputs <- mutate_output_cols(.subset2(node, "expressions"))
  vapply(preds, function(p) length(opt_intersect(.subset2(p, "cols"), outputs)) > 0L, logical(1))
}

# One step of the pushdown: the filter over the mutate or select `input`,
# swapped, or NULL when a guard keeps the filter above. The filter moves whole
# or not at all: splitting it costs a second mask and gather. With `sink` the
# moved filter goes on through the next steps (sink_filter()).
filter_swap_below <- function(filter, input, sink = FALSE) {
  preds <- .subset2(filter, "predicates")
  if (input$type == "mutate") {
    if (!mutate_lets_filter_through(input) || any(preds_read_mutate_outputs(preds, input))) {
      return(NULL)
    }
  } else {
    # Only below a select that keeps all predicate columns by name, and not
    # below one that pruning inserted: the filter then sees only columns that
    # are read
    filter_cols <- node_field_union(preds, "cols")
    if (!is.null(input$positions) || isTRUE(input$pruned) ||
        !all(filter_cols %in% input$columns)) {
      return(NULL)
    }
  }
  moved <- ast_filter_like(filter, input$input, preds)
  input$input <- if (sink) sink_filter(moved) else moved
  input
}

# Keep moving a filter down through mutate and select nodes. The work is linear
# in the distance moved (the subtree below is not walked). It stops at anything
# else, a join included.
sink_filter <- function(node) {
  input <- .subset2(node, "input")
  input_type <- .subset2(input, "type")
  if (!identical(input_type, "mutate") && !identical(input_type, "select")) {
    return(node)
  }
  moved <- filter_swap_below(node, input, sink = TRUE)
  if (is.null(moved)) node else moved
}

# Move filters below a mutate whose outputs they do not read, below a select
# that keeps their columns, and into the inputs of a join. A moved filter is not
# revisited by the walk (it goes on upwards), so sink_filter() takes it further;
# it stops at a join, whose rules only run for a filter directly above it.
# Barriers never show up here: cross_barrier_filters() moves predicates below
# them.
push_down_filters <- function(ast) {
  if (is.null(ast)) return(NULL)

  if (ast$type == "join") {
    ast$left <- push_down_filters(ast$left)
    ast$right <- push_down_filters(ast$right)
    return(ast)
  }

  if (!is.null(ast$input)) {
    ast$input <- push_down_filters(ast$input)
  }

  if (ast$type != "filter") {
    return(ast)
  }

  input <- ast$input
  if (is.null(input)) {
    return(ast)
  }

  if (input$type == "mutate" || input$type == "select") {
    moved <- filter_swap_below(ast, input, sink = barrier_filter_pushdown())
    return(if (is.null(moved)) ast else moved)
  }

  if (input$type == "join") {
    # An all-NA logical key joined to a string/Date/factor key is checked on the
    # data when the join runs: a pushed predicate would change what it sees.
    # push_join() runs such a join at the verb, so only a hand-built plan gets
    # here. (`marker`: a `vctrs::unspecified()` key, which has no data check.)
    if (any(vapply(input$by$key_casts, function(cast) {
      isTRUE(cast$unspecified) && !isTRUE(cast$marker)
    }, logical(1)))) {
      return(ast)
    }
    if (input$join_type %in% c("semi", "anti")) {
      # The output is x's rows and columns, so the whole filter can go to x,
      # never to y. A predicate that warns by its rows stays, or it would see x
      # rows the join drops, and its siblings stay with it: dplyr evaluates all
      # predicates of one filter() on the same rows.
      if (any(vapply(ast$predicates, join_pred_row_signals, logical(1)))) {
        return(ast)
      }
      input$left <- ast_filter_like(ast, input$left, ast$predicates)
      return(input)
    }

    left_schema <- infer_schema_memo(input$left)
    right_schema <- infer_schema_memo(input$right)
    info <- build_join_output_info(left_schema, right_schema, input$by,
                                   suffix = input$suffix, keep = input$keep)

    classify_predicate <- function(pred) {
      # A merged key cast to a common type differs in type from the source
      # column the pushed predicate would read
      if (any(pred$cols %in% info$cast_keys)) return("both")
      sides <- unique(info$origin[match(pred$cols, info$names)])
      sides <- sides[!is.na(sides)]
      if (length(sides) != 1) return("both")
      sides
    }

    # (`*_preds`: renamed to the side's own names; `*_orig`: as written above
    # the join, for the ones that have to go back)
    left_preds <- list()
    right_preds <- list()
    left_orig <- list()
    right_orig <- list()
    stay_preds <- list()

    # dplyr checks `unmatched`, `relationship` and the many-to-many warning on
    # the FULL inputs. The check then runs on the unfiltered inputs' keys
    # (join_side_key_plan()), the join on the filtered inputs. A cross join with a
    # stated check has no key to read it from: nothing moves.
    needs_check <- join_needs_check(input)
    if (needs_check && isTRUE(input$cross_by)) {
      return(ast)
    }
    # `multiple` = first/last/any and closest() pick among ALL of an x row's y
    # matches, so y must not be filtered first.
    right_push_ok <- !(input$join_type %in% c("inner", "left", "right") &&
                         !identical(input$multiple, "all")) &&
      !any(input$by$filter != "none")

    for (pred in ast$predicates) {
      side <- classify_predicate(pred)
      # A predicate that warns by its rows may only go where every row reaches
      # the output: the left input of a left join, the right of a right join.
      checked <- join_pred_row_signals(pred)
      if (side == "left" && input$join_type %in% c("inner", "left", "cross") &&
          (!checked || input$join_type == "left")) {
        left_preds <- c(left_preds, list(join_source_predicate(pred, info, "left")))
        left_orig <- c(left_orig, list(pred))
      } else if (side == "right" && input$join_type %in% c("inner", "right", "cross") &&
                 right_push_ok && (!checked || input$join_type == "right")) {
        right_preds <- c(right_preds, list(join_source_predicate(pred, info, "right")))
        right_orig <- c(right_orig, list(pred))
      } else {
        stay_preds <- c(stay_preds, list(pred))
      }
    }

    # The check makes a receiving side run twice: a side whose warnings would
    # repeat keeps its predicates above.
    check <- NULL
    if (needs_check) {
      check <- .subset2(input, "check")
      fresh <- is.null(check)
      if (fresh) {
        check <- list(left = NULL, right = NULL, relationship = input$relationship,
                      unmatched = input$unmatched)
      }
      for (side in c("left", "right")) {
        preds <- if (side == "left") left_preds else right_preds
        if (length(preds) == 0L) next
        # (a check plan from an earlier push was vetted then)
        plan <- .subset2(check, side)
        if (is.null(plan)) {
          plan <- join_side_key_plan(input, side)
        }
        if (is.null(plan)) {
          stay_preds <- c(stay_preds, if (side == "left") left_orig else right_orig)
          if (side == "left") left_preds <- list() else right_preds <- list()
        } else {
          check[side] <- list(plan)
        }
      }
    }

    # A predicate that warns by its rows and stays above keeps its siblings there
    if (any(vapply(stay_preds, join_pred_row_signals, logical(1)))) {
      return(ast)
    }

    if (length(left_preds) == 0L && length(right_preds) == 0L) {
      return(ast)
    }

    if (length(left_preds) > 0) {
      input$left <- ast_filter_like(ast, input$left, left_preds)
    }
    if (length(right_preds) > 0) {
      input$right <- ast_filter_like(ast, input$right, right_preds)
    }
    if (needs_check) {
      # the node itself checks nothing any more (see lower_join())
      input$check <- check
      input$relationship <- "many-to-many"
      input$unmatched <- "drop"
    }

    if (length(stay_preds) == 0) {
      return(input)
    }

    ast$predicates <- stay_preds
    ast$input <- input
    return(ast)
  }

  ast
}

# Does a join check something dplyr evaluates on the keys of the full inputs: the
# many-to-many warning of a default relationship, a stated relationship, or
# `unmatched = "error"`? A node whose filters were already pushed holds `check`.
join_needs_check <- function(node) {
  if (!(.subset2(node, "join_type") %in% c("inner", "left", "right"))) {
    return(FALSE)
  }
  relationship <- .subset2(node, "relationship")
  !is.null(.subset2(node, "check")) ||
    (is.null(relationship) && identical(.subset2(node, "multiple"), "all")) ||
    any(.subset2(node, "unmatched") == "error") ||
    any(relationship %in% c("one-to-one", "one-to-many", "many-to-one"))
}

# The key-only plan of one side of a join for its check, optimized on its own (a
# parquet scan reads only those columns). NULL when the side can't run a second
# time: every step on the way must signal nothing at lowering, and a parquet
# read must not round a value (its precision warning).
join_side_key_plan <- function(join, side) {
  plan <- .subset2(join, side)
  node <- plan
  while (!identical(.subset2(node, "type"), "source")) {
    if (is.null(node) || !join_step_rereadable(node)) return(NULL)
    node <- .subset2(node, "input")
  }
  keys <- unique.default(.subset2(.subset2(join, "by"), side))
  schema <- infer_schema_memo(plan)
  if (anyDuplicated(schema$names) > 0L || !all(keys %in% schema$names)) return(NULL)
  key_plan <- optimize_with_barriers(ast_select(plan, keys))
  node <- key_plan
  while (!identical(.subset2(node, "type"), "source")) {
    node <- .subset2(node, "input")
    if (is.null(node)) return(NULL)
  }
  scan <- .subset2(node, "scan")
  if (!is.null(scan) && scan_read_may_signal(scan)) return(NULL)
  key_plan
}

# Does lowering this step signal nothing (see join_side_key_plan())?
join_step_rereadable <- function(node) {
  switch(.subset2(node, "type"),
    select = , rename = TRUE,
    filter = !isTRUE(.subset2(node, "rowwise")) &&
      !any(vapply(.subset2(node, "predicates"), join_record_signals, logical(1))),
    mutate = !any(vapply(.subset2(node, "expressions"), join_record_signals, logical(1))),
    FALSE
  )
}

# Does a predicate warn or error by the rows it is evaluated on: a checked
# integer, a rowwise flag aggregate, as.POSIXct() of a Date (out of range)? Such a
# predicate must see the rows dplyr shows it.
join_pred_row_signals <- function(pred) {
  ir <- .subset2(pred, "ir")
  record_checked_int(pred) || ir_has_rw_flag_agg(ir) || ir_has_op(ir, "as_posixct")
}

# Does a predicate or mutate expression signal a condition when it is lowered:
# the above, or a vector literal (its upload and size error)?
join_record_signals <- function(record) {
  join_pred_row_signals(record) || identical(.subset2(.subset2(record, "ir"), "kind"), "vec")
}

# Does the IR (a node or a list of them) hold a call of `op`?
ir_has_op <- function(ir, op) {
  if (!is.list(ir)) {
    return(FALSE)
  }
  if (inherits(ir, "cuplyr_ir")) {
    if (!identical(ir$kind, "call")) {
      return(FALSE)
    }
    return(identical(ir$op, op) || ir_has_op(ir$args, op))
  }
  any(vapply(ir, ir_has_op, logical(1), op = op))
}

# -----------------------------------------------------------------------------
# Pass 4b: Filter crossing a barrier
# -----------------------------------------------------------------------------

# The barriers a filter can cross. Not distinct(): at 1e6 rows the move gained
# nothing, and it lost when the filter keeps every row.
barrier_crossing_types <- c("arrange", "rename", "summarise", "window")

# Types whose equality is exact: a key of one of them is constant on its group
# (a double is not: 0 and -0 share a group but `1/k` tells them apart)
barrier_exact_types <- c("INT32", "INT64", "BOOL8", "STRING", "TIMESTAMP_DAYS",
                         "TIMESTAMP_MICROSECONDS", "DICTIONARY32")

# Does an IR read only what `ir_cols()` reports: columns, literals without
# `reads`, and calls whose `meta` is plain values (a window call's `order_by`
# could name a column)?
ir_is_plain <- function(ir) {
  switch(.subset2(ir, "kind"),
    col = TRUE,
    lit = is.null(.subset2(ir, "reads")),
    call = !any(vapply(.subset2(ir, "meta"), is.list, logical(1))) &&
      all(vapply(.subset2(ir, "args"), ir_is_plain, logical(1))),
    FALSE
  )
}

# Does a key predicate cross a summarise or window? It must read at least one
# column, only keys the node does not recompute, of an exact type in `schema`,
# and signal nothing by its rows. It is then constant on every group, so it
# selects the same rows before and after the step.
key_predicate_crosses <- function(pred, keys, recomputed, schema) {
  cols <- .subset2(pred, "cols")
  length(cols) > 0L && all(cols %in% keys) && !any(cols %in% recomputed) &&
    all(schema$types[match(cols, schema$names)] %in% barrier_exact_types) &&
    ir_is_plain(.subset2(pred, "ir")) && !join_pred_row_signals(pred)
}

# Which predicates of `filter` cross `barrier` (a logical per predicate)? All
# for an arrange, the plain ones for a rename, key predicates for a summarise or
# window. A rowwise filter stays. If a predicate that stays above warns by its
# rows, nothing moves: dplyr evaluates one filter() on the same rows.
barrier_crossing_mask <- function(filter, barrier) {
  preds <- .subset2(filter, "predicates")
  none <- rep(FALSE, length(preds))
  if (isTRUE(.subset2(filter, "rowwise"))) return(none)

  type <- .subset2(barrier, "type")
  if (type == "arrange") {
    return(rep(TRUE, length(preds)))
  }
  if (type == "rename") {
    if (!is.null(.subset2(barrier, "positions"))) return(none)
    ok <- vapply(preds, function(p) ir_is_plain(.subset2(p, "ir")), logical(1))
  } else {
    schema <- infer_schema_memo(barrier)
    if (anyDuplicated(schema$names) > 0L) return(none)
    if (type == "summarise") {
      keys <- .subset2(barrier, "groups")
      aggs <- .subset2(barrier, "aggregations")
      fns <- vapply(aggs, function(a) .subset2(a, "fn"), character(1))
      if (length(keys) == 0L || any(fns %in% c("min", "max", "quantile")) ||
          any(vapply(aggs, function(a) isTRUE(.subset2(a, "identity")), logical(1)))) {
        return(none)
      }
      recomputed <- vapply(aggs, function(a) .subset2(a, "output_col"), character(1))
    } else {
      keys <- .subset2(barrier, "group_cols")
      specs <- .subset2(barrier, "specs")
      if (length(keys) == 0L || !is.null(.subset2(barrier, "minmax_warn")) ||
          !is.null(.subset2(barrier, "narm_warn"))) {
        return(none)
      }
      for (spec in specs) {
        fn <- .subset2(spec, "fn")
        if (fn %in% c("min", "max", "quantile")) return(none)
        # (an integer cumsum() warns on overflow, in a group the filter drops too)
        if (fn == "cumsum") {
          below <- infer_schema_memo(.subset2(barrier, "input"))
          value_type <- below$types[match(.subset2(spec, "value_col"), below$names)]
          if (length(value_type) != 1L || is.na(value_type) || value_type %in% c("INT32", "BOOL8")) {
            return(none)
          }
        }
      }
      recomputed <- vapply(specs, function(s) .subset2(s, "output_col"), character(1))
    }
    ok <- vapply(preds, key_predicate_crosses, logical(1),
                 keys = keys, recomputed = recomputed, schema = schema)
  }
  if (!all(ok) && any(vapply(preds[!ok], join_pred_row_signals, logical(1)))) return(none)
  ok
}

# The predicate as it reads below a rename: column names mapped new -> old in one
# lookup (a swap works). The checked-integer cell keeps its own copy of the IR and
# schema, so record_checked_int() answers the same later.
rename_predicate_below <- function(pred, barrier) {
  new_names <- .subset2(barrier, "new_names")
  old_names <- .subset2(barrier, "old_names")
  back <- function(ir) {
    if (ir$kind == "col") {
      hit <- match(ir$name, new_names)
      if (!is.na(hit)) ir$name <- old_names[[hit]]
    } else if (ir$kind == "call") {
      ir$args <- lapply(ir$args, back)
    }
    ir
  }
  pred$ir <- back(pred$ir)
  pred$cols <- ir_cols(pred$ir)
  pred
}

# The barriers whose own work shrinks enough with the rows to pay for a filter
# split in two over a mutate (1.25x at 1e6 rows with a 10% predicate). A rename
# costs nothing, and a summarise() lost (0.96x): its aggregation costs less than
# the second filter pass.
barrier_split_types <- c("arrange", "window")

# Is `node` the select projection pushdown put on a stub (by name)?
is_pruning_select <- function(node) {
  identical(.subset2(node, "type"), "select") && isTRUE(.subset2(node, "pruned")) &&
    is.null(.subset2(node, "positions"))
}

# Which predicates of `filter`, on the mutate `node` that sits on the stub, go
# below `barrier`? Those that read no output of the mutate and cross the barrier,
# unless a predicate that stays above warns by its rows. A logical per predicate.
split_crossing_mask <- function(filter, node, barrier) {
  preds <- .subset2(filter, "predicates")
  none <- rep(FALSE, length(preds))
  if (!mutate_lets_filter_through(node)) return(none)
  mask <- !preds_read_mutate_outputs(preds, node) & barrier_crossing_mask(filter, barrier)
  if (any(mask) && !all(mask) && any(vapply(preds[!mask], join_pred_row_signals, logical(1)))) {
    return(none)
  }
  mask
}

# After a crossing the barrier may have to deliver less: a column only a moved
# predicate read is read below the barrier now. When the filters left at the
# bottom sit under a select by name, the pruning select on the stub (made or
# narrowed here) keeps what that select and those filters read, so
# segment_stub_requirement() asks for no more. A select left directly on it with
# the same columns is dropped. `chain`: the segment's nodes, top first, without
# the stub.
narrow_stub_select <- function(chain, stub) {
  n <- length(chain)
  if (n == 0L) return(chain)
  has_pruned <- is_pruning_select(chain[[n]])
  i <- if (has_pruned) n - 1L else n
  read <- character()
  while (i >= 1L && identical(.subset2(chain[[i]], "type"), "filter")) {
    read <- opt_union(read, node_field_union(.subset2(chain[[i]], "predicates"), "cols"))
    i <- i - 1L
  }
  if (i < 1L) return(chain)
  top <- chain[[i]]
  if (!identical(.subset2(top, "type"), "select") || !is.null(.subset2(top, "positions"))) {
    return(chain)
  }
  have <- if (has_pruned) .subset2(chain[[n]], "columns") else stub$schema$names
  if (anyDuplicated(have) > 0L) return(chain)
  keep <- opt_intersect(have, opt_union(.subset2(top, "columns"), read))
  if (length(keep) == 0L || length(keep) == length(have)) return(chain)
  if (has_pruned) {
    chain[[n]]$columns <- keep
  } else {
    chain[[n + 1L]] <- ast_select(stub, keep, pruned = TRUE)
    n <- n + 1L
  }
  if (i == n - 1L && identical(.subset2(top, "columns"), keep)) chain <- chain[-i]
  chain
}

# Move the predicates at a segment's bottom that commute with its barrier below
# it (barrier_crossing_mask()), renamed for a rename. Repeated while the new
# bottom is a filter that moved completely, so a stack of filters keeps its
# order. A filter on a mutate whose outputs some of its predicates read (a
# grouped window mutate is window -> mutate -> select) is split for the
# `barrier_split_types`: the only place a filter is split.
# Returns NULL when nothing moves, else `list(segment, filters)`: the segment
# without what moved, and the filters for the barrier's input, lowest first,
# each `list(like, predicates)` for ast_filter_like().
cross_barrier_filters <- function(segment, barrier) {
  chain <- list()
  node <- segment
  while (!identical(.subset2(node, "type"), "source")) {
    chain[[length(chain) + 1L]] <- node
    node <- .subset2(node, "input")
    if (is.null(node)) return(NULL)
  }
  stub <- node
  barrier_type <- .subset2(barrier, "type")

  filters <- list()
  repeat {
    n <- length(chain)
    # (the bottom node, above the pruning select if there is one)
    k <- if (n >= 2L && is_pruning_select(chain[[n]])) n - 1L else n
    if (k == 0L) break
    bottom_type <- .subset2(chain[[k]], "type")
    if (identical(bottom_type, "filter")) {
      filter <- chain[[k]]
      mask <- barrier_crossing_mask(filter, barrier)
    } else if (identical(bottom_type, "mutate") && k >= 2L &&
               identical(.subset2(chain[[k - 1L]], "type"), "filter") &&
               barrier_type %in% barrier_split_types) {
      k <- k - 1L
      filter <- chain[[k]]
      mask <- split_crossing_mask(filter, chain[[k + 1L]], barrier)
    } else {
      break
    }
    if (!any(mask)) break
    preds <- .subset2(filter, "predicates")[mask]
    if (identical(barrier_type, "rename")) {
      preds <- lapply(preds, rename_predicate_below, barrier = barrier)
    }
    filters[[length(filters) + 1L]] <- list(like = filter, predicates = preds)
    if (all(mask)) {
      chain <- chain[-k]
      # (a filter above a mutate is the last: what is above it is above the mutate too)
      if (!identical(bottom_type, "filter")) break
    } else {
      filter$predicates <- .subset2(filter, "predicates")[!mask]
      chain[[k]] <- filter
      break
    }
  }
  if (length(filters) == 0L) return(NULL)

  chain <- narrow_stub_select(chain, stub)
  below <- stub
  for (i in rev(seq_along(chain))) {
    node <- chain[[i]]
    node$input <- below
    below <- node
  }
  list(segment = below, filters = filters)
}

# -----------------------------------------------------------------------------
# Pass 5: Filter Reordering
# -----------------------------------------------------------------------------

# Merge consecutive filters, predicates ordered by estimated cost (cheapest first)
reorder_filters <- function(ast) {
  if (is.null(ast)) return(NULL)

  if (ast$type == "join") {
    ast$left <- reorder_filters(ast$left)
    ast$right <- reorder_filters(ast$right)
    return(ast)
  }

  if (ast$type != "filter") {
    if (!is.null(ast$input)) {
      ast$input <- reorder_filters(ast$input)
    }
    return(ast)
  }

  # Collect the filter chain. A node holding a checked integer predicate ends the
  # group: it sees only the rows the filters below it keep, so it may absorb the
  # filters above it but not those below.
  filters <- list()
  current <- ast
  grouped <- isTRUE(.subset2(ast, "grouped"))
  rowwise <- isTRUE(.subset2(ast, "rowwise"))

  # (grouped and ungrouped filters are not merged: a parquet scan can take the
  # ungrouped one's predicates. A rowwise one keeps its own node, so that the
  # plan text can mark it.)
  while (!is.null(current) && current$type == "filter" &&
         identical(isTRUE(.subset2(current, "grouped")), grouped) &&
         identical(isTRUE(.subset2(current, "rowwise")), rowwise)) {
    filters <- c(filters, list(current$predicates))
    checked_here <- any(vapply(current$predicates, pred_checked_int, logical(1)))
    current <- current$input
    if (checked_here) break
  }

  if (length(filters) <= 1) {
    ast$input <- reorder_filters(ast$input)
    return(ast)
  }

  all_preds <- unlist(filters, recursive = FALSE)

  # A rowwise aggregate's flags must see only the rows the filters below it keep:
  # leave this node, merge what is under it.
  if (any(vapply(all_preds, function(p) ir_has_rw_flag_agg(p$ir), logical(1)))) {
    ast$input <- reorder_filters(ast$input)
    return(ast)
  }

  # Safety check: don't reorder non-deterministic predicates
  safe_to_reorder <- all(vapply(all_preds, function(p) {
    isTRUE(p$is_deterministic)
  }, logical(1)))

  if (safe_to_reorder) {
    costs <- vapply(all_preds, `[[`, integer(1), "estimated_cost")
    all_preds <- all_preds[order(costs)]
  }

  result <- ast_filter_like(ast, current, all_preds)
  result$input <- reorder_filters(result$input)
  result
}
