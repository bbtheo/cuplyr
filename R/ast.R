# Query plans as abstract syntax trees: the node constructors, the predicate and
# expression records, and schema inference. Each verb builds one node; push_op()
# (R/execute.R) runs it at once (eager) or keeps it for compute()/collect() (lazy).

# A node: `type`, `input` (NULL for a source) and the fields in `...`.
ast_node <- function(type, ..., input = NULL) {
  node <- list(
    type = type,
    input = input,
    ...
  )
  # (kept ready: built on every verb call)
  class(node) <- ast_node_classes[[type]] %||% c(paste0("ast_", type), "ast_node")
  node
}

ast_node_classes <- lapply(
  stats::setNames(nm = c("source", "filter", "mutate", "select", "arrange", "summarise", "rename",
                         "window", "slice", "distinct", "join", "barrier", "reframe")),
  function(type) c(paste0("ast_", type), "ast_node")
)

# -----------------------------------------------------------------------------
# Node Type Constructors
# -----------------------------------------------------------------------------

# A leaf: a table on the GPU (`source_ptr`), a parquet or CSV file read when the
# plan runs (`scan`, R/io.R), the result of a CPU step (`origin`, its history as
# plain text for explain(): plan_origin()), or a stub for a plan the run lowers
# once (`shared`, its id: plan_share()). The last three fields exist only when set.
ast_source <- function(schema, source_ptr = NULL, scan = NULL, origin = NULL, shared = NULL) {
  if (is.null(scan) && is.null(origin) && is.null(shared)) {
    return(ast_node("source", schema = schema, source_ptr = source_ptr, input = NULL))
  }
  node <- ast_node("source", schema = schema, source_ptr = source_ptr, input = NULL)
  if (!is.null(scan)) node$scan <- scan
  if (!is.null(origin)) node$origin <- origin
  if (!is.null(shared)) node$shared <- shared
  node
}

# `grouped`: TRUE for a filter() on a grouped or rowwise table or with `.by`:
# nothing of it is pushed into a parquet scan (R/pushdown.R). `rowwise` (then
# `grouped` is TRUE too) is only read by the plan text and exists only when TRUE.
ast_filter <- function(input, predicates, grouped = FALSE, rowwise = FALSE) {
  node <- ast_node("filter", input = input, predicates = predicates, grouped = grouped)
  if (isTRUE(rowwise)) node$rowwise <- TRUE
  node
}

# A filter of `predicates` over `input` with the `grouped`/`rowwise` marks of the
# filter node `like` (the optimizer moving or splitting a filter)
ast_filter_like <- function(like, input, predicates) {
  ast_filter(input, predicates, grouped = isTRUE(.subset2(like, "grouped")),
             rowwise = isTRUE(.subset2(like, "rowwise")))
}

ast_mutate <- function(input, expressions) {
  ast_node("mutate", input = input, expressions = expressions)
}

# Keep `columns`. `positions` (integer, in `input`'s schema) replaces the names when
# the input has duplicated ones; such a node is an optimizer barrier and never pruned
# through. `pruned = TRUE` (the field exists only then) marks a select the optimizer
# inserted to drop columns nothing reads: push_down_filters() leaves a filter above
# it, as moving the filter below would undo the pruning.
ast_select <- function(input, columns, positions = NULL, pruned = FALSE) {
  node <- ast_node("select", input = input, columns = columns, positions = positions)
  if (isTRUE(pruned)) node$pruned <- TRUE
  node
}

# `sort_specs`: list(col_name, descending) each; `groups`: the group columns of a
# `.by_group = TRUE` call.
ast_arrange <- function(input, sort_specs, groups = character()) {
  ast_node("arrange", input = input, sort_specs = sort_specs, groups = groups)
}

# @param groups The columns this node aggregates by, whatever `.groups` says
# @param result_groups The group columns of the result (resolve_summarise_groups()),
#   read by propagate_groups()
# @param on_sum_overflow When an integer/logical sum() leaves R's integer range:
#   "double" gives a FLOAT64 column, as dplyr does (eager: the schema is reconciled
#   from the result); "error" raises `cuplyr_error_sum_overflow` (a lazy plan
#   declared INT32; only a sum of a logical is planned that way)
# @param group_order "keys" sorts the groups by key, NA last (dplyr's group_by()
#   order); "first" orders them by first appearance (dplyr's `.by` order)
ast_summarise <- function(input, aggregations, groups, result_groups = character(),
                          on_sum_overflow = "error", group_order = "keys") {
  ast_node("summarise", input = input, aggregations = aggregations, groups = groups,
            result_groups = result_groups, on_sum_overflow = on_sum_overflow,
            group_order = group_order)
}

# The long step of a native reframe() (R/reframe.R): turns the wide
# one-row-per-group table `input` into `k` rows per group.
# @param outputs The output columns in order, each `list(name, kind, ...)`: "rep"
#   (`src`, one wide column, every row repeated k times: the keys and size-1
#   results), "interleave" (`src`, k wide columns interleaved row by row) or
#   "literal" (`value`, an R vector of length 1 or k, tiled)
# @param first_k_name Name of the first output of size `k` (NA when `k == 1`): the
#   column in dplyr's "Can't recycle" error for an empty table
ast_reframe <- function(input, outputs, k, first_k_name = NA_character_) {
  ast_node("reframe", input = input, outputs = outputs, k = k, first_k_name = first_k_name)
}

# collapse(): an optimization fence
ast_barrier <- function(input) {
  ast_node("barrier", input = input)
}

# Dedup on `key_cols`, in the order the `.keep_all = FALSE` output has (group columns
# first); computed keys are already an ast_mutate below this node. `key_positions`
# replaces the names when the input has duplicated ones.
ast_distinct <- function(input, key_cols, keep_all = FALSE, key_positions = NULL) {
  ast_node("distinct", input = input, key_cols = key_cols, keep_all = keep_all,
           key_positions = key_positions)
}

# The whole slice family in one node: they all select rows of one input, most with
# the same `n`/`prop` sizing. slice_sample() has no node (R/slice.R).
# @param mode "head", "tail", "index", "rank", "rank_grouped" or "bracket" (tibble's
#   `x[i, ]`: NA and out-of-range subscripts give NA rows)
# @param amount,is_prop The user's `n` or `prop`, resolved against the row count
#   when the node is lowered (compute_slice_size() in C++)
# @param raw_indices "index"/"bracket": the unresolved subscript (0, NA, negative,
#   out-of-range values included), as only the row count can resolve it
# @param rows_resolved,bracket_arg,bracket_call "bracket": TRUE when `raw_indices`
#   already are 1-based positions (NA: an all-NA row); else the subscript expression
#   and the `[` call, which label an error of the resolution
# @param order_col "rank"/"rank_grouped": the column to rank by. `order_is_temp`:
#   it was added by an ast_mutate below for a computed `order_by` and must not
#   appear in the output
# @param top_k TRUE on a "rank" node the optimizer made from `arrange(x) |> head(n)`
#   (rewrite_slice_over_arrange())
# @param group_cols,by_first "rank_grouped": the grouping columns, and whether the
#   groups come out by first appearance (`by`) or sorted by key (group_by())
ast_slice <- function(input, mode, amount = NULL, is_prop = NULL,
                      raw_indices = NULL, order_col = NULL,
                      order_is_temp = FALSE, descending = NULL,
                      with_ties = NULL, na_rm = NULL,
                      bracket_arg = NULL, bracket_call = NULL,
                      rows_resolved = FALSE, top_k = FALSE,
                      group_cols = NULL, by_first = FALSE) {
  ast_node("slice", input = input, mode = mode, amount = amount, is_prop = is_prop,
           raw_indices = raw_indices, order_col = order_col,
           order_is_temp = order_is_temp, descending = descending,
           with_ties = with_ties, na_rm = na_rm,
           bracket_arg = bracket_arg, bracket_call = bracket_call,
           rows_resolved = rows_resolved, top_k = top_k,
           group_cols = group_cols, by_first = by_first)
}

# Evaluates every window_spec() of `specs` (R/window.R) on `input`'s rows and appends
# one column per spec (temp names: it never replaces a column).
# @param on_sum_overflow When an integer/logical window sum() (declared INT32) leaves
#   R's integer range: "error" raises `cuplyr_error_sum_overflow` (an eager verb
#   reruns the call on the CPU); "double" gives a FLOAT64 column, for a consumer that
#   reads the real type (a lazy filter()'s predicate). A spec's own field overrides it.
# @param minmax_warn NULL, or dplyr's prepared warning of a min()/max() call whose verb
#   could not know the row count (minmax_win_lazy_prep()): lowering signals it for an
#   input with no rows, or on every run when it is `always`
# @param narm_warn NULL, or what lowering needs for dplyr's warning of a min()/max()
#   with `na.rm = TRUE` over a group with no value left (narm_warn_plan())
ast_window <- function(input, specs, group_cols = character(),
                       on_sum_overflow = "error", minmax_warn = NULL, narm_warn = NULL) {
  node <- ast_node("window", input = input, specs = specs, group_cols = group_cols,
                   on_sum_overflow = on_sum_overflow)
  if (!is.null(minmax_warn)) {
    node$minmax_warn <- minmax_warn
  }
  if (!is.null(narm_warn)) {
    node$narm_warn <- narm_warn
  }
  node
}

# Schema only: `old_names[i]` of the input becomes `new_names[i]`. Lowering does no
# GPU work, since names live in the R-side schema and not on the cudf table.
# An optimizer barrier; a filter directly above it still crosses it
# (cross_barrier_filters()), and barrier_input_required() maps the names back.
# `positions` replaces `old_names` when the input has duplicated names; such a node is
# never pruned through.
ast_rename <- function(input, old_names, new_names, positions = NULL) {
  ast_node("rename", input = input, old_names = old_names, new_names = new_names,
           positions = positions)
}

# @param type "inner", "left", "right", "full", "semi", "anti" or "cross"
# @param by `list(left, right, op, filter)` from parse_join_by()
# @param multiple,unmatched,relationship Applied and checked when the join runs
#   (check_join_cardinality())
# @param cross_by TRUE for dplyr's deprecated `by = character()` spelling (`by` is then
#   the empty spec: lower_cross_by_join())
# @param left_ptr,right_ptr The table each side's leaves fall back to at lowering
#   (push_join()). The fields exist only for a side that has one: a lazy join result
#   and a lazy file scan have none.
ast_join <- function(type, left, right, by, keep = FALSE,
                     suffix = c(".x", ".y"), na_matches = "na",
                     multiple = "all", unmatched = "drop", relationship = NULL,
                     cross_by = FALSE, left_ptr = NULL, right_ptr = NULL) {
  node <- ast_node("join", left = left, right = right, join_type = type, by = by,
                   keep = keep, suffix = suffix, na_matches = na_matches,
                   multiple = multiple, unmatched = unmatched, relationship = relationship,
                   cross_by = cross_by)
  if (!is.null(left_ptr)) node$left_ptr <- left_ptr
  if (!is.null(right_ptr)) node$right_ptr <- right_ptr
  node
}

# -----------------------------------------------------------------------------
# Predicate and Expression Structures
# -----------------------------------------------------------------------------

# A filter predicate: its IR (R/ir.R), bound against `schema`, with the columns it
# reads cached for the optimizer.
make_predicate <- function(ir, schema) {
  list(
    ir = ir,
    cols = ir_cols(ir),
    estimated_cost = ir_cost(ir),
    is_deterministic = TRUE,
    na_sensitive = TRUE,
    checked_int = new_checked_int_cell(ir, schema)
  )
}

# Whether a predicate or expression holds an integer `+`, `-` or `*` that is checked
# for overflow (ir_has_checked_int()), worked out the first time it is asked for: only
# the optimizer asks, and an eager node never reaches it. dplyr evaluates such an
# expression on every row its verb gets and warns, so no filter may move below it and
# it is never pruned. The cell is not a logical: read it with record_checked_int().
new_checked_int_cell <- function(ir, schema) {
  cell <- new.env(hash = FALSE, parent = emptyenv())
  cell$ir <- ir
  cell$schema <- schema
  cell
}

# TRUE iff `record` (make_predicate(), make_mutate_expr()) holds a checked integer node
record_checked_int <- function(record) {
  cell <- .subset2(record, "checked_int")
  if (!is.environment(cell)) {
    return(isTRUE(cell))
  }
  flag <- cell[["flag"]]
  if (is.null(flag)) {
    flag <- ir_has_checked_int(cell[["ir"]], cell[["schema"]])
    cell[["flag"]] <- flag
  }
  flag
}

# A mutate expression: its IR and, cached for the optimizer, the columns it reads and
# its output type under `schema`.
make_mutate_expr <- function(output_col, ir, schema) {
  list(
    output_col = output_col,
    ir = ir,
    input_cols = ir_cols(ir),
    output_type = ir_infer_type_memo(ir, schema),
    # (the record keeps a many-dot mutate()'s running schema without its hash, which
    # later dots go on writing: schema_hash_new())
    checked_int = new_checked_int_cell(
      ir, if (is.null(.subset2(schema, ".hash"))) schema else schema_unhash(schema)
    )
  )
}

# The type of `op` over columns of `input_types` and a literal `scalar` (or NULL): R's
# own promotion, not cudf's (`2L^2L` is a double, `TRUE + TRUE` an integer).
infer_mutate_output_type <- function(op, input_types, scalar) {
  # (no type information: callers that only want a default)
  if (is.null(input_types)) {
    return("FLOAT64")
  }

  if (op == "copy") {
    return(input_types[1])
  }

  # No arithmetic on strings, factors and timestamps.
  # (startsWith() with NA taken as FALSE is grepl("^TIMESTAMP_", .), faster)
  is_ts <- startsWith(input_types, "TIMESTAMP_") & !is.na(input_types)
  is_unsupported <- input_types == "STRING" |
    input_types == "DICTIONARY32" |
    is_ts
  if (any(is_unsupported)) {
    bad_type <- input_types[is_unsupported][1]
    msg <- paste0("mutate() does not support arithmetic on ", bad_type, " columns")
    # A factor operand and `+`/`-` on a timestamp are valid R that the GPU has no
    # arithmetic for: dplyr computes them on the CPU. (IR calls with a string operand
    # or another operator on a timestamp are sent there before they get here:
    # ir_check_type_operands(), ir_check_ts_operands().)
    if ("DICTIONARY32" %in% input_types) {
      stop_factor_needs_cpu(msg)
    }
    if (op %in% c("+", "-") && !any(is_unsupported & !is_ts) &&
        (sum(is_ts) == 1L || (op == "-" && sum(is_ts) == 2L))) {
      stop_timestamp_needs_cpu(msg)
    }
    stop(msg, call. = FALSE)
  }

  # Always a double in R, integers included
  if (op == "/") {
    return("FLOAT64")
  }

  if (op == "^") {
    return("FLOAT64")
  }

  # The rest promote over the columns' types and the scalar's own
  if (op %in% c("+", "-", "*", "%%", "%/%")) {
    scalar_type <- if (is.double(scalar)) {
      "FLOAT64"
    } else if (is.integer(scalar)) {
      "INT32"
    } else {
      NULL
    }
    all_types <- c(input_types, scalar_type)

    if (any(all_types == "FLOAT64" | all_types == "FLOAT32")) {
      return("FLOAT64")
    }
    if (any(all_types == "INT64")) {
      return("INT64")
    }
    # INT32, BOOL8, INT16, ...: `TRUE + TRUE` is 2L
    return("INT32")
  }

  "FLOAT64"
}

# One aggregation of a summarise() node.
# @param fn The aggregation as gpu_summarise() names it (agg_fn_map)
# @param na_rm R's `na.rm`. FALSE: a group with a missing value gives NA, which
#   gpu_summarise() adds to cudf's null-excluding aggregations; quantile() is then an
#   error, as in base R. n_distinct() counts NA as a value, first()/last()/nth() may
#   return it, and any()/all() keep R's three-valued logic. n() ignores it.
# @param extra quantile()'s probability or nth()'s position, else NA
# The result's `identity` lets a min()/max() give base R's empty-vector `Inf`/`-Inf`
# (which makes an INT32 column FLOAT64) and dplyr's warning for an empty group; over a
# string or a timestamp the empty group stays NA and only the warning is counted.
make_aggregation <- function(output_col, input_col, fn, input_type = NULL, na_rm = FALSE,
                              extra = NA_real_, identity = TRUE) {
  # min()/max() of a logical is an integer in dplyr
  if (fn %in% c("min", "max") && identical(unname(input_type), "BOOL8")) {
    input_type <- "INT32"
  }
  output_type <- switch(fn,
    "n" = "INT32",
    # An integer in dplyr; FLOAT64 instead when it leaves R's integer range
    # (`on_sum_overflow` of ast_summarise())
    "sum" = if (!is.null(input_type) && unname(input_type) %in% c("INT32", "BOOL8")) "INT32" else "FLOAT64",
    # (a Date or POSIXct keeps its type)
    "mean" = ts_mean_type(input_type),
    "min" = input_type %||% "FLOAT64",
    "max" = input_type %||% "FLOAT64",
    "median" = ts_mean_type(input_type),
    "quantile" = "FLOAT64",
    "n_distinct" = "INT32",
    "first" = input_type %||% "FLOAT64",
    "last" = input_type %||% "FLOAT64",
    "nth" = input_type %||% "FLOAT64",
    "any" = "BOOL8",
    "all" = "BOOL8",
    "FLOAT64"
  )

  list(
    output_col = output_col,
    input_col = input_col,
    fn = fn,
    input_type = input_type,
    output_type = output_type,
    na_rm = isTRUE(na_rm),
    extra = as.double(extra),
    identity = isTRUE(identity) && fn %in% c("min", "max") &&
      !is.null(input_type) &&
      unname(input_type) %in% c("INT32", "FLOAT64", "STRING", cuplyr_timestamp_types)
  )
}

# -----------------------------------------------------------------------------
# Schema Inference
# -----------------------------------------------------------------------------

# The output schema (`names`, `types`) of a plan node.
node_schema <- function(node) {
  UseMethod("node_schema")
}

#' Output schema of a query plan (deprecated)
#'
#' @description
#' `infer_schema()` was deprecated in cuplyr 0.3.0. It reads a table's internal
#' query plan, which was not meant for users. To see a table's columns and
#' types use `names()` or `dplyr::tbl_vars()`, and `glimpse()` or `print()`.
#'
#' @param node A node of a table's internal query plan.
#' @return A list with the plan's output column `names` and `types`.
#' @keywords internal
#' @export
infer_schema <- function(node) {
  lifecycle::deprecate_soft(
    "0.3.0", "infer_schema()",
    details = "To see a table's columns and types use `names()` or `glimpse()`."
  )
  node_schema(node)
}

# node_schema() remembered by node identity inside a memo scope (schema_memo_open():
# an outermost compute(), an eager chain's lowering, show_query()), so inferring every
# node's input schema along a plan is linear in its depth instead of quadratic.
infer_schema_memo <- function(node) {
  memo <- .schema_memo$plain
  if (is.null(memo) || !is.list(node)) {
    if (is.list(node) && identical(.subset2(node, "type"), "source")) {
      return(.subset2(node, "schema"))
    }
    return(node_schema(node))
  }
  key <- obj_address(node)
  hit <- memo[[key]]
  if (!is.null(hit)) {
    return(.subset2(hit, "schema"))
  }
  schema <- switch(.subset2(node, "type"),
    source = .subset2(node, "schema"),
    join = node_schema(node),
    infer_schema_from(node, infer_schema_memo(.subset2(node, "input")))
  )
  # The entry holds `node`, so its address is not reused while the memo lives, and a
  # rewritten node (`node$input <- ...` copies it) has a new one: never stale.
  memo[[key]] <- list(node = node, schema = schema)
  schema
}

# (`plain`: the open scope's memo, or NULL; `check_env`: see check_schema_cache_on())
.schema_memo <- new.env(parent = emptyenv())

# Open a memo scope unless one is active, which is then shared. Callers save the old
# state and register the restoring handler BEFORE opening, so an interrupt can't leave
# a scope open for the session:
#   memo_prev <- .schema_memo$plain
#   on.exit(.schema_memo$plain <- memo_prev, add = TRUE)
#   schema_memo_open()
# Returns TRUE when this call opened the scope.
schema_memo_open <- function() {
  if (!is.null(.schema_memo$plain)) {
    return(FALSE)
  }
  .schema_memo$plain <- new.env(hash = TRUE, parent = emptyenv())
  TRUE
}

# The output schema of `node` given its input's (a promise: a source and a join, which
# has two inputs, never force it). push_op() passes the schema it already has, so
# recording a verb never walks the pending plan.
infer_schema_from <- function(node, input_schema) {
  switch(.subset2(node, "type"),
    filter = , arrange = , barrier = input_schema,
    select = {
      idx <- node$positions %||% match(node$columns, input_schema$names)
      list(
        names = input_schema$names[idx],
        types = input_schema$types[idx]
      )
    },
    mutate = {
      result_names <- input_schema$names
      result_types <- input_schema$types

      exprs <- node$expressions
      if (length(exprs) >= MUTATE_HASH_MIN) {
        # many dots at once: a name's column is its first appearance, its type the
        # last dot's, which is what the loop below arrives at
        outs <- vapply(exprs, .subset2, character(1), "output_col", USE.NAMES = FALSE)
        otypes <- unname(vapply(exprs, .subset2, character(1), "output_type", USE.NAMES = FALSE))
        new_names <- unique(outs[!outs %in% result_names])
        if (length(new_names) > 0L) {
          result_names <- c(result_names, new_names)
          # (the appended entries are unnamed, as `c(types, type)` leaves them)
          result_types <- c(result_types, rep(NA_character_, length(new_names)))
        }
        last <- !duplicated(outs, fromLast = TRUE)
        result_types[match(outs[last], result_names)] <- otypes[last]
        return(list(names = result_names, types = result_types))
      }

      for (expr in node$expressions) {
        existing_idx <- match(expr$output_col, result_names)
        if (!is.na(existing_idx)) {
          result_types[existing_idx] <- expr$output_type
        } else {
          result_names <- c(result_names, expr$output_col)
          result_types <- c(result_types, expr$output_type)
        }
      }

      list(names = result_names, types = result_types)
    },
    rename = {
      result_names <- input_schema$names
      idx <- node$positions %||% match(node$old_names, result_names)
      result_names[idx] <- node$new_names
      list(names = result_names, types = input_schema$types)
    },
    distinct = {
      if (isTRUE(node$keep_all)) {
        return(input_schema)
      }

      idx <- node$key_positions %||% match(node$key_cols, input_schema$names)
      list(names = input_schema$names[idx], types = input_schema$types[idx])
    },
    slice = {
      if (node$mode %in% c("rank", "rank_grouped") && isTRUE(node$order_is_temp)) {
        idx <- input_schema$names != node$order_col
        return(list(names = input_schema$names[idx], types = input_schema$types[idx]))
      }

      input_schema
    },
    summarise = {
      # Group columns come first
      if (length(node$groups) > 0) {
        group_idx <- match(node$groups, input_schema$names)
        group_names <- input_schema$names[group_idx]
        group_types <- input_schema$types[group_idx]
      } else {
        group_names <- character(0)
        group_types <- character(0)
      }

      # Then aggregation columns
      aggs <- .subset2(node, "aggregations")
      agg_names <- character(length(aggs))
      agg_types <- character(length(aggs))
      for (i in seq_along(aggs)) {
        agg_names[[i]] <- .subset2(.subset2(aggs, i), "output_col")
        agg_types[[i]] <- .subset2(.subset2(aggs, i), "output_type")
      }
      if (!is.null(agg_labels <- names(aggs))) {
        names(agg_names) <- agg_labels
        names(agg_types) <- agg_labels
      }

      # an aggregate named like a grouping column replaces that key in place
      idx <- summarise_output_index(node$groups, agg_names)

      list(
        names = c(group_names, agg_names)[idx],
        types = c(group_types, agg_types)[idx]
      )
    },
    reframe = {
      types <- vapply(node$outputs, function(o) {
        switch(o$kind,
          literal = gpu_type_from_r(o$value),
          {
            src <- unname(input_schema$types[match(o$src, input_schema$names)])
            if (length(unique(src)) == 1L) src[[1]] else "FLOAT64"  # INT32 vs FLOAT64 drift
          }
        )
      }, character(1))
      list(names = vapply(node$outputs, `[[`, character(1), "name"), types = types)
    },
    window = {
      out_names <- vapply(node$specs, `[[`, character(1), "output_col")
      out_types <- vapply(node$specs, `[[`, character(1), "output_type")

      list(
        names = c(input_schema$names, out_names),
        types = c(input_schema$types, out_types)
      )
    },
    source = node$schema,
    node_schema(node)  # join: two inputs
  )
}

#' @export
node_schema.ast_source <- function(node) {
  node$schema
}

#' @export
node_schema.ast_filter <- function(node) {
  infer_schema_memo(node$input)
}

#' @export
node_schema.ast_select <- function(node) {
  infer_schema_from(node, infer_schema_memo(node$input))
}

#' @export
node_schema.ast_mutate <- function(node) {
  infer_schema_from(node, infer_schema_memo(node$input))
}

#' @export
node_schema.ast_arrange <- function(node) {
  infer_schema_memo(node$input)
}

#' @export
node_schema.ast_barrier <- function(node) {
  infer_schema_memo(node$input)
}

#' @export
node_schema.ast_rename <- function(node) {
  infer_schema_from(node, infer_schema_memo(node$input))
}

#' @export
node_schema.ast_distinct <- function(node) {
  infer_schema_from(node, infer_schema_memo(node$input))
}

#' @export
node_schema.ast_slice <- function(node) {
  infer_schema_from(node, infer_schema_memo(node$input))
}

#' @export
node_schema.ast_summarise <- function(node) {
  infer_schema_from(node, infer_schema_memo(node$input))
}

# The 1-based permutation of `c(keys, aggregates)`, gpu_summarise()'s layout, that gives
# dplyr's: an aggregate named like a grouping column replaces that key in place, every
# other one follows the keys. The schema and lower_summarise() both use it, so they
# cannot disagree. (Duplicated aggregate names go to the CPU fallback.)
summarise_output_index <- function(groups, agg_names) {
  n_groups <- length(groups)
  over <- match(groups, agg_names)
  if (all(is.na(over))) {
    return(seq_len(n_groups + length(agg_names)))
  }
  key_idx <- ifelse(is.na(over), seq_len(n_groups), n_groups + over)
  rest <- set_diff(seq_along(agg_names), over[!is.na(over)])
  as.integer(c(key_idx, n_groups + rest))
}

#' @export
node_schema.ast_reframe <- function(node) {
  infer_schema_from(node, infer_schema_memo(node$input))
}

#' @export
node_schema.ast_join <- function(node) {
  left_schema <- infer_schema_full(node$left)
  right_schema <- if (!node$join_type %in% c("semi", "anti")) infer_schema_full(node$right)
  infer_join_schema(node, left_schema, right_schema)
}

# A join's output schema from the full schemas of its two inputs (factor levels and
# time zones included); `right_schema` is unused for semi/anti.
infer_join_schema <- function(node, left_schema, right_schema) {
  # a row filter: x's schema, except that vec_slice() turns an absent tzone into ""
  if (node$join_type %in% c("semi", "anti")) {
    left_schema$tz <- tz_from_positions(left_schema$names, left_schema$types,
                                        tz_localize(tz_by_position(left_schema)))
    return(left_schema)
  }

  # (a cross join has an empty `by` and `keep = TRUE`: every common name is suffixed
  # and no column dropped, as dplyr's cross_join() does)
  build_join_schema(left_schema, right_schema, node$by,
                    suffix = node$suffix, keep = node$keep)
}

#' @export
node_schema.ast_window <- function(node) {
  infer_schema_from(node, infer_schema_memo(node$input))
}

#' @export
node_schema.NULL <- function(node) {
  list(names = character(0), types = character(0))
}

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------

#' Recursively find all function calls in an R expression
#'
#' @param expr An R expression (from parse())
#' @return Character vector of function names
#' @keywords internal
find_calls <- function(expr) {
  if (is.call(expr)) {
    fn_name <- as.character(expr[[1]])
    # Recurse into arguments
    arg_calls <- unlist(lapply(as.list(expr)[-1], find_calls))
    unique(c(fn_name, arg_calls))
  } else if (is.recursive(expr)) {
    unique(unlist(lapply(expr, find_calls)))
  } else {
    character(0)
  }
}

#' Check if an expression is opaque (contains unknown functions)
#'
#' @param expr_text Expression as text string
#' @return TRUE if expression contains unknown/unsafe functions
#' @keywords internal
is_opaque_expression <- function(expr_text) {
  safe_ops <- c("+", "-", "*", "/", "^", "(", "c")
  safe_fns <- c("desc", "n", "sum", "mean", "min", "max", "sqrt", "abs", "log",
                "log10", "log2", "exp", "ceiling", "floor", "round", "trunc",
                "is.na", "!is.na", "!", "%%", "%/%")

  parsed <- tryCatch(parse(text = expr_text)[[1]], error = function(e) NULL)
  if (is.null(parsed)) return(TRUE)

  calls <- find_calls(parsed)
  unknown <- set_diff(calls, c(safe_ops, safe_fns))

  length(unknown) > 0
}

# Does the optimizer cut a plan at this node (optimize_with_barriers()) and optimize
# each side on its own? The result of these nodes depends on the whole row set or its
# order, so nothing moves across them. The exception is a filter directly above an
# `arrange`, a `rename`, or a grouped `summarise` or `window`: the predicates
# barrier_crossing_mask() lets through go below (cross_barrier_filters()). A select by
# position is one as its columns can't be matched by name.
is_barrier <- function(node) {
  if (is.null(node)) return(FALSE)
  switch(.subset2(node, "type"),
    arrange = , barrier = , summarise = , distinct = , slice = , rename = , window = ,
    reframe = TRUE,
    select = !is.null(.subset2(node, "positions")),
    FALSE
  )
}

#' Get the depth of an AST tree
#'
#' @param node Root AST node
#' @return Integer depth
#' @keywords internal
ast_depth <- function(node) {
  if (is.null(node)) {
    return(0L)
  }
  if (node$type == "join") {
    return(1L + max(ast_depth(node$left), ast_depth(node$right)))
  }
  if (is.null(node$input)) {
    return(1L)
  }
  1L + ast_depth(node$input)
}

#' Count nodes in an AST tree
#'
#' @param node Root AST node
#' @return Integer count
#' @keywords internal
ast_count <- function(node) {
  if (is.null(node)) {
    return(0L)
  }
  if (node$type == "join") {
    return(1L + ast_count(node$left) + ast_count(node$right))
  }
  1L + ast_count(node$input)
}

# How many operations a plan (or NULL) holds, both sides of a join included; the
# source nodes don't count.
ast_count_ops <- function(node) {
  if (is.null(node) || node$type == "source") {
    return(0L)
  }
  if (node$type == "join") {
    return(1L + ast_count_ops(node$left) + ast_count_ops(node$right))
  }
  1L + ast_count_ops(node$input)
}

# -----------------------------------------------------------------------------
# Print Methods
# -----------------------------------------------------------------------------

# The conditions of a join as "a == b, closest(x >= y)"
describe_join_conditions <- function(by) {
  if (is.null(by) || length(by$left) == 0) return("")
  cond <- paste(by$left, by$op, by$right, sep = " ")
  rolling <- length(by$filter) == length(cond) & by$filter != "none"
  cond[rolling] <- paste0("closest(", cond[rolling], ")")
  paste(cond, collapse = ", ")
}

describe_slice_detail <- function(node) {
  size <- function() paste0(if (isTRUE(node$is_prop)) "prop=" else "n=", node$amount)
  switch(node$mode,
    "head" = size(),
    "tail" = size(),
    "index" = paste0("indices=[", paste(node$raw_indices, collapse = ","), "]"),
    "bracket" = paste0("`[` rows=[", paste(utils::head(node$raw_indices, 10), collapse = ","),
                       if (length(node$raw_indices) > 10) ",..." else "", "]"),
    "rank" = paste0(
      "order_by=", node$order_col,
      ", desc=", node$descending,
      ", ", size(),
      ", with_ties=", node$with_ties,
      if (isTRUE(node$top_k)) ", top_k" else ""
    ),
    "rank_grouped" = paste0(
      "order_by=", node$order_col,
      ", desc=", node$descending,
      ", ", size(),
      ", with_ties=", node$with_ties,
      ", groups=[", paste(node$group_cols, collapse = ","), "]",
      if (isTRUE(node$by_first)) ", by_first" else ""
    ),
    ""
  )
}

describe_window_specs <- function(specs) {
  paste(vapply(specs, function(s) paste0(s$fn, "->", s$output_col), character(1)),
        collapse = ", ")
}

#' @export
print.ast_node <- function(x, ..., indent = 0) {
  prefix <- paste0(rep("| ", indent), collapse = "")
  cat(prefix, "ast_", x$type, sep = "")

  # Print type-specific info
  switch(x$type,
    "source" = {
      cat(" [", length(x$schema$names), " cols]", sep = "")
      if (!is.null(x$scan)) cat(" ", scan_to_string(x$scan, x$schema), sep = "")
    },
    "filter" = {
      cat(" [", length(x$predicates), " predicates]", sep = "")
    },
    "mutate" = {
      cat(" [", length(x$expressions), " expressions]", sep = "")
    },
    "select" = {
      cat(" [", length(x$columns), " cols]", sep = "")
    },
    "arrange" = {
      cat(" [", length(x$sort_specs), " keys]", sep = "")
    },
    "summarise" = {
      cat(" [", length(x$groups), " groups, ",
          length(x$aggregations), " aggs]", sep = "")
    },
    "join" = {
      conds <- describe_join_conditions(x$by)
      cat(" [", x$join_type, " join",
          if (nzchar(conds)) paste0("; on ", conds) else "",
          "]", sep = "")
    },
    "distinct" = {
      cat(" [keys=", paste(x$key_cols, collapse = ","),
          ", keep_all=", x$keep_all, "]", sep = "")
    },
    "slice" = {
      cat(" [mode=", x$mode, ", ", describe_slice_detail(x), "]", sep = "")
    },
    "rename" = {
      pairs <- paste(x$old_names, "->", x$new_names, collapse = ", ")
      cat(" [", pairs, "]", sep = "")
    },
    "reframe" = {
      cat(" [k=", x$k, ", ", length(x$outputs), " cols]", sep = "")
    },
    "window" = {
      cat(" [", length(x$specs), " specs: ", describe_window_specs(x$specs),
          "; group_cols=", paste(x$group_cols, collapse = ","), "]", sep = "")
    }
  )

  cat("\n")

  if (x$type == "join") {
    print(x$left, indent = indent + 1)
    print(x$right, indent = indent + 1)
  } else if (!is.null(x$input)) {
    print(x$input, indent = indent + 1)
  }

  invisible(x)
}

ast_to_string <- function(node) {
  if (is.null(node)) return("NULL")

  info <- switch(node$type,
    "source" = if (is.null(node$scan)) {
      paste0("source[", paste(node$schema$names, collapse = ","), "]")
    } else {
      scan_to_string(node$scan, node$schema)
    },
    "filter" = paste0("filter[", length(node$predicates), "]"),
    "mutate" = paste0("mutate[", paste(vapply(node$expressions, `[[`, character(1), "output_col"), collapse = ","), "]"),
    "select" = paste0("select[", paste(node$columns, collapse = ","), "]"),
    "arrange" = paste0("arrange[", length(node$sort_specs), "]"),
    "summarise" = paste0("summarise[", length(node$aggregations), "]"),
    "barrier" = "barrier",
    "join" = {
      conds <- describe_join_conditions(node$by)
      paste0("join[", node$join_type, if (nzchar(conds)) paste0("; on ", conds) else "", "]")
    },
    "distinct" = paste0("distinct[", paste(node$key_cols, collapse = ","),
                        "; keep_all=", node$keep_all, "]"),
    "slice" = paste0("slice[", node$mode, "; ", describe_slice_detail(node), "]"),
    "rename" = paste0("rename[", paste(node$old_names, "->", node$new_names, collapse = ","), "]"),
    "window" = paste0("window[", describe_window_specs(node$specs), "]"),
    "reframe" = paste0("reframe[k=", node$k, "]"),
    node$type
  )

  if (node$type == "join") {
    paste0(info, " -> left(", ast_to_string(node$left),
           "), right(", ast_to_string(node$right), ")")
  } else if (!is.null(node$input)) {
    paste0(info, " -> ", ast_to_string(node$input))
  } else {
    info
  }
}
