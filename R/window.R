# Window-expression decomposition: which GPU steps compute the window calls of mutate(),
# filter() and summarise() expressions. The window functions themselves are the entries of
# ir_call_registry (R/ir.R) with a `window` field.
#
# Each pass over the expressions takes out the innermost window calls into temp columns; a
# pass is one "stage": `pre`, the mutate steps that compute the calls' arguments, and
# `specs`, the calls (what ast_window() takes). Everything here is planning: no AST node is
# built and no table is touched.

# One window call of a stage.
# @param output_col the temp column of the result (`"..win1.."`)
# @param fn the window op's name (`"lag"`, `"cumsum"`, `"mean"`)
# @param value_col the column of its value argument, NA for a call with none (`n()`)
# @param order_cols,order_desc the order-by columns of the frame, and which are descending:
#   the call's `order_by =`/order_by()/with_order(), else, for a rank, `value_col`
# @param output_type the GPU type of the result
# @param n the call's count argument (the shift of lag()/lead(), the position of nth())
# @param default an IR literal, the op's default value, or NULL
# @param na_rm the call's `na.rm =`
# @param input_type for an integer sum(), the GPU type of its argument (`"INT32"` or
#   `"BOOL8"`), else NA (see window_spec_int_sum())
window_spec <- function(output_col, fn, value_col = NA_character_,
                         order_cols = character(), order_desc = logical(),
                         output_type, n = NA_integer_, default = NULL,
                         na_rm = FALSE, input_type = NA_character_) {
  list(
    output_col = output_col,
    fn = fn,
    value_col = value_col,
    order_cols = order_cols,
    order_desc = order_desc,
    output_type = output_type,
    n = n,
    default = default,
    na_rm = na_rm,
    input_type = input_type
  )
}

# TRUE iff `spec` is a window sum() of an INT32 argument: dplyr's integer sum, which is a
# double when it leaves R's integer range. A lazy verb runs a call holding one at once.
window_spec_int_sum <- function(spec) {
  identical(spec$fn, "sum") && identical(unname(spec$input_type), "INT32")
}

# A column name that is not in `existing`: `base` itself, else `base` with the first integer
# suffix that is free.
unique_temp_name <- function(base, existing) {
  name <- base
  i <- 0L
  while (name %in% existing) {
    i <- i + 1L
    name <- paste0(base, i)
  }
  name
}

# The next temp name of a decomposition: `prefix` numbered by the counter `counter_field` of
# `state` (`..win1..`, `..win2..`, ...), checked against `state$existing_names`.
next_window_temp_name <- function(state, counter_field, prefix) {
  n <- (state[[counter_field]] %||% 0L) + 1L
  assign(counter_field, n, envir = state)
  unique_temp_name(paste0(prefix, n, ".."), state$existing_names)
}

# The columns the window calls of `ir` read, in their arguments and their order: the columns
# that must exist before the call's stage runs (window_batches()).
window_arg_cols <- function(ir) {
  if (is.null(ir) || !identical(ir$kind, "call")) {
    return(character())
  }
  own <- if (!is.null(ir_call_registry[[ir$op]]$window)) {
    c(unlist(lapply(ir$args, ir_cols), use.names = FALSE), ir$meta$order_override$col)
  }
  unique(c(character(), own, unlist(lapply(ir$args, window_arg_cols), use.names = FALSE)))
}

# Add the window_spec() of `node`, an innermost window call, to `state$specs`, and a mutate
# step for its value argument to `state$pre` when that is not a bare column. Returns the
# spec's temp column. `state` is an environment: `pre` and `specs` (named lists), `seen` (hash
# key -> temp column) and `existing_names`; `key` is the node's key in `seen`.
extract_one_window_call <- function(node, schema, state, key = NULL) {
  entry <- ir_call_registry[[node$op]]

  value_col <- NA_character_
  if (length(node$args) > 0) {
    value_arg <- node$args[[1]]
    if (identical(value_arg$kind, "col")) {
      value_col <- value_arg$name
    } else {
      winarg_name <- next_window_temp_name(state, "winarg_n", "..winarg")
      state$existing_names <- c(state$existing_names, winarg_name)
      state$pre[[winarg_name]] <- make_mutate_expr(winarg_name, value_arg, schema)
      value_col <- winarg_name
    }
  }

  order_cols <- character()
  order_desc <- logical()
  if (!is.null(node$meta$order_override)) {
    # (an explicit order wins over a rank's own: `first(x, order_by = y)` frames on `y`)
    order_cols <- node$meta$order_override$col
    order_desc <- node$meta$order_override$desc
    if (isTRUE(node$meta$order_override$by_value)) {
      # row_number(x) under an order: ranked by x, ties by the order
      order_cols <- c(value_col, order_cols)
      order_desc <- c(isTRUE(node$meta$rank_desc), order_desc)
    }
  } else if (identical(entry$window$kind, "rank") && !is.na(value_col)) {
    order_cols <- value_col
    order_desc <- isTRUE(node$meta$rank_desc)
  }

  out_name <- next_window_temp_name(state, "win_n", "..win")
  state$existing_names <- c(state$existing_names, out_name)

  # (an INT32 sum() is an integer sum, checked for overflow)
  out_type <- ir_infer_type(node, schema)
  int_sum <- identical(node$op, "sum") && identical(unname(out_type), "INT32")

  spec <- window_spec(
    output_col = out_name,
    fn = node$op,
    value_col = value_col,
    order_cols = order_cols,
    order_desc = order_desc,
    output_type = out_type,
    n = node$meta$n %||% NA_integer_,
    default = node$meta$default,
    na_rm = isTRUE(node$meta$na_rm),
    input_type = if (int_sum && !isTRUE(node$meta$counts)) unname(ir_infer_type(node$args[[1]], schema)) else NA_character_
  )
  # "lenient": a sum inside another window call's arguments feeds a later stage, which typed
  # its output from the declared INT32, so it can't come back FLOAT64: its overflow raises
  # `cuplyr_error_sum_overflow` (lower_window() reads this spec-level policy).
  if (int_sum && identical(state$sums, "lenient") && !is.null(key) &&
      key %in% state$nested_sum_keys) {
    spec$on_sum_overflow <- "error"
  }
  # a min()/max() with na.rm = TRUE finds its warning's calls by this key
  if (isTRUE(spec$na_rm) && spec$fn %in% c("min", "max") && !is.null(key)) {
    spec$cse_key <- key
  }
  state$specs[[out_name]] <- spec

  out_name
}

# One pass: `ir` with every innermost window call (no window call in its arguments) replaced
# by its temp column, and the calls added to `state` (extract_one_window_call()). A call that
# is not innermost stays for a later pass, judged by its arguments as they came in, so
# `lag(cumsum(x))` takes two passes. Equal calls (op, arguments, meta) of the expressions that
# share `state` get one temp column. `schema` is the one the pass starts from: nothing in a
# pass can read a temp column made in the same pass.
ir_extract_windows <- function(ir, schema, state) {
  walk <- function(node) {
    if (is.null(node) || !identical(node$kind, "call")) {
      return(node)
    }

    if (!is.null(ir_call_registry[[node$op]]$window)) {
      if (ir_has_window(node$args)) {
        # Not innermost: only its arguments are walked in this pass.
        new_args <- lapply(node$args, walk)
        return(ir_call(node$op, new_args, node$meta))
      }

      key <- rlang::hash(list(op = node$op, args = node$args, meta = node$meta))
      cached <- state$seen[[key]]
      if (!is.null(cached)) {
        return(ir_col(cached))
      }

      out_name <- extract_one_window_call(node, schema, state, key)
      state$seen[[key]] <- out_name
      return(ir_col(out_name))
    }

    # Ordinary (non-window) call: recurse bottom-up, rebuild.
    new_args <- lapply(node$args, walk)
    ir_call(node$op, new_args, node$meta)
  }

  walk(ir)
}

# The keys (as in ir_extract_windows()) of the `sum()` calls inside the arguments of another
# window call: a later stage consumes them, see extract_one_window_call().
ir_nested_window_sum_keys <- function(ir) {
  keys <- character()
  walk <- function(node, under_window) {
    if (is.null(node) || !identical(node$kind, "call")) {
      return(invisible())
    }
    is_window <- !is.null(ir_call_registry[[node$op]]$window)
    if (is_window && under_window && identical(node$op, "sum")) {
      keys <<- c(keys, rlang::hash(list(op = node$op, args = node$args, meta = node$meta)))
    }
    for (a in node$args) {
      walk(a, under_window || is_window)
    }
    invisible()
  }
  walk(ir, FALSE)
  keys
}

# The named expressions `exprs`, in dot order, as runs of indices to decompose together: a
# dot starts a new batch when one of its window calls reads the output of an earlier dot of
# the batch, which the window step needs as a real column. (A plain reference to such an
# output needs no split: every dot's own mutate step sees the ones before it.)
window_batches <- function(exprs) {
  n <- length(exprs)
  if (n == 0) {
    return(list())
  }
  out_names <- names(exprs)

  batches <- list()
  i <- 1L
  while (i <= n) {
    group_end <- i
    group_names <- out_names[i]
    while (group_end < n) {
      next_window_cols <- window_arg_cols(exprs[[group_end + 1L]])
      if (any(next_window_cols %in% group_names)) {
        break
      }
      group_end <- group_end + 1L
      group_names <- c(group_names, out_names[group_end])
    }

    batches[[length(batches) + 1L]] <- i:group_end
    i <- group_end + 1L
  }

  batches
}

# Run ir_extract_windows() over the expressions of one batch until none has a window call.
# They share the temp columns of each pass, and a pass sees the columns of the passes before
# it. `win_n`/`winarg_n` are the temp name counters, carried from batch to batch.
# @return `list(post, stages, schema, win_n, winarg_n)`: the rewritten expressions, the
#   stages, the schema with every temp column, the counters
decompose_window_group <- function(exprs, schema, win_n = 0L, winarg_n = 0L,
                                   sums = "int") {
  pending <- exprs
  stages <- list()
  current_schema <- schema

  repeat {
    if (!any(vapply(pending, ir_has_window, logical(1)))) {
      break
    }

    state <- new.env(parent = emptyenv())
    state$seen <- list()
    state$specs <- list()
    state$pre <- list()
    state$existing_names <- current_schema$names
    state$win_n <- win_n
    state$winarg_n <- winarg_n
    state$sums <- sums
    state$nested_sum_keys <- if (identical(sums, "lenient")) {
      unique(unlist(lapply(pending, ir_nested_window_sum_keys), use.names = FALSE))
    } else {
      character()
    }

    pending <- lapply(pending, function(e) ir_extract_windows(e, current_schema, state))

    win_n <- state$win_n
    winarg_n <- state$winarg_n

    stages <- c(stages, list(list(pre = unname(state$pre), specs = unname(state$specs))))

    pre_names <- names(state$pre)
    pre_types <- vapply(state$pre, `[[`, character(1), "output_type")
    spec_names <- vapply(state$specs, `[[`, character(1), "output_col")
    spec_types <- vapply(state$specs, `[[`, character(1), "output_type")

    # The new columns' POSIXct zones. A pre-step has its expression's; a window op over a
    # POSIXct column (lag(), first(), cummax(), ...) keeps that column's zone.
    pre_tz <- vapply(unname(state$pre), function(p) {
      ir_infer_tz(p$ir, current_schema)
    }, character(1))
    with_pre <- append_schema_cols(current_schema, pre_names, pre_types, pre_tz)
    spec_tz <- vapply(unname(state$specs), function(s) {
      if (identical(unname(s$output_type), "TIMESTAMP_MICROSECONDS") && !is.na(s$value_col)) {
        tz_localize(schema_tz_of(with_pre, s$value_col))
      } else {
        "UTC"
      }
    }, character(1))
    with_spec <- append_schema_cols(with_pre, spec_names, spec_types, spec_tz)
    current_schema <- list(names = with_spec$names, types = with_spec$types,
                           tz = with_spec$tz)
  }

  list(post = pending, stages = stages, schema = current_schema, win_n = win_n, winarg_n = winarg_n)
}

# The stages that compute every window call of the expressions `exprs`, a list named by the
# dots' output columns, in dot order, decomposed batch by batch (window_batches()). mutate()
# drives the batches itself (mutate_window()), to run each batch's own expressions between
# them; filter() and summarise() use this.
# @param schema the schema the expressions were parsed against
# @param group_cols the groups, passed through
# @param sums how an integer/logical window sum() is typed. `"int"`: INT32, as dplyr's
#   integer sum. `"lenient"` (filter()): a top-level sum may also come back FLOAT64 when it
#   overflows; one that feeds a later stage has its spec flagged `on_sum_overflow = "error"`
# @return `list(stages, post, schema, group_cols)`: the stages in the order they run, the
#   window-free expressions (named as `exprs`), and the schema with every temp and output
#   column
plan_window_stages <- function(exprs, schema, group_cols = character(),
                               sums = c("int", "lenient")) {
  sums <- match.arg(sums)
  if (length(exprs) == 0) {
    return(list(stages = list(), post = exprs, schema = schema, group_cols = group_cols))
  }
  out_names <- names(exprs)
  if (is.null(out_names) || any(!nzchar(out_names))) {
    stop("plan_window_stages(): `exprs` must be a fully named list.", call. = FALSE)
  }

  n <- length(exprs)
  stages <- list()
  post <- vector("list", n)
  names(post) <- out_names
  running_schema <- schema
  win_n <- 0L
  winarg_n <- 0L

  for (batch_idx in window_batches(exprs)) {
    decomposed <- decompose_window_group(exprs[batch_idx], running_schema, win_n, winarg_n, sums)
    win_n <- decomposed$win_n
    winarg_n <- decomposed$winarg_n
    stages <- c(stages, decomposed$stages)

    # (the outputs of the batch's dots are columns for the next batch, in the schema
    # mutate() itself would have)
    running_schema <- decomposed$schema
    for (k in seq_along(batch_idx)) {
      ir <- decomposed$post[[k]]
      post[[batch_idx[k]]] <- ir
      running_schema <- update_schema_for_expr(
        running_schema,
        list(output_col = out_names[batch_idx[k]], output_type = ir_infer_type(ir, running_schema), ir = ir)
      )
    }
  }

  list(stages = stages, post = post, schema = running_schema, group_cols = group_cols)
}
