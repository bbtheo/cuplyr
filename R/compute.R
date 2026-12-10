# Computation and Execution Control for Lazy Evaluation
#
# This module provides functions to control when GPU operations are executed:
# - compute(): Execute pending operations, keep result on GPU
# - collapse(): Insert optimization barrier without execution
# - as_eager()/as_lazy(): Switch execution modes
# - is_lazy(): Check execution mode

#' Force computation of pending GPU operations
#'
#' Executes any pending lazy operations and stores the result in a new GPU
#' table. Data remains on the GPU (unlike `collect()` which transfers to R).
#'
#' @param x A `tbl_gpu` object.
#' @param ... Additional arguments (unused, for compatibility).
#' @param name Ignored (included for dplyr compatibility).
#'
#' @return A `tbl_gpu` whose pending steps have all run, holding the result in
#'   GPU memory. It keeps its execution mode, so a lazy table stays lazy.
#'
#' @details
#' Use `compute()` when you want to:
#' \itemize{
#'   \item Force optimization and execution of a lazy pipeline
#'   \item Create a checkpoint before branching operations
#'   \item Free memory from intermediate tables
#'   \item Prepare data for non-cuplyr functions that need a materialized table
#' }
#'
#' Tables are lazy by default, so `compute()` is how you run a pipeline and keep
#' the result on the GPU. In eager mode (`tbl_gpu(df, lazy = FALSE)`),
#' `compute()` is a no-op since operations execute immediately. Printing a lazy
#' table also runs its plan, but keeps nothing; `compute()` first if you want to
#' look at the result repeatedly.
#'
#' @seealso
#' \code{\link{collect.tbl_gpu}} to bring data back to R,
#' \code{\link{collapse.tbl_gpu}} to add optimization barrier without executing
#'
#' @export
#' @importFrom dplyr compute
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' # Lazy pipeline
#' lazy_result <- tbl_gpu(mtcars) |>  # lazy by default
#'   filter(mpg > 20) |>
#'   mutate(kpl = mpg * 0.425)
#'
#' # Force execution, keep on GPU
#' gpu_result <- lazy_result |> compute()
#'
#' # Now branch into two different analyses
#' analysis1 <- gpu_result |> filter(cyl == 4) |> collect()
#' analysis2 <- gpu_result |> filter(cyl == 6) |> collect()
compute.tbl_gpu <- function(x, ..., name = NULL) {
  if (!is_tbl_gpu(x)) {
    stop("compute() requires a tbl_gpu object", call. = FALSE)
  }

  # Backward compatibility: older objects may store no pending ops as list().
  ops <- .subset2(x, "lazy_ops")
  if (is.list(ops) && length(ops) == 0) {
    x$lazy_ops <- NULL
    ops <- NULL
  }

  if (!is.null(ops) && !inherits(ops, "ast_node")) {
    stop("Invalid lazy_ops: expected an AST node or NULL.", call. = FALSE)
  }

  # Nothing to do if no pending ops or in eager mode
  if (is.null(ops) || .subset2(x, "exec_mode") == "eager") {
    return(x)
  }

  plan <- compute_plan(x, ops)
  computed_tbl(x, plan$ptr, plan$schema)
}

# `x` with its pending plan run: the GPU table `ptr` with the plan's `schema`,
# and the rest of x's metadata. compute() builds its result with it; a table
# that is the same as one already computed (same_pending_plan(), #110) takes
# that one's pointer and schema with it instead of running the plan again.
# @keywords internal
computed_tbl <- function(x, ptr, schema) {
  copy_frame_meta(new_tbl_gpu(
    ptr = ptr,
    schema = schema,
    lazy_ops = NULL,
    groups = .subset2(x, "groups"),
    exec_mode = .subset2(x, "exec_mode"),
    group_drop = .subset2(x, "group_drop") %||% TRUE,
    nrow = .subset2(x, "nrow"),
    fixed_keys = .subset2(x, "fixed_keys"),
    unspecified = .subset2(x, "unspecified"),
    rowwise = is_rowwise_gpu(x),
    col_attrs = .subset2(x, "col_attrs")
  ), x)
}

# Optimize and run the pending plan of a lazy `x`: the GPU pointer of the result
# and its schema, which is all `collect()` needs (compute() wraps them in a
# tbl_gpu).
# @param ops `x$lazy_ops`, an AST node
# @keywords internal
compute_plan <- function(x, ops = .subset2(x, "lazy_ops")) {
  # One schema memo for the optimizer and the lowering (R/ast.R): each node's
  # schema is inferred once, so both are linear in the plan's depth.
  memo_prev <- .schema_memo$plain
  on.exit(.schema_memo$plain <- memo_prev, add = TRUE)
  schema_memo_open()

  # A subtree the plan uses more than once (a self-join) is cut out and run
  # once (R/plan-share.R); a plan without a join pays one chain walk.
  run_prev <- list(defs = .shared_run$defs, fallbacks = .shared_run$fallbacks,
                   ptrs = .shared_run$ptrs)
  on.exit({
    .shared_run$defs <- run_prev$defs
    .shared_run$fallbacks <- run_prev$fallbacks
    .shared_run$ptrs <- run_prev$ptrs
  }, add = TRUE)
  plan <- plan_share_plan(ops, .subset2(x, "ptr"))
  defs <- NULL
  fallbacks <- NULL
  if (is.null(plan)) {
    optimized <- optimize_ast(ops)
  } else {
    optimized <- plan$main
    defs <- plan$defs
    fallbacks <- plan$fallbacks
  }
  # The stored schema (R/execute.R `current_schema()`) is the plan's output
  # schema with its factor levels and POSIXct zones: every writer of
  # `lazy_ops` stores what `infer_schema_full(lazy_ops)` would give.
  final_schema <- current_schema(x)

  # Safety net: the result is named by the unoptimized schema but holds the
  # optimized plan's columns by position. Passes keep the output columns and
  # their order by contract; if one ever reorders them, gather back by name
  # (rather than return values under the wrong names). A different column set
  # is a bug in a pass, so fail loudly.
  optimized_names <- infer_schema_memo(optimized)$names
  reorder <- NULL
  if (!identical(optimized_names, final_schema$names)) {
    if (anyDuplicated(optimized_names) > 0 ||
        !setequal(optimized_names, final_schema$names)) {
      stop("Internal error: the optimized plan's columns (",
           paste(optimized_names, collapse = ", "), ") differ from the plan's ",
           "schema (", paste(final_schema$names, collapse = ", "), ").",
           call. = FALSE)
    }
    reorder <- match(final_schema$names, optimized_names) - 1L
  }

  # One GPU step (F58): an out-of-memory failure is retried once. Other
  # errors pass through as lowering raised them (`reword = FALSE`), as they
  # did before F58.
  # (#72: a plan that runs again warns once, plan_warnings_once())
  new_ptr <- plan_warnings_once(ops, wrap_gpu_call("compute", reword = FALSE, {
    # (fresh for each attempt: a retry must not read the first one's tables)
    .shared_run$defs <- defs
    .shared_run$fallbacks <- fallbacks
    .shared_run$ptrs <- if (!is.null(defs)) new.env(parent = emptyenv())
    ptr <- lower_and_execute(optimized, .subset2(x, "ptr"))
    if (is.null(reorder)) ptr else gpu_select(ptr, reorder)
  }))

  list(ptr = new_ptr, schema = final_schema)
}

# #72: dplyr warns once, at the verb; a lazy plan warns when it runs, and a table
# that is printed, computed and collected runs it each time. The warnings a plan
# raised on an earlier run are not raised again by a run of the SAME plan (the
# plan root `ops`: a plan built again is another root and warns again, as a table
# built on this one, which runs these steps again, does too). Per message the
# plan has raised it as many times as its richest run so far; a run raises only
# what exceeds that.
#
# The counts live in a cell (an environment) the plan's root node carries as
# `$warned`, made with the node (ast_node(), and a scan's source), so they live
# exactly as long as the plan: nothing here keeps a table or a plan alive. A copy
# of the root that rewrites its input (`node$input <- ...`: the optimizer, a scan
# preview, a marked min()/max() plan) keeps the cell, so those runs count as the
# plan's. A root without a cell (a bare table's source) is not deduplicated. The
# cell is consulted only when a warning fires, so a plan that does not warn pays
# for one calling handler.
#
# A run's warnings are counted only once the run has returned, as cuplyr's
# once-only option warning is (cuplyr_opt_warn()): a warning whose signal did not
# return (made an error by `options(warn = 2)`, taken by an exiting handler such
# as tryCatch(warning = )) was not given, and the next run raises it again. A
# warning a calling handler muffled (suppressWarnings()) was given.
#
# A caller that drops the warnings of an attempt and runs again (the F42 CPU
# rerun of summarise(), retry_on_sum_overflow()) also takes back what the
# attempt told the cell, so the run that follows can raise them: the journal.
# @param ops the plan root, an AST node
# @param expr the plan's execution (forced inside the handler)
# @keywords internal
plan_warnings_once <- function(ops, expr) {
  cell <- .subset2(ops, "warned")
  if (is.null(cell)) {
    return(expr)
  }
  seen <- NULL
  before <- NULL
  value <- withCallingHandlers(expr, warning = function(w) {
    if (is.null(seen)) {
      before <<- cell$count %||% integer()
      seen <<- integer()
    }
    msg <- conditionMessage(w)
    n <- (if (is.na(seen[msg])) 0L else seen[[msg]]) + 1L
    seen[[msg]] <<- n
    if (!is.na(before[msg]) && n <= before[[msg]]) {
      invokeRestart("muffleWarning")
    }
  })
  if (!is.null(seen)) {
    plan_warned_store(cell, seen)
  }
  value
}

# Record that the run of the plan whose cell is `cell` raised the messages
# counted in `seen`.
# @keywords internal
plan_warned_store <- function(cell, seen) {
  old <- cell$count
  count <- old %||% integer()
  for (msg in names(seen)) {
    if (is.na(count[msg]) || count[[msg]] < seen[[msg]]) {
      count[[msg]] <- seen[[msg]]
    }
  }
  if (.plan_journal$depth > 0L) {
    .plan_journal$log[[length(.plan_journal$log) + 1L]] <- list(cell, old)
  }
  cell$count <- count
  invisible(NULL)
}

# The journal of what plan_warned_store() wrote while an attempt that may be
# dropped runs: `log` holds `list(cell, counts before)` per write, `depth` how
# many such attempts are open (the log is cleared when the outermost closes).
.plan_journal <- new.env(parent = emptyenv())
.plan_journal$depth <- 0L
.plan_journal$log <- list()

# Open an attempt; the mark to hand to plan_journal_undo(). Pair with
# plan_journal_close() in an on.exit().
# @keywords internal
plan_journal_open <- function() {
  .plan_journal$depth <- .plan_journal$depth + 1L
  length(.plan_journal$log)
}

# @keywords internal
plan_journal_close <- function() {
  depth <- .plan_journal$depth - 1L
  .plan_journal$depth <- depth
  if (depth <= 0L) {
    .plan_journal$depth <- 0L
    .plan_journal$log <- list()
  }
  invisible(NULL)
}

# The attempt opened at `mark` dropped its warnings: give the cells the counts
# they had before it.
# @keywords internal
plan_journal_undo <- function(mark) {
  log <- .plan_journal$log
  for (k in rev(seq_len(length(log) - mark) + mark)) {
    log[[k]][[1L]]$count <- log[[k]][[2L]]
  }
  .plan_journal$log <- log[seq_len(mark)]
  invisible(NULL)
}

#' Create a subquery barrier without executing
#'
#' Marks the current point in the pipeline as an optimization barrier.
#' Operations before and after the barrier are optimized separately.
#' Does not execute anything until `collect()` or `compute()` is called.
#'
#' @param x A `tbl_gpu` object.
#' @param ... Additional arguments (unused).
#'
#' @return A lazy `tbl_gpu` with the same columns and nothing run yet. The
#'   optimizer does not move or merge the steps added after it with the steps
#'   before it. An eager table is returned unchanged.
#'
#' @details
#' Use `collapse()` when you want to prevent certain optimizations from
#' crossing a boundary (e.g., prevent filter pushdown past a certain point).
#'
#' In eager mode, `collapse()` is a no-op.
#'
#' @export
#' @importFrom dplyr collapse
collapse.tbl_gpu <- function(x, ...) {
  if (!is_tbl_gpu(x)) {
    stop("collapse() requires a tbl_gpu object", call. = FALSE)
  }

  # No-op in eager mode
  if (x$exec_mode == "eager") {
    return(x)
  }

  # Add barrier node to lazy_ops
  if (is.null(x$lazy_ops)) {
    # Create source node first (carrying the CPU step that made the table, #10)
    x$lazy_ops <- ast_source(x$schema, origin = table_origin(x))
  }

  x$lazy_ops <- ast_barrier(x$lazy_ops)
  # A barrier passes its input's columns through; the stored schema is the plan's
  # (current_schema()), which also normalizes the empty metadata slots a table
  # fresh from tbl_gpu() carries as explicit NULLs.
  x$schema <- infer_schema_full(x$lazy_ops)
  x
}

#' Switch to eager execution mode
#'
#' Computes any pending operations and returns a `tbl_gpu` that will
#' execute all subsequent operations immediately.
#'
#' @param .data A `tbl_gpu` object.
#' @return A `tbl_gpu` in eager execution mode.
#'
#' @export
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' # Tables are lazy by default; switch to eager mid-pipeline
#' result <- tbl_gpu(mtcars) |>
#'   filter(mpg > 20) |>
#'   as_eager() |>
#'   mutate(x = hp * 2) |>  # executes immediately
#'   collect()
as_eager <- function(.data) {
  if (!is_tbl_gpu(.data)) {
    stop("as_eager() requires a tbl_gpu object", call. = FALSE)
  }

  # Compute pending ops first
  if (has_pending_ops(.data)) {
    .data <- compute(.data)
  }

  .data$exec_mode <- "eager"
  .data
}

#' Switch to lazy execution mode
#'
#' Returns a `tbl_gpu` that will defer operations until `collect()` or
#' `compute()` is called.
#'
#' @param .data A `tbl_gpu` object.
#' @return A `tbl_gpu` in lazy execution mode.
#'
#' @export
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' # Create in eager mode, switch to lazy
#' gpu_data <- tbl_gpu(mtcars, lazy = FALSE) |>
#'   as_lazy() |>
#'   filter(mpg > 20) |>
#'   mutate(kpl = mpg * 0.425)  # not yet executed
#'
#' # Execute with collect
#' result <- gpu_data |> collect()
as_lazy <- function(.data) {
  if (!is_tbl_gpu(.data)) {
    stop("as_lazy() requires a tbl_gpu object", call. = FALSE)
  }

  .data$exec_mode <- "lazy"
  .data
}

#' Check if a tbl_gpu uses lazy execution
#'
#' @param .data A `tbl_gpu` object.
#' @return Logical. `TRUE` if the table is in lazy execution mode.
#'
#' @export
#'
#' @examplesIf has_gpu()
#' lazy_tbl <- tbl_gpu(mtcars)
#' is_lazy(lazy_tbl)   # TRUE
#'
#' eager_tbl <- tbl_gpu(mtcars, lazy = FALSE)
#' is_lazy(eager_tbl)  # FALSE
is_lazy <- function(.data) {
  is_tbl_gpu(.data) && identical(.data$exec_mode, "lazy")
}

#' Check if a tbl_gpu has pending lazy operations
#'
#' @param .data A `tbl_gpu` object.
#' @return Logical. `TRUE` if there are pending operations.
#'
#' @export
has_pending_ops <- function(.data) {
  # (is_tbl_gpu() inline: verbs ask this several times per call)
  inherits(.data, "tbl_gpu") && inherits(.subset2(.data, "lazy_ops"), "ast_node")
}

#' Show the plan of a lazy tbl_gpu
#'
#' `tbl_gpu` methods for dplyr's [dplyr::show_query()] and [dplyr::explain()]
#' generics. Both print the same plan as R code and run nothing: no data is
#' read and no GPU work is done. A plan prints in pipeline order, source first,
#' one step per line, each step as the dplyr call it stands for:
#'
#' ```
#' <cuplyr plan: optimized>
#' CPU fallback: mutate() for pnorm(gain / 10)
#'   reason: `pnorm()` has no GPU implementation.
#'   columns read: 2 of 4 (carrier, z)
#'   input (computed at the mutate() call):
#'     parquet scan: flights.parquet
#'       columns read: 5 of 41 (carrier, distance, air_time, dep_delay, arr_delay)
#'       reader filter: distance > 1000L
#'     mutate(gain = dep_delay - arr_delay, speed = distance / air_time * 60)
#'     filter(speed > 400, gain > 0)
#'     select(carrier, speed, gain)
#' filter(z > 0.5)
#' select(carrier, z)
#' ```
#'
#' * A table on the GPU, a parquet or CSV file (`parquet scan:`, `csv scan:`) or
#'   the result of a step that ran on the CPU starts the plan, with the columns the plan reads
#'   from it: `columns read: 5 of 41 (...)` is a scan reading 5 of the file's
#'   41 columns. A parquet scan also shows the comparisons the reader applies
#'   (`reader filter:`), written as code.
#' * A step that fell back to the CPU shows the verb, the expression, why it
#'   could not run on the GPU (the reason of the [cuplyr-fallback] notice) and
#'   the plan it computed at that call. The newest three CPU steps are shown;
#'   under the oldest one the input reads `not shown (older CPU steps)`.
#'   `compute()` of a table with pending steps starts a new plan with no
#'   history.
#' * A step that does not fit in 80 characters prints one argument per line.
#' * A join prints its right-hand plan under `y:`. A join with a `relationship`
#'   or `unmatched = "error"` check (the default `relationship` included, for a
#'   join called from your own code) whose inputs received filters prints
#'   `check: ... on the join keys of the unfiltered inputs`: dplyr checks those
#'   on the inputs as they were before the filters moved, and cuplyr does too.
#'   The join step shows the `relationship` and `unmatched` you wrote.
#' * A table the plan uses more than once (a table joined with itself) prints at
#'   each use, each as the optimizer would treat that use alone, but runs once
#'   when the plan runs. A parquet scan that every use filters on columns the
#'   reader can filter by, and whose read can't round a value, is the exception:
#'   each use reads the file with its own filter.
#'
#' With `optimized = TRUE` the plan is what the optimizer made of the steps: the
#' columns nothing reads are left out, consecutive `mutate()` calls are fused,
#' filters moved and, for a parquet scan, the reader's filter and columns shown.
#' `optimized = FALSE` shows the steps as you wrote them. An eager table has no
#' plan: it runs each verb when it is called.
#'
#' @param x A `tbl_gpu` object.
#' @param ... Must be empty.
#' @param optimized `TRUE` (the default) prints the plan the optimizer will run,
#'   `FALSE` the plan as written.
#' @return `x`, invisibly.
#'
#' @export
#' @importFrom dplyr show_query
#' @examplesIf has_gpu()
#' library(dplyr)
#' q <- tbl_gpu(mtcars) |>
#'   mutate(kpl = mpg * 0.425, hp2 = hp * 2) |>
#'   filter(cyl == 4) |>
#'   select(mpg, kpl)
#' show_query(q)
#' show_query(q, optimized = FALSE)
show_query.tbl_gpu <- function(x, ..., optimized = TRUE) {
  rlang::check_dots_empty()
  check_plan_optimized(optimized)
  plan_show(x, optimized)
  invisible(x)
}

#' @importFrom dplyr show_query
#' @export
dplyr::show_query

#' Explain a tbl_gpu query
#'
#' `tbl_gpu` method for dplyr's [dplyr::explain()] generic. cuplyr has no query
#' language apart from the plan, so it prints the same text as [`show_query()`][show_query.tbl_gpu];
#' see there for the format. Nothing is executed.
#'
#' @inheritParams show_query.tbl_gpu
#' @return `x`, invisibly.
#'
#' @export
#' @importFrom dplyr explain
explain.tbl_gpu <- function(x, ..., optimized = TRUE) {
  rlang::check_dots_empty()
  check_plan_optimized(optimized)
  plan_show(x, optimized)
  invisible(x)
}

# `optimized` of show_query()/explain() is one TRUE or FALSE
check_plan_optimized <- function(optimized, call = rlang::caller_env()) {
  if (!is.logical(optimized) || length(optimized) != 1L || is.na(optimized)) {
    rlang::abort("`optimized` must be `TRUE` or `FALSE`.", call = call)
  }
}

#' Source compatibility and upload for tbl_gpu
#'
#' `tbl_gpu` methods for dplyr's [dplyr::same_src()] and [dplyr::auto_copy()]
#' generics, used by the join verbs' `copy =` handling.
#'
#' @param x A `tbl_gpu`.
#' @param y Object to test or upload.
#' @param copy Passed by dplyr; `auto_copy()` only reaches this method when
#'   copying is allowed.
#' @param ... Not used.
#' @return `same_src()`: `TRUE` when `y` is a `tbl_gpu`. `auto_copy()`: `y`
#'   as a `tbl_gpu`.
#'
#' @export
#' @importFrom dplyr same_src
same_src.tbl_gpu <- function(x, y) {
  is_tbl_gpu(y)
}

#' @rdname same_src.tbl_gpu
#' @export
#' @importFrom dplyr auto_copy
auto_copy.tbl_gpu <- function(x, y, copy = FALSE, ...) {
  # dplyr's data frame method coerces with as.data.frame() first, so a list
  # (or matrix) `y` is accepted the same way here.
  if (!is.data.frame(y)) {
    y <- as.data.frame(y)
  }
  # in `x`'s mode: a lazy y would make an eager x's join result lazy
  upload_other_side(y, lazy = identical(.subset2(x, "exec_mode"), "lazy"))
}
