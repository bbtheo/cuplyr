# Streaming execution of parquet plans larger than GPU memory (#9).
#
# A lazy `read_parquet_gpu()` plan reads its file in one piece. When the columns
# the optimized plan reads would take more than half of the memory budget
# (`cuplyr.stream_budget`, by default the memory cuplyr can allocate), the part
# of the plan that works row by row runs on chunks of whole row groups instead:
#
#   scan -> [select / rename / filter / mutate ...] -> [one mergeable summarise]
#
# Each chunk is read (the reader's pushed filter and projection apply), run
# through that chain and released before the next one. The chunks' results are
# concatenated, or, for a summarise, reduced to partial aggregates that are
# combined by the group keys at the end. Everything above that part of the plan
# (arrange, joins, windows, a summary that cannot be merged, ...) runs on the
# materialised result as usual; a result larger than a fraction of the budget is
# a classed error (`cuplyr_error_stream_too_large`) naming the verb, not a GPU
# out-of-memory failure.
#
# `stream_rewrite()` is the one entry (compute_plan(), summarise_run_now()): it
# walks the optimized plan, runs each streamable part that needs it and returns
# the plan with that part replaced by a source holding its result. A plan whose
# scans fit, and every plan without a parquet scan, is returned untouched.

# Fractions of the budget (see the file comment).
stream_fit_fraction <- 0.5    # a scan streams when its estimate passes this part
stream_chunk_fraction <- 0.125  # estimated bytes of the row groups of one chunk
stream_keep_fraction <- 0.25  # what the materialised result of the chain may take

.stream_state <- new.env(parent = emptyenv())

# Internal test hook: NULL when no plan streamed since the last `reset = TRUE`,
# else `list(chunks, rows_read)` of the last streamed scan: the chunks read
# (a chunk that ran out of memory and was split counts as its halves) and the
# rows the reader returned in them.
stream_last_run <- function(reset = FALSE) {
  last <- .stream_state$last
  if (isTRUE(reset)) .stream_state$last <- NULL
  last
}

# The bytes of GPU memory a parquet plan may use: `cuplyr.stream_budget`, else
# what cuplyr can allocate now (under the test memory cap, what is left of it).
# Inf (no GPU figure, or the option) never streams.
stream_budget <- function() {
  budget <- cuplyr_opt("stream_budget")
  if (is.na(budget)) {
    budget <- gpu_allocatable_bytes()
    if (is.na(budget)) budget <- Inf
  }
  budget
}

# -----------------------------------------------------------------------------
# Size estimates and chunks
# -----------------------------------------------------------------------------

# Peak device bytes per row of a column by the type the reader returns: the type
# itself, plus the converted copy for a type the reader converts (normalise()).
stream_type_bytes <- c(
  BOOL8 = 1, INT8 = 5, UINT8 = 5, INT16 = 6, UINT16 = 6, INT32 = 4, UINT32 = 12,
  INT64 = 8, UINT64 = 16, FLOAT32 = 12, FLOAT64 = 8, DECIMAL32 = 12, DECIMAL64 = 16,
  DECIMAL128 = 24, TIMESTAMP_DAYS = 4, TIMESTAMP_SECONDS = 16, TIMESTAMP_MILLISECONDS = 16,
  TIMESTAMP_MICROSECONDS = 8, TIMESTAMP_NANOSECONDS = 16
)

# The device bytes a read of `scan` takes, row group by row group, for the
# columns it reads: fixed-width types from the row counts (exact), a string's
# offsets from the row counts and its characters from the footer's uncompressed
# bytes of the column chunk (a lower bound: a dictionary-encoded column decodes
# to more). Plus a null mask per column. NULL when the scan has no row group
# facts (a record from before they existed).
# @return `list(bytes, file, index)`: per row group, in file order, its
#   estimated bytes, its file's position and its 0-based index in the file
stream_estimate <- function(scan) {
  rows <- .subset2(scan, "rg_rows")
  if (is.null(rows) || length(rows) != length(.subset2(scan, "paths")) ||
        anyNA(unlist(rows, use.names = FALSE))) {
    return(NULL)
  }
  cols <- .subset2(scan, "columns") %||% .subset2(scan, "file_names")
  types <- .subset2(scan, "file_types")[match(cols, .subset2(scan, "file_names"))]
  is_str <- types == "STRING"
  width <- unname(stream_type_bytes[types[!is_str]])
  width[is.na(width)] <- 8
  per_row <- sum(width) + length(cols) / 8 + 4 * sum(is_str)
  str_cols <- cols[is_str]
  rg_str <- .subset2(scan, "rg_str")
  bytes <- lapply(seq_along(rows), function(k) {
    b <- rows[[k]] * per_row
    for (nm in str_cols) {
      v <- .subset2(.subset2(rg_str, k), nm)
      if (!is.null(v)) b <- b + v
    }
    b
  })
  n <- lengths(rows)
  list(
    bytes = unlist(bytes, use.names = FALSE),
    file = rep.int(seq_along(rows), n),
    index = unlist(lapply(n, function(m) seq_len(m) - 1L), use.names = FALSE)
  )
}

# Split row groups of estimated `bytes` into runs of about `target` bytes each (a
# row group that alone passes it is a run of its own). A list of integer vectors
# of positions in `bytes`.
stream_chunks <- function(bytes, target) {
  n <- length(bytes)
  out <- list()
  start <- 1L
  acc <- 0
  for (i in seq_len(n)) {
    if (i > start && acc + bytes[[i]] > target) {
      out[[length(out) + 1L]] <- start:(i - 1L)
      start <- i
      acc <- 0
    }
    acc <- acc + bytes[[i]]
  }
  out[[length(out) + 1L]] <- start:n
  out
}

# The `row_groups` argument of the reader for the row groups `pos` of `est`: one
# integer vector of 0-based indices per file.
stream_row_groups <- function(est, pos, n_files) {
  lapply(seq_len(n_files), function(k) est$index[pos[est$file[pos] == k]])
}

# Does the scan stream under `budget`? NULL when it fits (or cannot be split into
# chunks), else `list(est, total, budget)`.
stream_decide <- function(scan, budget) {
  if (is.infinite(budget)) return(NULL)
  est <- stream_estimate(scan)
  if (is.null(est) || length(est$bytes) < 2L) return(NULL)
  total <- sum(est$bytes)
  if (total <= budget * stream_fit_fraction) return(NULL)
  list(est = est, total = total, budget = budget)
}

# "512 MB" (1024-based), for messages and plan text.
stream_bytes_text <- function(x) {
  if (!is.finite(x)) return(as.character(x))
  units <- c("B", "KB", "MB", "GB", "TB")
  k <- if (x < 1) 1L else min(floor(log(x, 1024)), 4L) + 1L
  v <- x / 1024^(k - 1L)
  paste(format(signif(v, 3), trim = TRUE, scientific = FALSE), units[[k]])
}

# The line `explain()` prints under a parquet scan that streams, else NULL.
stream_scan_line <- function(scan) {
  budget <- stream_budget()
  dec <- stream_decide(scan, budget)
  if (is.null(dec)) return(NULL)
  n <- length(stream_chunks(dec$est$bytes, budget * stream_chunk_fraction))
  sprintf("  streamed: %d chunks of row groups, budget %s", n, stream_bytes_text(budget))
}

# A lazy summarise at the verb (summarise_run_now()) streams only when its input
# is a row-by-row chain over a parquet scan whose columns, all of them, would
# stream: a cheap test on the plan as written, before anything is optimized.
stream_plan_may_stream <- function(ops) {
  node <- ops
  while (!is.null(node) && !identical(.subset2(node, "type"), "source")) {
    if (identical(.subset2(node, "type"), "join")) return(FALSE)
    node <- .subset2(node, "input")
  }
  scan <- .subset2(node, "scan")
  if (is.null(scan) || !identical(.subset2(scan, "format"), "parquet")) return(FALSE)
  !is.null(stream_decide(scan, stream_budget()))
}

# -----------------------------------------------------------------------------
# What streams
# -----------------------------------------------------------------------------

# Does an expression's IR work row by row? Not a window or reducer call (the
# answer for a row depends on other rows) and not a vector literal (its length is
# the table's).
stream_ir_row_local <- function(ir) {
  if (!inherits(ir, "cuplyr_ir")) return(TRUE)
  kind <- .subset2(ir, "kind")
  if (identical(kind, "vec")) return(FALSE)
  if (!identical(kind, "call")) return(TRUE)
  if (!is.null(ir_call_registry[[.subset2(ir, "op")]]$window)) return(FALSE)
  for (arg in .subset2(ir, "args")) {
    if (!stream_ir_row_local(arg)) return(FALSE)
  }
  TRUE
}

# Does a node work row by row: a row of its output depends on one row of its
# input only, whatever the other rows hold.
stream_node_row_local <- function(node) {
  switch(.subset2(node, "type"),
    select = , rename = , barrier = TRUE,
    filter = !isTRUE(.subset2(node, "grouped")) &&
      all(vapply(.subset2(node, "predicates"), function(p) stream_ir_row_local(.subset2(p, "ir")), NA)),
    mutate = all(vapply(.subset2(node, "expressions"), function(e) stream_ir_row_local(.subset2(e, "ir")), NA)),
    FALSE
  )
}

# The parquet source at the bottom of a chain of row-by-row nodes starting at
# `node` (node itself may be the source), else NULL.
stream_chain_scan <- function(node) {
  while (!is.null(node)) {
    if (identical(.subset2(node, "type"), "source")) {
      scan <- .subset2(node, "scan")
      if (is.null(scan) || !identical(.subset2(scan, "format"), "parquet") ||
            !is.null(.subset2(scan, "limit")) || !is.null(.subset2(node, "shared")) ||
            !is.null(.subset2(node, "source_ptr"))) {
        return(NULL)
      }
      return(node)
    }
    if (!stream_node_row_local(node)) return(NULL)
    node <- .subset2(node, "input")
  }
  NULL
}

# Aggregations whose partial results combine: n, sum, mean, min, max, any, all
# over a column of a type with a plain merge.
stream_mergeable <- function(node) {
  aggs <- .subset2(node, "aggregations")
  if (length(aggs) == 0L) return(FALSE)
  for (a in aggs) {
    fn <- .subset2(a, "fn")
    if (identical(fn, "n")) next
    # (a factor column is typed DICTIONARY32 and so is refused below)
    type <- unname(.subset2(a, "input_type"))
    ok <- switch(fn,
      sum = , mean = type %in% c("INT32", "FLOAT64", "BOOL8"),
      min = , max = type %in% c("INT32", "FLOAT64", "STRING", "TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS"),
      any = , all = identical(type, "BOOL8"),
      FALSE
    )
    if (!isTRUE(ok)) return(FALSE)
  }
  TRUE
}

# What `node` is, if it can stream: `list(summ, chain, src)`: the summarise on
# top (or NULL), the row-by-row chain under it and its parquet source. NULL when
# the node is not the top of such a part.
stream_match <- function(node) {
  summ <- NULL
  chain <- node
  if (identical(.subset2(node, "type"), "summarise")) {
    chain <- .subset2(node, "input")
    if (!stream_mergeable(node)) return(NULL)
    summ <- node
  }
  src <- stream_chain_scan(chain)
  if (is.null(src)) return(NULL)
  list(summ = summ, chain = chain, src = src)
}

# The dplyr call a node stands for, for the error that says what needs the whole
# table.
stream_verb_name <- function(node) {
  switch(.subset2(node, "type"),
    arrange = "arrange()", summarise = "summarise()", mutate = "mutate()",
    window = "mutate() or filter() with a window function", filter = "filter()",
    distinct = "distinct()", slice = "slice()", reframe = "reframe()",
    join = paste0(.subset2(node, "join_type"), "_join()"),
    paste0(.subset2(node, "type"), "()")
  )
}

# -----------------------------------------------------------------------------
# The rewrite
# -----------------------------------------------------------------------------

# The optimized plan `node` with every streamable part that needs streaming run
# and replaced by a source holding its result. `verb` names what consumes `node`
# (for the too-large error). `ctx` is the run's environment (the budget, read
# once).
stream_rewrite <- function(node, verb = "collect() or compute()", ctx = new.env(parent = emptyenv())) {
  if (is.null(node)) return(node)
  # A node with one scan under it, through single-input nodes, whose scan fits is
  # left alone (the common case: nothing else is looked at).
  src <- node
  while (!is.null(src) && !identical(.subset2(src, "type"), "source") && !identical(.subset2(src, "type"), "join")) {
    src <- .subset2(src, "input")
  }
  if (!is.null(src) && identical(.subset2(src, "type"), "source")) {
    scan <- .subset2(src, "scan")
    if (is.null(scan) || !identical(.subset2(scan, "format"), "parquet")) return(node)
    if (is.null(ctx$budget)) ctx$budget <- stream_budget()
    dec <- stream_decide(scan, ctx$budget)
    if (is.null(dec)) return(node)
  }
  m <- stream_match(node)
  if (!is.null(m)) {
    return(stream_run(node, m, stream_decide(.subset2(m$src, "scan"), ctx$budget), verb))
  }
  switch(.subset2(node, "type"),
    source = node,
    join = {
      what <- stream_verb_name(node)
      left <- stream_rewrite(.subset2(node, "left"), what, ctx)
      right <- stream_rewrite(.subset2(node, "right"), what, ctx)
      if (!identical(left, .subset2(node, "left"))) node$left <- left
      if (!identical(right, .subset2(node, "right"))) node$right <- right
      node
    },
    {
      input <- stream_rewrite(.subset2(node, "input"), stream_verb_name(node), ctx)
      if (!identical(input, .subset2(node, "input"))) node$input <- input
      node
    }
  )
}

# `chain` with its source replaced by `bare` (a source holding no table: the
# fallback pointer given to lower_and_execute() is the chunk).
stream_bare_chain <- function(chain, bare) {
  if (identical(.subset2(chain, "type"), "source")) return(bare)
  chain$input <- stream_bare_chain(.subset2(chain, "input"), bare)
  chain
}

# Run the part `m` of the plan chunk by chunk. Returns a source node holding the
# result of `node`.
stream_run <- function(node, m, dec, verb) {
  scan <- .subset2(m$src, "scan")
  src_schema <- .subset2(m$src, "schema")
  summ <- m$summ
  est <- dec$est
  budget <- dec$budget
  n_files <- length(scan$paths)
  chain_schema <- infer_schema_memo(m$chain)
  bare <- stream_bare_chain(m$chain, ast_source(src_schema))
  plan <- if (!is.null(summ)) stream_agg_plan(.subset2(summ, "aggregations"))
  keep_limit <- budget * stream_keep_fraction
  consumer <- if (is.null(summ)) verb else "summarise()"

  # The files are held to what they were when the scan was opened, once for all
  # the chunks.
  infos <- parquet_scan_verify(scan, parquet_probe(scan$paths))
  for (k in seq_len(n_files)) {
    if (!identical(as.numeric(infos[[k]]$rg_rows), as.numeric(scan$rg_rows[[k]]))) {
      abort_parquet("schema_changed",
                    sprintf("Parquet file '%s' changed after it was opened.", scan$paths[[k]]),
                    scan$paths[[k]],
                    bullets = c(x = "Its row groups are not the ones it had.",
                                i = "Call `read_parquet_gpu()` again."))
    }
  }

  queue <- stream_chunks(est$bytes, budget * stream_chunk_fraction)
  seen <- character()
  parts <- list()
  part_bytes <- 0
  template <- NULL
  rows_read <- 0
  chunks <- 0L
  repeat {
    if (length(queue) == 0L) break
    pos <- queue[[1L]]
    queue <- queue[-1L]
    res <- tryCatch(
      withCallingHandlers(
        stream_chunk(scan, src_schema, est, pos, bare, summ, plan, chain_schema),
        # (a warning the chain raises once per call in one piece, as for the
        # integer overflow of an expression, is raised once for the whole scan)
        warning = function(w) {
          key <- paste(class(w)[[1L]], conditionMessage(w))
          if (key %in% seen) {
            tryInvokeRestart("muffleWarning")
          } else {
            seen[[length(seen) + 1L]] <<- key
          }
        }
      ),
      error = function(e) if (is_gpu_oom_error(e)) e else stop(e)
    )
    if (inherits(res, "error")) {
      # A chunk that ran out of memory (an estimate too low) is read again in two
      if (length(pos) > 1L) {
        h <- length(pos) %/% 2L
        queue <- c(list(pos[seq_len(h)], pos[-seq_len(h)]), queue)
        next
      }
      rlang::abort(
        c(sprintf("Can't read a row group of %s: about %s do not fit the memory budget of %s.",
                  parquet_files_label(scan$paths), stream_bytes_text(est$bytes[[pos]]), stream_bytes_text(budget)),
          i = "Write the file with smaller row groups (`row_group_size` of `write_parquet_gpu()`), or raise `cuplyr.stream_budget`."),
        class = "cuplyr_error_stream_too_large", verb = "read_parquet_gpu()", budget = budget,
        bytes = est$bytes[[pos]], parent = res, call = NULL
      )
    }
    chunks <- chunks + 1L
    rows_read <- rows_read + res$rows
    if (res$empty) {
      if (is.null(template)) template <- res$ptr
      next
    }
    parts[[length(parts) + 1L]] <- res$ptr
    part_bytes <- part_bytes + res$bytes
    if (is.null(summ)) {
      if (part_bytes > keep_limit) {
        abort_stream_too_large(if (grepl("^collect", consumer)) "the result" else "its input", consumer, budget,
                               bytes = part_bytes)
      }
    } else if (part_bytes > keep_limit / 2 && length(parts) >= 2L) {
      folded <- wrap_gpu_call("stream_fold", stream_combine(parts, summ, plan))
      parts <- list(folded)
      part_bytes <- gpu_table_bytes(folded)
      if (part_bytes > keep_limit) {
        abort_stream_too_large("the groups of the summary", consumer, budget, bytes = part_bytes)
      }
      # (the partials folded stay in memory until R collects them)
      if (part_bytes > budget / 32) invisible(gc())
    }
  }
  .stream_state$last <- list(chunks = chunks, rows_read = rows_read)

  ptr <- if (is.null(summ)) {
    if (length(parts) == 0L) {
      template
    } else if (length(parts) == 1L) {
      parts[[1L]]
    } else {
      wrap_gpu_call("stream_concat", gpu_bind_rows_aligned(parts))
    }
  } else if (length(parts) == 0L) {
    # every chunk is empty: the summary of no rows, as it is without streaming
    empty <- summ
    empty$input <- ast_source(chain_schema)
    wrap_gpu_call("stream_summarise", lower_summarise(empty, template))
  } else {
    wrap_gpu_call("stream_merge", stream_merge(parts, summ, plan, chain_schema))
  }
  ast_source(infer_schema_memo(node), source_ptr = ptr)
}

# One chunk: read the row groups `pos`, run the chain, reduce to partial
# aggregates when there is a summary. The tables it makes are released when it
# returns, but the result.
stream_chunk <- function(scan, src_schema, est, pos, bare, summ, plan, chain_schema) {
  row_groups <- stream_row_groups(est, pos, length(scan$paths))
  wrap_gpu_call("stream_chunk", {
    read <- lower_scan(scan, src_schema, row_groups = row_groups, verified = TRUE)
    rows <- parquet_state$last$rows_read
    out <- lower_and_execute(bare, read)
    empty <- gpu_dim(out)[[1L]] == 0L
    ptr <- if (!is.null(summ) && !empty) stream_partial(out, summ, plan, chain_schema) else out
    list(ptr = ptr, empty = empty, rows = rows, bytes = gpu_table_bytes(ptr))
  })
}

# -----------------------------------------------------------------------------
# Partial aggregates and their merge
# -----------------------------------------------------------------------------
#
# Every aggregation of the summarise becomes one or two partial columns, a
# chunk's partial table is the group keys then those columns, and a merge
# aggregates the concatenated partial tables by the keys again:
#
#   n()           count (row count)            merged by sum
#   sum(x)        sum, as a double             merged by sum
#   mean(x)       sum, as a double, + count    both summed; sum / count at the end
#                 (the rows when na.rm = FALSE, the values that are not NA else)
#   min/max(x)    min/max, no empty-group      merged by min/max with the call's
#                 identity                     own na.rm and identity
#   any/all(x)    any/all (three-valued)       merged by any/all, same na.rm
#
# The merge reuses gpu_summarise() with the call's own na.rm, so NA propagation
# (a group with an NA in any chunk) and the empty-group identity of min()/max()
# (Inf and dplyr's warning, only for a group with no value in any chunk) come out
# as they do without chunks. A sum that leaves R's integer range across chunks
# is a double, as it is in one piece.

# The partial columns of `aggs`: `list(m, kinds, parts, partial, valid, col)`.
# `partial` are the aggregations a chunk runs (output named `.stream_p<j>`),
# `valid` the columns of 0/1 "value is not NA" a mean(na.rm = TRUE) counts,
# `parts[[i]]` the partial columns of aggregation i.
stream_agg_plan <- function(aggs) {
  partial <- list()
  kinds <- character()
  valid <- list()
  parts <- vector("list", length(aggs))
  add <- function(kind, agg) {
    j <- length(partial) + 1L
    agg$output_col <- paste0(".stream_p", j)
    partial[[j]] <<- agg
    kinds[[j]] <<- kind
    j
  }
  for (i in seq_along(aggs)) {
    a <- aggs[[i]]
    fn <- .subset2(a, "fn")
    na_rm <- isTRUE(.subset2(a, "na_rm"))
    parts[[i]] <- switch(fn,
      n = add("cnt", make_aggregation("", NA_character_, "n")),
      sum = add("sum", make_aggregation("", .subset2(a, "input_col"), "sum", .subset2(a, "input_type"), na_rm = na_rm)),
      mean = {
        s <- add("sum", make_aggregation("", .subset2(a, "input_col"), "sum", .subset2(a, "input_type"), na_rm = na_rm))
        k <- if (na_rm) {
          tmp <- paste0(".stream_v", length(valid) + 1L)
          valid[[length(valid) + 1L]] <- list(name = tmp, col = .subset2(a, "input_col"))
          add("cnt", make_aggregation("", tmp, "sum", "INT32", na_rm = FALSE))
        } else {
          add("cnt", make_aggregation("", NA_character_, "n"))
        }
        c(s, k)
      },
      min = , max = add("minmax", make_aggregation("", .subset2(a, "input_col"), fn, .subset2(a, "input_type"),
                                                   na_rm = na_rm, identity = FALSE)),
      any = , all = add("bool", make_aggregation("", .subset2(a, "input_col"), fn, .subset2(a, "input_type"),
                                                 na_rm = na_rm)),
      stop("Internal error: no partial aggregate for `", fn, "()`.", call. = FALSE)
    )
  }
  list(m = length(partial), kinds = kinds, parts = parts, partial = partial, valid = valid,
       col = vapply(partial, function(p) .subset2(p, "output_col"), ""))
}

# gpu_summarise() over `ptr` (columns `names`) by the columns `group_idx` (0-based)
# with `aggs` whose input is `agg_idx` (0-based, one per aggregation, ignored for
# n()).
stream_gpu_summarise <- function(ptr, group_idx, agg_idx, aggs, group_order, identity = NULL) {
  fns <- vapply(aggs, function(a) .subset2(a, "fn"), "")
  gpu_summarise(
    ptr, group_idx, agg_idx, fns,
    vapply(aggs, function(a) isTRUE(.subset2(a, "na_rm")), NA),
    rep(NA_real_, length(aggs)),
    identity %||% vapply(aggs, function(a) isTRUE(.subset2(a, "identity")), NA),
    group_order
  )
}

# The partial aggregates of one chunk's chain output `out`: the keys, then the
# partial columns, the integer ones (counts, sums) as doubles so that every
# chunk has the same types.
stream_partial <- function(out, summ, plan, chain_schema) {
  names <- chain_schema$names
  for (v in plan$valid) {
    schema <- list(names = names, types = rep("FLOAT64", length(names)))
    ir <- ir_call("!", list(ir_call("is.na", list(ir_col(v$col)))))
    out <- gpu_mutate_expr(out, list(ir_bind(ir, schema)), v$name, "INT32", names)
    names <- c(names, v$name)
  }
  groups <- .subset2(summ, "groups")
  ng <- length(groups)
  agg_idx <- vapply(plan$partial, function(p) {
    col <- .subset2(p, "input_col")
    if (is.na(col)) 0L else match(col, names) - 1L
  }, 0L)
  res <- stream_gpu_summarise(out, match(groups, names) - 1L, agg_idx, plan$partial,
                              .subset2(summ, "group_order") %||% "keys")
  types <- gpu_col_types(res)
  for (j in which(plan$kinds %in% c("cnt", "sum"))) {
    if (identical(types[[ng + j]], "int")) res <- gpu_cast_column(res, ng + j - 1L, "FLOAT64")
  }
  res
}

# The aggregations that merge the partial columns (the result is read by
# position, the output names do not matter): `final = FALSE` keeps the partial
# layout and drops the identity of min()/max(), so partials can be combined
# again before the end; `final = TRUE` merges for the result, with the identity
# of the call.
stream_merge_aggs <- function(aggs, plan, final) {
  out <- vector("list", plan$m)
  for (i in seq_along(aggs)) {
    a <- aggs[[i]]
    na_rm <- isTRUE(.subset2(a, "na_rm"))
    for (j in plan$parts[[i]]) {
      kind <- plan$kinds[[j]]
      name <- plan$col[[j]]
      agg <- if (kind == "cnt") {
        make_aggregation(name, name, "sum", "FLOAT64", na_rm = FALSE)
      } else if (kind == "sum") {
        make_aggregation(name, name, "sum", "FLOAT64", na_rm = na_rm)
      } else {
        a$input_col <- name
        a$output_col <- name
        if (!final) a$identity <- FALSE
        a
      }
      out[[j]] <- agg
    }
  }
  out
}

# Concatenate partial tables and aggregate them by the keys again, keeping the
# partial layout.
stream_combine <- function(parts, summ, plan) {
  aggs <- .subset2(summ, "aggregations")
  ng <- length(.subset2(summ, "groups"))
  tbl <- if (length(parts) == 1L) parts[[1L]] else gpu_bind_rows_aligned(parts)
  merge <- stream_merge_aggs(aggs, plan, final = FALSE)
  stream_gpu_summarise(tbl, seq_len(ng) - 1L, ng + seq_len(plan$m) - 1L, merge,
                       .subset2(summ, "group_order") %||% "keys")
}

# The final result: the partial tables merged and each aggregation finished, as
# lower_summarise() leaves its result (keys, then the aggregations in order, an
# aggregate named like a key replacing it).
stream_merge <- function(parts, summ, plan, chain_schema) {
  aggs <- .subset2(summ, "aggregations")
  groups <- .subset2(summ, "groups")
  ng <- length(groups)
  tbl <- if (length(parts) == 1L) parts[[1L]] else gpu_bind_rows_aligned(parts)
  merge <- stream_merge_aggs(aggs, plan, final = TRUE)
  res <- stream_gpu_summarise(tbl, seq_len(ng) - 1L, ng + seq_len(plan$m) - 1L, merge,
                              .subset2(summ, "group_order") %||% "keys")

  # min()/max() of a group with no value in any chunk: Inf and dplyr's warning
  hits <- attr(res, "identity_rows")
  if (any(lengths(hits) > 0L)) {
    hits_of <- vector("list", length(aggs))
    for (i in seq_along(aggs)) {
      if (.subset2(aggs[[i]], "fn") %in% c("min", "max")) hits_of[i] <- list(hits[[plan$parts[[i]]]])
    }
    lower_summarise_hits(summ, aggs, hits_of, res, tbl, chain_schema)
  }

  # an integer count or sum: an integer unless some group's value leaves R's
  # integer range (then the whole column is a double, as in one piece)
  col_of <- vapply(plan$parts, function(p) ng + p[[1L]], 0L)
  narrow <- which(vapply(aggs, function(a) {
    identical(.subset2(a, "fn"), "n") ||
      (identical(.subset2(a, "fn"), "sum") && identical(unname(.subset2(a, "output_type")), "INT32"))
  }, NA))
  if (length(narrow) > 0L) {
    vals <- gpu_collect(gpu_select(res, col_of[narrow] - 1L), paste0("v", seq_along(narrow)))
    for (k in seq_along(narrow)) {
      v <- vals[[k]]
      over <- length(v) > 0L && any(abs(v) > 2147483647, na.rm = TRUE)
      if (!over) {
        res <- gpu_cast_column(res, col_of[[narrow[[k]]]] - 1L, "INT32")
      } else if (!identical(.subset2(summ, "on_sum_overflow"), "double")) {
        abort_sum_overflow()
      }
    }
  }

  # a mean is its sum over its count
  means <- which(vapply(aggs, function(a) identical(.subset2(a, "fn"), "mean"), NA))
  final_col <- col_of
  if (length(means) > 0L) {
    ncol <- ng + plan$m
    nm <- paste0(".c", seq_len(ncol))
    schema <- list(names = nm, types = rep("FLOAT64", ncol))
    exprs <- lapply(means, function(i) {
      p <- plan$parts[[i]]
      ir_bind(ir_call("/", list(ir_col(nm[[ng + p[[1L]]]]), ir_col(nm[[ng + p[[2L]]]]))), schema)
    })
    out_names <- paste0(".stream_mean", seq_along(means))
    res <- gpu_mutate_expr(res, exprs, out_names, rep("FLOAT64", length(means)), nm)
    final_col[means] <- ncol + seq_along(means)
  }
  res <- gpu_select(res, c(seq_len(ng), final_col) - 1L)

  agg_names <- vapply(aggs, function(a) .subset2(a, "output_col"), "")
  out_idx <- summarise_output_index(groups, agg_names)
  if (!identical(out_idx, seq_along(out_idx))) res <- gpu_select(res, out_idx - 1L)
  res
}

# -----------------------------------------------------------------------------
# The errors
# -----------------------------------------------------------------------------

# `cuplyr_error_stream_too_large` for `what` ("its input", "the result", ...), which
# `consumer` (the verb above it, or "collect() or compute()") needs whole: more than
# the quarter of the memory budget a result may use.
abort_stream_too_large <- function(what, consumer, budget, bytes = NULL) {
  size <- if (!is.null(bytes)) sprintf(" (at least %s)", stream_bytes_text(bytes)) else ""
  collecting <- grepl("^collect", consumer)
  head <- if (collecting) {
    sprintf("Can't collect the result of a parquet plan larger than GPU memory: %s%s is too large to hold.",
            what, size)
  } else {
    sprintf("Can't run `%s` on a parquet plan larger than GPU memory: %s%s is too large to hold.",
            consumer, what, size)
  }
  tip <- if (collecting) {
    "Use `filter()` or `select()` to keep fewer rows or columns, or reduce the data with a `summarise()` before `collect()`."
  } else {
    sprintf("`%s` needs the whole table. Use `filter()` or `select()` before it to keep less, or reduce the data with a `summarise()` of `n()`, `sum()`, `mean()`, `min()`, `max()`, `any()` or `all()` first.",
            consumer)
  }
  rlang::abort(
    c(head,
      x = sprintf("The memory budget is %s (`cuplyr.stream_budget`); a result may use a quarter of it.",
                  stream_bytes_text(budget)),
      i = tip),
    class = "cuplyr_error_stream_too_large", verb = consumer, budget = budget, bytes = bytes,
    call = NULL
  )
}

# An eager `read_parquet_gpu(lazy = FALSE)` reads the whole file: refused, before
# the read, when its columns (strings counted at the footer's size, a lower
# bound) would not fit the budget.
stream_check_eager <- function(scan) {
  budget <- stream_budget()
  if (is.infinite(budget)) return(invisible())
  est <- stream_estimate(scan)
  if (is.null(est)) return(invisible())
  total <- sum(est$bytes)
  if (total <= budget) return(invisible())
  rlang::abort(
    c(sprintf("Can't read %s into GPU memory: its columns need about %s and the memory budget is %s.",
              parquet_files_label(scan$paths), stream_bytes_text(total), stream_bytes_text(budget)),
      x = "An eager read holds the whole file on the GPU (`cuplyr.stream_budget` is the memory a read may use).",
      i = "Use `read_parquet_gpu(lazy = TRUE)` and `filter()`, `select()` or `summarise()` before `collect()`: the file is then read in chunks."),
    class = "cuplyr_error_stream_too_large", verb = "read_parquet_gpu()", budget = budget, bytes = total,
    call = NULL
  )
}

# -----------------------------------------------------------------------------
# summarise() at the verb
# -----------------------------------------------------------------------------

# summarise_run_now() computes the input of a lazy summarise whose result type
# depends on the data (an integer sum(), an integer min()/max()). When that
# input is a row-by-row chain over a parquet scan that streams, the chain and
# the summary run together chunk by chunk instead, and the input is never
# materialised. NULL when the plan does not stream that way (the caller computes
# the input as before); else the result table (types not yet reconciled).
stream_run_now <- function(.data, aggregations, retained_groups, group_order) {
  ops <- .subset2(.data, "lazy_ops")
  if (!inherits(ops, "ast_node") || !stream_plan_may_stream(ops)) return(NULL)
  node <- ast_summarise(input_node(.data), aggregations, .subset2(.data, "groups"), retained_groups,
                        on_sum_overflow = "double", group_order = group_order)
  x <- push_op(.data, node)
  optimized <- optimize_ast(.subset2(x, "lazy_ops"))
  m <- stream_match(optimized)
  if (is.null(m) || is.null(m$summ)) return(NULL)
  if (is.null(stream_decide(.subset2(m$src, "scan"), stream_budget()))) return(NULL)
  compute(x)
}
