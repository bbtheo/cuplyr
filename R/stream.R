# Streaming execution of parquet plans larger than GPU memory (#9).
#
# A lazy `read_parquet_gpu()` plan reads its file in one piece. When the columns
# the optimized plan reads would take more than the memory budget
# (`cuplyr.stream_budget`, by default the memory cuplyr can allocate), the part
# of the plan that works row by row runs on chunks of whole row groups instead:
#
#   scan -> [select / rename / filter / mutate ...] -> [one mergeable summarise]
#                                                   or [head(n) of the rows]
#
# Each chunk is read (the reader's pushed filter and projection apply), run
# through that chain and released before the next one. The chunks' results are
# concatenated, or, for a summarise, reduced to partial aggregates that are
# combined by the group keys at the end; a head() stops reading once it has its
# rows. Everything above that part of the plan (arrange, joins, windows, a
# summary that cannot be merged, ...) runs on the materialised result as usual.
#
# One decision per scan, before anything runs, from the footers: every
# estimate covers only the row groups the reader's statistics filter keeps for
# the scan's pushed predicates (libcudf's own pruning, gpu_parquet_row_groups_kept()),
# and chunks are made of those row groups only.
#
# * `hi` (what the columns most likely decode to) over the budget: the part
#   streams, and a result of it that has to be held (the concatenated chunks
#   under an arrange, a join, a collect(); the folded groups of a summary) is
#   refused with `cuplyr_error_stream_too_large`, naming the verb that needs it,
#   once its measured size passes a quarter of the budget while the scan, as
#   measured so far (the bytes the chunks read, the rest of `hi` scaled by how
#   far `hi` was from them), still looks over the budget;
# * `hi` within the budget: the plan runs as it always did, in one piece,
#   except that a part ending in a mergeable summarise or a head() streams when
#   `hi` is over half the budget (the chunks keep the memory it holds low); such
#   a run refuses nothing.
#
# A scan read in one piece while a plan runs (a table the plan uses twice, a
# join's check of its keys) is refused before the read only
# when `lo`, the footer's lower bound of its kept row groups, is over the
# budget; an eager read (no predicates) the same. Nothing is run twice: an
# estimate that is too low ends as the out-of-memory error it would be without
# streaming (`cuplyr_error_gpu_oom`). The estimates' known gaps are listed at
# stream_estimate(). The default budget is read again, after R's collector has
# run, before an estimate counts as over it (stream_over()).
#
# `stream_rewrite()` is the one entry (stream_compute(), from compute_plan()): it
# walks the optimized plan, runs each streamable part that needs it and returns
# the plan with that part replaced by a source holding its result. A plan whose
# scans fit, and every plan without a parquet scan, is returned untouched.

# Fractions of the budget (see the file comment).
stream_fit_fraction <- 0.5    # a scan that fits streams only past this part, and only when it pays
stream_chunk_fraction <- 0.125  # estimated bytes of the row groups of one chunk
stream_keep_fraction <- 0.25  # what the materialised result of the chain may take

.stream_state <- new.env(parent = emptyenv())

# Internal test hook: NULL when no plan streamed since the last `reset = TRUE`,
# else `list(chunks, rows_read)` of the last streamed scan: the chunks read
# (a chunk that ran out of memory and was split counts as its halves) and the
# rows the reader returned in them. Kept up to date chunk by chunk, so a run
# that then raises an error leaves what it had read.
stream_last_run <- function(reset = FALSE) {
  last <- .stream_state$last
  if (isTRUE(reset)) .stream_state$last <- NULL
  last
}

# The bytes of GPU memory a parquet plan may use: `cuplyr.stream_budget`, else
# what cuplyr can allocate now (under the test memory cap, what is left of it).
# Inf (no GPU figure, or the option) never streams.
stream_budget <- function(opt = cuplyr_opt("stream_budget")) {
  budget <- opt
  if (is.na(budget)) {
    budget <- gpu_allocatable_bytes()
    if (is.na(budget)) budget <- Inf
  }
  budget
}

# The state of one run of a plan: the budget (read once), whether the option set
# it (`fixed`; else it is the memory cuplyr can allocate) and whether it is a dry
# run (explain(): nothing runs, the scans that would stream are recorded in
# `lines`, by the address of their scan record).
stream_ctx <- function(dry = FALSE) {
  ctx <- new.env(parent = emptyenv())
  opt <- cuplyr_opt("stream_budget")
  ctx$fixed <- !is.na(opt)
  ctx$budget <- stream_budget(opt)
  ctx$collected <- FALSE
  ctx$dry <- dry
  ctx$lines <- list()
  ctx
}

# Is `bytes` over the budget of `ctx`, times `fraction`? The default budget is the
# memory cuplyr can allocate, and tables R has dropped but not collected yet
# still hold theirs until their finalizers run. So before an estimate counts as
# over it (to stream a scan, to refuse a read), they are collected, once a run,
# as the out-of-memory retry does (F58), and the budget is read again. A budget
# the option set, and every estimate within the budget, cost nothing.
stream_over <- function(ctx, bytes, fraction = 1) {
  if (bytes <= ctx$budget * fraction) return(FALSE)
  if (ctx$fixed || ctx$collected) return(TRUE)
  ctx$collected <- TRUE
  # (gc() runs the finalizers it finds: the tables' memory is back in cuplyr's
  # resource, which gpu_allocatable_bytes() counts; trimming the resource with
  # gpu_gc() would only move it from one term of that sum to the other)
  invisible(gc(full = TRUE))
  budget <- gpu_allocatable_bytes()
  ctx$budget <- if (is.na(budget)) Inf else budget
  bytes > ctx$budget * fraction
}

# The sentence of an error that says what the budget is and where it came from.
stream_budget_text <- function(budget, fixed) {
  if (isTRUE(fixed)) {
    sprintf("The memory budget is %s (`cuplyr.stream_budget`).", stream_bytes_text(budget))
  } else {
    sprintf("The memory budget is %s, the GPU memory cuplyr can allocate now (the option `cuplyr.stream_budget` sets another).",
            stream_bytes_text(budget))
  }
}

# -----------------------------------------------------------------------------
# Size estimates and chunks
# -----------------------------------------------------------------------------

# Device bytes per row of a column by the type the reader returns, and of the
# type the read converts it to (normalise(), src/io_parquet.cpp; the same type
# when it keeps it). While a column is converted both are held, which is what
# `hi` counts for each column; `lo` counts only what the read is sure to hold at
# some point: the columns as the reader returns them, or as converted, whichever
# is more.
stream_type_bytes <- c(
  BOOL8 = 1, INT8 = 1, UINT8 = 1, INT16 = 2, UINT16 = 2, INT32 = 4, UINT32 = 4,
  INT64 = 8, UINT64 = 8, FLOAT32 = 4, FLOAT64 = 8, DECIMAL32 = 4, DECIMAL64 = 8,
  DECIMAL128 = 16, TIMESTAMP_DAYS = 4, TIMESTAMP_SECONDS = 8, TIMESTAMP_MILLISECONDS = 8,
  TIMESTAMP_MICROSECONDS = 8, TIMESTAMP_NANOSECONDS = 8
)
stream_converted_bytes <- c(
  INT8 = 4, UINT8 = 4, INT16 = 4, UINT16 = 4, UINT32 = 8, UINT64 = 8, FLOAT32 = 8,
  DECIMAL32 = 8, DECIMAL64 = 8, DECIMAL128 = 8, TIMESTAMP_SECONDS = 8,
  TIMESTAMP_MILLISECONDS = 8, TIMESTAMP_NANOSECONDS = 8
)

# The device bytes a read of `scan` takes, row group by row group, for the
# columns it reads: fixed-width types from the row counts (exact), a string's
# offsets from the row counts and its characters from the footer (the writer's
# unencoded byte count when it has one; else the pages' size, a lower bound,
# and for a dictionary-encoded column a guess at the most, `hi`, see
# src/parquet_footer.cpp). Plus a null mask per column. NULL when the scan has
# no row group facts (a record from before they existed).
#
# Known gaps, where `hi` can be under what the read takes (the read then runs
# out of memory as it would without streaming):
# * a string chunk without the writer's unencoded byte count whose pages are
#   DELTA_BYTE_ARRAY (shared prefixes are stored once) or DELTA_LENGTH_BYTE_ARRAY
#   (no 4-byte lengths to subtract) is counted at its pages' size less 4 bytes a
#   value, under its decoded size;
# * a dictionary-encoded chunk whose min/max statistics are missing or truncated
#   by the writer gets no guess from their length: `hi` is its pages' size;
# * a FIXED_LEN_BYTE_ARRAY column the reader returns as STRING has no footer
#   figure of ours and is counted from libcudf's uncompressed size less 4 bytes
#   a value, which it does not have;
# * a type not in `stream_type_bytes` (LIST, STRUCT, ...) counts 8 bytes a row,
#   whatever its children hold.
# The decoded size of a string column also includes what the reader allocates
# while decoding (page buffers), which no estimate here counts.
# @return `list(lo, hi, file, index)`: per row group, in file order, its
#   estimated bytes (a lower bound and the figure to stream by), its file's
#   position and its 0-based index in the file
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
  conv <- unname(stream_converted_bytes[types[!is_str]])
  fixed_lo <- max(sum(width), sum(ifelse(is.na(conv), width, conv)))
  fixed_hi <- sum(width) + sum(conv, na.rm = TRUE)
  other <- length(cols) / 8 + 4 * sum(is_str)
  n <- lengths(rows)
  count <- unlist(rows, use.names = FALSE)
  lo <- count * (fixed_lo + other)
  hi <- count * (fixed_hi + other)
  rg_lo <- .subset2(scan, "rg_str")
  rg_hi <- .subset2(scan, "rg_str_hi") %||% rg_lo
  pick <- function(src, nm) {
    unlist(lapply(seq_along(rows), function(k) {
      v <- .subset2(.subset2(src, k), nm)
      if (is.null(v) || length(v) != n[[k]]) return(rep(0, n[[k]]))
      v[is.na(v)] <- 0
      v
    }), use.names = FALSE)
  }
  for (nm in cols[is_str]) {
    lo <- lo + pick(rg_lo, nm)
    hi <- hi + pick(rg_hi, nm)
  }
  list(
    lo = lo, hi = pmax(hi, lo),
    file = rep.int(seq_along(rows), n),
    index = unlist(lapply(n, function(m) seq_len(m) - 1L), use.names = FALSE)
  )
}

# `est` (stream_estimate()) cut to the row groups a read of `scan` returns rows
# of: those the reader's statistics filter keeps for the scan's pushed
# predicates (gpu_parquet_row_groups_kept(): libcudf's own pruning, from the
# footers). `est` itself when nothing is pushed or the footers can't be filtered
# (every row group is then counted, as the read would read them).
stream_prune <- function(scan, est) {
  atoms <- unlist(lapply(.subset2(scan, "predicates"), `[[`, "atoms"), recursive = FALSE, use.names = FALSE)
  if (length(atoms) == 0L || length(est$lo) == 0L) return(est)
  paths <- .subset2(scan, "paths")
  kept <- tryCatch(gpu_parquet_row_groups_kept(paths, atoms), error = function(e) NULL)
  if (!is.list(kept) || length(kept) != length(paths)) return(est)
  keep <- logical(length(est$lo))
  for (k in seq_along(kept)) {
    keep[est$file == k & est$index %in% kept[[k]]] <- TRUE
  }
  lapply(est, function(v) v[keep])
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

# The same for a read that stops early (a head()): the first chunk is one row
# group, each next one twice the bytes of the one before, up to `target`.
stream_chunks_growing <- function(bytes, target) {
  n <- length(bytes)
  out <- list()
  i <- 1L
  size <- bytes[[1L]]
  while (i <= n) {
    j <- i
    acc <- 0
    cap <- min(size, target)
    while (j <= n && (j == i || acc + bytes[[j]] <= cap)) {
      acc <- acc + bytes[[j]]
      j <- j + 1L
    }
    out[[length(out) + 1L]] <- i:(j - 1L)
    i <- j
    size <- size * 2
  }
  out
}

# The `row_groups` argument of the reader for the row groups `pos` of `est`: one
# integer vector of 0-based indices per file.
stream_row_groups <- function(est, pos, n_files) {
  lapply(seq_len(n_files), function(k) est$index[pos[est$file[pos] == k]])
}

# Does the scan stream under `ctx`? `pays`: the part of the plan above it makes
# streaming worth it even when the scan fits (a mergeable summarise, a head()).
# The estimate is over the row groups the scan's pushed predicates keep (looked
# up only when the whole file is large enough to matter). NULL when it does not
# stream, else `list(est, total, budget, refuse, fixed)`: `est` the kept row
# groups, `total` their `hi`, `budget` what sizes the chunks, `refuse` whether
# a result too large to hold may be an error (the scan is over the budget; a
# scan that fits is never refused) and `fixed` whether the option set the
# budget.
stream_decide <- function(scan, ctx, pays = FALSE) {
  if (is.infinite(ctx$budget)) return(NULL)
  est <- stream_estimate(scan)
  if (is.null(est)) return(NULL)
  fraction <- if (pays) stream_fit_fraction else 1
  if (sum(est$hi) <= ctx$budget * fraction) return(NULL)
  est <- stream_prune(scan, est)
  hi <- sum(est$hi)
  # (over the whole budget, the default one is read again first: stream_over())
  over <- stream_over(ctx, hi)
  budget <- ctx$budget
  if (hi <= budget * fraction || (!over && length(est$hi) < 2L)) return(NULL)
  list(est = est, total = hi, budget = budget, refuse = over, fixed = ctx$fixed)
}

# "512 MB" (1024-based), for messages and plan text.
stream_bytes_text <- function(x) {
  if (!is.finite(x)) return(as.character(x))
  units <- c("B", "KB", "MB", "GB", "TB")
  k <- if (x < 1) 1L else min(floor(log(x, 1024)), 4L) + 1L
  v <- x / 1024^(k - 1L)
  paste(format(signif(v, 3), trim = TRUE, scientific = FALSE), units[[k]])
}

# The line `explain()` prints under a parquet scan that streams, else NULL (the
# scans that stream are those stream_explain_lines() found for this print, by
# the address of the printed scan record).
stream_scan_line <- function(scan) {
  lines <- .stream_state$explain
  if (is.null(lines)) NULL else lines[[obj_address(scan)]]
}

# The parquet scan records of a plan in a fixed order: a join's left side before
# its right, and the definition of a shared subtree (`defs`, plan_share()) in
# place of each of its stubs, so that the plan a run lowers and the plan
# explain() prints list the same scans in the same order.
stream_plan_scans <- function(node, defs = NULL) {
  out <- list()
  walk <- function(node) {
    while (!is.null(node)) {
      type <- .subset2(node, "type")
      if (identical(type, "source")) {
        id <- .subset2(node, "shared")
        scan <- .subset2(node, "scan")
        if (!is.null(id)) {
          if (!is.null(defs)) walk(.subset2(defs, id))
        } else if (!is.null(scan) && identical(.subset2(scan, "format"), "parquet")) {
          out[[length(out) + 1L]] <<- scan
        }
        return(invisible())
      }
      if (identical(type, "join")) {
        walk(.subset2(node, "left"))
        node <- .subset2(node, "right")
      } else {
        node <- .subset2(node, "input")
      }
    }
  }
  walk(node)
  out
}

# The lines explain() prints under the scans of `printed` (the plan it prints of
# the lazy plan `root`, as written or optimized) that the run of `root` would
# stream: a dry run of stream_rewrite() over the plan as compute_plan() would
# run it (a table the plan uses twice is read whole, so it is not among them),
# its scans matched to the printed ones in order (stream_plan_scans()). A named
# list by the address of the printed scan record; NULL when none streams.
stream_explain_lines <- function(root, ptr, printed) {
  if (!plan_has_scan(root)) return(NULL)
  ctx <- stream_ctx(dry = TRUE)
  if (is.infinite(ctx$budget)) return(NULL)
  # (a line is never worth failing a print for)
  tryCatch({
    shared <- plan_share_plan(root, ptr)
    plan <- if (is.null(shared)) optimize_ast(root) else shared$main
    stream_rewrite(plan, NULL, ctx)
    if (length(ctx$lines) == 0L) return(NULL)
    run <- stream_plan_scans(plan, shared$defs)
    out <- list()
    j <- 1L
    for (s in stream_plan_scans(printed)) {
      # the run's next scan of the same files
      k <- j
      while (k <= length(run) && !identical(.subset2(run[[k]], "paths"), .subset2(s, "paths"))) k <- k + 1L
      if (k > length(run)) next
      line <- ctx$lines[[obj_address(run[[k]])]]
      if (!is.null(line)) out[[obj_address(s)]] <- line
      j <- k + 1L
    }
    if (length(out) == 0L) NULL else out
  }, error = function(e) NULL)
}

# The parquet scan at the bottom of a chain without joins (as summarise_run_now()
# hands it, before anything is optimized), else NULL. No memory state is read.
stream_plan_scan <- function(ops) {
  node <- ops
  while (!is.null(node) && !identical(.subset2(node, "type"), "source")) {
    if (identical(.subset2(node, "type"), "join")) return(NULL)
    node <- .subset2(node, "input")
  }
  scan <- .subset2(node, "scan")
  if (is.null(scan) || !identical(.subset2(scan, "format"), "parquet")) NULL else scan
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
# input only, whatever the other rows hold. (A filter on a grouped table whose
# predicates call no window function is that too: a call that reads the group
# is a window function, planned as a window node below the filter.)
stream_node_row_local <- function(node) {
  switch(.subset2(node, "type"),
    select = , rename = , barrier = TRUE,
    filter = !isTRUE(.subset2(node, "rowwise")) &&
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

# Is `node` the first rows of the table: head(n), slice_head(n) with a count
# (not a proportion, nor all but the last rows)?
stream_slice_head <- function(node) {
  n <- .subset2(node, "amount")
  identical(.subset2(node, "mode"), "head") && !isTRUE(.subset2(node, "is_prop")) &&
    is.numeric(n) && length(n) == 1L && is.finite(n) && n >= 1
}

# What `node` is, if it can stream: `list(summ, limit, chain, src)`: the summarise
# on top (or NULL), the row limit of a head() on top (or NULL), the row-by-row
# chain under them and its parquet source. NULL when the node is not the top of
# such a part.
stream_match <- function(node) {
  summ <- NULL
  limit <- NULL
  chain <- node
  type <- .subset2(node, "type")
  if (identical(type, "summarise")) {
    chain <- .subset2(node, "input")
    if (!stream_mergeable(node)) return(NULL)
    summ <- node
  } else if (identical(type, "slice") && stream_slice_head(node)) {
    chain <- .subset2(node, "input")
    limit <- .subset2(node, "amount")
  }
  src <- stream_chain_scan(chain)
  if (is.null(src)) return(NULL)
  list(summ = summ, limit = limit, chain = chain, src = src)
}

# The dplyr call a node stands for, for the error that says what needs the whole
# table.
stream_verb_name <- function(node) {
  switch(.subset2(node, "type"),
    arrange = "arrange()", summarise = "summarise()", mutate = "mutate()",
    window = "mutate() or filter() with a window function", filter = "filter()",
    distinct = "distinct()", slice = switch(as.character(.subset2(node, "mode")),
      head = "head() or slice_head()", tail = "tail() or slice_tail()", "slice()"),
    reframe = "reframe()",
    join = paste0(.subset2(node, "join_type"), "_join()"),
    paste0(.subset2(node, "type"), "()")
  )
}

# The dplyr verbs whose `tbl_gpu` method, running on the call stack, names the
# verb a plan was computed for (a verb that runs its input at the call, a CPU
# step, ...).
stream_verbs <- c(
  "filter", "mutate", "transmute", "summarise", "summarize", "arrange", "distinct", "slice",
  "slice_head", "slice_tail", "slice_min", "slice_max", "slice_sample", "count", "tally",
  "add_count", "add_tally", "reframe", "group_by", "ungroup", "rowwise", "relocate", "rename",
  "rename_with", "select", "pull", "head", "tail", "left_join", "right_join", "inner_join",
  "full_join", "semi_join", "anti_join", "nest_join", "cross_join", "bind_rows", "bind_cols",
  "union", "union_all", "intersect", "setdiff", "symdiff", "nest", "group_modify"
)

# The verb a plan is being computed for, when nothing in the plan says: the
# innermost `<verb>.tbl_gpu` method of this package on the call stack (a
# summarise() that runs its input at the call, a CPU step's input, ...), else
# collect() or compute(). Frames are matched by their function, not by the name
# they were called by, so a user's own `mutate()` on a data frame or a function
# called `filter` is never taken for one; and the search stops at a collect() or
# compute() of a `tbl_gpu` called from code that is not this package's (the
# user's own collect(), even inside a verb's arguments). Messages only: the
# answer never changes what runs. (Passing the verb down from every place that
# computes a plan at a verb would touch some twenty call sites for the same
# answer.)
stream_consumer_verb <- function() {
  ns <- topenv(environment(stream_consumer_verb))
  fallback <- "collect() or compute()"
  method <- function(v) get0(paste0(v, ".tbl_gpu"), envir = ns, mode = "function", inherits = FALSE)
  ends <- Filter(Negate(is.null), list(method("collect"), method("compute")))
  verbs <- lapply(stream_verbs, method)
  ours <- function(f) {
    is.function(f) && !is.primitive(f) && identical(topenv(environment(f)), ns)
  }
  n <- sys.nframe() - 1L
  if (n < 1L) return(fallback)
  parents <- sys.parents()
  for (i in rev(seq_len(n))) {
    f <- sys.function(i)
    if (!ours(f)) next
    if (any(vapply(ends, identical, NA, f))) {
      # who called it: past the generic's own frame, if it is on the stack
      p <- parents[[i]]
      while (p > 0L && isTRUE(utils::isS3stdGeneric(sys.function(p)))) p <- parents[[p]]
      if (p == 0L || !ours(sys.function(p))) return(fallback)
      next
    }
    hit <- which(vapply(verbs, function(m) !is.null(m) && identical(m, f), NA))
    if (length(hit) > 0L) {
      name <- stream_verbs[[hit[[1L]]]]
      return(paste0(if (name == "summarize") "summarise" else name, "()"))
    }
  }
  fallback
}

# -----------------------------------------------------------------------------
# The rewrite
# -----------------------------------------------------------------------------

# The optimized plan `node` with every streamable part that needs streaming run
# and replaced by a source holding its result. `verb` names what consumes `node`
# (for the too-large error; NULL: the verb the plan is computed for, see
# stream_consumer_verb()). `ctx` is the run's state (stream_ctx()). In a dry run
# nothing runs: the scans that would stream are recorded in `ctx$lines`.
stream_rewrite <- function(node, verb = NULL, ctx) {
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
    est <- stream_estimate(scan)
    if (is.null(est) || sum(est$hi) <= ctx$budget * stream_fit_fraction) return(node)
  }
  m <- stream_match(node)
  if (!is.null(m)) {
    scan <- .subset2(m$src, "scan")
    dec <- stream_decide(scan, ctx, pays = !is.null(m$summ) || !is.null(m$limit))
    if (is.null(dec)) return(node)
    if (isTRUE(ctx$dry)) {
      # (a head() may stop before its last chunk)
      n <- if (is.null(m$limit)) {
        length(stream_chunks(dec$est$hi, dec$budget * stream_chunk_fraction))
      } else {
        length(stream_chunks_growing(dec$est$hi, dec$budget * stream_chunk_fraction))
      }
      ctx$lines[[obj_address(scan)]] <- sprintf("  streamed: %s%d chunks of row groups, budget %s",
                                                 if (is.null(m$limit)) "" else "up to ", n,
                                                 stream_bytes_text(dec$budget))
      return(node)
    }
    done <- stream_run(if (is.null(m$summ)) m$chain else node, m, dec, verb)
    if (is.null(m$limit)) return(done)
    node$input <- done
    return(node)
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

# Run the part `m` of the plan chunk by chunk. `part` is the node it stands for
# (the summarise on top, else the row-by-row chain). Returns a source node
# holding its result.
stream_run <- function(part, m, dec, verb) {
  scan <- .subset2(m$src, "scan")
  src_schema <- .subset2(m$src, "schema")
  summ <- m$summ
  limit <- m$limit
  est <- dec$est
  budget <- dec$budget
  n_files <- length(scan$paths)
  chain_schema <- infer_schema_memo(m$chain)
  bare <- stream_bare_chain(m$chain, ast_source(src_schema))
  plan <- if (!is.null(summ)) stream_agg_plan(.subset2(summ, "aggregations"))
  # What the chunks' results may take: past `keep_limit` a result is too large
  # to hold, for a scan over the budget only, and only while the scan itself
  # still looks over the budget once measured: the bytes the chunks read so far,
  # and the rest of the estimate scaled by how far it was from what they read
  # (a guess such as that of a dictionary-encoded string column can be many
  # times what is read).
  keep_limit <- budget * stream_keep_fraction
  hi_total <- sum(est$hi)
  hi_done <- 0
  read_done <- 0
  scan_total <- function() {
    if (hi_done <= 0) return(hi_total)
    read_done + (hi_total - hi_done) * (read_done / hi_done)
  }
  too_large_now <- function(bytes) dec$refuse && bytes > keep_limit && scan_total() > budget
  consumer <- function() if (!is.null(summ)) "summarise()" else verb %||% stream_consumer_verb()
  too_large <- function(what, bytes) {
    abort_stream_too_large(what, consumer(), budget, bytes = bytes, fixed = dec$fixed)
  }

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

  # What the chunks leave is held in a release scope of its own: the partials a
  # fold has combined, and the chunk results a concatenation has copied, are
  # freed at once, not when R's collector gets to them.
  scope <- gpu_scope_open()
  on.exit(if (!is.null(scope)) gpu_scope_close(scope, NULL), add = TRUE)

  queue <- if (is.null(limit)) {
    stream_chunks(est$hi, budget * stream_chunk_fraction)
  } else {
    stream_chunks_growing(est$hi, budget * stream_chunk_fraction)
  }
  seen <- character()
  lossy <- character()
  parts <- list()
  part_bytes <- 0
  # (the partials are combined when they pass this, which doubles past what a
  # combination leaves: folding stays linear in the chunks however many groups)
  fold_at <- keep_limit / 2
  folded <- NULL
  template <- NULL
  rows_read <- 0
  rows_out <- 0
  chunks <- 0L
  .stream_state$last <- list(chunks = 0L, rows_read = 0)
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
          # (a column of the file rounded as it is read: one warning at the end
          # naming every such column, as the read in one piece gives)
          if (!is.null(w$columns) && inherits(w, "cuplyr_warning_collect_precision")) {
            lossy <<- union(lossy, w$columns)
            tryInvokeRestart("muffleWarning")
          }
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
      # One row group that doesn't fit: the out-of-memory error it is, for a scan
      # that fits the budget; else the file can't be read in pieces this small.
      if (!dec$refuse) stop(res)
      rlang::abort(
        c(sprintf("Can't read a row group of %s: about %s do not fit the memory budget.",
                  parquet_files_label(scan$paths), stream_bytes_text(est$hi[[pos]])),
          x = stream_budget_text(budget, dec$fixed),
          i = "Write the file with smaller row groups (`row_group_size` of `write_parquet_gpu()`)."),
        class = "cuplyr_error_stream_too_large", verb = "read_parquet_gpu()", budget = budget,
        bytes = est$hi[[pos]], parent = res, call = NULL
      )
    }
    chunks <- chunks + 1L
    rows_read <- rows_read + res$rows
    hi_done <- hi_done + sum(est$hi[pos])
    read_done <- read_done + res$read_bytes
    .stream_state$last <- list(chunks = chunks, rows_read = rows_read)
    if (res$empty) {
      if (is.null(template)) template <- res$ptr
      next
    }
    if (!is.null(limit)) {
      # only the rows head() asks for are kept; the rest of the file is not read
      take <- limit - rows_out
      if (res$out_rows > take) {
        res$ptr <- wrap_gpu_call("stream_limit", gpu_slice_head(res$ptr, take, FALSE))
        res$bytes <- gpu_table_bytes(res$ptr)
        res$out_rows <- take
      }
      rows_out <- rows_out + res$out_rows
    }
    parts[[length(parts) + 1L]] <- res$ptr
    part_bytes <- part_bytes + res$bytes
    if (is.null(summ)) {
      if (too_large_now(part_bytes)) {
        too_large(if (grepl("^collect", consumer())) "the result" else "its input", part_bytes)
      }
      if (!is.null(limit) && rows_out >= limit) break
    } else if (part_bytes > fold_at && length(parts) >= 2L) {
      # the partials so far combined into one, to keep what is held small
      before <- folded
      folded <- wrap_gpu_call("stream_fold", stream_combine(parts, summ, plan))
      parts <- list(folded)
      part_bytes <- gpu_table_bytes(folded)
      fold_at <- max(fold_at, 2 * part_bytes)
      if (too_large_now(part_bytes)) too_large("the groups of the summary", part_bytes)
      # What the fold combined is released now: the chunks' partials by their
      # scope, the fold it replaces (which an earlier scope handed down) by hand.
      gpu_scope_close(scope, folded)
      scope <- gpu_scope_open()
      if (!is.null(before)) gpu_table_release(before)
    }
  }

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
  gpu_scope_close(scope, ptr)
  scope <- NULL
  if (length(lossy) > 0L) {
    cols <- scan$columns %||% scan$file_names
    warning(parquet_lossy_warning(cols[sort(match(lossy, cols))], parquet_files_label(scan$paths)))
  }
  ast_source(infer_schema_memo(part), source_ptr = ptr)
}

# One chunk: read the row groups `pos`, run the chain, reduce to partial
# aggregates when there is a summary. The tables it makes are released when it
# returns, but the result. `read_bytes` is what the read itself took.
stream_chunk <- function(scan, src_schema, est, pos, bare, summ, plan, chain_schema) {
  row_groups <- stream_row_groups(est, pos, length(scan$paths))
  wrap_gpu_call("stream_chunk", {
    read <- lower_scan(scan, src_schema, row_groups = row_groups, verified = TRUE)
    rows <- parquet_state$last$rows_read
    read_bytes <- gpu_table_bytes(read)
    out <- lower_and_execute(bare, read)
    out_rows <- gpu_dim(out)[[1L]]
    empty <- out_rows == 0L
    ptr <- if (!is.null(summ) && !empty) stream_partial(out, summ, plan, chain_schema) else out
    list(ptr = ptr, empty = empty, rows = rows, out_rows = out_rows, bytes = gpu_table_bytes(ptr),
         read_bytes = read_bytes)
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
  # integer range (then the whole column is a double, as in one piece). The
  # range is read off the device (one min and one max a column), not the column.
  col_of <- vapply(plan$parts, function(p) ng + p[[1L]], 0L)
  narrow <- which(vapply(aggs, function(a) {
    identical(.subset2(a, "fn"), "n") ||
      (identical(.subset2(a, "fn"), "sum") && identical(unname(.subset2(a, "output_type")), "INT32"))
  }, NA))
  if (length(narrow) > 0L) {
    idx <- col_of[narrow] - 1L
    ends <- c(lapply(idx, function(i) make_aggregation("", NA_character_, "min", "FLOAT64", na_rm = TRUE, identity = FALSE)),
              lapply(idx, function(i) make_aggregation("", NA_character_, "max", "FLOAT64", na_rm = TRUE, identity = FALSE)))
    range <- gpu_collect(stream_gpu_summarise(res, integer(0), c(idx, idx), ends, "keys"),
                         paste0("r", seq_along(ends)))
    k_n <- length(narrow)
    for (k in seq_len(k_n)) {
      lo <- range[[k]]
      hi <- range[[k_n + k]]
      over <- length(lo) > 0L && (isTRUE(abs(lo) > 2147483647) || isTRUE(abs(hi) > 2147483647))
      if (!over) {
        res <- gpu_cast_column(res, idx[[k]], "INT32")
      } else if (identical(.subset2(aggs[[narrow[[k]]]], "fn"), "n")) {
        abort_count_overflow()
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
# the quarter of the memory budget a result may use. `fixed`: the option set the
# budget.
abort_stream_too_large <- function(what, consumer, budget, bytes = NULL, fixed = FALSE) {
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
      x = paste(stream_budget_text(budget, fixed),
                "A result of a file larger than the budget may use a quarter of it."),
      i = tip),
    class = "cuplyr_error_stream_too_large", verb = consumer, budget = budget, bytes = bytes,
    call = NULL
  )
}

# An integer `n()` past R's integer range (a count over more than 2^31 - 1 rows
# of one group, which only a streamed plan can reach).
abort_count_overflow <- function() {
  rlang::abort(
    c("`n()` counted more than 2147483647 rows in one group, which an integer can't hold.",
      i = "Filter the rows first, or group by more columns."),
    class = "cuplyr_error_sum_overflow"
  )
}

# An eager `read_parquet_gpu(lazy = FALSE)` reads the whole file: refused, before
# the read, when its columns (strings counted at the lower bound the footer
# gives, so that a read that fits is never refused) would not fit the budget.
stream_check_eager <- function(scan) {
  ctx <- stream_ctx()
  if (is.infinite(ctx$budget)) return(invisible())
  est <- stream_estimate(scan)
  if (is.null(est)) return(invisible())
  total <- sum(est$lo)
  if (!stream_over(ctx, total)) return(invisible())
  rlang::abort(
    c(sprintf("Can't read %s into GPU memory: its columns need at least %s, more than the memory budget.",
              parquet_files_label(scan$paths), stream_bytes_text(total)),
      x = stream_budget_text(ctx$budget, ctx$fixed),
      i = "An eager read holds the whole file on the GPU. Use `read_parquet_gpu(lazy = TRUE)` and `filter()`, `select()` or `summarise()` before `collect()`: the file is then read in chunks."),
    class = "cuplyr_error_stream_too_large", verb = "read_parquet_gpu()", budget = ctx$budget, bytes = total,
    call = NULL
  )
}

# A scan a plan reads in one piece (a table the plan uses twice, a join's check
# of its keys: whatever lower_scan() reads that is not a chunk; a scan that
# streams never comes here) is refused, before the read, when even the footer's
# lower bound of its columns, over the row groups its pushed predicates keep by
# their statistics, is over the memory budget of the run. Only while a plan
# runs (`.stream_state$ctx`); an eager read has its own check. A scan with a
# pushed `==` is never refused: the read may skip more row groups by their
# bloom filters, which the footer's statistics don't show (the read then fits,
# or runs out of memory as it would without this check).
stream_guard_scan <- function(scan) {
  ctx <- .stream_state$ctx
  if (is.null(ctx) || is.infinite(ctx$budget)) return(invisible())
  est <- stream_estimate(scan)
  if (is.null(est) || sum(est$lo) <= ctx$budget) return(invisible())
  atoms <- unlist(lapply(.subset2(scan, "predicates"), `[[`, "atoms"), recursive = FALSE, use.names = FALSE)
  if (any(vapply(atoms, function(a) identical(.subset2(a, "op"), "EQUAL"), NA))) return(invisible())
  total <- sum(stream_prune(scan, est)$lo)
  if (!stream_over(ctx, total)) return(invisible())
  consumer <- stream_consumer_verb()
  rlang::abort(
    c(sprintf("Can't read %s in one piece: its columns need at least %s, more than the memory budget.",
              parquet_files_label(scan$paths), stream_bytes_text(total)),
      x = stream_budget_text(ctx$budget, ctx$fixed),
      i = "The plan needs this table whole: it uses it more than once, or a join's check of its keys reads it. Use `filter()` or `select()` to keep fewer rows or columns before that step."),
    class = "cuplyr_error_stream_too_large", verb = consumer, budget = ctx$budget, bytes = total,
    call = NULL
  )
}

# -----------------------------------------------------------------------------
# Running a plan
# -----------------------------------------------------------------------------

# Run a plan whose scans may stream: `run(ctx)` runs it (compute_plan()'s GPU
# step) with the run's state `ctx` (NULL: nothing streams, the budget is Inf).
# The state is also where the one-piece guard (stream_guard_scan()) finds the
# budget. The plan runs once: nothing here retries it.
stream_compute <- function(run) {
  ctx <- stream_ctx()
  prev <- .stream_state$ctx
  .stream_state$ctx <- ctx
  on.exit(.stream_state$ctx <- prev, add = TRUE)
  run(if (is.infinite(ctx$budget)) NULL else ctx)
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
  if (!inherits(ops, "ast_node")) return(NULL)
  # (a plan without a parquet scan under a chain reads no memory state)
  scan <- stream_plan_scan(ops)
  if (is.null(scan)) return(NULL)
  # a cheap test first: the scan as written (every column, every row group) is
  # at least what the optimized plan reads
  ctx <- stream_ctx()
  if (is.null(stream_decide(scan, ctx, pays = TRUE))) return(NULL)
  node <- ast_summarise(input_node(.data), aggregations, .subset2(.data, "groups"), retained_groups,
                        on_sum_overflow = "double", group_order = group_order)
  x <- push_op(.data, node)
  optimized <- optimize_ast(.subset2(x, "lazy_ops"))
  m <- stream_match(optimized)
  if (is.null(m) || is.null(m$summ)) return(NULL)
  if (is.null(stream_decide(.subset2(m$src, "scan"), ctx, pays = TRUE))) return(NULL)
  compute(x)
}
