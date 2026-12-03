# Streaming execution of parquet plans larger than GPU memory (#9).
#
# A lazy `read_parquet_gpu()` plan reads its file in one piece. When the columns
# the optimized plan reads would take more than the memory budget
# (`cuplyr.stream_budget`, by default the memory cuplyr can allocate), a part of
# the plan that ends in a mergeable summarise or a head() runs on chunks of
# whole row groups instead:
#
#   scan -> [select / rename / filter / mutate ...] -> [one mergeable summarise]
#                                                   or [head(n) of the rows]
#
# Each chunk is read (the reader's pushed filter and projection apply), run
# through that chain and released before the next one. For a summarise the
# chunks are reduced to partial aggregates that are combined by the group keys
# at the end; a head() stops reading once it has its rows. Everything above that
# part of the plan (arrange, joins, windows, a summary that cannot be merged,
# ...) runs on the materialised result as usual.
#
# Any other plan over a scan larger than the budget (a filter-only collect(),
# an arrange(), a join, a window, ...) is NOT streamed: streaming it would only
# hold the chunks' results whole. It is read in one piece when the scan fits
# and refused with `cuplyr_error_stream_too_large`, before a chunk is read,
# when it does not.
#
# What "larger than the budget" means is decided from the data, not from the
# footer's guess (which a few long strings or a dictionary make useless in both
# directions). Per scan, over the row groups the reader decodes for the pushed
# predicates, those its statistics filter and then, for an `==`, its bloom
# filters keep (gpu_parquet_row_groups_kept()), counted BEFORE the pushed filter:
#
# * fixed-width columns: exact, from the row counts;
# * string columns: from the footer when it is exact (the writer's byte count);
#   else from a SAMPLE read (stream_sample(): the string columns of row groups
#   spread over the kept ones, at most an eighth of the budget by the footer's
#   guess, no filter), the measured bytes per row times the rows of the others.
#   `est` is that figure; `LB` is a true lower bound: the sampled row groups as
#   measured, the footer's lower bound for the others.
#
# A footer figure within half the budget settles it with no sample (small files
# pay nothing). Then: a part ending in a summarise or head() streams when the
# footer's figure or `est` is over the budget, or `est` over half of it (it
# pays); every other plan is refused only when `LB` is over the budget, after a
# COUNTING PASS (stream_count(): the string columns of the unsampled row groups
# read in chunks of an eighth of the budget, adding their exact bytes to `LB`,
# until it is over) when `LB` alone does not say; a scan the count shows to fit
# is read in one piece. A summary's folded groups (a head()'s rows held) are
# refused only when `LB` is over the budget. The eager read and the one-piece
# guard (a table a plan uses twice, a join's check of its keys) are refused by
# the same rule.
#
# Nothing is run twice: an out-of-memory error above a streamed scan is raised
# as `cuplyr_error_gpu_oom`, once (wrap_gpu_call() does not retry a run that
# streamed). The estimates' known gaps are listed at stream_estimate(). The
# default budget is read again, after R's collector has run, before an estimate
# counts as over it (stream_over()).
#
# `stream_rewrite()` is the one entry (stream_compute(), from compute_plan()): it
# walks the optimized plan, runs each streamable part that needs it and returns
# the plan with that part replaced by a source holding its result. A plan whose
# scans fit, and every plan without a parquet scan, is returned untouched.

# Fractions of the budget (see the file comment).
stream_fit_fraction <- 0.5    # a scan that fits streams only past this part, and only when it pays
stream_chunk_fraction <- 0.125  # estimated bytes of the row groups of one chunk
stream_keep_fraction <- 0.25  # what the folded groups of a summary may take before LB decides

.stream_state <- new.env(parent = emptyenv())

# Internal test hook: NULL when no plan streamed since the last `reset = TRUE`,
# else `list(chunks, rows_read, runs)` of the last streamed scan: the chunks read
# (a chunk that ran out of memory and was split counts as its halves), the
# rows the reader returned in them, and the number of scans that streamed since
# the reset (`runs`: a scan streamed twice shows as 2). Kept up to date chunk by
# chunk, so a run that then raises an error leaves what it had read.
stream_last_run <- function(reset = FALSE) {
  last <- .stream_state$last
  if (isTRUE(reset)) {
    .stream_state$last <- NULL
    .stream_state$runs <- 0L
  }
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
# `lines`, by the address of their scan record). `samples` holds the sample
# reads of the run (stream_sample(), by what they read), shared by the runs one
# call makes (summarise_run_now() and the compute() it ends in); `fits` the
# scans a one-piece read was confirmed for, `prunes` the row groups the reader
# keeps for a scan's pushed predicates (stream_prune()), `verified` the files
# whose footers the sample and counting reads have compared with the scan.
stream_ctx <- function(dry = FALSE) {
  ctx <- new.env(parent = emptyenv())
  opt <- cuplyr_opt("stream_budget")
  ctx$fixed <- !is.na(opt)
  ctx$budget <- stream_budget(opt)
  ctx$collected <- FALSE
  ctx$dry <- dry
  ctx$lines <- list()
  ctx$samples <- .stream_state$samples %||% new.env(parent = emptyenv())
  ctx$fits <- new.env(parent = emptyenv())
  ctx$prunes <- new.env(parent = emptyenv())
  ctx$verified <- new.env(parent = emptyenv())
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
# @return `list(lo, hi, rows, fix_lo, fix_hi, str_lo, str_hi, file, index)`: per
#   row group, in file order, its estimated bytes (a lower bound and the figure
#   to stream by; the fixed-width and the string columns' shares of each: a
#   string column is its offsets, its null mask and its characters), its rows,
#   its file's position and its 0-based index in the file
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
  n <- lengths(rows)
  count <- unlist(rows, use.names = FALSE)
  # (a null mask is a bit a row a column; a string column also has its offsets)
  fix_lo <- count * (fixed_lo + sum(!is_str) / 8)
  fix_hi <- count * (fixed_hi + sum(!is_str) / 8)
  str_lo <- count * sum(is_str) * (4 + 1 / 8)
  str_hi <- str_lo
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
    str_lo <- str_lo + pick(rg_lo, nm)
    str_hi <- str_hi + pick(rg_hi, nm)
  }
  lo <- fix_lo + str_lo
  list(
    lo = lo, hi = pmax(fix_hi + str_hi, lo), rows = count,
    fix_lo = fix_lo, fix_hi = fix_hi, str_lo = str_lo, str_hi = str_hi,
    file = rep.int(seq_along(rows), n),
    index = unlist(lapply(n, function(m) seq_len(m) - 1L), use.names = FALSE)
  )
}

# `est` (stream_estimate()) cut to the row groups a read of `scan` decodes: those
# the reader keeps for the scan's pushed predicates, by the statistics and then,
# for a pushed `==`, by the bloom filters (gpu_parquet_row_groups_kept(): libcudf's
# own pruning, from the footers and the filters' bytes). `est` itself when
# nothing is pushed or the footers can't be filtered (every row group is then
# counted, as the read would read them). With a `ctx` the answer is kept for the
# run.
stream_prune <- function(scan, est, ctx = NULL) {
  atoms <- unlist(lapply(.subset2(scan, "predicates"), `[[`, "atoms"), recursive = FALSE, use.names = FALSE)
  if (length(atoms) == 0L || length(est$lo) == 0L) return(est)
  paths <- .subset2(scan, "paths")
  key <- if (!is.null(ctx)) rlang::hash(list(paths, lapply(.subset2(scan, "predicates"), `[[`, "text")))
  kept <- if (!is.null(key)) ctx$prunes[[key]]
  if (is.null(kept)) {
    kept <- tryCatch(gpu_parquet_row_groups_kept(paths, atoms), error = function(e) NULL)
    if (!is.list(kept) || length(kept) != length(paths)) return(est)
    if (!is.null(key)) ctx$prunes[[key]] <- kept
  }
  keep <- logical(length(est$lo))
  for (k in seq_along(kept)) {
    keep[est$file == k & est$index %in% kept[[k]]] <- TRUE
  }
  lapply(est, function(v) v[keep])
}

# The string columns `scan` reads (their file type is STRING).
stream_string_columns <- function(scan) {
  cols <- .subset2(scan, "columns") %||% .subset2(scan, "file_names")
  types <- .subset2(scan, "file_types")[match(cols, .subset2(scan, "file_names"))]
  cols[types == "STRING"]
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

# The order a sample takes row groups from `n` in: the first, the last, then the
# middles of the gaps, over and over, so that however few are taken they are
# spread over the file (positions 1..n). A generator: each call returns the next
# round of positions (the first call the ends, later ones the middles of the
# gaps of the round before; integer(0) when there are no more), so a sample that
# stops early never builds the rest, and no round is built by growing a vector.
stream_spread <- function(n) {
  lo <- NULL
  hi <- NULL
  started <- FALSE
  function() {
    if (!started) {
      started <<- TRUE
      if (n <= 2L) return(seq_len(n))
      lo <<- 1L
      hi <<- n
      return(c(1L, n))
    }
    open <- hi - lo >= 2L
    lo <<- lo[open]
    hi <<- hi[open]
    mid <- (lo + hi) %/% 2L
    k <- length(mid)
    if (k == 0L) return(integer())
    # (the gaps of the next round: each gap's left half, then its right half)
    new_lo <- integer(2L * k)
    new_hi <- integer(2L * k)
    new_lo[c(TRUE, FALSE)] <- lo
    new_lo[c(FALSE, TRUE)] <- mid
    new_hi[c(TRUE, FALSE)] <- mid
    new_hi[c(FALSE, TRUE)] <- hi
    lo <<- new_lo
    hi <<- new_hi
    mid
  }
}

# The row groups (positions in `est`) a sample reads: taken in spread order while
# the footer's guess at their string columns stays within `limit` bytes. The
# first is always taken, so a sample is at least one row group; one that would
# pass the limit is skipped for a smaller one.
stream_pick_sample <- function(est, limit) {
  next_round <- stream_spread(length(est$hi))
  picked <- list()
  taken <- 0L
  acc <- 0
  # (nothing more fits once the smallest figure doesn't)
  smallest <- if (length(est$str_hi) > 0L) min(est$str_hi) else 0
  repeat {
    round <- next_round()
    if (length(round) == 0L || (taken > 0L && acc + smallest > limit)) break
    b <- est$str_hi[round]
    take <- logical(length(round))
    for (j in seq_along(round)) {
      if (taken == 0L || acc + b[[j]] <= limit) {
        take[[j]] <- TRUE
        taken <- taken + 1L
        acc <- acc + b[[j]]
      }
      if (acc >= limit) break
    }
    picked[[length(picked) + 1L]] <- round[take]
    if (acc >= limit || acc + smallest > limit) break
  }
  sort(unlist(picked, use.names = FALSE))
}

# The error for a row group that does not fit even read alone.
abort_stream_row_group <- function(scan, bytes, budget, fixed, parent = NULL) {
  rlang::abort(
    c(sprintf("Can't read a row group of %s: about %s do not fit the memory budget.",
              parquet_files_label(scan$paths), stream_bytes_text(bytes)),
      x = stream_budget_text(budget, fixed),
      i = "Write the file with smaller row groups (`row_group_size` of `write_parquet_gpu()`)."),
    class = "cuplyr_error_stream_too_large", verb = "read_parquet_gpu()", budget = budget,
    bytes = bytes, parent = parent, call = NULL
  )
}

# What the string columns of the row groups `pos` of `est` take on the device
# (gpu_table_bytes()) and their rows: read with no filter, in as many pieces as
# the memory allows (a read that runs out of memory is split in two like a chunk;
# one row group that can't be read alone is the row-group error). The tables are
# released at once. The reader's record of its last read is left as it was.
stream_measure_strings <- function(scan, est, pos, ctx) {
  # (the footers are compared with the scan once for all the reads of the run)
  vkey <- rlang::hash(scan$paths)
  if (is.null(ctx$verified[[vkey]])) {
    parquet_scan_verify(scan, parquet_probe(scan$paths))
    ctx$verified[[vkey]] <- TRUE
  }
  strs <- stream_string_columns(scan)
  sub <- scan
  sub$columns <- strs
  sub$predicates <- list()
  sub$limit <- NULL
  schema <- list(names = strs, types = rep("STRING", length(strs)))
  last <- parquet_state$last
  on.exit(parquet_state$last <- last, add = TRUE)
  n_files <- length(scan$paths)
  queue <- list(pos)
  bytes <- 0
  rows <- 0
  while (length(queue) > 0L) {
    p <- queue[[1L]]
    queue <- queue[-1L]
    res <- tryCatch(
      wrap_gpu_call("stream_sample", {
        ptr <- lower_scan(sub, schema, row_groups = stream_row_groups(est, p, n_files), verified = TRUE)
        list(bytes = gpu_table_bytes(ptr), rows = gpu_dim(ptr)[[1L]])
      }),
      error = function(e) if (is_gpu_oom_error(e)) e else stop(e)
    )
    if (inherits(res, "error")) {
      if (length(p) > 1L) {
        h <- length(p) %/% 2L
        queue <- c(list(p[seq_len(h)], p[-seq_len(h)]), queue)
        next
      }
      abort_stream_row_group(scan, est$str_hi[[p]], ctx$budget, ctx$fixed, res)
    }
    bytes <- bytes + res$bytes
    rows <- rows + res$rows
  }
  list(bytes = bytes, rows = rows)
}

# The sample read of a scan: `list(pos, bytes, rows)` of the row groups of `est`
# taken (stream_pick_sample()) and what their string columns take, read once a
# run (the run's `samples`).
stream_sample <- function(scan, est, ctx) {
  key <- rlang::hash(list(scan$paths, stream_string_columns(scan), est$file, est$index))
  hit <- ctx$samples[[key]]
  if (!is.null(hit)) return(hit)
  pos <- stream_pick_sample(est, ctx$budget * stream_chunk_fraction)
  m <- stream_measure_strings(scan, est, pos, ctx)
  out <- list(pos = pos, bytes = m$bytes, rows = m$rows)
  ctx$samples[[key]] <- out
  out
}

# How much a read of `scan` takes, over the row groups its pushed predicates
# keep (stream_prune()), counted before the filter the reader applies. NULL when
# the footer settles that it is within `fraction` of the budget (no estimate
# needed: small files pay nothing). Else `list(est, total, footer, footer_est, lb,
# sampled, known)`: `est` the kept row groups with the best figure (`hi`; chunks
# are sized by it), `total` its sum, `footer_est` and `footer` the same by the
# footer's own figure (what they are before a sample replaces it), `lb` a true lower bound of what the
# read takes (counted from the file), `sampled` the positions of `est` whose
# strings were read, `known` whether every figure is exact (no string column of a
# kept row group was guessed). Fixed-width columns are exact; strings are exact
# where the footer says so, else measured on a sample and extrapolated per row.
# `pays`: the part above streams when it is over `fraction` of the budget, so the
# sample is wanted whatever the lower bound; else it is skipped when the footer's
# lower bound already passes the budget (the read is refused; the caller checks).
stream_size <- function(scan, ctx, fraction, pays, est = stream_estimate(scan)) {
  if (is.null(est) || sum(est$hi) <= ctx$budget * fraction) return(NULL)
  est <- stream_prune(scan, est, ctx)
  n <- length(est$hi)
  footer <- sum(est$hi)
  out <- list(est = est, total = footer, footer = footer, footer_est = est, lb = sum(est$lo),
              sampled = integer(), known = TRUE)
  if (n == 0L || !any(est$str_hi > est$str_lo) || out$total <= ctx$budget * fraction) return(out)
  if (!pays && stream_over(ctx, out$lb)) return(out)
  smp <- stream_sample(scan, est, ctx)
  rate <- if (smp$rows > 0) smp$bytes / smp$rows else 0
  taken <- seq_len(n) %in% smp$pos
  est$str_hi <- est$rows * rate
  est$hi <- pmax(est$fix_hi + est$str_hi, est$lo)
  list(est = est, total = sum(est$hi), footer = footer, footer_est = out$footer_est,
       lb = sum(est$fix_lo) + smp$bytes + sum(est$str_lo[!taken]),
       sampled = smp$pos, known = all(taken))
}

# The counting pass: `sz` (stream_size()) with its lower bound not past the
# budget while its estimate is. Reads the string columns of the row groups the
# sample did not (no filter, in chunks of an eighth of the budget by the
# estimate) and puts what they take in place of the footer's lower bound, until
# the bound passes the budget. `list(over, lb)`: whether it did, and the bound
# as far as it was counted.
stream_count <- function(scan, sz, ctx) {
  est <- sz$est
  rest <- setdiff(seq_along(est$hi), sz$sampled)
  lb <- sz$lb
  if (length(rest) == 0L) return(list(over = FALSE, lb = lb))
  for (pos in stream_chunks(est$str_hi[rest], ctx$budget * stream_chunk_fraction)) {
    p <- rest[pos]
    m <- stream_measure_strings(scan, est, p, ctx)
    lb <- lb - sum(est$str_lo[p]) + m$bytes
    if (stream_over(ctx, lb)) return(list(over = TRUE, lb = lb))
  }
  list(over = FALSE, lb = lb)
}

# Is a read of `scan` in one piece over the budget of `ctx`? NULL when it fits,
# else the bytes the read takes at least, over the budget: the lower bound of
# stream_size(), counted exactly (stream_count()) when it alone does not pass the
# budget while the estimate does. Over the row groups the reader decodes (the
# statistics and bloom filters have dropped the others, stream_prune()). A scan
# that fits (as far as is counted) is never refused, however its footer looks;
# the figure refused on is counted from the file, a lower bound of the read.
# Confirmed fits are remembered for the run.
stream_over_lb <- function(scan, ctx) {
  est <- stream_estimate(scan)
  if (is.null(est) || sum(est$hi) <= ctx$budget) return(NULL)
  key <- rlang::hash(list(scan$paths, scan$columns, lapply(.subset2(scan, "predicates"), `[[`, "text")))
  if (isTRUE(ctx$fits[[key]])) return(NULL)
  sz <- stream_size(scan, ctx, 1, pays = FALSE, est = est)
  if (is.null(sz)) return(NULL)
  if (stream_over(ctx, sz$total)) {
    if (stream_over(ctx, sz$lb)) return(sz$lb)
    if (!sz$known) {
      cnt <- stream_count(scan, sz, ctx)
      if (cnt$over) return(cnt$lb)
    }
  }
  ctx$fits[[key]] <- TRUE
  NULL
}

# Does the part of a plan that ends in a mergeable summarise or a head(), over
# `scan`, stream under `ctx`? It does when the scan is over the budget by either
# figure (the footer's, or the sample's where the footer can't say: a sample
# taken from the short row groups of a skewed file must not talk it out of
# streaming), or over half of it (then it pays: the chunks keep the memory it
# holds low). The sizes are stream_size(): over the row groups the scan's pushed
# predicates keep, strings from a sample where the footer can't say. NULL when it
# does not stream, else `list(est, total, budget, over, lb, fixed)`: `est` the
# kept row groups (`hi` sizes the chunks), `total` their sum, `budget` what sizes
# the chunks, `over` whether the scan is over the budget (a row group that can't
# be read alone is then a refusal, else the out-of-memory error), `lb` its lower
# bound (a summary's groups are refused past a quarter of the budget only when
# it passes the budget) and `fixed` whether the option set the budget.
stream_decide <- function(scan, ctx) {
  if (is.infinite(ctx$budget)) return(NULL)
  sz <- stream_size(scan, ctx, stream_fit_fraction, pays = TRUE)
  if (is.null(sz)) return(NULL)
  est <- sz$est
  # (over the whole budget, the default one is read again first: stream_over())
  over <- stream_over(ctx, sz$total)
  over_footer <- over || stream_over(ctx, sz$footer)
  budget <- ctx$budget
  if (!over_footer && sz$total <= budget * stream_fit_fraction) return(NULL)
  # (one row group that fits is one chunk: nothing to gain)
  if (!over && length(est$hi) < 2L) return(NULL)
  total <- sz$total
  if (!over && over_footer) {
    # (the sample says it fits, the footer that it does not: the chunks are
    # sized by the footer, which a sample of short row groups can't undercut)
    est <- sz$footer_est
    total <- sz$footer
  }
  list(est = est, total = total, budget = budget, over = over, lb = sz$lb, fixed = ctx$fixed)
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
# nothing runs: the scans that would stream are recorded in `ctx$lines`. A
# row-by-row chain over a scan that nothing summarises or limits is never
# streamed (its result would be held whole): the scan is read in one piece, or
# the plan refused here, before a chunk is read, when the scan is over the budget.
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
    if (is.null(m$summ) && is.null(m$limit)) {
      if (!isTRUE(ctx$dry) && !is.infinite(ctx$budget)) {
        lb <- stream_over_lb(scan, ctx)
        if (!is.null(lb)) abort_stream_too_large(NULL, verb %||% stream_consumer_verb(), ctx$budget, lb, ctx$fixed)
      }
      return(node)
    }
    dec <- stream_decide(scan, ctx)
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
    done <- stream_run(if (is.null(m$summ)) m$chain else node, m, dec)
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
stream_run <- function(part, m, dec) {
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
  # The groups of a summary (the rows of a head()) are too many to hold when the
  # folded partials (the rows held) pass `keep_limit` while the scan is over the
  # budget for sure (its lower bound is): a scan that may fit is never refused
  # for them.
  keep_limit <- budget * stream_keep_fraction
  too_many_groups <- function(bytes) bytes > keep_limit && dec$lb > budget
  runs <- (.stream_state$runs %||% 0L) + 1L
  .stream_state$runs <- runs
  # (from here the plan has streamed: an out-of-memory error is not retried, as
  # the retry would stream the scan again)
  gpu_wrap_state$streamed <- TRUE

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
  .stream_state$last <- list(chunks = 0L, rows_read = 0, runs = runs)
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
      # that fits the budget; else the file can't be read in pieces this small,
      # unless a head() already holds rows: then it is the rows held that don't
      # fit next to the row group, whatever its size.
      if (!dec$over) stop(res)
      if (!is.null(limit) && part_bytes > 0) {
        abort_stream_too_large("the rows of the head()", "head()", budget, part_bytes, dec$fixed)
      }
      abort_stream_row_group(scan, est$hi[[pos]], budget, dec$fixed, res)
    }
    chunks <- chunks + 1L
    rows_read <- rows_read + res$rows
    .stream_state$last <- list(chunks = chunks, rows_read = rows_read, runs = runs)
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
      if (rows_out >= limit) break
      # the rows held pass what a head() may take while the scan is over the
      # budget for sure: the rest of the rows asked for won't fit either
      if (too_many_groups(part_bytes)) {
        abort_stream_too_large("the rows of the head()", "head()", budget, part_bytes, dec$fixed)
      }
    } else if (part_bytes > fold_at && length(parts) >= 2L) {
      # the partials so far combined into one, to keep what is held small
      before <- folded
      folded <- wrap_gpu_call("stream_fold", stream_combine(parts, summ, plan))
      parts <- list(folded)
      part_bytes <- gpu_table_bytes(folded)
      fold_at <- max(fold_at, 2 * part_bytes)
      if (too_many_groups(part_bytes)) {
        abort_stream_too_large("the groups of the summary", "summarise()", budget, part_bytes, dec$fixed)
      }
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
# returns, but the result.
stream_chunk <- function(scan, src_schema, est, pos, bare, summ, plan, chain_schema) {
  row_groups <- stream_row_groups(est, pos, length(scan$paths))
  wrap_gpu_call("stream_chunk", {
    read <- lower_scan(scan, src_schema, row_groups = row_groups, verified = TRUE)
    rows <- parquet_state$last$rows_read
    out <- lower_and_execute(bare, read)
    out_rows <- gpu_dim(out)[[1L]]
    empty <- out_rows == 0L
    ptr <- if (!is.null(summ) && !empty) stream_partial(out, summ, plan, chain_schema) else out
    list(ptr = ptr, empty = empty, rows = rows, out_rows = out_rows, bytes = gpu_table_bytes(ptr))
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

# `cuplyr_error_stream_too_large`: `consumer` (the verb that needs the whole
# table, or "collect() or compute()") is run on a parquet plan whose columns need
# at least `bytes`, more than the memory budget, and nothing but a summary or a
# head() runs in chunks. `what` is NULL for that, or what is too large to hold
# ("the groups of the summary": a streamed summary's groups). `fixed`: the
# option set the budget.
abort_stream_too_large <- function(what, consumer, budget, bytes = NULL, fixed = FALSE) {
  size <- if (!is.null(bytes)) sprintf(" (at least %s)", stream_bytes_text(bytes)) else ""
  collecting <- grepl("^collect", consumer)
  head <- if (!is.null(what)) {
    sprintf("Can't run `%s` on a parquet plan larger than GPU memory: %s%s are too many to hold.",
            consumer, what, size)
  } else if (collecting) {
    sprintf("Can't collect a parquet plan larger than GPU memory: the columns it reads need at least %s, more than the memory budget.",
            stream_bytes_text(bytes))
  } else {
    sprintf("Can't run `%s` on a parquet plan larger than GPU memory: the columns it reads need at least %s, more than the memory budget.",
            consumer, stream_bytes_text(bytes))
  }
  tip <- if (!is.null(what) && grepl("^head", consumer)) {
    "Ask `head()` for fewer rows, or use `filter()` or `select()` to keep fewer rows or columns before it."
  } else if (!is.null(what)) {
    "Group by fewer columns, or use `filter()` or `select()` to keep less before the summary."
  } else {
    paste("Only a `summarise()` of `n()`, `sum()`, `mean()`, `min()`, `max()`, `any()` or `all()`, and `head()`, run in chunks over a file larger than GPU memory.",
          if (collecting) "Reduce the data with one of them before `collect()`, or use" else
            sprintf("`%s` needs the whole table: reduce the data with one of them first, or use", consumer),
          "`filter()` or `select()` to keep fewer rows or columns.")
  }
  rlang::abort(
    c(head, x = stream_budget_text(budget, fixed), i = tip),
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
# the read, when its columns are over the memory budget (counted from the data
# where the footer can't say, stream_over_lb(): refused only on a lower bound
# counted from the file, so a file whose footer only looks too large is read).
stream_check_eager <- function(scan) {
  ctx <- stream_ctx()
  if (is.infinite(ctx$budget)) return(invisible())
  total <- stream_over_lb(scan, ctx)
  if (is.null(total)) return(invisible())
  rlang::abort(
    c(sprintf("Can't read %s into GPU memory: its columns need at least %s, more than the memory budget.",
              parquet_files_label(scan$paths), stream_bytes_text(total)),
      x = stream_budget_text(ctx$budget, ctx$fixed),
      i = "An eager read holds the whole file on the GPU. Use `read_parquet_gpu(lazy = TRUE)` and a `summarise()` or `head()`, or `filter()` and `select()` before `collect()`: a summary or a head() is then run in chunks."),
    class = "cuplyr_error_stream_too_large", verb = "read_parquet_gpu()", budget = ctx$budget, bytes = total,
    call = NULL
  )
}

# A scan a plan reads in one piece (a table the plan uses twice, a join's check
# of its keys: whatever lower_scan() reads that is not a chunk; a scan that
# streams never comes here) is refused, before the read, when it is over the
# memory budget of the run, counted as for stream_over_lb(): only when a lower
# bound of what it takes (measured on the data where the footer can't say) passes
# the budget, so one that fits is read. Over the row groups the reader decodes
# (a pushed `==` counts only those its bloom filters keep). Only while a plan
# runs (`.stream_state$ctx`); an eager read has its own check.
stream_guard_scan <- function(scan) {
  ctx <- .stream_state$ctx
  if (is.null(ctx) || is.infinite(ctx$budget)) return(invisible())
  total <- stream_over_lb(scan, ctx)
  if (is.null(total)) return(invisible())
  consumer <- stream_consumer_verb()
  rlang::abort(
    c(sprintf("Can't read %s in one piece: its columns need at least %s, more than the memory budget.",
              parquet_files_label(scan$paths), stream_bytes_text(total)),
      x = stream_budget_text(ctx$budget, ctx$fixed),
      i = "The plan needs this table whole: it uses it more than once, a join's check of its keys reads it, or nothing in it summarises it. Use `filter()` or `select()` to keep fewer rows or columns before that step, or a `summarise()` or `head()` to reduce it."),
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
# budget. The plan runs once: nothing here retries it, and the out-of-memory
# retry of wrap_gpu_call() does not run it again once a scan has streamed.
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
# the input as before); else the result table (types not yet reconciled). The
# sample read of the decision is made once for the whole call: the compute()
# at the end finds it.
stream_run_now <- function(.data, aggregations, retained_groups, group_order) {
  ops <- .subset2(.data, "lazy_ops")
  if (!inherits(ops, "ast_node")) return(NULL)
  # (a plan without a parquet scan under a chain reads no memory state)
  scan <- stream_plan_scan(ops)
  if (is.null(scan)) return(NULL)
  ctx <- stream_ctx()
  if (is.infinite(ctx$budget)) return(NULL)
  # a cheap test first, from the footer alone: the scan as written (every
  # column, every row group) is at least what the optimized plan reads
  est <- stream_estimate(scan)
  if (is.null(est) || sum(est$hi) <= ctx$budget * stream_fit_fraction) return(NULL)
  prev <- .stream_state$samples
  .stream_state$samples <- ctx$samples
  on.exit(.stream_state$samples <- prev, add = TRUE)
  node <- ast_summarise(input_node(.data), aggregations, .subset2(.data, "groups"), retained_groups,
                        on_sum_overflow = "double", group_order = group_order)
  x <- push_op(.data, node)
  optimized <- optimize_ast(.subset2(x, "lazy_ops"))
  m <- stream_match(optimized)
  if (is.null(m) || is.null(m$summ)) return(NULL)
  if (is.null(stream_decide(.subset2(m$src, "scan"), ctx))) return(NULL)
  compute(x)
}
