# Rows of a parquet scan by position
#
# head(), tail() and slice() by fixed positions need a few rows of a file, and libcudf
# decodes whole row groups. When such a step sits on a scan, with nothing between them that
# looks at other rows, its positions go to the read (lower_scan_rows()), which brings back
# only the rows' pages, decoded on the CPU, or the row groups that hold them. The step then
# takes its rows from what came. parquet_rows.cpp has the reading and the choice;
# scan_rows_wanted() is the one place that says which plans qualify, for the lowering and for
# explain().

parquet_state$rows_route <- "rule"

# Test hook: how a step that takes rows by position reads its scan. "rule" (the default):
# pages or row groups, whichever is estimated to be faster; "file": never anything but the
# whole file; "groups": the row groups that hold the rows; "pages": the pages, whatever that
# costs, and row groups where a page can't be read this way. With an argument, sets it and
# returns the old value.
parquet_rows_route <- function(mode) {
  old <- parquet_state$rows_route
  if (missing(mode)) {
    return(old)
  }
  parquet_state$rows_route <- match.arg(mode, c("rule", "file", "groups", "pages"))
  invisible(old)
}

# How many of slice()'s positions may not follow the one before, and how many are sorted when
# they aren't in order. More of them name rows all over the file as a rule, and it is read
# whole.
scan_rows_most_apart <- 5000
scan_rows_most_unsorted <- 2000

# File types whose read signals nothing whatever the values are, so rows that aren't read
# can't have warned or failed. (A DECIMAL or a nanosecond timestamp may be rounded, a UINT64
# may be too large.)
scan_quiet_types <- setdiff(names(parquet_types),
                            c("DECIMAL32", "DECIMAL64", "DECIMAL128", "TIMESTAMP_NANOSECONDS", "UINT64"))

# The rows that the slice step `node` takes by position from the scan below it, or NULL when
# it takes them any other way or the scan has to be read whole for it: list(mode, amount) for
# "head" and "tail", list(mode, positions, count, from, to) for "index", the last three from
# parquet_position_ranges().
scan_rows_wanted <- function(node) {
  mode <- .subset2(node, "mode")
  if (!identical(.subset2(node, "type"), "slice") || !mode %in% c("head", "tail", "index") ||
      isTRUE(.subset2(node, "is_prop")) || !isTRUE(cuplyr_opt("parquet_pushdown"))) {
    return(NULL)
  }
  scan <- scan_below_rows(.subset2(node, "input"))
  if (is.null(scan)) {
    return(NULL)
  }
  if (!identical(mode, "index")) {
    amount <- .subset2(node, "amount")
    return(if (is.finite(amount)) list(mode = mode, amount = amount))
  }
  positions <- .subset2(node, "raw_indices")
  if (length(positions) > max(1000, .subset2(scan, "nrow") / 2)) {
    return(NULL)
  }
  unsorted <- if (identical(parquet_state$rows_route, "rule")) scan_rows_most_unsorted else Inf
  rows <- parquet_position_ranges(positions, scan_rows_most_apart, unsorted)
  if (!is.null(rows)) c(list(mode = mode, positions = positions), rows)
}

# The parquet scan below `node` if every step down to it keeps each row where it is, makes it
# from that row alone and signals nothing, and so does the read; else NULL.
scan_below_rows <- function(node) {
  while (!identical(type <- .subset2(node, "type"), "source")) {
    ok <- switch(type,
      select = , rename = , barrier = TRUE,
      # (a vector constant is held to the number of rows)
      mutate = !isTRUE(.subset2(node, "rowwise")) &&
        !any(vapply(.subset2(node, "expressions"), join_record_signals, logical(1))),
      FALSE
    )
    if (!ok) {
      return(NULL)
    }
    node <- .subset2(node, "input")
  }
  scan <- .subset2(node, "scan")
  if (is.null(scan) || !is.null(.subset2(node, "source_ptr")) || !is.null(.subset2(node, "shared")) ||
      !identical(.subset2(scan, "format"), "parquet") || !is.null(.subset2(scan, "limit")) ||
      length(.subset2(scan, "predicates")) > 0L) {
    return(NULL)
  }
  types <- .subset2(scan, "file_types")
  if (!is.null(columns <- .subset2(scan, "columns"))) {
    types <- types[match(columns, .subset2(scan, "file_names"))]
  }
  if (all(types %in% scan_quiet_types)) scan
}

# explain()'s words for it.
scan_rows_text <- function(want) {
  if (identical(want$mode, "index")) {
    return(sprintf("rows needed: %s by position", format(want$count, big.mark = ",", scientific = FALSE)))
  }
  n <- format(floor(abs(want$amount)), big.mark = ",", scientific = FALSE)
  first <- identical(want$mode, "head")
  if (want$amount >= 0) {
    return(sprintf("rows needed: %s %s", if (first) "first" else "last", n))
  }
  sprintf("rows needed: all but the %s %s", if (first) "last" else "first", n)
}

# Run the slice step `ast`, whose rows the scan below it can be asked for (`want`,
# scan_rows_wanted()). The scan is told through `read`, an environment, in which
# lower_scan() leaves the rows that came (`from` and `to`), or nothing when all did.
lower_scan_rows <- function(ast, want, source_ptr) {
  read <- new.env(parent = emptyenv())
  read$want <- want
  ptr <- lower_and_execute(with_scan_rows(.subset2(ast, "input"), read), source_ptr)
  if (is.null(read$from)) {
    return(lower_slice_step(ast, ptr))
  }
  switch(want$mode,
    head = gpu_slice_head(ptr, read$size, FALSE),
    tail = gpu_slice_tail(ptr, read$size, FALSE),
    index = gpu_slice_ranges(ptr, want$positions, read$from, read$to)
  )
}

# The plan with `read` in the record of the scan at its bottom.
with_scan_rows <- function(node, read) {
  if (identical(.subset2(node, "type"), "source")) {
    node$scan$rows <- read
    return(node)
  }
  node$input <- with_scan_rows(.subset2(node, "input"), read)
  node
}

# The rows `want` names in a table of `total` rows: list(from, to, size), ranges, 0-based and
# `to` not included, and, for "head" and "tail", the number of rows. NULL when the whole
# table is to be read; `always` leaves that to the files alone.
scan_rows_ranges <- function(want, total, always) {
  if (identical(want$mode, "index")) {
    if (!always && want$count > total / 2) {
      return(NULL)
    }
    from <- want$from
    to <- want$to
    if (length(to) > 0L && to[[length(to)]] > total) {
      from <- from[from < total]
      to <- pmin(to[seq_along(from)], total)
    }
    return(list(from = from, to = to))
  }
  # (as compute_slice_size() in ops_slice.cpp)
  n <- want$amount
  size <- min(max(if (n >= 0) floor(n) else ceiling(total + n), 0), total)
  if (size == total && !always) {
    return(NULL)
  }
  from <- if (identical(want$mode, "head")) 0 else total - size
  if (size == 0) list(from = numeric(), to = numeric(), size = 0) else list(from = from, to = from + size, size = size)
}

# What gpu_parquet_read() and gpu_parquet_read_pages() are told of the rows that `read`
# (lower_scan_rows()) asks for, given the rows of each file: list(nrow, from, to), or NULL to
# read everything.
scan_rows_request <- function(read, nrow) {
  total <- sum(nrow)
  if (total == 0) {
    return(NULL)
  }
  ranges <- scan_rows_ranges(read$want, total, always = !identical(parquet_state$rows_route, "rule"))
  if (is.null(ranges)) {
    return(NULL)
  }
  read$size <- ranges$size
  list(nrow = as.double(nrow), from = ranges$from, to = ranges$to)
}
