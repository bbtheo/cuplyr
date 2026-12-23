# Pushdown into a parquet scan: column projection (scan_project()) and the filter
# conjuncts libcudf's reader decides exactly (push_into_scan(), the last pass of
# optimize_segment()).
#
# The reader compares the FILE's values: no cast, no NA sentinel. A wrong row set
# is the worst outcome, so only the few atoms of scan_atom() are pushed, and
# anything doubtful stays above the scan, which costs only the row-group skipping:
# - FLOAT64: libcudf (checked on 26.10) takes a NaN in a row group's footer min or
#   max for a bound and skips the group, losing its rows.
# - STRING: libcudf takes the footer's deprecated min/max, in signed byte order,
#   as byte-order bounds. The probes on 26.10 returned the right rows, but this
#   is not proved.
# - A column with untrustworthy statistics (`scan$stats_bad`, found by
#   src/parquet_footer.cpp): a min or max of the wrong length, a min above its
#   max, or a null count the reader would misuse. It would skip row groups that
#   hold rows, or fail the read.
# A Bloom filter holds the bits of each value, so an `==` atom is exact only if
# every value R calls equal to the literal has the literal's bits.

# `cuplyr.parquet_pushdown = FALSE` turns off projection and predicate pushdown.
scan_pushdown_enabled <- function() {
  cuplyr_opt("parquet_pushdown")
}

# File types the reader compares as R does (see above)
scan_pushable_types <- c("INT32", "INT64", "TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS")

# The scan record of a node, or NULL.
node_scan <- function(node) {
  if (identical(.subset2(node, "type"), "source")) .subset2(node, "scan")
}

# -----------------------------------------------------------------------------
# Projection
# -----------------------------------------------------------------------------

# The scan node reading only `keep` (in the order of the node's schema)
scan_project <- function(node, keep) {
  scan <- node$scan
  node$schema <- if (identical(scan$format, "csv")) {
    csv_schema_for(keep, scan)
  } else {
    parquet_schema_for(keep, list(names = scan$file_names, types = scan$file_types), scan$meta)
  }
  scan$columns <- keep
  node$scan <- scan
  node
}

# The column a plan that reads none still reads, for its row count: the first one
# R can hold (a LIST column would be an error); of a CSV file the first text
# column (nothing is converted, so nothing can warn). Else the first.
scan_row_count_column <- function(node) {
  scan <- node$scan
  nms <- node$schema$names
  if (identical(scan$format, "csv")) {
    text <- which(scan$file_types[match(nms, scan$file_names)] == "STRING")
    return(nms[[if (length(text) > 0L) text[[1L]] else 1L]])
  }
  types <- scan$file_types[match(nms, scan$file_names)]
  ok <- which(vapply(types, parquet_type_supported, logical(1)))
  nms[[if (length(ok) > 0L) ok[[1L]] else 1L]]
}

# -----------------------------------------------------------------------------
# Predicates
# -----------------------------------------------------------------------------

# The conjuncts of `ir` split at its top-level `&`s, or NULL when `ir` isn't a
# `&` of logical operands (`i & d > 0` on an integer `i` is not an AND of two
# conditions, and a conjunct left over on its own would be a numeric filter).
scan_split_conjuncts <- function(ir, schema) {
  if (!identical(.subset2(ir, "kind"), "call") || !identical(.subset2(ir, "op"), "&") ||
      length(.subset2(ir, "args")) != 2L) {
    return(NULL)
  }
  parts <- list()
  add <- function(node) {
    if (identical(.subset2(node, "kind"), "call") && identical(.subset2(node, "op"), "&") &&
        length(.subset2(node, "args")) == 2L) {
      for (a in .subset2(node, "args")) add(a)
    } else {
      type <- tryCatch(ir_infer_type(node, schema), error = function(e) NA_character_)
      if (!identical(type, "BOOL8")) {
        parts <<- NULL
      } else if (!is.null(parts)) {
        parts[[length(parts) + 1L]] <<- node
      }
    }
  }
  add(ir)
  parts
}

scan_compare_ops <- c(">" = "GREATER", ">=" = "GREATER_EQUAL", "<" = "LESS", "<=" = "LESS_EQUAL",
                      "==" = "EQUAL", "!=" = "NOT_EQUAL")
scan_flipped_ops <- c(">" = "<", ">=" = "<=", "<" = ">", "<=" = ">=", "==" = "==", "!=" = "!=")

# The literal of a comparison with a column of file type `type`, as the reader
# gets it, or NULL when it does not convert exactly.
scan_literal <- function(lit, type) {
  v <- .subset2(lit, "value")
  lt <- .subset2(lit, "type")
  if (isTRUE(.subset2(lit, "na")) || is.null(v) || is.null(lt) || length(v) != 1L || is.na(v)) {
    return(NULL)
  }
  whole <- function(x, bound) is.finite(x) && x == floor(x) && abs(x) <= bound
  plain <- is.null(attributes(v))
  switch(type,
    # R's NA_integer_ is read as missing, so the literal can't be that value
    INT32 = {
      if (!plain || !lt %in% c("INT32", "FLOAT64")) return(NULL)
      x <- as.numeric(v)
      if (whole(x, 2147483647)) x
    },
    # Below 2^53: the GPU compares an INT64 with a double literal as doubles,
    # which rounds larger values, and an atom must say what the predicate above
    # the scan would. A whole double literal arrives typed INT64
    # (ir_int64_retype_cmp()), not integer64, and stays above.
    INT64 = {
      if (lt %in% c("INT32", "FLOAT64") && plain) {
        x <- as.numeric(v)
        if (whole(x, 2^53 - 1)) x
      } else if (identical(lt, "INT64") && inherits(v, "integer64") && requireNamespace("bit64", quietly = TRUE)) {
        # (compared as integer64 first: converting one past 2^53 warns)
        lim <- bit64::as.integer64("9007199254740991")
        if (isTRUE(v <= lim) && isTRUE(v >= -lim)) as.numeric(v)
      }
    },
    TIMESTAMP_DAYS = {
      if (!identical(lt, "TIMESTAMP_DAYS") || !inherits(v, "Date")) return(NULL)
      x <- as.numeric(v)
      if (whole(x, 2147483647)) x
    },
    # whole seconds only: the literal is a double count of seconds
    TIMESTAMP_MICROSECONDS = {
      if (!identical(lt, "TIMESTAMP_MICROSECONDS") || !inherits(v, "POSIXct")) return(NULL)
      x <- as.numeric(v)
      if (whole(x, 9007199254) && abs(x * 1e6) <= 2^53) x * 1e6
    },
    NULL
  )
}

# The smallest value of an integer file type: R's NA
scan_int_min <- function(type) if (identical(type, "INT32")) -2147483648 else -9223372036854775808

# The atoms of a conjunct, or NULL when it can't be pushed: `list(text, code,
# atoms)`, `text` being the reader's note (parquet_last_read()), `code` the
# conjunct as R code (explain()) and an atom `list(col, op, type, value)`.
# - `col <cmp> lit` (either order): a null value gives a null comparison, which
#   drops the row like R's NA. For INT32/INT64 the reader sees R's NA (the type's
#   minimum) as a number, so `<`, `<=` and `!=` get a `col > MIN` atom.
# - `!is.na(col)` on INT32/INT64, as `col > MIN`. Not as IS_NULL, which skips row
#   groups by their null count, and a writer may leave that out. `is.na(col)` is
#   not pushed: the sentinel is not null.
scan_atom <- function(ir, scan, schema) {
  if (!identical(.subset2(ir, "kind"), "call")) {
    return(NULL)
  }
  op <- .subset2(ir, "op")
  args <- .subset2(ir, "args")
  col_ok <- function(name) {
    i <- match(name, schema$names)
    if (is.na(i) || anyDuplicated(schema$names) > 0L) return(NULL)
    f <- match(name, scan$file_names)
    # (a cast column or a factor has another type than the file)
    if (is.na(f) || !identical(schema$types[[i]], scan$file_types[[f]]) ||
        !scan$file_types[[f]] %in% scan_pushable_types ||
        name %in% scan$stats_bad) {
      return(NULL)
    }
    scan$file_types[[f]]
  }
  is_col <- function(a) identical(.subset2(a, "kind"), "col")
  is_lit <- function(a) identical(.subset2(a, "kind"), "lit")
  int_min <- function(col, type) list(col = col, op = "GREATER", type = type, value = scan_int_min(type))

  if (op %in% names(scan_compare_ops) && length(args) == 2L) {
    a <- args[[1L]]
    b <- args[[2L]]
    if (is_lit(a) && is_col(b)) {
      tmp <- a
      a <- b
      b <- tmp
      op <- scan_flipped_ops[[op]]
    }
    if (!is_col(a) || !is_lit(b)) return(NULL)
    col <- .subset2(a, "name")
    type <- col_ok(col)
    if (is.null(type)) return(NULL)
    value <- scan_literal(b, type)
    if (is.null(value)) return(NULL)
    atoms <- list(list(col = col, op = scan_compare_ops[[op]], type = type, value = value))
    if (type %in% c("INT32", "INT64") && op %in% c("<", "<=", "!=")) {
      atoms <- c(atoms, list(int_min(col, type)))
    }
    return(list(text = paste(col, op, scan_value_text(b)),
                code = paste(plan_names(col), op, plan_ir_text(b)), atoms = atoms))
  }

  # !is.na(col) on an integer column
  if (identical(op, "!") && length(args) == 1L) {
    inner <- args[[1L]]
    if (identical(.subset2(inner, "kind"), "call") && identical(.subset2(inner, "op"), "is.na") &&
        length(.subset2(inner, "args")) == 1L && is_col(.subset2(inner, "args")[[1L]])) {
      col <- .subset2(.subset2(inner, "args")[[1L]], "name")
      type <- col_ok(col)
      if (isTRUE(type %in% c("INT32", "INT64"))) {
        return(list(text = paste0("!is.na(", col, ")"), code = paste0("!is.na(", plan_names(col), ")"),
                    atoms = list(int_min(col, type))))
      }
    }
  }
  NULL
}

# How a literal reads in the reader's note
scan_value_text <- function(lit) {
  v <- .subset2(lit, "value")
  format(v)
}

# Does an IR tree hold a missing literal? Anything not recognised counts as
# missing: a safety test that errs towards "yes".
scan_ir_has_missing <- function(ir) {
  switch(as.character(.subset2(ir, "kind"))[1L],
    col = FALSE,
    lit = {
      v <- .subset2(ir, "value")
      isTRUE(.subset2(ir, "na")) || is.null(v) || !is.atomic(v) ||
        (inherits(v, "integer64") && !requireNamespace("bit64", quietly = TRUE)) ||
        anyNA(v)
    },
    vec = {
      v <- .subset2(ir, "value")
      is.null(v) || !is.atomic(v) ||
        (inherits(v, "integer64") && !requireNamespace("bit64", quietly = TRUE)) ||
        anyNA(v)
    },
    call = any(vapply(.subset2(ir, "args"), scan_ir_has_missing, logical(1))),
    TRUE
  )
}

# May `part` be a filter condition of its own? lower_filter() folds a node's
# predicates into one `&`, where a missing literal takes the type of the operand
# beside it; alone it is FLOAT64 and gpu_filter_expr() refuses it (ir_infer_type()
# still says BOOL8). So a part needs a column, no missing literal, and a logical
# type.
scan_part_standalone <- function(part, schema) {
  length(ir_cols(part)) > 0L && !scan_ir_has_missing(part) &&
    identical(tryCatch(ir_infer_type(part, schema), error = function(e) NA_character_), "BOOL8")
}

# A filter directly on a parquet scan, with what the reader can decide moved into
# the scan: the scan when every conjunct was pushed, the filter with the others
# over the scan when some were, or `node` itself. A partly pushed predicate keeps
# its unpushed parts, ANDed in order. If a part left over can't stand alone
# (scan_part_standalone()), the user's whole filter stays above the scan.
scan_absorb_filter <- function(node) {
  scan_node <- .subset2(node, "input")
  scan <- .subset2(scan_node, "scan")
  schema <- .subset2(scan_node, "schema")
  # a CSV reader has no filter
  if (identical(.subset2(scan, "format"), "csv")) {
    return(node)
  }
  # Grouped, `.by` and rowwise filters stay whole. So does one holding an
  # integer-overflow check: in dplyr it warns for the rows its siblings would drop.
  if (isTRUE(.subset2(node, "grouped"))) {
    return(node)
  }
  preds <- .subset2(node, "predicates")
  if (any(vapply(preds, record_checked_int, logical(1)))) {
    return(node)
  }

  pushed <- list()
  residual <- list()
  parts_left <- list()
  for (p in preds) {
    ir <- .subset2(p, "ir")
    split <- scan_split_conjuncts(ir, schema)
    parts <- split %||% list(ir)
    hits <- lapply(parts, scan_atom, scan = scan, schema = schema)
    done <- !vapply(hits, is.null, logical(1))
    pushed <- c(pushed, hits[done])
    if (all(done)) {
      next
    }
    if (!any(done)) {
      residual[[length(residual) + 1L]] <- p
      parts_left <- c(parts_left, parts)
      next
    }
    rest <- parts[!done]
    parts_left <- c(parts_left, rest)
    anded <- rest[[1L]]
    for (r in rest[-1L]) {
      anded <- ir_call("&", list(anded, r))
    }
    residual[[length(residual) + 1L]] <- make_predicate(anded, schema)
  }
  if (length(pushed) == 0L) {
    return(node)
  }
  scan$predicates <- c(scan$predicates, pushed)
  scan_node$scan <- scan
  if (length(residual) == 0L) {
    return(scan_node)
  }
  if (!all(vapply(parts_left, scan_part_standalone, logical(1), schema = schema))) {
    node$input <- scan_node
    return(node)
  }
  ast_filter_like(node, scan_node, residual)
}

# Does a segment hold a filter directly on a scan?
segment_filters_on_scan <- function(node) {
  while (!is.null(node)) {
    type <- .subset2(node, "type")
    if (identical(type, "join")) {
      return(segment_filters_on_scan(.subset2(node, "left")) ||
               segment_filters_on_scan(.subset2(node, "right")))
    }
    input <- .subset2(node, "input")
    if (identical(type, "filter") && !is.null(node_scan(input))) {
      return(TRUE)
    }
    node <- input
  }
  FALSE
}

# The pass: every filter directly on a scan (both sides of a join included).
push_into_scan <- function(ast) {
  if (is.null(ast) || identical(.subset2(ast, "type"), "source")) {
    return(ast)
  }
  if (identical(.subset2(ast, "type"), "join")) {
    ast$left <- push_into_scan(.subset2(ast, "left"))
    ast$right <- push_into_scan(.subset2(ast, "right"))
    return(ast)
  }
  input <- .subset2(ast, "input")
  if (identical(.subset2(ast, "type"), "filter") && !is.null(node_scan(input))) {
    return(scan_absorb_filter(ast))
  }
  pushed <- push_into_scan(input)
  if (!is_reference(pushed, input)) {
    ast$input <- pushed
  }
  ast
}

# Does a plan read a parquet scan anywhere?
plan_has_scan <- function(node) {
  while (!is.null(node)) {
    if (identical(.subset2(node, "type"), "join")) {
      return(plan_has_scan(.subset2(node, "left")) || plan_has_scan(.subset2(node, "right")))
    }
    if (!is.null(node_scan(node))) {
      return(TRUE)
    }
    node <- .subset2(node, "input")
  }
  FALSE
}

# For a verb that runs the pending plan at the verb and knows which columns it
# reads: a select of those keeps the others out of a parquet read. A plan over no
# scan is returned as it is.
plan_keep_columns <- function(.data, cols) {
  ops <- .subset2(.data, "lazy_ops")
  if (!scan_pushdown_enabled() || !inherits(ops, "ast_node") || !plan_has_scan(ops)) {
    return(.data)
  }
  names <- current_schema(.data)$names
  keep <- names[names %in% cols]
  if (length(keep) == 0L || length(keep) == length(names) || anyDuplicated(names) > 0L) {
    return(.data)
  }
  push_op(.data, ast_select(input_node(.data), keep))
}
