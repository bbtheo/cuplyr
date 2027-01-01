# Printing a tbl_gpu: a tibble's header and a glimpse()-style body

#' Summary header of a tbl_gpu (pillar)
#'
#' dplyr's `tbl_sum()` for a data frame or tibble: `"A tibble"` (`"A data
#' frame"` for an ungrouped table from a plain `data.frame`) with the
#' dimensions, plus the groups of a grouped table.
#'
#' @param x A `tbl_gpu`.
#' @param ... Ignored.
#' @return A named character vector.
#' @export
#' @importFrom pillar tbl_sum
#'
#' @examplesIf has_gpu()
#' gpu_df <- tbl_gpu(data.frame(x = 1:3, y = c("a", "b", "c")))
#' # the header lines that print() puts above the table
#' pillar::tbl_sum(gpu_df)
tbl_sum.tbl_gpu <- function(x, ...) {
  out <- stats::setNames(
    pillar::dim_desc(x),
    if (isTRUE(.subset2(x, "bare_df"))) "A data frame" else "A tibble"
  )
  groups <- .subset2(x, "groups")
  if (is_rowwise_gpu(x)) {
    # dplyr's tbl_sum.rowwise_df(): the rowwise vars, "" when there are none
    out <- c(out, Rowwise = paste(groups, collapse = ", "))
  } else if (length(groups) > 0L) {
    out <- c(out, Groups = paste0(paste(groups, collapse = ", "), " [",
                                  count_label(count_groups(x)), "]"))
  }
  out
}

# A count as pillar writes one in a header; a double (a parquet footer's row count)
# is formatted as an integer, not as `1e+05`
count_label <- function(n) {
  mark <- if (identical(getOption("OutDec"), ",")) "." else ","
  formatC(n, big.mark = mark, format = "d")
}

# pillar caches the number of colours, and only tibble's print()/format() refresh
# it. Formatting an empty tibble does; called before any line is styled.
refresh_pillar_colours <- function() {
  invisible(format(tibble::tibble()))
}

#' @rdname print.tbl_gpu
#' @export
format.tbl_gpu <- function(x, width = NULL, ..., n = NULL, max_extra_cols = NULL,
                           max_footer_lines = NULL) {
  refresh_pillar_colours()

  # the header wraps at the print width; the body follows glimpse()'s rule, which
  # ignores an infinite width option
  body_w <- body_width(width)
  if (!is.finite(body_w)) body_w <- getOption("width", 80)
  width <- print_width(width)
  # the rows the body shows: glimpse() keeps `as.integer(width / 3)` of them at most
  n <- preview_rows(n, body_w)

  # A lazy table with pending operations runs its plan once and shows the result.
  # Nothing is kept: `res` is freed when format() returns, and `x` stays as it is.
  if (has_pending_ops(x)) {
    # A plan over a file is never run to print it: a bare scan or a select/rename
    # chain over one reads just the first rows (when its first row groups are
    # small), any other plan shows its schema.
    kind <- scan_plan_kind(x)
    if (identical(kind, "other")) {
      return(unmaterialized_lines(x, width))
    }
    if (identical(kind, "projection")) {
      res <- tryCatch(
        {
          preview <- scan_preview_table(x, n)
          if (!is.null(preview)) list(table = preview, nrow = scan_footer_nrow(x))
        },
        error = function(e) e
      )
      if (is.null(res)) {
        return(unmaterialized_lines(x, width))
      }
      if (inherits(res, "error")) {
        return(lazy_failure_lines(x, res, width))
      }
      return(c(tbl_gpu_body_lines(res$table, width, body_w, "A tbl_gpu [lazy]", n,
                                  dims = dim_desc_n(res$nrow, length(res$table$schema$names))),
               lazy_footer(width)))
    }
    res <- tryCatch(compute(x), error = function(e) e)
    if (inherits(res, "error")) {
      return(lazy_failure_lines(x, res, width))
    }
    return(c(tbl_gpu_body_lines(res, width, body_w, "A tbl_gpu [lazy]", n), lazy_footer(width)))
  }

  if (is.null(.subset2(x, "ptr"))) {
    return(unmaterialized_lines(x, width))
  }

  # The data of a table restored from disk is gone: the message in place of the rows
  res <- tryCatch(tbl_gpu_body_lines(x, width, body_w, "A tbl_gpu", n), error = function(e) e)
  if (inherits(res, "error")) {
    if (is_table_gone(res)) {
      return(lazy_failure_lines(x, table_gone_condition(), width, lazy = FALSE))
    }
    stop(res)
  }
  res
}

#' Print a GPU table
#'
#' `print()` and `format()` of a `tbl_gpu` show a tibble's header (class,
#' dimensions, groups) and, in place of the table, a [glimpse()][glimpse.tbl_gpu]-style
#' preview of the first rows of each column. Only those rows are copied from the
#' GPU, never the whole table. A lazy table with pending steps is run to show it
#' (see [tbl_gpu()]).
#'
#' @param x A `tbl_gpu`.
#' @param width The width of the output in characters. `NULL` (the default)
#'   uses the `width` option. With `Inf` the column lines still stop at the
#'   width of the console, as for a tibble.
#' @param ... Not used.
#' @param n The number of rows shown for each column: one number of at least 0,
#'   truncated to a whole number. `NULL` (the default) gives 10, as for a
#'   tibble. `print()` never fails on `n`: anything that is not one number of
#'   at least 0 also gives 10. For a negative number a tibble does the same,
#'   but it errors on `NA` and shows 1 row for `TRUE`. At most one
#'   third of the width of the output is shown, as `glimpse()` does, so `Inf`
#'   is safe on a large table. `n = 0` shows the column names and no values.
#' @param max_extra_cols,max_footer_lines Accepted so that a call written for a
#'   tibble works, and ignored: every column of the preview is shown and there
#'   is no footer to cut.
#'
#' @return `print()` returns `x`, invisibly; `format()` the lines of the output,
#'   as a character vector.
#' @seealso [glimpse.tbl_gpu()] for the preview `print()` uses.
#' @export
#'
#' @examplesIf has_gpu()
#' gpu_df <- tbl_gpu(data.frame(x = 1:3, y = c("a", "b", "c")))
#' print(gpu_df)
#' print(gpu_df, n = 2)
print.tbl_gpu <- function(x, width = NULL, ..., n = NULL, max_extra_cols = NULL,
                          max_footer_lines = NULL) {
  writeLines(format(x, width = width, ..., n = n, max_extra_cols = max_extra_cols,
                    max_footer_lines = max_footer_lines))
  invisible(x)
}

# The schema of a lazy table that is not run. Every line is subtle, as pillar's
# header and footer lines are.
unmaterialized_lines <- function(x, width) {
  grouping <- lazy_grouping_sum(x)
  c(
    pillar::style_subtle(wrap_text("A tbl_gpu [lazy, not materialized]", width, "# ")),
    pillar::style_subtle(schema_line(.subset2(x, "schema"), width, .subset2(x, "unspecified"))),
    pillar::style_subtle(wrap_text(
      paste0("Operations pending: ", ast_count_ops(.subset2(x, "lazy_ops"))), width, "# ")),
    if (length(grouping) > 0L) {
      tbl_gpu_header(x, width, c("A tbl_gpu" = "", grouping))[-1L]
    },
    lazy_footer(width)
  )
}

# A lazy table whose plan failed: the header with unknown rows, the schema, the
# plan size and the condition's message. print() never re-raises it. `lazy = FALSE`:
# an eager table whose data is gone, without the plan lines.
lazy_failure_lines <- function(x, err, width, lazy = TRUE) {
  ncols <- length(.subset2(x, "schema")$names)
  dims <- sub("^1", "??", pillar::dim_desc(matrix(0L, 1L, ncols)))
  sum <- c(dims, lazy_grouping_sum(x))
  msg <- strsplit(conditionMessage(err), "\n", fixed = TRUE)[[1L]]
  if (length(msg) == 0L) msg <- ""
  if (is_table_gone(err)) {
    # (rlang wrapped the message at the console width: wrap its paragraphs at `width`)
    paras <- table_gone_text()
    msg <- paste0(c("", rep(paste0(cli::symbol$info, " "), length(paras) - 1L)), paras)
  }
  failed <- unlist(lapply(seq_along(msg), function(k) {
    wrap_text(msg[[k]], width, if (k == 1L) (if (lazy) "# Plan failed: " else "# ") else "#   ")
  }))
  c(
    tbl_gpu_header(x, width, sum, name = if (lazy) "A tbl_gpu [lazy]" else "A tbl_gpu"),
    pillar::style_subtle(schema_line(.subset2(x, "schema"), width, .subset2(x, "unspecified"))),
    if (lazy) {
      pillar::style_subtle(wrap_text(
        paste0("Operations pending: ", ast_count_ops(.subset2(x, "lazy_ops"))), width, "# "))
    },
    pillar::style_subtle(failed),
    # (the hint to collect() would contradict "the GPU data is gone")
    if (lazy && !is_table_gone(err)) lazy_footer(width)
  )
}

# `text` split at spaces into lines of at most `limit` characters, the first
# starting with `first`, the others with `cont`. A wider word keeps its own line.
wrap_text <- function(text, limit, first, cont = "#   ") {
  words <- strsplit(text, " ", fixed = TRUE)[[1L]]
  out <- character()
  cur <- first
  started <- FALSE
  for (w in words) {
    cand <- if (started) paste(cur, w) else paste0(cur, w)
    if (started && nchar(cand, type = "width") > limit) {
      out <- c(out, cur)
      cur <- paste0(cont, w)
    } else {
      cur <- cand
    }
    started <- TRUE
  }
  c(out, cur)
}

# The hint ending a lazy print, wrapped as pillar wraps its footers: at most
# `width - 1` characters a line, the first starting with the info bullet
lazy_footer <- function(width) {
  pillar::style_subtle(wrap_text(
    "Use collect() to get the data and explain() to see the plan",
    width - 1L, paste0("# ", cli::symbol$info, " ")
  ))
}

# "# Schema: a <dbl>, b <chr>" wrapped at `width`. A wider entry keeps its own line.
schema_line <- function(schema, width, unspecified = NULL) {
  entries <- paste0(display_names(schema$names), " <",
                    schema_type_abbr(schema, unspecified), ">")
  lead <- "# Schema: "
  cont <- "#   "
  lines <- character()
  cur <- lead
  first <- TRUE
  for (k in seq_along(entries)) {
    piece <- paste0(entries[[k]], if (k < length(entries)) "," else "")
    sep <- if (first) "" else " "
    if (!first && nchar(cur) + nchar(sep) + nchar(piece) > width) {
      lines <- c(lines, cur)
      cur <- paste0(cont, piece)
    } else {
      cur <- paste0(cur, sep, piece)
    }
    first <- FALSE
  }
  c(lines, cur)
}

# The label pillar shows for each column of the collected table, from the schema
# alone, by position. `unspecified`: the BOOL8 columns collect() turns back into
# vctrs::unspecified(), which pillar labels "???". `lvls`: levels_by_position(schema).
schema_type_abbr <- function(schema, unspecified = NULL, lvls = levels_by_position(schema)) {
  types <- unname(schema$types)
  out <- character(length(types))
  for (i in seq_along(types)) {
    out[[i]] <- switch(types[[i]],
      DICTIONARY32 = if (is.null(lvls[[i]])) "int"
                     else if (isTRUE(attr(lvls[[i]], "ordered"))) "ord" else "fct",
      FLOAT64 = , FLOAT32 = "dbl",
      INT64 = , UINT64 = "int64",
      INT32 = , INT16 = , INT8 = , UINT16 = , UINT8 = "int",
      UINT32 = , DECIMAL32 = , DECIMAL64 = , DECIMAL128 = "dbl",
      BOOL8 = "lgl",
      STRING = "chr",
      TIMESTAMP_DAYS = "date",
      LIST = "list",
      STRUCT = "struct",
      if (isTRUE(startsWith(types[[i]], "TIMESTAMP_"))) "dttm"
      else if (isTRUE(startsWith(types[[i]], "DURATION_"))) "drtn"
      else tolower(types[[i]])
    )
  }
  if (length(unspecified) > 0L) {
    hit <- match(unspecified, schema$names)
    hit <- hit[!is.na(hit) & types[hit] %in% "BOOL8"]
    out[hit] <- "???"
  }
  out
}

# The header and the glimpse()-style body of a table with nothing pending.
# `dims` replaces the dimensions in the header (a preview of a file knows its row
# count from the footer).
tbl_gpu_body_lines <- function(x, width, body_w, name, n = 10L, dims = NULL) {
  if (is.null(dims)) {
    header <- tbl_gpu_header(x, width, name = name)
  } else {
    sum <- tbl_sum(x)
    sum[[1L]] <- dims
    header <- tbl_gpu_header(x, width, sum, name = name)
  }
  # the first `n` rows, as pillar's glimpse() lays them out
  c(header, glimpse_body_lines(preview_frame(x, n), body_w))
}

# The number of rows a print() shows: `n` when it is one number of at least 0, else
# 10, tibble's default. print() never fails on an unusable `n` (NULL, NA, a negative
# number, a string, a logical), where tibble may error or read it differently. At
# most the `as.integer(width / 3)` rows pillar's glimpse() keeps, so `n = Inf`
# never copies a large table.
preview_rows <- function(n, width) {
  if (!is.numeric(n) || length(n) != 1L || is.na(n) || n < 0) {
    n <- 10L
  }
  as.integer(min(n, as.integer(width / 3)))
}

# pillar's own glimpse() of the preview tibble, without its "Rows:" and "Columns:"
# lines
glimpse_body_lines <- function(preview, width) {
  out <- utils::capture.output(pillar::glimpse(preview, width = width))
  out[-(1:2)]
}

# What a preview shows for a column R cannot hold (gpu_head() returns NULL for it)
unholdable_placeholder <- "[cannot be shown in R]"

# A column of `n` NAs that glimpse() shows as `<label> text`
unholdable_column <- function(n, label, text = unholdable_placeholder) {
  structure(rep(NA, n), class = "cuplyr_unholdable", label = label, text = text)
}

#' @importFrom pillar type_sum
#' @exportS3Method pillar::type_sum cuplyr_unholdable
type_sum.cuplyr_unholdable <- function(x) {
  attr(x, "label", exact = TRUE)
}

#' @importFrom pillar format_glimpse
#' @exportS3Method pillar::format_glimpse cuplyr_unholdable
format_glimpse.cuplyr_unholdable <- function(x, ...) {
  attr(x, "text", exact = TRUE)
}

# The first `n` rows of a table with GPU data as the tibble collect() would give for
# them, from one gpu_head() call. A column R cannot hold is an
# unholdable_column(); if the transfer itself fails, every one is.
preview_frame <- function(x, n) {
  schema <- .subset2(x, "schema")
  # the names collect() uses (an NA name comes back as ""), not display_names()
  col_names <- schema$names
  raw <- tryCatch(gpu_head(.subset2(x, "ptr"), as.integer(n), col_names),
                   error = function(e) NULL)
  nrows <- function() {
    held <- Filter(Negate(is.null), raw)
    if (length(held) > 0L) NROW(held[[1L]]) else min(n, dim(x)[1L])
  }
  labels <- schema_type_abbr(schema, .subset2(x, "unspecified"))
  if (is.null(raw)) {
    cols <- lapply(labels, function(l) unholdable_column(nrows(), l, "[preview unavailable]"))
    names(cols) <- col_names
    return(tibble::as_tibble(cols, .name_repair = "minimal"))
  }
  bad <- which(vapply(raw, is.null, logical(1)))
  # (these marks are collect()'s to raise, not the preview's)
  attr(raw, "cuplyr_lossy") <- NULL
  attr(raw, "cuplyr_unholdable") <- NULL
  len <- nrows()
  for (i in bad) raw[i] <- list(rep(NA, len))
  # integer64 without bit64 past 2^53 is rounded here, quietly
  out <- withCallingHandlers(
    finish_collected_frame(raw, schema, .subset2(x, "unspecified"), .subset2(x, "col_attrs")),
    cuplyr_warning_int64_precision = function(w) invokeRestart("muffleWarning")
  )
  for (i in bad) out[[i]] <- unholdable_column(len, labels[[i]])
  out
}

# The group or rowwise vars of `x` as tbl_sum() entries. The number of groups is
# only given when fixed group keys hold them: the plan is not run to count them.
lazy_grouping_sum <- function(x) {
  groups <- .subset2(x, "groups")
  if (is_rowwise_gpu(x)) {
    c(Rowwise = paste(groups, collapse = ", "))
  } else if (length(groups) > 0L) {
    keys <- fixed_keys_of(x)
    n <- if (!is.null(keys)) {
      paste0(" [", count_label(nrow(keys)), "]")
    } else {
      ""
    }
    c(Groups = paste0(paste(groups, collapse = ", "), n))
  } else {
    character()
  }
}

# The print width in the order of pillar 1.11.1's get_width_print(): the
# argument, then these options
print_width <- function(width = NULL) {
  width %||% getOption("pillar.width") %||% getOption("tibble.width") %||%
    getOption("dplyr.width") %||% getOption("width", 80)
}

# The width of the `$ col <type> values` body, as in pillar 1.11.1's
# get_width_glimpse(): the `width` argument as given, or the options' value if it
# is finite, else getOption("width")
body_width <- function(width = NULL) {
  if (!is.null(width)) {
    return(width)
  }
  width <- print_width()
  if (is.finite(width)) width else getOption("width", 80)
}

# tibble's header lines for `sum`, from pillar's own tbl_format_header() (`setup`
# holds the fields it reads), with the first name replaced. A longer `name` only
# replaces the text of the first line, after the padding, so the other lines stay
# those of an eager table.
tbl_gpu_header <- function(x, width, sum = tbl_sum(x), name = "A tbl_gpu") {
  names(sum)[1] <- "A tbl_gpu"
  out <- pillar::tbl_format_header(x, list(tbl_sum = sum, width = width))
  if (!identical(name, "A tbl_gpu")) {
    out[1L] <- sub("A tbl_gpu", name, out[1L], fixed = TRUE)
  }
  out
}

# Column names as printed (nchar(NA_character_) is NA, which would break the width
# arithmetic)
display_names <- function(nms) {
  nms[is.na(nms)] <- "NA"
  nms
}
