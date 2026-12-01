# CSV on the GPU (#226)
#
# read_csv_gpu() reads a CSV file with libcudf on the GPU. A lazy read is a
# *scan*: the same `ast_source(schema, scan = )` node read_parquet_gpu() makes,
# with `scan$format = "csv"`, so the optimizer's column pruning and the
# explain() text reach it; lower_scan() hands a CSV scan to csv_lower_scan().
# What a column's type is gets decided when read_csv_gpu() is called, as readr
# does (csv_make_scan()); src/io_csv.cpp has the libcudf glue and the parsing
# that follows readr's rules.

csv_state <- new.env(parent = emptyenv())

# -----------------------------------------------------------------------------
# Errors
# -----------------------------------------------------------------------------

# A classed CSV error. `kind` is one of not_found, unknown_column,
# schema_changed, invalid; an argument check is the plain `cuplyr_error_csv`.
abort_csv <- function(kind, msg, path = NULL, bullets = NULL, call = NULL) {
  rlang::abort(
    c(msg, bullets),
    class = c(if (!is.null(kind)) paste0("cuplyr_error_csv_", kind), "cuplyr_error_csv"),
    path = path, call = call
  )
}

# Map an error out of libcudf to a classed one. A memory error keeps its class
# for wrap_gpu_call() (retry, then `cuplyr_error_gpu_oom`), with the file added.
csv_cpp_error <- function(e, path) {
  if (inherits(e, "cuplyr_error_csv")) {
    stop(e)
  }
  if (is_gpu_oom_error(e)) {
    e$message <- paste0(conditionMessage(e), " (reading CSV file '", path, "')")
    stop(e)
  }
  abort_csv("invalid", sprintf("Can't read CSV file '%s'.", path), path, bullets = c(x = conditionMessage(e)))
}

# -----------------------------------------------------------------------------
# Types
# -----------------------------------------------------------------------------

# The R type names `col_types` takes, and the GPU type each is read as.
csv_gpu_types <- c(
  logical = "BOOL8", integer = "INT32", double = "FLOAT64", numeric = "FLOAT64",
  character = "STRING", Date = "TIMESTAMP_DAYS", POSIXct = "TIMESTAMP_MICROSECONDS",
  integer64 = "INT64"
)

# `col_types` as a named character vector of GPU types: NULL is none, a named
# character vector or list of R type names is checked.
csv_col_types <- function(col_types) {
  if (is.null(col_types) || length(col_types) == 0L) {
    return(character())
  }
  if (is.list(col_types)) {
    ok <- all(vapply(col_types, function(x) is.character(x) && length(x) == 1L && !is.na(x), logical(1)))
    if (!ok) {
      abort_csv(NULL, "`col_types` must be a named character vector or list of R type names.")
    }
    col_types <- unlist(col_types, use.names = TRUE)
  }
  if (!is.character(col_types) || anyNA(col_types) || is.null(names(col_types)) ||
      anyNA(names(col_types)) || any(!nzchar(names(col_types))) || anyDuplicated(names(col_types))) {
    abort_csv(NULL, "`col_types` must be a named character vector or list of R type names.",
              bullets = c(i = "For example `col_types = c(id = \"integer\", day = \"Date\")`; columns it leaves out are guessed."))
  }
  bad <- !col_types %in% names(csv_gpu_types)
  if (any(bad)) {
    abort_csv(NULL, sprintf("Unknown column type %s in `col_types`.", paste0("\"", col_types[bad][[1L]], "\"")),
              bullets = c(i = paste0("The types are ", paste0("\"", names(csv_gpu_types), "\"", collapse = ", "), ".")))
  }
  stats::setNames(unname(csv_gpu_types[col_types]), names(col_types))
}

# -----------------------------------------------------------------------------
# The header
# -----------------------------------------------------------------------------

# The fields of the first record of the file after `skip` lines (and any blank
# lines), as readr would name the columns: spaces around a field trimmed, quotes
# taken off. NULL for a file with no record. Reads the head of the file only: a
# record that doesn't fit is looked for again with a longer one.
csv_first_record <- function(path, skip, delim, quote) {
  con <- file(path, "rb")
  on.exit(close(con))
  size <- 65536L
  repeat {
    seek(con, 0)
    b <- readBin(con, "raw", size)
    eof <- length(b) < size
    rec <- csv_record_in(b, skip, delim, quote, eof)
    if (!identical(rec, "more")) {
      return(rec)
    }
    size <- size * 16L
  }
}

# The first record in the bytes `b` of the head of a file ("more" when it may
# go on past them, NULL when there is none).
csv_record_in <- function(b, skip, delim, quote, eof) {
  nl <- as.raw(10L)
  cr <- as.raw(13L)
  n <- length(b)
  pos <- 1L
  if (n >= 3L && all(b[1:3] == as.raw(c(0xef, 0xbb, 0xbf)))) {
    pos <- 4L
  }
  end_of_data <- function() if (eof) NULL else "more"
  for (i in seq_len(skip)) {
    if (pos > n) {
      return(end_of_data())
    }
    hit <- which(b[pos:n] == nl)
    if (length(hit) == 0L) {
      return(end_of_data())
    }
    pos <- pos + hit[[1L]]
  }
  # blank lines come before the header
  repeat {
    if (pos > n) {
      return(end_of_data())
    }
    if (b[[pos]] == nl) {
      pos <- pos + 1L
    } else if (b[[pos]] == cr && pos < n && b[[pos + 1L]] == nl) {
      pos <- pos + 2L
    } else if (b[[pos]] == cr && pos == n && !eof) {
      return("more")
    } else {
      break
    }
  }
  seg <- b[pos:n]
  quoted <- if (nzchar(quote)) cumsum(seg == charToRaw(quote)) else integer(length(seg))
  stops <- which(seg == nl & quoted %% 2L == 0L)
  if (length(stops) == 0L) {
    if (!eof) {
      return("more")
    }
    rec <- seg
  } else {
    rec <- seg[seq_len(stops[[1L]] - 1L)]
  }
  if (length(rec) > 0L && rec[[length(rec)]] == cr) {
    rec <- rec[-length(rec)]
  }
  csv_split_record(rec, delim, quote)
}

# The fields of one record (raw bytes, no line end).
csv_split_record <- function(rec, delim, quote) {
  inside <- if (nzchar(quote)) cumsum(rec == charToRaw(quote)) %% 2L == 1L else logical(length(rec))
  cuts <- which(rec == charToRaw(delim) & !inside)
  from <- c(1L, cuts + 1L)
  to <- c(cuts - 1L, length(rec))
  vapply(seq_along(from), function(k) {
    piece <- if (to[[k]] >= from[[k]]) rec[from[[k]]:to[[k]]] else raw()
    csv_field_text(piece, quote)
  }, character(1))
}

csv_field_text <- function(piece, quote) {
  blank <- piece %in% as.raw(c(32L, 9L))
  if (length(piece) > 0L && !all(blank)) {
    first <- which(!blank)[[1L]]
    last <- utils::tail(which(!blank), 1L)
    piece <- piece[first:last]
  } else {
    piece <- raw()
  }
  txt <- rawToChar(piece)
  Encoding(txt) <- "UTF-8"
  if (nzchar(quote) && length(piece) >= 2L && startsWith(txt, quote) && endsWith(txt, quote)) {
    txt <- substr(txt, 2L, nchar(txt) - 1L)
    txt <- gsub(strrep(quote, 2L), quote, txt, fixed = TRUE)
  }
  txt
}

# The names of the file's columns, as readr names them: the header (quiet: the
# repair message once, when the file is opened), X1, X2, ... without one, or
# the names given.
csv_column_names <- function(fields, col_names, quiet) {
  if (is.character(col_names)) {
    if (length(col_names) != length(fields)) {
      return(NULL)
    }
    return(vctrs::vec_as_names(col_names, repair = "unique", quiet = quiet))
  }
  if (isTRUE(col_names)) {
    return(vctrs::vec_as_names(fields, repair = "unique", quiet = quiet))
  }
  paste0("X", seq_along(fields))
}

# -----------------------------------------------------------------------------
# Guessing a column's type, as vroom's guess_type__() does
# -----------------------------------------------------------------------------

# The rows vroom looks at: `guess_num = min(rows, guess_max)` of them, rows
# 0, step, 2 * step, ... (step = rows %/% guess_num) and always the last one.
# 0-based row numbers.
csv_guess_rows <- function(rows, guess_max) {
  num <- min(rows, guess_max)
  if (num <= 0) {
    return(numeric())
  }
  step <- rows %/% num
  c(if (num > 1) (seq_len(num - 1) - 1) * step, rows - 1)
}

csv_re_double <- function(decimal) {
  dm <- if (identical(decimal, ",")) "[,]" else "[.]"
  paste0("^[+-]?(?:[0-9]+", dm, "?[0-9]*|", dm, "[0-9]+)(?:[eEsSfFdDlL][+-]?[0-9]*)?$")
}

csv_re_datetime <- paste0(
  "^([0-9]{4})-([0-9]{2})-([0-9]{2})(?:[T ]([0-9]{2})(?::([0-9]{2})(?::([0-9]{2})(?:[.]([0-9]+))?)?)?)?",
  "(Z|[+-][0-9]{2}(?::?[0-9]{2})?)?$"
)

# Is each text a date-time vroom's ISO 8601 parser accepts (and that exists)?
csv_is_datetime <- function(x) {
  m <- regmatches(x, regexec(csv_re_datetime, x, perl = TRUE))
  vapply(m, function(g) {
    if (length(g) == 0L) {
      return(FALSE)
    }
    day <- sprintf("%s-%s-%s", g[[2L]], g[[3L]], g[[4L]])
    parsed <- suppressWarnings(as.Date(day, format = "%Y-%m-%d"))
    num <- function(i) if (nzchar(g[[i]])) as.integer(g[[i]]) else 0L
    !is.na(parsed) && identical(format(parsed, "%Y-%m-%d"), day) &&
      num(5L) <= 23L && num(6L) <= 59L && num(7L) <= 60L
  }, logical(1))
}

# The type R reads a column of these texts as: `x` is the sampled texts, NA where
# one is missing. `readr` guesses a number with grouping marks ("1,000") as a
# number and a time of day ("10:00:00") as hms: here both are character.
csv_guess_type <- function(x, decimal = ".") {
  if (length(x) == 0L) {
    return("character")
  }
  v <- x[!is.na(x) & nzchar(x)]
  if (length(v) == 0L) {
    return("logical")
  }
  if (all(v %in% c("T", "t", "True", "TRUE", "true", "F", "f", "False", "FALSE", "false"))) {
    return("logical")
  }
  # a leading zero not followed by the decimal mark is not a number
  zero <- startsWith(v, "0") & nchar(v) > 1L & substr(v, 2L, 2L) != decimal
  if (!any(zero) && all(grepl(csv_re_double(decimal), v, perl = TRUE) |
                        grepl("^[+-]?(?:[iI][nN][fF]|[nN][aA][nN])$", v, perl = TRUE))) {
    return("double")
  }
  if (all(grepl("^[0-9]{4}[-/][0-9]{2}[-/][0-9]{2}$", v, perl = TRUE))) {
    return("Date")
  }
  if (all(csv_is_datetime(v))) {
    return("POSIXct")
  }
  "character"
}

# -----------------------------------------------------------------------------
# Reading
# -----------------------------------------------------------------------------

# The `nrows` the reader is asked for: n_max, and a preview's limit.
csv_nrows <- function(n_max, limit = NULL) {
  n <- min(n_max, limit %||% Inf)
  if (n > .Machine$integer.max) -1 else n
}

# One read of `cols` of the file, as the types `types` (GPU type names).
csv_read_ptr <- function(path, opts, file_names, cols, types, nrows) {
  tryCatch(
    gpu_csv_read(path, file_names, cols, types, opts$header, opts$skip, nrows, opts$delim, opts$quote,
                 opts$na, opts$decimal_mark),
    error = function(e) csv_cpp_error(e, path)
  )
}

# The types of the columns `cols` that `col_types` doesn't declare, guessed from
# the rows vroom samples: one parse of those columns as text, the whole file
# (after `skip`, up to `n_max`) because the rows sampled depend on how many
# there are, then only the sampled rows are collected.
csv_guess_columns <- function(path, opts, file_names, cols, guess_max) {
  ptr <- csv_read_ptr(path, opts, file_names, cols, rep("STRING", length(cols)), csv_nrows(opts$n_max))
  rows <- gpu_dim(ptr)[[1L]]
  idx <- csv_guess_rows(rows, guess_max)
  if (length(idx) == 0L) {
    return(rep("STRING", length(cols)))
  }
  sample <- gpu_collect(gpu_gather_rows(list(ptr), as.double(idx)), cols)
  vapply(cols, function(nm) {
    csv_gpu_types[[csv_guess_type(sample[[nm]], opts$decimal_mark)]]
  }, character(1), USE.NAMES = FALSE)
}

# The R-facing schema of the columns `cols` of a CSV scan.
csv_schema_for <- function(cols, scan) {
  types <- unname(scan$file_types[match(cols, scan$file_names)])
  list(
    names = cols,
    types = types,
    factor_levels = NULL,
    tz = tz_from_positions(cols, types, rep("UTC", length(cols)))
  )
}

# The scan record of a file: its header read, the columns checked, the types of
# the columns it reads decided. Returns it with its R-facing `schema`.
csv_make_scan <- function(path, columns, declared, col_names, opts, guess_max) {
  fields <- csv_first_record(path, opts$skip, opts$delim, opts$quote)
  if (is.null(fields)) {
    abort_csv("invalid", sprintf("CSV file '%s' has no columns: it is empty after `skip`.", path), path)
  }
  file_names <- csv_column_names(fields, col_names, quiet = FALSE)
  if (is.null(file_names)) {
    abort_csv(NULL, sprintf("`col_names` has %d names but CSV file '%s' has %d columns.",
                            length(col_names), path, length(fields)), path)
  }
  if (!is.null(columns)) {
    miss <- setdiff(columns, file_names)
    if (length(miss) > 0L) {
      abort_csv("unknown_column",
                sprintf("CSV file '%s' has no column%s %s.", path, if (length(miss) > 1L) "s" else "",
                        paste0("`", miss, "`", collapse = ", ")), path)
    }
  }
  unknown <- setdiff(names(declared), file_names)
  if (length(unknown) > 0L) {
    abort_csv("unknown_column",
              sprintf("`col_types` names %s, which CSV file '%s' does not have.",
                      paste0("`", unknown, "`", collapse = ", "), path), path)
  }
  used <- columns %||% file_names
  types <- stats::setNames(rep(NA_character_, length(file_names)), file_names)
  types[names(declared)[names(declared) %in% used]] <- declared[names(declared) %in% used]
  guess <- used[is.na(types[used])]
  if (length(guess) > 0L) {
    types[guess] <- csv_guess_columns(path, opts, file_names, guess, guess_max)
  }
  scan <- list(
    format = "csv",
    paths = path,
    file_names = file_names,
    file_types = unname(types),
    columns = columns,
    predicates = list(),
    csv = c(opts, list(col_names = if (is.character(col_names)) "given" else if (isTRUE(col_names)) "header" else "none"))
  )
  scan$schema <- csv_schema_for(used, scan)
  scan
}

# Read a CSV scan: the header again, compared with the scan's, one read, the
# conditions raised. `schema` is the R-facing schema of the columns the read
# returns. `scan$limit` (a preview) reads only that many rows.
# @return the pointer to the GPU table
csv_lower_scan <- function(scan, schema) {
  path <- scan$paths
  opts <- scan$csv
  if (!file.exists(path) || dir.exists(path)) {
    abort_csv(if (dir.exists(path)) "invalid" else "not_found",
              sprintf(if (dir.exists(path)) "'%s' is a directory, not a CSV file." else "CSV file '%s' does not exist.",
                      path), path)
  }
  fields <- csv_first_record(path, opts$skip, opts$delim, opts$quote)
  names_arg <- switch(opts$col_names, given = scan$file_names, header = TRUE, none = FALSE)
  now <- if (is.null(fields)) NULL else csv_column_names(fields, names_arg, quiet = TRUE)
  if (!identical(now, scan$file_names)) {
    abort_csv("schema_changed", sprintf("CSV file '%s' changed after it was opened.", path), path,
              bullets = c(x = if (is.null(now)) "it has no columns now" else
                                sprintf("it had the columns %s, now %s",
                                        paste0("`", scan$file_names, "`", collapse = ", "),
                                        paste0("`", now, "`", collapse = ", ")),
                          i = "Call `read_csv_gpu()` again."))
  }
  cols <- scan$columns %||% scan$file_names
  if (!identical(cols, schema$names)) {
    rlang::abort("Internal error: the scan's columns differ from its schema.", class = "cuplyr_error_internal")
  }
  types <- scan$file_types[match(cols, scan$file_names)]
  ptr <- csv_read_ptr(path, opts, scan$file_names, cols, types, csv_nrows(opts$n_max, scan$limit))
  csv_raise_read_issues(ptr, cols, path)
  for (a in c("bad", "int_over")) {
    attr(ptr, a) <- NULL
  }
  csv_state$last <- list(paths = path, columns = cols, rows_read = gpu_dim(ptr)[[1L]])
  ptr
}

# What the read could not parse is missing, and R is told, as readr does.
csv_raise_read_issues <- function(ptr, cols, path) {
  bad <- attr(ptr, "bad", exact = TRUE)
  over <- attr(ptr, "int_over", exact = TRUE)
  if (is.null(bad) || !any(bad > 0)) {
    return(invisible())
  }
  hit <- which(bad > 0)
  line <- function(j) {
    sprintf("`%s` (%s)", cols[[j]], format(bad[[j]], big.mark = ","))
  }
  msg <- paste0("Some values of CSV file '", path, "' are not of their column's type and were read as NA: ",
                paste(vapply(hit, line, ""), collapse = ", "), ".")
  too_big <- which(over > 0)
  if (length(too_big) > 0L) {
    msg <- c(msg, i = paste0("Integers past what the type holds (R's integer: about 2.1 billion; ",
                             "`integer64`: 9.2e18) are NA, as in readr: ",
                             paste0("`", cols[too_big], "`", collapse = ", "), "."))
  }
  rlang::warn(msg, class = "cuplyr_warning_csv_parse", columns = cols[hit])
  invisible()
}

# Internal test hook: what the last CSV scan read asked of the reader (paths,
# columns, rows_read), NULL before any read since the last `reset = TRUE`.
# @keywords internal
csv_last_read <- function(reset = FALSE) {
  out <- csv_state$last
  if (isTRUE(reset)) {
    csv_state$last <- NULL
    return(invisible(out))
  }
  out
}

# -----------------------------------------------------------------------------
# read_csv_gpu()
# -----------------------------------------------------------------------------

#' Read a CSV file straight onto the GPU
#'
#' `read_csv_gpu()` parses a CSV file on the GPU with libcudf and gives the
#' result readr's `read_csv()` gives for the same file: the same column types,
#' the same missing values, the same values. Like [tbl_gpu()] it respects the
#' execution mode: a lazy table (the default) holds a *scan* that reads the file
#' when the plan runs, so a later `select()` or `summarise()` reads only the
#' columns it uses; an eager one reads it now.
#'
#' @param path One CSV file. (libcudf reads one source at a time; read several
#'   files one by one and combine them with `bind_rows()`.)
#' @param columns Optional character vector (not empty): read only these
#'   columns, returned in this order, as readr's `col_select` does. Columns not
#'   read are never parsed or guessed.
#' @param col_types `NULL` (guess every column), or a named character vector or
#'   list of R type names for some of the columns: `"logical"`, `"integer"`,
#'   `"double"` (`"numeric"` is accepted too), `"character"`, `"Date"`,
#'   `"POSIXct"` and `"integer64"`. The names are the file's column names; the
#'   other columns are guessed. There is no factor type: a CSV column of text
#'   reads as `character`, as in readr.
#' @param col_names `TRUE` (the first line after `skip` names the columns),
#'   `FALSE` (no header: the columns are `X1`, `X2`, ...) or a character vector
#'   of names (the first line is data).
#' @param delim The field delimiter, one character.
#' @param quote The quote character, one character, or `""` for none. A quote
#'   inside a quoted field is written twice.
#' @param na Character vector of strings that are missing values. A field
#'   equal to one of them (after the spaces around it are trimmed, quoted or
#'   not) is `NA`. libcudf's own list (`"NULL"`, `"n/a"`, ...) is not used.
#' @param skip Lines to skip before the header (or the first row).
#' @param n_max Most data rows to read (not counting the header), `Inf` for all.
#' @param decimal_mark The decimal mark of the numbers: `"."` or `","`.
#' @param guess_max Number of rows the column types are guessed from, as in
#'   readr: up to this many rows spread over the file (rows 1, 1 + k, 1 + 2k, ...
#'   and always the last one), not the first rows.
#' @param lazy `TRUE`, `FALSE`, or `NULL` for the session default, as in
#'   [tbl_gpu()].
#'
#' @return A `tbl_gpu`.
#'
#' @details
#' ## Types
#' Columns are guessed as in readr (vroom 1.7): a column whose values are all
#' `T`, `F`, `TRUE`, `FALSE`, `true`, `false`, `True` or `False` is `logical`; one
#' that holds only numbers is `double` (whole numbers are doubles too: use
#' `col_types` for `integer` or `integer64`; a leading zero that is not
#' followed by the decimal mark, as in `007`, is not a number); `YYYY-MM-DD` and
#' `YYYY/MM/DD` are `Date`; ISO 8601 date-times are `POSIXct` in UTC (`T` or a
#' space between date and time, optional seconds and fraction, `Z` or an offset
#' that is applied: `10:00+02:00` is 08:00 UTC); a column with no value at all
#' is `logical`; anything else is `character`. A value further down the file
#' that is not of the guessed type is `NA`, with a warning of class
#' `cuplyr_warning_csv_parse`. An `integer` column is read as a 64-bit integer
#' first and a whole number outside R's integer range (`-2147483647` to
#' `2147483647`) is `NA` with that warning; `integer64` columns are exact.
#'
#' Doubles are parsed with the arithmetic of readr's parser, so they have the
#' same bits as readr's, which for numbers written with 16 or 17 digits is not
#' always the nearest double.
#'
#' The types are decided when `read_csv_gpu()` is called, by parsing the file
#' once (as text, the columns that `col_types` does not declare) to find the
#' rows readr samples. When `col_types` declares every column that is read, only
#' the header is read then and nothing else until the plan runs. The plan reads
#' the file again every time it runs, with the types that were decided.
#'
#' ## Differences from readr
#' * One file only, not a vector of files or a URL; no compressed files.
#' * `col_types` takes R type names, not `readr::cols()`; there is no `factor`,
#'   `time` (hms), `number` or `skip` type, and no `col_guess()` per column
#'   (leave a column out of `col_types` to guess it).
#' * A column that readr guesses as `number` (digits with grouping marks such as
#'   `1,000`, or a currency sign) or as `time` (`10:00:00`, an `hms`) is
#'   `character` here. Compact ISO 8601 date-times without separators
#'   (`20200101T100000`) are `character` too; with `col_types = "POSIXct"` they
#'   are `NA`.
#' * A date-time offset is applied, as in readr; a fraction of a second is cut
#'   at microseconds, which is what a GPU `POSIXct` holds.
#' * An `integer64` text of more than 19 digits (past 64 bits) is `NA`; readr's
#'   parser wraps it around to some other number.
#' * `trim_ws`, `escape_backslash`, `comment`, `skip_empty_rows` and `locale`
#'   have no argument: spaces and tabs around a field are always trimmed (a
#'   quoted field too), backslash escapes and comments are not read, blank
#'   lines are skipped, and `decimal_mark` is the one locale setting.
#'   `delim` and `quote` must be one byte.
#' * `read_csv_gpu()` has no `name_repair`: duplicate and empty names are made
#'   unique as readr does (`a...1`, `a...2`, `...3`, with its message).
#' * A row with too few fields has `NA` for the rest, a row with too many drops
#'   the extra fields; readr says so in `problems()`, this does not.
#' * A lazy table does not use a reader filter: libcudf's CSV reader has none,
#'   so a `filter()` runs on the GPU after the read. Column pruning does reach
#'   the reader.
#' * The `print()` and `glimpse()` of a lazy table over a file of at most
#'   128 MB read its first rows, and do not know its row count (`??`); a
#'   larger file prints its columns only. `dim()` of a lazy table reads the
#'   file.
#'
#' ## If the file changes
#' A lazy table remembers the column names and types the file had when
#' `read_csv_gpu()` was called. If the names are different when the plan runs,
#' the read stops with an error of class `cuplyr_error_csv_schema_changed`.
#' If only the data changed the new data is read, with the old types (a value
#' that no longer fits is `NA`).
#'
#' ## Errors
#' All errors have class `cuplyr_error_csv`, and a more specific one that
#' names the file: `cuplyr_error_csv_not_found`, `_unknown_column` (`columns` or
#' `col_types` names a column the file doesn't have), `_schema_changed` and
#' `_invalid` (libcudf could not read the file). A wrong argument is a plain
#' `cuplyr_error_csv`. Running out of GPU memory is `cuplyr_error_gpu_oom`.
#'
#' @seealso [read_parquet_gpu()], [tbl_gpu()], [collect.tbl_gpu()]
#' @export
#' @examplesIf has_gpu()
#' library(dplyr)
#' path <- tempfile(fileext = ".csv")
#' write.csv(mtcars, path, row.names = FALSE)
#' read_csv_gpu(path, col_types = c(cyl = "integer")) |>
#'   filter(mpg > 25) |>
#'   collect()
#' unlink(path)
read_csv_gpu <- function(path, columns = NULL, col_types = NULL, col_names = TRUE, delim = ",",
                         quote = "\"", na = c("", "NA"), skip = 0, n_max = Inf, decimal_mark = ".",
                         guess_max = min(1000, n_max), lazy = NULL) {
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) {
    abort_csv(NULL, "`path` must be a single file path.",
              bullets = c(i = "Read several files one by one and combine them with `bind_rows()`."))
  }
  if (!is.null(columns) && (!is.character(columns) || length(columns) == 0L || anyNA(columns) ||
                            anyDuplicated(columns))) {
    abort_csv(NULL, "`columns` must be NULL or a non-empty character vector of unique column names.")
  }
  declared <- csv_col_types(col_types)
  if (!(is.logical(col_names) && length(col_names) == 1L && !is.na(col_names)) &&
      !(is.character(col_names) && length(col_names) > 0L && !anyNA(col_names))) {
    abort_csv(NULL, "`col_names` must be TRUE, FALSE or a character vector of column names.")
  }
  one_byte <- function(x) is.character(x) && length(x) == 1L && !is.na(x) && nchar(x, "bytes") == 1L
  if (!one_byte(delim) || delim %in% c("\n", "\r")) {
    abort_csv(NULL, "`delim` must be a single character.")
  }
  if (!(is.character(quote) && length(quote) == 1L && !is.na(quote) && nchar(quote, "bytes") <= 1L) ||
      identical(quote, delim)) {
    abort_csv(NULL, "`quote` must be a single character (not the delimiter), or \"\" for no quoting.")
  }
  if (!(is.character(decimal_mark) && length(decimal_mark) == 1L && decimal_mark %in% c(".", ",")) ||
      identical(decimal_mark, delim)) {
    abort_csv(NULL, "`decimal_mark` must be \".\" or \",\", and not the delimiter.")
  }
  if (!is.character(na) || anyNA(na)) {
    abort_csv(NULL, "`na` must be a character vector without missing values.")
  }
  count <- function(x, ok_inf = FALSE) {
    is.numeric(x) && length(x) == 1L && !is.na(x) && x >= 0 && (is.finite(x) || ok_inf) && x == round(x)
  }
  if (!count(skip)) {
    abort_csv(NULL, "`skip` must be a non-negative whole number.")
  }
  if (!count(n_max, ok_inf = TRUE)) {
    abort_csv(NULL, "`n_max` must be a non-negative whole number, or `Inf`.")
  }
  if (!count(guess_max, ok_inf = TRUE)) {
    abort_csv(NULL, "`guess_max` must be a non-negative whole number, or `Inf`.")
  }
  mode <- resolve_exec_mode(lazy)
  path <- normalizePath(path.expand(path), mustWork = FALSE)
  if (!file.exists(path)) {
    abort_csv("not_found", sprintf("CSV file '%s' does not exist.", path), path)
  }
  if (dir.exists(path)) {
    abort_csv("invalid", sprintf("'%s' is a directory, not a CSV file.", path), path)
  }
  opts <- list(header = isTRUE(col_names), skip = skip, n_max = n_max, delim = delim, quote = quote,
               na = na, decimal_mark = decimal_mark)

  wrap_gpu_call("read_csv", {
    scan <- csv_make_scan(path, columns, declared, col_names, opts, guess_max)
    schema <- scan$schema
    scan$schema <- NULL
    if (identical(mode, "lazy")) {
      new_tbl_gpu(ptr = NULL, schema = schema, lazy_ops = ast_source(schema, scan = scan),
                  exec_mode = "lazy")
    } else {
      new_tbl_gpu(ptr = lower_scan(scan, schema), schema = schema, exec_mode = "eager")
    }
  })
}

# "csv[a.csv; cols=x,y]": scan_to_string() for a CSV scan.
csv_scan_to_string <- function(scan, schema) {
  paste0("csv[", basename(scan$paths), "; cols=", paste(schema$names, collapse = ","), "]")
}

# A CSV file is previewed (print(), glimpse()) when it is small: the preview
# reads its first rows, a file has no footer to say how far into it they are.
csv_preview_ok <- function(scan) {
  size <- file.size(scan$paths)
  is.na(size) || size <= scan_preview_max_bytes
}
