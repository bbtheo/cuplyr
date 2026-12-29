# CSV on the GPU
#
# read_csv_gpu() reads a CSV file with libcudf on the GPU. A lazy read is a scan
# like read_parquet_gpu()'s (R/io.R) with `scan$format = "csv"`, which lower_scan()
# hands to csv_lower_scan(). Column types are decided when read_csv_gpu() is called,
# as readr does; io_csv.cpp has the libcudf glue and the parsing by readr's rules.

csv_state <- new.env(parent = emptyenv())
csv_state$slice_rows <- 2^20
csv_state$small_file_bytes <- 4 * 2^20

# -----------------------------------------------------------------------------
# Errors
# -----------------------------------------------------------------------------

# A classed CSV error. `kind` is one of not_found, unknown_column,
# schema_changed, invalid; an argument check is the plain `cuplyr_error_csv`.
abort_csv <- function(kind, msg, path = NULL, bullets = NULL) {
  rlang::abort(
    c(msg, bullets),
    class = c(if (!is.null(kind)) paste0("cuplyr_error_csv_", kind), "cuplyr_error_csv"),
    path = path, call = NULL
  )
}

check_csv_exists <- function(path) {
  if (!file.exists(path)) {
    abort_csv("not_found", sprintf("CSV file '%s' does not exist.", path), path)
  }
  if (dir.exists(path)) {
    abort_csv("invalid", sprintf("'%s' is a directory, not a CSV file.", path), path)
  }
}

# Map an error out of libcudf to a classed one. A memory error keeps its class
# for wrap_gpu_call() (retry, then `cuplyr_error_gpu_oom`), with the file added.
csv_cpp_error <- function(e, path) {
  if (inherits(e, "cuplyr_error_csv") || is_gpu_fatal_error(e)) {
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

# Where the data of a file starts and what its header says. libcudf is told the
# number of *records* before the header (`skiprows`), so R and libcudf must agree
# on what a record is. The rule is the one libcudf and readr follow: a quote opens
# a quoted field only as the first byte of the field, and a line end inside a
# quoted field does not end the record (a quote in the middle of a field is a
# plain character: `5" pipe`).

# The bytes of a file that are compressed with a format libcudf would read by
# the file's extension.
csv_compressed_magic <- list(
  gzip = as.raw(c(0x1f, 0x8b)), zip = as.raw(c(0x50, 0x4b, 0x03, 0x04)), bzip2 = as.raw(c(0x42, 0x5a, 0x68)),
  xz = as.raw(c(0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00)), zstd = as.raw(c(0x28, 0xb5, 0x2f, 0xfd))
)

csv_check_plain_text <- function(first_bytes, path) {
  for (kind in names(csv_compressed_magic)) {
    magic <- csv_compressed_magic[[kind]]
    if (length(first_bytes) >= length(magic) && all(first_bytes[seq_along(magic)] == magic)) {
      abort_csv(NULL, sprintf("CSV file '%s' is %s-compressed.", path, kind), path,
                bullets = c(i = "`read_csv_gpu()` reads plain text files: decompress it first."))
    }
  }
  invisible()
}

# The quoted fields of the bytes `b`, as the positions of their opening and
# closing quote (`close` is Inf for a field the bytes end inside of). A doubled
# quote inside a quoted field is part of it.
csv_quote_spans <- function(b, delim, quote) {
  q <- which(b == quote)
  nq <- length(q)
  if (nq == 0L) {
    return(list(open = integer(), close = numeric()))
  }
  before <- b[pmax(q - 1L, 1L)]
  starts <- which(q == 1L | before == delim | before == as.raw(10L))
  open <- integer(length(starts))
  close <- numeric(length(starts))
  m <- 0L
  k <- 1L
  while (k <= length(starts)) {
    i <- starts[[k]]
    j <- i + 1L
    while (j < nq && q[[j + 1L]] == q[[j]] + 1L) {
      j <- j + 2L
    }
    m <- m + 1L
    open[[m]] <- q[[i]]
    if (j > nq) {
      close[[m]] <- Inf
      break
    }
    close[[m]] <- q[[j]]
    k <- k + 1L
    while (k <= length(starts) && starts[[k]] <= j) {
      k <- k + 1L
    }
  }
  list(open = open[seq_len(m)], close = close[seq_len(m)])
}

# The positions `at` (of bytes of `b`) that are inside a quoted field.
csv_inside_quotes <- function(at, spans) {
  if (length(spans$open) == 0L || length(at) == 0L) {
    return(logical(length(at)))
  }
  last <- findInterval(at, spans$open)
  last > 0L & at < spans$close[pmax(last, 1L)]
}

# The records that end in the bytes `b`, which start at a record: where each
# one begins and ends (its bytes, without the line end) and how many bytes of
# `b` they take up. `eof` says `b` ends the file, so that an unterminated last
# line is a record too.
csv_records <- function(b, delim, quote, eof) {
  nl <- which(b == as.raw(10L))
  if (length(quote) == 1L && length(nl) > 0L) {
    nl <- nl[!csv_inside_quotes(nl, csv_quote_spans(b, delim, quote))]
  }
  n <- length(b)
  start <- c(1L, nl + 1L)
  end <- c(nl - 1L, n)
  taken <- if (length(nl) > 0L) nl[[length(nl)]] else 0L
  if (eof && start[[length(start)]] <= n) {
    taken <- n
  } else {
    start <- start[-length(start)]
    end <- end[-length(end)]
  }
  cr <- end >= start & b[pmax(end, 1L)] == as.raw(13L)
  end[cr] <- end[cr] - 1L
  list(start = start, end = end, taken = taken)
}

# A record of only spaces and tabs (or nothing): readr takes it for a blank line.
csv_blank_record <- function(rec) {
  all(rec %in% as.raw(c(32L, 9L)))
}

# Where the data of the file starts: the first record after the `skip` first ones
# that is not blank, as its fields, the number of records before it (`skiprows`),
# whether it ends in CR LF (`crlf`) and how the file ends (`open_end`, see
# csv_check_tail()). NULL for a file with no such record. Reads a window of the file
# at a time, from a record start, and a larger one for a record that does not fit.
csv_head <- function(path, skip, delim, quote) {
  size <- file.size(path)
  con <- file(path, "rb")
  on.exit(close(con))
  magic <- readBin(con, "raw", 6L)
  csv_check_plain_text(magic, path)
  dl <- charToRaw(delim)
  qb <- if (nzchar(quote)) charToRaw(quote) else raw()
  pos <- if (length(magic) >= 3L && all(magic[1:3] == as.raw(c(0xef, 0xbb, 0xbf)))) 3 else 0
  open_end <- csv_check_tail(con, size, pos, dl, qb, path)
  if (skip > .Machine$integer.max) {
    return(NULL)
  }
  window <- 2^12  # (grown at every pass: most headers are found in the first one)
  seen <- 0
  repeat {
    seek(con, pos, rw = "read")
    b <- readBin(con, "raw", window)
    eof <- pos + length(b) >= size
    recs <- csv_records(b, dl, qb, eof)
    count <- length(recs$start)
    used <- min(count, max(skip - seen, 0))
    seen <- seen + used
    while (used < count) {
      used <- used + 1L
      rec <- if (recs$end[[used]] >= recs$start[[used]]) b[recs$start[[used]]:recs$end[[used]]] else raw()
      if (!csv_blank_record(rec)) {
        if (seen > .Machine$integer.max) {
          abort_csv("invalid", sprintf("CSV file '%s' has more than 2^31 - 1 lines before its first row.", path), path)
        }
        after <- recs$end[[used]] + 1L
        crlf <- after <= length(b) && b[[after]] == as.raw(13L)
        return(list(fields = csv_split_record(rec, dl, qb), skiprows = seen, crlf = crlf, open_end = open_end))
      }
      seen <- seen + 1
    }
    if (eof) {
      return(NULL)
    }
    if (count == 0L) {
      window <- window * 4
      if (window > .Machine$integer.max) {
        abort_csv("invalid", sprintf("CSV file '%s' has a record longer than 2 GB.", path), path)
      }
    } else {
      pos <- pos + recs$taken
      window <- min(window * 4, 2^24)
    }
  }
}

# The end of the file, read before libcudf reads it. Returns `open_end`: 0 when the
# last byte is a line end, 1 when it isn't, 2 when it is the delimiter (readr
# reads such a file differently, see read_raw() in io_csv.cpp). A file whose last
# byte is a quote that opens a field (`2,"`) is an error: libcudf reads one byte
# before that field, which faults the GPU for the rest of the session.
csv_check_tail <- function(con, size, start, delim, quote, path) {
  if (is.na(size) || size <= start) {
    return(0L)
  }
  seek(con, max(size - 2, start), rw = "read")
  tail <- readBin(con, "raw", 2L)
  n <- length(tail)
  open_end <- if (n == 0L || tail[[n]] %in% as.raw(c(10L, 13L))) 0L else if (tail[[n]] == delim) 2L else 1L
  if (length(quote) == 0L || n == 0L || tail[[n]] != quote) {
    return(open_end)
  }
  if (size - 1 > start && !(tail[[1L]] %in% c(delim, as.raw(10L)))) {
    return(open_end)
  }
  # The scan is O(file) in R and csv_head() runs for every read of the file, so its
  # answer is kept per file version. ctime moves on every write, rename and utime and
  # user tools can't set it, so a same-size rewrite with its mtime put back misses the
  # cache too (two writes within one clock tick read the same).
  info <- file.info(path, extra_cols = FALSE)
  stamp <- list(size = size, mtime = as.numeric(info$mtime), ctime = as.numeric(info$ctime),
                start = start, delim = delim, quote = quote)
  hit <- csv_state$tails[[path]]
  opens <- if (!is.null(hit) && identical(hit$stamp, stamp)) hit$opens else csv_tail_opens_field(con, size, start, delim, quote)
  if (is.na(opens)) {
    abort_csv("invalid", sprintf("CSV file '%s' has a record longer than 2 GB.", path), path)
  }
  if (is.null(hit) || !identical(hit$stamp, stamp)) {
    tails <- csv_state$tails %||% list()
    if (length(tails) >= 32L) tails <- tails[-1L]
    tails[[path]] <- list(stamp = stamp, opens = opens)
    csv_state$tails <- tails
  }
  if (opens) {
    abort_csv("invalid", sprintf("CSV file '%s' ends in a quote that opens a field.", path), path,
              bullets = c(i = "The file looks cut short: its last field is never closed."))
  }
  open_end
}

# TRUE when the last byte of the file (a quote) opens a field, FALSE when it closes
# one: the quoted fields are found from `start`, a window at a time. NA when a
# record is longer than 2 GB.
csv_tail_opens_field <- function(con, size, start, delim, quote) {
  pos <- start
  window <- 2^20
  repeat {
    seek(con, pos, rw = "read")
    b <- readBin(con, "raw", window)
    if (pos + length(b) >= size) {
      spans <- csv_quote_spans(b, delim, quote)
      return(length(b) %in% spans$open)
    }
    recs <- csv_records(b, delim, quote, FALSE)
    if (length(recs$start) == 0L) {
      window <- window * 4
      if (window > .Machine$integer.max) {
        return(NA)
      }
    } else {
      pos <- pos + recs$taken
      window <- min(window * 4, 2^24)
    }
  }
}

# The fields of one record (raw bytes, no line end).
csv_split_record <- function(rec, delim, quote) {
  cuts <- which(rec == delim)
  if (length(quote) == 1L) {
    cuts <- cuts[!csv_inside_quotes(cuts, csv_quote_spans(rec, delim, quote))]
  }
  from <- c(1L, cuts + 1L)
  to <- c(cuts - 1L, length(rec))
  vapply(seq_along(from), function(k) {
    piece <- if (to[[k]] >= from[[k]]) rec[from[[k]]:to[[k]]] else raw()
    csv_field_text(piece, quote)
  }, character(1))
}

csv_field_text <- function(piece, quote) {
  quote <- rawToChar(quote)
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
    txt <- gsub("^[ \t]+|[ \t]+$", "", txt)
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
  ok <- grepl(csv_re_datetime, x, perl = TRUE)
  y <- x[ok]
  if (length(y) == 0L) {
    return(ok)
  }
  # (the regex fixes the positions: YYYY-MM-DD, then T or a space, HH, :MM, :SS)
  day <- substr(y, 1L, 10L)
  parsed <- suppressWarnings(as.Date(day, format = "%Y-%m-%d"))
  has_h <- substr(y, 11L, 11L) %in% c("T", " ")
  has_m <- has_h & substr(y, 14L, 14L) == ":"
  has_s <- has_m & substr(y, 17L, 17L) == ":"
  part <- function(has, at, most) {
    fine <- rep(TRUE, length(y))
    fine[has] <- as.integer(substr(y[has], at, at + 1L)) <= most
    fine
  }
  good <- !is.na(parsed)
  good[good] <- format(parsed[good], "%Y-%m-%d") == day[good]
  ok[ok] <- good & part(has_h, 12L, 23L) & part(has_m, 15L, 59L) & part(has_s, 18L, 60L)
  ok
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
  # (every check is made on the first value alone first: a column that is not of the type
  # mostly fails there, and the rows are not looked at)
  all_are <- function(is) is(v[[1L]]) && all(is(v))
  is_double <- function(v) {
    # a leading zero not followed by the decimal mark is not a number
    zero <- startsWith(v, "0") & nchar(v) > 1L & substr(v, 2L, 2L) != decimal
    ok <- grepl(csv_re_double(decimal), v, perl = TRUE)
    if (!all(ok)) {
      ok[!ok] <- grepl("^[+-]?(?:[iI][nN][fF]|[nN][aA][nN])$", v[!ok], perl = TRUE)
    }
    ok & !zero
  }
  if (all_are(is_double)) {
    return("double")
  }
  if (all_are(function(v) grepl("^[0-9]{4}[-/][0-9]{2}[-/][0-9]{2}$", v, perl = TRUE))) {
    return("Date")
  }
  if (all_are(csv_is_datetime)) {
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

# The types of the columns `cols` that `col_types` doesn't declare, guessed from
# the rows vroom samples (see gpu_csv_sample()): one parse of those columns as
# text, the whole file (after `skip`, up to `n_max`) because the rows sampled
# depend on how many there are; only the sampled rows are collected. An eager read
# names in `keep` every column it returns: the parse is of those, and its text is
# returned too (`text`, NULL otherwise), for csv_lower_scan() to convert.
csv_guess_columns <- function(path, opts, head, file_names, cols, guess_max, keep = character()) {
  ptr <- tryCatch(
    gpu_csv_sample(path, file_names, cols, keep, opts$header, head$skiprows, csv_nrows(opts$n_max), opts$delim,
                   opts$quote, opts$na, guess_max, head$crlf, head$open_end, csv_state$small_file_bytes),
    error = function(e) csv_cpp_error(e, path)
  )
  text <- attr(ptr, "text", exact = TRUE)
  if (attr(ptr, "rows", exact = TRUE) == 0) {
    return(list(types = rep("STRING", length(cols)), text = text))
  }
  sample <- gpu_collect(ptr, cols)
  types <- vapply(cols, function(nm) {
    csv_gpu_types[[csv_guess_type(sample[[nm]], opts$decimal_mark)]]
  }, character(1), USE.NAMES = FALSE)
  list(types = types, text = text)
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
# the columns it reads decided. Returns it with its R-facing `schema`. With `eager`
# the read follows at once: when types were guessed, the scan has the text of its
# columns in `text`, so that csv_lower_scan() does not parse the file again.
csv_make_scan <- function(path, columns, declared, col_names, opts, guess_max, eager = FALSE) {
  head <- csv_head(path, opts$skip, opts$delim, opts$quote)
  if (is.null(head)) {
    abort_csv("invalid", sprintf("CSV file '%s' has no columns: it is empty after `skip`.", path), path)
  }
  fields <- head$fields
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
  text <- NULL
  if (length(guess) > 0L) {
    guessed <- csv_guess_columns(path, opts, head, file_names, guess, guess_max, if (eager) used else character())
    types[guess] <- guessed$types
    text <- guessed$text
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
  if (eager) {
    # (the read follows at once: a lazy plan reads the file as it is when it runs)
    scan$text <- text
    scan$head <- head
  }
  scan
}

# The header of a lazy scan's file as it is when the plan runs, compared with the scan's:
# csv_head()'s value.
csv_reread_head <- function(scan) {
  path <- scan$paths
  opts <- scan$csv
  check_csv_exists(path)
  head <- csv_head(path, opts$skip, opts$delim, opts$quote)
  names_arg <- switch(opts$col_names, given = scan$file_names, header = TRUE, none = FALSE)
  now <- if (is.null(head)) NULL else csv_column_names(head$fields, names_arg, quiet = TRUE)
  if (!identical(now, scan$file_names)) {
    abort_csv("schema_changed", sprintf("CSV file '%s' changed after it was opened.", path), path,
              bullets = c(x = if (is.null(now)) "it has no columns now" else
                                sprintf("it had the columns %s, now %s",
                                        paste0("`", scan$file_names, "`", collapse = ", "),
                                        paste0("`", now, "`", collapse = ", ")),
                          i = "Call `read_csv_gpu()` again."))
  }
  head
}

# Read a CSV scan: the conditions raised, `schema` the R-facing schema of the columns the
# read returns, `scan$limit` (a preview) reading only that many rows. An eager scan was
# made a moment ago, so it has its header (`scan$head`), and, when types were guessed, the
# text of its parse (`scan$text`), of which only the conversion is left; a lazy one reads
# the header again and compares it with its own. Returns the pointer to the GPU table.
csv_lower_scan <- function(scan, schema) {
  path <- scan$paths
  opts <- scan$csv
  text <- scan$text
  head <- if (is.null(text)) scan$head %||% csv_reread_head(scan)
  cols <- scan$columns %||% scan$file_names
  if (!identical(cols, schema$names)) {
    rlang::abort("Internal error: the scan's columns differ from its schema.", class = "cuplyr_error_internal")
  }
  types <- scan$file_types[match(cols, scan$file_names)]
  ptr <- tryCatch(
    if (is.null(text)) {
      gpu_csv_read(path, scan$file_names, cols, types, opts$header, head$skiprows,
                   csv_nrows(opts$n_max, scan$limit), opts$delim, opts$quote, opts$na,
                   opts$decimal_mark, head$crlf, head$open_end, csv_state$slice_rows, csv_state$small_file_bytes)
    } else {
      gpu_csv_convert(text, types, opts$na, opts$decimal_mark, opts$quote, csv_state$slice_rows)
    },
    error = function(e) csv_cpp_error(e, path)
  )
  # (a preview shows what is there: it does not warn)
  if (!isTRUE(scan$preview)) {
    csv_raise_read_issues(ptr, cols, path)
  }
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

# Test hook: what the last CSV scan read asked of the reader (paths, columns,
# rows_read), NULL before any read since the last `reset = TRUE`.
csv_last_read <- function(reset = FALSE) {
  out <- csv_state$last
  if (isTRUE(reset)) {
    csv_state$last <- NULL
    return(invisible(out))
  }
  out
}

# Test hooks, like parquet_write_slice_bytes(): with no argument they return the setting, with
# one they set it and return the old value invisibly.

# The rows a column is converted at a time (a conversion holds dozens of columns the length
# of what it converts, so this bounds its memory); a test sets a few to make slices join up.
csv_slice_rows <- function(rows) {
  if (missing(rows)) {
    return(csv_state$slice_rows)
  }
  if (!is.numeric(rows) || length(rows) != 1L || is.na(rows) || rows < 1 || rows != round(rows)) {
    abort_csv(NULL, "`rows` must be a single positive whole number.")
  }
  old <- csv_state$slice_rows
  csv_state$slice_rows <- as.double(rows)
  invisible(old)
}

# The size up to which a file is read into host memory and its bytes looked at, which can
# save the trimming and the quote pass on the GPU; 0 turns that off.
csv_small_file_bytes <- function(bytes) {
  if (missing(bytes)) {
    return(csv_state$small_file_bytes)
  }
  if (!is.numeric(bytes) || length(bytes) != 1L || is.na(bytes) || bytes < 0) {
    abort_csv(NULL, "`bytes` must be a single non-negative number.")
  }
  old <- csv_state$small_file_bytes
  csv_state$small_file_bytes <- as.double(bytes)
  invisible(old)
}

# -----------------------------------------------------------------------------
# read_csv_gpu()
# -----------------------------------------------------------------------------

#' Read a CSV file straight onto the GPU
#'
#' `read_csv_gpu()` parses a CSV file on the GPU with libcudf and, for most
#' well-formed files, gives the result readr's `read_csv()` gives: the same column
#' types, the same missing values, the same values (what differs, and how a file
#' that is not well-formed reads, is listed under "Differences from readr").
#' Like [tbl_gpu()] it respects the execution mode: a lazy table (the default)
#' holds a *scan* that reads the file when the plan runs, so a later `select()`
#' or `summarise()` reads only the columns it uses; an eager one reads it now.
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
#' @param skip Lines to skip before the header (or the first row). A quoted
#'   field with a line end in it is one line.
#' @param n_max Most data rows to read (not counting the header), `Inf` for all.
#'   With `col_names = FALSE`, `n_max = 0` gives a table with no columns and no
#'   rows, as in readr; with a header or given names it gives the named columns.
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
#' Doubles have the same bits as readr's, which for numbers written with 16 or
#' 17 digits are not always the nearest double: the parser is readr's, written
#' out on the GPU, except where libcudf's own gives the same bits (a text of at
#' most 18 digits and a decimal exponent of -28 to 28, nearly every number).
#'
#' The types are decided when `read_csv_gpu()` is called, by parsing the file
#' once (as text, the columns that `col_types` does not declare) to find the
#' rows readr samples. An eager read keeps the text of that parse and converts
#' it, so a file is parsed once. For a lazy table, the parse for the types is
#' the only one at the call, and only if `col_types` leaves a column to guess;
#' otherwise only the header is read then. The plan reads the file again every
#' time it runs, with the types that were decided, and the lazy table holds no
#' text meanwhile.
#'
#' ## Differences from readr
#' * One file only, not a vector of files or a URL. A compressed file (gzip,
#'   zip, bzip2, xz or zstd) is an error: decompress it first.
#' * `col_types` takes R type names, not `readr::cols()`; there is no `factor`,
#'   `time` (hms), `number` or `skip` type, and no `col_guess()` per column
#'   (leave a column out of `col_types` to guess it).
#' * A column that readr guesses as `number` (digits with grouping marks such as
#'   `1,000`) or as `time` (`10:00:00`, an `hms`) is `character` here. Compact
#'   ISO 8601 date-times without separators (`20200101T100000`) are `character`
#'   too; with `col_types = "POSIXct"` they are `NA`.
#' * A date-time offset is applied, as in readr; a fraction of a second is cut
#'   at microseconds, which is what a GPU `POSIXct` holds.
#' * An `integer64` text of more than 19 digits (past 64 bits) is `NA`; readr's
#'   parser wraps it around to some other number.
#' * A double whose written exponent is 2^31 (2,147,483,648) or more, zeros in
#'   front not counted (`3e4294967296`, `55e17591458947326880999`), is read like
#'   any other exponent past 307, as 307 (or -307): `3e4294967296` is `3e307`,
#'   `3e-4294967296` is `3e-307` and `55e17591458947326880999` is `Inf`. readr
#'   keeps the exponent in a 32-bit integer, which overflows there: what it
#'   reads then depends on how the exponent wraps around (`3` for
#'   `3e4294967296`).
#' * `trim_ws`, `escape_backslash`, `comment`, `skip_empty_rows` and `locale`
#'   have no argument: spaces and tabs around a field are always trimmed (a
#'   quoted field too), backslash escapes and comments are not read, blank
#'   lines are skipped, and `decimal_mark` is the one locale setting.
#'   `delim` and `quote` must be one byte.
#' * `read_csv_gpu()` has no `name_repair`: duplicate and empty names are made
#'   unique as readr does (`a...1`, `a...2`, `...3`, with its message).
#' * A field a row doesn't have (the row has too few) reads as an empty one, as
#'   in readr: `NA` with the default `na`, and `""` in a text column when `na`
#'   lacks `""`. As in readr too, the file's last line, when no line end follows
#'   it, is not a row if it has too few fields. A row with too many: readr puts
#'   the rest of the line, delimiters included, in the last column and warns;
#'   here the extra fields are dropped and nothing is said.
#' * A file with no row at all (empty, or only blank lines, or nothing after
#'   `skip`) is an error of class `cuplyr_error_csv_invalid`; readr gives a table
#'   with no rows and no columns.
#' * A line of only spaces or tabs is skipped, like a blank line, as in readr,
#'   whatever the delimiter (a line of only tabs in a tab-delimited file too),
#'   and a line with a delimiter in it, such as `  ,`, is a row of `NA`, as in
#'   readr. Which rows a read returns never depends on the columns it reads.
#'   What differs: a line that is only a quoted empty or blank text (`""`,
#'   `"  "`) is skipped in a file of several columns, and `"  "` in a file of
#'   one column (readr reads a row of `NA`). Whether a line ends in CR LF is
#'   taken from the header's line end, so in a file that mixes line ends an
#'   empty line or a line of spaces ending in CR LF under a header ending in LF
#'   is a row of `NA` (readr skips it), and a line `  ,` ending in LF under a
#'   header ending in CR LF is skipped.
#' * A quote opens a quoted field only as the first byte of a field, as in readr's
#'   data rows and libcudf (`5" pipe` is plain text). In the header, or a line
#'   `skip` skips, readr takes any quote as the start of a quoted field that runs
#'   to the next one (to the end of the file if none follows: a header with
#'   `len 5" pipe` in it makes the rest of the file the header); here a quote
#'   there is plain text as well. Spaces before a quoted field and after its
#'   closing quote are dropped and the quotes taken off, as readr does, but a
#'   delimiter or a line end inside a field that starts after a space ends the
#'   field or the record: put the quote first. A lone quote between spaces (a
#'   ditto mark, `socks, "`) is an empty field, so `NA`, as in readr.
#' * Quotes inside a value are kept, as in readr: `write.csv()` and
#'   `readr::write_csv()` write the value `"to be" or not "to be" ` as
#'   `"""to be"" or not ""to be"" "`, which reads as readr reads it,
#'   `"to be" or not "to be"` (the trailing space trimmed). Two cases
#'   differ. A value that begins and ends with a quote, has a space or tab
#'   before the first quote or after the last, and has no single quote between
#'   those two (doubled ones, or none) loses those two quotes, and a doubled
#'   quote between them is one: the value `"Yes" `, written `"""Yes"" "`, reads
#'   as `Yes` (readr's is `"Yes"`). libcudf hands it over as ` "Yes" `, which is
#'   how a quoted field with a space outside its quotes looks too. And a field
#'   with spaces outside its quotes and a single quote inside them, such as
#'   ` "x"y"` (not well-formed: a quote inside a quoted field is doubled), keeps
#'   all its quotes and reads as `"x"y"`; readr's is `xy`.
#' * A file whose last byte is a quote that opens a field (`2,"`, a file cut
#'   short) is an error of class `cuplyr_error_csv_invalid`; readr reads that
#'   field as `NA`.
#' * A lazy table does not use a reader filter: libcudf's CSV reader has none,
#'   so a `filter()` runs on the GPU after the read. Column pruning does reach
#'   the reader.
#' * The `print()` and `glimpse()` of a lazy table over a file of at most
#'   128 MB read its first rows, and do not know its row count (`??`); a
#'   larger file prints its columns only. `dim()` of a lazy table reads one
#'   column of the file (a text one if it has one), and the ones that tell a
#'   blank line from a row: the first two (three when lines end in CR LF), and
#'   with a space or tab delimiter the others, a batch at a time, while a line
#'   might still be blank; and the last column when the file doesn't end in a
#'   line end.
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
#' `cuplyr_error_csv`. Running out of GPU memory is `cuplyr_error_gpu_oom`;
#' a sticky CUDA error (restart R; see [gpu_gc()]) is `cuplyr_error_gpu_fatal`.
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
  check_csv_exists(path)
  opts <- list(header = isTRUE(col_names), skip = skip, n_max = n_max, delim = delim, quote = quote,
               na = na, decimal_mark = decimal_mark)

  wrap_gpu_call("read_csv", {
    scan <- csv_make_scan(path, columns, declared, col_names, opts, guess_max, eager = identical(mode, "eager"))
    # No header and no rows: readr's table has no columns either (0 x 0). It is the
    # value of this expression, not a return(): a non-local return would close the
    # step scope with nothing kept and release it.
    if (!isTRUE(col_names) && !is.character(col_names) && n_max == 0) {
      tbl_gpu(tibble::tibble(), lazy = identical(mode, "lazy"))
    } else {
      new_scan_tbl(scan, mode)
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
