# Parquet on the GPU
#
# read_parquet_gpu() decodes a parquet file with libcudf on the GPU, so the file's
# compressed bytes are what cross the PCIe bus (DECIMAL columns go through the
# host). A lazy read is a *scan*: an `ast_source` node whose `scan` field names the
# files, holds what the footer said at call time (the fingerprint) and is read by
# lower_scan() when the plan runs. io_parquet.cpp has the libcudf glue; every
# condition is raised here.

# The record of the last read and of the last write, for tests, and the write's
# slice budget.
parquet_state <- new.env(parent = emptyenv())
parquet_state$slice_bytes <- 256 * 2^20
parquet_state$walk <- TRUE
parquet_state$host_pages <- "rule"
parquet_state$dictionary_rows <- 1e6

# -----------------------------------------------------------------------------
# Errors
# -----------------------------------------------------------------------------

# A classed parquet error naming the file. `kind` is one of not_found, invalid,
# unsupported_type, schema_changed, file_emptied, schema_mismatch, write,
# compression, unknown_column, columns.
abort_parquet <- function(kind, msg, path = NULL, bullets = NULL) {
  rlang::abort(
    c(msg, bullets),
    class = c(paste0("cuplyr_error_parquet_", kind), "cuplyr_error_parquet"),
    path = path, call = NULL
  )
}

check_parquet_exists <- function(path) {
  if (!file.exists(path)) {
    abort_parquet("not_found", sprintf("Parquet file '%s' does not exist.", path), path)
  }
}

# "'a', 'b', 'c', ...": at most three of `paths`.
parquet_files_shown <- function(paths) {
  shown <- paste0("'", utils::head(paths, 3L), "'", collapse = ", ")
  paste0(shown, if (length(paths) > 3L) ", ...")
}

# "parquet file 'a.parquet'", or for several files, which libcudf reads as one
# without saying which of them it failed on, "one of the parquet files 'a', 'b'".
parquet_files_label <- function(paths) {
  if (length(paths) == 1L) {
    return(sprintf("parquet file '%s'", paths))
  }
  sprintf("one of the parquet files %s", parquet_files_shown(paths))
}

# Map an error out of libcudf to a classed one. A memory error keeps its class
# for wrap_gpu_call() (retry, then `cuplyr_error_gpu_oom`), with the file added
# to the message that wrap_gpu_call() quotes.
parquet_cpp_error <- function(e, path, kind = "invalid", what = "read", pushed = character()) {
  # (a table restored from disk: wrap_gpu_call() raises its own error, with the user's call)
  if (inherits(e, "cuplyr_error_parquet") || is_gpu_fatal_error(e) || is_table_gone(e)) {
    stop(e)
  }
  if (is_gpu_oom_error(e)) {
    e$message <- paste0(conditionMessage(e), " (", if (identical(what, "write")) "writing " else "reading ",
                        parquet_files_label(path), ")")
    stop(e)
  }
  # (files that passed our own comparison: libcudf also compares the footers'
  # schemas element by element and doesn't say which file differs)
  if (grepl("All sources must have the same schema", conditionMessage(e), fixed = TRUE)) {
    abort_parquet("schema_mismatch",
                  sprintf("Can't read the parquet files %s together.", parquet_files_shown(path)), path,
                  bullets = c(x = "Their footers describe the columns differently, as files from different writers can.",
                              i = "Read each file on its own and combine the results with `bind_rows()`."))
  }
  bullets <- c(x = conditionMessage(e))
  # the reader doesn't say whether the file or the filter it was given is at fault
  if (length(pushed) > 0L) {
    bullets <- c(bullets, i = paste0(
      "The read was given the filter ", paste(pushed, collapse = " & "),
      "; `options(cuplyr.parquet_pushdown = FALSE)` reads without it."
    ))
  }
  abort_parquet(kind, sprintf("Can't %s %s.", what, parquet_files_label(path)), path, bullets = bullets)
}

# -----------------------------------------------------------------------------
# The type map
# -----------------------------------------------------------------------------

# The schema type of a file column, by the libcudf type the reader returns.
# DICTIONARY32 is left out on purpose: the reader never returns one for the files
# we map, and if it ever did it has to be refused here rather than reach a verb, a
# vctrs path or a preview.
parquet_types <- c(
  BOOL8 = "BOOL8", INT32 = "INT32", INT64 = "INT64", FLOAT64 = "FLOAT64", STRING = "STRING",
  TIMESTAMP_DAYS = "TIMESTAMP_DAYS", TIMESTAMP_MICROSECONDS = "TIMESTAMP_MICROSECONDS",
  FLOAT32 = "FLOAT64", UINT32 = "FLOAT64",
  DECIMAL32 = "FLOAT64", DECIMAL64 = "FLOAT64", DECIMAL128 = "FLOAT64",
  INT8 = "INT32", INT16 = "INT32", UINT8 = "INT32", UINT16 = "INT32", UINT64 = "INT64",
  TIMESTAMP_SECONDS = "TIMESTAMP_MICROSECONDS", TIMESTAMP_MILLISECONDS = "TIMESTAMP_MICROSECONDS",
  TIMESTAMP_NANOSECONDS = "TIMESTAMP_MICROSECONDS"
)

# A type that is not in the table (LIST, STRUCT, DURATION_*) stays as it is: it is
# in the schema but reading it is an error.
parquet_type_map <- function(file_type) {
  if (parquet_type_supported(file_type)) parquet_types[[file_type]] else file_type
}

parquet_type_supported <- function(file_type) {
  file_type %in% names(parquet_types)
}

# Can a read of `scan` round a value, and so warn (parquet_raise_read_issues())?
# DECIMAL columns become doubles and nanosecond timestamps microseconds, the only
# roundings normalise() (io_parquet.cpp) does. Whether a value is rounded is known
# only after the read, so this goes by the footer types of the columns read.
parquet_scan_may_round <- function(scan) {
  cols <- scan$columns %||% scan$file_names
  any(scan$file_types[match(cols, scan$file_names)] %in%
        c("DECIMAL32", "DECIMAL64", "DECIMAL128", "TIMESTAMP_NANOSECONDS"))
}

# Can a read of `scan`, of either format, signal (a warning)? A CSV read warns
# for a value that isn't of its column's type, so any column that isn't text can.
scan_read_may_signal <- function(scan) {
  if (identical(scan$format, "csv")) {
    cols <- scan$columns %||% scan$file_names
    return(any(scan$file_types[match(cols, scan$file_names)] != "STRING"))
  }
  parquet_scan_may_round(scan)
}

# -----------------------------------------------------------------------------
# The footer
# -----------------------------------------------------------------------------

# Footer facts and the reader's column types: list(infos, which, nrow, row_groups).
# `infos` has one entry per distinct answer, in the order of the files that first
# gave it, so files that agree are looked at once; `which` is each file's entry. A
# missing file, a directory and anything libcudf cannot open are classed errors
# naming the first such file. With `keep` there may be `walked` too, for gpu_parquet_read_pages().
parquet_probe <- function(paths, keep = FALSE) {
  if (!parquet_state$walk) {
    return(parquet_probe_all_slow(paths))
  }
  out <- gpu_parquet_open(paths, keep)
  # (looked up at once: with files that all differ, a search per entry is quadratic)
  first <- paths[match(seq_along(out$infos), out$which)]
  for (u in seq_along(out$infos)) {
    parquet_check_names(out$infos[[u]], first[[u]])
  }
  if (out$fail == 0L) {
    return(out)
  }
  # (this raises, unless the file came back in the meantime)
  parquet_probe_all_slow(paths)
}

parquet_probe_all_slow <- function(paths) {
  infos <- lapply(paths, parquet_probe_slow)
  list(infos = infos, which = seq_along(paths), nrow = vapply(infos, function(i) i$nrow, numeric(1)),
       row_groups = vapply(infos, function(i) i$row_groups, integer(1)))
}

# Test hook: does cuplyr walk the footers itself (the default)? FALSE opens every file
# with libcudf alone, as before. With an argument, sets it and returns the old value.
parquet_footer_walk <- function(on) {
  old <- parquet_state$walk
  if (missing(on)) {
    return(old)
  }
  parquet_state$walk <- isTRUE(on)
  invisible(old)
}

# Test hook: what the reader has done since the last reset, a named numeric vector
# (walk, libcudf_footer, probe_read, int_min_reduce, page_index_only, rule_header,
# read_ahead, pages_stopped, rows_header: see ParquetCounts in parquet_footer.hpp). `reset = TRUE`
# returns the counts so far and sets them to 0.
parquet_footer_counts <- function(reset = FALSE) {
  gpu_parquet_counts(isTRUE(reset))
}

# Test hook: which column chunks of a read are decompressed on the host
# (`cuplyr.parquet_host_threads` above 0). "rule" (the default): those estimated to be
# faster there; "all": every chunk with a codec the host has; "rewrite": those, and every
# chunk of a flat text column that can be is rewritten. With an argument, sets it and
# returns the old value.
parquet_host_pages <- function(mode) {
  old <- parquet_state$host_pages
  if (missing(mode)) {
    return(old)
  }
  parquet_state$host_pages <- match.arg(mode, c("rule", "all", "rewrite"))
  invisible(old)
}

# Test hook: from how many rows on, over all files of a read, factors can come as the
# file's dictionaries: with fewer rows a read of many factors or many files is slower that
# way. With an argument, sets it and returns the old value.
parquet_dictionary_rows <- function(n) {
  old <- parquet_state$dictionary_rows
  if (missing(n)) {
    return(old)
  }
  if (!is.numeric(n) || length(n) != 1L || is.na(n) || n < 0) {
    rlang::abort("`n` must be a single number, 0 or more.", class = "cuplyr_error_parquet")
  }
  parquet_state$dictionary_rows <- as.double(n)
  invisible(old)
}

parquet_check_names <- function(info, p) {
  if (anyDuplicated(info$names) > 0L || anyNA(info$names)) {
    abort_parquet("invalid", sprintf("Parquet file '%s' has duplicated or missing column names.", p), p)
  }
}

# One file by libcudf alone, with every error it can give.
parquet_probe_slow <- function(p) {
  check_parquet_exists(p)
  if (dir.exists(p)) {
    abort_parquet("invalid", sprintf("'%s' is a directory, not a parquet file.", p), p,
                  bullets = c(i = "Partitioned directories are not supported; pass the files."))
  }
  info <- tryCatch(gpu_parquet_probe(p)[[1L]],
                   error = function(e) parquet_cpp_error(e, p, "invalid", "read"))
  parquet_check_names(info, p)
  info
}

# Rows of the files from their footers alone (no column is decoded). The same
# classed errors as a probe.
parquet_nrow <- function(paths) {
  for (p in paths) check_parquet_exists(p)
  tryCatch(gpu_parquet_nrow(paths),
           error = function(e) parquet_cpp_error(e, paths, "invalid", "read"))
}

# What a file's footer says that the reader does not: the factor levels, ordered
# flag and time zones, as a list(levels, tz) keyed by column name. Nothing here is
# trusted: a value that does not parse means "no information" for that column, and
# nothing in a footer is ever unserialized.
#  - files cuplyr wrote: `cuplyr.levels.<col>` (netstrings), `cuplyr.ordered.<col>`,
#    `cuplyr.tz.<col>` ("z:<zone>", or "na" for an absent tzone)
#  - files arrow wrote: the Timestamp zones of `ARROW:schema`
#  - otherwise UTC
parquet_footer_meta <- function(info) {
  kv <- info$kv
  keys <- as.character(names(kv))
  stamps <- startsWith(info$types, "TIMESTAMP_") & info$types != "TIMESTAMP_DAYS"
  # (each kind of key is looked up for all columns at once: a footer can have many of both)
  get <- function(prefix, nms) kv[match(paste0(prefix, nms, recycle0 = TRUE), keys)]

  levels <- list()
  if (any(startsWith(keys, "cuplyr.levels."))) {
    nms <- info$names[info$types == "STRING"]
    raw <- get("cuplyr.levels.", nms)
    nms <- nms[!is.na(raw)]
    decoded <- lapply(raw[!is.na(raw)], parquet_decode_netstrings)
    ok <- !vapply(decoded, function(lv) is.null(lv) || anyDuplicated(lv) > 0L, logical(1))
    if (any(ok)) {  # (none: the same `list()` as a file without such keys has)
      levels <- stats::setNames(decoded[ok], nms[ok])
      for (j in which(get("cuplyr.ordered.", nms[ok]) %in% "true")) attr(levels[[j]], "ordered") <- TRUE
    }
  }

  tz <- list()
  if (any(stamps)) {
    nms <- info$names[stamps]
    zones <- rep("UTC", length(nms))
    arrow <- match("ARROW:schema", keys)
    if (!is.na(arrow)) {
      arrow <- parquet_arrow_tz(kv[[arrow]])
      hit <- match(nms, arrow$names)
      zones[!is.na(hit)] <- arrow$tz[hit[!is.na(hit)]]
    }
    stored <- unname(get("cuplyr.tz.", nms))
    zoned <- !is.na(stored) & startsWith(stored, "z:")
    zones[zoned] <- substring(stored[zoned], 3L)
    zones[stored %in% "na"] <- NA_character_
    tz <- stats::setNames(as.list(zones), nms)
  }
  list(levels = levels, tz = tz)
}

# The R-facing schema of the columns `cols` of a file with `info`'s footer.
parquet_schema_for <- function(cols, info, meta) {
  idx <- match(cols, info$names)
  ftypes <- info$types[idx]
  types <- unname(parquet_types[ftypes])
  types[is.na(types)] <- ftypes[is.na(types)]  # (as parquet_type_map(): the type stays as it is)
  lvls <- vector("list", length(cols))
  zones <- rep("UTC", length(cols))
  # (a blank name finds nothing, as with `[[`: such a column has no factor levels or zone)
  find <- function(x) replace(match(cols, names(x)), cols == "", NA_integer_)
  hit <- find(meta$levels)
  coded <- which(ftypes == "STRING" & !is.na(hit))
  types[coded] <- "DICTIONARY32"
  lvls[coded] <- meta$levels[hit[coded]]
  hit <- find(meta$tz)
  zoned <- which(types == "TIMESTAMP_MICROSECONDS" & !is.na(hit))
  zones[zoned] <- vapply(meta$tz[hit[zoned]], identity, character(1))
  list(
    names = cols,
    types = types,
    factor_levels = if (length(meta$levels) > 0L) levels_from_positions(cols, lvls),
    tz = tz_from_positions(cols, types, zones)
  )
}

# What a file is compared with to see whether it changed since the scan saw it.
parquet_fingerprint <- function(info, meta) {
  list(names = info$names, types = info$types, meta = meta)
}

# What differs between two fingerprints, or NULL.
parquet_diff <- function(want, got) {
  if (!identical(want$names, got$names)) {
    gone <- setdiff(want$names, got$names)
    new <- setdiff(got$names, want$names)
    return(c(
      if (length(gone) > 0L) paste0("column", if (length(gone) > 1L) "s", " ",
                                    paste0("`", gone, "`", collapse = ", "), " gone"),
      if (length(new) > 0L) paste0("new column", if (length(new) > 1L) "s", " ",
                                   paste0("`", new, "`", collapse = ", ")),
      if (length(gone) == 0L && length(new) == 0L) "the columns are in a different order"
    ))
  }
  if (!identical(want$types, got$types)) {
    d <- which(want$types != got$types)[[1L]]
    return(sprintf("column `%s` was %s, now %s", want$names[[d]], want$types[[d]], got$types[[d]]))
  }
  if (!identical(want$meta, got$meta)) {
    return("the factor levels or time zones stored in the footer changed")
  }
  NULL
}

# -----------------------------------------------------------------------------
# read_parquet_gpu()
# -----------------------------------------------------------------------------

#' Read a parquet file straight onto the GPU
#'
#' `read_parquet_gpu()` decodes a parquet file on the GPU with libcudf, so the
#' file's compressed bytes are what cross the PCIe bus (DECIMAL columns are
#' converted through the host, see Types). Like [tbl_gpu()] it respects the
#' execution mode: a lazy table (the default) holds a *scan* that reads the file
#' when the plan runs, an eager one reads it now. The column names and types
#' come from the file footer at call time without reading any data.
#' `write_parquet_gpu()` writes a GPU table with libcudf's writer.
#'
#' @param path For `read_parquet_gpu()`, one path or a vector of paths, read in
#'   order. The files must have the same column names, in the same order, with
#'   the same types. libcudf also requires their footers to describe the columns
#'   identically, including parquet's type annotations, so files from different
#'   writers can be refused even when the columns agree (DuckDB annotates INT32
#'   columns and arrow does not): that is a `cuplyr_error_parquet_schema_mismatch`
#'   when the read runs. For `write_parquet_gpu()`, one path (an existing file is
#'   overwritten).
#' @param columns Optional character vector (not empty): read only these columns,
#'   in this order. A column that is not read is never decoded, so a file with a
#'   column cuplyr cannot hold is readable as long as that column is left out.
#' @param lazy `TRUE`, `FALSE`, or `NULL` for the session default, as in
#'   [tbl_gpu()].
#' @param .data A `tbl_gpu`. A lazy plan is run first (it stays lazy: the
#'   table you passed is not changed), groups are not written.
#' @param compression `"snappy"` (the default), `"zstd"`, `"lz4"` or `"none"`.
#' @param row_group_size Rows per row group, a whole number up to
#'   `.Machine$integer.max`, or `NULL` for libcudf's default (one million).
#'
#' @return `read_parquet_gpu()`: a `tbl_gpu`. `write_parquet_gpu()`: `.data`,
#'   invisibly.
#'
#' @details
#' ## Types
#' BOOLEAN, INT32, DOUBLE, STRING, DATE and microsecond timestamps read as
#' themselves. INT64 reads as `integer64` (exact, no downcast; with the bit64
#' package). FLOAT reads as double, INT8/INT16/UINT8/UINT16 as integer, UINT32
#' as double, UINT64 as `integer64` (an error naming the column if a value is
#' past `INT64_MAX`), DECIMAL as double (the nearest one, with a
#' `cuplyr_warning_collect_precision` warning if more than 15 digits are needed;
#' the conversion runs on the host, so a DECIMAL column makes a round trip over
#' the PCIe bus), second, millisecond and nanosecond timestamps as `POSIXct`
#' (nanoseconds finer than a microsecond are rounded, with that warning). LIST,
#' STRUCT and TIME columns are an error of class
#' `cuplyr_error_parquet_unsupported_type` naming the column and the file when
#' a plan reads the column. `columns =` always keeps it out of the read. A later
#' `select()` usually does too, but a verb that has to run the plan before the
#' `select()` (an integer `sum()` in `mutate()`, for example) reads every column,
#' so use `columns =` if you get this error.
#'
#' An INT32 or INT64 value equal to `-2147483648` or `-9223372036854775808` is
#' read as missing: R's `NA_integer_` and bit64's `NA` are those values, so R
#' (and arrow's `read_parquet()`) cannot hold them as numbers, and a filter or a
#' sum on the GPU has to agree with `collect()`.
#'
#' ## Factors
#' A factor written by `write_parquet_gpu()` comes back as the same factor
#' (levels, unused levels and `ordered`), because the levels are kept in the file
#' footer. A factor with `NA` as a level (`addNA()`) is the exception: a file
#' cannot tell that level from a missing value, so `write_parquet_gpu()` warns
#' (class `cuplyr_warning_parquet_factor_na_level`, naming the column) and the
#' column reads back as strings, with the missing value as `NA`.
#' **A factor written by `arrow::write_parquet()` reads as a string
#' column**: arrow does not write the levels into the footer the way cuplyr
#' does. If you need the factor, convert it afterwards, e.g.
#' `mutate(f = factor(f, levels = ...))` on the collected data.
#'
#' With libcudf 26.10, factors in files that `write_parquet_gpu()` wrote are
#' read without making a string for every row, which takes less GPU memory and
#' mostly less time. This needs 1,000,000 rows or more over all files and no
#' character column among those that are read: choose the columns with
#' `columns =` or `select()`. Reads that a `filter()` narrows in the reader,
#' and factors that are all `NA` in some row group or have so many or such long
#' levels that the file does not store them once, are read by way of strings.
#'
#' ## Time zones
#' A `POSIXct` column written by `write_parquet_gpu()` or by arrow keeps its
#' time zone. A timestamp with no zone information in the file (no
#' `ARROW:schema` entry, e.g. written by another tool) is read as UTC instants
#' with `tzone = "UTC"`. A timestamp arrow wrote without a zone
#' (`isAdjustedToUTC = false`) is read as UTC instants and has no `tzone`
#' attribute, as in arrow.
#'
#' ## If the file changes
#' A lazy table remembers the columns and types the file had when
#' `read_parquet_gpu()` was called. The plan reads the file again every time it
#' runs. If the columns or their types differ then, the read stops with an
#' error of class `cuplyr_error_parquet_schema_changed` naming the file and the
#' difference. If only the data changed (same columns, other rows), the new data
#' is read: a lazy scan sees the file as it is when the plan runs, not as it was
#' when the table was made. The row count `nrow()` of a bare scan comes from the
#' footer at the time you ask. Collecting one lazy table twice reads the file
#' twice; a table used twice in one plan (joined with itself) is read once.
#'
#' A window `min()` or `max()` in `mutate()` or `filter()` over a lazy table can
#' also look at the files at the verb, before `collect()`: it may read the footers (the row count of a plan that
#' keeps its rows, one footer per file, so a missing file is an error at the
#' verb), or run a small query over the plan to learn whether a result or a
#' `.drop = FALSE` group is empty, which decides whether an integer result is a
#' double. The query reads only the columns the pending steps need to give
#' their rows, and an error in one of those steps (a missing file included) is
#' an error at the verb. The plan is not run early, and its warnings come when
#' it runs. (An integer or logical `min()`/`max()` in `summarise()` runs the
#' plan at the verb, as for any lazy table.) If a file changes after that, the types such a plan promised can be
#' stale: a file emptied after the verb stops the run with
#' `cuplyr_error_parquet_file_emptied` when the type came from the footer, and
#' gives the type the plan said (not dplyr's) when it came from the query, whose
#' warning also names the empty groups it found. Make the table again after
#' changing a file.
#'
#' ## Errors
#' All errors have class `cuplyr_error_parquet` and a more specific one, and
#' name the file: `cuplyr_error_parquet_not_found`, `_invalid` (not a parquet
#' file, corrupt footer), `_unsupported_type`, `_schema_changed`,
#' `_schema_mismatch` (files that differ), `_unknown_column` and `_columns`
#' (`columns =` names no column or is empty), `_file_emptied` (a file emptied
#' after a `min()`/`max()` typed a plan from its footer), `_write` and
#' `_compression`.
#' A file with a page index whose pages don't fit their column chunk (its footer
#' is intact) opens without an error and fails at the read with
#' `cuplyr_error_parquet_invalid`, not when a lazy table is made. Only the
#' columns that are read are held to this, and a read of a few rows (see Rows by
#' position) may not look at the index at all: then it gives the rows, which are
#' the right ones. With libcudf 26.02, sizes of text in a page index that are
#' wrong but add up to the total in the footer aren't noticed, and can give wrong
#' strings or make the GPU unusable until you restart R.
#' Several files are read by one libcudf call that doesn't say which file a
#' problem is in, so those messages say "one of the parquet files". Running out
#' of GPU memory is `cuplyr_error_gpu_oom`, with the file in the message; a sticky
#' CUDA error (restart R; see [gpu_gc()]) is `cuplyr_error_gpu_fatal`.
#'
#' ## Writing
#' `write_parquet_gpu()` writes to a temporary file beside `path` and renames it
#' into place, so a failed write leaves an existing file as it was. It needs
#' write permission on the directory, not only on an existing file.
#'
#' The table is written in slices of whole row groups, so the GPU memory a
#' write needs beyond the table itself is a multiple of one slice (a few hundred
#' megabytes of table data), not of the whole table: about twice the slice with
#' snappy and, at the default slice size, four to five times with zstd, whose
#' workspace grows with the slice but is at least about 170 MB per write call.
#' One row group is the smallest slice:
#' a table with no more rows than one row group (`row_group_size`, 1e6 rows by
#' default) is written in one slice, and a very large `row_group_size` saves
#' nothing. Factor columns are decoded to strings for the whole table before the
#' write, so their strings take GPU memory on top of the table, not per slice.
#' The row groups, row counts, statistics, schema and key-value metadata are
#' those of a single write; the page boundaries of a string column can differ,
#' so the file's bytes can too.
#'
#' ## Pushdown
#' When a lazy plan over a scan runs through the optimizer (`compute()`,
#' `collect()`), the scan reads only the columns the plan uses, and the
#' conditions of a `filter()` directly on the scan that libcudf can decide
#' exactly are given to the reader, which skips row groups from the file's
#' statistics and drops the other rows while decoding. `explain()` shows the
#' columns and the filter of the scan. A condition is pushed only when it is a
#' comparison of a column with a literal that converts to the column's file
#' type without change (`==`, `!=`, `<`, `<=`, `>`, `>=`) on an integer,
#' `integer64`, `Date` or `POSIXct` column, or `!is.na()` of an `integer` or `integer64` column;
#' the `&`s of a condition are split. Comparisons on double and string columns
#' are not pushed: libcudf can skip a row group wrongly from a
#' double column's `NaN` statistics, and a string column's deprecated min/max
#' statistics (signed byte order) are not proved safe, and either would lose rows.
#' They are applied after the read, so a filter on doubles or
#' strings gives the same rows but skips no row groups. A factor written by
#' `arrow::write_parquet()` reads as a string (see above), so it is not pushed
#' either.
#' Everything else (`|`, `!`, `is.na()`, `%in%`, arithmetic, functions, a double
#' literal against an `integer64` column, a column that was converted on
#' reading such as a factor, a filter on a grouped table, with `.by`, or on a
#' rowwise table, a filter that comes after a `mutate()` that changes its column,
#' or after a `slice()`, `distinct()` or `summarise()`) is applied after the read,
#' as without pushdown. A condition given to the reader is not checked again
#' after the read, unless a remaining condition holds a missing value (`NA`),
#' reads no column or is not logical on its own: then the whole filter is
#' applied after the read too.
#' The answer is the same either way.
#' `options(cuplyr.parquet_pushdown = FALSE)` turns both pushdowns off, and the reading of
#' single rows (below) too.
#' A scan that one plan uses more than once (a table joined with itself) is
#' read once for all its uses, so a `filter()` that only one use applies is
#' applied after the read; when every use filters with conditions the reader
#' can apply and no column read is a DECIMAL or nanosecond timestamp, each use
#' reads the file with its own filter instead.
#'
#' Before a filter is pushed, the statistics in each file's footer are checked.
#' A column whose statistics are malformed (a minimum or maximum of the wrong
#' width for its type, a minimum above its maximum, or a null count that is
#' negative, larger than the row group's number of values, or says "all
#' missing" for a row group that has a minimum or maximum; invalid files that
#' no common writer produces) is not used to skip row groups: a filter on it is
#' applied after the read and returns the rows the file holds, while the other
#' columns of the same file are still pushed. A column whose type annotation
#' doesn't fit the way its values are stored (a 32-bit integer or a date stored
#' in 64 bits, for example) is treated the same way, and so is a column that
#' has bad statistics in only one of several files. A file whose footer can't
#' be read at all, gives a field twice, or whose column chunks don't match its
#' schema, has no column pushed. If a file's statistics turn bad between
#' `read_parquet_gpu(lazy = TRUE)` and the read for a column whose condition was
#' pushed, the read stops with an error of class
#' `cuplyr_error_parquet_schema_changed`, like any other change of the file.
#' Statistics that are consistent but false (bounds that aren't the real ones,
#' or "all missing" with no bounds for a row group that holds values) can't be
#' detected from the footer. One effect: an integer column that holds
#' `-2147483648` while its statistics wrongly give a larger minimum keeps that
#' number instead of reading it as `NA`.
#'
#' ## Rows by position
#' `head()`, `tail()`, `slice_head()`, `slice_tail()`, `slice()` and
#' `collect(n = )` read only the
#' part of the files that holds their rows: single pages, which the CPU threads
#' decode (see Decompression), or whole row groups, whichever is estimated to be
#' faster. That goes for a number of rows or positive positions, on a scan or on
#' `select()`, `rename()` and `mutate()` steps after it that look at one row at a
#' time. The whole file is read after any other step, for `prop =` or negative
#' positions in `slice()`, when `slice()` names many rows all over the file, for a
#' `mutate()` that runs on the CPU or can warn (`i + 1L` with an integer `i`,
#' `as.integer(x)`, `as.POSIXct()` on a date), and for a column whose read can warn
#' (a DECIMAL, a nanosecond timestamp or an unsigned 64-bit integer). The rows are
#' the same either way. `explain()` shows which rows a scan is asked for.
#'
#' What isn't read isn't checked. A damaged page is an error when one of its rows is
#' needed. Otherwise it may go unnoticed, or be an error all the same when the read
#' takes the whole row group it is in. A file of several that doesn't fit the others
#' in a detail that only a read finds may go unnoticed too.
#' `options(cuplyr.parquet_pushdown = FALSE)` always reads the whole file.
#'
#' ## Decompression
#' A GPU decompresses many small pages fast and a large one slowly, and files
#' written by DuckDB or arrow often have large ones. So up to four CPU threads
#' decompress the snappy, gzip and zstd column chunks for which that is
#' estimated to be faster, and the GPU the others. A GPU is also slow at a page of
#' very many strings and at a large dictionary, so the threads rewrite the column
#' chunks of text that have one, uncompressed ones too, into small pages that it
#' reads fast. The row groups that a `filter()` leaves out by their statistics
#' don't count in that estimate. The values are the same. Most files whose pages
#' suit the GPU take as long as without the threads, and files of about 1,000
#' rows up to 0.1 ms longer.
#' `options(cuplyr.parquet_host_threads = )` sets the number of threads, and 0
#' leaves the work to the GPU. The threads keep 2.5 MB of memory each between
#' reads, and 10 MB more when gzip or zstd files are read.
#'
#' libcudf decompresses only the first member of a gzip page made of several, and
#' only the first frame of such a zstd page. Column chunks with such pages are
#' always decompressed on the CPU, whatever the option says. If one of these
#' pages doesn't give the size its header names, or a gzip member has the wrong
#' checksum, the read fails with `cuplyr_error_parquet_invalid`. Looking for such
#' pages costs a little: one column of 200 small zstd files reads in 9 ms instead
#' of 8.
#'
#' libcudf 26.06 to 26.12 refuse a page of the encoding BYTE_STREAM_SPLIT in which
#' every value is missing, as DuckDB writes for doubles and floats with
#' `PARQUET_VERSION V2`. All files of the read are then read again, and column chunks
#' with such pages go through the CPU, whatever the option says, when they are
#' uncompressed or snappy, gzip or zstd. With another codec (LZ4, for one) the read
#' fails with `cuplyr_error_parquet_invalid`, which names the column. Inside list and
#' struct columns such pages still fail the read.
#'
#' ## Previews
#' `print()` and `glimpse()` of a table that is a bare scan (or only `select()`s
#' and `rename()`s of one) read just the first rows of the file, which libcudf
#' decodes as whole row groups: when the row group that holds them has more than
#' 65,536 rows or 128 MB of column data, nothing is read and the schema is printed
#' instead (write files with smaller row groups, `row_group_size =`, to get a
#' preview). Any other plan over a file prints its schema and is not run.
#'
#' ## File access
#' libcudf's file layer (kvikio) is put in its compatibility mode, reading
#' through the page cache, unless the environment variable `KVIKIO_COMPAT_MODE`
#' is set before the first parquet file operation. Set it to `AUTO` or `OFF` to
#' let kvikio use GPUDirect Storage where it is installed; that loads
#' `libcufile`, which writes a `cufile.log` into the working directory.
#'
#' When it loads, cuplyr sets the environment variable
#' `LIBCUDF_USE_DEBUG_STREAM_POOL`, a libcudf debug switch that makes libcudf use
#' its default CUDA stream instead of forking new ones. After parquet reads or writes,
#' forked streams slowed later `arrange()`, `filter()` and `summarise()` calls in
#' the session by a few percent; with the switch on, reads and writes of the
#' files measured, up to 1e8 rows, were no slower. A
#' value you set before loading is left alone, but libcudf only tests whether
#' the variable exists, so any value, `0` included, turns the switch on. To turn
#' it off, call `Sys.unsetenv("LIBCUDF_USE_DEBUG_STREAM_POOL")` after loading
#' cuplyr and before the first `read_parquet_gpu()` or `write_parquet_gpu()`
#' call in the session. A lazy `read_parquet_gpu()` counts too: it may run
#' libcudf's reader when it is called (it does for a file whose footer cuplyr
#' doesn't read itself). libcudf creates its stream pool once, so
#' unsetting the variable later has no effect.
#'
#' @seealso [tbl_gpu()], [collect.tbl_gpu()]
#' @export
#' @examplesIf has_gpu()
#' library(dplyr)
#' path <- tempfile(fileext = ".parquet")
#' write_parquet_gpu(tbl_gpu(mtcars), path)
#' read_parquet_gpu(path) |>
#'   filter(mpg > 25) |>
#'   collect()
#' unlink(path)
read_parquet_gpu <- function(path, columns = NULL, lazy = NULL) {
  if (!is.character(path) || length(path) == 0L || anyNA(path)) {
    rlang::abort("`path` must be a character vector of file paths.", class = "cuplyr_error_parquet")
  }
  if (!is.null(columns) && (!is.character(columns) || anyNA(columns) || anyDuplicated(columns))) {
    rlang::abort("`columns` must be a character vector of unique column names.",
                 class = "cuplyr_error_parquet")
  }
  if (!is.null(columns) && length(columns) == 0L) {
    # (a table without columns has no row count to carry)
    abort_parquet("columns", sprintf("`columns` is empty: nothing to read from parquet file '%s'.", path[[1L]]),
                  path[[1L]], bullets = c(i = "Leave `columns` out to read every column."))
  }
  mode <- resolve_exec_mode(lazy)
  paths <- normalizePath(path.expand(path), mustWork = FALSE)

  wrap_gpu_call("read_parquet", {
    new_scan_tbl(parquet_make_scan(paths, columns), mode)
  })
}

# The table of a new scan record (with its `schema`): a plan that reads it when
# `mode` is "lazy", else the data, read now.
new_scan_tbl <- function(scan, mode) {
  schema <- scan$schema
  scan$schema <- NULL
  if (identical(mode, "lazy")) {
    new_tbl_gpu(ptr = NULL, schema = schema, lazy_ops = ast_source(schema, scan = scan),
                exec_mode = "lazy")
  } else {
    # (probed a moment ago; the read checks the names and types it gets once more)
    new_tbl_gpu(ptr = lower_scan(scan, schema, probe = FALSE), schema = schema, exec_mode = "eager")
  }
}

# The scan record of `paths`: the footers probed, the files compared with each
# other, the requested columns checked. Returns it with its R-facing `schema`.
parquet_make_scan <- function(paths, columns) {
  probe <- parquet_probe(paths)
  infos <- probe$infos
  metas <- lapply(infos, parquet_footer_meta)
  first <- parquet_fingerprint(infos[[1L]], metas[[1L]])
  for (u in seq_along(infos)[-1L]) {
    d <- parquet_diff(first, parquet_fingerprint(infos[[u]], metas[[u]]))
    if (!is.null(d)) {
      k <- match(u, probe$which)
      abort_parquet("schema_mismatch",
                    sprintf("Parquet file '%s' does not have the columns of '%s'.", paths[[k]], paths[[1L]]),
                    paths[[k]], bullets = c(x = d))
    }
  }
  if (!is.null(columns)) {
    miss <- setdiff(columns, infos[[1L]]$names)
    if (length(miss) > 0L) {
      abort_parquet("unknown_column",
                    sprintf("Parquet file '%s' has no column%s %s.", paths[[1L]],
                            if (length(miss) > 1L) "s" else "", paste0("`", miss, "`", collapse = ", ")),
                    paths[[1L]])
    }
  }
  cols <- columns %||% infos[[1L]]$names
  schema <- parquet_schema_for(cols, infos[[1L]], metas[[1L]])
  list(
    format = "parquet",
    paths = paths,
    file_names = first$names,
    file_types = first$types,
    nrow = sum(probe$nrow),
    row_groups = sum(probe$row_groups),
    columns = columns,
    predicates = list(),
    # columns whose footer statistics some file has malformed (scan_atom() never
    # pushes a conjunct on one; lower_scan() holds the files to it)
    stats_bad = unique(unlist(lapply(infos, function(i) i$stats_bad), use.names = FALSE)) %||% character(),
    meta = first$meta,
    schema = schema
  )
}

# Hold the files of a scan to what they were when it was opened: an error when one changed.
# Returns list(nrow, row_groups, stats_bad): the rows of each file, the row groups of all, and
# the columns whose statistics are untrusted in the footers as they are now (the INT_MIN check
# of the read goes by these, not by the open's); and `walked`, when rows are asked for by position.
scan_check_files <- function(scan) {
  paths <- scan$paths
  probe <- parquet_probe(paths, keep = !is.null(scan$rows))
  infos <- probe$infos
  want <- list(names = scan$file_names, types = scan$file_types, meta = scan$meta)
  pushed_cols <- unique(vapply(unlist(lapply(scan$predicates, `[[`, "atoms"), recursive = FALSE, use.names = FALSE),
                               function(a) a$col, character(1)))
  for (u in seq_along(infos)) {
    change <- parquet_diff(want, parquet_fingerprint(infos[[u]], parquet_footer_meta(infos[[u]])))
    # a column whose conjunct went to the reader must still have statistics the
    # reader can use; the plan can't be rebuilt from here, so this is a change
    # of the file like any other
    bad_now <- intersect(pushed_cols, infos[[u]]$stats_bad)
    if (is.null(change) && length(bad_now) > 0L) {
      change <- sprintf("The statistics of column%s %s are malformed now.",
                        if (length(bad_now) > 1L) "s" else "", paste0("`", bad_now, "`", collapse = ", "))
    }
    if (!is.null(change)) {
      p <- paths[[match(u, probe$which)]]
      abort_parquet("schema_changed",
                    sprintf("Parquet file '%s' changed after it was opened.", p),
                    p, bullets = c(x = change, i = "Call `read_parquet_gpu()` again."))
    }
  }

  # A min()/max() type was decided from this file's non-zero footer count
  # (minmax_mark_scan()): dplyr gives a double for a zero-row input, so the plan's
  # type no longer holds if the rows are gone.
  nrow <- sum(probe$nrow)
  if (isTRUE(scan$typed_nonzero) && nrow == 0) {
    abort_parquet("file_emptied",
                  sprintf("Parquet file%s %s changed after it was opened: it has no rows now.",
                          if (length(paths) > 1L) "s" else "", parquet_files_shown(paths)),
                  paths[[1L]],
                  bullets = c(x = "A min() or max() in this plan was typed from the rows the file had; dplyr types it differently for none.",
                              i = "Call `read_parquet_gpu()` again."))
  }
  list(nrow = probe$nrow, row_groups = sum(probe$row_groups), walked = probe$walked,
       stats_bad = unique(unlist(lapply(infos, function(i) i$stats_bad), use.names = FALSE)) %||% character())
}

# Read a scan: probe the footers again, compare them with the scan's fingerprint,
# read, normalise, report. `schema` is the R-facing schema of the columns the read
# returns. `scan$limit` (a preview) reads only that many rows, `scan$rows` those that a step
# above takes by position, and is told what came (lower_scan_rows()). Returns the pointer
# to the GPU table. `probe = FALSE`: the scan was made from these footers just now.
lower_scan <- function(scan, schema, probe = TRUE) {
  if (identical(scan$format, "csv")) {
    return(csv_lower_scan(scan, schema))
  }
  paths <- scan$paths
  # (a scan made a moment ago has its open's verdict still; else the fresh one from the check)
  stats_bad <- scan$stats_bad %||% character()
  if (probe) {
    check <- scan_check_files(scan)
    stats_bad <- check$stats_bad
  }

  cols <- scan$columns %||% scan$file_names
  if (!identical(cols, schema$names)) {
    rlang::abort("Internal error: the scan's columns differ from its schema.",
                 class = "cuplyr_error_internal")
  }
  ftypes <- scan$file_types[match(cols, scan$file_names)]
  # (a preview reads what the file holds and shows a placeholder for a type R
  # can't hold, as it does for any GPU column of such a type; no verb sees it)
  bad <- which(!parquet_type_supported(ftypes))
  if (length(bad) > 0L && !isTRUE(scan$preview)) {
    j <- bad[[1L]]
    abort_parquet("unsupported_type",
                  sprintf("Can't read column `%s` of %s: its type (%s) has no R equivalent.",
                          cols[[j]], parquet_files_label(paths), ftypes[[j]]),
                  paths[[1L]], bullets = c(i = "Leave it out with `columns =` or `select()`."))
  }

  lvls <- levels_by_position(schema)
  limit <- scan$limit %||% -1
  atoms <- unlist(lapply(scan$predicates, `[[`, "atoms"), recursive = FALSE, use.names = FALSE)
  pushed <- vapply(scan$predicates, function(p) p$text, character(1))
  threads <- cuplyr_opt("parquet_host_threads")
  types <- unname(schema$types)
  rows_wanted <- if (!is.null(scan$rows)) scan_rows_request(scan$rows, check$nrow)
  route <- "file"
  ptr <- tryCatch({
    mode <- parquet_state$rows_route
    ptr <- if (!is.null(rows_wanted) && threads > 0 && !identical(mode, "groups")) {
      gpu_parquet_read_pages(paths, rows_wanted, types, lvls, cols, ftypes, threads, identical(mode, "pages"),
                             check$walked)
    }
    if (is.null(ptr)) {
      gpu_parquet_read(paths, scan$columns, limit, types, lvls, atoms %||% list(), cols, ftypes, stats_bad, threads,
                       parquet_state$host_pages, parquet_state$dictionary_rows, rows_wanted)
    } else {
      route <- "pages"
      ptr
    }
  }, error = function(e) parquet_cpp_error(e, paths, "invalid", "read", pushed = pushed))
  parquet_raise_read_issues(ptr, cols, paths)
  if (!is.null(rows_wanted)) {
    # (a file that changed since the check was read whole: nothing is left out)
    from <- if (route == "pages") rows_wanted$from else attr(ptr, "kept_from", exact = TRUE)
    to <- if (route == "pages") rows_wanted$to else attr(ptr, "kept_to", exact = TRUE)
    if (!is.null(from)) {
      scan$rows$from <- from
      scan$rows$to <- to
      if (route != "pages" && (identical(mode, "groups") || sum(to - from) < sum(check$nrow))) route <- "groups"
    }
  }
  rows <- attr(ptr, "rows_read", exact = TRUE) %||% sum(to - from)
  total <- attr(ptr, "row_groups_total", exact = TRUE)
  after <- attr(ptr, "row_groups_after_stats", exact = TRUE)
  bloom <- attr(ptr, "row_groups_after_bloom", exact = TRUE)
  host_chunks <- attr(ptr, "host_chunks", exact = TRUE)
  host_text <- attr(ptr, "host_text", exact = TRUE)
  dictionaries <- attr(ptr, "dictionaries", exact = TRUE)
  for (a in c("rows_read", "row_groups_total", "row_groups_after_stats", "row_groups_after_bloom", "host_chunks",
              "host_text", "dictionaries", "kept_from", "kept_to", "lossy", "u64_over", "dec_over", "bad_factor")) {
    attr(ptr, a) <- NULL
  }

  parquet_state$last <- list(
    paths = paths,
    columns = cols,
    predicates = pushed,
    # "pages" or "groups": only those that hold the rows a step takes by position
    route = route,
    rows_read = rows,
    row_groups_total = if (is.null(rows_wanted)) total else as.integer(check$row_groups),
    row_groups_after_stats = after,
    row_groups_after_bloom = bloom,
    # column chunks made on the host, and how many of them were text it rewrote
    host_chunks = host_chunks,
    host_text = host_text,
    # factor columns that came as the file's dictionaries, not as a string per row
    dictionaries = dictionaries
  )
  ptr
}

# The conditions of a read, raised here and never in C++. A read of several
# files is one libcudf call that doesn't say which file a column's problem is in.
parquet_raise_read_issues <- function(ptr, cols, paths) {
  where <- parquet_files_label(paths)
  if (!is.null(j <- attr(ptr, "u64_over", exact = TRUE))) {
    rlang::abort(
      c(sprintf("Can't read column `%s` of %s as integer64.", cols[[j[[1L]]]], where),
        x = "It holds a UINT64 value past INT64_MAX (9223372036854775807), which R cannot represent without wrapping."),
      class = c("cuplyr_error_unsupported_gpu_type", "cuplyr_error_parquet"), path = paths[[1L]], call = NULL)
  }
  if (!is.null(j <- attr(ptr, "dec_over", exact = TRUE))) {
    rlang::abort(
      c(sprintf("Can't read column `%s` of %s as double.", cols[[j[[1L]]]], where),
        x = "It holds a DECIMAL value beyond the range of a double."),
      class = c("cuplyr_error_unsupported_gpu_type", "cuplyr_error_parquet"), path = paths[[1L]], call = NULL)
  }
  if (!is.null(j <- attr(ptr, "bad_factor", exact = TRUE))) {
    abort_parquet("invalid",
                  sprintf("Column `%s` of %s holds a value that is not one of the factor levels stored in its footer.",
                          cols[[j[[1L]]]], where), paths[[1L]])
  }
  if (!is.null(j <- attr(ptr, "lossy", exact = TRUE))) {
    warning(structure(
      class = c("cuplyr_warning_collect_precision", "warning", "condition"),
      list(message = paste0(
        "Column", if (length(j) > 1L) "s", " ", paste0("`", cols[j], "`", collapse = ", "),
        " of ", where, " cannot be held exactly in R and ", if (length(j) > 1L) "were" else "was",
        " rounded (a double keeps 15 significant decimal digits; POSIXct keeps microseconds)."
      ), call = NULL)
    ))
  }
  invisible()
}

# Test hook: what the last scan read asked of the reader, NULL before any read since
# the last `reset = TRUE`. A footer probe is not a read.
parquet_last_read <- function(reset = FALSE) {
  out <- parquet_state$last
  if (isTRUE(reset)) {
    parquet_state$last <- NULL
    return(invisible(out))
  }
  out
}

# -----------------------------------------------------------------------------
# write_parquet_gpu()
# -----------------------------------------------------------------------------

# Test hook: the bytes of table data one slice of a write holds. With no argument it
# is returned; with a positive number (`Inf`: a single write) it is set and the
# previous value returned invisibly. A slice is whole row groups, at least one.
parquet_write_slice_bytes <- function(bytes) {
  if (missing(bytes)) {
    return(parquet_state$slice_bytes)
  }
  if (!is.numeric(bytes) || length(bytes) != 1L || is.na(bytes) || bytes <= 0) {
    rlang::abort("`bytes` must be a single positive number.", class = "cuplyr_error_parquet")
  }
  old <- parquet_state$slice_bytes
  parquet_state$slice_bytes <- as.double(bytes)
  invisible(old)
}

# Test hook: what the last successful write did, NULL before any write since the
# last `reset = TRUE`: slices, slice_rows (per slice; the last can be shorter, or up
# to row_group_size - row_group_rows rows longer when it takes the single write's
# last group), row_group_rows (of a full row group), nrow, table_bytes.
parquet_last_write <- function(reset = FALSE) {
  out <- parquet_state$last_write
  if (isTRUE(reset)) {
    parquet_state$last_write <- NULL
    return(NULL)
  }
  out
}

# Test hook: the parsed footer of a file (parquet_layout_hook.cpp): num_rows, kv
# (footer order), schema (the leaf columns), row_groups, chunks (one row per row
# group and column, statistics as lowercase hex).
parquet_footer_layout <- function(path) {
  f <- parquet_footer_layout_cpp(path.expand(path))
  list(
    num_rows = f$num_rows,
    kv = stats::setNames(f$kv_vals, f$kv_keys),
    schema = data.frame(name = f$s_name, physical = f$s_physical, repetition = f$s_repetition,
                        converted = f$s_converted, stringsAsFactors = FALSE),
    row_groups = data.frame(num_rows = f$rg_rows, total_byte_size = f$rg_bytes),
    chunks = data.frame(row_group = f$c_rg, column = f$c_column, codec = f$c_codec,
                        num_values = f$c_num_values, null_count = f$c_null_count,
                        min = f$c_min, max = f$c_max, min_value = f$c_min_value,
                        max_value = f$c_max_value, stringsAsFactors = FALSE)
  )
}

#' @rdname read_parquet_gpu
#' @export
write_parquet_gpu <- function(.data, path, compression = "snappy", row_group_size = NULL) {
  if (!is_tbl_gpu(.data)) {
    rlang::abort("`.data` must be a tbl_gpu.", class = "cuplyr_error_parquet")
  }
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) {
    rlang::abort("`path` must be a single file path.", class = "cuplyr_error_parquet")
  }
  if (!is.character(compression) || length(compression) != 1L ||
      !compression %in% c("snappy", "zstd", "lz4", "none")) {
    abort_parquet("compression",
                  sprintf("`compression` must be one of \"snappy\", \"zstd\", \"lz4\" or \"none\", not %s.",
                          paste0("\"", paste(compression, collapse = ", "), "\"")), path)
  }
  if (!is.null(row_group_size) &&
      !(is.numeric(row_group_size) && length(row_group_size) == 1L && !is.na(row_group_size) &&
        row_group_size >= 1 && row_group_size == round(row_group_size))) {
    rlang::abort("`row_group_size` must be a positive whole number.", class = "cuplyr_error_parquet")
  }
  if (!is.null(row_group_size) && row_group_size > .Machine$integer.max) {
    rlang::abort(sprintf("`row_group_size` must be at most %d.", .Machine$integer.max),
                 class = "cuplyr_error_parquet")
  }
  path <- path.expand(path)
  if (!dir.exists(dirname(path))) {
    abort_parquet("write", sprintf("Can't write parquet file '%s': the directory '%s' does not exist.",
                                   path, dirname(path)), path)
  }
  if (dir.exists(path)) {
    abort_parquet("write", sprintf("Can't write parquet file '%s': it is a directory.", path), path)
  }
  if (file.exists(path)) {
    if (file.access(path, 2L) != 0L) {
      abort_parquet("write", sprintf("Can't write parquet file '%s': it exists and is not writable.", path), path)
    }
    # (a symbolic link is written through, not replaced)
    if (nzchar(Sys.readlink(path))) path <- normalizePath(path)
  }

  schema <- current_schema(.data)
  nms <- schema$names
  if (length(nms) == 0L) {
    abort_parquet("write", sprintf("Can't write parquet file '%s': the table has no columns.", path), path)
  }
  if (anyDuplicated(nms) > 0L || anyNA(nms)) {
    abort_parquet("write", sprintf("Can't write parquet file '%s': column names must be unique and not NA.", path),
                  path)
  }

  tmp <- NULL
  on.exit(if (!is.null(tmp)) unlink(tmp), add = TRUE)  # (an interrupt)
  wrap_gpu_call("write_parquet", {
    tbl <- if (has_pending_ops(.data) && is_lazy(.data)) compute(.data) else .data
    ptr <- tbl$ptr
    types <- unname(schema$types)
    lvls <- levels_by_position(schema)
    zones <- tz_by_position(schema)
    keys <- character()
    vals <- character()
    na_level <- character()
    for (j in seq_along(nms)) {
      if (identical(types[[j]], "DICTIONARY32") && !is.null(lv <- lvls[[j]])) {
        ptr <- gpu_decode_factor(ptr, j - 1L, as.character(lv))
        if (!anyNA(lv)) {
          keys <- c(keys, paste0("cuplyr.levels.", nms[[j]]))
          vals <- c(vals, parquet_encode_netstrings(as.character(lv)))
          if (isTRUE(attr(lv, "ordered"))) {
            keys <- c(keys, paste0("cuplyr.ordered.", nms[[j]]))
            vals <- c(vals, "true")
          }
        } else {
          na_level <- c(na_level, nms[[j]])
        }
      } else if (identical(types[[j]], "TIMESTAMP_MICROSECONDS") && (is.na(zones[[j]]) || zones[[j]] != "UTC")) {
        keys <- c(keys, paste0("cuplyr.tz.", nms[[j]]))
        vals <- c(vals, if (is.na(zones[[j]])) "na" else paste0("z:", zones[[j]]))
      }
    }
    if (length(na_level) > 0L) {
      # an NA level and a missing value are the same null in the file
      warning(structure(
        class = c("cuplyr_warning_parquet_factor_na_level", "warning", "condition"),
        list(message = paste0(
          "Factor column", if (length(na_level) > 1L) "s", " ", paste0("`", na_level, "`", collapse = ", "),
          " of the table written to '", path, "' ", if (length(na_level) > 1L) "have" else "has",
          " NA as a level. A file cannot tell that level from a missing value, so ",
          if (length(na_level) > 1L) "they" else "it", " will be read back as ",
          if (length(na_level) > 1L) "strings" else "a string", " with missing values, not as ",
          if (length(na_level) > 1L) "factors" else "a factor", "."
        ), call = NULL)
      ))
    }
    # Write beside the target and rename it into place, so a write that fails (a
    # full disk) leaves the file it was asked to replace as it was.
    tmp <- tempfile(pattern = paste0(".", basename(path), "."), tmpdir = dirname(path), fileext = ".tmp")
    done <- tryCatch(
      gpu_parquet_write(ptr, nms, tmp, compression, as.integer(row_group_size %||% 0L), keys, vals,
                        parquet_state$slice_bytes),
      error = function(e) {
        unlink(tmp)
        tmp <<- NULL
        parquet_cpp_error(e, path, "write", "write")
      }
    )
    if (file.exists(path)) try(Sys.chmod(tmp, file.info(path)$mode), silent = TRUE)
    if (!file.rename(tmp, path)) {
      abort_parquet("write", sprintf("Can't write parquet file '%s': the finished file could not be moved into place.",
                                     path), path)
    }
    tmp <- NULL
    parquet_state$last_write <- done
    NULL
  })
  invisible(.data)
}

# -----------------------------------------------------------------------------
# Plans over a scan: previews and dim()
# -----------------------------------------------------------------------------

# The scan a lazy table's plan IS (a bare scan), or NULL.
bare_scan_of <- function(x) {
  ops <- .subset2(x, "lazy_ops")
  if (inherits(ops, "ast_node") && identical(.subset2(ops, "type"), "source")) {
    .subset2(ops, "scan")
  }
}

# How a lazy table's plan relates to a parquet scan: NULL (no scan below it),
# "projection" (a bare scan, or only select()s and rename()s of one: a preview
# can read just the first rows) or "other" (anything else over a file: nothing
# is read to print it).
scan_plan_kind <- function(x) {
  node <- .subset2(x, "lazy_ops")
  if (!inherits(node, "ast_node")) {
    return(NULL)
  }
  rows_kept <- length(.subset2(x, "groups")) == 0L && !is_rowwise_gpu(x)
  plan_scan_kind(node, rows_kept)
}

plan_scan_kind <- function(node, projection_only) {
  while (!is.null(node)) {
    type <- .subset2(node, "type")
    if (identical(type, "source")) {
      scan <- .subset2(node, "scan")
      if (is.null(scan)) return(NULL)
      # (a CSV file has no footer to say how much a preview reads: a small file is read, a big one is not)
      if (identical(.subset2(scan, "format"), "csv") && !csv_preview_ok(scan)) projection_only <- FALSE
      return(if (projection_only) "projection" else "other")
    }
    if (identical(type, "join")) {
      l <- plan_scan_kind(.subset2(node, "left"), FALSE)
      r <- plan_scan_kind(.subset2(node, "right"), FALSE)
      return(if (is.null(l) && is.null(r)) NULL else "other")
    }
    if (!type %in% c("select", "rename")) projection_only <- FALSE
    node <- .subset2(node, "input")
  }
  NULL
}

# The plan of `x` with its scan limited to `n` rows (only called on a
# "projection" plan: the leaf is reached through select/rename nodes).
with_scan_limit <- function(node, n) {
  if (identical(.subset2(node, "type"), "source")) {
    node$scan$limit <- n
    node$scan$preview <- TRUE
    return(node)
  }
  node$input <- with_scan_limit(.subset2(node, "input"), n)
  node
}

# The scan at the bottom of a "projection" plan.
scan_of_projection <- function(x) {
  node <- .subset2(x, "lazy_ops")
  while (!identical(.subset2(node, "type"), "source")) node <- .subset2(node, "input")
  .subset2(node, "scan")
}

# Rows of the file(s) behind a "projection" plan, from the footer alone.
scan_footer_nrow <- function(x) {
  scan <- scan_of_projection(x)
  if (identical(scan$format, "csv")) {
    return(NA_integer_)
  }
  parquet_nrow(scan$paths)
}

# libcudf decodes whole row groups, so a preview is only as cheap as the row groups
# that hold its first rows. A first row group of at most this many rows and bytes of
# column data (the footer's uncompressed size of all its columns, even if the plan
# selects a few) is read for a preview; anything larger is not.
scan_preview_max_rows <- 65536
scan_preview_max_bytes <- 128 * 1024^2

# The first `n` rows of a "projection" plan over a scan as a materialized table, or
# NULL when the row groups that hold those rows are large (printing a table must not
# read a big file). Errors propagate.
scan_preview_table <- function(x, n) {
  scan <- scan_of_projection(x)
  paths <- scan$paths
  if (identical(scan$format, "csv")) {
    # (csv_lower_scan() reads the first `n` rows and raises a missing file itself)
    if (!csv_preview_ok(scan)) {
      return(NULL)
    }
  } else {
    for (p in paths) check_parquet_exists(p)
    widest <- tryCatch(gpu_parquet_preview_rows(paths, n, scan_preview_max_bytes),
                       error = function(e) parquet_cpp_error(e, paths, "invalid", "read"))
    if (widest > scan_preview_max_rows) {
      return(NULL)
    }
  }
  plan <- compute_plan(x, with_scan_limit(.subset2(x, "lazy_ops"), n))
  new_tbl_gpu(ptr = plan$ptr, schema = plan$schema, exec_mode = "eager",
              unspecified = .subset2(x, "unspecified"))
}

# "5,000 x 2" the way pillar::dim_desc() writes a table's dimensions.
dim_desc_n <- function(nrow, ncol) {
  paste0(if (is.na(nrow)) "??" else count_label(nrow),
         if (cli::is_utf8_output()) " \u00d7 " else " x ", count_label(ncol))
}

# "parquet[a.parquet; cols=x,y; filter=...]" for print.ast_node()
# (debugging text, not what explain()/show_query() print, see R/plan-text.R).
scan_to_string <- function(scan, schema) {
  if (identical(scan$format, "csv")) {
    return(csv_scan_to_string(scan, schema))
  }
  files <- paste(basename(scan$paths), collapse = ",")
  filt <- if (length(scan$predicates) > 0L) {
    paste0("; filter=", paste(vapply(scan$predicates, function(p) p$text %||% "?", ""), collapse = " & "))
  }
  paste0("parquet[", files, "; cols=", paste(schema$names, collapse = ","), filt, "]")
}
