# Parquet on the GPU (F85)
#
# read_parquet_gpu() decodes a parquet file with libcudf on the GPU, so the
# file's compressed bytes are what cross the PCIe bus (DECIMAL columns are the
# exception, they go through the host). A lazy read is a *scan*: an `ast_source` node whose
# `scan` field names the files, holds what the footer said at call time (the
# fingerprint) and is read by lower_scan() when the plan runs. src/io_parquet.cpp
# has the libcudf glue; every condition is raised here.

# The record of the last read and of the last write, for tests
# (`parquet_last_read()`, `parquet_last_write()`), and the write's slice budget.
parquet_state <- new.env(parent = emptyenv())
parquet_state$slice_bytes <- 256 * 2^20

# -----------------------------------------------------------------------------
# Errors
# -----------------------------------------------------------------------------

# A classed parquet error naming the file. `kind` is one of not_found, invalid,
# unsupported_type, schema_changed, file_emptied, schema_mismatch, write,
# compression, unknown_column, columns.
abort_parquet <- function(kind, msg, path = NULL, bullets = NULL, call = NULL) {
  rlang::abort(
    c(msg, bullets),
    class = c(paste0("cuplyr_error_parquet_", kind), "cuplyr_error_parquet"),
    path = path, call = call
  )
}

# "'a', 'b', 'c', ...": at most three of `paths`.
parquet_files_shown <- function(paths) {
  shown <- paste0("'", utils::head(paths, 3L), "'", collapse = ", ")
  paste0(shown, if (length(paths) > 3L) ", ...")
}

# "parquet file 'a.parquet'", or for several files, which libcudf reads as one
# and does not say which of them it failed on, "one of the parquet files 'a',
# 'b'" (at most three are named).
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
  if (inherits(e, "cuplyr_error_parquet")) {
    stop(e)
  }
  if (is_gpu_fatal_error(e)) {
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
# The type map: one place (F105's collect rules)
# -----------------------------------------------------------------------------

# The type the file column has once read (the schema type), by the libcudf type
# the reader returns. A type that is not in the table stays as it is (LIST,
# STRUCT, DURATION_*): it is in the schema but reading it is an error.
parquet_type_map <- function(file_type) {
  switch(file_type,
    BOOL8 = , INT32 = , INT64 = , FLOAT64 = , STRING = , TIMESTAMP_DAYS = ,
    TIMESTAMP_MICROSECONDS = file_type,
    FLOAT32 = , UINT32 = , DECIMAL32 = , DECIMAL64 = , DECIMAL128 = "FLOAT64",
    INT8 = , INT16 = , UINT8 = , UINT16 = "INT32",
    UINT64 = "INT64",
    TIMESTAMP_SECONDS = , TIMESTAMP_MILLISECONDS = , TIMESTAMP_NANOSECONDS = "TIMESTAMP_MICROSECONDS",
    file_type
  )
}

# Can the reader's output of this type be normalised to an R-facing type? A real
# DICTIONARY32 is not in the list on purpose (N10/N14): the reader never returns
# one for the files we map, and if it ever did it would be refused here rather
# than reach a verb, a vctrs path or a preview.
parquet_type_supported <- function(file_type) {
  file_type %in% c("BOOL8", "INT32", "INT64", "FLOAT64", "STRING", "TIMESTAMP_DAYS",
                   "TIMESTAMP_MICROSECONDS", "FLOAT32", "UINT32", "DECIMAL32", "DECIMAL64",
                   "DECIMAL128", "INT8", "INT16", "UINT8", "UINT16", "UINT64",
                   "TIMESTAMP_SECONDS", "TIMESTAMP_MILLISECONDS", "TIMESTAMP_NANOSECONDS")
}

# Can a read of `scan` round a value, and so warn (parquet_raise_read_issues())?
# The reader's DECIMAL columns become doubles and its nanosecond timestamps
# microseconds (normalise() in src/io_parquet.cpp), the only roundings it does.
# From the footer types of the columns the scan reads: whether a value is
# rounded is known only after the read.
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

# Footer facts and the reader's column types, file by file. A missing file, a
# directory and anything libcudf cannot open are classed errors naming the file.
parquet_probe <- function(paths) {
  lapply(paths, function(p) {
    if (!file.exists(p)) {
      abort_parquet("not_found", sprintf("Parquet file '%s' does not exist.", p), p)
    }
    if (dir.exists(p)) {
      abort_parquet("invalid", sprintf("'%s' is a directory, not a parquet file.", p), p,
                    bullets = c(i = "Partitioned directories are not supported; pass the files."))
    }
    info <- tryCatch(gpu_parquet_probe(p)[[1L]],
                     error = function(e) parquet_cpp_error(e, p, "invalid", "read"))
    if (anyDuplicated(info$names) > 0L || anyNA(info$names)) {
      abort_parquet("invalid", sprintf("Parquet file '%s' has duplicated or missing column names.", p), p)
    }
    info
  })
}

# Rows of the files from their footers alone (no column is decoded). The same
# classed errors as a probe.
parquet_nrow <- function(paths) {
  for (p in paths) {
    if (!file.exists(p)) {
      abort_parquet("not_found", sprintf("Parquet file '%s' does not exist.", p), p)
    }
  }
  tryCatch(gpu_parquet_nrow(paths),
           error = function(e) parquet_cpp_error(e, paths, "invalid", "read"))
}

# What a file's footer says that the reader does not: the factor levels, ordered
# flag and time zones, as a list(levels, tz) keyed by column name. Nothing here
# is trusted: a value that does not parse means "no information" for that
# column, and nothing in a footer is ever unserialized.
#  - files cuplyr wrote: `cuplyr.levels.<col>` (netstrings), `cuplyr.ordered.<col>`,
#    `cuplyr.tz.<col>` ("z:<zone>", or "na" for an absent tzone)
#  - files arrow wrote: the Timestamp zones of `ARROW:schema`
#  - otherwise UTC
parquet_footer_meta <- function(info) {
  kv <- info$kv
  get <- function(key) {
    i <- match(key, names(kv))
    if (is.na(i)) NULL else kv[[i]]
  }
  arrow <- NULL
  if (!is.null(raw <- get("ARROW:schema"))) {
    arrow <- parquet_arrow_tz(raw)
  }
  levels <- list()
  tz <- list()
  for (j in seq_along(info$names)) {
    nm <- info$names[[j]]
    ft <- info$types[[j]]
    if (identical(ft, "STRING") && !is.null(raw <- get(paste0("cuplyr.levels.", nm)))) {
      lv <- parquet_decode_netstrings(raw)
      if (!is.null(lv) && !anyDuplicated(lv)) {
        if (identical(get(paste0("cuplyr.ordered.", nm)), "true")) attr(lv, "ordered") <- TRUE
        levels[[nm]] <- lv
      }
    }
    if (startsWith(ft, "TIMESTAMP_") && ft != "TIMESTAMP_DAYS") {
      zone <- "UTC"
      stored <- get(paste0("cuplyr.tz.", nm))
      if (!is.null(stored) && identical(stored, "na")) {
        zone <- NA_character_
      } else if (!is.null(stored) && startsWith(stored, "z:")) {
        zone <- substring(stored, 3L)
      } else if (!is.null(arrow) && !is.na(hit <- match(nm, arrow$names))) {
        zone <- arrow$tz[[hit]]
      }
      tz[[nm]] <- zone
    }
  }
  list(levels = levels, tz = tz)
}

# The R-facing schema of the columns `cols` of a file with `info`'s footer.
parquet_schema_for <- function(cols, info, meta) {
  idx <- match(cols, info$names)
  ftypes <- info$types[idx]
  types <- vapply(ftypes, parquet_type_map, character(1), USE.NAMES = FALSE)
  lvls <- vector("list", length(cols))
  zones <- rep("UTC", length(cols))
  for (k in seq_along(cols)) {
    if (identical(ftypes[[k]], "STRING") && !is.null(l <- meta$levels[[cols[[k]]]])) {
      types[[k]] <- "DICTIONARY32"
      lvls[[k]] <- l
    }
    if (identical(types[[k]], "TIMESTAMP_MICROSECONDS")) {
      zones[[k]] <- meta$tz[[cols[[k]]]] %||% "UTC"
    }
  }
  list(
    names = cols,
    types = types,
    factor_levels = levels_from_positions(cols, lvls),
    tz = tz_from_positions(cols, types, zones)
  )
}

# A schema with the footer's columns: the fingerprint and metadata to compare a
# file against what the scan saw.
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
#' @param row_group_size Rows per row group, or `NULL` for libcudf's default
#'   (one million).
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
#' column**: arrow keeps the levels in the parquet dictionary pages, which
#' libcudf does not expose. If you need the factor, convert it afterwards, e.g.
#' `mutate(f = factor(f, levels = ...))` on the collected data.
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
#' `options(cuplyr.parquet_pushdown = FALSE)` turns both pushdowns off.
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
#' detected from the footer.
#'
#' ## Previews
#' `print()` and `glimpse()` of a table that is a bare scan (or only `select()`s
#' and `rename()`s of one) read just the first rows of the file, which libcudf
#' decodes as whole row groups: when the row group that holds them has more than
#' 65,536 rows or 128 MB of column data, nothing is read and the schema is printed
#' instead (write files with smaller row groups, `row_group_size =`, to get a
#' preview). Any other plan over a file prints its schema and is not run.
#'
#' ## Files larger than GPU memory
#' A lazy plan that ends in a `summarise()` (or `count()`, `tally()`) of `n()`,
#' `sum()`, `mean()`, `min()`, `max()`, `any()` and `all()`, or in a `head()` or
#' `slice_head(n =)`, over a file whose columns would take more than the GPU memory
#' it may use (the option `cuplyr.stream_budget`, by default the memory cuplyr can
#' allocate when the plan runs, see [cuplyr-options]; before a plan counts as
#' over that default, cuplyr runs R's garbage collector once, so tables you
#' dropped but R has not collected yet don't count) is run in chunks of whole row
#' groups instead of being read in one piece, so the file can be larger than the
#' GPU. Each chunk is read (with the filter and the columns the reader takes, see
#' Pushdown), run through the row-by-row steps of the plan (`filter()`, `select()`,
#' `rename()` and `mutate()` of expressions that work on each row alone) and freed
#' before the next. The summary is computed per chunk and the partial results are
#' combined by the group keys, with the result, the group order and the warnings of
#' a read in one piece. A `head()` stops reading once it has its rows. [explain()]
#' says when a scan streams (`streamed: 14 chunks of row groups, budget 512 MB`),
#' and says so exactly when the plan will at that budget.
#'
#' How much the columns take is counted from what the file holds, over the row
#' groups that the reader decodes: those its filter does not skip by their
#' statistics or, for an `==` on a column with bloom filters, by the bloom filters
#' (a filter on a sorted column can leave a few row groups of a large file, which
#' are then all that is counted and read), and before the filter the reader
#' applies to the rows it decodes. Fixed-width columns are counted exactly from the row counts. A
#' string column is counted from the footer when the writer recorded its byte
#' count; otherwise cuplyr reads the string columns of a few row groups spread over
#' the file (at most an eighth of the budget by the footer's own guess, no
#' filter), measures what they take, and extrapolates per row to the others. A
#' file whose footer is within half of the budget is not sampled. A summary or a
#' `head()` runs in chunks when the columns it reads take more than the budget by
#' the footer's figure or by the sample's, or more than half of it (to keep the
#' memory it holds low); a plan whose columns fit
#' is otherwise read in one piece, as it always was. A chunk that runs out of
#' memory is read again in two halves.
#'
#' Every other plan is never streamed, since that would only hold the chunks'
#' results whole: a `filter()` and `select()` that end in `collect()`, `arrange()`,
#' joins, window functions, `distinct()`, `slice()` other than `head()`,
#' `median()`, `n_distinct()`, a step that runs on the CPU, and a summary of those.
#' When the columns such a plan reads fit the budget it is read in one piece. When
#' they do not, it fails before a chunk is read with an error of class
#' `cuplyr_error_stream_too_large` naming the verb: reduce the data with a
#' `summarise()` of the functions above or a `head()`, or use `filter()` and
#' `select()` to keep less. A plan is refused only on a lower bound of what the
#' columns take, counted from the file (the footer's, and the sampled row groups
#' as measured) and, when that alone does not decide, a count: the string columns
#' of the row groups the sample did not read are read in chunks and freed until
#' their total passes the budget, and a file the count shows to fit is read in one
#' piece. So a file whose footer only looks too large is read. The bound is the
#' size of the columns on the device, not a promise to the byte: under a budget you
#' set, a file just over it can still be refused for what the reader adds while
#' decoding. A summary with more groups than fit (past a quarter of the budget for
#' a file over the budget by that bound) fails the same way, naming `summarise()`,
#' and so does a `head()` whose rows held pass it, naming `head()`. A table read
#' in one piece anywhere in a plan (one the plan uses more than once, a join's
#' check of its keys) is refused by the same rule, and so is
#' `read_parquet_gpu(lazy = FALSE)` of a file whose columns do not fit. A file
#' cannot be split finer than its row groups: write large files with a
#' `row_group_size =` of at most a few million rows. `cuplyr.stream_budget = Inf`
#' turns streaming and these refusals off. Reading the next chunk while the current
#' one is computed is not done.
#'
#' The sample is a measurement, so a skewed file can still be sized too low (long
#' strings only in row groups the sample did not read), and so can a column of
#' `DELTA_BYTE_ARRAY` or `DELTA_LENGTH_BYTE_ARRAY` pages, or a list or struct
#' column (counted at 8 bytes a row). A plan sized too low runs out of memory with
#' the usual error of class `cuplyr_error_gpu_oom`; a plan that streamed is never
#' run a second time.
#'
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
#' call in the session. A lazy `read_parquet_gpu()` counts too: it runs
#' libcudf's reader when it is called. libcudf creates its stream pool once, so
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
    scan <- parquet_make_scan(paths, columns)
    schema <- scan$schema
    scan$schema <- NULL
    if (identical(mode, "lazy")) {
      new_tbl_gpu(ptr = NULL, schema = schema, lazy_ops = ast_source(schema, scan = scan),
                  exec_mode = "lazy")
    } else {
      # (#9) the whole file goes to the GPU: refused when it can't fit
      stream_check_eager(scan)
      new_tbl_gpu(ptr = lower_scan(scan, schema), schema = schema, exec_mode = "eager")
    }
  })
}

# The scan record of `paths`: the footers probed, the files compared with each
# other, the requested columns checked. Returns it with its R-facing `schema`.
parquet_make_scan <- function(paths, columns) {
  infos <- parquet_probe(paths)
  metas <- lapply(infos, parquet_footer_meta)
  first <- parquet_fingerprint(infos[[1L]], metas[[1L]])
  for (k in seq_along(paths)[-1L]) {
    d <- parquet_diff(first, parquet_fingerprint(infos[[k]], metas[[k]]))
    if (!is.null(d)) {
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
    nrow = sum(vapply(infos, function(i) i$nrow, numeric(1))),
    row_groups = sum(vapply(infos, function(i) i$row_groups, integer(1))),
    # what streaming sizes its chunks by (R/stream.R): the rows of each row group
    # and the footer's bytes of characters of each STRING column's chunks (a lower
    # bound, and a guess at the most), file by file
    rg_rows = lapply(infos, function(i) i$rg_rows),
    rg_str = lapply(infos, function(i) i$rg_str),
    rg_str_hi = lapply(infos, function(i) i$rg_str_hi),
    columns = columns,
    predicates = list(),
    # columns whose footer statistics some file has malformed (scan_atom() never
    # pushes a conjunct on one; lower_scan() holds the files to it)
    stats_bad = unique(unlist(lapply(infos, function(i) i$stats_bad), use.names = FALSE)) %||% character(),
    meta = first$meta,
    schema = schema
  )
}

# Read a scan: probe the footers again, compare them with the scan's fingerprint,
# read, normalise, report. `schema` is the R-facing schema of the columns the
# read returns. `scan$limit` (a preview) reads only that many rows.
# `row_groups` (a chunk of a streamed run, R/stream.R) reads only those row
# groups: one integer vector of 0-based indices per path. `verified = TRUE` skips
# the probe and the comparison: the caller (the chunks of one streamed run) did
# them already.
# @return the pointer to the GPU table
lower_scan <- function(scan, schema, row_groups = NULL, verified = FALSE) {
  if (identical(scan$format, "csv")) {
    return(csv_lower_scan(scan, schema))
  }
  paths <- scan$paths
  if (!verified) {
    parquet_scan_verify(scan, parquet_probe(paths))
  }
  # (#9) a plan reading the whole file in one piece (not a chunk, not a preview)
  # is refused when the file can't fit
  if (is.null(row_groups) && is.null(scan$limit)) stream_guard_scan(scan)
  lower_scan_read(scan, schema, row_groups)
}

# The files' footers `infos` against what the scan was opened with: a file that
# changed since is a classed error. Returns `infos`.
parquet_scan_verify <- function(scan, infos) {
  paths <- scan$paths
  want <- list(names = scan$file_names, types = scan$file_types, meta = scan$meta)
  pushed_cols <- unique(vapply(unlist(lapply(scan$predicates, `[[`, "atoms"), recursive = FALSE, use.names = FALSE),
                               function(a) a$col, character(1)))
  for (k in seq_along(paths)) {
    d <- parquet_diff(want, parquet_fingerprint(infos[[k]], parquet_footer_meta(infos[[k]])))
    if (!is.null(d)) {
      abort_parquet("schema_changed",
                    sprintf("Parquet file '%s' changed after it was opened.", paths[[k]]),
                    paths[[k]], bullets = c(x = d, i = "Call `read_parquet_gpu()` again."))
    }
    # a column whose conjunct went to the reader must still have statistics the
    # reader can use; the plan can't be rebuilt from here, so this is a change
    # of the file like any other
    bad_now <- intersect(pushed_cols, infos[[k]]$stats_bad)
    if (length(bad_now) > 0L) {
      abort_parquet("schema_changed",
                    sprintf("Parquet file '%s' changed after it was opened.", paths[[k]]),
                    paths[[k]],
                    bullets = c(x = sprintf("The statistics of column%s %s are malformed now.",
                                            if (length(bad_now) > 1L) "s" else "",
                                            paste0("`", bad_now, "`", collapse = ", ")),
                                i = "Call `read_parquet_gpu()` again."))
    }
  }

  # A min()/max() type was decided from this file's non-zero footer count
  # (minmax_mark_scan(), F124): dplyr gives a double for a zero-row input, so the
  # plan's type no longer holds if the rows are gone.
  if (isTRUE(scan$typed_nonzero) && sum(vapply(infos, function(i) i$nrow, numeric(1))) == 0) {
    abort_parquet("file_emptied",
                  sprintf("Parquet file%s %s changed after it was opened: it has no rows now.",
                          if (length(paths) > 1L) "s" else "", parquet_files_shown(paths)),
                  paths[[1L]],
                  bullets = c(x = "A min() or max() in this plan was typed from the rows the file had; dplyr types it differently for none.",
                              i = "Call `read_parquet_gpu()` again."))
  }
  invisible(infos)
}

# The read of lower_scan(): the columns checked against the schema, the reader
# called (every row group, or the `row_groups` chunk), the result normalised.
lower_scan_read <- function(scan, schema, row_groups = NULL) {
  paths <- scan$paths
  cols <- scan$columns %||% scan$file_names
  if (!identical(cols, schema$names)) {
    rlang::abort("Internal error: the scan's columns differ from its schema.",
                 class = "cuplyr_error_internal")
  }
  ftypes <- scan$file_types[match(cols, scan$file_names)]
  # (a preview reads what the file holds and shows a placeholder for a type R
  # can't hold, as it does for any GPU column of such a type; no verb sees it)
  bad <- which(!vapply(ftypes, parquet_type_supported, logical(1)))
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
  ptr <- tryCatch(
    gpu_parquet_read(paths, scan$columns, limit, unname(schema$types), lvls, atoms %||% list(), cols,
                     row_groups),
    error = function(e) parquet_cpp_error(e, paths, "invalid", "read", pushed = pushed)
  )
  parquet_raise_read_issues(ptr, cols, paths)
  rows <- attr(ptr, "rows_read", exact = TRUE)
  total <- attr(ptr, "row_groups_total", exact = TRUE)
  after <- attr(ptr, "row_groups_after_stats", exact = TRUE)
  bloom <- attr(ptr, "row_groups_after_bloom", exact = TRUE)
  for (a in c("rows_read", "row_groups_total", "row_groups_after_stats", "row_groups_after_bloom", "lossy",
              "u64_over", "dec_over", "bad_factor")) {
    attr(ptr, a) <- NULL
  }

  parquet_state$last <- list(
    paths = paths,
    columns = cols,
    predicates = pushed,
    rows_read = rows,
    row_groups_total = total,
    row_groups_after_stats = after,
    row_groups_after_bloom = bloom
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
    warning(parquet_lossy_warning(cols[j], where))
  }
  invisible()
}

# The warning for the columns `lossy` of a read (`where`, parquet_files_label())
# that were rounded as they were read. The columns are in the condition
# (`columns`), so that a read in chunks (R/stream.R) gives one for all of them.
parquet_lossy_warning <- function(lossy, where) {
  structure(
    class = c("cuplyr_warning_collect_precision", "warning", "condition"),
    list(message = paste0(
      "Column", if (length(lossy) > 1L) "s", " ", paste0("`", lossy, "`", collapse = ", "),
      " of ", where, " cannot be held exactly in R and ", if (length(lossy) > 1L) "were" else "was",
      " rounded (a double keeps 15 significant decimal digits; POSIXct keeps microseconds)."
    ), call = NULL, columns = lossy)
  )
}

# Internal test hook: what the last scan read asked of the reader (paths, columns,
# predicates, rows_read, row_groups_total, row_groups_after_stats,
# row_groups_after_bloom), NULL before any read since the last `reset = TRUE`. A
# footer probe is not a read.
# @keywords internal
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

# Internal test hook: the bytes of table data one slice of a write holds (a
# double). With no argument it is returned; with a positive number (`Inf`: one
# slice, a single write) it is set and the previous value returned invisibly.
# A slice is whole row groups, at least one.
# @keywords internal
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

# Internal test hook: what the last successful write did (slices, slice_rows
# (rows per slice; the last slice can be shorter, or longer by up to
# row_group_size - row_group_rows rows when it takes the single write's last
# group), row_group_rows (rows of a full row group), nrow, table_bytes), NULL before any
# write since the last `reset = TRUE`. `reset = TRUE` clears the record and
# returns NULL.
# @keywords internal
parquet_last_write <- function(reset = FALSE) {
  out <- parquet_state$last_write
  if (isTRUE(reset)) {
    parquet_state$last_write <- NULL
    return(NULL)
  }
  out
}

# Internal test hook: the parsed footer of a file (src/parquet_layout_hook.cpp).
# list(num_rows, kv (named character, footer order), schema (leaf columns:
# name, physical, repetition, converted), row_groups (num_rows,
# total_byte_size), chunks (one row per row group and column, statistics as
# lowercase hex)).
# @keywords internal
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
    # Write beside the target and rename it into place, so a write that fails
    # (a full disk, a directory without room) leaves the file it was asked to
    # replace as it was.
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

# libcudf decodes whole row groups, so a preview is only as cheap as the row
# groups that hold its first rows. A first row group of this many rows or fewer,
# and of this many bytes of column data (the footer's size of all its columns,
# uncompressed, even if the plan selects a few), is a preview-sized read; anything
# larger is not read for a preview.
scan_preview_max_rows <- 65536
scan_preview_max_bytes <- 128 * 1024^2

# The first `n` rows of a "projection" plan over a scan as a materialized table:
# the plan runs over a scan limited to `n` rows. NULL when the row groups that
# hold those rows are large (printing a table must not read a big file); errors
# propagate.
scan_preview_table <- function(x, n) {
  scan <- scan_of_projection(x)
  paths <- scan$paths
  if (identical(scan$format, "csv")) {
    # (csv_lower_scan() reads the first `n` rows and raises a missing file itself)
    if (!csv_preview_ok(scan)) {
      return(NULL)
    }
  } else {
    for (p in paths) {
      if (!file.exists(p)) {
        abort_parquet("not_found", sprintf("Parquet file '%s' does not exist.", p), p)
      }
    }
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
  mark <- if (identical(getOption("OutDec"), ",")) "." else ","
  paste0(if (is.na(nrow)) "??" else formatC(nrow, big.mark = mark, format = "d"),
         if (cli::is_utf8_output()) " \u00d7 " else " x ", formatC(ncol, big.mark = mark, format = "d"))
}

# "parquet[a.parquet; cols=x,y]" for print.ast_node()/ast_to_string() (debugging
# text, not what explain()/show_query() print, see R/plan-text.R): the file(s),
# the columns the scan returns and, once pushed (phase B), the filter.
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
