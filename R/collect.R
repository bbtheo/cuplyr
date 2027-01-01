#' Transfer GPU table data back to R
#'
#' Copies data from GPU memory back to R as a data frame. This is typically
#' the final step in a GPU data manipulation pipeline, after filtering,
#' mutating, and selecting the data you need.
#'
#' @param x A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Must be empty: an unknown or misspelled argument is an error.
#' @param n The number of rows to bring back: the first `n` rows of the whole
#'   result (in its row order, not per group), as `collect(head(x, n))`. The
#'   GPU cuts them before the copy, and on a lazy table the limit is part of the
#'   plan (an `arrange()` before it becomes a top-k). From a parquet file it then
#'   reads only the part that holds these rows, in the cases where `head()` does
#'   (see "Rows by position" in [read_parquet_gpu()]). A CSV file is still read
#'   in full first. `Inf` (the default) takes every row. It must be a single
#'   number of at least 0, and is truncated to a whole number (2.7 gives 2), as
#'   in dbplyr; it is checked before anything runs. The rows kept are regrouped, as `head()` regroups a grouped data
#'   frame, and the result keeps its rowwise-ness and attributes.
#'
#' @return A [tibble::tibble] containing the data from the GPU table (a
#'   `grouped_df`, with the same `.drop`, when `x` is grouped, as for
#'   `dplyr::collect()` on a database table). A table uploaded from a plain
#'   `data.frame` comes back as a bare `data.frame` while it is ungrouped, and
#'   custom data-frame attributes (`attr(df, "foo")`) are kept the way dplyr
#'   keeps them through verbs.
#'   Column types are converted back to R types:
#'   \itemize{
#'     \item FLOAT64/FLOAT32 -> numeric (double)
#'     \item INT8/INT16/INT32, UINT8/UINT16 -> integer
#'     \item UINT32 -> double (exact)
#'     \item INT64/UINT64 -> `bit64::integer64` (a double with a warning when
#'       `bit64` is absent and a value is past 2^53); a UINT64 value past
#'       `INT64_MAX` is an error, never a wrap
#'     \item STRING -> character
#'     \item BOOL8 -> logical (TRUE/FALSE)
#'     \item DATE (TIMESTAMP_DAYS) -> `Date`; TIMESTAMP_SECONDS/MILLISECONDS/
#'       MICROSECONDS/NANOSECONDS -> `POSIXct` (nanoseconds finer than a
#'       microsecond are rounded, with a warning)
#'     \item DURATION_DAYS -> `difftime` in days; the other DURATION_* -> `difftime`
#'       in seconds (a warning past 2^53 ticks)
#'     \item DECIMAL32/64/128 -> double, the nearest one (a warning when it
#'       needs more than 15 significant digits; an error beyond the double range)
#'     \item a dictionary with string keys -> factor
#'   }
#'   Any other type (LIST, STRUCT, a dictionary with other keys) is an error of
#'   class `cuplyr_error_unsupported_gpu_type` naming the column; the warnings
#'   have class `cuplyr_warning_collect_precision` and name every column
#'   concerned. `print()` and `glimpse()` show such a column as a placeholder.
#'
#' @details
#' ## Grouped tables and `.drop`
#' The `.drop` setting of `group_by()` travels with the table through the
#' verbs that keep at least one group column (and is reset to the default when
#' none is left; `group_by()` on a grouped table keeps it unless given a new
#' `.drop`), so `group_by(f, .drop = FALSE) |> arrange(x) |> collect()` still
#' keeps empty factor-level groups. Empty groups of a *non-factor* column
#' that `filter()` or `slice()` emptied are not kept, unlike in dplyr, except after
#' `slice(.preserve = TRUE)`, which keeps its input's group keys: see the `.drop`
#' section of [group_by()][group_by.tbl_gpu].
#'
#' ## Memory considerations
#' Collecting transfers all data from GPU to CPU memory. For large datasets,
#' this can be slow and memory-intensive. Best practice is to:
#' \enumerate{
#'   \item Filter rows to reduce data volume
#'   \item Select only needed columns
#'   \item Then collect the results
#' }
#'
#' ## Performance
#' Collecting builds a table in R from the GPU table, so it costs time in
#' proportion to the size of the result. On an NVIDIA GeForce RTX 5070 with
#' cuplyr 0.2.0.9000 (measured on 2026-12-29), collecting 1e7 rows of 4 columns
#' (280 MB in R) took 75.2 ms, and 1e6 rows (28 MB) took 7.04 ms. At 1e7 rows
#' most of that time is R getting fresh memory from the system for the 280 MB
#' result, not the copy from the GPU. Uploading the same 1e7 rows with
#' `tbl_gpu()` took 38.4 ms. Your card, driver and table will
#' differ. `vignette("performance", package = "cuplyr")` gives the method and
#' the other timings.
#'
#' These times were measured without 2 MB memory pages (large blocks that Linux
#' can hand out faster). `collect()` is faster where Linux gives such pages to
#' every program (its `enabled` setting is `always`), or where its `defrag`
#' setting is `defer` and `collect()` asks for them: the same 1e7 rows took
#' 40.9 ms with `defer` (measured on 2026-12-29 on the same machine).
#' `collect()` also asks for them where `defrag` is `never`, which we did not
#' measure. Both settings are files in `/sys/kernel/mm/transparent_hugepage/`,
#' and the word in square brackets is the one in use. With any other `defrag`
#' setting, the usual `madvise` included, `collect()` doesn't ask, because
#' asking could make the system stop to clear space. Factors, and date-times in
#' a time zone other than UTC, gain less from these pages, because R copies them
#' once more. Text columns gain nothing.
#'
#' A text column whose values repeat is collected faster, because R makes each
#' distinct string once. That goes for columns of 50,000 rows or more in which
#' at most about 70% of the values (not counting `NA`) differ. Other text
#' columns, and the levels of a factor, don't gain.
#'
#' After its first large transfer with `tbl_gpu()` or `collect()`, the R process
#' keeps up to 16 MiB of page-locked memory for the next one. A system that
#' can't provide page-locked memory still transfers, through ordinary memory and
#' more slowly.
#'
#' @seealso
#' \code{\link{tbl_gpu}} for creating GPU tables,
#' \code{\link{filter.tbl_gpu}}, \code{\link{select.tbl_gpu}} for reducing data
#'
#' @export
#' @importFrom dplyr collect
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#'
#' # Process on GPU, then collect
#' result <- gpu_mtcars |>
#'   filter(mpg > 20) |>
#'   mutate(kpl = mpg * 0.425) |>
#'   select(mpg, kpl, hp) |>
#'   collect()
#'
#' # the result is a regular R data frame
#' class(result)
#' print(result)
collect.tbl_gpu <- function(x, ..., n = Inf) {
  if (...length() > 0L) rlang::check_dots_empty()
  # (checked before any plan runs)
  if (!identical(n, Inf)) {
    n <- check_collect_n(n)
    x <- collect_head(x, n)
  }
  out <- collect_frame(x)

  # dplyr itself builds the rowwise_df, from a tibble even when the table was
  # uploaded from a plain data.frame, so it is identical to dplyr's
  if (is_rowwise_gpu(x)) {
    out <- with_frame_attrs(tibble::as_tibble(out), frame_attrs(x))
    return(dplyr::rowwise(out, dplyr::all_of(set_intersect(x$groups, names(out)))))
  }

  # A grouped table comes back grouped, with the same `.drop`
  groups <- set_intersect(x$groups, names(out))
  if (length(groups) > 0L) {
    drop <- isTRUE(x$group_drop %||% TRUE)
    keys <- fixed_keys_of(x)
    out <- if (is.null(keys)) {
      dplyr::grouped_df(out, groups, drop = drop)
    } else {
      with_fixed_groups(out, keys, drop)
    }
  }
  restore_frame_meta(out, x)
}

# `n` of collect() as dbplyr's head() reads it: one number >= 0, truncated. An
# error naming `collect()` and `n` otherwise (NA included).
check_collect_n <- function(n, call = rlang::caller_env()) {
  if (!is.numeric(n) || length(n) != 1L || is.na(n) || n < 0) {
    rlang::abort("`n` must be a non-negative integer.", call = call)
  }
  trunc(n)
}

# collect(n = ): `head(x, n)`, as dbplyr's collect() collects head(x, n). The
# first `n` rows of the whole result (not per group), planned as a lazy limit so
# the GPU cuts them, and an `arrange()` before it becomes a top-k, before
# anything is copied. The rows kept are regrouped and keep their element names.
collect_head <- function(x, n) {
  if (length(current_schema(x)$names) == 0L) {
    # (the row count of a zero-column table lives on the R side)
    if (!is.null(x[["nrow"]])) x[["nrow"]] <- min(x[["nrow"]], n)
    return(x)
  }
  # (a table holds at most .Machine$integer.max rows)
  n <- min(n, .Machine$integer.max)
  ca <- .subset2(x, "col_attrs")
  if (is.null(ca) || !col_names_move(x)) {
    return(utils::head(as_lazy(x), n))
  }
  # Element names would send the slice to its CPU route. The first `n` rows have
  # the first `n` names, so the GPU cuts the rows without them and the names are
  # cut here.
  out <- utils::head(as_lazy(set_tbl_gpu_field(x, "col_attrs", col_attrs_without_names(ca))), n)
  kept <- .subset2(out, "col_attrs")
  for (nm in names(ca)) {
    row_names <- .subset2(ca[[nm]], "names")
    if (!is.null(row_names)) kept[[nm]] <- c(kept[[nm]], list(names = utils::head(row_names, n)))
  }
  set_tbl_gpu_field(out, "col_attrs", kept)
}

# The data-frame attributes and the bare data.frame class of the input table `x`
# put back on a collected frame, as dplyr's verbs carry them
restore_frame_meta <- function(frame, x) {
  frame <- with_frame_attrs(frame, frame_attrs(x))
  # a stale flag must never strip a grouped_df's (or rowwise_df's) class
  if (isTRUE(.subset2(x, "bare_df")) && length(.subset2(x, "groups")) == 0L &&
      !is_rowwise_gpu(x)) {
    class(frame) <- "data.frame"
  }
  frame
}

# restore_frame_meta() for as_tibble()/as.data.frame(): a grouped table loses its
# attributes there, as in as_tibble.grouped_df()
ungrouped_frame_meta <- function(frame, x) {
  if (length(.subset2(x, "groups")) > 0L || is_rowwise_gpu(x)) frame else restore_frame_meta(frame, x)
}

# The data of a tbl_gpu as an UNGROUPED tibble, for every internal caller that
# needs the rows. collect() adds the group structure.
collect_frame <- function(x, call = rlang::caller_env()) {
  if (is_tbl_gpu(x) && identical(.subset2(x, "exec_mode"), "lazy") && has_pending_ops(x)) {
    plan <- compute_plan(x)
    ptr <- plan$ptr
    final_schema <- plan$schema
  } else {
    ptr <- .subset2(x, "ptr")
    final_schema <- .subset2(x, "schema")
  }

  if (is.null(ptr)) {
    stop("Cannot collect: GPU table pointer is NULL.\n",
         "The table may have been garbage collected or never materialized.",
         call. = FALSE)
  }

  if (length(final_schema$names) == 0L) {
    # Zero-column table: the row count lives on the R side (new_tbl_gpu()). cudf
    # would say 0, so a missing count is an error.
    if (is.null(x[["nrow"]])) {
      stop("Cannot collect: this tbl_gpu has no columns and its row count ",
           "is unknown.", call. = FALSE)
    }
    return(tibble::tibble(.rows = x[["nrow"]]))
  }

  df <- wrap_gpu_call("collect", gpu_collect(ptr, final_schema$names))
  df <- raise_collect_issues(df, final_schema, call = call)
  finish_collected_frame(df, final_schema, x[["unspecified"]], .subset2(x, "col_attrs"))
}

# What gpu_collect() or gpu_head() hands back (a list of R vectors) as the tibble
# collect() returns. The one place collect() and the print/glimpse previews get
# their R types from.
finish_collected_frame <- function(df, final_schema, unspecified = NULL, col_attrs = NULL) {
  # "minimal": relocate()/rename() can duplicate names
  result <- tibble::as_tibble(df, .name_repair = "minimal")

  # Factor columns
  if (!is.null(final_schema$factor_levels) &&
        (anyDuplicated(final_schema$names) > 0L || any(final_schema$names == ""))) {
    # duplicated or blank names: by position, and only the columns that are factors
    by_pos <- levels_by_position(final_schema)
    for (i in which(!vapply(by_pos, is.null, logical(1)))) {
      lvls <- by_pos[[i]]
      result[[i]] <- factor_from_codes(result[[i]], lvls)
    }
  } else if (!is.null(final_schema$factor_levels)) {
    for (col_name in names(final_schema$factor_levels)) {
      if (col_name %in% names(result)) {
        lvls <- final_schema$factor_levels[[col_name]]
        result[[col_name]] <- factor_from_codes(result[[col_name]], lvls)
      }
    }
  }

  # POSIXct columns come back from the GPU as UTC
  result <- restore_tz(result, final_schema)

  # Columns that were vctrs::unspecified() at upload and only went through verbs
  # that keep it: all NA by construction
  for (nm in unspecified) {
    col <- result[[nm]]
    if (is.logical(col) && all(is.na(col))) {
      result[[nm]] <- vctrs::unspecified(length(col))
    }
  }

  result <- int64_columns_to_r(result, final_schema)

  # element names, extra attributes and one-column matrices
  if (!is.null(col_attrs)) {
    result <- col_attrs_restore(result, col_attrs)
  }

  result
}

# The conditions of a collect. The C++ collect marks what it could not hold with
# attributes on the column list: `cuplyr_unholdable` (1-based columns that came
# back NULL) is an error, `cuplyr_lossy` (columns whose values were rounded) one
# warning naming all of them. Previews never come through here.
raise_collect_issues <- function(df, schema, call = rlang::caller_env()) {
  bad <- attr(df, "cuplyr_unholdable", exact = TRUE)
  lossy <- attr(df, "cuplyr_lossy", exact = TRUE)
  if (is.null(bad) && is.null(lossy)) {
    return(df)
  }
  if (!is.null(bad)) {
    abort_unsupported_gpu_type(names(df)[[bad[[1L]]]], unname(schema$types)[[bad[[1L]]]], call = call)
  }
  attr(df, "cuplyr_lossy") <- NULL
  cols <- paste0("`", names(df)[lossy], "`", collapse = ", ")
  warning(structure(
    class = c("cuplyr_warning_collect_precision", "warning", "condition"),
    list(message = paste0(
      "Column", if (length(lossy) > 1L) "s", " ", cols,
      " cannot be held exactly in R and ", if (length(lossy) > 1L) "were" else "was",
      " rounded to the nearest double (a double keeps 15 significant decimal digits ",
      "and whole numbers up to 2^53; POSIXct keeps microseconds)."
    ), call = NULL)
  ))
  df
}

abort_unsupported_gpu_type <- function(column, type, call = rlang::caller_env()) {
  rlang::abort(
    c(paste0("Can't collect column `", column, "` of GPU type ", type, " to R."),
      x = unholdable_reason(type)),
    class = "cuplyr_error_unsupported_gpu_type",
    call = call
  )
}

unholdable_reason <- function(type) {
  switch(type,
    UINT64 = "It holds a value past INT64_MAX (9223372036854775807), which R cannot represent without wrapping.",
    DECIMAL32 = , DECIMAL64 = , DECIMAL128 = "It holds a value beyond the range of a double.",
    DICTIONARY32 = "Only a dictionary with string keys can be collected.",
    LIST = , STRUCT = "Nested columns have no R equivalent yet.",
    "R has no equivalent of this type."
  )
}

# INT64 is integer64. The C++ collect hands back every physical INT64 column as
# integer64; without bit64 that class has no methods, so such a column becomes a
# double, with one warning naming the columns that hold a value past 2^53. A
# physical INT64 under another schema type is a producer bug, returned as a double
# so it is not mistaken for integer64.
int64_columns_to_r <- function(result, schema) {
  is64 <- vapply(result, inherits, logical(1), what = "integer64", USE.NAMES = FALSE)
  if (!any(is64)) {
    return(result)
  }
  types <- unname(schema$types)
  is_int64 <- types == "INT64" | types == "UINT64"  # UINT64 arrives as integer64 bits too
  keep <- is64 & is_int64 & bit64_available()
  big <- character()
  for (j in which(is64 & !keep)) {
    vals <- int64_bits_to_double(unclass(result[[j]]))
    if (is_int64[j] && isTRUE(attr(vals, "beyond_2_53"))) {
      big <- c(big, names(result)[j])
    }
    attr(vals, "beyond_2_53") <- NULL
    result[[j]] <- vals
  }
  if (length(big) > 0L) {
    warning(structure(
      class = c("cuplyr_warning_int64_precision", "warning", "condition"),
      list(message = paste0(
        "INT64/UINT64 column", if (length(big) > 1L) "s", " ",
        paste0("`", big, "`", collapse = ", "),
        " hold", if (length(big) == 1L) "s",
        " values beyond 2^53 that a double cannot store exactly. ",
        "Install bit64 to collect them as integer64."
      ), call = NULL)
    ))
  }
  result
}

#' Summarise a GPU table
#'
#' `summary()` collects the whole table (running any pending lazy operations)
#' once and returns `summary()` of the collected table. Like
#' [as.data.frame()][tbl_gpu-coerce], it hands back a host object, so it is not
#' reported as a CPU fallback.
#'
#' @param object A `tbl_gpu` object.
#' @param ... Passed on to `summary()` of the collected table.
#' @return What `summary()` returns for a data frame: a `table`.
#' @name summary.tbl_gpu
#' @export
#'
#' @examplesIf has_gpu()
#' gpu_df <- tbl_gpu(data.frame(x = c(1, 2, 3, 4), y = c(10, 20, 30, 40)))
#' summary(gpu_df)
summary.tbl_gpu <- function(object, ...) {
  summary(dplyr::collect(object), ...)
}

#' Coerce a GPU table to a base data frame, tibble, list or matrix
#'
#' These collect the table (running any pending lazy operations) and coerce
#' the result as the corresponding method for a tibble does: groups are dropped
#' (as for a `grouped_df`), and [as.list()] gives a plain named list of the
#' columns, so `lapply()`/`sapply()` over a `tbl_gpu` iterate the columns.
#'
#' @param x A `tbl_gpu` object.
#' @param row.names,optional Passed to [base::as.data.frame()].
#' @param ... Passed on to the tibble/data frame method.
#' @return A `data.frame`, `tibble`, `list` or `matrix`.
#' @name tbl_gpu-coerce
#' @export
#'
#' @examplesIf has_gpu()
#' gpu_df <- tbl_gpu(data.frame(x = 1:3, y = c(2.5, 3.5, 4.5)))
#' as.data.frame(gpu_df)
#' tibble::as_tibble(gpu_df)
#' as.list(gpu_df)
#' as.matrix(gpu_df)
as.data.frame.tbl_gpu <- function(x, row.names = NULL, optional = FALSE, ...) {
  as.data.frame(ungrouped_frame_meta(collect_frame(x), x), row.names = row.names,
                optional = optional, ...)
}

#' @rdname tbl_gpu-coerce
#' @export
#' @importFrom tibble as_tibble
as_tibble.tbl_gpu <- function(x, ...) {
  tibble::as_tibble(ungrouped_frame_meta(collect_frame(x), x), ...)
}

#' @rdname tbl_gpu-coerce
#' @export
as.list.tbl_gpu <- function(x, ...) {
  as.list(collect_frame(x), ...)
}

#' @rdname tbl_gpu-coerce
#' @export
as.matrix.tbl_gpu <- function(x, ...) {
  as.matrix(collect_frame(x), ...)
}

# A factor from 1-based codes and the schema's levels (with their `ordered`
# attribute). Built from the codes, not by matching labels, so an explicit NA
# level (addNA()) keeps its own code; an out-of-range code is NA.
factor_from_codes <- function(codes, lvls) {
  # one pass in C++ (the range check, the copy and the attributes)
  factor_from_codes_cpp(as.integer(codes), as.vector(lvls), isTRUE(attr(lvls, "ordered")))
}
