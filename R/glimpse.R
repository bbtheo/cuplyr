#' Get a glimpse of a GPU table's structure
#'
#' Prints a compact summary of a `tbl_gpu`'s structure -- row/column counts,
#' grouping (if any), and each column's type with a preview of its first
#' few values -- as `dplyr::glimpse()` does.
#'
#' @param x A `tbl_gpu` object created by [tbl_gpu()].
#' @param width Output width, which must be finite. By default the option
#'   `pillar.width`, `tibble.width` or `dplyr.width` when finite, else
#'   `getOption("width")`, as for a tibble.
#' @param ... Ignored (present for generic compatibility with
#'   `dplyr::glimpse()`).
#'
#' @return `x`, invisibly. Like `dplyr::glimpse()`, this is a
#'   side-effecting print method: it never transforms `.data`, so there is
#'   nothing to re-upload.
#'
#' @details
#' `glimpse()` never collects the whole table to R. The preview values come
#' from a small sample of the first rows, copied from the GPU as
#' `print.tbl_gpu()` does, and the row and column counts and types come from
#' the table's metadata.
#'
#' A lazy table with pending operations runs its plan once for the preview
#' (the result is freed when `glimpse()` returns; the table itself is
#' unchanged), and one extra line starting `Lazy:` follows `Columns:`. If the
#' plan fails (an error, out of GPU memory), `glimpse()` prints `Rows: ??`, the
#' `Lazy:` line, the message and the stored schema instead of raising. A plan
#' over a parquet file that does more than select or rename columns is not
#' run for the preview.
#'
#' The lines are those of `dplyr::glimpse()` on the collected tibble: type
#' labels, number formatting, quoting and truncation are pillar's, computed from
#' the first `width / 3` rows, and the `Groups:` line counts the groups as the
#' header of a printed table does.
#'
#' @export
#' @importFrom dplyr glimpse
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' tbl_gpu(mtcars) |> glimpse()
glimpse.tbl_gpu <- function(x, width = NULL, ...) {
  if (!is.null(width) && !is.finite(width)) {
    rlang::abort("`width` must be finite.")
  }
  # (a stale colour setting would style the lines of an earlier option)
  refresh_pillar_colours()
  width <- body_width(width)
  rows <- as.integer(width / 3)

  # As in format.tbl_gpu(): the plan runs once and nothing is kept
  lazy_line <- NULL
  materialized <- x
  scan_rows <- NULL
  if (has_pending_ops(x)) {
    n_ops <- ast_count_ops(.subset2(x, "lazy_ops"))
    steps <- paste0("Lazy: ", n_ops, " pending step", if (n_ops != 1L) "s")
    lazy_line <- paste0(steps, " ran for this preview; nothing is kept\n")
    kind <- scan_plan_kind(x)
    # NULL: a plan over a file that is not run for a preview (it does more than
    # select or rename, or the file's first row groups are large)
    res <- tryCatch(
      if (identical(kind, "projection")) {
        preview <- scan_preview_table(x, rows)
        if (!is.null(preview)) {
          scan_rows <- scan_footer_nrow(x)
        }
        preview
      } else if (!identical(kind, "other")) {
        compute(x)
      },
      error = function(e) e
    )
    if (is.null(res)) {
      glimpse_lazy_failure(x, NULL, paste0(steps, " over a file; not run for this preview\n"))
      return(invisible(x))
    }
    if (inherits(res, "error")) {
      glimpse_lazy_failure(x, res, lazy_line)
      return(invisible(x))
    }
    materialized <- res
  }

  # Everything that reads the data comes before the first line is written. A table
  # whose data is gone (restored from disk) shows the message in place of the rows.
  shown <- tryCatch(
    list(
      dims = dim(materialized),
      grouping = tbl_sum(materialized)[-1L],
      body = glimpse_body_lines(preview_frame(materialized, rows), width)
    ),
    error = function(e) e
  )
  if (inherits(shown, "error")) {
    if (!is_table_gone(shown)) stop(shown)
    glimpse_lazy_failure(x, table_gone_condition(), lazy_line, failed = "")
    return(invisible(x))
  }
  dims <- shown$dims
  if (!is.null(scan_rows)) dims[1L] <- scan_rows

  cat("Rows: ", if (is.na(dims[1])) "??" else count_label(dims[1]), "\n", sep = "")
  cat("Columns: ", count_label(dims[2]), "\n", sep = "")
  cat(lazy_line)

  if (length(shown$grouping) > 0L) {
    cat(names(shown$grouping), ": ", shown$grouping, "\n", sep = "")
  }

  writeLines(shown$body)
  invisible(x)
}

# glimpse() of a lazy table whose plan failed or was not run: unknown rows, the
# stored schema, and the condition's message
glimpse_lazy_failure <- function(x, err, lazy_line, failed = "Plan failed: ") {
  schema <- .subset2(x, "schema")
  col_names <- display_names(schema$names)
  cat("Rows: ??\n")
  cat("Columns: ", count_label(length(col_names)), "\n", sep = "")
  cat(lazy_line)
  if (!is.null(err)) {
    msg <- strsplit(conditionMessage(err), "\n", fixed = TRUE)[[1L]]
    cat(paste0(c(failed, rep("  ", max(length(msg), 1L) - 1L)), msg), sep = "\n")
  }
  grouping <- lazy_grouping_sum(x)
  if (length(grouping) > 0L) {
    cat(names(grouping), ": ", grouping, "\n", sep = "")
  }
  max_name_width <- max(nchar(col_names), 1)
  abbr <- schema_type_abbr(schema, x[["unspecified"]])
  for (i in seq_along(col_names)) {
    cat("$ ", format(col_names[i], width = max_name_width), " <",
        abbr[i], ">\n", sep = "")
  }
}
