#' Create a GPU table: a data frame in GPU memory
#'
#' `tbl_gpu()` copies an R data frame to GPU memory and returns a
#' `tbl_gpu`, cuplyr's GPU table. You work with it as with a tibble: pipe it
#' through dplyr verbs such as `filter()`, `mutate()`, `summarise()` or
#' `left_join()`, which run on the GPU, and bring the result back to R with
#' `collect()`.
#'
#' @param data A data frame or tibble to transfer to GPU memory. Supported
#'   column types are double, integer, `bit64::integer64`, character,
#'   logical, factor, `Date` and `POSIXct` (see "Column types" below).
#' @param ... Must be empty. `lazy` has to be named; a misspelled or unnamed
#'   argument is an error. `tbl_gpu()` takes data frames only: for a matrix or a
#'   list use [as_tbl_gpu()].
#' @param lazy Logical or character. Controls execution mode:
#'   \itemize{
#'     \item `TRUE` or `"lazy"` - Operations are deferred until collect()/compute()
#'     \item `FALSE` or `"eager"` - Operations execute immediately
#'     \item `NULL` (default) - Use the session option, then the environment
#'       variable, then the package default, which is lazy
#'   }
#'   The default can be changed with `options(cuplyr.exec_mode = "eager")` or
#'   the environment variable `CUPLYR_EXEC_MODE=eager`; the argument beats
#'   the option, which beats the variable. An invalid option value warns once
#'   and the default is used. All options are listed on [cuplyr-options].
#'
#' @return A GPU table: an object of class `tbl_gpu` that holds the data in GPU
#'   memory and works with dplyr verbs. Use `collect()` to get a tibble back.
#'
#' @details
#' The data is copied to GPU memory as soon as `tbl_gpu()` is called (also
#' in lazy mode; only the verbs are deferred). The GPU memory is freed when
#' the R object is garbage collected.
#'
#' ## Working with a GPU table
#' A `tbl_gpu` works with the dplyr verbs. What the GPU can't do, dplyr does on
#' the CPU, and the result comes back to the GPU as a `tbl_gpu` (see
#' [cuplyr-fallback] to be told when that happens).
#' \itemize{
#'   \item [collect()][collect.tbl_gpu] runs the pending steps and brings the
#'     result back to R as a tibble (a plain `data.frame` if you uploaded
#'     one).
#'   \item [compute()][compute.tbl_gpu] runs the pending steps and keeps the
#'     result on the GPU, as a `tbl_gpu` with nothing pending: use it for a
#'     result you use more than once.
#'   \item [explain()][explain.tbl_gpu] and [show_query()][show_query.tbl_gpu]
#'     print the pending plan, one dplyr call per step, without running it.
#'   \item `print()` and `glimpse()` show the dimensions, the column types
#'     and the first rows.
#' }
#'
#' Some base and tidyr calls have no GPU route and no CPU fallback. tidyr verbs
#' such as `pivot_longer()`, `drop_na()` and `unite()` stop with an error that
#' says to `collect()` first. For some, such as `drop_na()` and `unite()`, it
#' also names the dplyr verb that does the same job on the GPU. tidyr's
#' functions that are not generics, such as `separate_wider_delim()`, give
#' tidyr's own "must be a data frame" error. `duplicated()`, `anyDuplicated()`,
#' `unlist()` and `str()` stop with an error and a hint (`distinct()`,
#' `pull()`, `glimpse()`). The errors for the tidyr verbs and for these four
#' base functions all inherit from `cuplyr_error_unsupported_generic`.
#'
#' [summary()][summary.tbl_gpu] is different: it collects the whole table and
#' summarises the result.
#'
#' ## Lazy and eager execution
#' A `tbl_gpu` is lazy by default: each verb adds a step to a plan, and the
#' GPU does the work when a result is needed: `collect()`, `compute()`,
#' printing, `nrow()`/`dim()`, `pull()` or `$`. A few steps need the result
#' of the pending plan as soon as they are called, and run it then, on the
#' GPU (see "Plan breaks" in [cuplyr-fallback]). Before a plan runs,
#' cuplyr optimizes it: columns no later step
#' reads are dropped early, consecutive `mutate()` calls are combined,
#' `filter()` conditions move closer to the data (below a `mutate()` they
#' don't depend on, or into an input of a join when that can't change the
#' join's result, errors or warnings: dplyr's `relationship` and `unmatched`
#' checks of the join keys are still made on the inputs as they were before
#' the move), and of several `filter()` calls in a row the cheaper conditions
#' run first.
#'
#' Errors in a verb's arguments (a missing column, a type error) are still
#' raised when the verb is called. Printing a lazy table with pending
#' operations (or calling `glimpse()` on it) runs the plan to show its first
#' rows, under a `# A tbl_gpu [lazy]:` header; the table itself is unchanged and
#' nothing is kept, so printing it twice runs the plan twice (`compute()` it
#' first to look at it repeatedly). If the plan fails (an error, out of GPU
#' memory), the print shows the schema and the message instead of raising.
#'
#' In eager mode (`tbl_gpu(df, lazy = FALSE)`), each dplyr verb runs on the
#' GPU at once. This is simple but can lead to unnecessary intermediate
#' allocations. `options(cuplyr.exec_mode = "eager")` (or the environment
#' variable `CUPLYR_EXEC_MODE=eager`) makes every new `tbl_gpu` eager, and
#' [as_eager()] and [as_lazy()] switch one table.
#'
#' For measured timings and memory use of the two modes, see
#' `vignette("performance", package = "cuplyr")`.
#'
#' ## Column types
#' Each R column type is stored as a GPU type, the type the table's schema
#' shows:
#' \itemize{
#'   \item `numeric` (double) -> FLOAT64
#'   \item `integer` -> INT32
#'   \item `bit64::integer64` -> INT64, exact. `collect()` gives a
#'     `bit64::integer64` back (a double, with a warning past 2^53, when
#'     bit64 is not installed).
#'   \item `character` -> STRING
#'   \item `logical` -> BOOL8
#'   \item `factor` (ordered too) -> DICTIONARY32: the integer codes are on
#'     the GPU and the levels stay in R, so `collect()` gives the factor back
#'     with the same levels.
#'   \item `Date` -> TIMESTAMP_DAYS
#'   \item `POSIXct` -> TIMESTAMP_MICROSECONDS, the instant in UTC on the
#'     GPU with the time zone kept alongside, so `collect()` gives the same
#'     zone back.
#' }
#'
#' A `vctrs::unspecified()` column (all `NA`, no type yet) is stored as BOOL8.
#' It collects back as `vctrs::unspecified()` through most verbs, as in dplyr:
#' `select()`, `rename()`, `relocate()`, `mutate()` (a copy of it too),
#' `filter()`, `arrange()`, `group_by()`, `slice()`, `slice_min()`/`slice_max()`
#' and `semi_join()`/`anti_join()`. `distinct()`, a mutating join (`left_join()`
#' and the others) and `vctrs::vec_slice()` return it as a plain logical
#' column, where dplyr keeps `vctrs::unspecified()`.
#' An all-`NA` logical or unspecified column joins a string, `Date`, `POSIXct`
#' or factor key, as in dplyr: a merged key takes that key's type; with
#' `keep = TRUE`, in a non-equi condition and in `semi_join()`/`anti_join()`
#' each key column keeps its own type. A logical key with a value in it
#' errors. In `bind_rows()` and the set operations an unspecified column takes
#' the type of the character, factor, `Date` or `POSIXct` column it meets.
#'
#' A matrix column with more than one column (or more than two dimensions), a
#' list column, a data frame column and a complex or raw column have no GPU
#' form: `tbl_gpu()` raises `cuplyr_error_unsupported_class` naming the column.
#' A verb that ran on the CPU and returned a matrix or array raises
#' `cuplyr_error_unsupported_result_class` the same way; one that returned a
#' list or data frame column hands back a plain tibble.
#'
#' ## Saving a tbl_gpu
#'
#' The data of a `tbl_gpu` lives in GPU memory of the R session that made it, so
#' it can't be saved or sent to another process. `saveRDS()`, `save()` and
#' `serialize()` (and with them `targets`, and `future` or `parallel` workers)
#' keep the table's R side only: after `readRDS()`, `load()` or `unserialize()`
#' the table still has its names and schema, but its GPU data is gone. Every use
#' of the data (a verb, `collect()`, `dim()`, `nrow()`, a join, ..., and
#' `compute()` of a lazy plan) then raises the error
#' `cuplyr_error_table_invalid`, whose message says so; `print()` and
#' `glimpse()` show the message in place of the rows, and [gpu_object_info()]
#' reports `pointer_valid = FALSE`. `collect()` the table before saving or
#' sending it, and call `tbl_gpu()` on the data frame where it is needed. This
#' is what a PSOCK worker (`parallel::makeCluster()`) or a `future::multisession`
#' worker gets. A forked worker (`parallel::mclapply()`, `future::multicore`)
#' can't use the GPU either, and a `tbl_gpu` it returns comes back serialized.
#'
#' A lazy table that reads a parquet or CSV file ([read_parquet_gpu()],
#' [read_csv_gpu()]) holds no GPU data until it runs. It survives saving and
#' restoring, with the steps added to it, and collects as before, as long as no
#' step joins or binds an in-memory `tbl_gpu` and the file is still there.
#'
#' ## Dates and times the GPU can't hold
#'
#' A GPU `Date` holds whole days in an int32 and a `POSIXct` holds int64
#' microseconds. A value that doesn't fit becomes `NA` when it is uploaded, with
#' a warning:
#' \itemize{
#'   \item `cuplyr_warning_infinite_timestamp`: `Inf` or `-Inf`.
#'   \item `cuplyr_warning_timestamp_out_of_range`: a finite value beyond about
#'     5.8 million years either side of 1970 (`Date`) or 292,000 years
#'     (`POSIXct`).
#' }
#' Both also inherit `cuplyr_warning_timestamp_unrepresentable`, so one handler
#' covers both. An upload raises at most one warning per class, listing every
#' affected column with its count, e.g. `` `d` (2 values), `t` (1 value) ``.
#' `NA` and `NaN` are ordinary missing values and never warn. The same applies
#' to every other way values reach the GPU: `copy = TRUE` joins,
#' `bind_rows()`, `$<-`, a constant in `mutate()`, and the result of a verb
#' that ran on the CPU. A fractional `Date` is floored with its own warning,
#' `cuplyr_warning_fractional_date`.
#'
#' @seealso
#' \code{\link{collect.tbl_gpu}} to transfer data back to R,
#' \code{\link{compute.tbl_gpu}} to execute and keep on GPU,
#' \code{\link{explain.tbl_gpu}} and \code{\link{show_query.tbl_gpu}} to see
#' the plan,
#' \code{\link{filter.tbl_gpu}}, \code{\link{mutate.tbl_gpu}},
#' \code{\link{select.tbl_gpu}} for data manipulation,
#' \code{\link{tbl_gpu-rbind}} for binding tables with
#' \code{dplyr::bind_rows()} and \code{dplyr::bind_cols()}
#'
#' @export
#' @examplesIf has_gpu()
#' library(dplyr)
#' # Transfer mtcars to GPU (lazy by default)
#' gpu_mtcars <- tbl_gpu(mtcars)
#' print(gpu_mtcars)
#'
#' # Operations are deferred until collect()
#' result <- tbl_gpu(mtcars) |>
#'   filter(mpg > 20) |>
#'   mutate(kpl = mpg * 0.425) |>
#'   collect()
#'
#' # Eager mode: each verb runs at once
#' eager_tbl <- tbl_gpu(mtcars, lazy = FALSE)
#'
#' # Or make every new table eager:
#' # options(cuplyr.exec_mode = "eager")
tbl_gpu <- function(data, ..., lazy = NULL) {
  UseMethod("tbl_gpu")
}

# With libcudf's large strings disabled (LIBCUDF_LARGE_STRINGS_ENABLED not "1"), a
# column whose characters reach the INT64-offsets threshold can't be stored: refuse
# it before df_to_gpu() allocates the columns ahead of it.
check_string_columns_fit <- function(upload) {
  limit <- large_strings_limit_if_disabled()
  if (limit < 0) return(invisible())
  hit <- first_string_column_over(upload, limit)
  if (is.null(hit)) return(invisible())
  env <- Sys.getenv("LIBCUDF_LARGE_STRINGS_THRESHOLD", unset = NA)
  rlang::abort(
    c(sprintf(
        "Column `%s` holds %s bytes of characters, at or above libcudf's large-strings threshold (%s bytes%s), and large strings are disabled (LIBCUDF_LARGE_STRINGS_ENABLED=\"%s\").",
        names(upload)[hit$index], format(hit$bytes, scientific = FALSE, big.mark = ""),
        format(limit, scientific = FALSE),
        if (is.na(env)) "" else paste0("; LIBCUDF_LARGE_STRINGS_THRESHOLD=\"", env, "\""),
        Sys.getenv("LIBCUDF_LARGE_STRINGS_ENABLED")),
      i = "Unset LIBCUDF_LARGE_STRINGS_ENABLED or set it to \"1\" to upload it with 64-bit string offsets."),
    class = "cuplyr_error_string_too_large", call = NULL
  )
}

# `tbl_gpu()` takes only `data` and `lazy`: anything else in `...` is an error of
# the user's call (`call`, the function's own environment), with a reminder that
# `lazy` has to be named when an unnamed argument came along.
check_tbl_gpu_dots <- function(..., call) {
  unnamed <- !all(nzchar(...names() %||% character(...length())))
  tryCatch(
    rlang::check_dots_empty(call = call),
    rlib_error_dots_nonempty = function(e) {
      if (!unnamed) rlang::cnd_signal(e)
      e$footer <- c(e$footer, i = "`lazy` has to be named: `lazy = TRUE` or `lazy = FALSE`.")
      rlang::cnd_signal(e)
    }
  )
  invisible()
}

#' @rdname tbl_gpu
#' @export
tbl_gpu.default <- function(data, ..., lazy = NULL) {
  rlang::abort(
    c("`data` must be a data frame.",
      x = paste0("It is of class `", class(data)[[1L]], "`."),
      i = "Use `as_tbl_gpu()` to upload a matrix, a list or another object a tibble can be made from."),
    call = rlang::current_env()
  )
}

#' @rdname tbl_gpu
#' @export
tbl_gpu.data.frame <- function(data, ..., lazy = NULL) {
  if (...length() > 0L) check_tbl_gpu_dots(..., call = rlang::current_env())
  # A rowwise_df uploads ungrouped, its rowwise vars as the `$groups` of a table
  # flagged `$rowwise` (see new_tbl_gpu()).
  orig <- data
  is_rowwise <- inherits(data, "rowwise_df")
  if (is_rowwise) {
    data <- dplyr::ungroup(data)
  }
  # `vctrs::unspecified()` columns (all NA) upload as plain logical; their names
  # ride on the table (`$unspecified`) so collect() can give the class back.
  unspec <- vapply(data, inherits, logical(1), what = "vctrs_unspecified")
  unspec_names <- NULL
  if (any(unspec)) {
    for (j in which(unspec)) data[[j]] <- rep(NA, nrow(data))
    unspec_names <- set_diff(names(data)[unspec], names(data)[duplicated(names(data))])
  }
  # Raised before wrap_gpu_call() so it is not reworded as a device-memory error.
  check_supported_column_classes(data)
  # Integer-backed Date/POSIXct must reach the C++ upload as doubles.
  # Assign only where a column changes: on a grouped_df every `[[<-` regroups.
  upload <- data
  for (j in seq_along(upload)) {
    col <- upload[[j]]
    if (is.integer(col) && (inherits(col, "Date") || inherits(col, "POSIXct"))) {
      upload[[j]] <- timestamp_as_double(col)
    }
  }
  check_string_columns_fit(upload)
  ptr <- wrap_gpu_call("tbl_gpu", df_to_gpu(upload))
  # The upload floors a fractional Date (the day R prints) and flags its column.
  frac <- attr(ptr, "fractional_dates")
  if (!is.null(frac)) {
    attr(ptr, "fractional_dates") <- NULL
    warn_fractional_dates(names(upload)[frac])
  }
  # Same for +-Inf and values beyond the GPU type's range, which became NA.
  warn_unrepresentable_timestamps(names(upload), ptr)
  ptr <- strip_timestamp_flags(ptr)

  factor_levels <- lapply(data, function(col) {
    if (is.factor(col)) {
      # UTF-8 like the strings on the GPU and the ones collect() returns.
      lvls <- enc2utf8(levels(col))
      # `ordered` rides on the level vector so every site that copies levels
      # carries it; collect() and the .drop expansion restore it.
      if (is.ordered(col)) attr(lvls, "ordered") <- TRUE
      lvls
    } else NULL
  })
  # By position: `data` may carry duplicated names.
  types <- vapply(data, gpu_type_from_r, character(1))
  # The instant is UTC on the GPU, the tzone is metadata.
  zones <- vapply(data, function(col) {
    if (inherits(col, "POSIXct")) tz_of_attr(col) else "UTC"
  }, character(1))
  schema <- list(
    names = names(data),
    types = types,
    factor_levels = levels_from_positions(names(data), unname(factor_levels)),
    tz = tz_from_positions(names(data), types, unname(zones))
  )

  exec_mode <- resolve_exec_mode(lazy)

  # A cudf table with no columns has no rows, so a zero-column data frame keeps
  # its row count on the R side (`$nrow`). A grouped_df uploads grouped, with its
  # `.drop`; the data frame's own attributes and a bare data.frame class ride on
  # the table.
  groups <- dplyr::group_vars(orig)
  out <- new_tbl_gpu(ptr = ptr, schema = schema, exec_mode = exec_mode,
                     groups = groups,
                     group_drop = if (length(groups) > 0L && !is_rowwise) dplyr::group_by_drop_default(orig) else TRUE,
                     nrow = if (ncol(data) == 0L) nrow(data) else NULL,
                     unspecified = unspec_names,
                     bare_df = identical(class(data), "data.frame"),
                     rowwise = is_rowwise,
                     col_attrs = col_attrs_extract(data))
  with_frame_attrs(out, frame_attrs(orig))
}

# Upload for the other side of a two-table verb (join y, set-op y, a non-first bind
# input). dplyr ignores y's grouping there, so a rowwise_df goes up ungrouped.
upload_other_side <- function(y, lazy = FALSE) {
  if (inherits(y, "rowwise_df")) y <- dplyr::ungroup(y)
  tbl_gpu(y, lazy = lazy)
}

# Data-frame attributes. dplyr_reconstruct() copies a template's attributes (all
# but names/row.names/class) onto a verb's result. On a tbl_gpu they are the
# object's own attributes, so that `attr(gt, "foo")` works as on a data frame
# (attr() has no S3 dispatch, a list field could never answer it). `groups` is the
# grouped_df structure, not a user attribute.
frame_attrs <- function(x) {
  a <- attributes(x)
  a[!names(a) %in% c("names", "row.names", "class", "groups")]
}

# `x` with the attributes `attrs` added (existing ones are replaced).
with_frame_attrs <- function(x, attrs) {
  for (nm in names(attrs)) {
    attr(x, nm) <- attrs[[nm]]
  }
  x
}

# `x` without its data-frame attributes (summarise() rebuilds the frame).
strip_frame_attrs <- function(x) {
  for (nm in names(frame_attrs(x))) {
    attr(x, nm) <- NULL
  }
  x
}

# What a verb result inherits from its input `from` (a tbl_gpu, or a data
# frame for the binds): its attributes, whether it is a bare data.frame, and
# whether it is grouped.
frame_meta <- function(from) {
  # A rowwise table counts as grouped here: dplyr_reconstruct.rowwise_df()
  # rebuilds with rowwise_df(), so it hands over nothing either.
  if (is_tbl_gpu(from)) {
    list(attrs = frame_attrs(from), bare = isTRUE(.subset2(from, "bare_df")),
         grouped = length(.subset2(from, "groups")) > 0L || is_rowwise_gpu(from))
  } else {
    list(attrs = frame_attrs(from), bare = identical(class(from), "data.frame"),
         grouped = dplyr::is_grouped_df(from) || inherits(from, "rowwise_df"))
  }
}

# Copy `from`'s attributes and bare class onto the verb result `out` verbatim, for
# verbs whose result dplyr leaves as is (compute(), group_by(), ...). `bare` is
# dropped when `out` is grouped.
copy_frame_meta <- function(out, from, attrs = TRUE, bare = TRUE) {
  meta <- frame_meta(from)
  if (attrs) {
    out <- with_frame_attrs(out, meta$attrs)
  }
  if (bare && meta$bare && length(.subset2(out, "groups")) == 0L && !is_rowwise_gpu(out)) {
    out <- set_tbl_gpu_field(out, "bare_df", TRUE)
  }
  out
}

# dplyr_reconstruct()'s rule for a verb's result: an UNGROUPED input hands over
# its attributes (unless `attrs = FALSE`: summarise() and tally() rebuild the
# frame) and its bare data.frame class; a GROUPED input hands over nothing, since
# dplyr_reconstruct.grouped_df() rebuilds with grouped_df().
carry_frame_meta <- function(out, from, attrs = TRUE) {
  # The usual table has only its names and class as attributes: all that is left to
  # hand over is the bare data.frame class.
  if (is_tbl_gpu(from) && identical(names(attributes(from)), c("names", "class"))) {
    if (isTRUE(.subset2(from, "bare_df")) && length(.subset2(from, "groups")) == 0L &&
        !is_rowwise_gpu(from) && length(.subset2(out, "groups")) == 0L && !is_rowwise_gpu(out)) {
      out <- set_tbl_gpu_field(out, "bare_df", TRUE)
    }
    return(out)
  }
  if (frame_meta(from)$grouped) {
    return(out)
  }
  copy_frame_meta(out, from, attrs = attrs)
}

# `out` with `from`'s attributes and class instead of its own: for results
# assembled from pieces that may carry other tables' attributes (set operations,
# column assignment). Same rule as carry_frame_meta().
reset_frame_meta <- function(out, from) {
  carry_frame_meta(set_tbl_gpu_field(strip_frame_attrs(out), "bare_df", NULL), from)
}

# The warning for Date columns `cols` floored to whole days: raised by the upload
# (so also for a CPU fallback's result) and by mutate()/transmute() when they build
# a column-free fractional Date constant natively (parse_mutate_dots()).
warn_fractional_dates <- function(cols) {
  if (length(cols) == 0L) {
    return(invisible())
  }
  rlang::warn(
    c(paste0(
      "Fractional Date column", if (length(cols) > 1L) "s", " ",
      paste0("`", cols, "`", collapse = ", "),
      " floored to whole days: a GPU Date holds whole days only."
    )),
    class = "cuplyr_warning_fractional_date"
  )
}

# The warnings for Date/POSIXct values the GPU type can't hold, which the upload
# turned into NA: one per class per upload, listing every affected column with its
# count. `ptr` carries the flags df_to_gpu() set; `col_names` are the user's output
# names (a constant uploaded under a temp name passes the real ones).
warn_unrepresentable_timestamps <- function(col_names, ptr) {
  warn_timestamp_counts(
    col_names,
    attr(ptr, "infinite_timestamps"), attr(attr(ptr, "infinite_timestamps"), "n"),
    attr(ptr, "out_of_range_timestamps"), attr(attr(ptr, "out_of_range_timestamps"), "n")
  )
}

# The warnings of warn_unrepresentable_timestamps() from the counts: `inf` and
# `oor` are the (1-based) indices into `col_names` of the columns with +-Inf /
# out-of-range values (`NULL` for none), `inf_n` and `oor_n` their counts.
warn_timestamp_counts <- function(col_names, inf, inf_n, oor, oor_n) {
  kinds <- list(
    list(idx = inf, n = inf_n, class = "cuplyr_warning_infinite_timestamp",
         msg = "A GPU Date or POSIXct cannot hold +-Inf: replaced with NA in "),
    list(idx = oor, n = oor_n, class = "cuplyr_warning_timestamp_out_of_range",
         msg = "A GPU Date holds int32 days and a POSIXct int64 microseconds: values beyond that were replaced with NA in ")
  )
  for (k in kinds) {
    if (is.null(k$idx)) next
    listed <- paste0("`", col_names[as.integer(k$idx)], "` (", format(k$n, scientific = FALSE, trim = TRUE),
                     ifelse(k$n == 1, " value)", " values)"), collapse = ", ")
    rlang::warn(
      paste0(k$msg, listed, "."),
      class = c(k$class, "cuplyr_warning_timestamp_unrepresentable")
    )
  }
  invisible()
}

# What the upload would change in a Date/POSIXct vector (the tests of
# date_to_gpu()/posixct_to_gpu() in the binding): `frac` (a Date with a fractional
# day in range, floored), and the counts `inf` (+-Inf) and `oor` (finite, beyond
# int32 days / int64 microseconds). NA and NaN are not lossy: they are NA on the
# GPU, as in R. A vector of another class loses nothing.
timestamp_vector_loss <- function(value) {
  none <- list(lossy = FALSE, frac = FALSE, inf = 0, oor = 0)
  is_date <- inherits(value, "Date")
  if (!is_date && !inherits(value, "POSIXct")) {
    return(none)
  }
  v <- as.double(unclass(value))
  if (is_date) {
    in_range <- !is.na(v) & v >= -2147483648 & v < 2147483648
  } else {
    s <- v * 1e6
    in_range <- !is.na(s) & s >= -9223372036854775808 & s < 9223372036854775808
  }
  inf <- sum(is.infinite(v))
  oor <- sum(!is.na(v) & !in_range) - inf
  frac <- is_date && any(in_range & v != floor(v))
  list(lossy = frac || inf > 0 || oor > 0, frac = frac, inf = inf, oor = oor)
}

# The warnings for the Date/POSIXct vector constants of a mutate()/transmute() call
# that the GPU can't hold exactly (the ones the upload gives, in the same order),
# raised once, when the call is made: lower_mutate() uploads the constants and mutes
# its own, so a lazy plan doesn't repeat them at every run. The caller checks
# `attr(expressions, "has_vec")` first. A vector staged by across() (`skip`: the
# temp names) is warned for under the user column the temp is copied to.
warn_vector_constant_timestamps <- function(expressions, skip = character()) {
  nms <- character()
  loss <- list()
  copy_of <- NULL
  for (e in expressions) {
    ir <- .subset2(e, "ir")
    if (!identical(.subset2(ir, "kind"), "vec")) next
    l <- .subset2(ir, "loss")
    if (is.null(l) || !l$lossy) next
    out <- .subset2(e, "output_col")
    if (out %in% skip) {
      # the first bare copy of the temp names the user's column
      if (is.null(copy_of)) {
        copy_of <- staged_copy_names(expressions, skip)
      }
      out <- copy_of[out]
      if (is.na(out)) next
    }
    nms <- c(nms, unname(out))
    loss[[length(loss) + 1L]] <- l
  }
  if (length(loss) == 0L) {
    return(invisible())
  }
  col <- function(field) vapply(loss, `[[`, numeric(1), field)
  idx <- function(counts) if (any(counts > 0)) structure(which(counts > 0), n = counts[counts > 0])
  warn_fractional_dates(nms[vapply(loss, `[[`, logical(1), "frac")])
  inf <- idx(col("inf"))
  oor <- idx(col("oor"))
  warn_timestamp_counts(nms, inf, attr(inf, "n"), oor, attr(oor, "n"))
  invisible()
}

# For each staged temp of a mutate()/transmute() (across() computes into temps
# and then copies them): the output column that is a bare copy of it, named by
# the temp. A temp nothing copies is `NA`.
staged_copy_names <- function(expressions, temps) {
  out <- stats::setNames(rep(NA_character_, length(temps)), temps)
  for (e in expressions) {
    ir <- .subset2(e, "ir")
    if (identical(.subset2(ir, "kind"), "col") && .subset2(ir, "name") %in% temps &&
        is.na(out[[.subset2(ir, "name")]])) {
      out[[.subset2(ir, "name")]] <- .subset2(e, "output_col")
    }
  }
  out
}

# Drop the flags warn_unrepresentable_timestamps() reads from the pointer.
strip_timestamp_flags <- function(ptr) {
  attr(ptr, "infinite_timestamps") <- NULL
  attr(ptr, "out_of_range_timestamps") <- NULL
  ptr
}

# An error for a column whose class has no GPU representation (ts, difftime, hms,
# IDate, AsIs, POSIXlt, S4, ...): it would upload as its bare storage type and
# silently change what later verbs return.
check_supported_column_classes <- function(data) {
  bad <- unsupported_column_labels(data)
  if (length(bad) == 0L) {
    return(invisible())
  }
  rlang::abort(
    c(
      paste0("Can't upload column(s) with a class that has no GPU representation: ",
             paste(bad, collapse = ", "), "."),
      i = unsupported_column_hint(bad)
    ),
    class = "cuplyr_error_unsupported_class",
    call = NULL
  )
}

# The columns of `data` whose class has no GPU representation, each as
# "`name` <class>" (character(0) when every column can be uploaded). The one class
# rule, shared by the upload check above and gpu_fallback()'s check of a CPU result.
unsupported_column_labels <- function(data) {
  ok <- list(c("factor"), c("ordered", "factor"), "Date", c("POSIXct", "POSIXt"), "integer64")
  bad <- character()
  kinds <- character()
  for (j in seq_along(data)) {
    col <- data[[j]]
    cls <- oldClass(col)
    dims <- dim(col)
    if (identical(cls, "vctrs_unspecified")) {
      next # tbl_gpu.data.frame() uploads it as logical and remembers the class
    } else if (isS4(col)) {
      cls <- class(col)
      kind <- "other"
    } else if (length(dims) >= 2L && !is.data.frame(col) &&
               !(length(dims) == 2L && dims[[2L]] == 1L)) {
      # (a matrix of one column uploads as a plain column, its dim dropped)
      cls <- if (length(dims) == 2L) "matrix" else "array"
      kind <- "matrix"
    } else if (is.data.frame(col)) {
      # no GPU form (gpu_fallback() keeps such a result as a tibble)
      kind <- "data frame"
    } else if (is.null(cls) && is.list(col)) {
      cls <- "list"
      kind <- "list"
    } else if (typeof(col) %in% c("complex", "raw")) {
      cls <- typeof(col)
      kind <- "complex or raw"
    } else if (is.null(cls) || any(vapply(ok, identical, logical(1), cls))) {
      next
    } else if (!is.atomic(col) && !inherits(col, "POSIXlt")) {
      cls <- class(col) # a list subclass (vctrs rcrd, ...) has none either
      kind <- "list"
    } else {
      kind <- "other"
    }
    bad <- c(bad, sprintf("`%s` <%s>", names(data)[j], paste(cls, collapse = "/")))
    kinds <- c(kinds, kind)
  }
  attr(bad, "kinds") <- kinds
  bad
}

# The fix to suggest for the labels `unsupported_column_labels()` returned,
# one sentence per kind of column present.
unsupported_column_hint <- function(bad) {
  kinds <- unique(attr(bad, "kinds"))
  hint <- c(
    other = paste0("Convert them first, e.g. `unclass()` / `as.numeric()` / `as.character()`, ",
                   "or `as.POSIXct()` for POSIXlt."),
    matrix = "Split a matrix or array column into one plain column per matrix column.",
    "data frame" = "Spread a data frame column into plain columns with `tidyr::unpack()`.",
    list = "Make a list column atomic, or keep the table on the CPU.",
    "complex or raw" = "Complex and raw columns have no GPU type; convert them, e.g. with `Re()` or `as.integer()`."
  )
  paste(hint[intersect(names(hint), kinds)], collapse = " ")
}

#' @rdname tbl_gpu
#' @export
tbl_gpu.tbl_gpu <- function(data, ..., lazy = NULL) {
  if (...length() > 0L) check_tbl_gpu_dots(..., call = rlang::current_env())
  if (is.null(lazy)) {
    return(data)
  }
  if (identical(resolve_exec_mode(lazy), "eager")) as_eager(data) else as_lazy(data)
}

# The constructor of tbl_gpu objects.
#
# schema       list(names, types, factor_levels, tz)
# lazy_ops     AST root node of the pending operations, NULL if none
# nrow         row count of a ZERO-column table (cudf can't represent rows without
#              columns); NULL otherwise. dim(), collect(), print() and compute()
#              honour it, and push_op() refuses verbs on such a table when it has
#              rows (check_zero_column_input()).
# fixed_keys   a tibble of group keys (the columns of `groups`, in order) that
#              dplyr's `slice(.preserve = TRUE)` fixes on a grouped table, else
#              NULL. Dropped unless it matches `groups`. See fixed_keys_of()
#              (R/group-by.R).
# unspecified  names of BOOL8 columns that were `vctrs::unspecified()` at upload and
#              are still the original column. Only push_op()/push_join() carry it,
#              through row-only nodes and semi/anti joins.
# bare_df      TRUE for an ungrouped table that came from a plain `data.frame`: it
#              collects as one.
# rowwise      TRUE for a rowwise table: `groups` then holds the rowwise vars
#              (possibly none), which are NOT groups for any computation.
#
# `$bare_df` and `$rowwise` exist on the object only when TRUE: the conformance
# harness recognises an uploaded fixture by its fields.
new_tbl_gpu <- function(ptr = NULL,
                        schema = list(names = character(), types = character()),
                        lazy_ops = NULL,
                        groups = character(),
                        exec_mode = NULL,
                        group_drop = TRUE,
                        nrow = NULL,
                        fixed_keys = NULL,
                        unspecified = NULL,
                        bare_df = FALSE,
                        rowwise = FALSE,
                        col_attrs = NULL) {
  if (is.list(lazy_ops) && length(lazy_ops) == 0) {
    lazy_ops <- NULL
  }

  if (is.null(exec_mode)) {
    exec_mode <- "eager"
  }
  if (!exec_mode %in% c("lazy", "eager")) {
    stop("exec_mode must be 'lazy' or 'eager'.", call. = FALSE)
  }

  check_dup_names_ungrouped(schema$names, groups)

  out <- list(
    ptr = ptr,
    schema = schema,
    lazy_ops = lazy_ops,
    groups = groups,
    exec_mode = exec_mode,
    group_drop = group_drop
  )
  if (!is.null(nrow) && length(schema$names) == 0L) {
    out$nrow <- as.integer(nrow)
  }
  if (!is.null(fixed_keys) && length(groups) > 0L && identical(names(fixed_keys), groups)) {
    out$fixed_keys <- fixed_keys
  }
  if (length(unspecified) > 0L) {
    unspecified <- set_intersect(unspecified, schema$names[schema$types == "BOOL8"])
    if (length(unspecified) > 0L) {
      out$unspecified <- unspecified
    }
  }
  if (length(col_attrs) > 0L) {
    # (entries of columns the table no longer has can't be restored)
    col_attrs <- col_attrs[names(col_attrs) %in% schema$names]
    if (length(col_attrs) > 0L) {
      out$col_attrs <- col_attrs
    }
  }
  if (isTRUE(rowwise)) {
    out$rowwise <- TRUE
  } else if (isTRUE(bare_df) && length(groups) == 0L) {
    out$bare_df <- TRUE
  }
  class(out) <- c("tbl_gpu", "tbl")
  out
}

# "lazy" or "eager": from tbl_gpu()'s `lazy =` (`explicit`), else the session
# option, else the environment variable, else the default.
resolve_exec_mode <- function(explicit = NULL) {
  if (!is.null(explicit)) {
    if (isTRUE(explicit) || identical(explicit, "lazy")) {
      return("lazy")
    } else if (isFALSE(explicit) || identical(explicit, "eager")) {
      return("eager")
    } else {
      stop("lazy= must be TRUE, FALSE, 'lazy', or 'eager'. Got: ",
           deparse(explicit), call. = FALSE)
    }
  }

  # The valid path is one getOption() and at most one Sys.getenv(); anything else
  # goes to the registry (R/options.R), which warns once about an invalid value and
  # gives the default, "lazy".
  opt <- getOption("cuplyr.exec_mode")
  if (is.null(opt)) {
    env <- Sys.getenv("CUPLYR_EXEC_MODE", unset = "")
    if (identical(env, "")) {
      return("lazy")
    }
    if (env %in% cuplyr_exec_modes) {
      return(env)
    }
  } else if (is.character(opt) && length(opt) == 1L && opt %in% cuplyr_exec_modes) {
    return(opt)
  }
  cuplyr_opt("exec_mode")
}

#' Test if an object is a GPU table
#'
#' Checks whether an object inherits from the `tbl_gpu` class.
#'
#' @param x An R object to test.
#'
#' @return `TRUE` if `x` is a `tbl_gpu` object, `FALSE` otherwise.
#'
#' @export
#' @examplesIf has_gpu()
#' gpu_df <- tbl_gpu(mtcars)
#' is_tbl_gpu(gpu_df)
#' is_tbl_gpu(mtcars)
is_tbl_gpu <- function(x) {
  inherits(x, "tbl_gpu")
}

#' Coerce to a GPU table
#'
#' Converts a data frame or compatible object to a `tbl_gpu` object,
#' transferring data to GPU memory.
#'
#' @param x A data frame or object coercible to a data frame.
#' @param ... Must be empty: `lazy` has to be named, and any other argument is
#'   an error.
#' @param lazy Passed to [tbl_gpu()]: `TRUE` for a lazy table, `FALSE` for an
#'   eager one, `NULL` (the default) for the `cuplyr.exec_mode` option.
#'
#' @details
#' Anything that is not a data frame or a `tbl_gpu` (a matrix, a list of
#' columns) is made into a tibble with [tibble::as_tibble()] first, with its
#' warnings and errors. [tbl_gpu()] itself takes data frames only.
#'
#' @return A `tbl_gpu` object with data stored on the GPU.
#'
#' @seealso \code{\link{tbl_gpu}} for details on GPU table creation
#'
#' @export
#' @examplesIf has_gpu()
#' gpu_df <- as_tbl_gpu(iris)
#' print(gpu_df)
as_tbl_gpu <- function(x, ..., lazy = NULL) {
  if (...length() > 0L) check_tbl_gpu_dots(..., call = rlang::current_env())
  if (!is.data.frame(x) && !is_tbl_gpu(x)) {
    # (run in a child of the caller's frame, so a lifecycle warning of tibble's, such as
    # the one for a matrix without column names, is attributed to the user's call; `x`
    # is bound there, not spliced into the code, so a language object is not evaluated)
    x <- rlang::eval_bare(quote(tibble::as_tibble(x)), rlang::env(rlang::caller_env(), x = x))
  }
  tbl_gpu(x, lazy = lazy)
}

#' Get dimensions of a GPU table
#'
#' Returns the number of rows and columns in a GPU table. For a lazy table
#' with pending operations the row count is that of the result, so the plan is
#' run on the GPU (`compute()`, nothing is copied to R and `x` itself is not
#' changed). `ncol()`/`NCOL()` only need the column count, so they are answered
#' from the schema without running anything.
#'
#' @param x A `tbl_gpu` object.
#'
#' @return An integer vector of length 2: c(nrow, ncol). The row count is `NA`
#'   for a table that has no GPU data yet, for `ncol()`/`NCOL()` of a lazy
#'   table with pending operations (which ignore it), and for a zero-column
#'   table whose row count was never recorded.
#'
#' @export
#' @examplesIf has_gpu()
#' dim(tbl_gpu(mtcars))
dim.tbl_gpu <- function(x) {
  if (length(x$schema$names) == 0L) {
    return(zero_column_dim(x))
  }
  if (is.null(x$ptr) && !has_pending_ops(x)) {
    return(c(NA_integer_, length(x$schema$names)))
  }
  if (has_pending_ops(x)) {
    # `ncol(x)` is `dim(x)[2L]` and `NCOL(x)` the same, neither is generic.
    caller <- sys.parent()
    if (caller > 0L) {
      fn <- sys.function(caller)
      if (identical(fn, base::ncol) || identical(fn, base::NCOL)) {
        return(c(NA_integer_, length(current_schema(x)$names)))
      }
    }
    # a bare parquet scan knows its rows from the footer
    if (!is.null(scan <- bare_scan_of(x))) {
      if (!identical(scan$format, "csv")) {
        return(c(as.integer(parquet_nrow(scan$paths)), length(current_schema(x)$names)))
      }
      # a CSV file has no footer: its rows are known once it is read, and counting them needs
      # one column, a text one if there is one (nothing is converted, nothing warns)
      keep <- scan_row_count_column(.subset2(x, "lazy_ops"))
      rows <- gpu_dim(compute(dplyr::select(x, dplyr::all_of(keep)))$ptr)[[1L]]
      return(c(rows, length(current_schema(x)$names)))
    }
    # (running a plan whose source was restored from disk: the error names the call
    # that asked, or dim() itself)
    n <- sys.nframe()
    return(tryCatch(
      gpu_dim(compute(x)$ptr),
      cuplyr_error_table_invalid = function(e) table_gone_abort(NULL, call = dim_error_call(n))
    ))
  }
  # (a restored table's error names the call that asked: nrow(), a join, ..., or dim()
  # itself; `call` is a promise, evaluated only then)
  gpu_dim_live(x$ptr, call = dim_error_call(sys.nframe()))
}

# The call a restored table's error names when dim() (frame `n`) finds it: that of the
# base or cuplyr function that asked (nrow(), a verb), else dim()'s own (typed at top
# level, in user code, under eval()), as the user wrote it: `dim(h)`, not the method's
# `dim.tbl_gpu(h)`.
dim_error_call <- function(n) {
  p <- sys.parents()[[n]]
  if (p > 0L && gpu_frame_kind(p, environment(dim_error_call)) > 0L) {
    return(verb_error_call(sys.frame(p)))
  }
  call <- sys.call(n)
  call[[1L]] <- quote(dim)
  call
}

# Zero-column table: cudf always reports 0 rows for it, so only the R-side count
# (`$nrow`) is trustworthy. `NA` (never 0) when nobody recorded one.
zero_column_dim <- function(x) {
  c(x[["nrow"]] %||% NA_integer_, 0L)
}

# Dimensions of the table `x$ptr` points at, WITHOUT running pending operations
# (for a lazy table: the size of its base table, not of its result). For cheap
# estimates (printing, memory accounting, join-size warnings) that must never
# execute a plan, as `dim()` does.
base_dim <- function(x) {
  # (.subset2(): no `$` dispatch, verbs ask this on their hot path)
  n_cols <- length(.subset2(.subset2(x, "schema"), "names"))
  ptr <- .subset2(x, "ptr")
  if (n_cols == 0L) {
    zero_column_dim(x)
  } else if (is.null(ptr)) {
    c(NA_integer_, n_cols)
  } else {
    # (a restored table's error names the verb that asked)
    d <- gpu_dim_or_gone(ptr)
    if (is.na(d[[1L]])) table_gone_abort(parent.frame())
    d
  }
}

#' Dimnames of a GPU table
#'
#' Rows are unnamed; the column names are the table's current names (no plan
#' is run), so `colnames()` works.
#'
#' @param x A `tbl_gpu` object.
#' @return `list(NULL, <column names>)`.
#' @export
#'
#' @examplesIf has_gpu()
#' gpu_cars <- tbl_gpu(data.frame(mpg = c(21, 22.8), cyl = c(6, 4)))
#' dimnames(gpu_cars)
#' colnames(gpu_cars)
dimnames.tbl_gpu <- function(x) {
  list(NULL, current_schema(x)$names)
}

#' Set the dimnames of a GPU table
#'
#' Only the column names can be set (`colnames(x) <- value`); rows are
#' unnamed, so `value[[1]]` must be `NULL`.
#'
#' @param x A `tbl_gpu` object.
#' @param value `list(NULL, <column names>)`.
#' @return The modified `tbl_gpu` object.
#' @export
#'
#' @examplesIf has_gpu()
#' gpu_cars <- tbl_gpu(data.frame(mpg = c(21, 22.8), cyl = c(6, 4)))
#' colnames(gpu_cars) <- c("miles_per_gallon", "cylinders")
#' colnames(gpu_cars)
`dimnames<-.tbl_gpu` <- function(x, value) {
  if (!is.list(value) || length(value) != 2L) {
    stop("`value` must be a list of length 2 (row names, column names).",
         call. = FALSE)
  }
  if (length(value[[1]]) > 0L) {
    stop("A GPU table has no row names; only column names can be set.",
         call. = FALSE)
  }
  names(x) <- if (is.null(value[[2]])) character(0) else as.character(value[[2]])
  x
}

#' Get column names of a GPU table
#'
#' @param x A `tbl_gpu` object.
#' @return A character vector of column names.
#' @export
#'
#' @examplesIf has_gpu()
#' gpu_cars <- tbl_gpu(data.frame(mpg = c(21, 22.8), cyl = c(6, 4)))
#' names(gpu_cars)
names.tbl_gpu <- function(x) {
  if (called_from_vctrs(sys.parent())) {
    # vctrs asks `names(x)` for the names of the ROWS (a data frame's row names,
    # which tbl_gpu doesn't have). The column names would make
    # `vec_slice(x, "colname")` silently pick a row and mis-name `vec_c()` results.
    return(NULL)
  }
  x$schema$names
}

# TRUE if the closure that called `names()` (sys.parent of the method) lives
# in the vctrs namespace. vctrs evaluates `names(x)` in its own function's
# frame, so this is exact for vctrs internals and FALSE for user/dplyr code.
called_from_vctrs <- function(p) {
  p > 0L && identical(topenv(environment(sys.function(p))), asNamespace("vctrs"))
}

#' Set column names of a GPU table
#'
#' @param x A `tbl_gpu` object.
#' @param value A character vector of new column names. Must have the same
#'   length as the number of columns. `NA` and `""` are allowed, as in a
#'   data frame (data-masking verbs then refuse the table, like dplyr).
#' @return The modified `tbl_gpu` object.
#' @export
#'
#' @examplesIf has_gpu()
#' gpu_cars <- tbl_gpu(data.frame(mpg = c(21, 22.8), cyl = c(6, 4)))
#' names(gpu_cars) <- c("miles_per_gallon", "cylinders")
#' names(gpu_cars)
`names<-.tbl_gpu` <- function(x, value) {
  # vctrs sets ROW names (`vec_set_names(x, NULL)`, `vec_c(a = x)`); a GPU
  # table has none, so this is a no-op there (see `names.tbl_gpu()`).
  if (called_from_vctrs(sys.parent())) {
    return(x)
  }

  n_cols <- length(x$schema$names)

  if (!is.character(value)) {
    stop(
      "`value` must be a character vector, not ", typeof(value), ".",
      call. = FALSE
    )
  }

  if (length(value) != n_cols) {
    stop(
      "`value` must have length ", n_cols, " (number of columns), not ",
      length(value), ".",
      call. = FALSE
    )
  }

  # Like a data.frame, `NA` and "" are allowed as names; the masking verbs
  # refuse such a table (check_unique_input_names()).
  # Refuse before any state changes: a grouped table can't carry duplicates.
  check_dup_names_ungrouped(value, x$groups)

  # Pending lazy ops: the new names have to go through the AST, from which
  # `current_schema()` is inferred. A rename by name can't address (or produce)
  # duplicated names, so those go through a positional rename node.
  if (has_pending_ops(x)) {
    old <- current_schema(x)$names
    if (!anyDuplicated(old) && !anyDuplicated(value) && !anyNA(c(old, value)) &&
        !any(c(old, value) == "")) {
      return(dplyr::rename(x, dplyr::all_of(stats::setNames(old, value))))
    }
    changed <- is.na(old) | is.na(value) | old != value
    if (!any(changed)) {
      return(x)
    }
    return(push_op(x, ast_rename(input_node(x), old[changed], value[changed],
                                 positions = which(changed))))
  }

  # Keep the name-keyed metadata (grouping, factor levels) in step. Factor levels
  # are re-laid out by position: a by-name list keeps whatever order earlier ops
  # left it in, which stops being enough once a name repeats.
  old <- x$schema$names
  if (length(x$groups) > 0) {
    x$groups <- value[match(x$groups, old)]
  }
  if (!is.null(x$schema$factor_levels)) {
    x$schema$factor_levels <- levels_from_positions(value, levels_by_position(x$schema))
  }
  if (!is.null(x$schema$tz)) {
    x$schema$tz <- tz_from_positions(value, x$schema$types, tz_by_position(x$schema))
  }
  # The unspecified marker is name-keyed too; a name that comes out duplicated
  # can't be addressed by collect_frame(), so it loses the marker.
  if (length(x[["unspecified"]]) > 0L) {
    new_unspec <- set_diff(value[match(x[["unspecified"]], old)], value[duplicated(value)])
    x[["unspecified"]] <- if (length(new_unspec) > 0L) new_unspec
  }
  # and so is the column metadata (R/col-attrs.R)
  if (!is.null(x[["col_attrs"]])) {
    ca <- x[["col_attrs"]]
    if (anyDuplicated(value) > 0L || anyDuplicated(old) > 0L) {
      ca <- NULL
    } else {
      names(ca) <- value[match(names(ca), old)]
      ca <- ca[!is.na(names(ca)) & nzchar(names(ca))]
    }
    x[["col_attrs"]] <- if (length(ca) > 0L) ca
  }
  x$schema$names <- value
  x
}
