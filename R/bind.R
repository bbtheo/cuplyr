# The GPU path of dplyr::bind_rows() and dplyr::bind_cols() for tbl_gpu
#
# cuplyr exports neither name. They are imported from dplyr so that a bare
# bind_rows()/bind_cols() inside the package's namespace (and its tests) is
# dplyr's, the entry users take.
#' @importFrom dplyr bind_rows bind_cols
NULL

# The direct bind of tables: cbind() on a tbl_gpu, and the internal callers
# (rowwise helpers, cbind_gpu_columns()). dplyr::bind_cols() does not come here:
# it enters bind_cols_flat() from vec_proxy.tbl_gpu() (R/vctrs.R) with its own
# flattened inputs. Not exported and not named like dplyr's: a bare bind_cols()
# is dplyr's. An error names the caller's call (cbind()'s for cbind()). No
# formal besides `.name_repair` may follow `...`: it would take a user's input
# of that name (`cbind(g, .call = 1:3)` is a column `.call`). See
# ?`tbl_gpu-rbind` for what a user sees.
gpu_bind_cols <- function(..., .name_repair = c("unique", "universal",
                                                 "check_unique", "minimal")) {
  call <- rlang::caller_env()
  .name_repair <- match.arg(.name_repair)
  args <- rlang::list2(...)
  bind_cols_flat(bind_cols_inputs(args), args, .name_repair, call = call)
}

# The GPU route of a bind by columns. Any tbl_gpu among dplyr's flattened inputs
# (`dots`) sends the call to the GPU, anything else goes to dplyr unchanged (and
# so raises dplyr's own errors), as the already captured `args`, so a spliced
# `!!!f()` is evaluated once. `call` is the user's call, for errors raised on
# the GPU path. dplyr::bind_cols() and dplyr::bind_rows() enter here with their
# own flattened `dots` (vec_proxy.tbl_gpu(), R/vctrs.R): never flatten those
# again, dplyr's flattening is not idempotent. Only the direct route
# (gpu_bind_*(), bind_rows_list()) flattens, with
# bind_rows_inputs()/bind_cols_inputs().
bind_cols_flat <- function(dots, args, .name_repair, call) {
  if (any(vapply(dots, is_tbl_gpu, logical(1)))) {
    if (bind_first_is_rowwise(dots)) {
      return(bind_rowwise_first("bind_cols", dots, call, .name_repair = .name_repair))
    }
    if (bind_later_is_rowwise(dots)) {
      # the rowwise_df of bind_cols(<vector>, <rowwise>) goes back up as a rowwise tbl_gpu
      return(bind_on_cpu("bind_cols", dots, .name_repair = .name_repair, call = call,
                         reason = "a rowwise data frame next to a vector as the first input makes dplyr's result a rowwise_df.",
                         reupload = TRUE, rowwise_from = seq_along(dots)))
    }
    # (the result keeps the list column, so it stays on the host)
    reason <- bind_list_column_reason(dots)
    if (!is.null(reason)) {
      return(bind_on_cpu("bind_cols", dots, .name_repair = .name_repair, call = call,
                         reason = reason, reupload = TRUE, rowwise_from = integer()))
    }
    return(result_mode_of_inputs(bind_cols_gpu(dots, .name_repair, call), dots))
  }
  dplyr::bind_cols(!!!args, .name_repair = .name_repair)
}

# The direct bind of tables by rows, see gpu_bind_cols(): rbind() on a tbl_gpu
# and the internal callers. `.id` is the only formal after `...`.
gpu_bind_rows <- function(..., .id = NULL) {
  bind_rows_list(rlang::list2(...), .id, call = rlang::caller_env())
}

# gpu_bind_rows() of the list `args`, with errors naming `call` (the set
# operations bind from inside a helper, for the user's call).
bind_rows_list <- function(args, .id = NULL, call = rlang::caller_env()) {
  bind_rows_flat(bind_rows_inputs(args), args, .id, call = call)
}

#' Binding GPU tables
#'
#' `dplyr::bind_rows()` and `dplyr::bind_cols()` bind a `tbl_gpu` on the GPU:
#' if any input (including one inside a list) is a `tbl_gpu`, the result is a
#' `tbl_gpu`, wherever it sits in the arguments. cuplyr has no `bind_rows()` or
#' `bind_cols()` of its own; write `dplyr::bind_rows()` or attach dplyr.
#' `purrr::map_dfr()` works the same way. Binds of plain data frames are
#' dplyr's alone. `rbind(gt, ...)` and `cbind(gt, ...)` bind the same way
#' (keeping the first table's groups for `rbind()`), so the result is a
#' `tbl_gpu` built on the GPU (base R would otherwise bind the internal
#' fields of the list). Base R picks the method from the arguments, so this
#' applies when a `tbl_gpu` comes first (or no argument is a plain
#' `data.frame`).
#'
#' @section Rows:
#' `dplyr::bind_rows()` takes `tbl_gpu`s, data frames or lists of these,
#' flattened as dplyr flattens them; `NULL`s are dropped, `.id` names the
#' source of each row. The result is a `tbl_gpu` that takes the groups of the
#' first input, and collects to the class of the first input when that is a
#' data frame (a tibble, a plain data frame).
#'
#' A data frame input with a list column or a data frame column has no GPU
#' form: dplyr then binds the inputs on the CPU and the result is its data
#' frame, with the first input's class and groups and the `.id` column. A
#' matrix column with more than one column raises an error that names it.
#'
#' As in dplyr, a logical column that is all `NA` (or a `vctrs::unspecified()`
#' one) takes the type of the same column in the other inputs, whether
#' character, factor, `Date` or `POSIXct`; a logical column with a `TRUE` or
#' `FALSE`, or with no rows, is an error next to those types.
#'
#' @section Columns:
#' `dplyr::bind_cols()` takes `tbl_gpu`s, data frames, vectors or lists of
#' these, flattened recursively; a vector becomes one column named by its
#' argument name, `NULL`s are dropped. The same list column and data frame
#' column rule applies: such an input is bound by dplyr on the CPU.
#'
#' `.name_repair` takes dplyr's four strings for a `tbl_gpu`: `"unique"`,
#' `"universal"`, `"check_unique"` and `"minimal"`. Any other value (a
#' `*_quiet` string, a function or a formula) is an error of class
#' `cuplyr_error_bind_unsupported` for a `tbl_gpu`; plain data frames accept
#' every value dplyr does.
#'
#' @section Functions that can't bind a tbl_gpu:
#' `vctrs::vec_rbind()`, `vctrs::vec_cbind()`, `purrr::list_rbind()` and
#' `purrr::list_cbind()` can't be intercepted and raise an error for a
#' `tbl_gpu`. Use `dplyr::bind_rows(list)` instead of `list_rbind()` and
#' `dplyr::bind_cols(list)` instead of `list_cbind()`.
#'
#' @param ... `tbl_gpu`s, data frames and vectors, as for
#'   `dplyr::bind_rows()` / `dplyr::bind_cols()`.
#' @param deparse.level Ignored.
#' @return A `tbl_gpu`; a data frame when an input has a list or data frame
#'   column.
#' @name tbl_gpu-rbind
#' @aliases tbl_gpu-bind
#' @examplesIf has_gpu()
#' library(dplyr)
#' a <- tbl_gpu(data.frame(id = 1:2, x = c(1.5, 2.5)))
#' b <- tbl_gpu(data.frame(id = 3L, x = 3.5))
#'
#' # dplyr's bind_rows() binds GPU tables on the GPU; .id names the source
#' dplyr::bind_rows(first = a, second = b, .id = "source") |> collect()
#'
#' # rbind() and cbind() work on a tbl_gpu too
#' rbind(a, b) |> collect()
#' cbind(a, y = c("p", "q")) |> collect()
#' @export
rbind.tbl_gpu <- function(..., deparse.level = 1) {
  gpu_bind_rows(...)
}

#' @rdname tbl_gpu-rbind
#' @export
cbind.tbl_gpu <- function(..., deparse.level = 1) {
  gpu_bind_cols(...)
}

# See bind_cols_flat(). The inputs are checked the way dplyr::bind_rows() checks
# them, so a call dplyr rejects fails with dplyr's message on the GPU path too.
bind_rows_flat <- function(dots, args, .id, call) {
  is_gpu <- vapply(dots, is_tbl_gpu, logical(1))
  if (!any(is_gpu)) {
    return(dplyr::bind_rows(!!!args, .id = .id))
  }
  if (bind_first_is_rowwise(dots)) {
    return(bind_rowwise_first("bind_rows", dots, call, .id = .id))
  }
  # Only the other inputs are checked: vctrs::vec_is() on a lazy tbl_gpu
  # would compute it, and bind_rows_gpu() computes it again.
  bindable <- is_gpu
  bindable[!is_gpu] <- vapply(dots[!is_gpu], bind_dataframe_ish, logical(1))
  # dplyr turns named non-table inputs into the columns of one tibble
  # (bind_rows(a = 1, b = 2)); with a tbl_gpu among them that tibble would
  # need a data frame column, which a tbl_gpu can't hold.
  if (rlang::is_named(dots) && !all(bindable)) {
    rlang::abort(
      c(
        "Can't bind named non-table inputs together with a tbl_gpu.",
        i = "dplyr packs them into data frame columns, which a tbl_gpu can't hold."
      ),
      class = "cuplyr_error_bind_unsupported",
      call = call
    )
  }

  for (i in seq_along(dots)) {
    if (!bindable[[i]]) {
      rlang::abort(sprintf(
        "Argument %d must be a data frame or a named atomic vector.", i
      ), call = call)
    }
    if (!is_gpu[[i]]) {
      # dplyr's own loop may already have packed a named list of tables into
      # a data frame (when it precedes the first tbl_gpu)
      if (is.data.frame(dots[[i]])) {
        bind_check_no_gpu_column(dots[[i]], call)
      } else {
        dots[[i]] <- bind_row_as_df(dots[[i]], call)
      }
    }
    dots[[i]] <- bind_rows_repair_names(dots[[i]], call)
  }

  # dplyr checks `.id` and names the inputs itself on this route. The result
  # keeps the list or data frame column, so has_list_column() keeps it on the
  # host: `reupload` never uploads here.
  reason <- bind_list_column_reason(dots) %||% col_bind_reason(dots)
  if (!is.null(reason)) {
    return(bind_on_cpu("bind_rows", dots, .id = .id, call = call,
                       reason = reason, reupload = TRUE, rowwise_from = integer()))
  }

  if (!is.null(.id)) {
    # dplyr's own .id check and message, re-raised from the user's call
    tryCatch(
      dplyr::bind_rows(.id = .id),
      error = function(e) rlang::abort(conditionMessage(e), call = call)
    )
    if (!rlang::is_named(dots)) {
      nms <- names(dots) %||% rep("", length(dots))
      unnamed <- which(is.na(nms) | nms == "")
      nms[unnamed] <- as.character(unnamed)
      names(dots) <- nms
    }
  } else {
    names(dots) <- NULL
  }

  bind_rows_gpu(dots, .id = .id, call = call)
}

# vctrs (under dplyr's bind_rows()) repairs an input's duplicated names
# ("unique", with its "New names:" message) before matching columns by name;
# a tbl_gpu gets the same names through a positional rename.
bind_rows_repair_names <- function(d, call) {
  nms <- if (is_tbl_gpu(d)) current_schema(d)$names else names(d)
  if (!anyDuplicated(nms)) {
    return(d)
  }
  new <- vctrs::vec_as_names(nms, repair = "unique", call = call)
  if (!is_tbl_gpu(d)) {
    names(d) <- new
    return(d)
  }
  changed <- which(nms != new)
  push_op(d, ast_rename(input_node(d), nms[changed], new[changed], positions = changed))
}

# dplyr 1.2.1's argument flattening (`dplyr::bind_rows()` / `bind_cols()`
# and their `list_flatten()` helper), so the GPU path binds exactly the inputs
# dplyr would. Only vctrs lists are spliced (bare lists, or classes ending in
# "list"): a data frame, a tbl_gpu, a POSIXlt or an S3 container like
# `structure(list(...), class = "x")` stays one input. bind_rows() first
# unwraps a single bare-list argument, then splices unnamed lists one level;
# bind_cols() splices every list recursively. NULLs are dropped afterwards.
bind_rows_inputs <- function(dots) {
  if (length(dots) == 1L && rlang::is_bare_list(dots[[1L]])) {
    dots <- dots[[1L]]
  }
  dots <- bind_list_flatten(dots, fn = function(x) !rlang::is_named(x))
  dots[!vapply(dots, is.null, logical(1))]
}

bind_cols_inputs <- function(dots) {
  dots <- bind_list_flatten(dots, recursive = TRUE)
  dots[!vapply(dots, is.null, logical(1))]
}

# Splice the elements of `x` that are vctrs lists (and pass `fn`, if given)
# into `x`. A spliced list's own name is dropped; its elements keep theirs.
bind_list_flatten <- function(x, fn = NULL, recursive = FALSE) {
  x <- unclass(x)
  loc <- vapply(x, vctrs::obj_is_list, logical(1))
  if (!is.null(fn)) {
    loc[loc] <- vapply(x[loc], fn, logical(1))
  }
  nms <- names(x)
  if (!is.null(nms)) {
    nms[loc] <- ""
    names(x) <- nms
  }
  x[loc] <- lapply(x[loc], unclass)
  x[!loc] <- lapply(x[!loc], list)
  out <- vctrs::list_unchop(x, ptype = list())
  if (recursive && any(loc)) {
    out <- bind_list_flatten(out, fn = fn, recursive = TRUE)
  }
  out
}

# dplyr's `dataframe_ish()`: a data frame, or a named vector (one row).
bind_dataframe_ish <- function(x) {
  is.data.frame(x) || (vctrs::vec_is(x) && rlang::is_named(x))
}

# A tbl_gpu can't be a column of a data frame (a named list of tables packed
# as one row would need that).
bind_check_no_gpu_column <- function(x, call) {
  if (any(vapply(x, is_tbl_gpu, logical(1)))) {
    rlang::abort(
      c(
        "Can't bind a named list of tbl_gpu as one row.",
        i = "dplyr packs such a list into data frame columns, which a tbl_gpu can't hold."
      ),
      class = "cuplyr_error_bind_unsupported",
      call = call
    )
  }
  invisible(x)
}

# A named list or named atomic vector as the one-row data frame dplyr binds.
bind_row_as_df <- function(x, call) {
  if (vctrs::obj_is_list(x)) {
    bind_check_no_gpu_column(x, call)
    return(vctrs::data_frame(!!!x, .name_repair = "minimal"))
  }
  vctrs::vec_rbind(x)
}

# =============================================================================
# GPU implementations
# =============================================================================

# bind_cols() of the flattened inputs `dots` (tbl_gpu, data frames, and vectors,
# each one column named by its element name), at least one a tbl_gpu. Sizes
# follow vctrs::vec_size_common(): inputs of size 1 recycle, every other size
# must match, and an input with no columns contributes its size only.
bind_cols_gpu <- function(dots, .name_repair, call) {
  if (length(dots) == 1) {
    return(dots[[1]])
  }

  # dplyr::bind_cols() ignores the names of data frame inputs; a vector's
  # name is its column name.
  nms <- names(dots) %||% rep("", length(dots))
  nms[is.na(nms)] <- ""
  is_gpu <- vapply(dots, is_tbl_gpu, logical(1))
  # (computed once, so an input's size is that of its plan's result)
  dots <- lapply(dots, fallback_materialize)

  # Only the non-tbl_gpu inputs are checked (vec_is() on a tbl_gpu could
  # compute it).
  ok <- is_gpu
  ok[!is_gpu] <- vapply(dots[!is_gpu], function(x) {
    is.data.frame(x) || vctrs::vec_is(x)
  }, logical(1))
  if (!all(ok)) {
    rlang::abort(sprintf(
      "Argument %d must be a data frame or a vector.", which(!ok)[[1L]]
    ), call = call)
  }

  no_cols <- vapply(dots, function(x) {
    if (is_tbl_gpu(x)) length(x$schema$names) == 0L
    else is.data.frame(x) && ncol(x) == 0L
  }, logical(1))
  sizes <- vapply(dots, function(x) {
    if (is_tbl_gpu(x) && !is.null(ptr <- .subset2(x, "ptr")) && length(x$schema$names) > 0L) {
      # (vctrs calls this from its own frames: a table whose data is gone names `call`)
      n <- gpu_dim_or_gone(ptr)[[1L]]
      if (is.na(n)) table_gone_abort(NULL, call)
      return(n)
    }
    as.integer(if (is_tbl_gpu(x) || is.data.frame(x)) nrow(x) else vctrs::vec_size(x))
  }, integer(1))
  if (anyNA(sizes)) {
    stop("`bind_cols()` of tables with no columns needs a known number of rows.",
         call. = FALSE)
  }

  # vctrs' own size rule and message, with its argument labels: `..N`, or the
  # name for a vector (dplyr clears the names of data frame inputs first).
  nms[is_gpu | vapply(dots, is.data.frame, logical(1))] <- ""
  labels <- ifelse(nms != "", nms, paste0("..", seq_along(dots)))
  proxies <- lapply(sizes, function(s) vctrs::new_data_frame(n = s))
  names(proxies) <- labels
  n <- vctrs::vec_size_common(!!!proxies, .call = call)

  first <- dots[[1L]]
  keep <- which(!no_cols)
  if (length(keep) == 0L) {
    # Zero-column inputs only: the result is just the common size.
    out <- tbl_gpu(tibble::tibble(.rows = n), lazy = FALSE)
    return(bind_finish_meta(out, first, dots))
  }

  # Column names and their repair come first: an upload's warnings (fractional
  # / +-Inf / out-of-range dates) name the columns of the result, so each piece
  # goes up under its repaired name.
  col_names <- lapply(keep, function(i) {
    x <- dots[[i]]
    if (is_gpu[[i]]) x$schema$names
    else if (is.data.frame(x)) names(x)
    else nms[[i]]
  })
  # (use.names = FALSE: a named input would otherwise name `schema$names`.)
  all_names <- unlist(col_names, use.names = FALSE)
  repaired_names <- vctrs::vec_as_names(all_names, repair = .name_repair, call = call)
  at <- cumsum(c(0L, lengths(col_names)))

  # dplyr regroups the output with tibble (`dplyr_reconstruct(out, first)`),
  # which refuses blank and duplicated names, blanks first. Checked before the
  # uploads, whose warnings would describe a table that never exists, and by
  # tibble itself so the error is dplyr's.
  first_grouping <- bind_first_grouping(first)
  if (length(first_grouping$groups) > 0L &&
        (anyDuplicated(repaired_names) > 0L || !all(nzchar(repaired_names)))) {
    tibble::as_tibble(vctrs::new_data_frame(
      rlang::set_names(rep(list(logical()), length(repaired_names)), repaired_names), n = 0L
    ))
  }

  # Convert data frames and vectors to tbl_gpu and recycle size-1 inputs.
  pieces <- vector("list", length(keep))
  for (j in seq_along(keep)) {
    i <- keep[[j]]
    x <- dots[[i]]
    piece_names <- repaired_names[at[[j]] + seq_along(col_names[[j]])]
    if (is_gpu[[i]]) {
      if (sizes[[i]] != n) {
        x <- dplyr_row_slice.tbl_gpu(x, rep(1L, n))
      }
    } else if (is.data.frame(x)) {
      if (sizes[[i]] != n) {
        x <- vctrs::vec_recycle(x, n)
      }
      # (an upload keeps no grouping of a non-first input, so names<- is safe)
      if (dplyr::is_grouped_df(x)) x <- dplyr::ungroup(x)
      names(x) <- piece_names
      x <- upload_other_side(x, lazy = FALSE)
    } else {
      col <- vctrs::vec_recycle(x, n, x_arg = nms[[i]])
      x <- tbl_gpu(vctrs::new_data_frame(rlang::set_names(list(col), piece_names), n = n),
                   lazy = FALSE)
    }
    pieces[[j]] <- x
  }

  # By position: an input may carry duplicated names, and the repaired names
  # are not the pieces' own.
  types <- unname(unlist(lapply(pieces, function(x) x$schema$types)))
  levels <- unlist(lapply(pieces, function(x) levels_by_position(x$schema)),
                   recursive = FALSE)
  zones <- unlist(lapply(pieces, function(x) tz_by_position(x$schema)))
  ptrs <- lapply(pieces, function(x) x$ptr)

  # dplyr regroups the output by name, so a group column renamed by repair
  # (`bind_cols(g, g)`) no longer groups it.
  groups <- intersect(first_grouping$groups, repaired_names)

  out <- new_tbl_gpu(
    ptr = wrap_gpu_call("bind_cols", gpu_bind_cols_impl(ptrs)),
    schema = list(names = repaired_names, types = types,
                  factor_levels = levels_from_positions(repaired_names, levels),
                  tz = tz_from_positions(repaired_names, types, zones)),
    groups = groups,
    group_drop = if (length(groups) > 0L) first_grouping$drop else TRUE,
    exec_mode = "eager",
    col_attrs = bind_cols_col_attrs(pieces, repaired_names, at)
  )
  bind_finish_meta(out, first, dots)
}

# The grouping a bind takes from its first input: `groups` and `.drop` of a
# tbl_gpu or of a grouped data frame; none for anything else.
bind_first_grouping <- function(first) {
  if (is_tbl_gpu(first)) {
    list(groups = first$groups, drop = first$group_drop %||% TRUE)
  } else if (dplyr::is_grouped_df(first)) {
    list(groups = dplyr::group_vars(first), drop = dplyr::group_by_drop_default(first))
  } else {
    list(groups = character(), drop = TRUE)
  }
}

# The result's frame class: the first input's attributes and class when it is a
# table. A bare vector first has none, so dplyr gives vec_cbind()'s type of
# the data frame inputs: a bare data.frame when every one is a bare data.frame (a
# plain one, or a tbl_gpu that collects to one), a tibble otherwise.
bind_finish_meta <- function(out, first, dots) {
  if (bind_has_meta(first)) {
    return(carry_frame_meta(out, first))
  }
  all_bare <- all(vapply(dots, function(x) {
    if (is_tbl_gpu(x)) {
      isTRUE(.subset2(x, "bare_df")) && length(.subset2(x, "groups")) == 0L &&
        !is_rowwise_gpu(x)
    } else if (is.data.frame(x)) {
      identical(class(x), "data.frame")
    } else {
      TRUE
    }
  }, logical(1)))
  if (all_bare && length(.subset2(out, "groups")) == 0L && !is_rowwise_gpu(out)) {
    out <- set_tbl_gpu_field(out, "bare_df", TRUE)
  }
  out
}

# A rowwise first input (a host rowwise_df, or a rowwise tbl_gpu) decides the
# result's class (a rowwise_df): dplyr binds on the CPU.
bind_first_is_rowwise <- function(dots) {
  length(dots) > 0L && (inherits(dots[[1L]], "rowwise_df") || is_rowwise_gpu(dots[[1L]]))
}

bind_rowwise_first <- function(verb, dots, call, ...) {
  bind_on_cpu(verb, dots, ..., call = call,
    reason = "a rowwise data frame as the first input makes dplyr's result a rowwise_df.",
    # a rowwise tbl_gpu first goes back up, a host rowwise_df stays on the host
    reupload = is_rowwise_gpu(dots[[1L]]), rowwise_from = 1L
  )
}

# bind_cols() with a vector first (a list is spliced into vectors before this)
# takes vec_cbind()'s type of the data frame inputs, which is a rowwise_df as
# soon as one of them is rowwise. A table first decides the class itself
# (dplyr_reconstruct(out, first)), so a later rowwise input changes nothing.
bind_later_is_rowwise <- function(dots) {
  length(dots) > 1L && !bind_has_meta(dots[[1L]]) &&
    any(vapply(dots[-1L], function(x) inherits(x, "rowwise_df") || is_rowwise_gpu(x), logical(1)))
}

# The reason a data frame input with a list or data frame column (no GPU form)
# sends the whole bind to dplyr on the CPU, or NULL. Other columns with no GPU
# form (a matrix, a difftime) stay on the GPU route, whose upload raises the
# classed error naming them.
bind_list_column_reason <- function(dots) {
  for (d in dots) {
    if (is_tbl_gpu(d) || !is.data.frame(d) || !any(vapply(d, is.list, logical(1)))) {
      next
    }
    bad <- unsupported_column_labels(d)
    bad <- bad[attr(bad, "kinds") %in% c("list", "data frame")]
    if (length(bad) > 0L) {
      return(sprintf("%s has no GPU form, so dplyr binds the inputs on the CPU.", bad[[1L]]))
    }
  }
  NULL
}

# Bind `dots` with dplyr on the CPU. `reupload`: put a data frame result back
# on the GPU, lazy when a tbl_gpu input was (as the table comes back from any
# fallback). A tbl_gpu first collects with its groups (or as a rowwise_df):
# dplyr's result takes the first input's class and groups. `rowwise_from`: the
# later positions whose rowwise tbl_gpu collects as a rowwise_df; any other
# tbl_gpu hands over its columns only. dplyr's errors name `call`, the user's call
# (`rbind()`, or dplyr's binder frame on its own route).
bind_on_cpu <- function(verb, dots, ..., call, reason, reupload, rowwise_from) {
  # (computed first, so the notice can size what is collected)
  dots <- lapply(dots, fallback_materialize)
  size <- fallback_size_of(unname(dots))
  cuplyr_fallback_notify(verb, reason = reason,
                         rows = size$rows, cols = size$cols, bytes = size$bytes)
  was_lazy <- reupload && any(vapply(dots, is_lazy, logical(1)))
  dots[] <- lapply(seq_along(dots), function(i) {
    d <- dots[[i]]
    if (is_tbl_gpu(d) && (i == 1L || (i %in% rowwise_from && is_rowwise_gpu(d)))) {
      collect(d)
    } else {
      collect_other_side(d)
    }
  })
  # dplyr's errors name its own frame (`dplyr::bind_rows(<df>, ...)`, with the
  # collected inputs inlined): a copy with the user's call is signalled in their
  # place, from where they were raised, so outer handlers see only the copy. An
  # rlang error goes through rlang again (cnd_signal()), which keeps its class,
  # backtrace and printed format.
  out <- withCallingHandlers(
    switch(verb,
      bind_rows = rlang::inject(dplyr::bind_rows(!!!dots, ...)),
      bind_cols = rlang::inject(dplyr::bind_cols(!!!dots, ...))
    ),
    error = function(e) {
      if (is.null(conditionCall(e))) {
        return()
      }
      e$call <- rlang::frame_call(call)
      if (inherits(e, "rlang_error")) rlang::cnd_signal(e) else stop(e)
    }
  )
  if (reupload && is.data.frame(out) && !has_list_column(out)) {
    out <- tbl_gpu(out, lazy = was_lazy)
  }
  out
}

# The mode of a multi-input verb's result: lazy when any GPU-table input is lazy
# (push_join()'s rule), else the result's own. The bind and set-operation code
# computes its inputs and builds results from eager helper tables, so the
# mode is put back on the way out. A data-frame input never decides it.
result_mode_of_inputs <- function(result, inputs) {
  if (is_tbl_gpu(result) && !identical(.subset2(result, "exec_mode"), "lazy") &&
      any(vapply(inputs, is_lazy, logical(1)))) {
    result$exec_mode <- "lazy"
  }
  result
}

# A bind input that has data-frame attributes and a class to hand over: a table,
# not a bare vector.
bind_has_meta <- function(x) is.data.frame(x) || is_tbl_gpu(x)

# bind_rows() of the tables `dots` (tbl_gpu and data frames, all named when `.id`
# is given). Keeps the first input's groups and `.drop`, as dplyr does. An input
# with no columns adds its rows as all-NA rows of the unified schema.
bind_rows_gpu <- function(dots, .id = NULL, call = rlang::caller_env()) {
  result_mode_of_inputs(bind_rows_gpu_run(dots, .id, call), dots)
}

bind_rows_gpu_run <- function(dots, .id, call) {
  source_names <- names(dots) %||% as.character(seq_along(dots))
  first <- dots[[1L]]
  first_grouping <- bind_first_grouping(first)

  dots <- lapply(dots, function(x) {
    if (is_tbl_gpu(x)) x else upload_other_side(x, lazy = FALSE)
  })
  dots <- lapply(dots, fallback_materialize)

  if (length(dots) == 1 && is.null(.id)) {
    return(dots[[1]])
  }

  # dplyr_reconstruct(out, first): the first input's groups, attributes and class
  done <- function(res) {
    groups <- intersect(first_grouping$groups, res$schema$names)
    check_dup_names_ungrouped(res$schema$names, groups, call = call)
    res$groups <- groups
    res$group_drop <- if (length(groups) > 0L) first_grouping$drop else TRUE
    reset_frame_meta(res, first)
  }

  # Zero-column tables carry their row count on the R side (new_tbl_gpu()),
  # which the concatenation can't see.
  no_cols <- vapply(dots, function(x) length(x$schema$names) == 0L, logical(1))
  row_counts <- vapply(seq_along(dots), function(i) {
    x <- dots[[i]]
    if (!no_cols[[i]] && !is.null(ptr <- .subset2(x, "ptr"))) {
      # (dplyr's own bind_rows() reaches here from vctrs' frames: a table whose data
      # is gone names `call`)
      n <- gpu_dim_or_gone(ptr)[[1L]]
      if (is.na(n)) table_gone_abort(NULL, call)
      return(n)
    }
    as.integer(nrow(x))
  }, integer(1))
  if (anyNA(row_counts)) {
    stop("`bind_rows()` of tables with no columns needs known row counts.",
         call. = FALSE)
  }

  if (all(no_cols)) {
    # Only the row count (and the .id column) is left.
    if (is.null(.id)) {
      return(done(new_tbl_gpu(
        ptr = dots[[1]]$ptr,
        schema = dots[[1]]$schema,
        exec_mode = "eager",
        nrow = sum(row_counts)
      )))
    }
    return(done(make_id_table(.id, source_names, row_counts)))
  }

  # Compute unified schema over the inputs that have columns
  real <- which(!no_cols)
  unified <- compute_unified_schema(dots[real], positions = real, call = call,
                                    labels = if (!is.null(.id)) source_names)

  if (isTRUE(unified$cpu_tz)) {
    size <- fallback_size_of(unname(dots))
    cuplyr_fallback_notify(
      "bind_rows",
      reason = "a Date next to a non-UTC POSIXct is cast to local midnight of that zone, which R computes exactly (DST included).",
      rows = size$rows, cols = size$cols, bytes = size$bytes
    )
    frames <- lapply(dots, collect_frame)
    names(frames) <- if (!is.null(.id)) source_names
    return(done(tbl_gpu(dplyr::bind_rows(!!!frames, .id = .id), lazy = FALSE)))
  }

  # Align each table to unified schema (a zero-column one becomes all-NA rows)
  # and concatenate. One wrapped call, so the cast/null-padded copies the
  # alignment makes are freed when it returns, not at R's next GC.
  new_ptr <- wrap_gpu_call("bind_rows", {
    aligned <- lapply(seq_along(dots), function(i) {
      if (!no_cols[[i]]) {
        align_to_schema(dots[[i]], unified)
      } else if (row_counts[[i]] > 0L) {
        null_table_for_schema(unified, row_counts[[i]])
      }
    })
    aligned <- aligned[!vapply(aligned, is.null, logical(1))]
    gpu_bind_rows_aligned(lapply(aligned, function(x) x$ptr))
  })

  result <- new_tbl_gpu(
    ptr = new_ptr,
    schema = unified[c("names", "types", "factor_levels", "tz")],
    exec_mode = "eager"
  )
  if (!is.null(.id)) {
    result <- add_id_column(result, .id, row_counts, source_names)
  }
  done(result)
}

# =============================================================================
# Helper functions
# =============================================================================

# The common type of two occurrences of a column (GPU types `tx`, `ty`), for
# bind_rows(), the set operations and join keys: `list(ok, type, factor_levels)`.
# `ok = FALSE` is vctrs' "no common type"; each caller raises its own verb's
# error. `fx`/`fy` say whether a side is a factor (DICTIONARY32) and
# `lvls_x`/`lvls_y` are its levels. The rules are those of vctrs::vec_ptype2():
# - two factors: the union of the levels; an ordered factor only goes with an
#   ordered one of the same levels;
# - a factor and a character: character; a factor and anything else: none;
# - numbers and logicals: the wider type, except that integer64 (INT64) and
#   double have none;
# - Date and POSIXct: the finer type (a Date outside years 0-9999 becomes NA).
resolve_common_col_type <- function(tx, ty, fx = FALSE, fy = FALSE,
                                     lvls_x = NULL, lvls_y = NULL) {
  if (fx && fy) {
    # (orderedness is an attribute of the level vector, tbl_gpu())
    ord_x <- isTRUE(attr(lvls_x, "ordered"))
    ord_y <- isTRUE(attr(lvls_y, "ordered"))
    if (xor(ord_x, ord_y) || (ord_x && !identical(lvls_x, lvls_y))) {
      return(list(ok = FALSE))
    }
    lvls <- if (identical(lvls_x, lvls_y)) lvls_x else union(lvls_x, lvls_y)
    return(list(ok = TRUE, type = "DICTIONARY32", factor_levels = lvls))
  }

  if (xor(fx, fy)) {
    other_type <- if (fx) ty else tx
    if (identical(other_type, "STRING")) {
      return(list(ok = TRUE, type = "STRING", factor_levels = NULL))
    }
    return(list(ok = FALSE))
  }

  if (identical(tx, ty)) {
    return(list(ok = TRUE, type = tx, factor_levels = NULL))
  }
  if (setequal(c(tx, ty), c("INT64", "FLOAT64"))) {
    return(list(ok = FALSE))
  }

  ladders <- list(
    c("BOOL8", "INT32", "INT64", "FLOAT64"),
    c("TIMESTAMP_DAYS", "TIMESTAMP_SECONDS", "TIMESTAMP_MILLISECONDS",
      "TIMESTAMP_MICROSECONDS", "TIMESTAMP_NANOSECONDS")
  )
  for (ladder in ladders) {
    pos <- match(c(tx, ty), ladder)
    if (!anyNA(pos)) {
      return(list(ok = TRUE, type = ladder[max(pos)], factor_levels = NULL))
    }
  }

  list(ok = FALSE)
}

# Raise the incompatible-type error of dplyr's bind_rows() for column `col_name`:
# `type1`, `lvls1` and `tz1` are the type accumulated so far, `type2`, ... that of
# table `other_idx`, the first that doesn't fit. Without `.id` vctrs labels the
# inputs by position whatever their names are (`..1`, `..3`); with `.id` it labels
# them by the names bind_rows() gave them (`labels`, one per input; unnamed ones
# are their position). The accumulated side is always input 1, even when a later
# table set its type or table 1 lacks the column.
#
# `use_cli_format = FALSE`: vctrs does not opt into cli formatting, so dplyr's
# one-line message is never wrapped at the console width, and R/zzz.R's opt-in
# for this namespace would wrap it.
abort_bind_rows_incompatible <- function(other_idx, col_name, type1, type2,
                                          lvls1, lvls2, tz1, tz2, call,
                                          labels = NULL) {
  label1 <- join_key_type_label(type1, lvls1, tz1)
  label2 <- join_key_type_label(type2, lvls2, tz2)
  input <- function(i) if (is.null(labels)) sprintf("..%d", i) else labels[[i]]
  rlang::abort(
    sprintf("Can't combine `%s$%s` <%s> and `%s$%s` <%s>.",
            input(1L), col_name, label1, input(other_idx), col_name, label2),
    class = c("vctrs_error_ptype2", "vctrs_error_incompatible_type",
              "vctrs_error_incompatible", "vctrs_error"),
    call = call,
    use_cli_format = FALSE
  )
}

# Can an all-NA logical column take the type `ty` of its partner (a character,
# factor with known levels, Date or POSIXct column)?
unspecified_partner_type <- function(ty, lvls) {
  ty %in% join_unspecified_partner_types &&
    !(identical(ty, "DICTIONARY32") && is.null(lvls))
}

# The schema bind_rows() gives `tables` (tbl_gpu): the union of their columns in
# order of first appearance, each of the common type of its occurrences
# (resolve_common_col_type()). A pair with no common type is dplyr's error.
# `cpu_tz` is TRUE when a Date column is unified with a POSIXct one of a zone
# other than UTC: vctrs casts the Date to midnight in that zone (DST-dependent),
# the GPU to UTC midnight, so the caller binds on the CPU.
#
# A BOOL8 column meets a character, factor, Date or POSIXct one as vctrs'
# "unspecified" logical (all NA) when its values say so: only then is the pair
# compatible, and only a pair that has no common type reads the values
# (bool_column_unspecified()). While the accumulated type is BOOL8, every earlier
# BOOL8 occurrence of the name has to be unspecified, as in vctrs.
# @param positions Each table's position among the user's inputs (for the
#   error's labels)
# @param labels The inputs' names for the error (with `.id`), else NULL: `..N`
compute_unified_schema <- function(tables, positions, call, labels = NULL) {
  all_names <- character()
  name_types <- list()
  name_factor_levels <- list()   # nm -> current level vector (only set while DICTIONARY32)
  name_tz <- list()              # nm -> vctrs' common tzone of its POSIXct occurrences
  name_has_date <- character()   # names with a Date occurrence
  # The BOOL8 occurrences in order of appearance (preallocated: one slot per
  # column). While a name's accumulated type is BOOL8, all its earlier
  # occurrences are BOOL8 ones, so the name selects them.
  n_cols <- sum(vapply(tables, function(tb) length(tb$schema$names), integer(1)))
  occ_nm <- character(n_cols)
  occ_t <- integer(n_cols)
  occ_idx <- integer(n_cols)
  occ_marker <- logical(n_cols)
  n_occ <- 0L
  occ_unspecified <- function(k) {
    bool_column_unspecified(tables[[occ_t[[k]]]]$ptr, occ_idx[[k]], occ_marker[[k]])
  }
  # Are the BOOL8 occurrences before the current one all unspecified? Stops at the
  # first one that has a value.
  earlier_unspecified <- function(nm) {
    for (k in which(occ_nm[seq_len(n_occ)] == nm)) {
      if (!occ_unspecified(k)) return(FALSE)
    }
    TRUE
  }

  for (t in seq_along(tables)) {
    schema <- tables[[t]]$schema
    tbl_tz <- tz_by_position(schema)

    for (i in seq_along(schema$names)) {
      nm <- schema$names[i]
      # (unname(): the types are a named vector, and identical() compares names)
      ty <- unname(schema$types[i])
      is_factor <- identical(ty, "DICTIONARY32")
      lvls <- if (is_factor) schema$factor_levels[[nm]] else NULL
      ty_tz <- if (identical(ty, "TIMESTAMP_MICROSECONDS")) tbl_tz[[i]]
      if (identical(ty, "TIMESTAMP_DAYS")) name_has_date <- c(name_has_date, nm)
      if (identical(ty, "BOOL8")) {
        n_occ <- n_occ + 1L
        occ_nm[[n_occ]] <- nm
        occ_t[[n_occ]] <- t
        occ_idx[[n_occ]] <- i - 1L
        occ_marker[[n_occ]] <- nm %in% tables[[t]]$unspecified
      }

      if (!(nm %in% all_names)) {
        all_names <- c(all_names, nm)
        name_types[[nm]] <- ty
        name_factor_levels[[nm]] <- lvls
        name_tz[nm] <- list(ty_tz)
        next
      }
      acc_tz <- name_tz[[nm]]  # the accumulated side's zone, for an error label
      name_tz[nm] <- list(tz_fold(acc_tz, ty_tz))

      acc_type <- name_types[[nm]]
      acc_lvls <- name_factor_levels[[nm]]
      res <- resolve_common_col_type(acc_type, ty, identical(acc_type, "DICTIONARY32"),
                                     is_factor, acc_lvls, lvls)
      if (!isTRUE(res$ok)) {
        # an unspecified logical takes the other side's type
        unspecified <- if (identical(acc_type, "BOOL8") && unspecified_partner_type(ty, lvls)) {
          earlier_unspecified(nm)
        } else if (identical(ty, "BOOL8") && unspecified_partner_type(acc_type, acc_lvls)) {
          occ_unspecified(n_occ)
        } else {
          FALSE
        }
        if (unspecified) {
          from_acc <- identical(ty, "BOOL8")
          res <- list(ok = TRUE, type = if (from_acc) acc_type else ty,
                      factor_levels = if (from_acc) acc_lvls else lvls)
        }
      }
      if (!isTRUE(res$ok)) {
        abort_bind_rows_incompatible(positions[[t]], nm, acc_type, ty, acc_lvls, lvls,
                                     tz1 = acc_tz %||% "UTC", tz2 = ty_tz %||% "UTC",
                                     call = call, labels = labels)
      }
      name_types[[nm]] <- res$type
      name_factor_levels[[nm]] <- res$factor_levels
    }
  }

  types <- vapply(all_names, function(nm) name_types[[nm]], character(1), USE.NAMES = FALSE)
  zones <- vapply(all_names, function(nm) name_tz[[nm]] %||% "UTC", character(1), USE.NAMES = FALSE)
  factor_levels <- name_factor_levels[!vapply(name_factor_levels, is.null, logical(1))]
  with_date <- types == "TIMESTAMP_MICROSECONDS" & all_names %in% name_has_date

  list(
    names = all_names,
    types = types,
    factor_levels = if (length(factor_levels) > 0) factor_levels else NULL,
    # vec_rbind(): an absent tzone becomes ""
    tz = tz_from_positions(all_names, types, tz_localize(zones)),
    cpu_tz = !all(vapply(zones[with_date], tz_is_utc, logical(1)))
  )
}

# Do a table's factor columns already carry the target's exact level sets? (Two
# DICTIONARY32 columns can have different levels, which needs a code remap.)
factor_levels_match_target <- function(source_factor_levels, target_factor_levels,
                                       names, types) {
  for (nm in names[types == "DICTIONARY32"]) {
    if (!identical(source_factor_levels[[nm]], target_factor_levels[[nm]])) {
      return(FALSE)
    }
  }
  TRUE
}

# `tbl` with the codes of the factor column `col_name` moved from
# `current_levels` onto `target_levels` (a superset). A code past the levels
# becomes NA.
remap_factor_column <- function(tbl, col_name, current_levels, target_levels) {
  col_idx <- match(col_name, tbl$schema$names) - 1L
  map <- as.integer(match(current_levels, target_levels))

  new_tbl_gpu(
    ptr = wrap_gpu_call("remap_factor_column", gpu_remap_codes(tbl$ptr, col_idx, map)),
    schema = tbl$schema,
    groups = tbl$groups,
    group_drop = tbl$group_drop %||% TRUE,
    exec_mode = "eager"
  )
}

# `tbl` (computed) with the columns, types, levels and zones of `target_schema`:
# missing columns are added as all-NA, others cast or remapped and reordered.
align_to_schema <- function(tbl, target_schema) {
  current_names <- tbl$schema$names
  current_types <- unname(tbl$schema$types)
  target_names <- target_schema$names
  target_types <- unname(target_schema$types)
  target_factor_levels <- target_schema$factor_levels
  # (read once: the steps below replace `tbl` and need not keep every column's levels)
  source_factor_levels <- tbl$schema$factor_levels

  if (identical(current_names, target_names) &&
      identical(current_types, target_types) &&
      factor_levels_match_target(source_factor_levels, target_factor_levels,
                                 target_names, target_types)) {
    # A zone-only difference is metadata: the GPU holds UTC instants either
    # way, so no column is touched.
    if (!tz_matches_target(tbl$schema, target_schema)) {
      tbl$schema$tz <- target_schema$tz
    }
    return(tbl)
  }

  # An unspecified logical column (checked by the caller) meets a partner's type
  # as all-NA of that type, which no cast from BOOL8 gives
  to_null <- which(current_names %in% target_names &
                     current_types == "BOOL8" &
                     target_types[match(current_names, target_names)] %in% join_unspecified_partner_types)
  if (length(to_null) > 0L) {
    new_ptr <- wrap_gpu_call("align_to_schema", {
      ptr <- tbl$ptr
      for (k in to_null) {
        ptr <- null_column_in_place(ptr, k - 1L,
                                    target_types[match(current_names[[k]], target_names)])
      }
      ptr
    })
    current_types[to_null] <- target_types[match(current_names[to_null], target_names)]
    tbl <- new_tbl_gpu(
      ptr = new_ptr,
      schema = list(names = current_names, types = current_types,
                    factor_levels = tbl$schema$factor_levels),
      exec_mode = "eager"
    )
  }

  missing_cols <- setdiff(target_names, current_names)
  if (length(missing_cols) > 0) {
    missing_types <- target_types[match(missing_cols, target_names)]
    tbl <- add_null_columns(tbl, missing_cols, missing_types)
    current_names <- c(current_names, missing_cols)
    current_types <- c(current_types, missing_types)
  }

  for (i in seq_along(target_names)) {
    nm <- target_names[i]
    source_levels <- source_factor_levels[[nm]]
    if (identical(target_types[i], "DICTIONARY32")) {
      # (an all-NA column added above has no levels to remap)
      if (!is.null(source_levels) && !identical(source_levels, target_factor_levels[[nm]])) {
        tbl <- remap_factor_column(tbl, nm, source_levels, target_factor_levels[[nm]])
      }
    } else if (!identical(current_types[match(nm, current_names)], target_types[i])) {
      tbl <- cast_column(tbl, nm, target_types[i], source_levels = source_levels)
    }
  }

  col_indices <- match(target_names, current_names) - 1L
  new_tbl_gpu(
    ptr = wrap_gpu_call("align_to_schema", gpu_select(tbl$ptr, col_indices)),
    schema = list(names = target_names, types = target_types,
                  factor_levels = target_factor_levels,
                  tz = target_schema$tz),
    exec_mode = "eager"
  )
}

# All-NA one-column tables of `n` rows, one per type. (gpu_make_null_column()
# takes physical types: a factor's GPU column is INT32.)
null_column_ptrs <- function(n, types) {
  lapply(unname(types), function(ty) gpu_make_null_column(n, gpu_physical_type(ty)))
}

# An all-NA table of `n` rows with a unified schema (a zero-column input's rows
# in bind_rows()).
null_table_for_schema <- function(schema, n) {
  new_ptr <- wrap_gpu_call("null_table_for_schema", {
    cols <- null_column_ptrs(n, schema$types)
    if (length(cols) == 1L) cols[[1L]] else gpu_bind_cols_impl(cols)
  })
  new_tbl_gpu(
    ptr = new_ptr,
    schema = schema[c("names", "types", "factor_levels")],
    exec_mode = "eager"
  )
}

add_null_columns <- function(tbl, col_names, col_types) {
  new_ptr <- wrap_gpu_call("add_null_columns", {
    gpu_bind_cols_impl(c(list(tbl$ptr), null_column_ptrs(nrow(tbl), col_types)))
  })
  new_tbl_gpu(
    ptr = new_ptr,
    schema = list(names = c(tbl$schema$names, col_names),
                  types = c(tbl$schema$types, col_types),
                  factor_levels = tbl$schema$factor_levels),
    exec_mode = "eager"
  )
}

# `tbl` with one column cast to `target_type`. Only a factor is ever cast to
# STRING (resolve_common_col_type()): its codes are decoded with
# `source_levels`, its own levels.
cast_column <- function(tbl, col_name, target_type, source_levels = NULL) {
  col_idx <- match(col_name, tbl$schema$names) - 1L
  decode <- identical(target_type, "STRING")
  # (outside the wrapped GPU call, which would reword it)
  if (decode && is.null(source_levels)) {
    stop("bind_rows(): cannot cast factor column '", col_name,
         "' to STRING -- its levels are unknown to cast_column().",
         call. = FALSE)
  }
  new_ptr <- wrap_gpu_call("cast_column", {
    if (decode) {
      gpu_decode_factor(tbl$ptr, col_idx, source_levels)
    } else {
      gpu_cast_column(tbl$ptr, col_idx, target_type)
    }
  })

  schema <- tbl$schema
  schema$types[col_idx + 1L] <- target_type
  if (decode) {
    schema$factor_levels[[col_name]] <- NULL
    if (length(schema$factor_levels) == 0L) schema$factor_levels <- NULL
  }
  new_tbl_gpu(
    ptr = new_ptr,
    schema = schema,
    groups = tbl$groups,
    group_drop = tbl$group_drop %||% TRUE,
    exec_mode = "eager"
  )
}

# The .id column alone: `source_names` repeated by each input's row count.
make_id_table <- function(id_col_name, source_names, row_counts) {
  id_df <- data.frame(x = rep(source_names, times = row_counts),
                      stringsAsFactors = FALSE)
  names(id_df) <- id_col_name
  tbl_gpu(id_df, lazy = FALSE)
}

# `result` with the .id column in front. An `.id` naming an existing column
# replaces that column in place (vctrs' `.names_to` rule): `out` then has a
# duplicated name for a moment, which is allowed while it is ungrouped, and the
# positional select drops the old column and puts the id in its slot.
add_id_column <- function(result, id_col_name, row_counts, source_names) {
  id_tbl <- make_id_table(id_col_name, source_names, row_counts)
  out <- gpu_bind_cols(id_tbl, result, .name_repair = "minimal")

  existing <- match(id_col_name, result$schema$names)
  if (!is.na(existing)) {
    n <- length(result$schema$names)
    positions <- seq_len(n + 1L)[-1L]
    positions[existing] <- 1L
    out <- push_op(out, ast_select(input_node(out), out$schema$names[positions],
                                   positions = positions))
  }
  out
}
