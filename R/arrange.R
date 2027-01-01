#' Order rows using column values
#'
#' `arrange()` orders the rows of a GPU table by the values of the columns you
#' name, as `dplyr::arrange()` does. The sort runs on the GPU.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Columns to sort by. A bare column, `desc(column)`, `pick()` of
#'   columns, and `-column` of a numeric or logical column sort on the GPU.
#'   Any other expression, such as `arrange(x + y)` or `-column` of a factor,
#'   string or date column (where R's `-` warns or errors), is evaluated by
#'   dplyr on the CPU. The first key is the
#'   primary sort key, the second breaks its ties, and so on.
#' @param .by_group If `TRUE` and `.data` is grouped, sort by the grouping
#'   columns first (ascending), then by `...`. Default is `FALSE`.
#' @param .locale The locale to sort character vectors in. `NULL` (the default)
#'   and `"C"` sort by byte order on the GPU; any other locale is sorted by
#'   dplyr on the CPU (with stringi).
#'
#' @return A `tbl_gpu` with the rows reordered and the groups of `.data`. The
#'   sorted result is new GPU memory (about twice the table size at peak).
#'
#' @details
#' ## Sort order
#' - Ascending by default; `desc(column)` or `-column` sorts descending.
#' - With several keys, the first is the primary key, the second breaks its
#'   ties, and so on.
#' - The sort is stable: rows that tie keep their original order.
#'
#' ## Missing values
#' `NA` and `NaN` sort last, in ascending and in descending order, as in
#' dplyr.
#'
#' ## Memory usage
#' The arrange operation requires approximately 2x the table size in GPU memory:
#' - Original table
#' - Sort indices (4 bytes per row)
#' - New sorted table
#'
#' For very large tables, consider filtering to reduce size before sorting.
#'
#' ## Rows that are already in order
#' `arrange()` skips the sort when the rows are already in order. Grouped
#' `summarise()` and `count()`, window functions, `distinct()` and
#' `n_distinct()` in an ungrouped `summarise()` skip work in the same way. The
#' GPU checks the order each time, for tables above a size set per operation
#' (10,000 to 4 million rows). On unsorted data the check adds about 0.05 ms.
#' Joins don't use it, nor does `distinct()` on string keys. Grouped
#' `summarise()`, `count()`, `distinct()` and `n_distinct()` don't when a column
#' that they group by or compare is a double.
#'
#' ## Speed of sorting text
#' From 10,000 rows on, `arrange()` and the window functions sort much faster
#' when the first sort column is text whose values repeat a lot. Other text, and
#' text columns after the first, don't gain, and a check usually adds a fraction
#' of a millisecond. Two kinds of text get slower. Long text whose values are
#' all different (from 1,000 bytes) takes just under 1 ms more per 100 MB. And a
#' column took up to 1.9 times as long when equally common values fill most of
#' its rows and thousands of longer ones that share a long start, such as links
#' with a session id, occur once.
#'
#' ## Supported column types
#' Every column type a GPU table holds can be a sort key: double, integer,
#' integer64, character, logical, factor, `Date` and `POSIXct`. A factor sorts
#' by the order of its levels, as in dplyr.
#'
#' Character columns sort by byte (UTF-8) order, which is dplyr's default
#' `"C"` locale. Another `.locale`, or `options(dplyr.legacy_locale = TRUE)`,
#' sorts in dplyr on the CPU.
#'
#' @seealso
#' \code{\link{filter.tbl_gpu}} for filtering rows,
#' \code{\link{select.tbl_gpu}} for selecting columns,
#' \code{\link{collect.tbl_gpu}} for retrieving results
#'
#' @export
#' @importFrom dplyr arrange desc
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#'
#' # Sort by single column (ascending)
#' sorted <- gpu_mtcars |>
#'   arrange(mpg) |>
#'   collect()
#'
#' # Sort descending
#' sorted_desc <- gpu_mtcars |>
#'   arrange(desc(mpg)) |>
#'   collect()
#'
#' # Multiple columns: primary and secondary sort keys
#' sorted_multi <- gpu_mtcars |>
#'   arrange(cyl, desc(mpg)) |>
#'   collect()
#'
#' # With grouped data
#' grouped_sort <- gpu_mtcars |>
#'   group_by(cyl) |>
#'   arrange(mpg, .by_group = TRUE) |>
#'   collect()
arrange.tbl_gpu <- function(.data, ..., .by_group = FALSE, .locale = NULL) {
  if (!is.null(.subset2(.data, "col_attrs")) && col_names_move(.data)) {
    return(rowwise_cpu(.data, "arrange", reason = col_names_reason(.data)))
  }
  dots <- rlang::enquos(...)
  if (length(dots) > 0L) check_unique_input_names(.data)

  # The GPU sort is byte order, dplyr's "C" locale. Another `.locale` (or an invalid
  # one, which dplyr must reject, even with no dots) runs in dplyr, and so does the
  # deprecated system-locale option, which only applies while `.locale` is NULL.
  legacy_locale <- is.null(.locale) && isTRUE(getOption("dplyr.legacy_locale"))
  if (legacy_locale || !(is.null(.locale) || identical(.locale, "C"))) {
    reason <- "only the C locale (byte order) sorts on the GPU; dplyr applies the other collation."
    return(arrange_fallback(.data, dots, .by_group, .locale, reason))
  }

  if (length(dots) == 0) {
    # `arrange(group_by(df, g), .by_group = TRUE)` still sorts by the groups
    if (isTRUE(.by_group) && length(.subset2(.data, "groups")) > 0) {
      return(push_op(.data, ast_arrange(input_node(.data), list(), .subset2(.data, "groups"))))
    }
    return(.data)
  }

  schema <- current_schema(.data)
  user_dots <- dots

  # A call whose head is a function of the user's, not the native op (a local
  # `abs()`), is dplyr's to run, before any rewrite. dplyr strips a top-level
  # desc() by name, so that head is not looked up.
  screened <- dots
  for (i in seq_along(dots)) {
    q <- .subset2(dots, i)
    if (is.call(.subset2(q, 2L)) && rlang::quo_is_call(q, "desc", n = 1L, ns = c("", "dplyr"))) {
      screened[[i]] <- rlang::new_quosure(.subset2(q, 2L)[[2L]], attr(q, ".Environment"))
    }
  }
  shadowed <- shadow_screen_text(screened)
  if (!is.null(shadowed)) {
    return(arrange_fallback(.data, user_dots, .by_group, .locale, shadowed))
  }

  dots <- colwise_rewrite_dots(dots, schema)

  # `x`, `desc(x)`, `-x` and a resolvable top-level pick() (one ascending key per
  # column) are native; anything else is evaluated by dplyr. Decided before any op
  # is pushed, so the fallback reruns the whole call.
  sort_specs <- list()
  for (quo in dots) {
    picked <- resolve_pick_call(quo, schema)
    if (!is.null(picked)) {
      sort_specs <- c(sort_specs, lapply(picked, function(col) {
        list(col_name = col, descending = FALSE)
      }))
    } else if (arrange_dot_is_native(quo, schema)) {
      expr <- rlang::quo_get_expr(quo)
      spec <- if (is.symbol(expr)) {
        list(col_name = as.character(expr), descending = FALSE)
      } else {
        list(col_name = as.character(expr[[2L]]), descending = TRUE)
      }
      if (!spec$col_name %in% schema$names) {
        # Not a column. A name bound in the dot's environment is a value dplyr
        # sorts by (or ignores, a NULL); anything else is dplyr's error.
        env <- rlang::quo_get_env(quo)
        kind <- certain_binding_kind(spec$col_name, env)
        if (identical(kind, "unbound") || identical(kind, "missing")) {
          parent <- if (kind == "unbound") object_not_found_error(spec$col_name) else missing_arg_error(spec$col_name, env)
          arrange_abort_missing(parent, quo, user_dots, if (isTRUE(.by_group)) length(.subset2(.data, "groups")) else 0L)
        }
        bound <- tryCatch(list(get(spec$col_name, envir = env, inherits = TRUE)), error = function(e) NULL)
        if (!is.null(bound) && is.null(bound[[1L]]) && !rlang::quo_is_call(quo, "-", n = 1L)) {
          next
        }
        reason <- paste0("`", spec$col_name, "` is not a column: dplyr sorts by the value it is bound to.")
        return(arrange_fallback(.data, user_dots, .by_group, .locale,
                                structure(reason, expr = notice_expr_text(quo))))
      }
      sort_specs <- c(sort_specs, list(spec))
    } else {
      # (a key that certainly reads a missing column is dplyr's error, not a reason
      # to run on the CPU)
      key <- rlang::quo_get_expr(quo)
      if (rlang::quo_is_call(quo, "desc", n = 1L, ns = c("", "dplyr"))) key <- key[[2L]]
      miss <- expr_first_certain_missing(key, rlang::quo_get_env(quo), schema)
      if (!is.null(miss)) {
        arrange_abort_missing(missing_name_error(miss, schema$names), quo, user_dots,
                              if (isTRUE(.by_group)) length(.subset2(.data, "groups")) else 0L)
      }
      return(arrange_fallback(.data, user_dots, .by_group, .locale,
                              structure(arrange_key_reason(quo, schema), expr = notice_expr_text(quo))))
    }
  }

  # `arrange(pick(NULL))` selects no column: nothing to sort by, unless
  # `.by_group = TRUE`
  if (length(sort_specs) == 0 && !(isTRUE(.by_group) && length(.subset2(.data, "groups")) > 0)) {
    return(.data)
  }

  # lower_arrange() puts the group columns first
  groups_for_arrange <- character()
  if (isTRUE(.by_group) && length(.subset2(.data, "groups")) > 0) {
    groups_for_arrange <- .subset2(.data, "groups")
  }

  push_op(.data, ast_arrange(input_node(.data), sort_specs, groups_for_arrange))
}

# Whole-call CPU fallback with the user's original dots.
arrange_fallback <- function(.data, dots, .by_group, .locale, reason) {
  gpu_fallback("arrange", .data, function(tbl) {
    dplyr::arrange(tbl, !!!dots, .by_group = .by_group, .locale = .locale)
  }, reason = reason)
}

# dplyr's error for a sort key that is no column and bound nowhere: arrange()
# evaluates each key as `..<i> = <key>` in a mutate() of the ungrouped data, a
# `.by_group` call's `n_groups` group columns first. `parent`: the error the key
# raises.
arrange_abort_missing <- function(parent, quo, user_dots, n_groups) {
  expr <- rlang::quo_get_expr(quo)
  # (a rewritten dot is looked up by its expression)
  at <- which(vapply(user_dots, function(u) identical(rlang::quo_get_expr(u), expr), logical(1)))
  i <- (if (length(at) > 0L) at[[1L]] else 1L) + n_groups
  # (dplyr strips desc() before the key is evaluated)
  if (rlang::quo_is_call(quo, "desc", n = 1L, ns = c("", "dplyr"))) {
    expr <- expr[[2L]]
  }
  rlang::abort(
    c(i = paste0("In argument: `..", i, " = ", mutate_error_expr_label(expr), "`.")),
    class = "dplyr:::mutate_error", parent = parent,
    call = verb_error_call(parent.frame())
  )
}

# Is this dot `x`, `desc(x)` / `dplyr::desc(x)`, or `-x` of a numeric or logical
# column?
arrange_dot_is_native <- function(quo, schema) {
  expr <- rlang::quo_get_expr(quo)
  if (is.symbol(expr)) {
    return(TRUE)
  }
  if (!rlang::is_call(expr) || length(expr) != 2L || !is.symbol(expr[[2]])) {
    return(FALSE)
  }
  head <- expr[[1]]
  if (rlang::is_call(head, "::") && identical(head[[2]], quote(dplyr))) {
    head <- head[[3]]
  }
  if (!is.symbol(head) || !as.character(head) %in% c("desc", "-")) {
    return(FALSE)
  }
  # `-x` is arithmetic: on a factor column dplyr warns and keeps the input order
  if (identical(as.character(head), "-")) {
    col <- as.character(expr[[2]])
    type <- unname(schema$types[match(col, schema$names)])
    if (length(type) == 1L && !is.na(type)) {
      if (type == "DICTIONARY32") {
        neg <- ir_call("-", list(ir_col(col)))
        return(ir_factor_rule(neg, schema) != "cpu")
      }
      # an error in R for a string or a Date/POSIXct: dplyr raises it
      if (type == "STRING" || startsWith(type, "TIMESTAMP_")) {
        return(FALSE)
      }
    }
    return(TRUE)
  }
  TRUE
}

# Why the sort key `quo` is not native: arrange's own rule, after the first
# function the key calls on a column that has no GPU handler anywhere. Nothing is
# evaluated.
arrange_key_reason <- function(quo, schema) {
  rule <- "sort key must be a column, `desc()` of one or `-` of one on the GPU"
  # a `-` R does not define for the column's type
  expr <- rlang::quo_get_expr(quo)
  if (rlang::is_call(expr, "-", n = 1L) && is.symbol(expr[[2L]])) {
    type <- unname(schema$types[match(as.character(expr[[2L]]), schema$names)])
    if (length(type) == 1L && !is.na(type) && (type == "STRING" || startsWith(type, "TIMESTAMP_"))) {
      label <- switch(type, STRING = "character", TIMESTAMP_DAYS = "Date",
                      TIMESTAMP_MICROSECONDS = "POSIXct", "date-time")
      return(sprintf("`-` is not defined for a %s column in R; dplyr raises the error.", label))
    }
  }
  missing_fn <- function(e) {
    if (inherits(e, "quosure")) {
      e <- rlang::quo_get_expr(e)
    }
    if (!is.call(e) || rlang::is_missing(e) || is_data_pronoun_call(e) || is_env_pronoun_call(e)) {
      return(NULL)
    }
    name <- call_head_name(e)
    # (column selections and function bodies are never a sort expression)
    if (!is.null(name) && name %in% c("~", "function", "across", "if_any", "if_all", "pick", "c_across")) {
      return(NULL)
    }
    for (a in as.list(e)[-1L]) {
      if (!rlang::is_missing(a)) {
        hit <- missing_fn(a)
        if (!is.null(hit)) {
          return(hit)
        }
      }
    }
    if (!is.null(name) && !fallback_has_gpu_handler(name) && expr_has_column_ref(e, schema)) {
      return(name)
    }
    NULL
  }
  fn <- missing_fn(rlang::quo_get_expr(quo))
  if (is.null(fn)) {
    paste0("a ", rule, "; dplyr evaluates this one.")
  } else {
    sprintf("%s A %s.", fallback_no_gpu_text(fn), rule)
  }
}
