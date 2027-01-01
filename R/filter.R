#' Keep rows that match a condition
#'
#' `filter()` keeps the rows of a GPU table where every condition is `TRUE`, as
#' `dplyr::filter()` does. The conditions listed under "Supported
#' expressions" run on the GPU, within the limits stated there, with dplyr's
#' rules for which rows are kept and for `NA` (see "NA semantics" below).
#' Other conditions run in dplyr on the CPU.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Logical expressions to filter by (see "Supported expressions"
#'   below). Multiple expressions, whether passed as separate dots or
#'   combined with `&` within one dot, are combined with AND (a row is kept
#'   only if every expression is `TRUE` for it).
#' @param .by Optional grouping columns for this call only (tidyselect), run
#'   on the GPU: `filter(df, x > mean(x), .by = g)` gives the same rows as
#'   `df |> group_by(g) |> filter(x > mean(x)) |> ungroup()`, and the result
#'   is ungrouped. Supplying `.by` when `.data` is already grouped (via
#'   `group_by()`) is an error, as in dplyr.
#' @param .preserve Whether to keep the groups the filter emptied. With `TRUE`,
#'   a `group_by()`-grouped result keeps the input's group keys (empty groups
#'   included) for `group_data()`, `collect()` and `summarise()`, like dplyr
#'   (see [group_by.tbl_gpu()] for what carries them on). `FALSE` recomputes
#'   the groups from the remaining rows.
#'
#' @return A `tbl_gpu` object containing only rows where all conditions are TRUE.
#'   The GPU memory for the filtered result is newly allocated.
#'
#' @details
#' ## Supported expressions
#' All the conditions of one `filter()` call are combined into a single
#' predicate and evaluated together on the GPU, however many dots there are
#' and however deeply they nest. These run on the GPU:
#' \itemize{
#'   \item Comparisons: `==`, `!=`, `<`, `<=`, `>`, `>=` -- against a
#'     literal, another column, an R variable, or an arithmetic
#'     expression (`(x - y) > 0`); for strings, see the string item below
#'   \item Logic: `&`, `|`, `!`, `xor()`, nested to any depth
#'     (`x > 2 & (y < 5 | z == 1)`); `&&`/`||` are an error that points at
#'     `&`/`|`
#'   \item `is.na()`
#'   \item `%in%`, including a set containing `NA` (as in R, `%in%` is never
#'     `NA`: an `NA` value is `TRUE` when the set contains `NA` and `FALSE`
#'     otherwise) and an empty set (`character(0)`, `c()`, etc.: `FALSE` for
#'     every row, `NA` rows included)
#'   \item `between(x, lo, hi)` (dplyr's definition: `x >= lo & x <= hi`,
#'     with its `NA` propagation), `near(x, y, tol = )`
#'     (`abs(x - y) < tol`, as `dplyr::near()`)
#'   \item String comparisons, against a literal or another string column.
#'     `==`, `!=`, `%in%` and `between()` always run on the GPU. `<`, `<=`,
#'     `>` and `>=` compare strings in byte order on the GPU, while R uses
#'     the session's collation, so they run on the GPU only when
#'     `Sys.getlocale("LC_COLLATE")` is `"C"` or `"POSIX"`; under any other
#'     collation (`"en_US.UTF-8"`, say) the call runs in dplyr on the CPU.
#'     The same holds for `min()` and `max()` of a string column.
#'     Which patterns of `grepl()` run on the GPU, and where it differs from R,
#'     is under "Regular expressions" in [mutate.tbl_gpu()]
#'   \item Column-vs-column comparisons for every operator above
#'   \item Math on columns inside a predicate (`+ - * / %% %/% ^`, `sqrt`,
#'     `log`, `abs`, etc. -- the same set `mutate()` supports)
#'   \item `if_else()`, `case_when()`, `coalesce()`, `na_if()`,
#'     `case_match()`, `recode()` (scalar literal shapes), `recode_values()`, `replace_values()`,
#'     `replace_when()` -- the same conditional/vector functions `mutate()`
#'     supports (see its own docs for the exact type-unification rules),
#'     usable anywhere inside a predicate, including as the whole predicate
#'     itself (e.g. `filter(case_when(x > 1 ~ TRUE, .default = FALSE))`)
#'   \item `when_any(...)`/`when_all(...)` -- particularly useful inside
#'     `filter()` to combine several comma-separated conditions with `|`
#'     instead of `&` (e.g. `filter(when_any(x > 10, y < 0))`)
#'   \item The `.data`/`.env` pronouns, and ordinary R symbols (a bare name
#'     that matches a column resolves to that column; otherwise it is
#'     looked up as an R variable: columns shadow the environment, as in
#'     dplyr)
#'   \item Window and aggregate functions, anywhere inside a predicate,
#'     also next to plain column comparisons in the same dot
#'     (`filter(x > mean(x) & y < 5)`):
#'     `row_number()`/`row_number(x)`, `min_rank()`/`dense_rank()`/
#'     `percent_rank()`/`cume_dist()`, `lag()`/`lead()`,
#'     `cumsum()`/`cummax()`/`cummin()`/`cumprod()`/`cummean()`/
#'     `cumall()`/`cumany()`/`consecutive_id()`, `ntile()`,
#'     `mean()`/`sum()`/`min()`/`max()`/`n()`/`sd()`/`var()`/`median()`/
#'     `n_distinct()`/`first()`/`last()`/`nth()` -- the same set `mutate()`
#'     supports (see its own docs for exact semantics/argument support),
#'     evaluated per group when `.data` is grouped (with `group_by()` or
#'     `.by`, which behave the same). As in dplyr, a grouped filter keeps
#'     the original row order; it does not reorder rows by group.
#' }
#' Comparing a number with a string (`filter(mpg > "2")`) compares them as
#' strings, as R does; that call runs in dplyr on the CPU.
#'
#' ## Multi-dot semantics with window/aggregate predicates
#' Multiple dots (or multiple `&`-joined predicates within one dot) are
#' combined with AND, and, as in dplyr, every dot is evaluated against the
#' same input rows, never against the rows an earlier dot left. So
#' `filter(x > 0, cumsum(x) < 10)` computes `cumsum(x)` over every row of
#' the input, then combines that with `x > 0`; it does not keep `x > 0`
#' first and compute `cumsum()` over the remaining rows (which would usually
#' give a smaller cumulative sum and a different result).
#'
#' ## NA semantics
#' `filter()` keeps a row only if its combined predicate is `TRUE` (not
#' `FALSE` and not `NA`), as in dplyr:
#' \itemize{
#'   \item `filter(x > 5)` drops rows where `x` is `NA` (the comparison is
#'     `NA`, and `NA` isn't kept)
#'   \item `&`/`|` use R's three-valued logic: `NA & FALSE` is
#'     `FALSE`, `NA | TRUE` is `TRUE`, `NA & TRUE`/`NA | FALSE`/`NA & NA`/
#'     `NA | NA` are all `NA`
#'   \item `filter(x > 2 | is.na(x))` is the idiom for "keep NA rows too",
#'     as in dplyr
#'   \item `%in%` never gives `NA` (see "Supported expressions" above), as
#'     R's `%in%` and `match()`
#'   \item `filter(TRUE)` returns `.data` unchanged, with no GPU work;
#'     `filter(FALSE)` and `filter(NA)` both return zero rows
#' }
#' A floating `NaN` (e.g. a computed `0/0`) stays a value on the GPU, but
#' `is.na()`, the six comparisons, `coalesce()` and the logical operators `!`,
#' `&` and `|` read it as missing, as in R: `NaN > 1` is `NA` (the row is
#' dropped) and `is.na(NaN)` is `TRUE`.
#' `is.nan()` runs on the GPU too.
#'
#' ## Conditions that run on the CPU
#' A condition outside the list above (an R function with no GPU version,
#' for example) is handled in one of two ways. A dot that reads no table
#' column (a pre-computed logical vector, `rep(TRUE, n)`) is evaluated once in
#' R, with no data mask: a logical scalar is a constant predicate. On an
#' ungrouped `filter()` a logical vector is a row mask: all the vectors of one
#' call are sized against the input table (a wrong size is dplyr's own error)
#' and combined with `&` with the call's other predicates, which see the same
#' input rows. On a grouped, `.by` or rowwise table, or in `filter_out()`, a
#' logical vector runs the whole call in dplyr. A dot that reads a table
#' column but can't run on the GPU, or that visibly calls something
#' reaching the data mask by name (`exists("x")`, `get("ok")`), runs the whole
#' call in dplyr on the CPU (see `getOption("cuplyr.fallback")` below to be
#' notified when it does). The check reads the dot's syntax, so an alias of
#' such a function or a user function calling it is not seen and has no data
#' mask when the dot names no column. A
#' lazy `.data` with pending operations runs them early, on the GPU, when a
#' logical vector needs the row count (a plan break, see
#' `getOption("cuplyr.plan_break")`).
#'
#' ## `options(cuplyr.fallback = ...)`
#' Controls whether a CPU fallback (the one described above, and every other
#' verb that runs in dplyr on the CPU) notifies the caller. One of:
#' \itemize{
#'   \item `"silent"` (default) - no notification
#'   \item `"warn"` (or `"warning"`) - emits a warning naming the verb, the
#'     expression, the reason and the size collected
#'   \item `"error"` - `stop()`s instead of falling back
#' }
#' A lazy plan that only runs early on the GPU is a plan break, reported under
#' `options(cuplyr.plan_break = )` instead. See [cuplyr-fallback].
#'
#' ## Performance
#' Filtering on the GPU is highly parallel. For the best performance, use
#' the conditions listed under "Supported expressions", which run on the
#' GPU, rather than ones that run in dplyr on the CPU.
#'
#' @seealso
#' \code{\link{mutate.tbl_gpu}} for creating new columns,
#' \code{\link{select.tbl_gpu}} for selecting columns,
#' \code{\link{collect.tbl_gpu}} for retrieving results
#'
#' @export
#' @importFrom dplyr filter
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#'
#' # Filter with single condition
#' efficient_cars <- gpu_mtcars |>
#'   filter(mpg > 25)
#'
#' # Multiple conditions (combined with AND)
#' result <- gpu_mtcars |>
#'   filter(mpg > 20) |>
#'   filter(cyl == 4) |>
#'   collect()
#'
#' # Compare two columns
#' gpu_cars <- tbl_gpu(cars)
#' fast_stops <- gpu_cars |>
#'   filter(dist < speed) |>
#'   collect()
filter.tbl_gpu <- function(.data, ..., .by = NULL, .preserve = FALSE) {
  if (!is.null(.subset2(.data, "col_attrs")) && col_names_move(.data)) {
    return(rowwise_cpu(.data, "filter", reason = col_names_reason(.data)))
  }
  # (an argument that wasn't given is the NULL quosure, which skips an enquo())
  by_quo <- if (missing(.by) && is.null(substitute(.by))) null_quo else rlang::enquo(.by)
  filter_impl(.data, rlang::quos(..., .ignore_empty = "all"), by_quo, .preserve,
              complement = FALSE, call = rlang::current_env())
}

#' Drop rows that match a condition
#'
#' The complement of [filter.tbl_gpu()], like `dplyr::filter_out()`: all
#' conditions are combined with AND first, then the rows where that
#' combination is `TRUE` are dropped. Rows where it is `FALSE` or `NA` are
#' kept (so this is not `filter(!cond)`). With no conditions every row is
#' dropped. It runs like `filter()`: the same conditions run on the GPU,
#' with the same window predicates, `.by`, CPU fallbacks, and eager and lazy
#' modes.
#'
#' @inheritParams filter.tbl_gpu
#' @param ... Logical expressions; rows where all of them are `TRUE` are
#'   dropped.
#' @return A `tbl_gpu` object without the rows where all conditions are TRUE.
#'
#' @export
#' @importFrom dplyr filter_out
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' df <- data.frame(g = c("a", "a", "b", "b", "c"), x = c(5, 3, 8, 1, 6), y = 1:5)
#' gpu_df <- tbl_gpu(df)
#'
#' # drops the rows where the condition is TRUE, the opposite of filter()
#' gpu_df |> filter_out(x > 4) |> collect()
filter_out.tbl_gpu <- function(.data, ..., .by = NULL, .preserve = FALSE) {
  if (!is.null(.subset2(.data, "col_attrs")) && col_names_move(.data)) {
    return(rowwise_cpu(.data, "filter_out", reason = col_names_reason(.data)))
  }
  by_quo <- if (missing(.by) && is.null(substitute(.by))) null_quo else rlang::enquo(.by)
  filter_impl(.data, rlang::quos(..., .ignore_empty = "all"), by_quo, .preserve,
              complement = TRUE, call = rlang::current_env())
}

# The engine behind filter() and filter_out(). `complement = TRUE` is filter_out(): every
# dot's predicate is ANDed into one expression P and the single pushed predicate is
# `is.na(P) | !P`.
#
# `.preserve = TRUE`, or a `.drop = FALSE` table, on a group_by() table fixes the input's
# group keys on the result when a group can have been lost (as slice() does, see
# row_slice_prepare()); every other exit drops them.
filter_impl <- function(.data, dots, by_quo, .preserve, complement, call) {
  check_unique_input_names(.data, call)
  # (the reasons this call's dots record for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  if (is_rowwise_gpu(.data)) {
    return(filter_rowwise(.data, dots, by_quo, .preserve, complement, call))
  }
  # dplyr keeps a `.drop = FALSE` table's whole group structure whatever `.preserve` says,
  # so those tables take the same route (row_slice_prepare() computes a lazy input first,
  # so its plan runs once; a plan over a parquet scan stays lazy, and only its group keys
  # are computed).
  prep <- row_slice_prepare(.data, .preserve, eligible = quo_is_null_fast(by_quo), lazy_keys = TRUE)
  .data <- prep$data
  out <- filter_run(.data, dots, by_quo, .preserve, complement, call)
  row_slice_finish(out, prep)
}

# filter()/filter_out() of a rowwise table: the predicates are evaluated once per row,
# which for an elementwise predicate is the vectorised filter. The native attempt is
# filter_run() with the rowwise vars protected (it treats the table as ungrouped), after
# rowwise_rewrite_dots() turned the row aggregates into horizontal GPU ops; anything else (`.by`, `.preserve`, a window call, a constant that is not a single
# logical, ...) runs the whole call in dplyr.
filter_rowwise <- function(.data, dots, by_quo, .preserve, complement, call) {
  cpu <- function(reason = NULL) filter_cpu_fallback(.data, dots, by_quo, .preserve, complement, reason = reason)
  if (!quo_is_null_fast(by_quo) || !identical(.preserve, FALSE)) {
    return(cpu())
  }
  # a function of the user's with a native op's name runs in dplyr
  shadowed <- shadow_screen_text(dots)
  if (!is.null(shadowed)) {
    return(cpu(shadowed))
  }
  exact <- rowwise_exact_sums(.data, dots, FALSE, "filter")
  if (!is.null(exact$now)) {
    return(plan_back_to_lazy(filter_rowwise(exact$now, dots, by_quo, .preserve, complement, call)))
  }
  rw <- if (exact$rewritten) exact$rw else rowwise_rewrite_dots(.data, dots, named = FALSE)
  if (is.null(rw)) {
    return(rowwise_rerun(cpu, dots))
  }
  res <- rowwise_attempt(function() {
    filter_run(.data, rw, by_quo, .preserve, complement, call)
  })
  if (is.null(res)) rowwise_rerun(cpu, dots) else res
}

# A `tbl_gpu` without its fixed group keys.
drop_fixed_keys <- function(x) {
  cls <- class(x)
  x <- unclass(x)
  x$fixed_keys <- NULL
  structure(x, class = cls)
}

# filter_impl()'s body. Every exit may hand back its input unchanged; the caller sets or
# drops the fixed keys.
filter_run <- function(.data, dots, by_quo, .preserve, complement, call) {
  # What a CPU fallback starts from: the call as the user wrote it. `inline` holds the
  # values of the column-free dots already evaluated. (filter_dot_error() and
  # mutate_dot_error() read `dots`, `i`, `user_dots`, `fallback_data`, `verb_groups`,
  # `by_given` and `rowwise` from this frame.)
  user_dots <- dots
  fallback_data <- .data
  inline <- NULL
  cpu <- function(reason = fallback_failed_reason(
    user_dots, "a predicate has a form the GPU engine does not support (or is not a logical column expression)."
  )) {
    filter_cpu_fallback(fallback_data, user_dots, by_quo, .preserve, complement, reason = reason, inline = inline)
  }
  verb <- if (complement) "filter_out" else "filter"

  # A named dot is only fine when its expression is a logical literal.
  nms <- names(dots)
  if (!is.null(nms) && any(nzchar(nms)) &&
      any(nzchar(nms) & !vapply(dots, function(q) is.logical(rlang::quo_get_expr(q)), logical(1)))) {
    return(cpu("a named input that is not a logical literal is checked by dplyr."))
  }

  # `.by` is checked before the zero-dots return: dplyr raises its grouped-`.data` error
  # for filter() with no dot too.
  by_given <- !quo_is_null_fast(by_quo)
  by_cols <- resolve_by(.data, by_quo, ".by", call = call)
  # (a rowwise table's groups are its rowwise vars: nothing is computed over them)
  rowwise <- is_rowwise_gpu(.data)
  verb_groups <- if (by_given) by_cols else if (rowwise) character() else .subset2(.data, "groups")

  if (by_given && isTRUE(.preserve)) {
    return(cpu("`.by` together with `.preserve = TRUE` is checked by dplyr."))
  }
  # A table with no columns has no cudf column to mask: dplyr runs the call
  # (on a stand-in of the same height) and only the surviving count is kept.
  if (complement && length(current_schema(.data)$names) == 0L) {
    return(cpu("filter_out() of a table with no columns is evaluated by dplyr."))
  }
  if (length(current_schema(.data)$names) == 0L && !is.null(.subset2(.data, "nrow"))) {
    # no predicate keeps every row: the table itself, nothing to evaluate
    if (length(dots) == 0L) return(.data)
    return(cpu("a table with no columns is evaluated by dplyr."))
  }

  # A call whose head resolves to a function of the user's rather than the native op
  # (a local `abs()`) is dplyr's to run, whole, before any rewrite. (A rowwise table's
  # dots were screened by filter_rowwise(), then rewritten.)
  if (!rowwise) {
    shadowed <- shadow_screen_text(dots)
    if (!is.null(shadowed)) {
      return(cpu(shadowed))
    }
  }

  # top_n()/top_frac() with a `wt` that parsing would evaluate more often than dplyr
  # does runs whole in dplyr, before anything is parsed.
  declined <- top_n_rank_decline(dots, .data)
  if (!is.null(declined)) {
    return(cpu(declined))
  }

  # dplyr evaluates a predicate once per group, the native path folds a column-free call
  # once; only a pure call is the same either way, so a grouped or `.by` call with any
  # other runs whole in dplyr.
  if (length(verb_groups) > 0L) {
    impure <- impure_const_call_text(dots, current_schema(.data))
    if (!is.null(impure)) {
      return(cpu(impure))
    }
    # (every column-free call is pure, so a fold that warns may be given up)
    fallback_mark_screened()
  } else if (!rowwise) {
    # (marked only when `n` and `wt` are both pure, so an impure `n` keeps its one
    # evaluation)
    top_n_rank_mark_screened(dots, .data)
  }

  if (length(dots) == 0 && !complement) return(.data)

  # across()/if_any()/if_all()/pick()/cur_*() (R/across.R): an unsupported shape sends the
  # whole call to dplyr, before `.data` is touched.
  dots <- colwise_rewrite_dots(dots, current_schema(.data))
  # (one all.names() walk, dots_scan(): 0 or 1 when the dots mention none of the names the
  # next screens look for, which then pass them all unchanged; 1 when one names min() or
  # max())
  scan <- if (length(dots) > 0L) dots_scan(dots) else 2L
  plain <- scan < 2L
  if (!plain) {
    dots <- rewrite_context_dots(dots, verb_groups)
  }
  dots <- rewrite_top_n_rank_dots(dots, .data)
  if (!plain && dots_need_fallback(dots)) {
    return(cpu(fallback_failed_reason(user_dots, across_fallback_default)))
  }

  # Substitution runs before expansion here so the if_any()/if_all() piece
  # check can type cur_group_id() pieces; the helper column is excluded from
  # `.cols`'s selectable set alongside the group columns.
  cgid <- if (plain) {
    list(data = .data, dots = dots, used = FALSE)
  } else {
    substitute_cur_group_id(.data, dots, verb_groups, by = by_given, rowwise = rowwise)
  }
  .data <- cgid$data
  dots <- if (plain) {
    expand_plain_dots(cgid$dots)
  } else {
    expand_across_dots(cgid$dots, current_schema(.data), c(verb_groups, cgid$helper_name), "filter")
  }
  if (isTRUE(attr(dots, "needs_fallback"))) {
    return(cpu(fallback_failed_reason(user_dots, across_fallback_default)))
  }
  # A min()/max(na.rm = TRUE) predicate goes to dplyr after the parse (the window plan
  # below), and the parse folds the column-free calls of every dot (a grouped call was
  # screened above): narm_screen()
  if (length(verb_groups) == 0L && !rowwise) {
    impure <- narm_screen(dots, current_schema(.data),
                          mentions = if (plain) scan == 1L else minmax_dots_mention(dots))
    if (!is.null(impure)) {
      return(cpu(impure))
    }
  }

  # Temp columns (the cur_group_id() helper, those of window calls and of a logical vector)
  # extend the schema for the rest of the call; the trailing select drops them.
  schema <- current_schema(.data)
  real_orig_names <- if (isTRUE(cgid$used)) set_diff(schema$names, cgid$helper_name) else schema$names

  # Parse every dot before any GPU work. Window calls are found here, before any
  # ir_is_const() test: `n() > 2` reads no column, so it would pass for a constant.
  # `origin` is the user's dot of each parsed dot, `causes` what an unparsed one recorded.
  parsed <- vector("list", length(dots))
  inline_consts <- list()
  window_idx <- integer()
  origin <- attr(dots, "provenance")$origin %||% seq_along(dots)
  causes <- NULL

  # A dot that reads no column is evaluated here, once, at its position (dplyr's order),
  # and not parsed (the parser would fold it a second time). The value or the error is
  # recorded for the checks below, and for the dplyr fallbacks, which get the value inlined
  # (`inline`). After an error nothing more is evaluated: dplyr stops there.
  standalone <- vector("list", length(dots))
  errored <- NA_integer_
  for (i in seq_along(dots)) {
    if (!rowwise && filter_dot_is_column_free(dots[[i]], schema)) {
      res <- filter_free_eval(dots[[i]])
      standalone[i] <- list(res)
      if (!is.null(res$error)) {
        # A free name bound nowhere may be a typo: the parser raises "object not found" for
        # it at once, with no table copied to the host. Decided only after the evaluation: a
        # name the dot binds while it runs (`{ v <- f(); v }`) or never reaches
        # (`TRUE || nope`) is no typo. A parse that raises nothing (a fold swallowed the
        # error) or rejects `&&`/`||` leaves the error to dplyr, as below.
        if (expr_has_unbound_symbol(rlang::quo_get_expr(dots[[i]]), rlang::quo_get_env(dots[[i]]), schema)) {
          tryCatch(parse_filter_ir(dots[[i]], schema), cuplyr_error_short_circuit = function(e) NULL)
          fallback_cause_take()
        }
        errored <- i
        break
      }
      value <- res$value
      # a plain logical scalar keeps the constant-predicate route
      parsed[i] <- list(if (is.logical(value) && length(value) == 1L && is.null(dim(value))) {
        ir_lit_from_r(value)
      })
      inline_consts[[as.character(i)]] <- res
      next
    }
    ir <- parse_filter_ir(dots[[i]], schema)
    if (is.null(ir)) {
      cause <- fallback_cause_take()
      if (!is.null(cause)) {
        causes[[as.character(i)]] <- cause
      }
    }
    # (`parsed[[i]] <- NULL` would delete the element)
    parsed[i] <- list(ir)
    if (!is.null(ir) && ir_has_window(ir)) {
      window_idx <- c(window_idx, i)
    }
  }

  # (grouped, `.by` and rowwise calls keep their dots as written)
  if (length(verb_groups) == 0L && !rowwise && length(inline_consts) > 0L) {
    inline <- list(consts = inline_consts, provenance = attr(dots, "provenance"))
  }

  # A window call sees one row on a rowwise table: dplyr's result, not ours.
  if (rowwise && length(window_idx) > 0) {
    rowwise_bail("a window call in a rowwise filter()")
  }

  # The first dot that must go to dplyr sends the whole call there, before anything is
  # pushed. An unparsed dot that names a column can't be evaluated outside the data mask:
  # the name would error, or resolve to an unrelated object of the caller. (A dot that
  # errored ended the loop above: the ones after it were never parsed.)
  for (i in seq_len(if (is.na(errored)) length(dots) else errored)) {
    why <- if (identical(i, errored)) {
      list(filter_free_reason(standalone[[i]]))
    } else if (is.null(parsed[[i]]) && any(all.vars(rlang::quo_get_expr(dots[[i]])) %in% schema$names)) {
      list(causes[[as.character(i)]])
    } else if (!is.null(parsed[[i]]) && ir_factor_rule(parsed[[i]], schema) != "none") {
      list("a factor in this predicate needs its labels, which dplyr compares (the GPU holds codes).")
    } else if (filter_ir_not_logical(parsed[[i]], schema, i %in% window_idx)) {
      list("this predicate is not a logical column expression; dplyr checks it.")
    }
    if (!is.null(why)) {
      fallback_dot_failed(origin[[i]], why[[1L]])
      return(cpu())
    }
  }

  # The remaining dots without a column (a bare literal, a dot of a rowwise call, one naming
  # a mask-only function) are evaluated once, in R, outside the data mask, before any
  # predicate is pushed. If that errors, dplyr may still succeed (the call can use
  # pick()/n()/cur_*() inside a user function), so it gets the whole call.
  # (`mask_idx`: the plain logical vectors, combined below)
  mask_idx <- integer()
  for (i in if (length(window_idx) > 0L) set_diff(seq_along(dots), window_idx) else seq_along(dots)) {
    res <- standalone[[i]]
    if (!is.null(res) || is.null(parsed[[i]]) || ir_is_const(parsed[[i]])) {
      if (is.null(res)) {
        # A dot that reaches the data mask by name (`exists("x")`, `get("ok")`) has no value
        # outside it. (An alias, or a user function making that call, is not recognized and
        # runs here.)
        if (expr_reaches_mask(rlang::quo_get_expr(dots[[i]]), schema)) {
          fallback_dot_failed(origin[[i]], mask_reaching_reason)
          return(cpu())
        }
        res <- filter_free_eval(dots[[i]])
      }
      if (!is.null(res$error)) {
        fallback_dot_failed(origin[[i]], filter_free_reason(res))
        return(cpu())
      }
      # Only a plain logical scalar is a constant predicate. A matrix/array (dplyr's own
      # error or deprecation warning), a vector on a grouped table (recycled per group), a
      # non-logical constant (dplyr's error), and any vector under filter_out() are dplyr's.
      value <- res$value
      scalar_lgl <- is.logical(value) && length(value) == 1L && is.null(dim(value))
      if (!is.null(dim(value)) || (length(verb_groups) > 0L && length(value) != 1L) ||
          (complement && !scalar_lgl) || !is.logical(value)) {
        fallback_dot_failed(origin[[i]], paste0(
          "a constant predicate that is not a plain logical scalar (a matrix, a per-group vector, ",
          "a non-logical value, or any under filter_out()) is evaluated by dplyr."
        ))
        return(cpu())
      }
      standalone[i] <- list(res)
      if (!scalar_lgl) {
        mask_idx <- c(mask_idx, i)
      }
    }
  }

  # dplyr evaluates every dot of one call against the same input rows and checks each
  # vector's size against them. The logical vectors are therefore sized against the input
  # now and combined with `&` into one mask: applied where they stand, a later vector would
  # be sized against the rows an earlier dot left.
  mask_keep <- NULL
  mask_name <- NULL
  mask_ran_plan <- FALSE
  if (length(mask_idx) > 0L) {
    if (rowwise) {
      rowwise_bail("a logical vector in a rowwise filter()")
    }
    # (the row count of a lazy table with pending steps needs them run: a plan break,
    # notified for the user's own steps. The table stays lazy, and the dplyr fallbacks
    # start from the computed table)
    if (identical(.subset2(.data, "exec_mode"), "lazy") && has_pending_ops(.data)) {
      if (has_pending_ops(fallback_data)) {
        cuplyr_plan_break_notify(
          verb, "the row count is needed to size a logical vector", data = fallback_data
        )
      }
      .data <- compute(.data)
      mask_ran_plan <- TRUE
      fallback_data <- if (isTRUE(cgid$used)) plan_now_columns(.data, real_orig_names) else .data
    }
    n_in <- dim(.data)[1L]
    for (i in mask_idx) {
      if (!length(standalone[[i]]$value) %in% c(1L, n_in)) {
        fallback_dot_failed(origin[[i]], "a logical vector whose size is not that of the table is checked by dplyr.")
        return(cpu())
      }
    }
    # With nothing but constants all the dots are one mask. Otherwise the native dots see
    # the same rows through a temp column holding it, below.
    mask_only <- length(window_idx) == 0L &&
      all(vapply(set_diff(seq_along(dots), mask_idx), function(i) {
        is.null(parsed[[i]]) || ir_is_const(parsed[[i]])
      }, logical(1)))
    use_idx <- if (mask_only) seq_along(dots) else mask_idx
    mask_keep <- Reduce(`&`, lapply(use_idx, function(i) standalone[[i]]$value)) %in% TRUE
    if (mask_only) {
      res <- filter_eval_mask(.data, dots[[mask_idx[[1L]]]], mask_keep)
      # (the cur_group_id() helper column does not leave with the rows)
      return(if (isTRUE(cgid$used)) {
        push_op(res, ast_select(input_node(res), real_orig_names))
      } else {
        res
      })
    }
  }

  # Window calls. dplyr evaluates every dot against the call's input rows, then ANDs them:
  # a later dot's aggregate never sees the rows an earlier dot dropped. So the temp columns
  # of every window dot are computed first, on `.data` as it came in, and one ast_filter
  # with all the (rewritten) predicates follows. The whole plan is checked before anything
  # is pushed.
  # (set when a lazy call runs at the verb, see the integer-sum rule below)
  back_to_lazy <- FALSE
  mm <- NULL  # (the window min()/max() state of the call, R/minmax-warn.R)
  if (length(window_idx) > 0) {
    window_exprs <- stats::setNames(
      parsed[window_idx],
      paste0("..filterwin", seq_along(window_idx), "..")
    )
    no_plan <- "a window predicate has no GPU plan (its stages cannot be lowered, or it is not logical)."

    plan <- filter_plan_window(window_exprs, schema, verb_groups)
    if (is.null(plan)) {
      return(cpu(no_plan))
    }
    specs <- unlist(lapply(plan$stages, `[[`, "specs"), recursive = FALSE)

    # a min()/max() with na.rm = TRUE warns for a group with no value left, naming the
    # predicate: dplyr's call, a filter can't say it
    if (any(vapply(specs, narm_minmax_spec, logical(1)))) {
      return(cpu("a min()/max() with na.rm = TRUE in a filter() predicate."))
    }

    # A non-logical predicate must raise dplyr's own "`..1` must be a logical vector" error
    # (filter_out()'s cudf NOT would even accept numerics): each window dot is judged by its
    # rewritten predicate's type.
    if (any(vapply(plan$post, filter_ir_not_logical, logical(1),
                   schema = plan$schema, is_window = FALSE))) {
      return(cpu(no_plan))
    }

    # An integer window sum() is INT32, so arithmetic on it is checked as in dplyr. dplyr
    # makes only the overflowing groups' sums doubles; arithmetic on the other groups' sums
    # still overflows to NA. An eager call therefore reruns on the CPU when any sum
    # overflows (exact, and overflow is rare).
    eager <- identical(.subset2(.data, "exec_mode"), "eager")
    # A lazy plan can't do that (its schema is fixed before the data is seen), so a lazy call
    # with an INT32 sum runs at the verb as an eager one: the pending steps run now (a plan
    # break, notified for the user's own steps), the rest runs eagerly on the parsed plan
    # (nothing is evaluated twice), and the result goes back to lazy, as mutate_window()'s
    # does. A window filter is an optimizer barrier, so no pruning is lost. (A BOOL8 sum
    # stays in the plan, see filter_plan_window().)
    if (!eager && any(vapply(specs, window_spec_int_sum, logical(1)))) {
      .data <- plan_run_now(.data, verb, "an integer sum() (result type depends on the data)",
                            notice_data = if (mask_ran_plan) .data else fallback_data)
      fallback_data <- if (isTRUE(cgid$used)) plan_now_columns(.data, real_orig_names) else .data
      eager <- TRUE
      back_to_lazy <- TRUE
    }
    # The empty groups of a call with window min()/max() (only their warning is needed: the
    # predicate is the same whatever the type). A lazy table's plan carries the warning for
    # an empty input; when the grouping keeps empty groups that pending steps may leave, the
    # steps run now and the result goes back to lazy.
    # Nothing is built when no group can be empty (minmax_win_open() gives NULL).
    if (minmax_dots_mention(dots)) {
      # (the frame of filter.tbl_gpu(), the caller of filter_impl(), for the
      # call head of the warning)
      verb_frame <- sys.parent(2L)
      mm <- minmax_win_open(.data, by_given, verb, verb_frame, user_dots, dots, origin, typed = FALSE)
      for (i in window_idx) {
        minmax_dot_root(mm, i, parsed[[i]], schema)
      }
      if (minmax_win_needs_run(mm)) {
        if (isTRUE(mm$scan)) {
          # (a plan over a parquet scan is never run whole: the empty groups come
          # from a pruned query over the pending plan)
          minmax_scan_resolve(mm, .data, by_given)
        } else {
          .data <- plan_run_now(.data, verb,
                                "a min()/max() over groups that may be empty (their warning names them)",
                                notice_data = if (mask_ran_plan) .data else fallback_data)
          fallback_data <- if (isTRUE(cgid$used)) plan_now_columns(.data, real_orig_names) else .data
          eager <- TRUE
          back_to_lazy <- TRUE
          minmax_win_set_setup(mm, minmax_window_setup(.data, by_given))
        }
      }
    }
    minmax_prep <- minmax_win_lazy_prep(mm)
    push_stages <- function(d) {
      for (stage in plan$stages) {
        if (length(stage$pre) > 0) {
          d <- push_op(d, ast_mutate(input_node(d), stage$pre))
        }
        d <- push_op(d, ast_window(input_node(d), stage$specs, verb_groups,
                                   on_sum_overflow = if (eager) "error" else "double",
                                   minmax_warn = minmax_prep))
        minmax_prep <<- NULL
      }
      d
    }
    if (eager) {
      staged <- retry_on_sum_overflow(function() list(data = push_stages(.data)),
                                      function() NULL)
      if (is.null(staged)) {
        res <- cpu("an integer sum() overflowed in a window predicate; dplyr widens only the overflowing groups.")
        return(if (back_to_lazy) plan_back_to_lazy(res) else res)
      }
      .data <- staged$data
    } else {
      .data <- push_stages(.data)
    }

    for (k in seq_along(window_idx)) {
      parsed[window_idx[k]] <- plan$post[k]
    }
    schema <- plan$schema
  }

  # A vector beside native predicates: the combined mask rides along as one temp column, so
  # that the one ast_filter below evaluates every native predicate on the same rows (a
  # dropped row still raises its integer overflow). All TRUE: nothing to do. (The notice is
  # the mask-only route's; a window plan that falls back to dplyr above has its own.)
  if (!is.null(mask_keep)) {
    filter_mask_notify(dots[[mask_idx[[1L]]]], n_in)
  }
  if (!is.null(mask_keep) && !all(mask_keep)) {
    mask_name <- unique_temp_name("..filtermask..", schema$names)
    .data <- push_op(.data, ast_mutate(input_node(.data), list(make_mutate_expr(
      mask_name, ir_vec(mask_keep, "BOOL8", dots[[mask_idx[[1L]]]], mask_name), schema
    ))))
    schema <- current_schema(.data)
  }

  predicates <- list()

  # filter_out(): the predicates are ANDed into one P and complemented once, after the
  # loop. A constant FALSE/NA dot makes P FALSE or NA, so every row is kept.
  comp_irs <- list()
  keep_all <- FALSE

  for (i in seq_along(dots)) {
    ir <- parsed[[i]]

    if (complement) {
      if (is.null(ir) || ir_is_const(ir)) {
        if (!isTRUE(standalone[[i]]$value)) keep_all <- TRUE
      } else {
        comp_irs <- c(comp_irs, list(ir))
      }
      next
    }

    if (length(mask_idx) > 0L && i %in% mask_idx) {
      # (the combined mask is one predicate, on its temp column)
      if (!is.null(mask_name) && i == mask_idx[[1L]]) {
        predicates <- c(predicates, list(make_predicate(ir_col(mask_name), schema)))
      }
      next
    }

    if (ir_is_const(ir)) {
      # A constant is a logical scalar by now. TRUE adds nothing; FALSE or NA is the
      # predicate FALSE, so a lazy table stays lazy.
      value <- standalone[[i]]$value
      if (!is.logical(value) || length(value) != 1L) {
        stop("internal error: a constant filter() predicate that is not a logical scalar", call. = FALSE)
      }
      if (!isTRUE(value)) {
        predicates <- c(predicates, list(make_predicate(ir_lit_from_r(FALSE), schema)))
      }
      next
    }

    predicates <- c(predicates, list(make_predicate(ir, schema)))
  }

  # (a grouped, `.by` or rowwise filter is never pushed into a parquet scan)
  grouped <- rowwise || length(verb_groups) > 0L
  if (length(predicates) > 0) {
    .data <- push_op(.data, ast_filter(input_node(.data), predicates, grouped = grouped, rowwise = rowwise))
  }

  if (complement && !keep_all) {
    # keep iff !(P %in% TRUE) = is.na(P) | !P; no dot (or only TRUE dots)
    # leaves nothing to keep.
    p_ir <- Reduce(function(a, b) ir_call("&", list(a, b)), comp_irs)
    keep_ir <- if (is.null(p_ir)) {
      ir_lit_from_r(FALSE)
    } else {
      ir_call("|", list(ir_call("is.na", list(p_ir)), ir_call("!", list(p_ir))))
    }
    .data <- push_op(.data, ast_filter(input_node(.data), list(make_predicate(keep_ir, schema)),
                                       grouped = grouped, rowwise = rowwise))
  }

  if (length(window_idx) > 0 || isTRUE(cgid$used) || !is.null(mask_name)) {
    # Drop every temp column.
    .data <- push_op(.data, ast_select(input_node(.data), real_orig_names))
  }

  minmax_win_emit(mm)
  if (back_to_lazy) plan_back_to_lazy(.data) else .data
}

# Plan the window stages of filter()'s window-bearing dots, `exprs`, a named list of their
# IRs: plan_window_stages()'s result, or NULL when planning fails or a spec can't be
# lowered (a caller must not push half a plan). The dots are planned as one batch, so equal
# calls share a temp column; the names are internal (no dot reads another's).
#
# sums = "lenient": an integer window sum() is INT32 (checked integer arithmetic on it, as
# in dplyr; the caller handles an overflow). Only a lazy BOOL8 sum stays in a lazy plan
# (it overflows only past 2^31 TRUE rows in a group): its window node is pushed with
# on_sum_overflow = "double", so a top-level sum becomes a double only when it overflows.
# A sum nested in another window call can't change type mid-plan: it raises
# `cuplyr_error_sum_overflow` instead.
filter_plan_window <- function(exprs, schema, group_cols) {
  plan <- tryCatch(plan_window_stages(exprs, schema, group_cols, sums = "lenient"),
                   error = function(e) NULL)
  if (is.null(plan)) {
    return(NULL)
  }

  all_specs <- unlist(lapply(plan$stages, `[[`, "specs"), recursive = FALSE)
  if (length(all_specs) > 0 && !all(vapply(all_specs, window_spec_lowerable, logical(1)))) {
    return(NULL)
  }

  plan
}

# The whole filter()/filter_out() call in dplyr on the CPU, with the user's dots, `.by` and
# `.preserve`. `inline`: filter_run()'s recorded values of column-free dots.
filter_cpu_fallback <- function(.data, dots, by_quo, .preserve = FALSE, complement = FALSE,
                                reason = NULL, inline = NULL) {
  verb <- if (complement) "filter_out" else "filter"
  fn <- if (complement) dplyr::filter_out else dplyr::filter
  gpu_fallback(verb, .data, function(tbl) {
    # (inlined here, where the row count is known)
    dots <- inline_evaluated_dots(dots, inline$consts, inline$provenance, nrow(tbl), filter = TRUE)
    # Evaluated below the global environment: dplyr attributes a deprecation
    # (a one-column matrix) to the env of its caller, and an internal frame
    # would make lifecycle treat it as indirect use and warn only once.
    # The verb is bound under its own name so dplyr's error header reads
    # `filter()` / `filter_out()`. The dots and `.by` stay splices for the
    # verb's own capture (not inlined quosures, whose raw `.data[[k]]` would be
    # read in this frame: see the splice rule after pronoun_call_name(), R/ir.R).
    env <- rlang::new_environment(
      rlang::list2(!!verb := fn, tbl = tbl, .cuplyr_dots = dots, .cuplyr_by = by_quo),
      parent = globalenv()
    )
    call <- rlang::call2(verb, quote(tbl), quote(!!!.cuplyr_dots), .by = quote(!!.cuplyr_by),
                         .preserve = .preserve)
    rlang::eval_tidy(call, env = env)
  }, reason = reason)
}

# TRUE iff a filter() dot is a symbol or call that reads no column and needs no data mask,
# so it can be evaluated outside one: the test mutate_constant_value() makes, plus the calls
# that reach the mask without naming a column (expr_reaches_mask(); an alias of one is not
# recognized). A typo in such a dot is caught after it fails, in filter_run().
filter_dot_is_column_free <- function(quo, schema) {
  # a call that provably reads a column is not column-free
  if (quo_reads_column_fast(quo, schema)) {
    return(FALSE)
  }
  expr <- rlang::quo_get_expr(quo)
  (is.symbol(expr) || is.call(expr)) && !expr_has_column_ref(expr, schema) &&
    !expr_has_mask_only_call(expr) && !expr_reaches_mask(expr, schema)
}

# A column-free predicate evaluated once, with no data mask: `list(value = )`,
# `list(error = )`, or an error marked `declined` when a call warned in a screened
# (grouped) filter: dplyr evaluates it and raises its own warning (ir_fold_eval()).
filter_free_eval <- function(dot) {
  got <- ir_fold_eval(rlang::eval_tidy(dot, data = list()), keep_error = TRUE)
  if (!is.null(got$declined)) {
    return(list(error = simpleError("a call warned"), declined = TRUE))
  }
  got
}

# The notice's reason for a dot whose filter_free_eval() failed.
filter_free_reason <- function(res) {
  if (isTRUE(res$declined)) {
    "a predicate that reads no column raised a warning; dplyr evaluates it and reports the warning."
  } else {
    paste0("a predicate that reads no column fails outside the data mask ",
           "(it may use pick(), n() or cur_*() inside a function); dplyr evaluates it.")
  }
}

# TRUE iff a (non-window, non-constant) dot's IR is not a logical expression: dplyr raises
# its own error for it.
filter_ir_not_logical <- function(ir, schema, is_window) {
  if (is.null(ir) || is_window || ir_is_const(ir)) {
    return(FALSE)
  }
  # a call whose type function is the constant "BOOL8" (comparisons, &, |, !,
  # is.na(), ...) is logical whether its arguments type or fail to
  if (identical(.subset2(ir, "kind"), "call") &&
        identical(ir_call_registry[[.subset2(ir, "op")]]$type, type_bool8)) {
    return(FALSE)
  }
  !identical(unname(tryCatch(ir_infer_type(ir, schema), error = function(e) "BOOL8")), "BOOL8")
}

# --- dplyr's top_n()/top_frac() ----------------------------------------------
#
# top_n() is a plain function that calls `filter(x, top_n_rank({{ n }}, !!wt))`, and
# `top_n_rank(n, wt)` is `min_rank(desc(wt)) <= n` for n > 0, else `min_rank(wt) <= abs(n)`.
# The dot reaching filter() is a quosure whose expression holds nested quosures for `n` and
# `wt` (`wt` is a plain symbol when top_n() picked the last column itself). A dot is
# rewritten to the equivalent native window predicate only for the shapes below; the rest
# runs in dplyr.

# Inside an `n` expression, the pronouns (as symbols) and the functions (as
# call heads) that need the data mask. A bare symbol `n` is the user's own
# variable (`n <- 5; top_n(df, n, x)`); only a call to `n()` reads the mask.
top_n_mask_pronouns <- c(".data", ".env")
top_n_mask_fns <- c("n", "pick", "cur_group", "cur_group_id", "cur_group_rows",
                    "cur_column", "cur_data", "cur_data_all", "across",
                    "c_across", "if_any", "if_all")

# Look through nested quosures: list(expr, env) of a quosure or plain expr.
top_n_unwrap <- function(x, env) {
  while (rlang::is_quosure(x)) {
    env <- rlang::quo_get_env(x)
    x <- rlang::quo_get_expr(x)
  }
  list(expr = x, env = env)
}

# TRUE iff a quosure sits anywhere inside `expr`.
top_n_has_quosure <- function(expr) {
  if (rlang::is_quosure(expr)) return(TRUE)
  is.call(expr) && any(vapply(as.list(expr), top_n_has_quosure, logical(1)))
}

# The symbols of `expr`, through nested quosures, as list(vars =, fns =):
# `fns` are the called function names (`f` of `f()` and of `pkg::f()`),
# `vars` every other symbol.
top_n_symbols <- function(expr) {
  if (rlang::is_quosure(expr)) return(top_n_symbols(rlang::quo_get_expr(expr)))
  if (is.symbol(expr)) return(list(vars = as.character(expr), fns = character()))
  if (!is.call(expr)) return(list(vars = character(), fns = character()))
  head <- expr[[1]]
  out <- if (is.symbol(head)) {
    list(vars = character(), fns = as.character(head))
  } else if (is.call(head) && length(head) == 3L &&
             (identical(head[[1]], as.name("::")) || identical(head[[1]], as.name(":::")))) {
    list(vars = character(), fns = as.character(head[[3]]))
  } else {
    top_n_symbols(head)
  }
  for (arg in as.list(expr)[-1]) {
    if (rlang::is_missing(arg)) next
    sub <- top_n_symbols(arg)
    out$vars <- c(out$vars, sub$vars)
    out$fns <- c(out$fns, sub$fns)
  }
  out
}

# Evaluate `f()`, undoing any random-number draw it makes. Returns list(value =, rng =):
# `rng` is TRUE when `f()` moved the RNG; `.Random.seed` has then been put back and the
# caller must leave the one real evaluation to dplyr.
top_n_rng_guard <- function(f) {
  seed_env <- globalenv()
  had <- exists(".Random.seed", envir = seed_env, inherits = FALSE)
  old <- if (had) get(".Random.seed", envir = seed_env, inherits = FALSE)
  value <- f()
  now <- if (exists(".Random.seed", envir = seed_env, inherits = FALSE)) {
    get(".Random.seed", envir = seed_env, inherits = FALSE)
  }
  moved <- !identical(old, now)
  if (moved) {
    if (had) assign(".Random.seed", old, envir = seed_env) else rm(".Random.seed", envir = seed_env)
  }
  list(value = value, rng = moved)
}

# The scalar number a constant `n` expression evaluates to, or NULL (it reads a column or
# the data mask, errors, draws random numbers, or is not a finite scalar number). dplyr
# evaluates `n` once per group, so an `n` that advances the RNG (`sample(1:4, 1)`) can't be
# folded into one constant. Other side effects of `n` (a message, a counter) are not
# detected: a rewrite declined after this runs them once more on the CPU.
top_n_const <- function(x, env, schema) {
  if (rlang::is_missing(x)) return(NULL)
  syms <- top_n_symbols(x)
  if (any(syms$vars %in% c(schema$names, top_n_mask_pronouns)) ||
      any(syms$fns %in% top_n_mask_fns) || expr_reaches_mask(x)) {
    return(NULL)
  }
  q <- if (rlang::is_quosure(x)) x else rlang::new_quosure(x, env)
  # (a value that warns is dplyr's, ir_fold_eval(): NULL)
  res <- top_n_rng_guard(function() ir_fold_eval(rlang::eval_tidy(q))$value)
  if (res$rng) return(NULL)
  val <- res$value
  if (is.numeric(val) && !is.object(val) && length(val) == 1L && is.finite(val)) val else NULL
}

# TRUE iff `expr` is a call to dplyr's own n() with no arguments.
top_n_is_n_call <- function(expr, env) {
  if (!is.call(expr) || length(expr) != 1L) return(FALSE)
  head <- expr[[1]]
  if (is.call(head) && length(head) == 3L && as.character(head[[1]]) %in% c("::", ":::")) {
    return(identical(head[[2]], as.name("dplyr")) && identical(head[[3]], as.name("n")))
  }
  is.symbol(head) && identical(as.character(head), "n") &&
    identical(get0("n", envir = env, mode = "function"), dplyr::n)
}

# `n` as list(c =, times_n =): the constant, and whether it multiplies n().
# NULL for anything outside the allowlist.
top_n_parse_n <- function(n_arg, env, schema) {
  u <- top_n_unwrap(n_arg, env)
  const <- top_n_const(n_arg, env, schema)
  if (!is.null(const)) return(list(c = const, times_n = FALSE))
  if (top_n_is_n_call(u$expr, u$env)) return(list(c = 1, times_n = TRUE))
  if (is.call(u$expr) && length(u$expr) == 3L && identical(u$expr[[1]], as.name("*"))) {
    for (side in 2:3) {
      mine <- top_n_unwrap(u$expr[[side]], u$env)
      if (top_n_is_n_call(mine$expr, mine$env)) {
        const <- top_n_const(u$expr[[5L - side]], u$env, schema)
        if (!is.null(const)) return(list(c = const, times_n = TRUE))
      }
    }
  }
  NULL
}

# FALSE only when no dot can be a top_n_rank() call: the cheap screen of the three
# functions below, which run on every filter(). TRUE for the symbol `top_n_rank` and for
# any call head (a `:::` call can name it), and for a dot that is not a quosure;
# top_n_rank_args() has the full test.
top_n_rank_any <- function(dots) {
  for (i in seq_along(dots)) {
    dot <- .subset2(dots, i)
    if (!inherits(dot, "quosure")) {
      return(TRUE)
    }
    if (is.call(.subset2(dot, 2L))) {
      head <- .subset2(.subset2(dot, 2L), 1L)
      if (if (is.symbol(head)) identical(head, ir_sym_top_n_rank) else is.call(head)) {
        return(TRUE)
      }
    }
  }
  FALSE
}
ir_sym_top_n_rank <- as.name("top_n_rank")

# TRUE iff `head` (the call head of a dot's expression) names dplyr's own top_n_rank() as
# seen from the dot's environment.
top_n_rank_head <- function(head, env) {
  # dplyr doesn't export top_n_rank(), so only a call through `:::` can name it
  if (is.call(head) && length(head) == 3L && identical(head[[1]], as.name(":::"))) {
    return(identical(head[[2]], as.name("dplyr")) && identical(head[[3]], as.name("top_n_rank")))
  }
  if (!(is.symbol(head) && identical(as.character(head), "top_n_rank"))) return(FALSE)
  # dplyr's own: a closure of dplyr's namespace (top_n() builds the call in its
  # frame), with top_n_rank()'s signature
  fn <- get0("top_n_rank", envir = env, mode = "function")
  is.function(fn) && !is.null(environment(fn)) &&
    identical(topenv(environment(fn)), asNamespace("dplyr")) &&
    identical(names(formals(fn)), c("n", "wt"))
}

# `list(n, wt, env)` of a `top_n_rank(n, wt)` dot, or NULL for any other: `n` and `wt` as
# written, `env` the dot's environment.
top_n_rank_args <- function(dot) {
  expr <- rlang::quo_get_expr(dot)
  env <- rlang::quo_get_env(dot)
  if (is.call(expr) && length(expr) == 3L && is.null(names(expr)) && top_n_rank_head(expr[[1]], env)) {
    list(n = expr[[2]], wt = expr[[3]], env = env)
  }
}

# The native `min_rank(...) <= ...` predicate for one top_n_rank() dot (its
# top_n_rank_args()), or NULL to leave the dot alone.
rewrite_top_n_rank_dot <- function(args, schema) {
  # `wt` before `n`: evaluating `n` and then declining would run it twice (once here, once
  # on the CPU). (top_n_rank_decline() has already sent a `wt` that must not be folded to
  # dplyr.)
  wt <- top_n_unwrap(args$wt, args$env)
  if (rlang::is_missing(wt$expr) || top_n_has_quosure(wt$expr)) return(NULL)
  # Parsing folds the column-free parts of `wt`, here and again for the rewritten dot. One
  # that draws random numbers (`x * rnorm(1)`) is left to dplyr, which draws once (per
  # group), with the RNG as it was. (fallback_probe(): the dot's own parse records any cause)
  parsed <- top_n_rng_guard(function() {
    fallback_probe(tryCatch(ir_parse_expr(wt$expr, wt$env, schema), error = function(e) NULL))
  })
  if (parsed$rng) return(NULL)
  wt_ir <- parsed$value
  if (is.null(wt_ir)) return(NULL)
  wt_type <- tryCatch(ir_infer_type(wt_ir, schema), error = function(e) NULL)
  if (is.null(wt_type) || identical(unname(wt_type), "DICTIONARY32")) return(NULL)

  nn <- top_n_parse_n(args$n, args$env, schema)
  if (is.null(nn)) return(NULL)

  bound <- if (nn$times_n) call("*", abs(nn$c), quote(dplyr::n())) else abs(nn$c)
  # dplyr's own functions, whatever the user's environment binds to these
  # names (ir_parse_expr() strips the `dplyr::`).
  rank <- if (nn$c > 0) {
    rlang::expr(dplyr::min_rank(dplyr::desc(!!wt$expr)))
  } else {
    rlang::expr(dplyr::min_rank(!!wt$expr))
  }
  new <- rlang::new_quosure(call("<=", rank, bound), wt$env)

  # A rewrite that doesn't parse (unknown column, unsupported wt) is left to
  # dplyr, which raises its own error or computes the result.
  ir <- fallback_probe(tryCatch(ir_parse_quo(new, schema), error = function(e) NULL))
  if (is.null(ir)) return(NULL)
  new
}

# Why the `wt` of a top_n_rank(n, wt) dot must go to dplyr whole, or NULL. The rewrite to
# `min_rank() <= n` parses `wt` more than once, and each parse folds its column-free parts,
# so three kinds of `wt` are never parsed, checked in this order: one that calls a function
# of `deferred_fallback_fns`, one with a `.env` subscript holding a call
# (top_n_env_call_subscript()), and one with a column-free call impure_const_call_text()
# reports. All three see the quosures embedded in `wt` (`{{ }}`), each with its own env.
# Evaluates nothing. `wt` is list(expr, env), as top_n_unwrap() returns it.
top_n_wt_decline <- function(wt, schema) {
  if (rlang::is_missing(wt$expr)) return(NULL)
  deferred <- intersect(deferred_fallback_fns, top_n_symbols(wt$expr)$fns)
  if (length(deferred) > 0L) {
    return(sprintf("`wt` calls %s, which dplyr evaluates inside the data mask",
                   paste0(deferred[[1L]], "()")))
  }
  pronoun <- top_n_env_call_subscript(wt$expr)
  if (!is.null(pronoun)) {
    return(sprintf("`wt` reads `%s`, whose subscript dplyr evaluates inside the data mask",
                   substr(paste(deparse(pronoun), collapse = " "), 1L, 60L)))
  }
  impure_const_call_text(list(rlang::new_quosure(wt$expr, wt$env)), schema, grouped = FALSE)
}

# The first `.env[[s]]` in `expr` (through embedded quosures) whose subscript `s` contains
# a call, or NULL: the parser can't use such a subscript. (`.env[s]` is not a pronoun call,
# so the purity walk already reaches its subscript; `.env$s` takes a name.) An empty
# argument (`m[, 1]`, `switch(k, a = , x)`) is skipped.
top_n_env_call_subscript <- function(expr) {
  if (rlang::is_quosure(expr)) return(top_n_env_call_subscript(rlang::quo_get_expr(expr)))
  if (!is.call(expr)) return(NULL)
  # (an argument, not a local: an empty subscript, `.env[[]]`, is then a value)
  has_call <- function(x) {
    if (rlang::is_quosure(x)) return(has_call(rlang::quo_get_expr(x)))
    is.call(x)
  }
  if (is_env_pronoun_call(expr) && identical(expr[[1L]], as.name("[[")) &&
      has_call(expr[[3L]])) {
    return(expr)
  }
  for (part in as.list(expr)) {
    if (rlang::is_missing(part)) next
    found <- top_n_env_call_subscript(part)
    if (!is.null(found)) return(found)
  }
  NULL
}

# filter_run()'s screen for top_n()/top_frac(), before any dot is parsed or evaluated: why
# the `wt` of the first top_n_rank(n, wt) dot that has a reason (top_n_wt_decline()) must
# be left to dplyr, or NULL.
top_n_rank_decline <- function(dots, .data) {
  if (!top_n_rank_any(dots)) {
    return(NULL)
  }
  for (i in seq_along(dots)) {
    args <- top_n_rank_args(dots[[i]])
    if (is.null(args)) next
    detail <- top_n_wt_decline(top_n_unwrap(args$wt, args$env), current_schema(.data))
    if (!is.null(detail)) return(detail)
  }
  NULL
}

# filter_run()'s ungrouped screen for top_n()/top_frac(): marks the call as screened
# (fallback_mark_screened()) when a dot is a top_n_rank(n, wt) call and every column-free
# call is pure, so a fold of `n` or `wt` that warns is given up and dplyr raises its own
# warning. It reads `n` and `wt` rather than the top_n_rank() call around them, which is
# itself column-free when `wt` is, and not on the allowlist. Evaluates nothing.
top_n_rank_mark_screened <- function(dots, .data) {
  if (!top_n_rank_any(dots)) {
    return(invisible(NULL))
  }
  found <- FALSE
  screen <- list()
  for (i in seq_along(dots)) {
    args <- top_n_rank_args(dots[[i]])
    if (is.null(args)) {
      screen <- c(screen, dots[i])
      next
    }
    found <- TRUE
    for (arg in list(args$n, args$wt)) {
      if (rlang::is_missing(arg)) next
      arg <- top_n_unwrap(arg, args$env)
      screen <- c(screen, list(rlang::new_quosure(arg$expr, arg$env)))
    }
  }
  if (found && is.null(impure_const_call_text(unname(screen), current_schema(.data), grouped = FALSE))) {
    fallback_mark_screened()
  }
  invisible(NULL)
}

# `dots` with each eligible top_n_rank() dot replaced (rewrite_top_n_rank_dot()).
rewrite_top_n_rank_dots <- function(dots, .data) {
  if (!top_n_rank_any(dots)) {
    return(dots)
  }
  for (i in seq_along(dots)) {
    args <- top_n_rank_args(dots[[i]])
    new <- if (!is.null(args)) rewrite_top_n_rank_dot(args, current_schema(.data))
    if (!is.null(new)) dots[[i]] <- new
  }
  dots
}

# A filter() dot's IR, or NULL when it is unsupported. ir_parse_quo() throws when a
# constant-folded subtree is a vector outside %in%'s right side; filter() takes a logical
# vector as a mask, so that one error means "unsupported" here. Anything else is an error.
# Only filter_run() may call this: the error hook (filter_dot_error()) reads the dot loop's
# `i`, `dots` and `user_dots` from the calling frame.
parse_filter_ir <- function(quo, schema) {
  tryCatch(
    ir_parse_quo(quo, schema),
    error = function(e) {
      msg <- conditionMessage(e)
      if (grepl("scalar", msg, fixed = TRUE) && grepl("length", msg, fixed = TRUE)) {
        return(NULL)
      }
      # dplyr's "In argument: `<dot>`."
      filter_dot_error(e, environment())
      stop(e)
    }
  )
}

# The notice of a filter() call that applied a logical vector, once per call: R evaluated
# `quo`, the first vector, and no table column was collected for it.
filter_mask_notify <- function(quo, rows) {
  cuplyr_fallback_notify(
    "filter", rlang::quo_text(quo),
    reason = "this predicate reads no column, so R evaluates it once.",
    rows = rows, nothing_collected = TRUE
  )
}

# Apply the one combined row mask of a filter() call whose dots are all constants. `keep` is
# a logical vector of the table's row count with no NA; `.data` has no pending steps; `quo`
# is the mask's first dot, for the notice.
filter_eval_mask <- function(.data, quo, keep) {
  filter_mask_notify(quo, max(0, dim(.data)[1], na.rm = TRUE))

  new_ptr <- if (all(keep)) {
    wrap_gpu_call("filter_bool_all_true", gpu_filter_bool(.subset2(.data, "ptr"), TRUE))
  } else if (!any(keep)) {
    wrap_gpu_call("filter_bool_all_false", gpu_filter_bool(.subset2(.data, "ptr"), FALSE))
  } else {
    wrap_gpu_call("filter_mask", gpu_filter_mask(.subset2(.data, "ptr"), keep))
  }

  carry_frame_meta(new_tbl_gpu(
    ptr = new_ptr,
    schema = .subset2(.data, "schema"),
    groups = .subset2(.data, "groups"),
    group_drop = .subset2(.data, "group_drop") %||% TRUE,
    exec_mode = .subset2(.data, "exec_mode"),
    col_attrs = col_attrs_without_names(.subset2(.data, "col_attrs"))
  ), .data)
}

#' Drop rows with missing values
#'
#' `stats::na.omit()` for a `tbl_gpu`: keeps the rows where no column is
#' `NA` (`NaN` counts as missing, as in `is.na()`; an `addNA()` factor level is
#' a value, not a missing one). It runs as a [dplyr::filter()] on the GPU, so
#' the table keeps its execution mode, grouping and attributes, and lazy stays
#' lazy.
#'
#' Unlike `na.omit.data.frame()`, the result has no `na.action` attribute:
#' that attribute holds the row numbers dropped, which would need an extra
#' pass over the table and a transfer to the host just to be computed.
#' @param object A `tbl_gpu`.
#' @param ... Ignored (as in `na.omit.data.frame()`).
#' @return A `tbl_gpu` without the incomplete rows.
#' @export
#' @importFrom stats na.omit
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' df <- data.frame(x = c(1, NA, 3), y = c("a", "b", NA))
#' na.omit(tbl_gpu(df)) |> collect()
na.omit.tbl_gpu <- function(object, ...) {
  nms <- current_schema(object)$names
  if (length(nms) == 0L) {
    return(object)
  }
  # is.na() reads a NaN as missing, as na.omit() does
  preds <- lapply(nms, function(nm) rlang::expr(!is.na(!!rlang::sym(nm))))
  names(preds) <- NULL
  dplyr::filter(object, !!!preds)
}
