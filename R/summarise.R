#' Summarise each group down to one row
#'
#' `summarise()` computes one row per group of a GPU table (or one row in all,
#' when it is ungrouped), as `dplyr::summarise()` does. The aggregations
#' listed below run on the GPU; any other expression is evaluated by dplyr on
#' the CPU (set `options(cuplyr.fallback = "warn")` to be told when and why;
#' see [cuplyr-fallback]).
#'
#' @param .data A `tbl_gpu`, usually grouped with [group_by()].
#' @param ... Name-value pairs of summary functions. The name will be the
#'   name of the variable in the result. The value is an aggregation
#'   expression in the form `fun(column)`, where `column` can also be an
#'   expression of columns (see "Aggregation sub-expressions" below), or
#'   arithmetic around such calls and the results of earlier expressions (see
#'   "Arithmetic around reducers" below).
#' @param .groups Grouping structure of the result, as in
#'   `dplyr::summarise()`. One of:
#'   \itemize{
#'     \item `NULL` (default): `"drop_last"`, with a message when the result
#'       is still grouped (see "The regroup message" below).
#'     \item `"drop_last"`: drop the last grouping variable and keep the
#'       rest (`group_by(a, b, c)` gives a result grouped by `a, b`); with
#'       only one grouping variable, the result is ungrouped.
#'     \item `"drop"`: the result is ungrouped.
#'     \item `"keep"`: every grouping variable is kept.
#'     \item `"rowwise"`: the summary runs on the GPU keeping every
#'       grouping variable, and the result is a rowwise `tbl_gpu` by those
#'       variables ([dplyr::rowwise()]); `collect()` returns dplyr's own
#'       `rowwise_df`.
#'   }
#'   On a rowwise `tbl_gpu` (see [rowwise.tbl_gpu()]) `summarise()` computes one
#'   row per input row, the rowwise variables first. `.groups = NULL` (and
#'   `"keep"`) groups the result by those variables (with dplyr's message
#'   when `.groups` is not given), `"drop"` ungroups it, `"rowwise"` keeps it
#'   rowwise; `"drop_last"` is an error, as in dplyr.
#'   On an ungrouped `.data`, as in dplyr, `.groups` is not checked: any value
#'   other than `"rowwise"` (a typo included) is ignored.
#'
#'   ## The regroup message
#'   When `.groups` is `NULL` and `.data` has more than one grouping
#'   variable, `summarise()` tells you how the result is grouped, in dplyr's
#'   words and class (without colour, and with the help link written out:
#'   "per-operation grouping (`?dplyr::dplyr_by`)"). `options(dplyr.summarise.inform = FALSE)` silences it
#'   (an explicit `TRUE` or `FALSE` always wins). With the option unset,
#'   dplyr's rule applies: the message appears only when `summarise()` is
#'   called from the global environment (top-level or interactive use), not
#'   from inside a function or package (a `testthat` test, or a verb such as
#'   [tally.tbl_gpu()] that calls `summarise()`).
#' @param .by Optional grouping columns for this call only (tidyselect), run
#'   on the GPU. Groups come out in the order each `.by` combination first
#'   appears in `.data`, not sorted as after `group_by()` (see "`.by` group
#'   order" below). The result is always ungrouped. `.groups` can't be
#'   combined with `.by`, and supplying `.by` when `.data` is already grouped
#'   is an error, as in dplyr.
#'
#' @return A `tbl_gpu` object with one row per group containing the grouping
#'   columns and computed aggregations.
#'
#' @details
#' ## Supported aggregation functions
#' \itemize{
#'   \item `sum(x)` - Sum of values. Over an integer or logical `x` the result
#'     is an integer, as in dplyr; if it leaves R's integer range
#'     (`+-(2^31 - 1)`) dplyr returns a double, and so does `tbl_gpu`. Which
#'     one it is depends on the data, which a lazy plan (its schema is fixed
#'     before it runs) can't know, so a lazy `summarise()` of an integer
#'     `sum(x)` runs at the verb, like an eager one: the pending steps
#'     run first (a plan break, see `cuplyr.plan_break`) and the result is a
#'     lazy table with nothing pending. The same goes for a lazy `min()`/`max()`
#'     of an integer. A `sum()` of a logical `x` stays in the plan: it can
#'     only overflow with more than 2^31 `TRUE` rows in a group, and then raises a
#'     `cuplyr_error_sum_overflow` error at `collect()`.
#'   \item `mean(x)` - Arithmetic mean
#'   \item `min(x)` - Minimum value
#'   \item `max(x)` - Maximum value. `min()` and `max()` of a string column
#'     run on the GPU only when `Sys.getlocale("LC_COLLATE")` is `"C"` or
#'     `"POSIX"`: the GPU compares bytes, while R uses the session's
#'     collation, so under any other collation they run in dplyr on the CPU.
#'   \item `n()` - Count of rows in each group
#'   \item `sd(x)` - Standard deviation
#'   \item `var(x)` - Variance
#'   \item `median(x)` - Median value, of a double, `Date` or `POSIXct`
#'     column. The median of an integer or logical column is of the column's
#'     type or a double depending on each group's count, and runs in dplyr on
#'     the CPU.
#'   \item `quantile(x, probs)` - A single quantile, `probs` one number in
#'     `[0, 1]`, with R's default `type = 7`. Other forms run in dplyr on the
#'     CPU.
#'   \item `n_distinct(x)` - Count of distinct values, `NA` counted as its
#'     own distinct value by default
#'   \item `first(x)` / `last(x)` / `nth(x, n)` - The first/last/nth value
#'     in the group's current row order
#'   \item `any(x)` / `all(x)` - Logical reductions with R's three-valued
#'     logic
#' }
#' On the GPU, `mean()` and `median()` of a `POSIXct` give a `POSIXct` in the
#' column's time zone, rounded to a whole microsecond, where dplyr keeps an
#' unrounded double of seconds. `median()` is the exact median rounded half
#' away from zero; for dates after 2112 or before 1827 a half-microsecond tie
#' can round to even. `mean()` is computed in double precision on the
#' column's microseconds since 1970, then rounded the same way. A double holds
#' a present-day microsecond count only to a quarter of a microsecond, so
#' `mean()` can be a microsecond off even over a few rows, a few microseconds
#' off over about a million rows or more, and tens of microseconds at about
#' ten million rows. `mean()` and `median()` of a `Date` give a `Date`
#' floored to a whole day, where dplyr keeps the fractional `Date`; when a
#' result had a fraction, a `cuplyr_warning_fractional_date` warning names
#' the output columns.
#'
#' Some argument types run in dplyr on the CPU: a factor column under any
#' aggregation but `n_distinct()`; an integer64 column under `sum()`,
#' `mean()`, `min()`, `max()`, `sd()`, `var()`, `median()`, `quantile()`,
#' `any()` and `all()` (its `n_distinct()`, `first()`, `last()` and `nth()`
#' run on the GPU); and a `Date` or `POSIXct` column under any aggregation
#' but `min()`, `max()`, `mean()`, `median()`, `first()`, `last()`, `nth()`
#' and `n_distinct()`.
#'
#' ## Aggregation sub-expressions
#' `column` is not limited to a bare column name: any expression that
#' [filter.tbl_gpu()] and [mutate.tbl_gpu()] run on the GPU is computed as a
#' hidden temporary column first, then aggregated. This covers comparisons
#' and logic (`sum(carb > 3 & wt < 4)`, `any(carb > 3)`), arithmetic
#' (`mean(hp / wt)`), and math functions (`mean(sqrt(hp))`,
#' `sum(carb %% 2 == 0)`), nested to any depth: the same functions listed
#' in \code{\link{mutate.tbl_gpu}}. A comparison or logical sub-expression is
#' summed as `TRUE`/`FALSE` -> `1`/`0`, as in R (`sum(c(TRUE, TRUE))` is
#' `2L`), and stays logical inside `any()`/`all()`. Any other expression is
#' evaluated by dplyr on the CPU.
#'
#' `column` may also be (or contain) a window function call, e.g.
#' `last(cumsum(v))`, `sum(v - lag(v, default = 0))`,
#' `mean(cumsum(v) - lag(cumsum(v)))`: the window function is computed per
#' group first (over each group's own row order, with the same window
#' functions [mutate.tbl_gpu()] runs on the GPU), and the aggregation then
#' reduces that per-row result, as dplyr does. This applies to the argument
#' of one aggregation; several aggregation calls in one expression are
#' combined as described in the next section. One exception: an argument
#' holding `min()`/`max(x, na.rm = TRUE)` (`mean(v / max(v, na.rm = TRUE))`)
#' is left to dplyr, which warns for a group with no value left.
#'
#' ## Arithmetic around reducers
#' An expression may combine reducer calls with arithmetic, comparisons, math
#' functions and constants, and may read the result of an earlier expression:
#' `mean(x) + 1`, `sum(x) / n()`, `max(x) - min(x)`,
#' `mean(x) - qnorm(.975) * sd(x) / sqrt(n())`, `sum(cumsum(x)) - mean(y)`,
#' `s = sum(x), m = s / n()`. Each reducer call is aggregated as above (a
#' repeated call once), and the rest is computed on the one-row-per-group
#' result with [mutate.tbl_gpu()]'s expressions, so the result has dplyr's
#' types and `NA` values, with three exceptions. Math with no real value
#' (`sqrt(mean(x))` of a negative mean) is `NaN` without R's "NaNs produced"
#' warning. A power has R's special values (`mean(x)^0`, `1^mean(x)` and
#' `n()^0.5` too). As in [mutate.tbl_gpu()], its finite values equal R's
#' only for a literal exponent of 0, 1 or 2. `^0.5` and `^-1` are `sqrt()`
#' and `1 /`, correctly rounded, where R's extended-precision result can
#' differ in the last bit; any other exponent, and a computed one
#' (`mean(x)^(n() - 1L)`), uses the GPU's `pow()`, which can differ from R's
#' in the last bit.
#' An integer `sum()` that leaves the integer range in some group is a double
#' in every group, so `sum(x) + 1L` gives a value in a group whose sum still
#' is an integer where dplyr warns about the overflow and gives `NA`.
#'
#' These stay with dplyr (the fallback notice names the reason, see
#' [cuplyr-fallback]): a
#' function of the group's rows around a reducer (`lag(mean(x))`,
#' `cumsum(sum(x))`); `&`, `|` or `!` of anything but a logical or an integer (R reads a
#' double's `NaN` there as `NA`, and a string is R's error); `if_else()` or
#' `case_when()` with a condition that is not a logical expression; a column
#' of the input outside a reducer (`mean(x) + x`, dplyr's "must be size 1"
#' error); a reducer that reads a name an earlier expression assigned (`x =
#' sum(x), t = sum(x)`); an expression that reads the name of a later
#' expression (`mean(x) + k, k = sum(y)`: dplyr still sees the variable `k`
#' there); `count()` inside an expression; a name assigned twice. A reducer
#' inside a quosure spliced into the expression (`{{ stat }}`, `!!quo`) is
#' computed in the quosure's own environment.
#'
#' ## NA handling
#' `mean()`/`sum()`/`min()`/`max()`/`sd()`/`var()`/`median()` follow R's
#' `na.rm = FALSE` default: if a group holds any `NA` in the aggregated
#' column, that group's result is `NA` (`summarise(m = mean(x))` is `NA` for
#' a group with one `NA` in `x`), as in dplyr. Pass `na.rm = TRUE` (e.g.
#' `sum(x, na.rm = TRUE)`) to leave the `NA` values out. `n()` counts every
#' row, `NA` or not, as dplyr's `n()` does.
#'
#' When `na.rm = TRUE` and a group's aggregated column is entirely `NA`, the
#' result is base R's value for an empty vector, as in dplyr: `sum()` -> `0`,
#' `mean()` -> `NaN`, `min()` -> `Inf`, `max()` -> `-Inf` (with base R's
#' warning "no non-missing arguments to min; returning Inf" / "... max;
#' returning -Inf", as dplyr shows it, for double and integer input alike;
#' only when some group meets it), `sd()`/`var()`/`median()` -> `NA`.
#'
#' Over an integer column, dplyr makes the whole `min()`/`max()` result
#' column a double as soon as any group needs that empty-vector value, and
#' keeps it integer otherwise; cuplyr does the same. Because that type
#' depends on the data, a `summarise()` with an integer `min()`/`max()` runs
#' immediately even on a lazy table (pending operations are computed first),
#' and the result's schema reflects the real type. A 0-row input also counts
#' as an empty group: ungrouped, `summarise()` returns one row of empty-vector
#' reductions (`n()` 0, `mean()` `NaN`, `sum()` 0, `min()` `Inf`, ...);
#' grouped, the result has no rows but an integer `min()`/`max()` is typed
#' double, as in dplyr.
#'
#' `quantile()` is different, as in base R's `quantile()`: with
#' `na.rm = FALSE` (the default), an `NA` in the group is an error ("missing
#' values and NaN's not allowed if 'na.rm' is FALSE"), not an `NA` result.
#' Pass `na.rm = TRUE` to compute the quantile over the non-`NA` values.
#'
#' `n_distinct()` counts `NA` as its own distinct value when
#' `na.rm = FALSE` (the default, as dplyr's `n_distinct()` does):
#' `n_distinct(c(1, 2, NA, 2))` is `3`. Pass `na.rm = TRUE` to leave `NA`
#' out of the count.
#'
#' `first()`/`last()`/`nth()` use dplyr's `na_rm=` spelling (underscore, not
#' `na.rm`): `na_rm = FALSE` (the default) never skips an `NA` when picking
#' the first/last/nth value (so the result can itself be `NA`);
#' `na_rm = TRUE` skips `NA` values, returning the first/last/nth non-`NA`
#' value in the group (or `NA` if the group has none).
#'
#' `any()`/`all()` follow R's three-valued logic: `any(x)` is `TRUE` if any
#' element is `TRUE` (whatever `NA`s there are), `NA` if there's no `TRUE`
#' but at least one `NA` (with `na.rm = FALSE`, the default), else `FALSE`;
#' `all(x)` is `FALSE` if any element is `FALSE`, `NA` if there's no `FALSE`
#' but at least one `NA` (with `na.rm = FALSE`), else `TRUE`. `na.rm = TRUE`
#' drops `NA` values first, as base R's `any()`/`all()` do (an all-`NA`
#' group with `na.rm = TRUE` is `FALSE` for `any()` and `TRUE` for `all()`).
#'
#' ## Ungrouped summarise
#' If `.data` is not grouped, summarise will compute aggregations over all
#' rows, returning a single-row table.
#'
#' ## No expressions
#' `summarise(.data)` with no expressions follows dplyr: ungrouped, it
#' returns a one-row table with no columns; grouped, it returns the distinct
#' group keys (one row per group, in `group_by()`'s ascending, `NA`-last
#' order) and peels one grouping layer per `.groups`; with `.by`, it returns
#' the distinct `.by` combinations in first-appearance order.
#'
#' ## Tables with no columns
#' A GPU table can't hold rows without columns, so a zero-column `tbl_gpu`
#' keeps its row count in R. What that covers: `tbl_gpu()`, `dim()`,
#' `collect()`/`as_tibble()`, `compute()`/`collapse()`,
#' `group_by()`/`ungroup()`, `select()`/`relocate()`, `distinct()`, zero-dot
#' `summarise()` (1 x 0), `summarise()` with dots (in dplyr on the CPU, so
#' `n()` counts correctly), `slice()` and its helpers,
#' `bind_rows()`/`bind_cols()` of zero-column tables only,
#' `filter()`/`filter_out()` (dplyr runs the call on a table of the same
#' height, so `row_number()` and `n()` see its rows), `mutate()`/`transmute()`
#' that leave no column (every column set to `NULL`), `cross_join()` and
#' joins with `by = character()` where a side has no columns, the set
#' operations of two zero-column tables, vctrs operations (`vec_size()`,
#' `vec_slice()`, ...), `reframe()` with a zero-column data frame result,
#' `dplyr_row_slice()`, and adding a column with `$<-`/`[[<-`. Binding a
#' zero-column table that has rows to one with columns raises an error
#' instead of returning a wrong row count.
#'
#' ## Redefining columns
#' An expression named like a grouping column replaces that key in place
#' (same position, the expression's type; the table stays grouped by that
#' name). An expression that mentions a name an earlier expression created
#' (or a name created twice) sees the new value, as in dplyr. When that
#' expression is arithmetic around reducers and earlier results (`m = s / n()`)
#' it runs on the GPU (see above); a reducer that reads the name (`x =
#' sum(x), t = sum(x)`) or a repeated name runs in dplyr on the CPU.
#'
#' ## Group order
#' `group_by(g) |> summarise(...)` returns groups in dplyr's `group_by()`
#' order: ascending, `NA` last, strings in the C locale, `FALSE < TRUE`,
#' factors in level order. `count()` and `tally()` give the same order.
#'
#' ## `.drop = FALSE`
#' On a `group_by(.drop = FALSE)` grouping with a factor key, or on a table
#' whose group keys are fixed (a `.drop = FALSE` table after `filter()`,
#' `semi_join()`, `slice()`, ..., or a `.preserve = TRUE` slice), every group
#' of `group_data()` gets a row, empty ones included, holding each expression
#' evaluated on an empty vector (`n()` 0, `sum()` 0, `mean()` `NaN`, `min()`
#' `Inf` with base R's warning, ...); with no expressions the result is the
#' keys of every group. Such a call materializes a lazy table on the GPU (the
#' row count is data-dependent). The result is regrouped with the input's
#' `.drop`. Three shapes differ from dplyr or leave the GPU: `min()`/`max()`
#' of a Date or POSIXct column is `NA` for an empty group (dplyr's `Inf`/`-Inf`
#' cannot be held by a GPU timestamp column; an uploaded non-finite Date or
#' POSIXct is `NA` as well, with the warning described in [tbl_gpu()]),
#' `mean()` of a Date or POSIXct column is `NA` for an empty group where dplyr
#' gives a `NaN` Date/POSIXct, and `min()`/`max()`
#' of a character column runs the whole call on the CPU when a group is empty.
#'
#' ## Floating-point results
#' The GPU adds doubles in parallel, in no fixed order and without base R's
#' long double accumulator, so a double `sum()` or `mean()` can differ from
#' base R in the last bits of the largest values added (a small result of
#' large values that cancel can differ by more), and between two identical
#' calls. A group whose parallel sum overflows to `Inf` or `NaN` gets base R's
#' value: when it holds an `Inf` or a `NaN`, that is `Inf`, `-Inf` or `NaN`, set
#' on the GPU; otherwise its values are added again on the host the way base R
#' adds them (from the first row to the last, in a long double), so
#' `sum(c(1e308, 1e308, -1e308))` and
#' `mean(c(1e308, 1e308))` are finite, and large values that overflow on the
#' way and then cancel give base R's result exactly, in `summarise()` and in a
#' `mutate()` window `sum()` or `mean()`; `sd()`, `var()`, `cumsum()`, `cummean()`,
#' `roll_sum()`, `roll_mean()` (and `data.table::frollsum()`/`frollmean()`) and
#' a rowwise `sum()` or `mean()` near the double limit can still overflow to
#' `Inf` or `NaN`. The sign of a zero from `min()`, `max()` or `median()` can differ
#' from base R (`min(c(0, -0))` is `0` there).
#'
#' ## `.by` group order
#' `summarise(.by = )` gives one row per distinct `.by` combination, in the
#' order that combination first appears in `.data`, as dplyr does:
#' `summarise(tibble(g = c("b", "a", "b")), n = n(), .by = g)` returns `g` in
#' the order `c("b", "a")`, not `c("a", "b")`. `group_by(g) |> summarise(...)`
#' sorts its groups instead. On the GPU this is one grouped summary, and its
#' peak GPU memory is that of the `group_by()` form plus up to 12 bytes a row.
#'
#' @seealso
#' \code{\link{group_by.tbl_gpu}} for grouping data,
#' \code{\link{collect.tbl_gpu}} for retrieving results
#'
#' @export
#' @importFrom dplyr summarise summarize
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#'
#' # Simple aggregation over all rows
#' total <- gpu_mtcars |>
#'   summarise(avg_mpg = mean(mpg)) |>
#'   collect()
#'
#' # Grouped aggregation
#' by_cyl <- gpu_mtcars |>
#'   group_by(cyl) |>
#'   summarise(
#'     avg_mpg = mean(mpg),
#'     max_hp = max(hp),
#'     count = n()
#'   ) |>
#'   collect()
#'
#' # Multiple grouping columns
#' by_cyl_gear <- gpu_mtcars |>
#'   group_by(cyl, gear) |>
#'   summarise(
#'     mean_mpg = mean(mpg),
#'     min_wt = min(wt)
#'   ) |>
#'   collect()
summarise.tbl_gpu <- function(.data, ..., .groups = NULL, .by = NULL) {
  # Captured at this call depth so it matches exactly what dplyr's own
  # `summarise.grouped_df()` captures via its own `caller_env()` call --
  # needed by `resolve_summarise_groups()`'s regroup-message default (see
  # `summarise_should_inform()` below). Note: dplyr's exported `summarise()`
  # generic itself already rejects supplying BOTH `.by` and `.groups`
  # (checked before `UseMethod()` dispatch, so it applies to `tbl_gpu`
  # automatically -- verified empirically, no code needed here for that
  # specific conflict).
  caller_env <- rlang::caller_env()
  check_unique_input_names(.data)
  # (F88: the reasons this call's dots record for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)

  # A rowwise table summarises once per row (F49, R/rowwise.R).
  if (is_rowwise_gpu(.data)) {
    return(summarise_rowwise(.data, rlang::quos(..., .ignore_empty = "all"), .groups, rlang::enquo(.by), caller_env))
  }

  # (an argument that wasn't given is the NULL quosure, which skips an enquo(); a
  # `.by` forwarded from a caller's missing one is not NULL here and takes it)
  by_quo <- if (missing(.by) && is.null(substitute(.by))) null_quo else rlang::enquo(.by)

  # Phase 5, task W9: `.by=` resolution -- checked up front (before the
  # zero-dots branch just below), matching mutate()/filter()'s own `.by=`
  # resolution order: resolve_by() (R/execute.R) errors immediately if
  # `.data` is already grouped, and this must fire even when `...` is empty
  # (verified empirically: `summarise(group_by(df, g), .by = g)` raises the
  # grouped-`.data` error).
  by_cols <- resolve_by(.data, by_quo, ".by", verb = "summarise")
  by_given <- !quo_is_null_fast(by_quo)

  # a group key's names (those of its group's first row) are dplyr's to pick
  if (!is.null(.subset2(.data, "col_attrs"))) {
    keys <- summarise_key_names_cols(.data, if (by_given) by_cols else .subset2(.data, "groups"))
    if (length(keys) > 0L) {
      return(rowwise_cpu(.data, "summarise", reason = key_names_reason(keys)))
    }
  }

  dots <- rlang::quos(..., .ignore_empty = "all")
  # `.groups = "rowwise"`: summarise keeping every group, then the result is
  # rowwise by those groups (F49: a rowwise tbl_gpu; collect() gives dplyr's
  # rowwise_df). The host rowwise_df of a CPU route is rowwise already.
  rowwise <- identical(.groups, "rowwise")
  out <- summarise_impl(.data, dots, if (rowwise) "keep" else .groups, by_quo, by_cols, by_given, caller_env)
  # (a plain data.frame's summary is as.data.frame()d by dplyr, before
  # rowwise_df(): no element names)
  if (isTRUE(.subset2(.data, "bare_df"))) out <- col_attrs_drop_names(out)
  if (!rowwise) {
    return(out)
  }
  if (is_tbl_gpu(out)) {
    return(rowwise_mark(out, out$groups))
  }
  dplyr::rowwise(dplyr::ungroup(out), dplyr::all_of(dplyr::group_vars(out)))
}

# Internal: the notice for a summarise step that computes the pending lazy ops
# early (a window argument holding an integer sum(), an integer min()/max() or
# sum()). A temp column is no reason: it is a plan mutate (F101). It is
# reported as a plan break (`cuplyr.plan_break`, F88: it runs on the GPU, nothing
# is collected), except inside the wide step of a native reframe()
# (`with_reframe_wide()`), whose caller never wanted laziness there: the wide
# table is computed right away anyway. Call it BEFORE the plan is computed: it
# counts the pending steps of `data`.
# @keywords internal
notify_materialization <- function(verb, reason, expr = NA_character_, data) {
  if (!isTRUE(reframe_state$wide)) {
    cuplyr_plan_break_notify(verb, reason, expr, data)
  }
  invisible(NULL)
}

# Internal: the body of summarise.tbl_gpu() on captured dots, so the
# cur_group_id() path can run it again on a reduced set of dots.
# @keywords internal
summarise_impl <- function(.data, dots, .groups, by_quo, by_cols, by_given, caller_env,
                           minmax_source = NULL) {
  # F07: zero dots is a valid call (dplyr returns the group keys).
  if (length(dots) == 0) {
    return(summarise_zero_dots(.data, by_cols, by_given, .groups, caller_env))
  }

  # F07: a zero-column table has rows but no cudf column to count them with,
  # so even n() can't run on the GPU. The CPU fallback sees the real row
  # count (collect() honours `$nrow`).
  in_schema <- current_schema(.data)
  if (length(in_schema$names) == 0L) {
    return(gpu_fallback("summarise", .data, function(tbl) {
      summarise_dplyr(tbl, dots, .groups, by_quo, caller_env)
    }, reason = "the table has no columns but has rows, so even n() has nothing to count on the GPU."))
  }

  # F77: a call whose head resolves to a function of the user's rather than the
  # native op (a local `mean()`) is dplyr's to run, whole, before anything is
  # rewritten or parsed. (A rowwise table screens in summarise_rowwise(), and a
  # native reframe() in reframe.tbl_gpu(); its rewritten dots, which come here with
  # `wide` set, are not the user's and are skipped.)
  shadowed <- if (!isTRUE(reframe_state$wide)) shadow_screen_text(dots)
  if (!is.null(shadowed)) {
    return(gpu_fallback("summarise", .data, function(tbl) {
      summarise_dplyr(tbl, dots, .groups, by_quo, caller_env)
    }, reason = shadowed))
  }

  # (#126) `fn(<column>)` dots only: each reads a column of the table, and its
  # head is a symbol, so the three screens below, which look for a dot that
  # reads a name that is no column, a column-free call that isn't known to be
  # pure, and a function-object head, have nothing to find
  lean <- summarise_dots_all_simple(dots, in_schema)

  # A dot that reads a column the table lacks is dplyr's error, before any CPU route.
  if (!lean && !isTRUE(reframe_state$wide)) {
    summarise_missing_column_check(dots, in_schema)
  }

  # F75: dplyr evaluates every dot once per group, in group order, and the
  # native path folds a column-free call once. That is the same only for a
  # deterministic call without side effects, which is decided from the syntax
  # (impure_const_call_text()); any other call (a user function, runif(),
  # ...) sends the whole call to dplyr before anything is parsed, so no
  # later CPU exit evaluates it a second time.
  impure <- if (!lean) {
    impure_const_call_text(dots, in_schema, grouped = by_given || length(.subset2(.data, "groups")) > 0L)
  }
  if (!is.null(impure)) {
    return(gpu_fallback("summarise", .data, function(tbl) {
      summarise_dplyr(tbl, dots, .groups, by_quo, caller_env)
    }, reason = impure))
  }
  fallback_mark_screened()

  # Phase 10: across()/if_any()/if_all()/pick()/cur_*() -- see R/across.R's
  # own module docs. Must run on the ORIGINAL (not yet auto_name_dots()'d)
  # dots: a top-level `across(...)` dot is unnamed by construction, and
  # auto_name_dots() would otherwise stamp it with its own deparsed text as
  # a "name", which expand_across_dots() would then (wrongly) treat as a
  # user-supplied name. Other uses of `cur_group_id()` are deferred shapes
  # here (unlike mutate()/filter()): summarise()'s per-GROUP (not per-row)
  # shape means the row-level join-based substitution those two verbs use
  # doesn't produce a valid `fn(col)` aggregation dot on its own (see
  # substitute_cur_group_id()'s own docs) -- routed to the whole-call CPU
  # fallback instead, which real dplyr already handles correctly. The one
  # native shape, a dot that is exactly `cur_group_id()`, is handled just above.
  # length(cur_group_rows()) is n(); the CPU fallbacks keep the user's dots.
  user_dots <- dots
  if (!lean) {
    dots <- colwise_rewrite_dots(dots, in_schema)
  }
  # (dots that mention none of the names the next screens look for pass them
  # all unchanged: dots_are_plain())
  plain <- dots_are_plain(dots)
  if (!plain) {
    dots <- rewrite_context_dots(dots, character(), name_unnamed = TRUE)
  }
  # A dot that is exactly cur_group_id() is the output row number: the rows of
  # a summarise result are in group_data() order. Anything more involved with
  # cur_group_id() (or a reduced call that would reach the CPU) stays on dplyr.
  if (!plain && summarise_has_cur_group_id(dots)) {
    reduced <- summarise_group_id_split(.data, dots, by_cols, by_given)
    if (inherits(reduced, "summarise_group_id_decline")) {
      return(gpu_fallback("summarise", .data, function(tbl) {
        summarise_dplyr(tbl, user_dots, .groups, by_quo, caller_env)
      }, reason = structure(reduced$reason, expr = notice_expr_text(user_dots[[reduced$dot]]))))
    }
    if (!is.null(reduced)) {
      res <- summarise_with_group_id(
        .data, dots, reduced, .groups, by_quo, by_cols, by_given, caller_env
      )
      if (inherits(res, "summarise_group_id_cpu")) {
        # (F88: the reduced call's own dot and reason, not the id dot's)
        return(gpu_fallback("summarise", .data, function(tbl) {
          dplyr::summarise(.data = tbl, !!!user_dots, .groups = .groups, .by = !!by_quo)
        }, reason = attr(res, "reason")))
      }
      if (!is.null(res)) return(res)
    }
  }

  if (!plain && dots_need_fallback(dots, treat_cur_group_id_as_deferred = TRUE)) {
    return(gpu_fallback("summarise", .data, function(tbl) {
      summarise_dplyr(tbl, user_dots, .groups, by_quo, caller_env)
    }, reason = fallback_failed_reason(user_dots, across_fallback_default)))
  }

  # F34: the fallbacks below must re-run what the user wrote, not the
  # across()-expanded, auto-named dots (that would drop dplyr's unnamed
  # data-frame splice and evaluate across() lambdas sequentially).
  orig_dots <- user_dots

  summarise_groups <- if (by_given) by_cols else .subset2(.data, "groups")
  expanded <- if (plain) expand_plain_dots(dots) else expand_across_dots(dots, in_schema, summarise_groups, "summarise")
  if (isTRUE(attr(expanded, "needs_fallback"))) {
    return(gpu_fallback("summarise", .data, function(tbl) {
      summarise_dplyr(tbl, user_dots, .groups, by_quo, caller_env)
    }, reason = fallback_failed_reason(user_dots, across_fallback_default)))
  }
  # Named silently here: the "will use expression as column name" warning is
  # only true on the GPU path, so it is raised below, after the fallback
  # checks (dplyr itself does not warn for an unnamed splice or expression).
  dots <- name_dots_silently(expanded)

  # F53: a reducer whose arguments read no column (`sum(1L)`, `max(th)`) has
  # the same value in every group, but how often dplyr evaluates it (once per
  # group), and what it warns, is observable. The call goes to dplyr
  # unevaluated; it is never evaluated here.
  # `fn(<column>)` dots (summarise_simple_aggregations()) read a column, so they
  # are no constant reducers; summarise_core() reuses the aggregations built here.
  simple_plan <- summarise_simple_plan(dots, in_schema)
  # quantile() names its result, and R decides what arithmetic around it keeps
  # (#21): a bare quantile() dot keeps its name natively, anything else goes to
  # dplyr. (A `fn(<column>)` dot is never a quantile(): it takes a `probs`.)
  quantile_reason <- if (is.null(simple_plan) && !isTRUE(reframe_state$wide) &&
                         dots_mention(dots, "quantile")) {
    summarise_quantile_names_reason(dots)
  }
  if (!is.null(quantile_reason)) {
    return(gpu_fallback("summarise", .data, function(tbl) {
      summarise_dplyr(tbl, orig_dots, .groups, by_quo, caller_env)
    }, reason = quantile_reason))
  }
  # #22: a dot with arithmetic around reducers (`mean(x) + 1`, `sum(x) / n()`, a later
  # dot reading an earlier result) splits into the reducer calls, aggregated as
  # temp aggregates, and a mutate on the result (R/summarise-post.R). The split
  # only reads the syntax; what it can't classify leaves the call as it was.
  post <- NULL
  if (is.null(simple_plan) && !isTRUE(reframe_state$wide)) {
    post <- summarise_post_split(dots, expanded, in_schema, summarise_groups)
    if (!is.null(post)) {
      dots <- post$agg_dots
      simple_plan <- summarise_simple_plan(dots, in_schema)
    }
  }
  simple_aggs <- .subset2(simple_plan, "aggregations")
  if (is.null(simple_aggs) && summarise_has_constant_agg(dots, in_schema)) {
    return(gpu_fallback("summarise", .data, function(tbl) {
      summarise_dplyr(tbl, user_dots, .groups, by_quo, caller_env)
    }, reason = "a reducer whose arguments read no column is evaluated once per group by dplyr, and that is observable."))
  }

  # Phase 11, task L1: universal expression-level CPU fallback. Runs AFTER
  # across()-expansion/auto_name_dots() (so an ordinary, expandable
  # across() dot is screened normally, as its expanded per-column dots --
  # never mistaken for an unrecognized shape) but BEFORE any GPU work at
  # all (summarise_dots_parseable() touches no GPU pointer, only the
  # schema) -- "never half-lower". A dot whose aggregation shape
  # parse_aggregations() would eventually reject as "Invalid aggregation
  # expression"/"Unsupported aggregation function" (an unknown reducer
  # like cor()/weighted.mean(), or an unrecognized sub-expression like
  # sum(paste0(x))) now falls back to real dplyr::summarise() instead of
  # hard-erroring -- see summarise_dots_parseable()'s own docs for exactly
  # which cases trigger this vs. propagate a genuine error.
  # F07: dots that redefine a name another dot assigned, or reference one
  # (`summarise(x = max(x), m = mean(x))`: the second dot sees the NEW x), are
  # evaluated sequentially by dplyr. The GPU path computes every aggregate
  # from the input columns at once, so these go to the CPU fallback.
  # (the IR the pre-pass parses is kept in `ir_cache`: every later stage reuses
  # it, so each aggregate argument is parsed, and evaluated, once)
  ir_cache <- new.env(parent = emptyenv())
  # (F124: the aggregations built from these dots say which of the user's dots a
  # min()/max() warning belongs to; reframe() gives the source of its wide dots.
  # Built only when an aggregation can hit, minmax_dot_info(); the frame is the
  # method's, for the verb's call head.)
  verb_frame <- sys.parent()
  # (a split call's aggregations map to the user's dots through the split's provenance)
  ir_cache$.minmax_src <- list(minmax_source, user_dots, if (is.null(post)) expanded else dots, verb_frame)
  sequential <- summarise_dots_are_sequential(dots)
  if (sequential ||
      !(if (is.null(simple_plan)) summarise_dots_parseable(dots, in_schema, ir_cache) else simple_plan$parseable)) {
    # (F88: the judge claimed the expanded dot that is not parseable; the notice
    # names the user's dot it comes from)
    if (!sequential) {
      fallback_failed_remap(attr(if (is.null(post)) expanded else dots, "provenance")$origin)
    }
    return(gpu_fallback("summarise", .data, function(tbl) {
      summarise_dplyr(tbl, orig_dots, .groups, by_quo, caller_env)
    }, reason = if (sequential) {
      "a later expression reads or redefines the name an earlier one assigns; dplyr evaluates them in sequence."
    } else {
      fallback_failed_reason(orig_dots, "an aggregation has a form the GPU engine does not support.")
    }))
  }

  # #22: the arithmetic around the reducers is judged before any GPU work too. A
  # post step that can't run on the GPU leaves the call to dplyr; the screen claims
  # the user's dot it stopped at (and why) for the notice.
  if (!is.null(post)) {
    post <- summarise_post_screen(post, in_schema, ir_cache, simple_aggs)
    if (is.null(post)) {
      return(gpu_fallback("summarise", .data, function(tbl) {
        summarise_dplyr(tbl, orig_dots, .groups, by_quo, caller_env)
      }, reason = fallback_failed_reason(orig_dots, "an aggregation has a form the GPU engine does not support.")))
    }
  }

  # (only for its unnamed-expression warning. A split call gives none, as it gave none
  # when dplyr ran it: dplyr doesn't warn for an unnamed expression)
  if (is.null(post)) auto_name_dots(expanded, "summarise")

  # (`tbl`: the table to run on; the empty-group path hands over the pending
  # ops it has already computed. A post step that failed on the real result
  # left its own reason, #22.)
  # (#72: every call of it comes after the verb's regrouping message, which
  # resolve_summarise_groups() gives before the GPU attempt, or has none to
  # give (`.by`): dplyr's own run with the same grouping would say it a second
  # time, so it is silent)
  cpu <- function(tbl = .data, reason = .subset2(.subset2(post, "why"), "reason") %||%
                    "an integer sum() inside an aggregation overflowed in some group; dplyr widens only those.") {
    old <- options(dplyr.summarise.inform = FALSE)
    on.exit(options(old), add = TRUE)
    gpu_fallback("summarise", tbl, function(tbl) {
      # (the bare name: dplyr's warnings name the call as written, F124)
      summarise(.data = tbl, !!!orig_dots, .groups = .groups, .by = !!by_quo)
    }, reason = reason)
  }
  # F42: an integer window sum() in an aggregation's argument that overflows
  # in some group reruns the whole call on the CPU, as the window stages run
  # at summarise(): resolve_deferred_agg_windows() raises it on a lazy table,
  # resolve_agg_window_arg() on an eager one (a lazy call that may add empty
  # groups, see summarise_wants_empty_groups(), is computed first and takes the
  # eager route), each as the condition `cuplyr_summarise_rerun`. The GPU
  # attempt's warnings are dropped then: dplyr raises its own.
  gpu_or_cpu <- function(attempt) {
    retry_on_sum_overflow(attempt, function() cpu(), class = "cuplyr_summarise_rerun")
  }

  if (by_given) {
    # `.by=` summarise is always ungrouped (Phase 5, task W9); `.groups=`
    # can never reach here alongside `.by=` (dplyr's own generic already
    # rejects that combination before this method is even dispatched to).
    return(gpu_or_cpu(function() {
      res <- summarise_by_desugar(.data, dots, by_cols, ir_cache, simple_aggs)
      if (is.null(post)) res else summarise_post_apply(res, post)
    }))
  }

  retained_groups <- resolve_summarise_groups(.subset2(.data, "groups"), .groups, caller_env)

  # F33: a `.drop = FALSE` grouping with a factor key also emits the empty
  # groups. The test reads the schema only, so the default path pays nothing.
  if (summarise_wants_empty_groups(.data)) {
    # An aggregate named like a key replaces it; rare enough for the CPU.
    if (any(names(dots) %in% .subset2(.data, "groups"))) {
      return(cpu(reason = "an output column has the name of a group column; dplyr resolves the clash."))
    }
    return(gpu_or_cpu(function() summarise_with_empty_groups(.data, dots, retained_groups, cpu, ir_cache, post)))
  }

  retry_on_sum_overflow(function() {
    res <- summarise_core(.data, dots, retained_groups, simple_aggs = simple_aggs, ir_cache = ir_cache)
    if (is.null(post)) res else summarise_post_apply(res, post)
  }, function() cpu(), class = "cuplyr_summarise_rerun")
}

# Internal (F53): TRUE iff some dot is a reducer call (`sum(1L)`, `max(th)`)
# with no column reference. dplyr evaluates such a dot once per group, so its
# side effects and warnings are per group; the caller sends the whole call to
# dplyr without evaluating anything. Nothing is evaluated here. A reducer
# over a context call (`max(row_number())`, `sum(n())`) is not constant and
# keeps its native route.
# @keywords internal
summarise_has_constant_agg <- function(dots, schema) {
  reducers <- c("sum", "mean", "min", "max", "sd", "var", "median", "quantile",
                "n_distinct", "first", "last", "nth", "any", "all")
  for (i in seq_along(dots)) {
    expr <- rlang::quo_get_expr(dots[[i]])
    head <- call_head_name(expr)
    if (!is.null(head) && head %in% reducers && length(expr) >= 2L &&
        !expr_has_column_ref(expr, schema) && !expr_has_mask_only_call(expr)) {
      return(TRUE)
    }
  }
  FALSE
}

# Internal: TRUE iff summarise() of `.data` has to add rows for empty groups:
# the table has fixed group keys (F74: a `.drop = FALSE` table after a filter,
# semi_join(), slice(), ...; or a `.preserve = TRUE` slice), or (F33)
# `group_by(.drop = FALSE)` with some factor key. Metadata checks only.
# @keywords internal
summarise_wants_empty_groups <- function(.data) {
  length(.subset2(.data, "groups")) > 0L &&
    (!is.null(fixed_keys_of(.data)) ||
       (isFALSE(.subset2(.data, "group_drop")) &&
          any(.subset2(.data, "groups") %in% names(current_schema(.data)$factor_levels))))
}

# Internal: grouped summarise() whose groups include empty ones (F33, F74). The
# observed groups are summarised as usual; every other group of group_data()
# (the fixed keys, or the unused factor-level combinations) takes the values of
# the same aggregations over an empty slice (F07's ungrouped 0-row summarise:
# n() 0, sum() 0, mean() NaN, min() Inf, ...). The table is assembled on the
# GPU (one gather over [observed; empty-slice row] plus the uploaded key
# columns), so aggregate values never pass through R (they keep exactly what the
# GPU computed). Needs the data's row layout, so a lazy input's pending ops are
# computed first. Added work over a plain summarise: the observed keys are
# downloaded and matched once, and one gather.
#
# A timestamp min()/max() of an empty group is NA here, where dplyr has
# Inf/-Inf (no GPU timestamp holds those, and uploading them gives NA as
# well); the other timestamp aggregates (mean(), median(), first(), ...) have
# a null identity value too. A STRING min()/max() of an empty group is NA with
# dplyr's warning, which the identity row doesn't reproduce: the call goes to
# `fallback` (on the already computed table), decided before the observed
# summarise runs whenever the aggregates are known from the schema.
# @param dots auto_name_dots()'d aggregation quosures
# @param fallback Function taking the computed table and running the whole call
#   on the CPU, for the aggregates whose empty-group value the identity row
#   can't give exactly
# @param post NULL, or the split of a call with arithmetic around its reducers
#   (summarise_post_split(), #22): applied once to the table of every group, so the
#   empty groups' aggregate values feed the arithmetic
# @keywords internal
summarise_with_empty_groups <- function(.data, dots, retained_groups, fallback, ir_cache = NULL,
                                        post = NULL) {
  was_lazy <- identical(.subset2(.data, "exec_mode"), "lazy")
  # A GPU materialization of the pending ops, not a CPU fallback: no notice.
  base <- compute(.data)
  base$exec_mode <- "eager"
  keys <- .subset2(base, "groups")
  # dplyr regroups with group_by_drop_default(.data) while a group is retained
  out_drop <- if (length(retained_groups) > 0L) .subset2(base, "group_drop") %||% TRUE else TRUE

  # (`post` is applied to a GPU result only: the CPU route already has the user's dots)
  finish_cpu <- function(result) {
    if (was_lazy) result$exec_mode <- "lazy"
    result
  }
  finish <- function(result) {
    if (!is.null(post)) result <- summarise_post_apply(result, post)
    finish_cpu(result)
  }
  cpu_route <- function(reason = paste0("an empty group of a `.drop = FALSE` grouping meets an aggregate ",
                                        "with no exact empty-group value (a string or timestamp min()/max(), ...).")) {
    finish_cpu(fallback(base, reason))
  }

  # Every group of group_data(), keys only (no `.rows` needed): the fixed keys
  # as they are, else the factor expansion of the observed keys.
  full_keys <- fixed_keys_of(base)
  n_present <- NULL  # the number of groups with rows, once it is known
  if (is.null(full_keys)) {
    expanded <- group_keys_expanded(base)
    full_keys <- expanded$keys
    n_present <- expanded$n_observed
    if (n_present == nrow(full_keys)) {
      return(finish(summarise_core(base, dots, retained_groups, ir_cache = ir_cache)))
    }
  }

  # An aggregate with no exact empty-group value: with an empty group the
  # call goes to the CPU before any GPU summarise runs (which would warn a
  # second time). An unknown type (NA) is settled once the aggregations exist.
  cpu_agg <- summarise_empty_value_on_cpu(dots, current_schema(base), ir_cache)
  if (isTRUE(cpu_agg)) {
    if (is.null(n_present)) n_present <- distinct_group_count(base)
    # (more groups than keys would be a broken fixed-keys invariant: also dplyr's)
    if (n_present != nrow(full_keys)) return(cpu_route())
  }

  agg_info <- new.env(parent = emptyenv())
  # (F124: the min()/max() hits of the observed groups and of the empty ones are
  # one warning, signalled below once the call stays on the GPU)
  n_in <- dim(base)[[1L]]
  collected <- minmax_collect(
    ir_cache, summarise_core(base, dots, retained_groups, agg_info = agg_info, ir_cache = ir_cache)
  )
  observed <- collected$value
  n_obs <- dim(observed)[[1L]]
  # Observed keys are always among the full keys: equal counts mean no group is
  # empty and the observed result (in the same key order) is the answer.
  if (n_obs == nrow(full_keys)) {
    summarise_empty_hits_emit(collected$items, NULL, full_keys, NULL, n_in)
    return(finish(observed))
  }
  if (n_obs > nrow(full_keys)) return(cpu_route("the observed groups outnumber the grouping keys."))

  if (is.na(cpu_agg) && any(vapply(agg_info$aggregations, summarise_agg_empty_on_cpu, logical(1)))) {
    return(cpu_route())
  }

  empty_slice <- new_tbl_gpu(
    ptr = wrap_gpu_call("summarise", gpu_gather_rows(list(base$ptr), numeric(0))),
    schema = base$schema, exec_mode = "eager"
  )
  identity_collected <- minmax_collect(
    ir_cache, summarise_core(empty_slice, dots, character(), ir_cache = ir_cache)
  )
  identity_row <- identity_collected$value

  n_keys <- length(keys)
  agg_names <- observed$schema$names[-seq_len(n_keys)]
  obs_types <- observed$schema$types[-seq_len(n_keys)]
  id_types <- identity_row$schema$types
  if (!identical(identity_row$schema$names, agg_names)) {
    return(cpu_route("the empty-group row has other columns than the observed result."))
  }

  # INT32 vs FLOAT64 (an integer min()/max() that did or didn't meet an empty
  # group) is the one drift that can occur: cast to the common type.
  common <- ifelse(obs_types == id_types, obs_types, "FLOAT64")
  if (any(obs_types != id_types & !(obs_types %in% c("INT32", "FLOAT64") &
                                   id_types %in% c("INT32", "FLOAT64")))) {
    return(cpu_route("an aggregate changes type between observed and empty groups."))
  }
  casted <- wrap_gpu_call("summarise", {
    obs_ptr <- gpu_select(observed$ptr, n_keys + seq_along(agg_names) - 1L)
    id_ptr <- identity_row$ptr
    for (j in which(obs_types != common)) obs_ptr <- gpu_cast_column(obs_ptr, j - 1L, common[[j]])
    for (j in which(id_types != common)) id_ptr <- gpu_cast_column(id_ptr, j - 1L, common[[j]])
    list(obs = obs_ptr, id = id_ptr)
  })

  # Row of each group_data() group in the observed result, or the identity row
  # (index n_obs in the concatenation) when it is empty.
  obs_keys <- collect_frame(dplyr::select(set_tbl_gpu_field(observed, "groups", character()),
                                          dplyr::all_of(keys)))
  idx <- vctrs::vec_match(full_keys, obs_keys[keys])
  # An observed key that is not among the full keys would silently lose its
  # row: the key invariant is broken, so let dplyr do it.
  if (sum(!is.na(idx)) != n_obs) return(cpu_route("the observed groups cannot be matched to the grouping keys."))
  idx0 <- ifelse(is.na(idx), n_obs, idx - 1L)

  agg_ptr <- wrap_gpu_call("summarise", gpu_gather_rows(list(casted$obs, casted$id), as.numeric(idx0)))
  # dplyr's one warning for the min()/max() of the observed groups that had no
  # value and of every empty group (F124)
  summarise_empty_hits_emit(collected$items, identity_collected$items, full_keys, idx, n_in)
  key_tbl <- tbl_gpu(strip_frame_attrs(tibble::as_tibble(full_keys)), lazy = FALSE)
  obs_levels <- observed$schema$factor_levels
  levels_out <- c(key_tbl$schema$factor_levels,
                  obs_levels[names(obs_levels) %in% agg_names])
  schema <- list(
    names = c(keys, agg_names),
    types = c(unname(key_tbl$schema$types), common),
    factor_levels = if (length(levels_out) > 0L) levels_out
  )
  schema$tz <- tz_from_positions(
    schema$names, schema$types,
    c(tz_by_position(key_tbl$schema), tz_by_position(observed$schema)[-seq_len(n_keys)])
  )
  finish(new_tbl_gpu(
    ptr = wrap_gpu_call("summarise", gpu_bind_cols_impl(list(key_tbl$ptr, agg_ptr))),
    schema = schema, groups = retained_groups, group_drop = out_drop,
    exec_mode = "eager", col_attrs = .subset2(observed, "col_attrs")
  ))
}

# Internal (F124): the folded min()/max() warning of summarise_with_empty_groups().
# `observed`/`empty` are the hit reports lower_summarise_hits() collected for the
# observed groups and for the one empty slice every empty group takes its values
# from (`items` lists, one entry per gpu_summarise() call); `idx` is the row of
# each group_data() group in the observed result, NA for an empty group (NULL:
# there is none, the observed rows are the groups). A hit of the observed groups
# is at its group_data() position; an aggregation that hits on the empty slice
# hits in every empty group. A zero-row input has no group line (dplyr's mask is
# ungrouped there).
# @keywords internal
summarise_empty_hits_emit <- function(observed, empty, full_keys, idx, n_in) {
  obs <- if (length(observed) > 0L) observed[[1L]]
  emp <- if (length(empty) > 0L) empty[[1L]]
  src <- obs %||% emp
  if (is.null(src)) {
    return(invisible())
  }
  empty_pos <- if (!is.null(emp)) which(is.na(idx)) else integer()
  records <- list()
  for (i in seq_along(src$aggs)) {
    rows <- obs$hits[[i]]
    # (an NA row is the one evaluation dplyr makes when there are no groups at
    # all: a hit without a group; where the grouping lists groups, the empty
    # slice stands for them and the NA row is not one more)
    n_none <- if (nrow(full_keys) == 0L) sum(is.na(rows)) else 0L
    rows <- rows[!is.na(rows)]
    pos <- c(if (is.null(idx)) rows else match(rows, idx), if (length(emp$hits[[i]]) > 0L) empty_pos)
    if (length(pos) + n_none == 0L) next
    agg <- src$aggs[[i]]
    first <- if (length(pos) > 0L) min(pos) else NA_integer_
    records[[length(records) + 1L]] <- local({
      first <- first
      list(
        dot = agg$dot %||% list(id = i, name = agg$output_col, expr = rlang::call2(agg$fn, as.name(agg$input_col)),
                                head = quote(summarise)),
        op = agg$fn, type = agg$input_type, col = agg$output_col, n = length(pos) + n_none,
        id = if (n_in > 0L && !is.na(first)) as.integer(first) else NA_integer_,
        keys = function() full_keys[first, , drop = FALSE]
      )
    })
  }
  minmax_emit(records)
}

# Internal: TRUE iff a parsed aggregation's value over an empty group is one
# the identity row can't give: a STRING min()/max() (NA with dplyr's "no
# non-missing arguments, returning NA" warning).
# @keywords internal
summarise_agg_empty_on_cpu <- function(agg) {
  agg$fn %in% c("min", "max") && identical(unname(agg$input_type %||% ""), "STRING")
}

# Internal: summarise_agg_empty_on_cpu() decided from the dots and the schema
# alone, before anything runs: TRUE if some aggregate is one (a bare column or
# an expression whose type the IR infers), NA if some aggregate's argument type
# can't be told without lowering, else FALSE. The dots have passed
# summarise_dots_parseable(), so each is `fn(arg)` once its flags are stripped.
# @keywords internal
summarise_empty_value_on_cpu <- function(dots, schema, ir_cache = NULL) {
  unknown <- FALSE
  for (i in seq_along(dots)) {
    dot <- dots[[i]]
    quo <- agg_dot_parts(ir_cache, i, dot, schema)$quo
    expr <- rlang::quo_get_expr(quo)
    decomposed <- decompose_agg_call(expr)
    if (is.null(decomposed)) {
      unknown <- TRUE
      next
    }
    if (!decomposed$fn_name %in% c("min", "max") || is.null(decomposed$arg)) next
    arg <- decomposed$arg
    type <- if (is.symbol(arg) && as.character(arg) %in% schema$names) {
      unname(schema$types[match(as.character(arg), schema$names)])
    } else {
      tryCatch({
        ir <- agg_arg_ir(ir_cache, i, rlang::new_quosure(arg, rlang::quo_get_env(quo)), schema)
        if (is.null(ir)) NA_character_ else ir_infer_type(ir, schema)
      }, error = function(e) NA_character_)
    }
    if (is.na(type)) unknown <- TRUE else if (identical(type, "STRING")) return(TRUE)
  }
  if (unknown) NA else FALSE
}

# Internal: summarise() with no dots (F07), as dplyr's summarise.data.frame()
# / summarise.grouped_df() do it:
#   - ungrouped: a 1 x 0 table. It does not depend on the input's data, so it
#     is uploaded fresh (a lazy join result has no pointer to read); `$nrow`
#     carries the 1. A lazy input's pending ops are computed (and discarded)
#     first, since they can error.
#   - grouped: one row per group holding only the grouping columns, in
#     group_by()'s canonical order (ascending, NA last; gpu_summarise() sorts
#     the keys). A `.drop = FALSE` grouping with a factor key also emits its
#     empty groups, built from group_data()'s keys. `.groups` is resolved and
#     validated like every other summarise().
#   - `.by=`: the distinct `.by` combinations in first-appearance order,
#     ungrouped.
# @keywords internal
summarise_zero_dots <- function(.data, by_cols, by_given, groups_arg, caller_env) {
  if (by_given && length(by_cols) > 0) {
    return(strip_frame_attrs(dplyr::distinct(.data, !!!rlang::syms(by_cols))))
  }

  retained_groups <- resolve_summarise_groups(.subset2(.data, "groups"), groups_arg, caller_env)

  if (length(.subset2(.data, "groups")) == 0) {
    # The result is always the same 1 x 0 table, uploaded fresh (a lazy join
    # result has no `$ptr` to build on). Pending ops still run first, as in
    # dplyr, so their errors (`unmatched = "error"`, ...) surface.
    if (has_pending_ops(.data)) {
      cuplyr_plan_break_notify("summarise", "summarise() without expressions returns one empty row; the pending steps run first (their errors must surface)", data = .data)
      compute(.data)
    }
    return(copy_frame_meta(
      tbl_gpu(tibble::tibble(.rows = 1L), lazy = .subset2(.data, "exec_mode") == "lazy"),
      .data, attrs = FALSE
    ))
  }

  if (summarise_wants_empty_groups(.data)) {
    return(summarise_group_keys(.data, retained_groups))
  }

  # gpu_summarise() sorts the keys itself (F33).
  push_op(.data, ast_summarise(input_node(.data), list(), .subset2(.data, "groups"), retained_groups))
}

# Internal: zero-dots summarise() with empty groups (F33, F74): the keys of
# every group_data() group, empty ones included, uploaded as the result -- the
# fixed keys as they are, else the factor expansion. Needs the data's row
# layout for the latter, so a lazy input's pending ops are computed first on
# the GPU (not a CPU fallback: no notice).
# @keywords internal
summarise_group_keys <- function(.data, retained_groups) {
  was_lazy <- identical(.subset2(.data, "exec_mode"), "lazy")
  base <- compute(.data)
  base$exec_mode <- "eager"
  # The keys of every group: the fixed keys, else the observed ones (the keys
  # of the plain GPU summarise, k rows; no row indices) with the factor levels
  # of a `.drop = FALSE` grouping added.
  all_keys <- fixed_keys_of(base)
  if (is.null(all_keys)) {
    observed <- push_op(base, ast_summarise(input_node(base), list(), .subset2(base, "groups"), retained_groups))
    keys_schema <- group_keys_schema(base)
    gd <- group_keys_frame(.subset2(observed, "ptr"), keys_schema)
    n_observed <- nrow(gd)
    groups <- .subset2(base, "groups")
    lv <- keys_schema$factor_levels
    # one factor key: its levels, plus NA where NA is observed
    n_all <- if (length(groups) == 1L && !is.null(lv[[groups]])) length(lv[[groups]]) + anyNA(gd[[1L]])
    if (is.null(n_all) || n_observed != n_all) {
      gd$.rows <- vctrs::new_list_of(rep(list(integer()), n_observed), ptype = integer())
      all_keys <- slice_group_keys_of(expand_dropped_groups(gd, groups, lv))
      n_all <- nrow(all_keys)
    }
    if (n_observed == n_all) {
      # no group is empty: the observed summarise is the answer
      if (was_lazy) observed$exec_mode <- "lazy"
      return(observed)
    }
  }
  keys <- tbl_gpu(strip_frame_attrs(tibble::as_tibble(all_keys)), lazy = FALSE)
  # the keys' constant attributes as dplyr's group data has them (#21): no
  # row-aligned names (a key with them took the CPU route), and none of a
  # rebuilt key's (col_attrs_rebuilt_keys())
  ca <- .subset2(base, "col_attrs")
  ca <- col_attrs_without_names(ca[intersect(base$groups, names(ca))])
  if (!is.null(ca)) {
    keys <- set_tbl_gpu_field(keys, "col_attrs", col_attrs_rebuilt_keys(ca, base, base$groups, current_schema(base)))
  }
  keys$groups <- retained_groups
  keys$group_drop <- if (length(retained_groups) > 0L) base$group_drop %||% TRUE else TRUE
  if (was_lazy) keys$exec_mode <- "lazy"
  keys
}

# Internal: TRUE iff the dots must be evaluated one after another (F07): a
# name is assigned twice, or a dot mentions a name an EARLIER dot assigned
# (dplyr's later dot then sees the new value, for a grouping column as well as
# any other). Names are collected with `all.vars()` (deliberately generous: it
# also reports `.data$x`'s `x`) plus the string in `.data[["x"]]`, which
# `all.vars()` does not see. A false positive only costs the CPU fallback.
# @param dots auto_name_dots()'d quosures
# @keywords internal
summarise_dots_are_sequential <- function(dots) {
  nms <- names(dots)
  if (anyDuplicated(nms) > 0) {
    return(TRUE)
  }
  # (#75) the names assigned so far in an environment, so a call of many dots
  # (a wide quantile()) doesn't search a growing vector per dot
  seen <- NULL
  # (only names an environment can key, names_hashable(); a read name that
  # can't is never an assigned one, pos_key_ok())
  if (length(dots) > 16L && names_hashable(nms)) {
    seen <- new.env(hash = TRUE, parent = emptyenv(), size = 2L * length(nms))
    assign(nms[[1L]], TRUE, envir = seen)
  }
  for (i in seq_along(dots)[-1]) {
    expr <- rlang::quo_get_expr(dots[[i]])
    # (a `.data[[...]]` read is the only thing the walk looks for)
    pn <- if (!is.call(expr) || ".data" %in% all.names(expr)) expr_data_pronoun_names(expr) else character()
    # an unresolvable `.data[[k]]` subscript (NA) may name any earlier dot
    if (anyNA(pn)) {
      return(TRUE)
    }
    vars <- c(all.vars(expr), pn)
    if (is.null(seen)) {
      if (any(vars %in% nms[seq_len(i - 1)])) return(TRUE)
    } else {
      for (v in vars) {
        if (pos_key_ok(v) && !is.null(seen[[v]])) return(TRUE)
      }
      assign(nms[[i]], TRUE, envir = seen)
    }
  }
  FALSE
}

# Internal: every name read through `.data$name` / `.data[["name"]]` anywhere
# in `expr`.
# @keywords internal
expr_data_pronoun_names <- function(expr) {
  # An empty argument slot (`x[, 1]`) errors when forced: it names nothing.
  tryCatch({
    if (is_data_pronoun_call(expr)) {
      pronoun_call_name(expr) %||% NA_character_
    } else if (is.call(expr)) {
      unlist(lapply(as.list(expr), expr_data_pronoun_names), use.names = FALSE) %||% character()
    } else {
      character()
    }
  }, error = function(e) character())
}

# Internal: resolve `.groups=` into the retained group-column set, and fire
# dplyr's own conditional "has regrouped the output" message (Phase 6, task
# 3).
#
# Mirrors dplyr 1.2.1's own `summarise.data.frame()`/`summarise.grouped_df()`
# split EXACTLY (verified empirically):
#   - Ungrouped `.data` (`orig_groups` empty): `.groups=` is NOT VALIDATED AT
#     ALL except the `"rowwise"` special-case -- any value, including a
#     typo, is silently a no-op (verified: `df |> summarise(x, .groups =
#     "bogus")` on an ungrouped tibble does NOT error in real dplyr, while
#     the identical call on a grouped tibble does). The result is always
#     ungrouped, matching the fact that there's nothing to "keep"/
#     "drop_last"/"drop" from an empty group set.
#   - Grouped `.data`: `.groups=` IS validated (`NULL`/`"drop_last"`/
#     `"drop"`/`"keep"`/`"rowwise"` only, else a hard error naming the bad
#     value); the "has regrouped the output" message fires ONLY when
#     `.groups` is unset (`NULL`, the default) AND there is more than one
#     grouping column -- gated the same way dplyr gates it, see
#     `summarise_should_inform()`.
#
# `.groups = "rowwise"` never reaches this function: summarise.tbl_gpu()
# summarises with "keep" and marks the result rowwise (rowwise_mark()).
#
# @param orig_groups Character vector, `.data$groups` BEFORE this summarise
# @param groups_arg The raw `.groups=` value as passed by the caller (may be
#   `NULL`)
# @param caller_env The environment that called `summarise()` (captured via
#   `rlang::caller_env()` at the top of `summarise.tbl_gpu()`, the same call
#   depth dplyr's own method captures its own `caller_env()` at)
# @return Character vector, the retained group columns
# @keywords internal
resolve_summarise_groups <- function(orig_groups, groups_arg, caller_env) {
  if (length(orig_groups) == 0) {
    # Ungrouped input: dplyr's summarise.data.frame() never validates
    # `.groups=` (any non-"rowwise" value, valid or not, is a silent no-op)
    # and always returns ungrouped -- verified empirically, see this
    # function's own docs.
    return(character())
  }

  valid_values <- c("drop_last", "drop", "keep")
  if (!is.null(groups_arg) && !identical(groups_arg, character(0)) &&
      !groups_arg %in% valid_values) {
    stop(
      "`.groups` can't be \"", groups_arg, "\"\n",
      "Possible values are NULL (default), \"drop_last\", \"drop\", ",
      "\"keep\", and \"rowwise\"",
      call. = FALSE
    )
  }

  effective <- if (is.null(groups_arg)) "drop_last" else groups_arg

  if (identical(effective, "keep")) {
    return(orig_groups)
  }
  if (identical(effective, "drop")) {
    return(character())
  }

  # "drop_last" (either explicit, or the NULL default's effective value):
  # peel the LAST grouping variable, keeping the rest; with only one
  # grouping variable, the whole result is ungrouped.
  n <- length(orig_groups)
  retained <- if (n > 1) orig_groups[-n] else character()

  if (is.null(groups_arg) && n > 1 && summarise_should_inform(caller_env)) {
    inform_regrouped_output(orig_groups, retained)
  }

  retained
}

# Internal: dplyr's own `summarise_verbose()` rule (Phase 6, task 3) --
# whether the "has regrouped the output" message should fire, verified
# empirically against dplyr 1.2.1's own (unexported) `summarise_verbose()`:
# an explicit `options(dplyr.summarise.inform = TRUE/FALSE)` always wins;
# otherwise the message only fires when the CALLER's top environment is the
# global environment (i.e. top-level/interactive use -- e.g. `Rscript -e`
# or a script sourced at top level) and is silent when `summarise()` is
# called from inside a function/package's own code (a `testthat` test, or
# one cuplyr verb calling another internally, e.g. `tally.tbl_gpu()`).
# @keywords internal
summarise_should_inform <- function(caller_env) {
  inform <- getOption("dplyr.summarise.inform")
  if (isTRUE(inform) || isFALSE(inform)) {
    return(inform)
  }
  identical(topenv(caller_env), globalenv())
}

# Internal (#72): dplyr's summarise() of `tbl` on a CPU route that comes before
# the GPU route's regrouping message (resolve_summarise_groups()). dplyr decides
# the message from the environment that calls it, which is cuplyr's namespace
# here, so at the console it would say nothing: the option is set to the rule
# of the user's call (`caller_env`, summarise_should_inform()) for the run.
# @keywords internal
summarise_dplyr <- function(tbl, dots, .groups, by_quo, caller_env) {
  # (dplyr names its warnings and errors by the call its caller's frame holds,
  # which gpu_fallback() bound in the route's function: fallback_error_call())
  .__dplyr_error_call__. <- get0(".__dplyr_error_call__.", parent.frame(), inherits = FALSE)
  old <- options(dplyr.summarise.inform = summarise_should_inform(caller_env))
  on.exit(options(old), add = TRUE)
  dplyr::summarise(.data = tbl, !!!dots, .groups = .groups, .by = !!by_quo)
}

# Internal: dplyr 1.2.1's "has regrouped the output" message
# (inform_implicit_drop_last_for_grouped_df(), R/summarise.R there: five bullets
# through cli::format_inline() and rlang::inform()), said as a ready condition of
# its class (`rlang_message`) with its text.
#
# dplyr formats it on every call, which takes cli and rlang about 15 ms, and it
# is said on the default console path of every summarise() over two or more
# groups. The words are fixed apart from the group names, so the text is written
# by hand (regroup_text()), once per (old groups, new groups, width, bullet), and
# the condition kept: a repeat call is a lookup and a signal. The key reads the
# options the layout follows (`cli.condition_width`, else `cli.width`, else
# `width`; `cli.condition_unicode_bullets`, else `cli.unicode`) and asks neither
# the terminal nor the locale; the first build asks cli. The text is plain: the
# group names carry no colour and the help link is written out, which is dplyr's
# text on any console without colours or hyperlinks (a script, a test, knitr). A
# bullet list of more than 20 names, or a width or name the hand wrapping does
# not cover (regroup_text()), is built by cli itself, once, without colour.
# Signalled as rlang::inform() does (muffleMessage restart, rlang's message file,
# silent under `rlib_message_verbosity = "quiet"`).
# @keywords internal
inform_regrouped_output <- function(old_groups, new_groups) {
  if (identical(getOption("rlib_message_verbosity"), "quiet")) {
    return(invisible(NULL))
  }
  key <- paste(c(getOption("cli.condition_width") %||% getOption("cli.width") %||% getOption("width"),
                 getOption("cli.condition_unicode_bullets") %||% getOption("cli.unicode") %||% "",
                 length(old_groups), old_groups, new_groups), collapse = "\r")
  cnd <- .regroup_cnd[[key]]
  if (is.null(cnd)) {
    cnd <- regroup_condition(old_groups, new_groups)
    if (is.null(cnd)) {
      return(invisible(NULL))
    }
    # (a handful of groupings a session summarises by; the few more are rebuilt)
    if (length(.regroup_cnd) >= 64L) {
      rm(list = ls(.regroup_cnd, all.names = TRUE), envir = .regroup_cnd)
    }
    .regroup_cnd[[key]] <- cnd
  }
  withRestarts(
    {
      signalCondition(cnd)
      cat(.subset2(cnd, "message"), "\n", sep = "", file = regroup_message_file())
    },
    muffleMessage = function() NULL
  )
  invisible(NULL)
}

.regroup_cnd <- new.env(parent = emptyenv())

# The message as the condition rlang::inform() makes of a plain text (the fields
# rlang::message_cnd() gives, in its order), or NULL when there is no text.
# @keywords internal
regroup_condition <- function(old_groups, new_groups) {
  width <- getOption("cli.condition_width") %||% cli::console_width()
  text <- regroup_text(old_groups, new_groups, width, regroup_glyph()) %||%
    regroup_message_text(old_groups, new_groups)
  if (is.null(text)) {
    return(NULL)
  }
  structure(list(message = text, parent = NULL, call = NULL, footer = character()),
            class = c("rlang_message", "message", "condition"))
}

# The bullet glyph of a condition message: cli's `info` symbol, which rlang's
# theme takes from `cli.condition_unicode_bullets`, else from the UTF-8 state.
# @keywords internal
regroup_glyph <- function() {
  opt <- getOption("cli.condition_unicode_bullets")
  if (!(isTRUE(opt) || isFALSE(opt))) {
    opt <- cli::is_utf8_output()
  }
  if (opt) "\u2139" else "i"
}

# Where rlang::inform() writes: rlang's default_message_file(), which is stdout()
# in an interactive session (rlang::is_interactive(), so as the installed rlang
# decides) or an RStudio session's own R process with no sink on either stream,
# else stderr(). (Not looked for: an RStudio session's child process.)
# @keywords internal
regroup_message_file <- function() {
  # (a session that is not interactive and has no `rlang_interactive` option is
  # not interactive to rlang either: the common case asks nothing more)
  inter <- if (is.null(getOption("rlang_interactive")) && !interactive()) FALSE else rlang::is_interactive()
  if (!inter) {
    rs <- Sys.getenv("RSTUDIO_SESSION_PID")
    inter <- nzchar(rs) && identical(rs, as.character(Sys.getpid()))
  }
  if (inter && sink.number("output") == 0L && sink.number("message") == 2L) {
    stdout()
  } else {
    stderr()
  }
}

# The text of the message as cli lays it out: a paragraph, then four bullets,
# each wrapped at the condition width (a bullet's lines after the first are
# indented by two). NULL when the layout is not the one written here: a width
# that is not a plain number, more than 20 names in a list (cli shortens it), a
# name that is empty, has a backtick or a brace, a space at either end or two
# in a row, or a character other than printable ASCII (cli reads or breaks
# these its own way).
# @keywords internal
regroup_text <- function(old, new, width, glyph) {
  if (!is.numeric(width) || length(width) != 1L || is.na(width) || width < 1 ||
      length(old) > 20L || any(grepl("[^ -~]|[{}`]|^ | $|  |^$", c(old, new), perl = TRUE))) {
    return(NULL)
  }
  wrap <- function(text, max) {
    words <- strsplit(text, " ", fixed = TRUE)[[1L]]
    len <- nchar(words)
    lines <- character()
    cur <- words[[1L]]
    used <- len[[1L]]
    for (k in seq_along(words)[-1L]) {
      if (used + 1L + len[[k]] > max) {
        lines[[length(lines) + 1L]] <- cur
        cur <- words[[k]]
        used <- len[[k]]
      } else {
        cur <- paste(cur, words[[k]])
        used <- used + 1L + len[[k]]
      }
    }
    c(lines, cur)
  }
  bullet <- function(text) {
    lines <- wrap(text, width - 3L)
    paste0(c(paste0(glyph, " "), rep("  ", length(lines) - 1L)), lines, collapse = "\n")
  }
  paste(
    c(paste(wrap("`summarise()` has regrouped the output.", width - 1L), collapse = "\n"),
      bullet(paste0("Summaries were computed grouped by ", and_list(old), ".")),
      bullet(paste0("Output is grouped by ", and_list(new), ".")),
      bullet("Use `summarise(.groups = \"drop_last\")` to silence this message."),
      bullet(paste0("Use `summarise(.by = c(", paste(old, collapse = ", "),
                    "))` for per-operation grouping (`?dplyr::dplyr_by`) instead."))),
    collapse = "\n"
  )
}

# The text rlang::inform() of dplyr's message gives (conditionMessage()), or NULL
# when rlang is not saying messages (`rlib_message_verbosity = "quiet"`).
# @keywords internal
regroup_message_text <- function(old_groups, new_groups) {
  old <- old_groups
  new <- new_groups
  # (plain, as the hand-built text is: no colour on the names, no hyperlink)
  opts <- options(cli.num_colors = 1L, cli.hyperlink = FALSE, cli.hyperlink_help = FALSE)
  on.exit(options(opts), add = TRUE)
  # Only shown for more than one grouping variable (resolve_summarise_groups()).
  by <- paste0("c(", paste0(old, collapse = ", "), ")")
  bullets <- c(
    "{.fn summarise} has regrouped the output.",
    i = "Summaries were computed grouped by {cli::col_blue(old)}.",
    i = "Output is grouped by {cli::col_blue(new)}.",
    i = "Use {.code summarise(.groups = \"drop_last\")} to silence this message.",
    i = "Use {.code summarise(.by = {by})} for {.topic [per-operation grouping](dplyr::dplyr_by)} instead."
  )
  cnd <- tryCatch(
    rlang::inform(vapply(bullets, function(x) {
      cli::format_inline(x, .envir = environment(), collapse = TRUE, keep_whitespace = TRUE)
    }, character(1))),
    message = function(m) m
  )
  if (inherits(cnd, "condition")) conditionMessage(cnd)
}

# Internal: L1 pre-pass (Phase 11) -- TRUE iff every dot in `dots` (already
# across()-expanded/auto_name_dots()'d) is a shape parse_aggregations()
# will accept, checked WITHOUT any GPU side effects, so it's safe to call
# before touching `.data` at all ("never half-lower").
#
# Deliberately mirrors preprocess_agg_expressions()'s own decision tree
# exactly (same extract_na_rm()/extract_agg_shape_param()/
# decompose_agg_call()/ir_parse_quo() calls, same
# ir_has_window()-before-ir_is_const() ordering), rather than reusing that
# function directly, since preprocess_agg_expressions() has real
# side-effects (a temp column pushes a node or mutates a GPU pointer, compute()
# materializes a lazy table) this pre-pass must never trigger -- this is a
# pure, repeatable dry run over quosures/schema only.
#
# Returns `FALSE` (a fallback trigger) for exactly the two shapes that
# would otherwise reach parse_aggregations()'s "Invalid aggregation
# expression" (decompose_agg_call() fails, or its arg doesn't parse at
# all) or "Unsupported aggregation function" (a function name outside the
# fixed cudf-backed list, e.g. cor()/weighted.mean()/an unknown reducer)
# errors -- i.e. "this SHAPE isn't understood" -- and for an NA flag the
# native path can't take exactly (the other spelling, a value that isn't a
# single TRUE/FALSE, see extract_na_rm()), which dplyr evaluates. A dot
# that's a genuine user mistake FLOWS THROUGH unchanged (not caught here)
# and still errors normally at column-not-found checks, or ir_parse_quo()
# throwing (e.g. a missing column inside the aggregation argument) --
# matching the "NULL-vs-throw trigger rule".
#
# @param dots Quosures from summarise(), already across()-expanded and
#   auto_name_dots()'d (exactly what summarise.tbl_gpu() itself is about to
#   hand to summarise_core()/summarise_by_desugar())
# @param schema `.data`'s current schema (list(names=, types=))
# @return Logical scalar
# @keywords internal
summarise_dots_parseable <- function(dots, schema, ir_cache = NULL) {
  known_agg_fns <- agg_functions
  # (F88: the dot that is not, claimed with the reason this judge found, or
  # the cause its argument's parse recorded)
  no <- function(i, reason = fallback_cause_take()) {
    fallback_dot_failed(i, reason)
    FALSE
  }
  # "`fn()` <what>" for the reducer of dot `i`
  fn_says <- function(fn, what) sprintf("`%s()` %s", fn, what)

  for (i in seq_along(dots)) {
    fallback_dot_begin()
    # A `fn(<column>)` dot is decided by the column's type alone: the rules
    # below for a bare column argument (timestamp, factor, typed allowlist).
    simple <- summarise_simple_dot(dots[[i]], schema)
    if (!is.null(simple)) {
      if (summarise_simple_cpu(simple, schema)) {
        return(no(i, summarise_simple_cpu_reason(simple, schema)))
      }
      next
    }
    # An NA flag the reducer doesn't take, or a value the native path can't
    # take exactly (extract_na_rm()), is dplyr's to evaluate: CPU.
    # A shape the native path can't take (quantile() with type != 7 or a
    # probs it can't evaluate, a Period/Duration `n`/`probs` (F48), an nth()
    # it can't position) is not a user mistake until dplyr says so: CPU,
    # where dplyr gives its value or its own error.
    parts <- tryCatch(agg_dot_parts(ir_cache, i, dots[[i]], schema), error = function(e) NULL)
    if (is.null(parts)) {
      head <- call_head_name(rlang::quo_get_expr(dots[[i]]))
      return(no(i, if (!is.null(head)) {
        fn_says(head, "is not on the GPU with this `na.rm`, shape or position argument.")
      }))
    }
    quo <- parts$quo

    expr <- rlang::quo_get_expr(quo)
    env <- rlang::quo_get_env(quo)

    if (summarise_is_bare_n(quo)) {
      next  # bare n(): always valid, no column argument to check
    }

    decomposed <- decompose_agg_call(expr)
    if (is.null(decomposed) || is.null(decomposed$arg)) {
      # not a `fn(single_arg)` shape (and not bare n())
      head <- call_head_name(expr)
      return(no(i, if (is.null(head)) {
        NULL
      } else if (!head %in% known_agg_fns) {
        summarise_shape_reason(expr, head)
      } else {
        fn_says(head, "is not on the GPU with these arguments.")
      }))
    }
    if (!decomposed$fn_name %in% known_agg_fns) {
      # not a reducer: an unknown one (cor()/weighted.mean()), or a function
      # around one (`sqrt(mean(x))`)
      return(no(i, summarise_shape_reason(expr, decomposed$fn_name)))
    }
    # n() takes no argument (`n(na.rm = TRUE)` is dplyr's "unused argument"),
    # and the one argument left must be the data: unnamed or `x =`, not a
    # misspelled control (`sum(na_rm = TRUE)`). n_distinct(...) takes its
    # data in `...` and rejects any name there (dplyr's check_dots_unnamed()),
    # where the base reducers' `...` ignore one.
    arg_name <- if (is.null(names(expr))) "" else names(expr)[[2]]
    if (identical(decomposed$fn_name, "n") || !arg_name %in% c("", "x") ||
        (identical(decomposed$fn_name, "n_distinct") && nzchar(arg_name))) {
      return(no(i, fn_says(decomposed$fn_name, "is not on the GPU with this argument.")))
    }

    arg_expr <- decomposed$arg
    # F37/F41: of these, only min/max/first/last/nth/n_distinct and
    # mean/median take a timestamp on the GPU (the same set as
    # ir_ts_native_ops; mean/median compute on the integer rep and convert
    # back, ts_agg.hpp). cudf has no sd/var/sum/quantile over one, and dplyr
    # gives an error for sum/quantile/any/all: CPU, bare or computed.
    ts_agg <- !decomposed$fn_name %in% c("min", "max", "first", "last", "nth", "n_distinct",
                                         "mean", "median")
    if (ts_agg && is.symbol(arg_expr) && as.character(arg_expr) %in% schema$names &&
        unname(schema$types[match(as.character(arg_expr), schema$names)]) %in% cuplyr_timestamp_types) {
      return(no(i, fn_says(decomposed$fn_name, sprintf(
        "of a %s column is not on the GPU.", schema$types[[match(as.character(arg_expr), schema$names)]]
      ))))
    }
    if (is.symbol(arg_expr) && as.character(arg_expr) %in% schema$names) {
      # A bare factor column only aggregates natively under n_distinct();
      # first()/max()/sum()/... need dplyr's factor semantics (CPU)
      if (identical(ir_factor_rule(ir_col(as.character(arg_expr)), schema), "bare") &&
          !identical(decomposed$fn_name, "n_distinct")) {
        return(no(i, fn_says(decomposed$fn_name, "of a factor column is not on the GPU.")))
      }
      # F48: the typed allowlist (ir_native_arg_types) judges the column's type
      type <- schema$types[[match(as.character(arg_expr), schema$names)]]
      if (!ir_type_gate(decomposed$fn_name, type)) {
        return(no(i, fn_says(decomposed$fn_name, sprintf("of a %s column is not on the GPU.", type))))
      }
      next  # bare column reference: always valid, no temp column needed
    }

    arg_quo <- rlang::new_quosure(arg_expr, env)
    # (may throw a genuine error -- propagates; a vector constant inside the
    # argument (`x * dnorm(c(0, 1))`) is dplyr's elementwise job, as in mutate())
    ir <- tryCatch(
      ir_parse_quo(arg_quo, schema),
      cuplyr_vector_literal = function(e) {
        fallback_cause("a vector constant inside a larger expression is recycled by dplyr.")
        NULL
      }
    )
    if (!is.null(ir_cache)) {
      ir_cache[[as.character(i)]] <- list(arg = arg_expr, ir = ir)
    }

    status <- ir_factor_rule(ir, schema)
    if (status == "cpu" || (status == "bare" && !identical(decomposed$fn_name, "n_distinct"))) {
      # a factor outside the allowed places (F18's rule): CPU
      return(no(i, "a factor in this aggregation's argument needs its labels, which dplyr combines (the GPU holds codes)."))
    }
    if (is.null(ir)) {
      return(no(i))  # sub-expression shape not understood at all: the parse's cause
    }
    if (ts_agg && ir_type_is_timestamp(ir, schema)) {
      return(no(i, fn_says(decomposed$fn_name, "of a timestamp expression is not on the GPU.")))
    }
    # F48: the same typed allowlist for a computed argument
    arg_type <- tryCatch(ir_infer_type(ir, schema), error = function(e) NA_character_)
    if (!is.na(arg_type) && !ir_type_gate(decomposed$fn_name, arg_type)) {
      return(no(i, fn_says(decomposed$fn_name, sprintf("of a %s value is not on the GPU.", arg_type))))
    }
    # F34: dplyr evaluates the argument once per group. A length-1 argument
    # that contains a reducer (`sum(mean(n))`, `sum(n())`) is a reduction of a
    # scalar, which the broadcast-then-reduce window path would get wrong.
    if (ir_agg_arg_is_scalar_reduction(ir)) {
      return(no(i, "a reducer of a one-value argument (`sum(mean(x))`, `sum(n())`) is evaluated per group by dplyr."))
    }
    # (#74) a min()/max() with na.rm = TRUE warns for a group with no value left,
    # naming this dot; the window plan doesn't carry that warning: dplyr's call
    if (ir_has_narm_minmax(ir)) {
      return(no(i, fn_says(decomposed$fn_name, "of an expression with a min()/max() with na.rm = TRUE is evaluated per group by dplyr, which warns for a group with no value left.")))
    }
    if (ir_has_window(ir)) {
      next  # windows-inside-summarise: always valid (Phase 6, task 4)
    }
    # ir_is_const(ir) (e.g. sum(5)): left alone here, exactly like
    # preprocess_agg_expressions() -- not a "shape not understood" case,
    # so not a fallback trigger; parse_aggregations() raises its own
    # diagnosable error for this rare/degenerate shape.
  }

  TRUE
}

# Internal: the reason summarise_simple_cpu() gives for a `fn(<column>)` dot.
# @keywords internal
summarise_simple_cpu_reason <- function(simple, schema) {
  type <- unname(schema$types[[simple$idx]])
  sprintf("`%s()` of a %s column is not on the GPU.", simple$fn,
          if (identical(type, "DICTIONARY32")) "factor" else type)
}

# Internal: is the dot exactly `n()` (also `pkg::n()`)? The test the screening
# makes on the dot's text, `^n\\(\\)$` on `strip_ns_prefix(quo_text())`, answered
# from the expression when it can be: a call with no argument and the head `n`
# is bare n(), any other call or non-call (no argument, a different symbol
# head, a constant) is not, and only a head that is itself a call
# (`dplyr::n()`) or a quosure inside the dot takes the text test.
# @keywords internal
summarise_is_bare_n <- function(quo) {
  expr <- rlang::quo_get_expr(quo)
  if (!is.call(expr)) {
    return(FALSE)
  }
  if (!inherits(expr, "quosure")) {
    if (length(expr) != 1L) {
      return(FALSE)
    }
    head <- expr[[1L]]
    if (is.symbol(head)) {
      return(identical(head, summarise_n_sym))
    }
    # `pkg::n()`, as count() builds it (strip_ns_prefix() only strips a plain
    # identifier: any other package name takes the text test)
    if (length(head) == 3L && identical(head[[1L]], ir_sym_colon2) && is.symbol(head[[2L]]) &&
        identical(head[[3L]], summarise_n_sym) &&
        grepl("^[a-zA-Z_][a-zA-Z0-9_.]*$", as.character(head[[2L]]))) {
      return(TRUE)
    }
  }
  grepl("^n\\(\\)$", strip_ns_prefix(rlang::quo_text(quo)))
}
summarise_n_sym <- as.name("n")

# Internal: per-group length analysis of an aggregate's argument (F34).
# dplyr evaluates `sum(<arg>)` once per group, so `<arg>` is either a
# length-n vector (n = the group's rows) or a length-1 value. A column is
# length n, a literal length 1; a reducing call (mean(), n(), sum(), ...)
# returns length 1; a row-level window call (cumsum(), lag(), rank family,
# rolling) takes its first argument's length (a bare `row_number()` is n);
# anything element-wise is n if some child is n (recycling).
#
# The GPU path broadcasts a reducer's result to n copies. That is harmless
# while the length-1 value is used element-wise, but wrong once it feeds a
# window (agg or row-level): dplyr runs the window over ONE value, the GPU
# over n copies (`cumsum(mean(n))`, `sum(mean(n))`, `lag(mean(n))`). The
# desugars of cummean()/consecutive_id() add a bare `row_number()` (length n)
# next to the user's argument; they are judged by the window that wraps the
# user's argument (cumsum()/lag()), so that injected node never hides the
# length-1 argument.
# @return `list(len = "1"|"n", reducer = <a reducer occurs inside>,
#   unsafe = <a window inside takes a length-1 value containing a reducer>)`
# @keywords internal
ir_agg_length <- function(ir) {
  kind <- ir$kind
  if (identical(kind, "lit")) {
    return(list(len = "1", reducer = FALSE, unsafe = FALSE))
  }
  if (!identical(kind, "call")) {
    return(list(len = "n", reducer = FALSE, unsafe = FALSE))  # col / vec
  }

  kids <- lapply(ir$args, ir_agg_length)
  any_reducer <- any(vapply(kids, `[[`, logical(1), "reducer"))
  any_unsafe <- any(vapply(kids, `[[`, logical(1), "unsafe"))
  window <- ir_call_registry[[ir$op]]$window
  if (!is.null(window)) {
    first <- if (length(kids) > 0) kids[[1]] else NULL
    unsafe <- any_unsafe ||
      (!is.null(first) && identical(first$len, "1") && isTRUE(first$reducer))
    if (identical(window$kind, "agg")) {
      return(list(len = "1", reducer = TRUE, unsafe = unsafe))
    }
    len <- if (is.null(first)) "n" else first$len
    return(list(len = len, reducer = any_reducer, unsafe = unsafe))
  }
  any_n <- any(vapply(kids, function(k) identical(k$len, "n"), logical(1)))
  list(len = if (any_n) "n" else "1", reducer = any_reducer, unsafe = any_unsafe)
}

# TRUE iff the broadcast-then-reduce path would get the aggregate's argument
# wrong: it is itself a length-1 value built from a reducer, or some window
# inside it takes one.
# @keywords internal
ir_agg_arg_is_scalar_reduction <- function(ir) {
  info <- ir_agg_length(ir)
  isTRUE(info$unsafe) || (identical(info$len, "1") && isTRUE(info$reducer))
}

# The reducers summarise_simple_aggregations() takes: those whose `fn(<column>)`
# dot needs nothing but the column's type (no shape parameter, no
# n_distinct()/first()/last()/any()/all() rules).
summarise_simple_fns <- c("sum", "mean", "min", "max", "sd", "var", "median")

# Internal: is `quo` a `fn(<column>)` dot: a call with a symbol head from
# summarise_simple_fns and one unnamed argument, a symbol naming a column of
# `schema`? For such a dot extract_na_rm() and extract_agg_shape_param() return
# it unchanged, preprocess_agg_expressions() adds no temp column, and
# parse_aggregations() makes exactly the aggregation summarise_simple_aggregations()
# builds. NULL for any other dot (and for a median() of a STRING column, whose
# error parse_aggregations() raises), which takes the general steps.
# @return `list(fn, col, idx)` (`idx`: the column's position), or NULL
# @keywords internal
summarise_simple_dot <- function(quo, schema) {
  expr <- if (inherits(quo, "quosure")) .subset2(quo, 2L) else rlang::quo_get_expr(quo)
  # (the argument is read in place: an empty slot can't be bound to a variable)
  if (!is.call(expr) || length(expr) != 2L || !is.null(names(expr)) ||
      !is.symbol(expr[[1L]]) || !is.symbol(expr[[2L]])) {
    return(NULL)
  }
  fn <- as.character(expr[[1L]])
  col <- as.character(expr[[2L]])
  idx <- match(col, schema$names)
  if (match(fn, summarise_simple_fns, 0L) == 0L || is.na(idx) ||
      (identical(fn, "median") && identical(unname(schema$types[idx]), "STRING"))) {
    return(NULL)
  }
  list(fn = fn, col = col, idx = idx)
}

# Internal: is every dot a `fn(<column>)` (summarise_simple_dot()) quosure?
# @keywords internal
summarise_dots_all_simple <- function(dots, schema) {
  n <- length(dots)
  for (i in seq_len(n)) {
    dot <- dots[[i]]
    if (!inherits(dot, "quosure") || is.null(summarise_simple_dot(dot, schema))) {
      return(FALSE)
    }
  }
  n > 0L
}

# Internal: is `quo` exactly `n()`, the symbol `n` called with no argument?
# (summarise_is_bare_n() also takes `pkg::n()`, which stays on the general steps.)
# @keywords internal
summarise_dot_is_plain_n <- function(quo) {
  expr <- if (inherits(quo, "quosure")) .subset2(quo, 2L) else rlang::quo_get_expr(quo)
  is.call(expr) && length(expr) == 1L && is.null(names(expr)) &&
    identical(.subset2(expr, 1L), summarise_n_sym)
}

# Internal: parse_aggregations() of dots that are all summarise_simple_dot()s (or
# a bare `n()`), or NULL when some dot is not.
# @param dots Named quosures (after auto_name_dots())
# @param schema The input's schema
# @keywords internal
summarise_simple_aggregations <- function(dots, schema) {
  .subset2(summarise_simple_plan(dots, schema), "aggregations")
}

# Internal: summarise_simple_aggregations() together with the verdict of
# summarise_dots_parseable() on the same dots, in one pass over them: for dots
# that are all summarise_simple_dot()s or a bare `n()`, `parseable` is what that
# function says (TRUE iff none is summarise_simple_cpu()).
# @return `list(aggregations =, parseable =)`, or NULL when some dot is neither
# @keywords internal
summarise_simple_plan <- function(dots, schema) {
  n <- length(dots)
  dot_names <- names(dots)
  if (n == 0L || is.null(dot_names)) {
    return(NULL)
  }
  aggregations <- vector("list", n)
  parseable <- TRUE
  for (i in seq_len(n)) {
    # a bare `n()` has no column to judge and no flag or shape to take out:
    # parse_aggregations() makes this very aggregation for it
    if (summarise_dot_is_plain_n(dots[[i]])) {
      aggregations[[i]] <- make_aggregation(dot_names[i], NA_character_, "n")
      next
    }
    simple <- summarise_simple_dot(dots[[i]], schema)
    if (is.null(simple)) {
      return(NULL)
    }
    if (parseable && summarise_simple_cpu(simple, schema)) {
      parseable <- FALSE
      # (F88: the dot that goes to the CPU, and why)
      fallback_dot_failed(i, summarise_simple_cpu_reason(simple, schema))
    }
    aggregations[[i]] <- make_aggregation(
      dot_names[i], simple$col, unname(agg_fn_map[simple$fn]), schema$types[simple$idx],
      na_rm = FALSE, extra = NA_real_
    )
  }
  list(aggregations = aggregations, parseable = parseable)
}

# Internal: does a `fn(<column>)` dot (summarise_simple_dot()) go to the CPU?
# The rules for a bare column argument: a timestamp under a reducer that has
# no timestamp form, a factor, a type the typed allowlist refuses.
# @keywords internal
summarise_simple_cpu <- function(simple, schema) {
  type <- .subset2(schema, "types")[.subset2(simple, "idx")]
  # (a double column: no timestamp or factor, and every reducer of
  # summarise_simple_fns lists FLOAT64 in ir_native_arg_types)
  if (identical(unname(type), "FLOAT64")) {
    return(FALSE)
  }
  fn <- .subset2(simple, "fn")
  (match(fn, summarise_ts_ok_fns, 0L) == 0L && match(unname(type), cuplyr_timestamp_types, 0L) > 0L) ||
    identical(unname(type), "DICTIONARY32") || !ir_type_gate(fn, type)
}
summarise_ts_ok_fns <- c("min", "max", "mean", "median")

# Internal: the shared aggregation pipeline -- temp-column preprocessing,
# aggregation parsing, one ast_summarise push -- used both by the ordinary
# group_by()-or-ungrouped path and by summarise_by_desugar()'s own internal
# grouped summarise call.
#
# @param .data A tbl_gpu (its own `$groups` drive the aggregation)
# @param dots Already auto_name_dots()'d aggregation quosures
# @param retained_groups Character vector (Phase 6, task 3), the group
#   columns to retain on the OUTPUT's `$groups` -- as computed by
#   `resolve_summarise_groups()` for the ordinary `.groups=`-driven path, or
#   `character()` (the default -- always ungrouped) for
#   `summarise_by_desugar()`'s own internal grouped summarise call, which is
#   a pure computation device unrelated to user-visible `.groups=` semantics
#   (`.by=` summarise is always ungrouped, matching dplyr).
# @param agg_info `NULL`, or an environment that receives the parsed
#   `aggregations` (summarise_with_empty_groups() reads their functions and types)
# @param simple_aggs `NULL`, or `summarise_simple_aggregations(dots, schema)` when
#   the caller has already built it
# @param group_order `"keys"` (rows sorted by the group keys, F33) or `"first"`
#   (groups in order of first appearance, what `.by =` gives; #50)
# @param notice_data The table a plan-break notice counts the pending steps of.
#   It is `.data` by default; a caller whose `.data` holds helper steps of its
#   own would pass the user's input instead, so the notice counts only the
#   user's steps. No caller does so today.
# @return A new tbl_gpu, grouped by `retained_groups` (see
#   propagate_groups(), R/execute.R, which reads `node$result_groups`)
# @keywords internal
summarise_core <- function(.data, dots, retained_groups = character(),
                           group_order = "keys",
                           agg_info = NULL, simple_aggs = NULL, ir_cache = NULL,
                           notice_data = .data) {
  # No wrapper of its own (F58): the work below is R logic (quosure parsing,
  # which may evaluate a `probs =`/`n =` argument) around wrapped GPU steps, so
  # a retry belongs to each step, not to a rerun of this parsing. The tables
  # its steps create are freed when the user-level call returns.
  # The common dots, `fn(<column>)` with nothing else in the call, go straight
  # to their aggregations (summarise_simple_aggregations()); anything else
  # takes the general steps below.
  aggregations <- simple_aggs %||% summarise_simple_aggregations(dots, current_schema(.data))
  dot_names <- names(dots)
  # (#22: set on a split call's temp aggregates: the name and the quosure of the
  # user's dot each leaf comes from)
  provenance <- attr(dots, "provenance")
  dot_labels <- provenance$label
  working_data <- .data
  bool_temps <- character()
  user_dots <- NULL  # the dots as written, for a verb-time notice's expression
  if (is.null(aggregations)) {
    # Phase 6, task 6.1 (Fix A): extract and strip any `na.rm = <literal>`
    # named argument BEFORE temp-column preprocessing -- this must happen
    # first so a sub-expression call like `sum(sqrt(x), na.rm = TRUE)` is
    # reduced to the `fn(single_arg)` shape preprocess_agg_expressions() (and
    # parse_aggregations()'s own regex) already understand, with na.rm
    # tracked out-of-band per dot instead of embedded in the call shape.
    # Each reducer's own spelling only (`na_rm` for first()/last()/nth()) --
    # see extract_na_rm()'s docs.
    # (agg_dot_parts() reuses what the pre-pass took from each dot)
    in_schema <- current_schema(.data)
    parts <- lapply(seq_along(dots), function(i) agg_dot_parts(ir_cache, i, dots[[i]], in_schema))
    names(parts) <- names(dots)
    if (any(vapply(parts, is.null, logical(1)))) {
      # Unreachable from summarise(): summarise_dots_parseable() sends these
      # dots to the CPU first.
      stop("internal error: summarise_core() given an NA flag the native path can't take",
           call. = FALSE)
    }
    na_rm_flags <- vapply(parts, `[[`, logical(1), "na_rm")
    # Phase 6, task 6.2: quantile()'s `probs=` / nth()'s `n=` scalar shape
    # parameter is taken out the same way, after the NA flag (so the argument
    # matching never has to understand that control), reducing both to the
    # same single-argument `fn(x)` shape every other aggregation produces.
    agg_extra <- vapply(parts, `[[`, numeric(1), "extra")
    user_dots <- dots
    dots <- lapply(parts, `[[`, "quo")

    # Pre-process: create temporary columns for expressions inside agg functions
    # (e.g. sum(carb == 4)). On a lazy table the call's temps go in one plan
    # mutate (F101), so nothing computes here, except that a window argument
    # holding an integer sum() makes the call compute its pending ops and every
    # window stage.
    preprocess_result <- preprocess_agg_expressions(.data, dots, ir_cache, notice_data, provenance$dot)
    working_data <- preprocess_result$data
    processed_dots <- preprocess_result$dots
    bool_temps <- preprocess_result$bool_temps
    notice_data <- preprocess_result$notice_data

    # Parse the aggregation expressions (now with simple column refs), emitting
    # aggregation structs that carry the cudf-accepted function name (fixes
    # lazy sd()/var(), which used to reach C++ as "sd"/"var" and error out).
    aggregations <- parse_aggregations(current_schema(working_data), processed_dots,
                                       na_rm_flags, agg_extra)
    # quantile()'s names ride on its output column (R/col-attrs.R)
    for (i in seq_along(aggregations)) {
      qn <- .subset2(.subset2(parts, i), "qnames")
      if (!is.null(qn)) aggregations[[i]]$qnames <- qn
    }
  }

  # F124: dplyr's warning for an empty min()/max() names the dot it came from
  aggregations <- minmax_attach_dots(aggregations, ir_cache, .data)

  # (F74) the caller wants to see which aggregations ran
  if (!is.null(agg_info)) agg_info$aggregations <- aggregations

  # F07: an INT32 min()/max() turns the WHOLE result column into FLOAT64
  # (Inf/-Inf) iff some group is empty -- a property of the data, which a
  # schema inferred before running can't know. Such a summarise runs right
  # away (a lazy table first materializes its pending ops) and the schema is
  # corrected from the real result.
  # F80: so does an INT32 sum() on a lazy table: it is a double when a group's
  # sum leaves R's integer range, which a plan with a fixed schema can't say.
  # (BOOL8 sums stay lazy: they overflow only past 2^31 TRUE rows in a group.
  # So does a sum() of a temp column built from a logical expression, F101:
  # its INT32 is a cast of BOOL8.)
  eager <- !identical(.subset2(working_data, "exec_mode"), "lazy")
  # (one loop over the aggregations, not three vapply() closures)
  min_max_now <- sum_now <- logical(length(aggregations))
  for (i in seq_along(aggregations)) {
    agg <- .subset2(aggregations, i)
    if (identical(unname(.subset2(agg, "input_type")), "INT32")) {
      min_max_now[[i]] <- isTRUE(.subset2(agg, "identity"))
      sum_now[[i]] <- !eager && identical(.subset2(agg, "fn"), "sum") &&
        !(.subset2(agg, "input_col") %in% bool_temps)
    }
  }
  if (any(min_max_now | sum_now)) {
    # (the notice names the user's columns that need it, never an internal one)
    named <- vapply(aggregations[min_max_now | sum_now], `[[`, character(1), "output_col")
    # (a leaf of a dot with arithmetic around reducers is named by that dot)
    if (!is.null(dot_labels)) {
      hit <- match(named, dot_names)
      named <- unique(ifelse(is.na(hit), named, dot_labels[hit]))
    }
    reason <- paste0(
      "an integer ", paste(c(if (any(min_max_now)) "min()/max()", if (any(sum_now)) "sum()"), collapse = " or "),
      " (result type depends on the data): ", paste(named, collapse = ", ")
    )
    expr <- summarise_notice_expr(dots, user_dots, which(min_max_now | sum_now), provenance$dot)
    return(summarise_run_now(working_data, aggregations, retained_groups, group_order, reason,
                             notice_data = notice_data, expr = expr))
  }

  # F34: an integer sum() that overflows is a double in dplyr. An eager
  # table reconciles its schema from the result; a lazy plan only gets here
  # for a BOOL8 sum (see above), which keeps INT32 and errors at execution
  # (see ast_summarise(on_sum_overflow=)).
  result <- push_op(working_data, ast_summarise(
    input_node(working_data), aggregations, .subset2(working_data, "groups"), retained_groups,
    on_sum_overflow = if (eager) "double" else "error", group_order = group_order
  ))
  if (eager) reconcile_summarise_types(result) else result
}

# Internal: the text a verb-time notice shows: the first of the `forcing` dots
# whose argument is an expression (`fn(<expression>)`), as the user wrote it,
# flags included; NA when `user_dots` is NULL or none is. A leaf of a dot with
# arithmetic around its reducers (#22, `sources[[i]]` its user dot) is always an
# expression the user wrote: that dot. Called only when a notice can fire, so a
# call that never notifies deparses nothing.
# @keywords internal
summarise_notice_expr <- function(dots, user_dots, forcing, sources = NULL) {
  for (i in forcing) {
    src <- if (i <= length(sources)) sources[[i]]
    if (!is.null(src)) {
      return(notice_expr_text(src))
    }
    if (is.null(user_dots)) next
    e <- rlang::quo_get_expr(dots[[i]])
    if (is.call(e) && length(e) >= 2L && !is.symbol(e[[2L]])) {
      return(notice_expr_text(user_dots[[i]]))
    }
  }
  NA_character_
}

# Internal: run a summarise node immediately, then reconcile the schema with
# the result's real column types (F07, see summarise_core()). Returns a table
# in the input's exec_mode with no pending ops.
# @keywords internal
summarise_run_now <- function(.data, aggregations, retained_groups, group_order = "keys", reason,
                              notice_data = .data, expr = NA_character_) {
  was_lazy <- identical(.subset2(.data, "exec_mode"), "lazy")

  # (only the user's steps: none of summarise()'s own, see summarise_core())
  if (was_lazy && has_pending_ops(.data) && has_pending_ops(notice_data)) {
    notify_materialization("summarise", reason, expr = expr, data = notice_data)
  }
  # (the summarise reads its groups and aggregation inputs: a parquet scan
  # underneath reads just those columns, F85)
  inputs <- unlist(lapply(aggregations, `[[`, "input_col"), use.names = FALSE)
  base <- compute(plan_keep_columns(.data, c(.subset2(.data, "groups"), inputs[!is.na(inputs)])))
  base$exec_mode <- "eager"
  result <- push_op(base, ast_summarise(input_node(base), aggregations,
                                        base$groups, retained_groups,
                                        on_sum_overflow = "double",
                                        group_order = group_order))
  result <- reconcile_summarise_types(result)

  if (was_lazy) {
    result$exec_mode <- "lazy"
  }
  result
}

# Internal: correct an executed summarise result's schema from its real
# column types. The only possible drift is an INT32 column that came back
# double: an INT32 min()/max() promoted to FLOAT64 (F07), or an integer sum()
# that overflowed R's integer range (F34).
# @keywords internal
reconcile_summarise_types <- function(result) {
  actual <- gpu_col_types(.subset2(result, "ptr"))
  promoted <- .subset2(result, "schema")$types == "INT32" & actual == "dbl"  # gpu_col_types() spelling
  if (any(promoted)) {
    result$schema$types[promoted] <- "FLOAT64"
  }
  result
}

# The NA flag each native reducer takes, by its exact name: base R's
# reducers and dplyr's n_distinct() spell it `na.rm`, dplyr's first()/last()/
# nth() `na_rm` (dplyr 1.2.1: `first(x, order_by = NULL, default = NULL,
# na_rm = FALSE)`, `n_distinct(..., na.rm = FALSE)`). n() takes none.
summarise_na_flag <- c(
  sum = "na.rm", mean = "na.rm", min = "na.rm", max = "na.rm", sd = "na.rm",
  var = "na.rm", median = "na.rm", quantile = "na.rm", n_distinct = "na.rm",
  any = "na.rm", all = "na.rm",
  first = "na_rm", last = "na_rm", nth = "na_rm"
)

# Internal: Extract and strip the NA flag from a single summarise()
# aggregation dot (Phase 6, task 6.1, Fix A; task 6.2 for first()/last()/
# nth(); per function since F19-a2)
#
# Only the reducer's own spelling (`summarise_na_flag`) is a flag. The other
# one is left in the call, where it is an extra argument the native shape
# doesn't take, so summarise_dots_parseable() sends the call to dplyr, which
# gives what R gives: one more `...` value for sum()/min()/max()/any()/all()
# (TRUE counts as 1), swallowed by mean()/median(), an "unused argument" error
# for sd()/var()/first()/last()/nth(). A partially matched name
# (`mean(x, na = TRUE)`) is left in the same way.
#
# Both defaults are `FALSE`, matching R's own `na.rm = FALSE` default: any NA
# in a group makes the WHOLE group's aggregation result NA for the mean/sum/
# .../median family. cudf's own groupby aggregations always exclude nulls, so
# this default requires an extra whole-group-null propagation step in
# `gpu_summarise()` (`src/ops_groupby.cpp`) for that family -- `na_rm = FALSE`
# requests that step; `na_rm = TRUE` opts back into cudf's native
# (NA-excluding) behavior directly. `n_distinct()`/`first()`/`last()`/`nth()`
# interpret the SAME flag differently (selecting cudf's own `null_policy`
# directly -- see `make_aggregation()`'s own docs), and `any()`/`all()`
# implement R's three-valued logic with it.
#
# The value must be one ir_na_flag_value() accepts (a single TRUE/FALSE that
# doesn't read the data mask). Anything else -- `na.rm = 1` (which base R
# coerces), `NA`, a vector, a column, the flag given twice -- returns NULL:
# not native, so summarise_dots_parseable() hands the user's dots to dplyr,
# which computes the value or raises its own error.
#
# @param quo A quosure, one summarise() dot (post `auto_name_dots()`)
# @param schema The input's schema (for the column-reference check)
# @return `list(quo = <possibly rewritten quosure, flag stripped>,
#   na_rm = logical(1))`, or NULL when the flag isn't native
# @keywords internal
extract_na_rm <- function(quo, schema) {
  expr <- rlang::quo_get_expr(quo)
  env <- rlang::quo_get_env(quo)
  unchanged <- list(quo = quo, na_rm = FALSE)

  if (!is.call(expr) || is.null(names(expr))) {
    return(unchanged)
  }
  head <- expr[[1]]
  if (is.call(head) && length(head) == 3 && identical(head[[1]], as.name("::"))) {
    head <- head[[3]]  # strip namespace: pkg::fn -> fn
  }
  if (!is.symbol(head)) {
    return(unchanged)
  }
  flag <- summarise_na_flag[as.character(head)]
  if (is.na(flag)) {
    return(unchanged)  # n(), an unknown reducer: any flag stays an argument
  }

  flag_pos <- which(names(expr) == flag)
  if (length(flag_pos) == 0) {
    return(unchanged)
  }
  if (length(flag_pos) > 1) {
    return(NULL)  # R's "matched by multiple actual arguments"
  }
  na_rm_val <- ir_na_flag_value(expr[[flag_pos]], env, schema)
  if (is.null(na_rm_val)) {
    return(NULL)
  }

  list(quo = rlang::new_quosure(expr[-flag_pos], env), na_rm = na_rm_val)
}

# TRUE iff `x` calls one of the functions `fns` (`fn(...)` or `pkg::fn(...)`, at
# any depth, inside a nested quosure too); a symbol of that name is no call.
# @keywords internal
expr_calls_any <- function(x, fns) {
  if (!is.call(x)) {
    return(FALSE)
  }
  head <- x[[1L]]
  if (is.call(head) && length(head) == 3L && identical(head[[1L]], quote(`::`))) {
    head <- head[[3L]]
  }
  if (is.symbol(head) && as.character(head) %in% fns) {
    return(TRUE)
  }
  # (by index: an empty argument, `m[, 1]` or `switch(x, a = , 1)`, is never
  # bound to a variable, whose evaluation would be R's missing-argument error)
  parts <- as.list(x)
  for (i in seq_along(parts)) {
    if (identical(parts[[i]], quote(expr = ))) next
    a <- parts[[i]]
    if (rlang::is_quosure(a)) a <- rlang::quo_get_expr(a)
    if (expr_calls_any(a, fns)) {
      return(TRUE)
    }
  }
  FALSE
}

# Internal (#21): why a summarise() with `quantile()` in a dot that is not the
# whole dot, or read by a later dot, runs on dplyr: R's own rules decide whether
# the result keeps quantile()'s name (`quantile(x, .5) + 1` does, `[[1]]` doesn't).
# NULL when every dot that mentions it is a bare `quantile(...)` that no other
# dot reads.
# @keywords internal
summarise_quantile_names_reason <- function(dots) {
  exprs <- lapply(dots, rlang::quo_get_expr)
  # (a call: a column named `quantile` is no reason)
  mentions <- vapply(exprs, expr_calls_any, logical(1), fns = "quantile")
  bare <- vapply(exprs, function(e) identical(call_head_name(e), "quantile"), logical(1))
  if (any(mentions & !bare)) {
    return("an expression around quantile() keeps or drops its names by R's own rules, which dplyr applies.")
  }
  if (any(!bare & vapply(exprs, function(e) any(all.vars(e) %in% names(dots)[bare]), logical(1)))) {
    return("an expression reads a quantile() result, whose names R's own rules carry.")
  }
  NULL
}

# Internal: Extract and strip `quantile()`'s `probs=` / `nth()`'s `n=`
# scalar shape parameter from a single summarise() aggregation dot (Phase
# 6, task 6.2)
#
# Both `quantile(x, probs)` and `nth(x, n)` are two-(or-more)-argument
# calls whose SECOND argument is a scalar "which one" parameter, not a
# data column -- `decompose_agg_call()`'s generic 0-or-1-arg shape (used
# by every other aggregation) can't represent this, so it's extracted
# out-of-band here, run AFTER `extract_na_rm()` (so any na.rm=/na_rm=
# has already been stripped and doesn't need to be understood by this
# function's own argument matching), reducing the call to the same
# single-argument `fn(x)` shape every other aggregation produces --
# `preprocess_agg_expressions()`/`parse_aggregations()` need no
# quantile()/nth()-specific handling at all past this point.
#
# @param quo A quosure, one summarise() dot (post `extract_na_rm()`)
# @param schema The input's schema: a shape argument that reads one of its
#   columns is dplyr's (NULL: not checked)
# @return `list(quo = <possibly rewritten quosure>, extra = <numeric
#   scalar, NA_real_ if not applicable>)`
# @keywords internal
extract_agg_shape_param <- function(quo, schema = NULL) {
  expr <- rlang::quo_get_expr(quo)
  env <- rlang::quo_get_env(quo)

  if (!is.call(expr)) {
    return(list(quo = quo, extra = NA_real_))
  }

  head <- expr[[1]]
  if (is.call(head) && length(head) == 3 && identical(head[[1]], as.name("::"))) {
    head <- head[[3]]  # strip namespace: pkg::fn -> fn
  }
  if (!is.symbol(head)) {
    return(list(quo = quo, extra = NA_real_))
  }
  fn_name <- as.character(head)

  if (identical(fn_name, "quantile")) {
    return(extract_quantile_probs(expr, env, quo, schema))
  }
  if (identical(fn_name, "nth")) {
    return(extract_nth_position(expr, env, quo, schema))
  }

  list(quo = quo, extra = NA_real_)
}

# Internal: `quantile()`'s own argument-matching, called from
# `extract_agg_shape_param()`
#
# Only a SINGLE probability is supported (scratchpad/todo.md's explicit
# scope cut for this wave): `probs=` must evaluate to one value in `[0,
# 1]`. `type=` (R's own quantile "algorithm" selector, default `7`) is
# validated but never threaded through -- cuplyr computes R's own default
# `type = 7` (the order statistics and R's own interpolation arithmetic,
# `type7()` in `src/ops_groupby.cpp`) -- so a `type=` OTHER than `7` is
# rejected outright (no silent divergence) rather than silently computing the
# wrong thing. `names=`/`digits=` only
# affect the OUTPUT NAME's label/rounding in real R (never the value
# itself), so both are accepted and ignored.
#
# @keywords internal
extract_quantile_probs <- function(expr, env, quo, schema = NULL) {
  # (#75) `quantile(x, <number>)`, the shape a wide quantile() expands to, is
  # matched by position: no call_match(), and a literal probability needs no
  # evaluation.
  # (reframe() writes `quantile(x, probs = p, names = FALSE)`, na.rm taken, by
  # position too)
  plain <- length(expr) == 3L && is.null(names(expr))
  no_names <- !plain && length(expr) == 4L && identical(names(expr), c("", "", "probs", "names")) &&
    identical(expr[[4L]], FALSE)
  if (plain) {
    present_args <- list(x = expr[[2L]], probs = expr[[3L]])
  } else if (no_names) {
    present_args <- list(x = expr[[2L]], probs = expr[[3L]], names = FALSE)
  } else {
    proto <- function(x, probs = c(0, 0.25, 0.5, 0.75, 1), na.rm = FALSE,
                       names = TRUE, type = 7, digits = 7) NULL
    present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
    if (is.null(present)) {
      stop("Invalid quantile() call in aggregation expression: ",
           rlang::quo_text(quo), call. = FALSE)
    }
    present_args <- as.list(present)[-1]
  }

  if (is.null(present_args$x)) {
    stop("quantile() requires an `x` argument: ", rlang::quo_text(quo), call. = FALSE)
  }
  # extract_na_rm() already took an exact `na.rm =`; one left here was
  # partially matched (`na = TRUE`), and the rewrite below would drop it.
  if (!is.null(present_args[["na.rm"]])) {
    stop("summarise()'s quantile() takes na.rm only by its full name: ",
         rlang::quo_text(quo), call. = FALSE)
  }
  # (#75) `probs`, `names`, `digits` and `type` are evaluated here, outside the
  # data mask: one that reads a column (`quantile(x, p)` with a column `p`) is
  # dplyr's to evaluate, per group, in the mask.
  if (!is.null(schema)) {
    for (a in present_args[c("probs", "names", "type", "digits")]) {
      if (is.language(a) && expr_has_column_ref(a, schema)) {
        stop("summarise()'s quantile() takes no column in `probs`, `names`, `digits` or `type`: ",
             rlang::quo_text(quo), call. = FALSE)
      }
    }
  }

  if (!is.null(present_args$type)) {
    # (F83: a value that warns is dplyr's, ir_fold_eval(): NULL, so the CPU)
    type_val <- ir_fold_eval(rlang::eval_tidy(rlang::new_quosure(present_args$type, env)))$value
    if (is.null(type_val) || !is.numeric(type_val) || length(type_val) != 1 || type_val != 7) {
      stop("summarise()'s quantile() only supports type = 7 (R's own default): ",
           rlang::quo_text(quo), call. = FALSE)
    }
  }

  if (is.null(present_args$probs)) {
    stop("summarise()'s quantile() requires a single `probs` value: ",
         rlang::quo_text(quo), call. = FALSE)
  }
  probs_val <- if ((plain || no_names) && is.double(present_args$probs) && length(present_args$probs) == 1L &&
                   is.null(attributes(present_args$probs))) {
    present_args$probs
  } else {
    ir_fold_eval(rlang::eval_tidy(rlang::new_quosure(present_args$probs, env)))$value
  }
  ir_check_timespan_lit(probs_val)  # F48: a Period/Duration `probs`: CPU
  if (is.null(probs_val) || !is.numeric(probs_val) || inherits(probs_val, "integer64") ||
      length(probs_val) != 1 || is.na(probs_val) || probs_val < 0 || probs_val > 1) {
    stop("summarise()'s quantile() requires a single probability in [0, 1]: ",
         rlang::quo_text(quo), call. = FALSE)
  }

  # quantile() names its result ("50%"): the name of the output (#21). A
  # `names`/`digits` that isn't a plain value is dplyr's to evaluate.
  qnames <- NULL
  names_val <- if (is.null(present_args$names)) TRUE else
    if (is.logical(present_args$names) && length(present_args$names) == 1L) present_args$names else
    ir_fold_eval(rlang::eval_tidy(rlang::new_quosure(present_args$names, env)))$value
  digits_val <- if (is.null(present_args$digits)) 7 else
    ir_fold_eval(rlang::eval_tidy(rlang::new_quosure(present_args$digits, env)))$value
  if (!(isTRUE(names_val) || isFALSE(names_val)) ||
      !(is.numeric(digits_val) && length(digits_val) == 1L && !is.na(digits_val))) {
    stop("summarise()'s quantile() takes a plain `names` and `digits`: ",
         rlang::quo_text(quo), call. = FALSE)
  }
  if (isTRUE(names_val)) {
    # quantile()'s own label, worked out on every call (it follows
    # getOption("OutDec"), so none is kept). With the default digits it is
    # stats' internal `format_perc()` of one probability, written out; a given `digits`
    # goes through quantile() itself, whose checks (`digits >= 1`) then raise
    # the error that sends the call to dplyr, which raises its own; so does a
    # warning (`digits` past 50), which dplyr then gives.
    qnames <- if (is.null(present_args$digits)) {
      paste0(formatC(100 * probs_val, format = "fg", width = 1, digits = 7), "%")
    } else {
      names(withCallingHandlers(
        stats::quantile(0, probs_val, digits = digits_val),
        warning = function(w) {
          stop("summarise()'s quantile() label warns: ", rlang::quo_text(quo), call. = FALSE)
        }
      ))
    }
  }

  list(
    quo = rlang::new_quosure(rlang::call2("quantile", present_args$x), env),
    extra = as.double(probs_val),
    qnames = qnames
  )
}

# Internal: `nth()`'s own argument-matching, called from
# `extract_agg_shape_param()`
#
# `order_by=`/`default=` are rejected outright (not implemented this
# wave, mirroring `ir_parse_first_last_nth()`'s identical cut for the
# window-function `nth()` -- R/ir.R); `n` must be a single non-zero
# integer (dplyr's own 1-based/negative convention, translated to cudf's
# `NTH_ELEMENT` convention in `gpu_summarise()`, mirroring
# `src/ops_window.cpp`'s existing translation for the window path).
#
# @keywords internal
extract_nth_position <- function(expr, env, quo, schema = NULL) {
  proto <- function(x, n, order_by = NULL, default = NULL, na_rm = FALSE) NULL
  present <- tryCatch(rlang::call_match(expr, proto, defaults = FALSE), error = function(e) NULL)
  if (is.null(present)) {
    stop("Invalid nth() call in aggregation expression: ", rlang::quo_text(quo), call. = FALSE)
  }
  present_args <- as.list(present)[-1]

  if (!is.null(present_args$order_by) || !is.null(present_args$default)) {
    stop("summarise()'s nth() does not support order_by=/default=: ",
         rlang::quo_text(quo), call. = FALSE)
  }
  # extract_na_rm() already took an exact `na_rm =`; one left here was
  # partially matched (`na = TRUE`), and the rewrite below would drop it.
  if (!is.null(present_args[["na_rm"]])) {
    stop("summarise()'s nth() takes na_rm only by its full name: ",
         rlang::quo_text(quo), call. = FALSE)
  }
  if (is.null(present_args[["x"]]) || is.null(present_args[["n"]])) {
    stop("nth() requires `x` and `n` arguments: ", rlang::quo_text(quo), call. = FALSE)
  }

  # (#223) `n` is evaluated here, outside the data mask: one that reads a
  # column is dplyr's to evaluate, in the mask.
  if (!is.null(schema) && is.language(present_args$n) && expr_has_column_ref(present_args$n, schema)) {
    stop("summarise()'s nth() takes no column in `n`: ", rlang::quo_text(quo), call. = FALSE)
  }
  n_val <- ir_fold_eval(rlang::eval_tidy(present_args$n, data = list(), env = env))$value
  ir_check_timespan_lit(n_val)  # F48: a Period/Duration `n`: CPU (parseable pre-pass)
  if (is.null(n_val) || !is.numeric(n_val) || inherits(n_val, "integer64") ||
      length(n_val) != 1 || is.na(n_val) || n_val != round(n_val) || n_val == 0) {
    stop("nth() requires a single non-zero integer position: ",
         rlang::quo_text(quo), call. = FALSE)
  }

  list(
    quo = rlang::new_quosure(rlang::call2("nth", present_args$x), env),
    extra = as.double(n_val)
  )
}

# Internal: `.by=` desugar for summarise() (Phase 5, task W9; #50)
#
# Groups `.data` by `by_cols` and runs ONE summarise with
# `group_order = "first"`: gpu_summarise() puts the groups in order of first
# appearance, dplyr's `.by=` order (vctrs::vec_group_loc()): each group's
# first row is a MIN over the row position in the same groupby, and the k-row
# result is sorted by it; the keys are never sorted. No row-id column, no
# arrange(), no select(). The result is ungrouped (summarise_core() is called
# with its default `retained_groups = character()`: the grouping is a pure
# computation device, unrelated to `.groups=`), matching dplyr's `.by=`.
#
# @param .data A tbl_gpu, confirmed ungrouped by resolve_by() before this is
#   ever called
# @param dots The already-auto_name_dots()'d aggregation quosures (`...`)
# @param by_cols Character vector, the resolved `.by=` columns
# @param ir_cache,simple_aggs What summarise_impl() already built for the dots,
#   passed on to summarise_core()
# @return A new (ungrouped) tbl_gpu, one row per distinct `by_cols`
#   combination, in first-appearance order
# @keywords internal
summarise_by_desugar <- function(.data, dots, by_cols, ir_cache = NULL, simple_aggs = NULL) {
  # Set groups directly (equivalent to group_by(by_cols), but avoids a
  # round trip through the group_by() generic for a purely internal step).
  grouped <- new_tbl_gpu(
    ptr = .subset2(.data, "ptr"),
    schema = .subset2(.data, "schema"),
    lazy_ops = .subset2(.data, "lazy_ops"),
    groups = by_cols,
    exec_mode = .subset2(.data, "exec_mode"),
    col_attrs = .subset2(.data, "col_attrs")
  )

  result <- summarise_core(grouped, dots, group_order = "first", simple_aggs = simple_aggs,
                           ir_cache = ir_cache)
  # the grouping above was internal: summarise() keeps only the bare class
  copy_frame_meta(result, .data, attrs = FALSE)
}

#' @rdname summarise.tbl_gpu
#' @export
summarize.tbl_gpu <- summarise.tbl_gpu

# Internal: Strip a leading `pkg::` qualifier from an aggregation call's
# text (e.g. `dplyr::n()` -> `n()`, `stats::sd(mpg)` -> `sd(mpg)`), so the
# shape-matching regexes below (and in parse_aggregations()) see the bare
# call regardless of how the user namespaced it.
#
# @param expr_text Character, expression text from rlang::quo_text()
# @return Character, with any leading `identifier::` removed
# @keywords internal
strip_ns_prefix <- function(expr_text) {
  sub("^[a-zA-Z_][a-zA-Z0-9_.]*::", "", trimws(expr_text))
}

# Internal: decompose an aggregation dot's raw expression into a bare
# `fn(arg)` (or no-arg `fn()`) shape, stripping one leading `pkg::`
# qualifier from the call head, e.g. `dplyr::n()` -> list(fn_name = "n",
# arg = NULL), `stats::sd(mpg)` -> list(fn_name = "sd", arg = quote(mpg)).
# Returns `NULL` if `expr` isn't a call, its head isn't a (possibly
# namespaced) bare symbol, or it has more than one argument (multi-arg
# aggregations like `quantile(x, 0.5)` aren't supported -- left alone here,
# parse_aggregations() raises the actual diagnosable error for these).
#
# @param expr A language object (rlang::quo_get_expr() of a summarise() dot)
# @return `list(fn_name, arg)` (`arg` is `NULL` for a no-arg call), or `NULL`
# @keywords internal
decompose_agg_call <- function(expr) {
  if (!is.call(expr)) {
    return(NULL)
  }

  head <- expr[[1]]
  if (is.call(head) && length(head) == 3 && identical(head[[1]], as.name("::"))) {
    head <- head[[3]]  # strip namespace: pkg::fn -> fn
  }
  if (!is.symbol(head)) {
    return(NULL)
  }

  n_args <- length(expr) - 1L
  if (n_args == 0) {
    return(list(fn_name = as.character(head), arg = NULL))
  }
  if (n_args == 1) {
    return(list(fn_name = as.character(head), arg = expr[[2]]))
  }
  NULL
}

# Internal (F88): why summarise() leaves dot `expr`, whose head `head` is not
# one of its reducers, to dplyr. A head with no GPU handler anywhere is said to
# have none (cor(), weighted.mean()); any other breaks summarise()'s own rule:
# reducer calls, with GPU arithmetic on their results (#22) and GPU expressions of
# columns inside them (`max(x) - min(x)`, `sqrt(mean(x))`, `mean(x * y)`).
# @keywords internal
summarise_shape_reason <- function(expr, head) {
  rule <- "summarise() runs reducer calls on the GPU, with arithmetic around them or inside them (such as `mean(x * y) + 1`)"
  inner <- unlist(lapply(as.list(expr)[-1L], rowwise_call_heads), use.names = FALSE)
  shape <- if (any(match(inner, agg_functions, 0L) > 0L)) {
    sprintf("%s, not a `%s()` call around reducers in this form; dplyr evaluates this one.", rule, head)
  } else {
    sprintf("%s, and this one calls no reducer; dplyr evaluates it.", rule)
  }
  fallback_no_gpu_text(head, shape)
}

# Internal (F75): the IR of aggregate argument `arg_quo` of dot `i`: the one
# the pre-pass (summarise_dots_parseable()) parsed and kept in `ir_cache` when it
# is for the same argument, else a fresh parse. Parsing evaluates the column-free
# calls it folds (and warns for them), so a dot is parsed once per summarise().
# @keywords internal
agg_arg_ir <- function(ir_cache, i, arg_quo, schema) {
  if (!is.null(ir_cache)) {
    hit <- ir_cache[[as.character(i)]]
    if (!is.null(hit) && identical(hit$arg, rlang::quo_get_expr(arg_quo))) {
      return(hit$ir)
    }
  }
  ir_parse_quo(arg_quo, schema)
}

# Internal (F75): dot `i` of summarise() with its `na.rm =` flag and its
# `probs =`/`n =` value taken out (extract_na_rm(), extract_agg_shape_param()):
# `list(quo, na_rm, extra)`, or NULL when the NA flag is not one the native path
# takes. Both extractions evaluate the value they read, so the first call keeps
# the answer in `ir_cache` and every later stage (summarise_core(), the
# empty-value screen) reuses it: a dot's flag and shape value are evaluated, and
# warn, once per summarise(). An error of the shape extraction propagates (and
# is not cached).
# @keywords internal
agg_dot_parts <- function(ir_cache, i, dot, schema) {
  key <- paste0("parts", i)
  if (!is.null(ir_cache)) {
    hit <- ir_cache[[key]]
    if (!is.null(hit) && identical(hit$dot, dot)) {
      return(hit$parts)
    }
  }
  stripped <- extract_na_rm(dot, schema)
  if (is.null(stripped)) {
    return(NULL)
  }
  shaped <- extract_agg_shape_param(stripped$quo, schema)
  parts <- list(quo = shaped$quo, na_rm = stripped$na_rm, extra = shaped$extra,
                qnames = shaped$qnames)
  if (!is.null(ir_cache)) {
    ir_cache[[key]] <- list(dot = dot, parts = parts)
  }
  parts
}

# Internal: Pre-process aggregation expressions
#
# Detects expressions inside aggregation functions (e.g., sum(carb == 4),
# mean(sqrt(x)), sum(x %% 2 == 0)) and creates temporary columns for them
# via the expression IR (R/ir.R) -- the same evaluator filter()/mutate()
# use. Since the aggregation's argument is parsed with `ir_parse_quo()`,
# any expression shape the IR understands is now a valid aggregation
# sub-expression (T7 widens this from the previous single-operator-only
# regex whitelist to "ir_parse_quo() succeeds").
#
# On a lazy table (F101) the loop only classifies: every window argument is
# planned together and every temp column of the call goes in one plan mutate
# below the summarise node (`push_agg_temps()`), so nothing computes here, the
# optimizer sees the whole plan, and the plan's depth follows the windows'
# nesting, not the number of dots (a plan walker recurses once per node). The
# one exception is a window argument holding an integer sum(): the call computes
# (and notifies) first, because an overflow must raise here, where the call
# reruns on the CPU (F42). See resolve_deferred_agg_windows(). An eager table
# builds each dot's temp column as the loop reaches it.
#
# @param .data A tbl_gpu object
# @param dots Quosures from summarise()
# @param notice_data The table a notice counts the pending steps of (see
#   summarise_core())
# @param sources NULL, or per dot the user's dot it is a leaf of (#22: a split
#   call's provenance `dot`; NULL entries for plain dots), for a notice's expression
# @return List with modified data, simplified dots, `bool_temps`: the names
#   of the temp columns built from a logical expression (declared INT32), whose
#   sum() cannot change type (summarise_core()), and `notice_data`: the table
#   later notices count the pending steps of (the input after a compute here,
#   which ran the user's steps)
# @keywords internal
preprocess_agg_expressions <- function(.data, dots, ir_cache = NULL, notice_data = .data,
                                       sources = NULL) {
  working_data <- .data
  new_dots <- vector("list", length(dots))
  names(new_dots) <- names(dots)
  temp_cols <- list()
  bool_temps <- character()
  # (lazy only) what the dots queue: the plain temps, the window arguments, and
  # for each dot sharing a window argument its index there and its reducer
  lazy <- identical(.subset2(.data, "exec_mode"), "lazy")
  plain_temps <- list()
  reserved <- character()
  window_args <- list()
  dot_window <- integer(length(dots))
  dot_fn <- character(length(dots))

  for (i in seq_along(dots)) {
    quo <- dots[[i]]
    raw_expr <- rlang::quo_get_expr(quo)
    env <- rlang::quo_get_env(quo)

    decomposed <- decompose_agg_call(raw_expr)

    if (is.null(decomposed) || is.null(decomposed$arg)) {
      # Not a `fn(single_arg)` shape (includes bare `n()`), or not a call
      # at all: nothing to preprocess. parse_aggregations() validates the
      # shape (and raises its own diagnosable error) from here.
      new_dots[[i]] <- quo
      next
    }

    arg_expr <- decomposed$arg

    # A bare column reference (the common case, e.g. sum(mpg)) needs no
    # temp column -- and is safe to check even while lazy ops are still
    # pending, since it's a pure schema lookup with no GPU work involved.
    if (is.symbol(arg_expr) && as.character(arg_expr) %in% current_schema(working_data)$names) {
      new_dots[[i]] <- quo
      next
    }

    arg_quo <- rlang::new_quosure(arg_expr, env)
    ir <- agg_arg_ir(ir_cache, i, arg_quo, current_schema(working_data))

    # A factor column spelled through the pronoun or parentheses (`.data$f`,
    # `.data[["f"]]`, `(f)`) parses to a bare `col` node: rewrite to fn(<f>)
    # like the bare-symbol branch above, so n_distinct() of a factor stays
    # native (F18's rule) instead of copying DICTIONARY32 into a temp column.
    # Limited to factors so every other type keeps its existing path.
    if (!is.null(ir) && identical(ir$kind, "col") &&
        identical(decomposed$fn_name, "n_distinct") &&
        identical(ir_factor_rule(ir, current_schema(working_data)), "bare")) {
      new_dots[[i]] <- rlang::new_quosure(
        as.call(list(as.name(decomposed$fn_name), as.name(ir$name))),
        rlang::base_env()
      )
      next
    }

    # any()/all()/first()/last()/nth(): keep a BOOL8-inferred sub-expression
    # (e.g. `any(x > 3)`) as BOOL8 rather than the sum()-oriented INT32
    # promotion every other aggregation wants -- see agg_keeps_bool().
    keep_bool <- agg_keeps_bool(decomposed$fn_name)

    # F22: dots that aggregate the same expression (reframe()'s k quantiles
    # of `x * 2` or `cumsum(x)`) share one temp column: the parsed IR already
    # holds any value the expression took from the environment, so equal IR is
    # an equal column. A window argument's column depends on the IR plus
    # working_data's groups and row order, which no dot changes. Each temp
    # column (and each window stage) copies the whole table, so k of them cost
    # k times the table. The IR is compared bitwise (num.eq = FALSE): by
    # default identical() calls 0 and -0 equal, and `x / 0` and `x / -0` are
    # different columns (F67). A window argument that resolved to a bare column
    # (`lag(b)`) is the window's own output whatever `keep_bool` is, so any
    # later dot shares it. (On a lazy table a window argument's column isn't
    # known yet: a sharing dot records which queued argument it follows. Whether
    # it is bare isn't known either, so two `keep_bool`s queue two arguments,
    # and the plan's CSE gives both the one window column when it is bare.)
    if (!is.null(ir)) {
      shared <- Find(function(t) {
        (isTRUE(t$bare) || identical(t$keep_bool, keep_bool)) &&
          identical(t$ir, ir, num.eq = FALSE)
      }, temp_cols)
      if (!is.null(shared)) {
        if (!is.null(shared$window)) {
          dot_window[[i]] <- shared$window
          dot_fn[[i]] <- decomposed$fn_name
        } else {
          new_dots[[i]] <- agg_temp_dot(decomposed$fn_name, shared$name)
        }
        next
      }
    }

    # Phase 6, task 4: windows-inside-summarise (`sum(cumsum(v))`,
    # `last(cumsum(v))`, ...) -- checked BEFORE the ir_is_const() check below,
    # since a window call with no column argument at all (e.g. bare
    # `row_number()`) has no ir_cols() of its own and would otherwise be
    # (wrongly) treated as a constant subtree. See resolve_agg_window_arg()'s
    # own docs for the full derivation and scope boundary.
    if (!is.null(ir) && ir_has_window(ir)) {
      if (lazy) {
        window_args[[length(window_args) + 1L]] <- list(i = i, ir = ir, keep_bool = keep_bool)
        temp_cols[[length(temp_cols) + 1L]] <- list(ir = ir, keep_bool = keep_bool,
                                                    window = length(window_args))
        dot_window[[i]] <- length(window_args)
        dot_fn[[i]] <- decomposed$fn_name
        next
      }

      win_plan <- plan_window_stages(stats::setNames(list(ir), "..agg_arg.."),
                                     current_schema(working_data), working_data$groups)
      resolved <- resolve_agg_window_arg(working_data, win_plan, decomposed$fn_name, i)
      working_data <- resolved$data
      if (isTRUE(resolved$bool_origin)) bool_temps <- c(bool_temps, resolved$col_name)
      temp_cols[[length(temp_cols) + 1L]] <- list(ir = ir, keep_bool = keep_bool,
                                                  name = resolved$col_name,
                                                  bare = isTRUE(resolved$bare))

      new_dots[[i]] <- agg_temp_dot(decomposed$fn_name, resolved$col_name)
      next
    }

    if (is.null(ir) || ir_is_const(ir)) {
      # Either genuinely unparseable by the expression IR, or a constant
      # subtree with no column reference at all (e.g. `sum(5)`): neither is
      # a temp-column shape. Leave the dot untouched -- parse_aggregations()
      # raises the actual diagnosable error for these rare/degenerate
      # shapes (a literal that isn't a valid column reference).
      new_dots[[i]] <- quo
      next
    }

    # Create a temporary column name (index-based, so it stays unique even
    # though not every dot ends up needing one; unique against the table, so a
    # plan mutate never overwrites a user column of that name, and against the
    # names already queued: `.temp_agg_1` can become `.temp_agg_11`).
    if (lazy) {
      temp_col_name <- unique_temp_name(paste0(".temp_agg_", i),
                                        c(current_schema(working_data)$names, reserved))
      reserved <- c(reserved, temp_col_name)
      plain_temps[[length(plain_temps) + 1L]] <- list(name = temp_col_name, ir = ir,
                                                      keep_bool = keep_bool)
    } else {
      temp_col_name <- unique_temp_name(paste0(".temp_agg_", i), current_schema(working_data)$names)
      if (temp_is_bool_origin(ir, current_schema(working_data), keep_bool)) {
        bool_temps <- c(bool_temps, temp_col_name)
      }
      working_data <- create_temp_column(working_data, temp_col_name, ir, keep_bool = keep_bool)
    }
    temp_cols[[length(temp_cols) + 1L]] <- list(ir = ir, keep_bool = keep_bool, name = temp_col_name)

    # Create a new quosure with the temp column name, e.g. `sum(.temp_agg_3)`.
    new_dots[[i]] <- agg_temp_dot(decomposed$fn_name, temp_col_name)
  }

  if (lazy) {
    if (length(window_args) > 0L) {
      resolved <- resolve_deferred_agg_windows(working_data, window_args, dots, notice_data, reserved,
                                                sources)
      working_data <- resolved$data
      notice_data <- resolved$notice_data
      plain_temps <- c(plain_temps, resolved$temps)
      for (i in which(dot_window > 0L)) {
        new_dots[[i]] <- agg_temp_dot(dot_fn[[i]], resolved$cols[[dot_window[[i]]]])
      }
    }
    pushed <- push_agg_temps(working_data, plain_temps)
    working_data <- pushed$data
    bool_temps <- pushed$bool_temps
  }

  list(data = working_data, dots = new_dots, bool_temps = bool_temps, notice_data = notice_data)
}

# Internal: the dot `fn(col)` an aggregation becomes once its argument is a column
# @keywords internal
agg_temp_dot <- function(fn_name, col_name) {
  rlang::new_quosure(as.call(list(as.name(fn_name), as.name(col_name))), rlang::base_env())
}

# Internal (F101): plan every window argument a lazy summarise() queued in one
# plan_window_stages() call, so the same stage holds the specs of every dot and
# the stage count follows the nesting depth. The stages stay in the plan, unless
# a spec is an integer window sum(): then the pending ops compute first (one
# notice, naming the first dot that holds one) and the stages run here, so an
# overflow reruns the call on the CPU where it is caught (F42).
#
# @param working_data A lazy tbl_gpu
# @param window_args Queued arguments, `list(i, ir, keep_bool)` in dot order
# @param dots The dots, for the notice's expression
# @param notice_data The table a notice counts the pending steps of
# @param reserved Temp names already taken by the call's plain temps
# @param sources As preprocess_agg_expressions()'s
# @return `list(data, notice_data, cols, temps)`: `cols` is each argument's
#   column; `temps` is `list(name, ir, keep_bool)` for the arguments that are not
#   a bare window output and still need a temp column
# @keywords internal
resolve_deferred_agg_windows <- function(working_data, window_args, dots, notice_data, reserved,
                                         sources = NULL) {
  schema <- current_schema(working_data)
  groups <- .subset2(working_data, "groups")
  # (not a name a window call could read, which would start a new batch)
  arg_names <- vapply(window_args, function(w) {
    unique_temp_name(paste0("..agg_arg..", w$i), schema$names)
  }, character(1))
  plan <- plan_window_stages(stats::setNames(lapply(window_args, `[[`, "ir"), arg_names),
                             schema, groups)
  all_specs <- unlist(lapply(plan$stages, `[[`, "specs"), recursive = FALSE)
  check_agg_window_specs(all_specs)

  int_sum <- any(vapply(all_specs, window_spec_int_sum, logical(1)))
  if (int_sum && has_pending_ops(working_data)) {
    if (has_pending_ops(notice_data)) {
      first <- first_agg_int_sum_dot(window_args, schema, groups)
      # (a leaf of a dot with arithmetic around its reducers shows that dot)
      src <- if (first <= length(sources)) sources[[first]]
      notify_materialization("summarise", "a window call inside an aggregation needs its input computed",
                             notice_expr_text(src %||% dots[[first]]), data = notice_data)
    }
    working_data <- compute(working_data)
    # (the user's steps have run: a later site counts none of them)
    notice_data <- working_data
  }
  working_data <- agg_window_rerun_on_overflow(
    push_agg_window_stages(working_data, plan$stages, run_now = int_sum)
  )

  after <- current_schema(working_data)$names
  cols <- character(length(window_args))
  temps <- list()
  for (k in seq_along(window_args)) {
    post_ir <- plan$post[[k]]
    if (identical(post_ir$kind, "col")) {
      cols[[k]] <- post_ir$name
      next
    }
    cols[[k]] <- unique_temp_name(paste0(".temp_agg_win_", window_args[[k]]$i), c(after, reserved))
    reserved <- c(reserved, cols[[k]])
    temps[[length(temps) + 1L]] <- list(name = cols[[k]], ir = post_ir,
                                        keep_bool = window_args[[k]]$keep_bool)
  }
  list(data = working_data, notice_data = notice_data, cols = cols, temps = temps)
}

# Internal: the first queued window argument that holds an integer window sum()
# on its own (the joint plan's CSE can't say which dot a spec came from). Only
# reached when the call is about to compute anyway.
# @keywords internal
first_agg_int_sum_dot <- function(window_args, schema, groups) {
  for (w in window_args) {
    plan <- plan_window_stages(list(..agg_arg.. = w$ir), schema, groups)
    specs <- unlist(lapply(plan$stages, `[[`, "specs"), recursive = FALSE)
    if (any(vapply(specs, window_spec_int_sum, logical(1)))) {
      return(w$i)
    }
  }
  window_args[[1L]]$i
}

# Internal (F101): push the single mutate holding every temp column of a lazy
# summarise(), each `list(name, ir, keep_bool)`, typed against the table after the
# window stages. Declared INT32 under create_temp_column()'s rule; the temps read
# only the input and the window columns, never each other. Nothing to add: no node.
# @return `list(data, bool_temps)`, `bool_temps` as preprocess_agg_expressions()
# @keywords internal
push_agg_temps <- function(working_data, temps) {
  if (length(temps) == 0L) {
    return(list(data = working_data, bool_temps = character()))
  }
  schema <- current_schema(working_data)
  bool_origin <- logical(length(temps))
  exprs <- vector("list", length(temps))
  for (k in seq_along(temps)) {
    temp <- temps[[k]]
    exprs[[k]] <- make_mutate_expr(temp$name, temp$ir, schema)
    bool_origin[[k]] <- temp_is_bool_origin(temp$ir, schema, temp$keep_bool)
    if (bool_origin[[k]]) exprs[[k]]$output_type <- "INT32"
  }
  list(data = push_op(working_data, ast_mutate(input_node(working_data), exprs)),
       bool_temps = vapply(temps[bool_origin], `[[`, character(1), "name"))
}

# Internal: windows-inside-summarise (Phase 6, task 4) -- resolve an
# aggregation's OWN argument tree, already confirmed to contain a window-
# function call (`ir_has_window(ir)`), into a plain materialized column
# reference, by reusing the exact window-decomposition machinery
# `mutate()`'s own window path drives (`plan_window_stages()`/
# `decompose_window_group()`, `R/window.R`, Phase 5): `summarise(z =
# last(cumsum(v)))` verified empirically against dplyr 1.2.1 to compute
# `cumsum(v)` PER GROUP first (over each group's own row order), THEN
# reduce that per-row result with `last()` -- exactly the two-step shape
# `plan_window_stages()` (window stage(s) materializing a temp column) +
# the aggregation's OWN reduction (parse_aggregations(), unchanged) already
# gives for free once the window stages are pushed onto `working_data`
# BEFORE the enclosing `summarise()` node.
#
# Windowing happens against `working_data`'s OWN current `$groups` -- the
# SAME grouping `gpu_summarise()` will reduce over moments later (whether
# real `group_by()` columns or, for `summarise(.by=)`, the internal
# `summarise_by_desugar()` call's own `by_cols` grouping) -- so the window
# "sees" exactly the rows/groups the aggregation itself will reduce.
#
# Scope boundary (documented, not a silent gap): only ONE aggregation's OWN
# argument tree is decomposed at a time. Arbitrary window nesting WITHIN
# that one argument is fully supported (same machinery `mutate()` uses for
# one dot) -- `sum(cumsum(x))`, `last(cumsum(v))`, `sum(v - lag(v, default =
# 0))`, `mean(cumsum(v) - lag(cumsum(v)))` (two window calls sharing a
# CSE'd subexpression, deduplicated by `ir_extract_windows()`'s own hash-
# keyed cache) all work. Combining TWO SEPARATE aggregation calls at the
# DOT level (`summarise(z = sum(cumsum(x)) - mean(y))`) is not done here
# either: summarise_post_split() (R/summarise-post.R, #22) cuts such a dot
# into its reducer calls first, each of which comes here as a dot of its own
# (a temp aggregate), and the arithmetic around them runs on the aggregated
# table afterwards.
#
# An unlowerable window spec inside the argument (currently only
# `roll_median()`, per `window_spec_lowerable()`) is rejected with a clear,
# summarise()-specific error BEFORE any stage is pushed (mirroring
# `mutate_window()`'s own "validate every spec before executing any of
# them" discipline, R/mutate.R) -- summarise() has no CPU fallback to drop
# back to the way `mutate_window_fallback()` can, so this is a hard error
# rather than a silent re-route.
#
# Eager tables only: a lazy table queues its window arguments and takes
# resolve_deferred_agg_windows() (F101).
#
# @param working_data An eager tbl_gpu
# @param plan `plan_window_stages()` of the aggregation's argument (named
#   `..agg_arg..`), planned by the caller against `working_data`'s schema
# @param fn_name Character scalar, the aggregation function's OWN name
#   (e.g. `"sum"`, `"last"`) -- used only to decide `keep_bool` (see
#   `agg_keeps_bool()`: any/all/first/last/nth), if the post-decomposition
#   expression still needs its own temp-column computation
# @param dot_index Integer, this dot's 1-based position in the summarise()
#   call -- used only for a readable temp column name if a temp column step
#   ends up needed
# @return `list(data = <tbl_gpu, with every window stage already pushed>,
#   col_name = <character scalar, a real column name in the returned
#   data's schema, safe to reference directly as the aggregation's own
#   argument>, bare = <TRUE when col_name is the window's own output column,
#   whose type does not depend on `fn_name`>)`
# @keywords internal
resolve_agg_window_arg <- function(working_data, plan, fn_name, dot_index) {
  # F42: an integer window sum() inside the aggregation's argument is INT32, so
  # arithmetic on it is checked like dplyr's (`x * sum(x)`, also under a
  # row-level window: `last(cumsum(x * sum(x)))`). Such a sum can't become a
  # double mid-plan (later stages and the temp column below are typed from the
  # INT32), and dplyr makes only the overflowing groups' sums doubles: the
  # others stay integers, and arithmetic on them still overflows to NA. So an
  # overflow asks summarise.tbl_gpu() to rerun the whole call on the CPU.
  agg_window_rerun_on_overflow(
    resolve_agg_window_plan(working_data, plan, fn_name, dot_index)
  )
}

# Internal: an integer window sum()'s overflow during `expr` reruns the summarise
# on the CPU (F42)
# @keywords internal
agg_window_rerun_on_overflow <- function(expr) {
  tryCatch(
    expr,
    cuplyr_error_sum_overflow = function(e) {
      rlang::abort("An integer window sum() overflowed inside summarise().",
                   class = "cuplyr_summarise_rerun")
    }
  )
}

# Internal: reject a window spec summarise() can't lower, before any stage is pushed
# @keywords internal
check_agg_window_specs <- function(all_specs) {
  unlowerable <- Filter(Negate(window_spec_lowerable), all_specs)
  if (length(unlowerable) > 0) {
    stop(
      "summarise() does not support ", unlowerable[[1]]$fn,
      "() inside an aggregation expression.",
      call. = FALSE
    )
  }
  invisible(TRUE)
}

# Internal: push a window plan's stages. `run_now` also executes them (silently:
# the caller has reported its own materialization), for an integer window sum().
# @keywords internal
push_agg_window_stages <- function(working_data, stages, run_now = FALSE) {
  for (stage in stages) {
    if (length(stage$pre) > 0) {
      working_data <- push_op(working_data, ast_mutate(input_node(working_data), stage$pre))
    }
    working_data <- push_op(
      working_data, ast_window(input_node(working_data), stage$specs, working_data$groups)
    )
  }
  if (run_now && has_pending_ops(working_data)) {
    working_data <- compute(working_data)
  }
  working_data
}

# Internal: run a planned window decomposition for resolve_agg_window_arg()
# @keywords internal
resolve_agg_window_plan <- function(working_data, plan, fn_name, dot_index) {
  all_specs <- unlist(lapply(plan$stages, `[[`, "specs"), recursive = FALSE)
  check_agg_window_specs(all_specs)
  working_data <- push_agg_window_stages(working_data, plan$stages)

  post_ir <- plan$post[["..agg_arg.."]]

  if (identical(post_ir$kind, "col")) {
    return(list(data = working_data, col_name = post_ir$name, bare = TRUE))
  }

  temp_col_name <- unique_temp_name(paste0(".temp_agg_win_", dot_index),
                                    current_schema(working_data)$names)
  keep_bool <- agg_keeps_bool(fn_name)
  bool_origin <- temp_is_bool_origin(post_ir, current_schema(working_data), keep_bool)
  working_data <- create_temp_column(working_data, temp_col_name, post_ir, keep_bool = keep_bool)
  list(data = working_data, col_name = temp_col_name, bare = FALSE, bool_origin = bool_origin)
}

# Internal: is this temp column built from a logical expression that is
# declared INT32 (the cast create_temp_column() documents)?
# @keywords internal
temp_is_bool_origin <- function(ir, schema, keep_bool) {
  !keep_bool && identical(ir_infer_type(ir, schema), "BOOL8")
}

# Internal: does this aggregation keep a BOOL8 argument BOOL8?
#
# any()/all() work on the logical values directly, and first()/last()/nth()
# return an element of their argument, so (like dplyr's `vec_slice2()`) the
# result has the argument's type. Everything else (sum, mean, min, max,
# n_distinct, ...) sees a logical as an integer, as R does.
# @keywords internal
agg_keeps_bool <- function(fn_name) {
  fn_name %in% c("any", "all", "first", "last", "nth")
}

# Internal: Create a temporary column from a parsed IR expression
#
# One IR-based implementation for every aggregation sub-expression shape
# (comparison, arithmetic, logical, math function, arbitrarily nested) --
# built via a single `ir_call`-equivalent step through `gpu_mutate_expr()`,
# the same evaluator entry point `mutate()` uses.
#
# @param .data A tbl_gpu object (already materialized -- no pending lazy
#   ops; called only for an eager table, see preprocess_agg_expressions())
# @param col_name Name for the new column
# @param ir A parsed (not yet bound) IR node, non-const (references at
#   least one column)
# @param keep_bool Logical scalar (Phase 6, task 6.2). `FALSE` (default)
#   matches the original sum()-oriented behavior: a BOOL8-inferred
#   sub-expression is declared INT32. `any()`/`all()` need the OPPOSITE --
#   their argument (e.g. `any(x > 3)`) must stay BOOL8, as must that of
#   `first()`/`last()`/`nth()`, which return the argument's type (see
#   `agg_keeps_bool()`). The any()/all() three-valued-logic implementation
#   (`gpu_summarise()`) dispatches on the aggregation's own MIN/MAX-of-BOOL8
#   semantics, not a sum-style integer promotion.
# @return Modified tbl_gpu with the new column appended
# @keywords internal
create_temp_column <- function(.data, col_name, ir, keep_bool = FALSE) {
  schema <- .subset2(.data, "schema")
  inferred_type <- ir_infer_type(ir, schema)

  # A boolean-producing expression (comparisons, &/|/!, is.na(), between(),
  # %in%, ...) is declared as INT32 here, matching R's own coercion of
  # logical values in arithmetic contexts (`sum(c(TRUE, TRUE))` is `2L`, an
  # integer, not logical) -- exactly what sum() (the overwhelmingly common
  # aggregation over a comparison, e.g. `sum(carb > 3)`) expects downstream
  # via make_aggregation()'s INT32->INT64 promotion rule. gpu_mutate_expr()
  # performs the actual GPU-side cast (BOOL8 -> INT32) since the declared
  # output type differs from the computed one (src/ops_expr.cpp). Skipped
  # for `agg_keeps_bool()` reducers (`keep_bool = TRUE`), which need the
  # argument to stay logical -- see this function's own `keep_bool` docs.
  new_type <- if (identical(inferred_type, "BOOL8") && !keep_bool) "INT32" else inferred_type

  bound_ir <- ir_bind(ir, schema)

  new_ptr <- warn_int_overflow(wrap_gpu_call(
    "summarise_mutate_expr",
    gpu_mutate_expr(.subset2(.data, "ptr"), list(bound_ir), col_name, new_type, schema$names)
  ))

  # Everything else on the schema (notably `factor_levels`, which a factor
  # grouping key still needs) is carried over.
  new_schema <- append_schema_cols(schema, col_name, new_type, ir_infer_tz(ir, schema))

  copy_frame_meta(new_tbl_gpu(
    ptr = new_ptr,
    schema = new_schema,
    lazy_ops = .subset2(.data, "lazy_ops"),
    groups = .subset2(.data, "groups"),
    group_drop = .subset2(.data, "group_drop") %||% TRUE,
    exec_mode = .subset2(.data, "exec_mode"),
    col_attrs = .subset2(.data, "col_attrs")
  ), .data)
}

# dplyr-facing aggregation function names (order matches the historical
# error message from parse_agg_expressions()) and their cudf-accepted
# equivalents (src/ops_groupby.cpp::get_groupby_agg(), plus the
# dedicated non-get_groupby_agg() handling gpu_summarise() gives
# quantile()/n_distinct()/first()/last()/nth()/any()/all() -- Phase 6,
# task 6.2).
agg_functions <- c("sum", "mean", "min", "max", "n", "sd", "var", "count",
                    "median", "quantile", "n_distinct", "first", "last", "nth",
                    "any", "all")
agg_fn_map <- c(
  sum = "sum", mean = "mean", min = "min", max = "max",
  n = "n", sd = "std", var = "variance", count = "n",
  median = "median", quantile = "quantile", n_distinct = "n_distinct",
  first = "first", last = "last", nth = "nth", any = "any", all = "all"
)

# Internal: Parse aggregation expressions into make_aggregation() structs
#
# The one parser used by both eager and lazy scheduling (D1): given a
# schema and quosures already simplified by preprocess_agg_expressions()
# (so every dot's argument is either a bare column name or the no-arg
# n()), validates function/column names -- raising the same three
# diagnosable errors the pre-unification eager parser did, verbatim -- and
# emits aggregation structs (via make_aggregation(), which also folds in
# former get_agg_result_type()'s result-type inference) carrying the
# *cudf*-accepted function name. This is the fix for lazy sd()/var(),
# which used to reach C++ as "sd"/"var" (gpu_summarise()/get_groupby_agg()
# in src/ops_groupby.cpp only accept "std"/"variance") and error out with
# "Unknown aggregation type"; the eager path already translated these
# names and continues to do so here.
#
# A leading `pkg::` qualifier (`dplyr::n()`, `stats::sd(mpg)`, ...) is
# stripped before shape-matching so namespaced aggregation calls resolve
# the same way as their bare equivalents.
#
# @param schema Current schema (list(names=, types=))
# @param dots Quosures from summarise(), already temp-column-preprocessed
# @param na_rm_flags Logical vector, same length/order as `dots` (Phase 6,
#   task 6.1; extended 6.2 for the new functions): each dot's
#   already-extracted `na.rm`/`na_rm` value (see `extract_na_rm()`),
#   `FALSE` when not supplied by the user, matching R's own default
# @param agg_extra Numeric vector, same length/order as `dots` (Phase 6,
#   task 6.2): each dot's already-extracted shape parameter (see
#   `extract_agg_shape_param()`) -- `quantile()`'s probability, `nth()`'s
#   position, `NA_real_` for every other function
# @return List of aggregation structs (see make_aggregation())
# @keywords internal
parse_aggregations <- function(schema, dots, na_rm_flags = rep(FALSE, length(dots)),
                               agg_extra = rep(NA_real_, length(dots))) {
  # Aggregations restricted to a numeric-ish input (median()/quantile(): a
  # STRING column has no well-defined median/quantile) vs. restricted to a
  # logical input (any()/all(): dplyr's own three-valued-logic contract is
  # defined over logical vectors; a numeric/string column here would be a
  # user mistake this catches early with a clear message rather than a raw
  # cudf type error later). n_distinct()/first()/last()/nth() accept any
  # type (matching dplyr, which places no type restriction on these).
  numeric_only_fns <- c("median", "quantile")
  logical_only_fns <- c("any", "all")

  aggregations <- vector("list", length(dots))

  for (i in seq_along(dots)) {
    expr <- dots[[i]]

    # F34: read the call off the expression, not its deparsed text (a
    # backticked name like `my x` has no usable text form). A one-argument
    # call whose argument isn't a name keeps the old "Column '<text>' not
    # found" diagnosis.
    decomposed <- decompose_agg_call(rlang::quo_get_expr(expr))

    # n() has no column argument
    if (!is.null(decomposed) && identical(decomposed$fn_name, "n") && is.null(decomposed$arg)) {
      aggregations[[i]] <- make_aggregation(names(dots)[i], NA_character_, "n")
      next
    }

    if (is.null(decomposed) || is.null(decomposed$arg)) {
      # Defensive, internal-only path (Phase 11, task L1): every real
      # summarise() call is screened by summarise_dots_parseable() before
      # reaching here, which already routes this exact shape to the CPU
      # fallback -- unreachable from any dplyr-facing call, kept only as a
      # safety net.
      stop("Invalid aggregation expression: ", rlang::quo_text(expr),
           "\nExpected format: function(column), e.g., mean(mpg)",
           call. = FALSE)
    }

    func_name <- decomposed$fn_name
    col_name <- if (is.symbol(decomposed$arg)) {
      as.character(decomposed$arg)
    } else {
      paste(deparse(decomposed$arg), collapse = "")
    }

    # Validate function
    if (!func_name %in% agg_functions) {
      # Defensive, internal-only path (Phase 11, task L1): same as above --
      # summarise_dots_parseable()'s `known_agg_fns` check already routes an
      # unknown reducer (e.g. cor()/weighted.mean()) to the CPU fallback
      # before this is ever reached.
      stop("Unsupported aggregation function: ", func_name,
           "\nSupported functions: ", paste(agg_functions, collapse = ", "),
           call. = FALSE)
    }

    # Validate column
    col_idx <- match(col_name, schema$names)
    if (is.na(col_idx)) {
      stop("Column '", col_name, "' not found.",
           "\nAvailable columns: ", paste(schema$names, collapse = ", "),
           call. = FALSE)
    }

    input_type <- schema$types[col_idx]

    # unname(): schema$types is a NAMED vector (named by column), and
    # identical() treats a "names" attribute as significant (identical(c(x =
    # "BOOL8"), "BOOL8") is FALSE even though the values are equal) -- same
    # landmine, same fix, as ir_check_type_operands()'s and na_if()'s
    # (R/ir.R) unname() calls.
    input_type_bare <- unname(input_type)

    if (func_name %in% numeric_only_fns && identical(input_type_bare, "STRING")) {
      stop(func_name, "() requires a numeric column; '", col_name,
           "' is STRING.", call. = FALSE)
    }
    if (func_name %in% logical_only_fns && !identical(input_type_bare, "BOOL8")) {
      stop(func_name, "() requires a logical column; '", col_name,
           "' is ", input_type_bare, ".", call. = FALSE)
    }

    cudf_fn <- unname(agg_fn_map[func_name])

    aggregations[[i]] <- make_aggregation(names(dots)[i], col_name, cudf_fn, input_type,
                                          na_rm = isTRUE(na_rm_flags[i]),
                                          extra = agg_extra[i])
  }

  aggregations
}

# Internal: TRUE iff some dot of a summarise() mentions cur_group_id().
# @keywords internal
summarise_has_cur_group_id <- function(dots) {
  dots_mention(dots, "cur_group_id") && any(vapply(
    dots, function(q) expr_contains_zero_arg_call(rlang::quo_get_expr(q), "cur_group_id"),
    logical(1)
  ))
}

# Internal: split the dots of a summarise() with cur_group_id() into the dots
# that are exactly `cur_group_id()` and the rest. When the call is not of that
# shape the whole call goes to dplyr: an id mentioned inside a longer
# expression returns `NULL` (dots_need_fallback() says why), every other
# decline returns a `summarise_group_id_decline` (an unnamed or clashing id
# dot, a later dot reading an id name, an unnamed dot beside the id, or an
# ungrouped call with nothing else to summarise) carrying the reason and the
# index of the dot it is about.
# @return `NULL`, a `summarise_group_id_decline` (`list(reason, dot)`), or
#   `list(is_id = , rest = <dots>, keys = )`
# @keywords internal
summarise_group_id_split <- function(.data, dots, by_cols, by_given) {
  nms <- names(dots) %||% rep("", length(dots))
  decline <- function(dot, reason) {
    structure(list(reason = reason, dot = dot), class = "summarise_group_id_decline")
  }
  is_id <- vapply(dots, function(q) {
    e <- rlang::quo_get_expr(q)
    is.call(e) && length(e) == 1L && identical(call_head_name(e), "cur_group_id")
  }, logical(1))
  # cur_group_id() anywhere else in a dot
  mentions <- vapply(dots, function(q) {
    expr_contains_zero_arg_call(rlang::quo_get_expr(q), "cur_group_id")
  }, logical(1))
  if (any(mentions & !is_id)) return(NULL)
  id_names <- nms[is_id]
  if (any(!nzchar(id_names))) {
    return(decline(which(is_id & !nzchar(nms))[[1L]],
      "an unnamed `cur_group_id()` is named by dplyr; summarise()'s `cur_group_id()` path cannot name it."))
  }
  dup <- unique(nms[nzchar(nms)][duplicated(nms[nzchar(nms)])])
  if (length(dup) > 0L) {
    return(decline(which(nms == dup[[1L]])[[2L]],
      sprintf("the name `%s` is used more than once, and dplyr's repeated-name rules are applied on the CPU.", dup[[1L]])))
  }
  # An unnamed other dot (`mean(x)`, `across()`) takes its name from dplyr's
  # naming rules, which the final select() by name can't reproduce
  unnamed <- which(!is_id & !nzchar(nms))
  if (length(unnamed) > 0L) {
    return(decline(unnamed[[1L]],
      "an unnamed dot beside `cur_group_id()` is named by dplyr; summarise()'s `cur_group_id()` path cannot name it."))
  }
  keys <- if (by_given) by_cols else .subset2(.data, "groups")
  in_cols <- current_schema(.data)$names
  clash <- which(is_id & nms %in% c(keys, in_cols))
  if (length(clash) > 0L) {
    nm <- nms[[clash[[1L]]]]
    return(decline(clash[[1L]], if (nm %in% keys) {
      sprintf("`%s` is a grouping column, and summarise()'s `cur_group_id()` path cannot take a name a group key has (dplyr replaces the key).", nm)
    } else {
      sprintf("`%s` is already a column of the data, and summarise()'s `cur_group_id()` path cannot take a name the data already has.", nm)
    }))
  }
  # A dot reading an id name sees the id when it comes after the id dot, and
  # the environment's value of that name when it comes before
  rest_idx <- which(!is_id)
  for (i in rest_idx) {
    hit <- intersect(all.vars(rlang::quo_get_expr(dots[[i]])), id_names)
    if (length(hit) > 0L) {
      return(decline(i, if (i > which(is_id & nms == hit[[1L]])[[1L]]) {
        sprintf("a later dot reads `%s`, the `cur_group_id()` result, which needs sequential evaluation on the CPU.", hit[[1L]])
      } else {
        sprintf("`%s` is read by this dot and also set by `cur_group_id()`; the GPU path does not order the two, so dplyr evaluates the call.", hit[[1L]])
      }))
    }
  }
  rest <- dots[!is_id]
  if (length(rest) == 0L && length(keys) == 0L) {
    return(decline(which(is_id)[[1L]],
      "an ungrouped `cur_group_id()` with nothing else to summarise is evaluated by dplyr."))
  }
  list(is_id = is_id, rest = rest, keys = keys)
}

# Internal: run a summarise() whose id dots are `cur_group_id()` on the
# remaining dots, then append the row number under each id name. When the
# reduced call would reach the CPU (a "cuplyr_cpu_fallback" signal from
# gpu_fallback()), a `summarise_group_id_cpu` object whose `reason` attribute
# carries that notice's reason and expr: the caller sends the whole original
# call there instead (a fallback result may have several rows per group).
# NULL when the result is not a GPU table.
# @keywords internal
summarise_with_group_id <- function(.data, dots, split, .groups, by_quo, by_cols, by_given,
                                    caller_env) {
  # (F88: when the reduced call would reach the CPU, its notice names the dot
  # and the reason; the caller's whole-call fallback reports them)
  cpu <- NULL
  res <- tryCatch(
    summarise_impl(.data, split$rest, .groups, by_quo, by_cols, by_given, caller_env),
    cuplyr_cpu_fallback = function(cnd) {
      cpu <<- cnd
      NULL
    }
  )
  if (!is.null(cpu)) {
    return(structure(list(), class = "summarise_group_id_cpu",
                     reason = structure(cpu$reason, expr = cpu$expr)))
  }
  if (is.null(res) || !is_tbl_gpu(res)) return(NULL)

  nms <- names(dots)
  id_names <- nms[split$is_id]
  out_groups <- res$groups
  out_drop <- res$group_drop
  # Number the rows ungrouped: row_number() over the whole result
  flat <- set_tbl_gpu_field(res, "groups", character())
  flat <- set_tbl_gpu_field(flat, "fixed_keys", NULL)
  id_exprs <- stats::setNames(
    rep(list(quote(dplyr::row_number())), length(id_names)), id_names
  )
  flat <- rlang::inject(dplyr::mutate(flat, !!!id_exprs))
  flat <- dplyr::select(flat, dplyr::all_of(c(split$keys, nms)))
  flat <- set_tbl_gpu_field(flat, "groups", out_groups)
  set_tbl_gpu_field(flat, "group_drop", out_drop)
}

# The number of groups whose double sum() or mean() has been added again on the
# host since the session started, as a double: the replay of a group of finite
# values whose plain GPU sum came out +-Inf or NaN (zero_sign.hpp). A group that
# holds an Inf or NaN is settled on the device and is not counted. Tests read it.
# @keywords internal
sum_replay_groups <- function() {
  gpu_sum_replay_groups()
}
