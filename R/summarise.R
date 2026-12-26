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
#'   variable, `summarise()` tells you how the result is grouped, in words
#'   close to dplyr's. `options(dplyr.summarise.inform = FALSE)` silences it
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
  # (captured here, as dplyr's method does: it decides the regroup message,
  # summarise_should_inform(). `.by` with `.groups` is refused by the generic.)
  caller_env <- rlang::caller_env()
  # A malformed `.groups` is refused here, eager or lazy, before any step runs
  if (!is.null(.groups)) check_summarise_groups_arg(.data, .groups)
  check_unique_input_names(.data)
  # (the reasons this call's dots record for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)

  # A rowwise table summarises once per row (R/rowwise.R).
  if (is_rowwise_gpu(.data)) {
    return(summarise_rowwise(.data, rlang::quos(..., .ignore_empty = "all"), .groups, rlang::enquo(.by), caller_env))
  }

  # (an argument that wasn't given is the NULL quosure, which skips an enquo(); a
  # `.by` forwarded from a caller's missing one is not NULL here and takes it)
  by_quo <- if (missing(.by) && is.null(substitute(.by))) null_quo else rlang::enquo(.by)

  # First, as in dplyr: `.by` on a grouped table is an error even with no dots.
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
  # `.groups = "rowwise"`: summarise keeping every group, then mark the result
  # rowwise by those groups.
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

# The plan-break notice of a summarise step that computes the pending lazy ops
# early (a window argument holding an integer sum(), an integer min()/max() or
# sum()). None inside the wide step of a native reframe(), which computes the
# wide table right away anyway. Call it BEFORE the plan is computed: it counts
# the pending steps of `data`.
notify_materialization <- function(verb, reason, expr = NA_character_, data) {
  if (!isTRUE(reframe_state$wide)) {
    cuplyr_plan_break_notify(verb, reason, expr, data)
  }
  invisible(NULL)
}

# The body of summarise.tbl_gpu() on captured dots, so the cur_group_id() path
# can run it again on a reduced set of dots.
summarise_impl <- function(.data, dots, .groups, by_quo, by_cols, by_given, caller_env,
                           minmax_source = NULL) {
  # Zero dots is a valid call (dplyr returns the group keys).
  if (length(dots) == 0) {
    return(summarise_zero_dots(.data, by_cols, by_given, .groups, caller_env))
  }

  # The whole call in dplyr, on the dots as the user wrote them: the
  # across()-expanded, auto-named ones would lose dplyr's unnamed data-frame
  # splice and evaluate across() lambdas in sequence. `tbl` is the table to run
  # on: the empty-group path hands over the pending ops it has computed. The
  # default reason is a rerun's (a post step that failed on the real result left
  # its own).
  user_dots <- dots
  post <- NULL
  cpu <- function(reason = .subset2(.subset2(post, "why"), "reason") %||%
                    "an integer sum() inside an aggregation overflowed in some group; dplyr widens only those.",
                  tbl = .data) {
    gpu_fallback("summarise", tbl, function(tbl) {
      # (the bare name: dplyr's warnings name the call as written)
      summarise(.data = tbl, !!!user_dots, .groups = .groups, .by = !!by_quo)
    }, reason = reason)
  }

  # A zero-column table has rows but no cudf column to count them with. The CPU
  # sees the real row count (collect() honours `$nrow`).
  in_schema <- current_schema(.data)
  if (length(in_schema$names) == 0L) {
    return(cpu("the table has no columns but has rows, so even n() has nothing to count on the GPU."))
  }

  # A call whose head resolves to a function of the user's rather than the native
  # op (a local `mean()`) is dplyr's to run, whole, before anything is rewritten
  # or parsed. (Not for the wide step of a native reframe(), whose rewritten dots
  # are not the user's: reframe.tbl_gpu() screened those.)
  wide <- isTRUE(reframe_state$wide)
  shadowed <- if (!wide) shadow_screen_text(dots)
  if (!is.null(shadowed)) {
    return(cpu(shadowed))
  }

  # `fn(<column>)` dots only: each reads a column of the table and has a symbol
  # head, so the next three screens have nothing to find.
  lean <- summarise_dots_all_simple(dots, in_schema)

  # A dot that reads a column the table lacks is dplyr's error, before any CPU route.
  if (!lean && !wide) {
    summarise_missing_column_check(dots, in_schema)
  }

  # dplyr evaluates every dot once per group, the native path folds a column-free
  # call once: the same only for a deterministic call without side effects. Any
  # other (a user function, runif(), ...) sends the whole call to dplyr before
  # anything is parsed, so no later CPU exit evaluates it a second time.
  impure <- if (!lean) {
    impure_const_call_text(dots, in_schema, grouped = by_given || length(.subset2(.data, "groups")) > 0L)
  }
  if (!is.null(impure)) {
    return(cpu(impure))
  }
  fallback_mark_screened()

  # across()/if_any()/if_all()/pick()/cur_*() (R/across.R). The dots are not named
  # yet: expand_across_dots() would take the text auto_name_dots() gives an
  # unnamed `across(...)` for a name of the user's.
  if (!lean) {
    dots <- colwise_rewrite_dots(dots, in_schema)
  }
  # (plain dots mention none of the names these screens look for)
  plain <- dots_are_plain(dots)
  if (!plain) {
    dots <- rewrite_context_dots(dots, character(), name_unnamed = TRUE)
    # A dot that is exactly cur_group_id() is the output row number: the rows of
    # a summarise result are in group_data() order. Anything more involved with
    # cur_group_id() (or a reduced call that would reach the CPU) stays on dplyr.
    if (summarise_has_cur_group_id(dots)) {
      reduced <- summarise_group_id_split(.data, dots, by_cols, by_given)
      if (inherits(reduced, "summarise_group_id_decline")) {
        return(cpu(structure(reduced$reason, expr = notice_expr_text(user_dots[[reduced$dot]]))))
      }
      if (!is.null(reduced)) {
        res <- summarise_with_group_id(
          .data, dots, reduced, .groups, by_quo, by_cols, by_given, caller_env
        )
        if (inherits(res, "summarise_group_id_cpu")) {
          # (the reduced call's own dot and reason, not the id dot's)
          return(cpu(attr(res, "reason")))
        }
        if (!is.null(res)) return(res)
      }
    }
    if (dots_need_fallback(dots, treat_cur_group_id_as_deferred = TRUE)) {
      return(cpu(fallback_failed_reason(user_dots, across_fallback_default)))
    }
  }

  summarise_groups <- if (by_given) by_cols else .subset2(.data, "groups")
  expanded <- if (plain) expand_plain_dots(dots) else expand_across_dots(dots, in_schema, summarise_groups, "summarise")
  if (isTRUE(attr(expanded, "needs_fallback"))) {
    return(cpu(fallback_failed_reason(user_dots, across_fallback_default)))
  }
  # Named silently here: the "will use expression as column name" warning is only
  # true on the GPU path (dplyr gives none), so it comes after the CPU exits.
  dots <- name_dots_silently(expanded)

  # `fn(<column>)` dots: summarise_core() reuses the aggregations built here.
  simple_plan <- summarise_simple_plan(dots, in_schema)
  # quantile() names its result, and R decides what arithmetic around it keeps: a
  # bare quantile() dot keeps its name natively, anything else goes to dplyr.
  quantile_reason <- if (is.null(simple_plan) && !wide && dots_mention(dots, "quantile")) {
    summarise_quantile_names_reason(dots)
  }
  if (!is.null(quantile_reason)) {
    return(cpu(quantile_reason))
  }
  # A dot with arithmetic around reducers (`mean(x) + 1`, `sum(x) / n()`, a later
  # dot reading an earlier result) splits into the reducer calls, aggregated as
  # temp aggregates, and a mutate on the result (R/summarise-post.R). The split
  # only reads the syntax; what it can't classify leaves the call as it was.
  if (is.null(simple_plan) && !wide) {
    post <- summarise_post_split(dots, expanded, in_schema, summarise_groups)
    if (!is.null(post)) {
      dots <- post$agg_dots
      simple_plan <- summarise_simple_plan(dots, in_schema)
    }
  }
  simple_aggs <- .subset2(simple_plan, "aggregations")
  # How often dplyr evaluates a reducer that reads no column (`sum(1L)`, `max(th)`),
  # and what it warns, is observable: dplyr's, and never evaluated here.
  if (is.null(simple_aggs) && summarise_has_constant_agg(dots, in_schema)) {
    return(cpu("a reducer whose arguments read no column is evaluated once per group by dplyr, and that is observable."))
  }

  # A later dot sees the NEW value of a name an earlier one assigned
  # (`summarise(x = max(x), m = mean(x))`); the GPU path computes every aggregate
  # from the input columns at once.
  if (summarise_dots_are_sequential(dots)) {
    return(cpu("a later expression reads or redefines the name an earlier one assigns; dplyr evaluates them in sequence."))
  }

  # What the pre-pass parses is kept in `ir_cache` for every later stage, so each
  # aggregate argument is parsed, and evaluated, once.
  ir_cache <- new.env(parent = emptyenv())
  # Which of the user's dots a min()/max() warning belongs to (minmax_dot_info());
  # reframe() gives the source of its wide dots, a split call the split's own
  # provenance. The frame is the method's, for the verb's call head.
  verb_frame <- sys.parent()
  ir_cache$.minmax_src <- list(minmax_source, user_dots, if (is.null(post)) expanded else dots, verb_frame)
  # A dot of a shape the GPU can't take (an unknown reducer, `sum(paste0(x))`) is
  # dplyr's, decided from the schema alone before any GPU work.
  parseable <- if (is.null(simple_plan)) {
    summarise_dots_parseable(dots, in_schema, ir_cache)
  } else {
    simple_plan$parseable
  }
  if (!parseable) {
    # (the judge claimed the expanded dot: the notice names the user's)
    fallback_failed_remap(attr(if (is.null(post)) expanded else dots, "provenance")$origin)
    return(cpu(fallback_failed_reason(user_dots, "an aggregation has a form the GPU engine does not support.")))
  }

  # The arithmetic around the reducers is judged before any GPU work too.
  if (!is.null(post)) {
    post <- summarise_post_screen(post, in_schema, ir_cache, simple_aggs)
    if (is.null(post)) {
      return(cpu(fallback_failed_reason(user_dots, "an aggregation has a form the GPU engine does not support.")))
    }
  }

  # (only for its unnamed-expression warning, which a split call doesn't give)
  if (is.null(post)) auto_name_dots(expanded, "summarise")

  # An integer window sum() in an aggregation's argument that overflows in some
  # group reruns the whole call on the CPU: the window stages run at summarise()
  # and raise it as the condition `cuplyr_summarise_rerun`. The GPU attempt's
  # warnings are dropped then: dplyr raises its own.
  if (by_given) {
    # (always ungrouped; dplyr's generic has refused `.groups` with `.by`)
    return(retry_on_sum_overflow(function() {
      res <- summarise_by_desugar(.data, dots, by_cols, ir_cache, simple_aggs)
      if (is.null(post)) res else summarise_post_apply(res, post)
    }, cpu, class = "cuplyr_summarise_rerun"))
  }

  retained_groups <- resolve_summarise_groups(.subset2(.data, "groups"), .groups, caller_env)

  # A `.drop = FALSE` grouping with a factor key also emits the empty groups.
  if (summarise_wants_empty_groups(.data)) {
    # An aggregate named like a key replaces it; rare enough for the CPU.
    if (any(names(dots) %in% .subset2(.data, "groups"))) {
      return(cpu("an output column has the name of a group column; dplyr resolves the clash."))
    }
    return(retry_on_sum_overflow(function() {
      summarise_with_empty_groups(.data, dots, retained_groups, cpu, ir_cache, post)
    }, cpu, class = "cuplyr_summarise_rerun"))
  }

  retry_on_sum_overflow(function() {
    res <- summarise_core(.data, dots, retained_groups, simple_aggs = simple_aggs, ir_cache = ir_cache)
    if (is.null(post)) res else summarise_post_apply(res, post)
  }, cpu, class = "cuplyr_summarise_rerun")
}

# TRUE iff some dot is a reducer call (`sum(1L)`, `max(th)`) with no column
# reference; nothing is evaluated here. A reducer over a context call
# (`max(row_number())`, `sum(n())`) is not constant and keeps its native route.
summarise_has_constant_agg <- function(dots, schema) {
  for (i in seq_along(dots)) {
    expr <- rlang::quo_get_expr(dots[[i]])
    head <- call_head_name(expr)
    if (!is.null(head) && head %in% names(summarise_na_flag) && length(expr) >= 2L &&
        !expr_has_column_ref(expr, schema) && !expr_has_mask_only_call(expr)) {
      return(TRUE)
    }
  }
  FALSE
}

# TRUE iff summarise() of `.data` has to add rows for empty groups: the table has
# fixed group keys (a `.drop = FALSE` table after a filter, semi_join(), slice(),
# ..., or a `.preserve = TRUE` slice), or `group_by(.drop = FALSE)` with some
# factor key. Metadata checks only.
summarise_wants_empty_groups <- function(.data) {
  length(.subset2(.data, "groups")) > 0L &&
    (!is.null(fixed_keys_of(.data)) ||
       (isFALSE(.subset2(.data, "group_drop")) &&
          any(.subset2(.data, "groups") %in% names(current_schema(.data)$factor_levels))))
}

# Grouped summarise() whose groups include empty ones. The observed groups are
# summarised as usual; every other group of group_data() (the fixed keys, or the
# unused factor-level combinations) takes the values of the same aggregations over
# an empty slice (an ungrouped 0-row summarise: n() 0, sum() 0, mean() NaN, min()
# Inf, ...). The table is assembled on the GPU (one gather over [observed;
# empty-slice row] plus the uploaded key columns), so aggregate values never pass
# through R. Needs the data's row layout, so a lazy input's pending ops are
# computed first.
#
# A timestamp min()/max() of an empty group is NA here, where dplyr has Inf/-Inf
# (no GPU timestamp holds those); the other timestamp aggregates have a null
# identity value too. A STRING min()/max() of an empty group is NA with dplyr's
# warning, which the identity row doesn't reproduce: the call goes to `fallback`
# (on the already computed table), decided before the observed summarise runs
# whenever the aggregates are known from the schema.
# @param fallback summarise_impl()'s `cpu(reason, tbl)`
# @param post NULL, or the split of a call with arithmetic around its reducers
#   (summarise_post_split()): applied once to the table of every group, so the
#   empty groups' aggregate values feed the arithmetic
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
    finish_cpu(fallback(reason, base))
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
  # (the min()/max() hits of the observed groups and of the empty ones are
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
  # value and of every empty group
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

# The folded min()/max() warning of summarise_with_empty_groups(). `observed` and
# `empty` are the hit reports lower_summarise_hits() collected for the observed
# groups and for the one empty slice every empty group takes its values from (one
# entry per gpu_summarise() call); `idx` is the row of each group_data() group in
# the observed result, NA for an empty group (NULL: the observed rows are the
# groups). A hit of the observed groups is at its group_data() position; an
# aggregation that hits on the empty slice hits in every empty group. A zero-row
# input has no group line (dplyr's mask is ungrouped there).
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

# TRUE iff a parsed aggregation's value over an empty group is one the identity
# row can't give: a STRING min()/max() (NA with dplyr's "no non-missing arguments,
# returning NA" warning).
summarise_agg_empty_on_cpu <- function(agg) {
  agg$fn %in% c("min", "max") && identical(unname(agg$input_type %||% ""), "STRING")
}

# summarise_agg_empty_on_cpu() decided from the dots and the schema alone, before
# anything runs: TRUE if some aggregate is one, NA if some argument's type can't be
# told without lowering, else FALSE. The dots have passed summarise_dots_parseable().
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

# summarise() with no dots, as dplyr does it:
#   - ungrouped: a 1 x 0 table, uploaded fresh (a lazy join result has no pointer
#     to read); `$nrow` carries the 1.
#   - grouped: one row per group holding only the grouping columns, in group_by()'s
#     order, a `.drop = FALSE` grouping's empty groups included.
#   - `.by=`: the distinct `.by` combinations in first-appearance order, ungrouped.
summarise_zero_dots <- function(.data, by_cols, by_given, groups_arg, caller_env) {
  if (by_given && length(by_cols) > 0) {
    return(strip_frame_attrs(dplyr::distinct(.data, !!!rlang::syms(by_cols))))
  }

  retained_groups <- resolve_summarise_groups(.subset2(.data, "groups"), groups_arg, caller_env)

  if (length(.subset2(.data, "groups")) == 0) {
    # Pending ops still run first, as in dplyr, so their errors
    # (`unmatched = "error"`, ...) surface.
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

  # gpu_summarise() sorts the keys itself.
  push_op(.data, ast_summarise(input_node(.data), list(), .subset2(.data, "groups"), retained_groups))
}

# Zero-dots summarise() with empty groups: the keys of every group_data() group,
# uploaded as the result: the fixed keys as they are, else the factor expansion.
# The latter needs the data's row layout, so a lazy input's pending ops are
# computed first.
summarise_group_keys <- function(.data, retained_groups) {
  was_lazy <- identical(.subset2(.data, "exec_mode"), "lazy")
  base <- compute(.data)
  base$exec_mode <- "eager"
  # The fixed keys, else the observed ones (the plain GPU summarise's, k rows) with
  # the factor levels of a `.drop = FALSE` grouping added.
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
  # the keys' constant attributes as dplyr's group data has them: no row-aligned
  # names (a key with them took the CPU route), and none of a rebuilt key's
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

# TRUE iff the dots must be evaluated one after another: a name is assigned twice,
# or a dot mentions a name an EARLIER dot assigned (dplyr's later dot then sees the
# new value, for a grouping column as well as any other). Names are collected with
# `all.vars()` (deliberately generous: it also reports `.data$x`'s `x`) plus the
# string in `.data[["x"]]`, which `all.vars()` does not see. A false positive only
# costs the CPU fallback.
# @param dots Named quosures
summarise_dots_are_sequential <- function(dots) {
  nms <- names(dots)
  if (anyDuplicated(nms) > 0) {
    return(TRUE)
  }
  # the names assigned so far in an environment, so a call of many dots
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

# Every name read through `.data$name` / `.data[["name"]]` anywhere in `expr` (NA
# for a subscript that can't be resolved).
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

# dplyr's check of `.groups` (summarise.grouped_df() / summarise.rowwise_df()): the
# same message, raised as `summarise()`. An ungrouped table checks nothing.
check_summarise_groups_arg <- function(.data, .groups, call = rlang::caller_env()) {
  rowwise <- is_rowwise_gpu(.data)
  if (!rowwise && length(.subset2(.data, "groups")) == 0L) {
    return(invisible())
  }
  ok <- if (rowwise) c("drop", "keep", "rowwise") else c("drop_last", "drop", "keep", "rowwise")
  # (identical(), as dplyr's own tests: a named or classed string is refused)
  if (any(vapply(ok, identical, logical(1), .groups))) {
    return(invisible())
  }
  rlang::abort(
    c(paste0("`.groups` can't be ", rlang::as_label(.groups)),
      i = if (rowwise) {
        'Possible values are NULL (default), "drop", "keep", and "rowwise"'
      } else {
        'Possible values are NULL (default), "drop_last", "drop", "keep", and "rowwise"'
      }),
    call = call
  )
}

# The group columns `.groups =` retains, with dplyr's "has regrouped the output"
# message when it is not given and there is more than one group column.
#
# As in dplyr, `.groups` is not validated for an ungrouped table: any value, a
# typo included, is a no-op there and an error on a grouped one. `"rowwise"` never
# gets here (summarise.tbl_gpu() passes "keep").
# @param caller_env The environment that called `summarise()`
resolve_summarise_groups <- function(orig_groups, groups_arg, caller_env) {
  n <- length(orig_groups)
  if (n == 0) {
    return(character())
  }

  if (!is.null(groups_arg) && !identical(groups_arg, character(0)) &&
      !groups_arg %in% c("drop_last", "drop", "keep")) {
    stop(
      "`.groups` can't be \"", groups_arg, "\"\n",
      "Possible values are NULL (default), \"drop_last\", \"drop\", ",
      "\"keep\", and \"rowwise\"",
      call. = FALSE
    )
  }
  if (identical(groups_arg, "keep")) {
    return(orig_groups)
  }
  if (identical(groups_arg, "drop")) {
    return(character())
  }

  retained <- orig_groups[-n]
  if (is.null(groups_arg) && n > 1 && summarise_should_inform(caller_env)) {
    inform_regrouped_output(orig_groups, retained)
  }
  retained
}

# dplyr's (unexported) `summarise_verbose()` rule for the message: an explicit
# `options(dplyr.summarise.inform = TRUE/FALSE)` wins, otherwise only a caller
# whose top environment is the global one sees it (not a function of a package, a
# test, or a verb that calls summarise()).
summarise_should_inform <- function(caller_env) {
  inform <- getOption("dplyr.summarise.inform")
  if (isTRUE(inform) || isFALSE(inform)) {
    return(inform)
  }
  identical(topenv(caller_env), globalenv())
}

# A paraphrase of dplyr's "has regrouped the output" message.
inform_regrouped_output <- function(old_groups, new_groups) {
  message(
    "`summarise()` has regrouped the output by dropping the last grouping ",
    "variable.\n",
    "Summaries were computed grouped by ", paste(old_groups, collapse = ", "), ".\n",
    "Output is grouped by ", paste(new_groups, collapse = ", "), ".\n",
    "Use `summarise(.groups = \"drop_last\")` to silence this message, or ",
    "`.groups = \"keep\"`/`\"drop\"` to retain/drop every grouping level."
  )
}

# TRUE iff every dot is a shape the GPU path takes, from the quosures and the
# schema alone, so it is safe before any GPU work. It makes the decisions of
# preprocess_agg_expressions() in the same order, without that function's side
# effects (temp columns, computing a lazy table).
#
# FALSE is a CPU fallback: a dot that is no `fn(<one argument>)` or whose argument
# doesn't parse, a function that is no reducer (cor(), weighted.mean()), a type the
# GPU doesn't aggregate, an NA flag or shape argument the native path can't take
# exactly. A user mistake (a missing column inside the argument) is not caught: it
# raises its own error here or later.
#
# @param dots The expanded, named dots summarise_core() is to get
summarise_dots_parseable <- function(dots, schema, ir_cache = NULL) {
  # (claims the dot that is not, with the reason this judge found, or the cause
  # its argument's parse recorded)
  no <- function(i, reason = fallback_cause_take()) {
    fallback_dot_failed(i, reason)
    FALSE
  }
  # "`fn()` <what>" for the reducer of dot `i`
  fn_says <- function(fn, what) sprintf("`%s()` %s", fn, what)

  for (i in seq_along(dots)) {
    fallback_dot_begin()
    # A `fn(<column>)` dot is decided by the column's type alone.
    simple <- summarise_simple_dot(dots[[i]], schema)
    if (!is.null(simple)) {
      if (summarise_simple_cpu(simple, schema)) {
        return(no(i, summarise_simple_cpu_reason(simple, schema)))
      }
      next
    }
    # A flag or shape argument the native path can't take is not a user mistake
    # until dplyr says so: the CPU gives its value or its own error.
    parts <- tryCatch(agg_dot_parts(ir_cache, i, dots[[i]], schema), error = function(e) NULL)
    if (is.null(parts)) {
      head <- call_head_name(rlang::quo_get_expr(dots[[i]]))
      return(no(i, if (!is.null(head)) {
        fn_says(head, "is not on the GPU with this `na.rm`, shape or position argument.")
      }))
    }
    quo <- parts$quo
    if (summarise_is_bare_n(quo)) {
      next
    }

    expr <- rlang::quo_get_expr(quo)
    decomposed <- decompose_agg_call(expr)
    if (is.null(decomposed) || is.null(decomposed$arg)) {
      # not a `fn(single_arg)` shape (and not bare n())
      head <- call_head_name(expr)
      return(no(i, if (is.null(head)) {
        NULL
      } else if (!head %in% agg_functions) {
        summarise_shape_reason(expr, head)
      } else {
        fn_says(head, "is not on the GPU with these arguments.")
      }))
    }
    fn <- decomposed$fn_name
    if (!fn %in% agg_functions) {
      # an unknown reducer, or a function around one (`sqrt(mean(x))`)
      return(no(i, summarise_shape_reason(expr, fn)))
    }
    # n() takes no argument (`n(na.rm = TRUE)` is dplyr's "unused argument"),
    # and the one argument left must be the data: unnamed or `x =`, not a
    # misspelled control (`sum(na_rm = TRUE)`). n_distinct(...) takes its
    # data in `...` and rejects any name there (dplyr's check_dots_unnamed()),
    # where the base reducers' `...` ignore one.
    arg_name <- if (is.null(names(expr))) "" else names(expr)[[2]]
    if (identical(fn, "n") || !arg_name %in% c("", "x") ||
        (identical(fn, "n_distinct") && nzchar(arg_name))) {
      return(no(i, fn_says(fn, "is not on the GPU with this argument.")))
    }

    arg_expr <- decomposed$arg
    # cudf has no sd/var/sum/quantile over a timestamp, and dplyr gives an error
    # for sum/quantile/any/all: these alone take one (the set of ir_ts_native_ops;
    # mean/median compute on the integer rep and convert back, ts_agg.hpp).
    ts_cpu <- !fn %in% c("min", "max", "first", "last", "nth", "n_distinct", "mean", "median")
    if (is.symbol(arg_expr) && as.character(arg_expr) %in% schema$names) {
      # first()/max()/sum()/... of a bare factor need dplyr's factor semantics
      if (identical(ir_factor_rule(ir_col(as.character(arg_expr)), schema), "bare") &&
          !identical(fn, "n_distinct")) {
        return(no(i, fn_says(fn, "of a factor column is not on the GPU.")))
      }
      type <- unname(schema$types[[match(as.character(arg_expr), schema$names)]])
      if ((ts_cpu && type %in% cuplyr_timestamp_types) || !ir_type_gate(fn, type)) {
        return(no(i, fn_says(fn, sprintf("of a %s column is not on the GPU.", type))))
      }
      next
    }

    # (may throw a genuine error, which propagates; a vector constant inside the
    # argument (`x * dnorm(c(0, 1))`) is dplyr's elementwise job, as in mutate())
    ir <- tryCatch(
      ir_parse_quo(rlang::new_quosure(arg_expr, rlang::quo_get_env(quo)), schema),
      cuplyr_vector_literal = function(e) {
        fallback_cause("a vector constant inside a larger expression is recycled by dplyr.")
        NULL
      }
    )
    if (!is.null(ir_cache)) {
      ir_cache[[as.character(i)]] <- list(arg = arg_expr, ir = ir)
    }

    status <- ir_factor_rule(ir, schema)
    if (status == "cpu" || (status == "bare" && !identical(fn, "n_distinct"))) {
      return(no(i, "a factor in this aggregation's argument needs its labels, which dplyr combines (the GPU holds codes)."))
    }
    if (is.null(ir)) {
      return(no(i))
    }
    if (ts_cpu && ir_type_is_timestamp(ir, schema)) {
      return(no(i, fn_says(fn, "of a timestamp expression is not on the GPU.")))
    }
    arg_type <- tryCatch(ir_infer_type(ir, schema), error = function(e) NA_character_)
    if (!is.na(arg_type) && !ir_type_gate(fn, arg_type)) {
      return(no(i, fn_says(fn, sprintf("of a %s value is not on the GPU.", arg_type))))
    }
    # dplyr evaluates the argument once per group. A length-1 argument that
    # contains a reducer (`sum(mean(n))`, `sum(n())`) is a reduction of a scalar,
    # which the broadcast-then-reduce window path would get wrong.
    if (ir_agg_arg_is_scalar_reduction(ir)) {
      return(no(i, "a reducer of a one-value argument (`sum(mean(x))`, `sum(n())`) is evaluated per group by dplyr."))
    }
    # A min()/max() with na.rm = TRUE warns for a group with no value left, naming
    # this dot; the window plan doesn't carry that warning.
    if (ir_has_narm_minmax(ir)) {
      return(no(i, fn_says(fn, "of an expression with a min()/max() with na.rm = TRUE is evaluated per group by dplyr, which warns for a group with no value left.")))
    }
  }

  TRUE
}

# The reason summarise_simple_cpu() gives for a `fn(<column>)` dot.
summarise_simple_cpu_reason <- function(simple, schema) {
  type <- unname(schema$types[[simple$idx]])
  sprintf("`%s()` of a %s column is not on the GPU.", simple$fn,
          if (identical(type, "DICTIONARY32")) "factor" else type)
}

# Is the dot exactly `n()` (also `pkg::n()`)? The text test `^n\\(\\)$` on the dot
# without its namespace, answered from the expression when it can be; only a head
# that is itself a call or a quosure inside the dot takes the text test.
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

# Per-group length analysis of an aggregate's argument. dplyr evaluates
# `sum(<arg>)` once per group, so `<arg>` is either a length-n vector (n = the
# group's rows) or a length-1 value. A column is length n, a literal length 1; a
# reducing call (mean(), n(), sum(), ...) returns length 1; a row-level window call
# (cumsum(), lag(), rank family, rolling) takes its first argument's length (a bare
# `row_number()` is n); anything element-wise is n if some child is n (recycling).
#
# The GPU path broadcasts a reducer's result to n copies. That is harmless while
# the length-1 value is used element-wise, but wrong once it feeds a window: dplyr
# runs the window over ONE value, the GPU over n copies (`cumsum(mean(n))`,
# `sum(mean(n))`, `lag(mean(n))`). The desugars of cummean()/consecutive_id() add a
# bare `row_number()` (length n) next to the user's argument, but are judged by the
# window that wraps the user's argument, so it never hides a length-1 one.
# @return `list(len = "1"|"n", reducer = <a reducer occurs inside>,
#   unsafe = <a window inside takes a length-1 value containing a reducer>)`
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
ir_agg_arg_is_scalar_reduction <- function(ir) {
  info <- ir_agg_length(ir)
  isTRUE(info$unsafe) || (identical(info$len, "1") && isTRUE(info$reducer))
}

# The reducers summarise_simple_aggregations() takes: those whose `fn(<column>)`
# dot needs nothing but the column's type (no shape parameter, no
# n_distinct()/first()/last()/any()/all() rules).
summarise_simple_fns <- c("sum", "mean", "min", "max", "sd", "var", "median")

# `list(fn, col, idx)` when `quo` is a `fn(<column>)` dot: a call with a symbol head
# from summarise_simple_fns and one unnamed argument, a symbol naming a column of
# `schema` (`idx` its position). The general steps leave such a dot unchanged and
# parse_aggregations() makes exactly the aggregation summarise_simple_plan() builds.
# NULL for any other dot, and for a median() of a STRING column, whose error
# parse_aggregations() raises.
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

# Is every dot a `fn(<column>)` (summarise_simple_dot()) quosure?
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

# Is `quo` exactly `n()`? (`pkg::n()` stays on the general steps.)
summarise_dot_is_plain_n <- function(quo) {
  expr <- if (inherits(quo, "quosure")) .subset2(quo, 2L) else rlang::quo_get_expr(quo)
  is.call(expr) && length(expr) == 1L && is.null(names(expr)) &&
    identical(.subset2(expr, 1L), summarise_n_sym)
}

# summarise_simple_plan()'s aggregations, or NULL.
summarise_simple_aggregations <- function(dots, schema) {
  .subset2(summarise_simple_plan(dots, schema), "aggregations")
}

# For named dots that are all summarise_simple_dot()s or a bare `n()`, in one pass:
# `aggregations`, what parse_aggregations() makes of them, and `parseable`, what
# summarise_dots_parseable() says (TRUE iff none is summarise_simple_cpu()). NULL
# when some dot is neither.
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
      # (the dot that goes to the CPU, and why)
      fallback_dot_failed(i, summarise_simple_cpu_reason(simple, schema))
    }
    aggregations[[i]] <- make_aggregation(
      dot_names[i], simple$col, unname(agg_fn_map[simple$fn]), schema$types[simple$idx],
      na_rm = FALSE, extra = NA_real_
    )
  }
  list(aggregations = aggregations, parseable = parseable)
}

# Does a `fn(<column>)` dot go to the CPU? A timestamp under a reducer that has no
# timestamp form, a factor, a type the typed allowlist refuses.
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

# The aggregation pipeline: temp columns for expression arguments, parsing, one
# ast_summarise push. The table's own `$groups` drive the aggregation.
#
# @param dots Named aggregation quosures that passed summarise_dots_parseable()
# @param retained_groups The group columns the result keeps on its `$groups`
#   (resolve_summarise_groups()); none for `.by`, whose result is ungrouped
# @param group_order `"keys"` (rows sorted by the group keys) or `"first"`
#   (groups in order of first appearance, what `.by =` gives)
# @param agg_info `NULL`, or an environment that receives the parsed
#   `aggregations` (summarise_with_empty_groups() reads their functions and types)
# @param simple_aggs `NULL`, or `summarise_simple_aggregations(dots, schema)` when
#   the caller has already built it
summarise_core <- function(.data, dots, retained_groups = character(),
                           group_order = "keys",
                           agg_info = NULL, simple_aggs = NULL, ir_cache = NULL) {
  # `fn(<column>)` dots go straight to their aggregations; any other call takes
  # the general steps below.
  aggregations <- simple_aggs %||% summarise_simple_aggregations(dots, current_schema(.data))
  dot_names <- names(dots)
  # (set on a split call's temp aggregates: the name and the quosure of the
  # user's dot each leaf comes from)
  provenance <- attr(dots, "provenance")
  dot_labels <- provenance$label
  working_data <- .data
  notice_data <- .data  # the table a plan-break notice counts the pending steps of
  bool_temps <- character()
  user_dots <- NULL  # the dots as written, for a verb-time notice's expression
  if (is.null(aggregations)) {
    # The NA flag and quantile()'s `probs` / nth()'s `n` are taken out first, so
    # every dot is the `fn(single_arg)` the next steps understand. (The pre-pass
    # left them in `ir_cache`.)
    in_schema <- current_schema(.data)
    parts <- lapply(seq_along(dots), function(i) agg_dot_parts(ir_cache, i, dots[[i]], in_schema))
    names(parts) <- names(dots)
    na_rm_flags <- vapply(parts, `[[`, logical(1), "na_rm")
    agg_extra <- vapply(parts, `[[`, numeric(1), "extra")
    user_dots <- dots
    dots <- lapply(parts, `[[`, "quo")

    preprocess_result <- preprocess_agg_expressions(.data, dots, ir_cache, provenance$dot)
    working_data <- preprocess_result$data
    bool_temps <- preprocess_result$bool_temps
    notice_data <- preprocess_result$notice_data

    aggregations <- parse_aggregations(current_schema(working_data), preprocess_result$dots,
                                       na_rm_flags, agg_extra)
    # quantile()'s names ride on its output column (R/col-attrs.R)
    for (i in seq_along(aggregations)) {
      qn <- .subset2(.subset2(parts, i), "qnames")
      if (!is.null(qn)) aggregations[[i]]$qnames <- qn
    }
  }

  # dplyr's warning for an empty min()/max() names the dot it came from
  aggregations <- minmax_attach_dots(aggregations, ir_cache, .data)

  if (!is.null(agg_info)) agg_info$aggregations <- aggregations

  # An INT32 min()/max() is a double column (Inf/-Inf) iff some group is empty,
  # and an INT32 sum() is one when a group's sum leaves R's integer range:
  # properties of the data, which a lazy plan's fixed schema can't say. Such a
  # summarise runs now and its schema is read off the result. (A BOOL8 sum
  # overflows only past 2^31 TRUE rows in a group: it stays lazy, and so does the
  # sum() of a temp column built from a logical expression, a cast of BOOL8.)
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
    # (the notice names the user's columns that need it: a leaf of a dot with
    # arithmetic around reducers is named by that dot)
    named <- vapply(aggregations[min_max_now | sum_now], `[[`, character(1), "output_col")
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

  # (a lazy plan only gets here with a BOOL8 sum, which keeps INT32 and errors at
  # execution if it overflows; an eager table reads the type off the result)
  result <- push_op(working_data, ast_summarise(
    input_node(working_data), aggregations, .subset2(working_data, "groups"), retained_groups,
    on_sum_overflow = if (eager) "double" else "error", group_order = group_order
  ))
  if (eager) reconcile_summarise_types(result) else result
}

# The text a verb-time notice shows: the first of the `forcing` dots whose argument
# is an expression, as the user wrote it, flags included; NA when `user_dots` is
# NULL or none is. A leaf of a dot with arithmetic around its reducers
# (`sources[[i]]` its user dot) shows that dot. Called only when a notice can fire,
# so a call that never notifies deparses nothing.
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

# Run a summarise node immediately, then correct the schema from the result's real
# column types (see summarise_core()). Returns a table in the input's exec_mode with
# no pending ops.
summarise_run_now <- function(.data, aggregations, retained_groups, group_order = "keys", reason,
                              notice_data = .data, expr = NA_character_) {
  was_lazy <- identical(.subset2(.data, "exec_mode"), "lazy")

  # (only the user's steps: none of summarise()'s own, see summarise_core())
  if (was_lazy && has_pending_ops(.data) && has_pending_ops(notice_data)) {
    notify_materialization("summarise", reason, expr = expr, data = notice_data)
  }
  # (the summarise reads its groups and aggregation inputs: a parquet scan
  # underneath reads just those columns)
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

# An executed summarise result with its schema corrected from its real column types.
# The only possible drift is an INT32 min()/max()/sum() that came back double.
reconcile_summarise_types <- function(result) {
  actual <- gpu_col_types(.subset2(result, "ptr"))
  promoted <- .subset2(result, "schema")$types == "INT32" & actual == "dbl"  # gpu_col_types() spelling
  if (any(promoted)) {
    result$schema$types[promoted] <- "FLOAT64"
  }
  result
}

# The NA flag each native reducer takes, by its exact name: base R's reducers and
# dplyr's n_distinct() spell it `na.rm`, dplyr's first()/last()/nth() `na_rm`.
# n() takes none.
summarise_na_flag <- c(
  sum = "na.rm", mean = "na.rm", min = "na.rm", max = "na.rm", sd = "na.rm",
  var = "na.rm", median = "na.rm", quantile = "na.rm", n_distinct = "na.rm",
  any = "na.rm", all = "na.rm",
  first = "na_rm", last = "na_rm", nth = "na_rm"
)

# Take the NA flag out of one summarise() dot: `list(quo, na_rm)`, or NULL when the
# flag is not one the native path takes (the call is then dplyr's).
#
# Only the reducer's own spelling is a flag. The other one, or a partial name, is
# left in the call as an argument the native shape doesn't take, so dplyr gives
# what R gives: one more `...` value for sum()/min()/max()/any()/all() (TRUE counts
# as 1), swallowed by mean()/median(), an "unused argument" error for the others.
# The value must be a single TRUE/FALSE that doesn't read the data mask
# (ir_na_flag_value()); `na.rm = 1`, `NA`, a column or the flag given twice is NULL.
#
# gpu_summarise() reads the flag per function: cudf's aggregations always skip
# nulls, so `na_rm = FALSE` asks for a whole-group NA in the mean/sum/... family,
# selects cudf's null_policy for n_distinct()/first()/last()/nth(), and is R's
# three-valued logic in any()/all().
extract_na_rm <- function(quo, schema) {
  expr <- rlang::quo_get_expr(quo)
  unchanged <- list(quo = quo, na_rm = FALSE)

  if (!is.call(expr) || is.null(names(expr))) {
    return(unchanged)
  }
  head <- call_head_name(expr)
  flag <- if (is.null(head)) NA else summarise_na_flag[head]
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
  env <- rlang::quo_get_env(quo)
  na_rm_val <- ir_na_flag_value(expr[[flag_pos]], env, schema)
  if (is.null(na_rm_val)) {
    return(NULL)
  }

  list(quo = rlang::new_quosure(expr[-flag_pos], env), na_rm = na_rm_val)
}

# TRUE iff `x` calls one of the functions `fns` (`fn(...)` or `pkg::fn(...)`, at
# any depth, inside a nested quosure too); a symbol of that name is no call.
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

# Why a summarise() with `quantile()` in a dot that is not the whole dot, or read
# by a later dot, runs on dplyr: R's own rules decide whether the result keeps
# quantile()'s name (`quantile(x, .5) + 1` does, `[[1]]` doesn't). NULL when every
# dot that calls it is a bare `quantile(...)` that no other dot reads.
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

# Take quantile()'s `probs =` / nth()'s `n =` (a scalar that says which one, not
# data) out of a dot that has been through extract_na_rm(), leaving the `fn(x)`
# every other aggregation is: `list(quo, extra)` (`extra` NA for any other
# function; quantile() adds `qnames`), or NULL when the native path can't take the
# call as written.
# @param schema A shape argument that reads one of its columns is dplyr's (NULL:
#   not checked)
extract_agg_shape_param <- function(quo, schema = NULL) {
  expr <- rlang::quo_get_expr(quo)
  switch(call_head_name(expr) %||% "",
    quantile = extract_quantile_probs(expr, rlang::quo_get_env(quo), schema),
    nth = extract_nth_position(expr, rlang::quo_get_env(quo), schema),
    list(quo = quo, extra = NA_real_)
  )
}

# extract_agg_shape_param() for a quantile() call: one probability in [0, 1] and
# R's default `type = 7` only; NULL for anything else.
extract_quantile_probs <- function(expr, env, schema = NULL) {
  # `quantile(x, <number>)`, the shape a wide quantile() expands to, and
  # reframe()'s `quantile(x, probs = p, names = FALSE)` are matched by position: no
  # call_match(), and a literal probability needs no evaluation.
  plain <- length(expr) == 3L && is.null(names(expr))
  no_names <- !plain && length(expr) == 4L && identical(names(expr), c("", "", "probs", "names")) &&
    identical(expr[[4L]], FALSE)
  if (plain) {
    args <- list(x = expr[[2L]], probs = expr[[3L]])
  } else if (no_names) {
    args <- list(x = expr[[2L]], probs = expr[[3L]], names = FALSE)
  } else {
    proto <- function(x, probs = c(0, 0.25, 0.5, 0.75, 1), na.rm = FALSE,
                       names = TRUE, type = 7, digits = 7) NULL
    args <- as.list(rlang::call_match(expr, proto, defaults = FALSE))[-1]
  }

  # (extract_na_rm() took an exact `na.rm =`: one left here was partially matched
  # (`na = TRUE`), and the rewrite below would drop it)
  if (is.null(args$x) || is.null(args$probs) || !is.null(args[["na.rm"]])) {
    return(NULL)
  }
  # These are evaluated here, outside the data mask: one that reads a column
  # (`quantile(x, p)` with a column `p`) is dplyr's, per group, in the mask.
  if (!is.null(schema)) {
    for (a in args[c("probs", "names", "type", "digits")]) {
      if (is.language(a) && expr_has_column_ref(a, schema)) {
        return(NULL)
      }
    }
  }
  # (a value that warns is dplyr's too: ir_fold_eval() gives NULL)
  value <- function(arg) ir_fold_eval(rlang::eval_tidy(rlang::new_quosure(arg, env)))$value

  if (!is.null(args$type)) {
    type_val <- value(args$type)
    if (is.null(type_val) || !is.numeric(type_val) || length(type_val) != 1 || type_val != 7) {
      return(NULL)
    }
  }

  probs_val <- if ((plain || no_names) && is.double(args$probs) && length(args$probs) == 1L &&
                   is.null(attributes(args$probs))) {
    args$probs
  } else {
    value(args$probs)
  }
  ir_check_timespan_lit(probs_val)  # a Period/Duration `probs`: CPU
  if (is.null(probs_val) || !is.numeric(probs_val) || inherits(probs_val, "integer64") ||
      length(probs_val) != 1 || is.na(probs_val) || probs_val < 0 || probs_val > 1) {
    return(NULL)
  }

  # quantile() names its result ("50%"): the name of the output. A
  # `names`/`digits` that isn't a plain value is dplyr's to evaluate.
  names_val <- if (is.null(args$names)) TRUE else
    if (is.logical(args$names) && length(args$names) == 1L) args$names else value(args$names)
  digits_val <- if (is.null(args$digits)) 7 else value(args$digits)
  if (!(isTRUE(names_val) || isFALSE(names_val)) ||
      !(is.numeric(digits_val) && length(digits_val) == 1L && !is.na(digits_val))) {
    return(NULL)
  }
  qnames <- NULL
  if (isTRUE(names_val)) {
    # quantile()'s own label, worked out on every call (it follows
    # getOption("OutDec")). With the default digits it is stats' internal
    # `format_perc()` of one probability, written out. A given `digits` goes through
    # quantile() itself: an error (`digits < 1`) or a warning (`digits` past 50)
    # sends the call to dplyr, which raises its own.
    qnames <- if (is.null(args$digits)) {
      paste0(formatC(100 * probs_val, format = "fg", width = 1, digits = 7), "%")
    } else {
      tryCatch(names(stats::quantile(0, probs_val, digits = digits_val)),
               warning = function(w) NULL)
    }
    if (is.null(qnames)) {
      return(NULL)
    }
  }

  list(
    quo = rlang::new_quosure(rlang::call2("quantile", args$x), env),
    extra = as.double(probs_val),
    qnames = qnames
  )
}

# extract_agg_shape_param() for an nth() call: `n` a single non-zero integer
# (1-based, negative from the end; gpu_summarise() translates it to cudf's
# NTH_ELEMENT), no `order_by`/`default`; NULL for anything else.
extract_nth_position <- function(expr, env, schema = NULL) {
  proto <- function(x, n, order_by = NULL, default = NULL, na_rm = FALSE) NULL
  args <- as.list(rlang::call_match(expr, proto, defaults = FALSE))[-1]

  # (an `na_rm` left here was partially matched, as in extract_quantile_probs())
  if (!is.null(args$order_by) || !is.null(args$default) || !is.null(args[["na_rm"]]) ||
      is.null(args[["x"]]) || is.null(args[["n"]])) {
    return(NULL)
  }
  # `n` is evaluated here, outside the data mask: one that reads a column is dplyr's.
  if (!is.null(schema) && is.language(args$n) && expr_has_column_ref(args$n, schema)) {
    return(NULL)
  }
  n_val <- ir_fold_eval(rlang::eval_tidy(args$n, data = list(), env = env))$value
  ir_check_timespan_lit(n_val)  # a Period/Duration `n`: CPU
  if (is.null(n_val) || !is.numeric(n_val) || inherits(n_val, "integer64") ||
      length(n_val) != 1 || is.na(n_val) || n_val != round(n_val) || n_val == 0) {
    return(NULL)
  }

  list(
    quo = rlang::new_quosure(rlang::call2("nth", args$x), env),
    extra = as.double(n_val)
  )
}

# summarise(.by =): one summarise grouped by `by_cols` with `group_order = "first"`.
# gpu_summarise() puts the groups in order of first appearance (each group's first
# row is a MIN over the row position in the same groupby, and the k-row result is
# sorted by it): no row-id column, arrange or select. The result is ungrouped.
# @param .data An ungrouped tbl_gpu (resolve_by() has checked)
# @param ir_cache,simple_aggs Passed on to summarise_core()
summarise_by_desugar <- function(.data, dots, by_cols, ir_cache = NULL, simple_aggs = NULL) {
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

# `expr_text` without a leading `pkg::` (`dplyr::n()` -> `n()`).
strip_ns_prefix <- function(expr_text) {
  sub("^[a-zA-Z_][a-zA-Z0-9_.]*::", "", trimws(expr_text))
}

# `list(fn_name, arg)` of a `fn(arg)` or `fn()` call (`arg` NULL then), a leading
# `pkg::` stripped; NULL for anything else, more than one argument included.
decompose_agg_call <- function(expr) {
  fn <- call_head_name(expr)
  if (is.null(fn) || length(expr) > 2L) {
    return(NULL)
  }
  list(fn_name = fn, arg = if (length(expr) == 2L) expr[[2]])
}

# Why summarise() leaves dot `expr`, whose head `head` is not one of its reducers,
# to dplyr: the head has no GPU handler anywhere (cor(), weighted.mean()), or the
# dot breaks summarise()'s own rule.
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

# The IR of aggregate argument `arg_quo` of dot `i`: the one the pre-pass
# (summarise_dots_parseable()) kept in `ir_cache` when it is for the same argument,
# else a fresh parse. Parsing evaluates the column-free calls it folds (and warns
# for them), so a dot is parsed once per summarise().
agg_arg_ir <- function(ir_cache, i, arg_quo, schema) {
  if (!is.null(ir_cache)) {
    hit <- ir_cache[[as.character(i)]]
    if (!is.null(hit) && identical(hit$arg, rlang::quo_get_expr(arg_quo))) {
      return(hit$ir)
    }
  }
  ir_parse_quo(arg_quo, schema)
}

# Dot `i` of summarise() with its NA flag and its `probs =`/`n =` value taken out:
# `list(quo, na_rm, extra, qnames)`, or NULL when the native path can't take one of
# them. Both extractions evaluate the value they read (which can raise its own
# error), so the answer is kept in `ir_cache`: a dot's flag and shape value are
# evaluated, and warn, once per summarise().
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
  if (is.null(shaped)) {
    return(NULL)
  }
  parts <- list(quo = shaped$quo, na_rm = stripped$na_rm, extra = shaped$extra,
                qnames = shaped$qnames)
  if (!is.null(ir_cache)) {
    ir_cache[[key]] <- list(dot = dot, parts = parts)
  }
  parts
}

# Give every aggregation argument that is an expression (`sum(carb == 4)`,
# `mean(sqrt(x))`, `last(cumsum(v))`) a temp column, so each dot is `fn(<column>)`.
#
# On a lazy table the loop only classifies: the window arguments are planned
# together and every temp column of the call goes in one plan mutate below the
# summarise node, so nothing computes here and the plan's depth follows the
# windows' nesting, not the number of dots (a plan walker recurses once per
# node). The exception is an integer window sum(), see
# resolve_deferred_agg_windows(). An eager table builds each dot's temp column as
# the loop reaches it.
#
# @param sources NULL, or per dot the user's dot it is a leaf of (a split call's
#   provenance `dot`), for a notice's expression
# @return `list(data, dots, bool_temps, notice_data)`: `bool_temps` names the temp
#   columns built from a logical expression (declared INT32), whose sum() cannot
#   change type; `notice_data` is the table later plan-break notices count the
#   pending steps of (the input, computed if a window sum() ran the user's steps)
preprocess_agg_expressions <- function(.data, dots, ir_cache = NULL, sources = NULL) {
  working_data <- .data
  notice_data <- .data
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
    decomposed <- decompose_agg_call(rlang::quo_get_expr(quo))
    arg_expr <- decomposed$arg

    # A bare `n()` has no argument, and a bare column reference needs no temp column.
    if (is.null(arg_expr) ||
        (is.symbol(arg_expr) && as.character(arg_expr) %in% current_schema(working_data)$names)) {
      new_dots[[i]] <- quo
      next
    }

    ir <- agg_arg_ir(ir_cache, i, rlang::new_quosure(arg_expr, rlang::quo_get_env(quo)),
                     current_schema(working_data))

    # A factor column spelled through the pronoun or parentheses (`.data$f`,
    # `.data[["f"]]`, `(f)`) parses to a bare `col` node: rewritten to fn(<f>), so
    # n_distinct() of a factor stays native instead of copying DICTIONARY32 into a
    # temp column.
    if (!is.null(ir) && identical(ir$kind, "col") &&
        identical(decomposed$fn_name, "n_distinct") &&
        identical(ir_factor_rule(ir, current_schema(working_data)), "bare")) {
      new_dots[[i]] <- agg_temp_dot(decomposed$fn_name, ir$name)
      next
    }

    keep_bool <- agg_keeps_bool(decomposed$fn_name)

    # Dots that aggregate the same expression (reframe()'s k quantiles of `x * 2`)
    # share one temp column: each one, and each window stage, copies the whole
    # table. Equal IR is an equal column (it holds any value taken from the
    # environment; a window's column depends on the groups and row order too, which
    # no dot changes), compared bitwise (num.eq = FALSE): identical() calls 0 and
    # -0 equal, and `x / 0` and `x / -0` differ. A window argument that resolved to
    # a bare column (`lag(b)`) is the window's own output whatever `keep_bool` is.
    # (On a lazy table neither that nor the column is known yet: a sharing dot
    # records the queued argument it follows, and two `keep_bool`s queue two
    # arguments, which the plan's CSE gives the one window column when it is bare.)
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

    # (before the ir_is_const() check: a window call with no column argument, a
    # bare `row_number()`, would look like a constant)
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
      resolved <- resolve_agg_window_arg(working_data, win_plan, keep_bool, i)
      working_data <- resolved$data
      if (isTRUE(resolved$bool_origin)) bool_temps <- c(bool_temps, resolved$col_name)
      temp_cols[[length(temp_cols) + 1L]] <- list(ir = ir, keep_bool = keep_bool,
                                                  name = resolved$col_name,
                                                  bare = resolved$bare)

      new_dots[[i]] <- agg_temp_dot(decomposed$fn_name, resolved$col_name)
      next
    }

    if (is.null(ir) || ir_is_const(ir)) {
      # not a temp-column shape: parse_aggregations() raises the error
      new_dots[[i]] <- quo
      next
    }

    # (unique against the table, so a plan mutate never overwrites a user column
    # of that name, and against the names already queued: `.temp_agg_1` can become
    # `.temp_agg_11`)
    temp_col_name <- unique_temp_name(paste0(".temp_agg_", i),
                                      c(current_schema(working_data)$names, reserved))
    if (lazy) {
      reserved <- c(reserved, temp_col_name)
      plain_temps[[length(plain_temps) + 1L]] <- list(name = temp_col_name, ir = ir,
                                                      keep_bool = keep_bool)
    } else {
      if (temp_is_bool_origin(ir, current_schema(working_data), keep_bool)) {
        bool_temps <- c(bool_temps, temp_col_name)
      }
      working_data <- create_temp_column(working_data, temp_col_name, ir, keep_bool = keep_bool)
    }
    temp_cols[[length(temp_cols) + 1L]] <- list(ir = ir, keep_bool = keep_bool, name = temp_col_name)
    new_dots[[i]] <- agg_temp_dot(decomposed$fn_name, temp_col_name)
  }

  if (lazy) {
    if (length(window_args) > 0L) {
      resolved <- resolve_deferred_agg_windows(working_data, window_args, dots, reserved, sources)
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

# The dot `fn(col)` an aggregation becomes once its argument is a column.
agg_temp_dot <- function(fn_name, col_name) {
  rlang::new_quosure(as.call(list(as.name(fn_name), as.name(col_name))), rlang::base_env())
}

# Plan every window argument a lazy summarise() queued in one
# plan_window_stages() call, so the stage count follows the nesting depth. The
# stages stay in the plan, unless a spec is an integer window sum(): then the
# pending ops compute first (one notice, naming the first dot that holds one) and
# the stages run here, so an overflow reruns the call on the CPU where it is caught.
#
# @param working_data The lazy input, only the user's steps pending
# @param window_args Queued arguments, `list(i, ir, keep_bool)` in dot order
# @param reserved Temp names already taken by the call's plain temps
# @param dots,sources As preprocess_agg_expressions()'s, for the notice
# @return `list(data, notice_data, cols, temps)`: `cols` is each argument's
#   column; `temps` is `list(name, ir, keep_bool)` for the arguments that are not
#   a bare window output and still need a temp column
resolve_deferred_agg_windows <- function(working_data, window_args, dots, reserved, sources = NULL) {
  schema <- current_schema(working_data)
  groups <- .subset2(working_data, "groups")
  # (not a name a window call could read, which would start a new batch)
  arg_names <- vapply(window_args, function(w) {
    unique_temp_name(paste0("..agg_arg..", w$i), schema$names)
  }, character(1))
  plan <- plan_window_stages(stats::setNames(lapply(window_args, `[[`, "ir"), arg_names),
                             schema, groups)
  check_agg_window_specs(plan)

  int_sum <- agg_plan_int_sum(plan)
  if (int_sum && has_pending_ops(working_data)) {
    first <- first_agg_int_sum_dot(window_args, schema, groups)
    # (a leaf of a dot with arithmetic around its reducers shows that dot)
    src <- if (first <= length(sources)) sources[[first]]
    notify_materialization("summarise", "a window call inside an aggregation needs its input computed",
                           notice_expr_text(src %||% dots[[first]]), data = working_data)
    working_data <- compute(working_data)
  }
  # (the user's steps, computed or not: none of the window stages below)
  notice_data <- working_data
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

# The window specs of a plan_window_stages() plan.
agg_plan_specs <- function(plan) {
  unlist(lapply(plan$stages, `[[`, "specs"), recursive = FALSE)
}

# Does the plan hold an integer window sum()?
agg_plan_int_sum <- function(plan) {
  any(vapply(agg_plan_specs(plan), window_spec_int_sum, logical(1)))
}

# The first queued window argument that holds an integer window sum() on its own
# (the joint plan's CSE can't say which dot a spec came from). Only reached when
# the call is about to compute anyway.
first_agg_int_sum_dot <- function(window_args, schema, groups) {
  for (w in window_args) {
    if (agg_plan_int_sum(plan_window_stages(list(..agg_arg.. = w$ir), schema, groups))) {
      return(w$i)
    }
  }
  window_args[[1L]]$i
}

# Push the one mutate holding every temp column of a lazy summarise(), each
# `list(name, ir, keep_bool)`, typed against the table after the window stages
# (INT32 under create_temp_column()'s rule). The temps read only the input and the
# window columns, never each other.
# @return `list(data, bool_temps)`, as preprocess_agg_expressions()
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

# A window function inside an aggregation's argument on an eager table
# (`last(cumsum(v))`, `mean(cumsum(v) - lag(cumsum(v)))`): dplyr computes it per
# group first and reduces the per-row result, so the window stages mutate() would
# run are pushed under the table's own `$groups`, the ones the aggregation reduces
# over, and the argument becomes a column. (A lazy table queues its window
# arguments: resolve_deferred_agg_windows().)
#
# An integer window sum() is INT32 here and arithmetic on it is checked like
# dplyr's. It can't become a double mid-plan, and dplyr makes only the overflowing
# groups' sums doubles, so an overflow reruns the whole call on the CPU.
#
# @param plan `plan_window_stages()` of the argument, named `..agg_arg..`
# @param dot_index The dot's position, for the temp column's name
# @return `list(data, col_name, bare, bool_origin)`: `col_name` is the argument's
#   column in `data`; `bare` when it is the window's own output, whose type does
#   not depend on `keep_bool`; `bool_origin` as temp_is_bool_origin()
resolve_agg_window_arg <- function(working_data, plan, keep_bool, dot_index) {
  agg_window_rerun_on_overflow({
    check_agg_window_specs(plan)
    working_data <- push_agg_window_stages(working_data, plan$stages)
    post_ir <- plan$post[["..agg_arg.."]]
    if (identical(post_ir$kind, "col")) {
      list(data = working_data, col_name = post_ir$name, bare = TRUE)
    } else {
      schema <- current_schema(working_data)
      temp_col_name <- unique_temp_name(paste0(".temp_agg_win_", dot_index), schema$names)
      list(data = create_temp_column(working_data, temp_col_name, post_ir, keep_bool = keep_bool),
           col_name = temp_col_name, bare = FALSE,
           bool_origin = temp_is_bool_origin(post_ir, schema, keep_bool))
    }
  })
}

# Evaluate `expr`; an integer window sum()'s overflow in it reruns the summarise on
# the CPU.
agg_window_rerun_on_overflow <- function(expr) {
  tryCatch(
    expr,
    cuplyr_error_sum_overflow = function(e) {
      rlang::abort("An integer window sum() overflowed inside summarise().",
                   class = "cuplyr_summarise_rerun")
    }
  )
}

# Reject a window spec summarise() can't lower, before any stage is pushed.
check_agg_window_specs <- function(plan) {
  unlowerable <- Filter(Negate(window_spec_lowerable), agg_plan_specs(plan))
  if (length(unlowerable) > 0) {
    stop(
      "summarise() does not support ", unlowerable[[1]]$fn,
      "() inside an aggregation expression.",
      call. = FALSE
    )
  }
}

# Push a window plan's stages. `run_now` also executes them (silently: the caller
# has reported its own materialization), for an integer window sum().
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

# Is this temp column built from a logical expression that is declared INT32 (the
# cast create_temp_column() documents)?
temp_is_bool_origin <- function(ir, schema, keep_bool) {
  !keep_bool && identical(ir_infer_type(ir, schema), "BOOL8")
}

# Does this aggregation keep a BOOL8 argument BOOL8? any()/all() work on the
# logical values, and first()/last()/nth() return an element of their argument.
# Every other one sees a logical as an integer, as R does.
agg_keeps_bool <- function(fn_name) {
  fn_name %in% c("any", "all", "first", "last", "nth")
}

# `.data` (eager) with the parsed, not constant expression `ir` as a new column. A
# logical expression is declared INT32, R's coercion of a logical in arithmetic
# (`sum(c(TRUE, TRUE))` is `2L`), and gpu_mutate_expr() casts it; not with
# `keep_bool` (agg_keeps_bool()).
create_temp_column <- function(.data, col_name, ir, keep_bool = FALSE) {
  schema <- .subset2(.data, "schema")
  inferred_type <- ir_infer_type(ir, schema)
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

# The aggregations summarise() runs on the GPU, and the name gpu_summarise()
# (ops_groupby.cpp) takes for each.
agg_fn_map <- c(
  sum = "sum", mean = "mean", min = "min", max = "max",
  n = "n", sd = "std", var = "variance", count = "n",
  median = "median", quantile = "quantile", n_distinct = "n_distinct",
  first = "first", last = "last", nth = "nth", any = "any", all = "all"
)
agg_functions <- names(agg_fn_map)

# The make_aggregation() structs of dots whose argument is a column (or that are
# `n()`), after preprocess_agg_expressions().
# @param dots Dots that passed summarise_dots_parseable(): each is `n()` or
#   `fn(arg)` with `fn` in `agg_functions`
# @param na_rm_flags,agg_extra Per dot, what agg_dot_parts() took out of it: the NA
#   flag, and quantile()'s probability or nth()'s position (NA for the others)
parse_aggregations <- function(schema, dots, na_rm_flags = rep(FALSE, length(dots)),
                               agg_extra = rep(NA_real_, length(dots))) {
  aggregations <- vector("list", length(dots))

  for (i in seq_along(dots)) {
    # (off the expression, not its text: a backticked name like `my x` has no
    # usable text form)
    decomposed <- decompose_agg_call(rlang::quo_get_expr(dots[[i]]))
    func_name <- decomposed$fn_name
    if (identical(func_name, "n")) {
      aggregations[[i]] <- make_aggregation(names(dots)[i], NA_character_, "n")
      next
    }

    col_name <- if (is.symbol(decomposed$arg)) {
      as.character(decomposed$arg)
    } else {
      paste(deparse(decomposed$arg), collapse = "")
    }
    col_idx <- match(col_name, schema$names)
    if (is.na(col_idx)) {
      stop("Column '", col_name, "' not found.",
           "\nAvailable columns: ", paste(schema$names, collapse = ", "),
           call. = FALSE)
    }

    input_type <- schema$types[col_idx]
    type <- unname(input_type)
    if (func_name %in% c("median", "quantile") && identical(type, "STRING")) {
      stop(func_name, "() requires a numeric column; '", col_name,
           "' is STRING.", call. = FALSE)
    }
    if (func_name %in% c("any", "all") && !identical(type, "BOOL8")) {
      stop(func_name, "() requires a logical column; '", col_name,
           "' is ", type, ".", call. = FALSE)
    }

    aggregations[[i]] <- make_aggregation(names(dots)[i], col_name, unname(agg_fn_map[func_name]),
                                          input_type, na_rm = isTRUE(na_rm_flags[i]),
                                          extra = agg_extra[i])
  }

  aggregations
}

# TRUE iff some dot of a summarise() mentions cur_group_id().
summarise_has_cur_group_id <- function(dots) {
  dots_mention(dots, "cur_group_id") && any(vapply(
    dots, function(q) expr_contains_zero_arg_call(rlang::quo_get_expr(q), "cur_group_id"),
    logical(1)
  ))
}

# Split the dots of a summarise() with cur_group_id() into the dots that are exactly
# `cur_group_id()` and the rest. When the call is not of that shape the whole call
# goes to dplyr: an id mentioned inside a longer expression returns `NULL`
# (dots_need_fallback() says why), every other decline a
# `summarise_group_id_decline` with the reason and the index of the dot it is about.
# @return `NULL`, a `summarise_group_id_decline` (`list(reason, dot)`), or
#   `list(is_id = , rest = <dots>, keys = )`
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

# Run a summarise() whose id dots are `cur_group_id()` on the remaining dots, then
# append the row number under each id name. When the reduced call would reach the
# CPU, a `summarise_group_id_cpu` object whose `reason` attribute carries that
# notice's reason and expr: the caller sends the whole original call there instead
# (a fallback result may have several rows per group). NULL when the result is not
# a GPU table.
summarise_with_group_id <- function(.data, dots, split, .groups, by_quo, by_cols, by_given,
                                    caller_env) {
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

# Test hook: the number of groups whose double sum() or mean() has been added again
# on the host since the session started, i.e. groups of finite values whose plain
# GPU sum came out +-Inf or NaN (zero_sign.hpp). A group that holds an Inf or NaN is
# settled on the device and is not counted.
sum_replay_groups <- function() {
  gpu_sum_replay_groups()
}
