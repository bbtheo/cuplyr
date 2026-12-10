#' Create, modify and delete columns
#'
#' `mutate()` adds new columns or changes existing ones, as `dplyr::mutate()`
#' does. The expressions listed under "Supported expressions" are computed on
#' the GPU, within the limits stated there. A call with any other expression
#' runs in dplyr on the CPU, and its result comes back to the GPU.
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Name-value pairs of expressions. The name gives the column name
#'   (new or existing), and the value is an expression involving existing
#'   columns and/or scalar values (see "Supported expressions" below).
#' @param .by Optional grouping columns for this call only (tidyselect), run
#'   on the GPU: `mutate(df, y = mean(x), .by = g)` gives the same result as
#'   `df |> group_by(g) |> mutate(y = mean(x)) |> ungroup()`, with the rows in
#'   their original order. The result is always ungrouped. Supplying `.by`
#'   when `.data` is already grouped (via `group_by()`) is an error, as in
#'   dplyr.
#' @param .keep One of `"all"` (default), `"used"`, `"unused"`, `"none"`;
#'   controls which of `.data`'s *other* columns (besides ones `...`
#'   creates or modifies, and group columns, both of which are always kept)
#'   survive in the output -- see "`.keep` semantics" below.
#' @param .before,.after Optionally, control where new columns should
#'   appear, using the same tidyselect syntax as [relocate.tbl_gpu()].
#'   Only new columns are moved; a modified existing column stays where it
#'   is.
#'
#' @return A `tbl_gpu` object with the new or modified columns. If a column
#'   name already exists, it is replaced. New columns are appended (subject
#'   to `.before`/`.after`), and `.data`'s other columns are kept or dropped
#'   per `.keep`.
#'
#' @details
#' ## `.keep` semantics
#' As in dplyr, the columns created or modified by `...` (every dot's output
#' column, new or replaced) and every grouping column are always kept,
#' whatever `.keep` says. `.keep` only controls which other (untouched,
#' non-grouping) columns of `.data` are kept alongside them:
#' \itemize{
#'   \item `"all"` (default): every other column.
#'   \item `"used"`: other columns that are referenced as an *input* to any
#'     of `...`'s expressions (union across all dots).
#'   \item `"unused"`: other columns not referenced as an input to any
#'     expression -- the complement of `"used"`.
#'   \item `"none"`: no other columns at all.
#' }
#' Column order: `.data`'s columns keep their order (modified columns don't
#' move), and new columns are appended at the end (or placed with
#' `.before`/`.after`); `.keep` then drops columns without changing that
#' order. This differs from [transmute()], whose output order is
#' the literal `...` dot order (see `transmute()`'s own docs).
#'
#' ## Supported expressions
#' A function runs on the GPU only when its name, in the expression's
#' environment, is the base, dplyr or lubridate function itself: a
#' function of your own with the same name (local, in an enclosing function or
#' global) runs on the CPU, as dplyr would call it, and `pkg::fn` is the
#' function of that package. The same holds for a function passed as a value
#' (`across(x, f)`, a list of functions held in a variable, `!!f`) and for the
#' functions and lambdas of the scoped verbs (`mutate_at()`, `summarise_all()`,
#' `filter_if()`, ...): one that is, or calls, a function of yours with the
#' name of a GPU function runs on the CPU. These run on the GPU:
#' \itemize{
#'   \item Arithmetic: `+`, `-`, `*`, `/`, `^`, `%%`, `%/%`, unary `-`,
#'     nested to any depth (`(x + y) * z - 1`), with a scalar on either side
#'     (`mutate(y = 10 - x)`)
#'   \item Comparisons and logic: `==`, `!=`, `<`, `<=`, `>`, `>=`, `&`,
#'     `|`, `!`, `xor()` -- these produce a logical column, e.g.
#'     `mutate(is_big = x > 100)`. Two strings compare with `==`, `!=`,
#'     `%in%` and `between()` on the GPU whatever the session's collation.
#'     `<`, `<=`, `>` and `>=` of strings compare bytes on the GPU, while R
#'     uses the session's collation, so they run on the GPU only when
#'     `Sys.getlocale("LC_COLLATE")` is `"C"` or `"POSIX"`, and in dplyr on
#'     the CPU otherwise. A string compared with a number runs on the CPU
#'     (R compares them as strings).
#'   \item `is.na()`, `is.nan()`, `between(x, lo, hi)`, `near(x, y, tol = )`
#'     (`abs(x - y) < tol`, as `dplyr::near()` defines it), `%in%`
#'     (including a bare `NA` on the right-hand side, e.g. `x %in% NA`, as
#'     `NA %in% NA` is `TRUE` in base R; an *empty* set is always `FALSE`)
#'   \item Math functions: `sqrt()`, `log()` (including `log(x, base)`),
#'     `log2()`, `log10()`, `exp()`, `abs()`, `floor()`, `ceiling()`,
#'     `sin()`, `cos()`, `tan()`, `round(x)`/`round(x, digits)` (banker's
#'     rounding, as in R)
#'   \item String functions, among them `nchar()`, `toupper()`,
#'     `tolower()`, `substr()`, `trimws()`, `startsWith()`, `endsWith()`;
#'     `paste()` and `paste0()` when every argument is a string (a number or
#'     a logical argument runs on the CPU), with a constant `sep` and no
#'     `collapse`; and `grepl()`, `sub()` and `gsub()` with a constant
#'     pattern (`ignore.case`, `perl` and `useBytes` run on the CPU)
#'   \item Dates and date-times: a `Date` plus or minus a whole number of
#'     days, lubridate's `year()`, `month()`, `day()`, `hour()`, `minute()`,
#'     `second()`, `quarter()`, `yday()`, `wday()`, `floor_date()`,
#'     `ceiling_date()` and `round_date()`, and `as.Date()`/`as.POSIXct()`,
#'     for the arguments the GPU supports; other forms run on the CPU.
#'     `year()`, `month()`, `yday()` and `wday()` are doubles, as in
#'     lubridate (`day()`, `quarter()`, `hour()`, `minute()` are integers);
#'     `second()` is a double that keeps the fractional seconds, as in
#'     lubridate
#'   \item A factor column compared with a label (`f == "a"`, `f %in%
#'     c("a", "b")`, and `<`, `>`, ... for an ordered factor), and
#'     `as.character()`, `as.integer()` or `as.numeric()` of a factor column
#'   \item `if_else(cond, yes, no, missing = NULL)` -- strict-but-promoting
#'     type unification across `yes`/`no`/`missing` (int/double/logical mix
#'     freely, like dplyr's vctrs-based common type; `STRING` only unifies
#'     with `STRING`). An `NA` condition produces `NA` (or `missing`, if
#'     supplied) in the output, as in dplyr (this is not the same as treating
#'     an `NA` condition like `FALSE`)
#'   \item `case_when(cond1 ~ val1, cond2 ~ val2, ..., .default = val)` --
#'     first-match-wins; an `NA` condition is treated as no match (falls
#'     through to the next clause, or `.default`); unmatched rows become a
#'     typed `NA` when `.default` isn't supplied; the same value-type
#'     unification rule as `if_else()` applies across every `val_i` plus
#'     `.default`. A call with `.ptype=`, `.size=` or `.unmatched=` runs on
#'     the CPU.
#'   \item `coalesce(...)` -- first non-NA value per row, left to right,
#'     across any number of columns/scalars; same value-type unification
#'     rule as `if_else()`
#'   \item `na_if(x, y)` -- `x` with `NA` wherever `x == y`; the output
#'     always keeps `x`'s own type (unlike `if_else()`/`coalesce()`,
#'     `y` is never promoted into the result, only compared against)
#'   \item `case_match(.x, old_values ~ new_value, ..., .default = val)` --
#'     matches `.x` by value against each clause's (possibly multi-element)
#'     left-hand side, first match wins; `NA` on a clause's left-hand side
#'     matches `.x`'s own `NA` elements (base R's `NA %in% NA` is `TRUE`);
#'     unmatched rows become `.default` (typed `NA` if not supplied), with
#'     the same value-type unification rule as `case_when()` across every
#'     `new_value` plus `.default`. dplyr 1.2 deprecates it in favor of
#'     `recode_values()`/`replace_values()`; it still runs on the GPU. A call
#'     with `.ptype=` runs on the CPU.
#'   \item `recode(.x, old = new, ..., .default =, .missing =)` -- on the GPU
#'     only for a bare character/integer/double column `.x` and scalar literal
#'     replacements of one shared type (`dplyr::recode`, including `!!!`
#'     lookups); duplicate keys, factor `.x`, `recode_factor()`, and a result
#'     type different from `.x` without `.default` run on the CPU.
#'   \item `recode_values(x, old_values ~ new_value, ..., default = val)` --
#'     the non-deprecated equivalent of `case_match()` above (the same
#'     semantics, `default` instead of `.default`). The `from=`/`to=`
#'     lookup-table form and `unmatched=`/`ptype=` run on the CPU.
#'   \item `replace_values(x, old_values ~ new_value, ...)` -- like
#'     `recode_values()`, but type stable: the output always keeps `x`'s own
#'     type (every `new_value` is cast to it, never unified/promoted), and
#'     unmatched rows keep their original `x` value (there is no
#'     `default=`). The `from=`/`to=` form runs on the CPU.
#'   \item `replace_when(x, cond1 ~ val1, cond2 ~ val2, ...)` -- like
#'     `case_when()`, but with the type-stable, "unmatched rows keep `x`"
#'     behavior of `replace_values()` (an `NA` condition is treated as no
#'     match, as in `case_when()`)
#'   \item `when_all(..., na_rm = FALSE)` / `when_any(..., na_rm = FALSE)`
#'     -- elementwise `&`/`|` generalized to any number of logical inputs
#'     (`when_any(x, y, z)` is `x | y | z`). `na_rm = TRUE` treats `NA` as
#'     each operator's identity element (`FALSE` for `when_any()`, `TRUE`
#'     for `when_all()`) rather than propagating it -- e.g.
#'     `when_any(NA, NA, na_rm = TRUE)` is `FALSE`, not `NA`. A call with
#'     `size=` runs on the CPU.
#'   \item Plain column copies (`mutate(y = x)`)
#'   \item A later dot in the same `mutate()` call referencing an earlier
#'     dot's output column (`mutate(a = x + y, b = a * 2)`), also when it is
#'     a window function's output (`mutate(a = cumsum(x), b = lag(a))`)
#'   \item The `.data`/`.env` pronouns, and ordinary R symbols (a bare name
#'     that matches a column resolves to that column; otherwise it is
#'     looked up as an R variable: columns shadow the environment, as in
#'     dplyr)
#'   \item Window functions, on ungrouped and grouped (`group_by()`) tables,
#'     nested to any depth with any of the above
#'     (`mutate(y = x - lag(x))`, `mutate(z = lag(cumsum(x)))`,
#'     `mutate(centered = x - mean(x))`):
#'     \itemize{
#'       \item `row_number()` (sequential position) / `row_number(x)`
#'         (ranked position, ties broken by original position) --
#'         per-group under `group_by()`
#'       \item `lag(x, n = 1, default = NA, order_by = NULL)` / `lead(...)`
#'         -- a shift that keeps the row order; `order_by=` (a bare column,
#'         `desc(column)`, or `-column`) makes the shift follow that
#'         ordering instead of the table's/group's current row order
#'       \item `cumsum()`/`cummax()`/`cummin()`/`cumprod()` -- with R's
#'         `NA` propagation (`cumsum(c(1, 2, NA, 4))` is `1, 3, NA, NA`:
#'         once an NA is seen, every later cumulative value in that group is
#'         NA too). The `cumsum()` of an integer or logical is an integer
#'         that is `NA` from the first overflow on (with R's warning), as in R
#'       \item `cummean()` (`cumsum(x) / row_number()`, accumulated in
#'         double), `cumall()`/`cumany()`, and `consecutive_id()` of one
#'         column (a group id that increases whenever the value changes;
#'         adjacent `NA`s count as unchanged)
#'       \item `min_rank()`/`dense_rank()`/`percent_rank()`/`cume_dist()` --
#'         ties and `NA` as in dplyr (`NA` input -> `NA`
#'         rank; `percent_rank()` is `(min_rank(x) - 1) / (n_non_NA - 1)`,
#'         `NaN` for a group with exactly one non-`NA` value, as dplyr's
#'         `NaN`, not `NA`; `cume_dist()` is
#'         `rank(x, ties = "max") / n_non_NA`)
#'       \item [roll_mean()], `roll_sum()`, `roll_min()`, `roll_max()` and
#'         `roll_sd()`, and data.table's `frollmean()`, `frollsum()`,
#'         `frollmin()`, `frollmax()` and `frollsd()` with their default
#'         `align`, `fill`, `adaptive`, `partial` and `give.names`;
#'         `roll_median()` runs on the CPU. `roll_min()`/`roll_max()` of an
#'         integer, logical, `Date` or `POSIXct` column keep its type, where
#'         dplyr returns a double
#'       \item `mean()`/`sum()`/`min()`/`max()`/`n()`/`sd()`/`var()`/
#'         `median()`/`n_distinct()` -- one aggregate broadcast to every row
#'         of its group (or the whole table, ungrouped);
#'         `mean()`/`sum()`/`min()`/`max()`/`sd()`/`var()`/`median()`
#'         follow R's `na.rm = FALSE` default (any `NA` in the group
#'         makes that group's result `NA`); `n()` always counts every
#'         row regardless of `NA`s, and `n_distinct()` counts `NA` as a
#'         value. `mean(x, na.rm = TRUE)` of a logical, integer or double
#'         drops `NA` and `NaN` (a group with none left is `NaN`), and so
#'         does `min()`/`max(x, na.rm = TRUE)` of a double (a group with none
#'         left is `Inf`/`-Inf`, with dplyr's warning); `min()`/`max(x,
#'         na.rm = TRUE)` of an integer or logical runs on the CPU, because
#'         dplyr makes the whole column a double when some group has no value
#'         left. In `filter()` a `min()`/`max(x, na.rm = TRUE)` runs on the
#'         CPU, so that dplyr names the predicate in its warning. A call that
#'         writes `min()`/`max()` with `na.rm` and also a call that reads no
#'         column and is not known to be pure (`runif(1)`, a function of your
#'         own) runs on the CPU, so that call is evaluated once, as in dplyr
#'         (this applies to every verb). `sd()` and
#'         `var()` with `na.rm = TRUE` run on the CPU, and so does `median()`
#'         of a number (a `Date` or `POSIXct` one is on the GPU). `median()`
#'         runs on the GPU for a double, `Date` or
#'         `POSIXct` column (of an integer or logical one, on the CPU), and
#'         `min()`/`max()` of a string column under the collation rule of the
#'         comparisons above. On the GPU, `mean()` and `median()` of a
#'         `POSIXct` give a `POSIXct` in the column's time zone, rounded to a
#'         whole microsecond, where dplyr keeps an unrounded double of
#'         seconds. `median()` is the exact median rounded half away from
#'         zero; for dates after 2112 or before 1827 a half-microsecond tie
#'         can round to even. `mean()` is computed in double precision on the
#'         column's microseconds since 1970, then rounded the same way. A
#'         double holds a present-day microsecond count only to a quarter of a
#'         microsecond, so `mean()` can be a microsecond off even over a few
#'         rows, a few microseconds off over about a million rows or more, and
#'         tens of microseconds at about ten million rows. `mean()` and
#'         `median()` of a `Date` give a `Date` floored to a whole day, where
#'         dplyr keeps the fractional `Date`; when a result had a fraction, a
#'         `cuplyr_warning_fractional_date` warning names the output columns.
#'         `sum()` of an integer or logical is an
#'         integer, as in dplyr. When a sum leaves the integer range dplyr
#'         returns a double (for the whole column, and for any expression
#'         on it): the call is then rerun by dplyr on the CPU. A lazy table
#'         can't plan for that (the type depends on the data), so a lazy
#'         `mutate()` with an integer `sum()` runs at the verb like an eager
#'         one (a plan break first runs the pending steps) and returns a lazy
#'         table with nothing pending; a logical `sum()` stays in the plan
#'         (it overflows only past 2^31 `TRUE` rows, with a
#'         `cuplyr_error_sum_overflow` at `collect()`)
#'       \item `first(x, order_by = NULL)` / `last(x, order_by = NULL)` /
#'         `nth(x, n, order_by = NULL)` -- the first/last/`n`th row of the
#'         group in its current row order, or in `order_by`'s order when
#'         supplied; negative `n` counts from the end (`nth(x, -1)` ==
#'         `last(x)`); an out-of-range `n` gives `NA`. A call with
#'         `default=` or `na_rm=` runs on the CPU.
#'       \item `ntile(x = row_number(), n)`
#'       \item `order_by(order_by, call)` / `with_order(order_by, fun, x, ...)`
#'         -- as in dplyr, only the first argument of `call` is put in
#'         `order_by`'s order (stable, `NA` last); the other arguments are
#'         evaluated in row order, and the call stays on the GPU only when
#'         each of them is a non-`NULL` scalar that reads no column. On the
#'         GPU: a window call wrapped directly (`cumsum()`/`cummax()`/`cummin()`/
#'         `cumprod()`/`lag()`/`lead()`/`roll_*()` except `roll_median()`,
#'         and `cummean()`/`cumall()`/`cumany()`/`consecutive_id()`),
#'         the rank functions that depend only on the values
#'         (`min_rank()`, `dense_rank()`, ... are unaffected by the order),
#'         `row_number(x)` and `ntile(x, n)` (the ties of `x` are broken by
#'         the order, then by row),
#'         and an elementwise call whose other arguments are scalars
#'         (`order_by(o, cumsum(x) * 2)` is `cumsum(x) * 2`: the window
#'         inside the first argument runs in row order, as in dplyr).
#'         Everything else runs the whole call on the CPU, which gives
#'         dplyr's value or error: `roll_median()`, an elementwise call with
#'         another column argument (`order_by(o, cumsum(x) + lag(x))`), a
#'         `NULL` or empty extra argument (`lag(x, default = NULL)`),
#'         `first()`/`last()`/`nth()`, aggregates, a nested `order_by()` as
#'         the wrapped call itself (`order_by(o, order_by(i, cumsum(x)))`;
#'         nested inside the first argument it stays on the GPU), and shapes
#'         dplyr rejects (`order_by(o, row_number())`)
#'     }
#'     Every one of these is evaluated within each `group_by()` group when
#'     `.data` is grouped, as in dplyr: the rows keep their order in the
#'     output (unlike grouped `slice()`).
#' }
#'
#' ## Column replacement behavior
#' When the output column name matches an existing column, the existing
#' column is replaced in-place (preserving column order). For example,
#' `mutate(x = x + 1)` will modify `x` rather than creating a duplicate.
#'
#' ## Result type (type promotion)
#' The output column's type follows from the operation and its inputs (the
#' column types and, for a column-scalar expression, the R literal's own
#' type), as in R:
#' \itemize{
#'   \item A plain column copy (`mutate(y = x)`) preserves the source
#'     column's type exactly.
#'   \item Arithmetic on a string column is an error, as in R. Arithmetic on
#'     a factor column runs in dplyr on the CPU (dplyr warns and gives `NA`).
#'     A `Date` plus or minus a whole number of days stays on the GPU; other
#'     date and date-time arithmetic (`t + 3600` on a `POSIXct`, the
#'     difference of two dates, ...) runs in dplyr on the CPU.
#'   \item `/` and `^` always give a double, as in R (`1L / 2L` and
#'     `2L ^ 2L` are both doubles).
#'   \item `^` follows R's rules for its special values: `x^0` and `1^y`
#'     are 1 for any `x` and `y` (`NA` and `NaN` included), `x^2` is
#'     `x * x`, a `-0` base is a `0` base, and a negative base with an
#'     infinite exponent, or a `-Inf` base with a fractional one, is `NaN`.
#'     The same holds around a reducer in [summarise.tbl_gpu()]. The finite
#'     value of a literal exponent of 0, 1 or 2 equals R's. `x^0.5` is
#'     `sqrt(x)` and `x^-1` is `1 / x`, both correctly rounded, where R's
#'     extended-precision result can differ in the last bit. Any other
#'     exponent, and a computed one, uses the GPU's `pow()`, whose last bit
#'     can differ from R's.
#'   \item `log10()`, `log2()`, `log(x, 10)` and `log(x, 2)` are computed as
#'     `log(x) / log(base)`, a deliberate choice for speed over the last bit.
#'     The result can differ from base R's by a few units in the last place
#'     (a relative difference below 1e-15). R calls the C library's `log10()`
#'     and `log2()`, which are exact at exact powers, so on the GPU
#'     `log10(1000) == 3` can be `FALSE`, and `floor()` or `ceiling()` of the
#'     result can be one off at an exact power, in either direction:
#'     `floor(log10(x))` is one too low at 1000 and `ceiling(log10(x))` one
#'     too high at 0.1, and likewise `floor(log2(x))` and `ceiling(log2(x))`
#'     at some powers of two. Where `x` is known to be an exact power, write
#'     `round(log10(x))` or `round(log2(x))`. Write `dplyr::near(log10(x), 3)`
#'     instead of `log10(x) == 3`. To count the digits of a positive whole
#'     number of up to 11 digits, write `floor(log10(x) + 1e-12) + 1` (it is
#'     right for every power of ten too).
#'   \item `+`, `-`, `*`, `%%`, `%/%` keep integers: the result is an
#'     integer when every input column and R literal involved is integer
#'     or logical (`TRUE + TRUE` is `2L`, as in R). Like R, an
#'     integer `+`, `-` or `*` whose result leaves
#'     `.Machine$integer.max` is `NA` with the warning "NAs produced by
#'     integer overflow" (once per call; at `collect()` for a lazy table: a
#'     lazy table warns when its plan runs, once per plan, so printing and
#'     then collecting the same table warns once, and a table built on it runs
#'     those steps again and warns again; a run whose warning was made an error,
#'     with `options(warn = 2)`, or cut short by an exiting handler such as
#'     `tryCatch(warning = )` does not count). The warning is found on the GPU, so
#'     it is base R's plain one: dplyr's "In argument:" and "In group" lines,
#'     and its count per expression and group, are not given, and
#'     [dplyr::last_dplyr_warnings()] does not list it. An overflow between
#'     two R values (`big + 1L`, not a column) is computed in R and warns as
#'     dplyr does,
#'     and `%/%`/`%%` by `0L` are `NA`. If any input is a double, the result
#'     is a double; otherwise, if any input is an integer64, the result is an
#'     integer64. A bare R numeric literal (e.g. the `1` in
#'     `mutate(y = int_col + 1)`) is a *double* in R, so it makes the
#'     result a double -- write `1L` to keep an integer result.
#'   \item Comparisons, logic, `is.na()`, `between()`, `%in%` all produce
#'     a logical column.
#'   \item `sqrt()`, `log()`, `exp()`, `floor()`, `ceiling()`, `sin()`,
#'     `cos()`, `tan()` always give a double, as in R (`floor(1L)` is a
#'     double), and so does `round()` (`typeof(round(1L))` is also a double
#'     in R, unlike `abs()` below). A math function of a column that gives
#'     `NaN` (`sqrt()`, `log()`, `log2()` or `log10()` of a negative number,
#'     `sin()`, `cos()` or `tan()` of an infinite one, ...) does so without
#'     base R's "NaNs produced" warning: finding the `NaN`
#'     values would take another pass over the data, which costs more than the
#'     math. To check for them, count them with
#'     `summarise(n_nan = sum(is.nan(y)))` or list the rows with
#'     `filter(is.nan(y))` (where `y` is the new column). A value computed in R
#'     from constants, such as `x * sqrt(-1)`, does give dplyr's warning, as
#'     one "In argument:" condition for the call. Two differences remain for
#'     such a value. The "Caused by warning in" line of one that is the argument
#'     of a function dplyr evaluates itself (`lag(n = )`, `ntile(n = )`,
#'     `nth(n = )`, `between()`, `%in%`) can name another call than dplyr's, or
#'     none ("Caused by warning:"). And a value cuplyr computes while it plans
#'     the call, not while it evaluates the expression, warns with base R's
#'     bare warning, without the "In argument:" lines: a variable bound to a
#'     function argument that nothing has evaluated yet (a helper
#'     `function(s, v) mutate(s, y = x * v)` called with `v = as.integer("a")`:
#'     the argument is evaluated once, and its warning is raised once, when the
#'     verb call ends, so `options(warn = 2)` makes it an error), and the
#'     `.fns`, `.names` and `...` arguments of `across()`. Such a warning is
#'     lost in one case: the argument is passed to a function that is not
#'     known to be pure (your own `my_f(v)`) in a call that cuplyr evaluates
#'     once and then runs in dplyr, which finds the argument already evaluated.
#'   \item `abs()` preserves the argument's type, except a logical column,
#'     which becomes an integer (as in R: `typeof(abs(TRUE))` is
#'     `"integer"`, not `"logical"`).
#'   \item A bare `NA` (untyped) is logical when it is an entire mutate
#'     expression by itself (`mutate(y = NA)`, as `typeof(NA)`); as an
#'     operand inside an arithmetic expression (`mutate(y = int_col + NA)`)
#'     it takes the other operand's type (as in R: `1L + NA` is an integer,
#'     not a double). A typed NA literal (`NA_real_`, `NA_integer_`, ...)
#'     always keeps its own type.
#' }
#'
#' ## Runs on the CPU
#' An expression that is not in the list above, or that uses a form the list
#' sends to the CPU, runs the whole `mutate()` call in dplyr on the CPU (set
#' `options(cuplyr.fallback = "warn")` to be told when; see
#' [cuplyr-fallback]). So does an argument type for which the GPU would not
#' give R's result, for example `cummax()` of a logical column, or `sum()`,
#' `mean()`, `min()` or `max()` of an integer64 column (an integer64 column
#' stays on the GPU for comparisons, `is.na()`, the rank functions,
#' `first()`/`last()`/`nth()`, `n_distinct()`, `lag()`/`lead()` with an
#' integer64 or integer `default`, and `%in%` an integer64 or integer vector;
#' `%in%` a double vector runs on the CPU). Among the other cases:
#' \itemize{
#'   \item `order_by()`/`with_order()` with a general expression as the
#'     ordering argument (only a bare column, `desc(column)`, or `-column`
#'     is on the GPU, with `-` for numeric/logical columns and `desc()` of a
#'     string only under a C collation: `order_by(a + b, cumsum(x))` runs on
#'     the CPU); see the `order_by()` item above for what the wrapped call
#'     may be on the GPU
#'   \item `consecutive_id(a, b, ...)` of more than one column
#'   \item Sliding-window functions other than the `roll_*()` family
#'     (`slider::slide_*()` and similar)
#'   \item The arguments named in the items above: `case_when()`'s and
#'     `case_match()`'s `.ptype=`/`.size=`/`.unmatched=`,
#'     `recode_values()`'s and `replace_values()`'s `from=`/`to=` and
#'     `unmatched=`/`ptype=`, and `when_all()`'s and `when_any()`'s `size=`
#' }
#'
#' ## Performance
#' GPU arithmetic is highly parallel; memory bandwidth is usually the
#' limiting factor, not compute.
#'
#' @seealso
#' \code{\link{filter.tbl_gpu}} for filtering rows,
#' \code{\link{select.tbl_gpu}} for selecting columns,
#' \code{\link{collect.tbl_gpu}} for retrieving results
#'
#' @export
#' @importFrom dplyr mutate
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#'
#' # Add a new column
#' result <- gpu_mtcars |>
#'   mutate(kpl = mpg * 0.425) |>
#'   collect()
#'
#' # Modify an existing column
#' adjusted <- gpu_mtcars |>
#'   mutate(mpg = mpg + 5) |>
#'   collect()
#'
#' # Combine two columns
#' gpu_cars <- tbl_gpu(cars)
#' result <- gpu_cars |>
#'   mutate(ratio = dist / speed) |>
#'   collect()
#'
#' # Chain multiple mutations
#' result <- gpu_mtcars |>
#'   mutate(power_weight = hp / wt) |>
#'   mutate(efficiency = mpg * power_weight) |>
#'   collect()
mutate.tbl_gpu <- function(.data, ..., .by = NULL,
                           .keep = c("all", "used", "unused", "none"),
                           .before = NULL, .after = NULL) {
  # (the default is the first choice; an argument forwarded from a caller's
  # missing one goes through match.arg(), whose error it keeps)
  .keep <- if (missing(.keep) && is.call(substitute(.keep))) "all" else match.arg(.keep)
  p <- sys.parent()
  caller_fn <- if (p > 0L) sys.function(p)
  inform_colwise_grouped(.data, "mutate", caller_fn)
  # (F88: dplyr's add_tally() builds this mutate() from its `wt`, so a fallback
  # of it is add_tally()'s, for that wt. `wt` is read only once add_tally() has
  # turned it into a quosure: a still-lazy binding is the user's promise, which
  # reading here would force.)
  # (dplyr's add_tally() lives in dplyr's namespace: a caller that does not is
  # not it, which spares the `::` lookup on the usual call from a test or a
  # user's function)
  if (p > 0L && identical(environmentName(environment(caller_fn)), "dplyr") &&
      identical(caller_fn, dplyr::add_tally)) {
    wt_env <- sys.frame(p)
    wt_quo <- if (exists("wt", wt_env, inherits = FALSE) &&
                  !rlang::env_binding_are_lazy(wt_env, "wt")) {
      get0("wt", wt_env, inherits = FALSE)
    }
    if (rlang::is_quosure(wt_quo) && !quo_is_null_fast(wt_quo)) {
      prev_as <- fallback_notice_as("add_tally", notice_expr_text(wt_quo))
      on.exit(fallback_notice_restore(prev_as), add = TRUE)
    }
  }
  check_unique_input_names(.data)

  # quos(...) of the method's own dots is what enquos(...) returns (the same
  # quosures, names and unquoting), at a seventh of the cost of enquos()'s
  # argument matching, except for dots named like enquos()'s own arguments
  # (see the "Capture" bullet in .claude/reference/architecture.md); dplyr's
  # dplyr_quosures() captures mutate()'s dots with quos() too.
  dots <- rlang::quos(..., .ignore_empty = "all")
  # (an argument that wasn't given is the NULL quosure; skips three enquo()s.
  # missing() is also TRUE for an argument forwarded from a caller's missing
  # one, whose substitute() is that caller's symbol rather than the NULL
  # default: that one goes through enquo(), so dplyr's error stays.)
  by_quo <- if (missing(.by) && is.null(substitute(.by))) null_quo else rlang::enquo(.by)
  before_quo <- if (missing(.before) && is.null(substitute(.before))) null_quo else rlang::enquo(.before)
  after_quo <- if (missing(.after) && is.null(substitute(.after))) null_quo else rlang::enquo(.after)

  # (F88: the reasons this call's dots record for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  # (#72: the warnings its folds raise leave as dplyr's one condition, below)
  fold_warn_begin()
  res <- if (is_rowwise_gpu(.data)) {
    mutate_rowwise(.data, dots, by_quo, .keep, before_quo, after_quo)
  } else {
    mutate_run(.data, dots, by_quo, .keep, before_quo, after_quo)
  }
  fold_warn_signal("mutate", sys.nframe())
  res
}

# mutate() of a rowwise table (F49). Elementwise expressions are the
# vectorised mutate() (every column is one value per row), so the native path is
# the ordinary one run with the rowwise vars as protected columns instead of
# groups (mutate_run(rowwise = TRUE)), after rowwise_rewrite_dots() turned the
# row aggregates into horizontal GPU ops. The attempt is all-or-nothing
# (rowwise_attempt()): `.by` (an error in dplyr), a shape the rewrite or the
# parser does not know, a window call, anything that would fall back or fail
# natively reruns the WHOLE call in dplyr with the user's dots, so dplyr
# produces its own result or error.
# @keywords internal
mutate_rowwise <- function(.data, dots, by_quo, keep, before_quo, after_quo) {
  cpu <- function(detail = NULL) mutate_expr_fallback(.data, dots, keep, before_quo, after_quo, by_quo, detail = detail)
  if (!quo_is_null_fast(by_quo)) {
    return(cpu())
  }
  # F77: a function of the user's with a native op's name runs in dplyr
  shadowed <- shadow_screen_text(dots)
  if (!is.null(shadowed)) {
    return(cpu(shadowed))
  }
  # (#72: dplyr evaluates a dot once per row, and the rewrite sends every call
  # that is not known to be pure to dplyr: a fold that warns is given up for
  # dplyr's per-row warning, from the rewrite's own parse on)
  fallback_mark_screened()
  exact <- rowwise_exact_sums(.data, dots, TRUE, "mutate")
  if (!is.null(exact$now)) {
    return(plan_back_to_lazy(mutate_rowwise(exact$now, dots, by_quo, keep, before_quo, after_quo)))
  }
  rw <- if (exact$rewritten) exact$rw else rowwise_rewrite_dots(.data, dots)
  if (is.null(rw)) {
    return(rowwise_rerun(cpu, dots))
  }
  res <- rowwise_attempt(function() {
    mutate_run(.data, rw, by_quo, keep, before_quo, after_quo, rowwise = TRUE)
  })
  if (is.null(res)) rowwise_rerun(cpu, dots) else rowwise_column_order(res)
}

# mutate.tbl_gpu()'s body on captured arguments. `rowwise = TRUE` (a rowwise
# `.data`, whose dots rowwise_rewrite_dots() has rewritten): the table's groups
# are the rowwise vars, which this treats as columns to keep, never as groups
# to compute over; the checks of rowwise_expressions_ok() bail out of the call.
mutate_run <- function(.data, dots, by_quo, .keep, before_quo, after_quo, rowwise = FALSE) {

  # Phase 5, task W6: `.by=` resolution. resolve_by() (R/execute.R) errors
  # immediately if `.data` is already grouped (matching dplyr's own
  # "Can't supply `.by`..." message verbatim) -- checked up front, before
  # any dots-related early return, since dplyr raises this error even for
  # a zero-dot call (verified empirically). `verb_groups` is what actually
  # drives the window-function machinery below: `by_cols` when `.by=` was
  # supplied, `.data$groups` otherwise (identical to `group_by()`-driven
  # mutate). The result is ALWAYS ungrouped when `.by=` was used -- this
  # falls out automatically, with no special-casing needed, because
  # resolve_by() already guarantees `.data` itself is ungrouped in that
  # case, and push_op()'s propagate_groups() only ever propagates
  # `.data$groups` (never `verb_groups`) into the result.
  by_given <- !quo_is_null_fast(by_quo)
  # (its errors report mutate(), the method's frame, as dplyr's do)
  by_cols <- if (rowwise || !by_given) {
    character()
  } else {
    resolve_by(.data, by_quo, ".by", call = parent.frame(), verb = "mutate")
  }
  verb_groups <- if (by_given) by_cols else if (rowwise) character() else .subset2(.data, "groups")

  # (`.before` and `.after` together are an error of the relocation that follows
  # the dots: mutate_keep_select_node())

  # Zero-column table with rows: after the arguments are validated against
  # `.data` (an invalid `.by` must still error), dplyr runs the call.
  if (length(dots) > 0L && is_zero_column_with_rows(.data)) {
    return(mutate_expr_fallback(.data, dots, .keep, before_quo, after_quo, by_quo,
                                reason = "the table has no columns but has rows."))
  }

  if (length(dots) == 0 && identical(.keep, "all") &&
      quo_is_null_fast(before_quo) && quo_is_null_fast(after_quo)) {
    return(.data)
  }

  orig_schema <- current_schema(.data)
  orig_names <- orig_schema$names
  orig_groups <- if (rowwise) .subset2(.data, "groups") else verb_groups

  # F77: a call whose head resolves to a function of the user's rather than the
  # native op (a local `abs()`) is dplyr's to run, whole, before any rewrite.
  # (A rowwise call was screened by mutate_rowwise(); its dots are rewritten.)
  if (!rowwise) {
    shadowed <- shadow_screen_text(dots)
    if (!is.null(shadowed)) {
      return(mutate_expr_fallback(.data, dots, .keep, before_quo, after_quo, by_quo, reason = shadowed))
    }
  }

  # F75: dplyr evaluates a dot once per group, the native path folds a
  # column-free call once. Only a pure call is the same either way
  # (impure_const_call_text()): any other call in a grouped or `.by`
  # call sends the whole call to dplyr, before any rewrite or parse.
  if (!rowwise && length(verb_groups) > 0L) {
    impure <- impure_const_call_text(dots, orig_schema)
    if (!is.null(impure)) {
      return(mutate_expr_fallback(.data, dots, .keep, before_quo, after_quo, by_quo, reason = impure))
    }
    # (F83: every column-free call is pure, so a fold that warns may be given up)
    fallback_mark_screened()
  }

  # Phase 10: across()/if_any()/if_all()/pick()/cur_*() -- see R/across.R's
  # own module docs for the full design. Anything genuinely unsupported
  # (pick()-as-data-frame, cur_group()/cur_group_rows()/cur_data()/
  # cur_data_all()/c_across(), a nested (non-top-level) across()/if_any()/
  # if_all(), or `across(.unpack = TRUE)`) routes the WHOLE mutate() call
  # through the CPU fallback below -- checked BEFORE cur_group_id()
  # substitution/materialization, so a call that's going to fall back
  # anyway never pays for that materialization first.
  # cur_group()$key and length(cur_group_rows()) are plain expressions; the
  # CPU fallbacks keep the dots as the user wrote them.
  # (#30: an error in a dot loop names `user_dots`, `.data`/`fallback_data`,
  # `verb_groups` and `by_given` of this frame, see R/mutate-errors.R)
  user_dots <- dots
  fold_warn_dots(user_dots)
  dots <- colwise_rewrite_dots(dots, orig_schema)
  # (dots that mention none of the names the next screens look for pass them
  # all unchanged: dots_scan(), which also says whether one names min() or max(),
  # F124)
  scan <- if (length(dots) > 0L) dots_scan(dots) else 2L
  plain <- scan < 2L
  if (!plain) {
    dots <- rewrite_context_dots(dots, verb_groups, sequential = TRUE, name_unnamed = TRUE)
    if (dots_need_fallback(dots)) {
      return(mutate_across_fallback(.data, user_dots, .keep, before_quo, after_quo, by_quo))
    }
  }

  # Expand before cur_group_id() substitution, so a call that falls back
  # never pays for the substitution's GPU work and the helper column is never
  # in `.cols`'s selectable universe.
  expanded <- if (plain) expand_plain_dots(dots) else expand_across_dots(dots, orig_schema, verb_groups, "mutate")
  if (isTRUE(attr(expanded, "needs_fallback"))) {
    return(mutate_across_fallback(.data, user_dots, .keep, before_quo, after_quo, by_quo))
  }
  # The CPU fallbacks below re-run dplyr on the table and the ORIGINAL user
  # dots as they were BEFORE across() expansion and cur_group_id()
  # substitution. dplyr then computes cur_group_id() itself (the helper column
  # never reaches the result), does its own pre-dot evaluation for a staged
  # across() (the temps never exist there), and calls `.fns` values with
  # their own environment: an inlined body would instead read any column an
  # earlier dot creates, including ones an unnamed data-frame dot splices in.
  staged_temps <- attr(expanded, "staged_temps")
  provenance <- attr(expanded, "provenance")
  fallback_data <- .data
  fallback_dots <- user_dots
  cgid <- if (plain) {
    list(data = .data, dots = expanded, used = FALSE)
  } else {
    substitute_cur_group_id(.data, expanded, verb_groups, by = by_given, rowwise = rowwise)
  }
  .data <- cgid$data
  if (isTRUE(cgid$used)) orig_schema <- current_schema(.data)
  dots <- cgid$dots
  # (#74) a min()/max(na.rm = TRUE) whose type is the data's, or whose warning
  # the window plan can't name, sends the call to dplyr after the parse, which
  # has folded the column-free calls of every dot by then (a grouped call was
  # screened above): narm_screen()
  # (the one scan of min()/max() mentions, F124's below too: a plain call was
  # scanned above, an expanded one is scanned here)
  mentions_minmax <- if (plain) scan == 1L else minmax_dots_mention(dots)
  if (!rowwise && length(verb_groups) == 0L) {
    impure <- narm_screen(dots, orig_schema, mentions = mentions_minmax)
    if (!is.null(impure)) {
      return(mutate_expr_fallback(fallback_data, fallback_dots, .keep, before_quo, after_quo, by_quo,
                                  reason = impure))
    }
  }

  # Phase 11, task L1: universal expression-level CPU fallback. Every dot is
  # parsed via the SAME ir_parse_quo()-driven parser as before -- the only
  # change is what happens when a dot's shape isn't recognized at all
  # (`ir_parse_quo()` returns NULL, as opposed to throwing a genuine parse
  # error like "column not found"): instead of parse_mutate_dots()'s old
  # hard stop() (now a defensive, internal-only fallback -- see that
  # function's `stop_on_unparseable` docs), it signals NULL back here, and
  # the WHOLE mutate() call is re-run on the CPU via mutate_expr_fallback(),
  # on the pre-substitution table with the original dots re-injected.
  # A genuine THROWN error (e.g. an undefined column/environment variable)
  # is NOT caught here -- it propagates normally, preserving every existing
  # pinned error-message test (scratchpad/phase11_design.md's "NULL-vs-throw
  # trigger rule").
  # Vector literals (`y = 1:5`) are native only for an ungrouped, no-`.by`
  # call; per-group evaluation is dplyr's job (CPU fallback).
  evaluated <- new.env(parent = emptyenv())
  # F124: a window min()/max() over an empty group (a zero-row table, the empty
  # groups of a `.drop = FALSE` grouping) is a double in dplyr whatever the
  # argument's type. The empty groups of the call are read before its dots are
  # parsed when the table can say (minmax_window_setup()); none empty, nothing
  # more is done (minmax_win_open() gives NULL). A lazy table whose pending steps
  # change the rows is parsed as if none were empty, and runs them below if a
  # parsed call needs the answer (minmax_win_needs_run()). Every exit after a
  # run goes back to lazy (mutate_done()).
  mm <- NULL
  back_to_lazy <- FALSE
  if (!rowwise && mentions_minmax) {
    # (the frame of mutate.tbl_gpu(), for the call head of the warning)
    verb_frame <- sys.parent()
    mm <- minmax_win_open(.data, by_given, "mutate", verb_frame,
                          user_dots, dots, provenance$origin)
    # A column-free call that is not known to be pure (`max(x + runif(1))` in
    # an ungrouped call; a grouped or `.by` one went to dplyr above, F75) must
    # be evaluated once, so it is not parsed twice: the facts are found before
    # the one parse, by running the steps (an in-memory plan) or, for a plan
    # over a parquet scan, which is never run whole, by a pruned query
    # (minmax_scan_resolve()). Only a dot that calls min() or max() can need a
    # second parse (a column named `max` does not), and on a parquet plan none
    # that is the same type whatever the data (a double min()/max() of a
    # column, minmax_dots_type_fixed(): nothing is asked at the verb).
    if (!is.null(mm) && is.null(mm$facts) && identical(.subset2(.data, "exec_mode"), "lazy") &&
        !is.null(impure_const_call_text(dots, orig_schema, grouped = FALSE)) &&
        minmax_dots_call(dots)) {
      if (isTRUE(mm$scan)) {
        if (!minmax_dots_type_fixed(dots, orig_schema)) {
          minmax_scan_resolve(mm, .data, by_given)
        }
      } else {
        same <- identical(fallback_data, .data)
        now <- plan_run_now(.data, "mutate", "a min()/max() next to a call that must run once",
                            notice_data = fallback_data)
        fallback_data <- if (same) now else plan_now_columns(now, current_schema(fallback_data)$names)
        .data <- now
        back_to_lazy <- TRUE
        minmax_win_set_setup(mm, minmax_window_setup(.data, by_given))
      }
    }
  }
  # (A rowwise call evaluates each dot once per row: no vector literals, and
  # no constant is evaluated once for the CPU route to inline.)
  expressions <- parse_mutate_dots(dots, orig_schema, "mutate", stop_on_unparseable = FALSE,
                                   vector_literals = length(verb_groups) == 0 && !rowwise,
                                   ungrouped = length(verb_groups) == 0 && !rowwise,
                                   evaluated = evaluated, provenance = provenance, minmax = mm)
  if (rowwise && !rowwise_expressions_ok(expressions)) {
    rowwise_bail("a window call or vector literal in a rowwise mutate()")
  }
  # F124: a lazy table that could not say whether a group is empty asks the data
  # when the PARSED min()/max() calls need the answer: a dot whose type depends
  # on it (an integer argument; F80's rule for an integer sum()), or a grouping
  # that keeps empty groups the pending steps may leave (their warning names
  # them). An in-memory plan runs its steps now and the result goes back to
  # lazy; a plan over a parquet scan is never run (that reads the whole file):
  # a pruned query answers and the plan stays lazy. The call is parsed again
  # only if the data has an empty group, which casts the dots' roots; that parse
  # may route differently (a double the GPU can't take there), and then takes
  # the CPU route below. Its warnings were the first parse's already (a fold
  # that warns, F83): dplyr evaluates each dot once.
  if (!is.null(mm) && !is.null(expressions) && minmax_win_needs_run(mm) && identical(.subset2(.data, "exec_mode"), "lazy")) {
    if (isTRUE(mm$scan)) {
      minmax_scan_resolve(mm, .data, by_given)
    } else {
      same <- identical(fallback_data, .data)
      now <- plan_run_now(.data, "mutate", "a min()/max() whose result depends on the empty groups of the data",
                          notice_data = fallback_data)
      fallback_data <- if (same) now else plan_now_columns(now, current_schema(fallback_data)$names)
      .data <- now
      back_to_lazy <- TRUE
      minmax_win_set_setup(mm, minmax_window_setup(.data, by_given))
    }
    if (isTRUE(mm$double)) {
      mm$records <- list()
      expressions <- withCallingHandlers(
        parse_mutate_dots(dots, orig_schema, "mutate", stop_on_unparseable = FALSE,
                          vector_literals = length(verb_groups) == 0 && !rowwise,
                          ungrouped = length(verb_groups) == 0 && !rowwise,
                          evaluated = evaluated, provenance = provenance, minmax = mm,
                          collect_folds = FALSE),
        warning = function(w) tryInvokeRestart("muffleWarning"),
        message = function(m) tryInvokeRestart("muffleMessage")
      )
    }
  }
  # A dot's type was decided from a parquet file's footer count (rows, so
  # integer): the scan is marked, and the file is refused if it has no row when
  # the plan reads it (lower_scan()).
  if (!is.null(mm) && isTRUE(mm$footer) && minmax_win_type_decided(mm) && !isTRUE(mm$double)) {
    .data <- minmax_mark_scan(.data)
  }
  if (is.null(expressions)) {
    return(mutate_done(mutate_expr_fallback(fallback_data, fallback_dots, .keep, before_quo, after_quo, by_quo,
                                            consts = evaluated$consts, provenance = provenance,
                                            reason = fallback_failed_reason(
                                              fallback_dots, "an expression has a form the GPU engine does not support."
                                            )), back_to_lazy))
  }
  # a dot that reads a column with names or attributes: R decides what its
  # result keeps (#21)
  if ((!is.null(.subset2(.data, "col_attrs")) || isTRUE(attr(expressions, "const_names"))) &&
      !is.null(reason <- col_attrs_read_reason(names(.subset2(.data, "col_attrs")), expressions))) {
    return(mutate_done(mutate_expr_fallback(fallback_data, fallback_dots, .keep, before_quo, after_quo, by_quo,
                                            consts = evaluated$consts, provenance = provenance,
                                            reason = reason), back_to_lazy))
  }
  # A vector literal next to a window call isn't planned together: let dplyr
  # run the whole call. So does a constant with names (#21): the window stages
  # rebuild the table in batches.
  if (isTRUE(attr(expressions, "has_window")) &&
      (isTRUE(attr(expressions, "has_vec")) || isTRUE(attr(expressions, "const_names")))) {
    return(mutate_done(mutate_expr_fallback(fallback_data, fallback_dots, .keep, before_quo, after_quo, by_quo,
                                            reason = if (isTRUE(attr(expressions, "has_vec"))) {
                                              "a vector literal next to a window call in one mutate() is not planned together."
                                            } else {
                                              "a constant with element names next to a window call in one mutate() is not planned together."
                                            }),
                       back_to_lazy))
  }
  .data <- check_vector_constant_sizes(.data, expressions, "mutate")
  dropped <- attr(expressions, "dropped")
  if (rowwise && any(dropped %in% .subset2(.data, "groups"))) {
    rowwise_bail("a rowwise var is dropped")
  }
  check_droppable_groups(dropped, if (by_given) character() else verb_groups)
  # Floored fractional Date constants (parse_mutate_dots()); staged temps
  # aren't output columns. Warned once the native call has run (eager) or
  # been planned (lazy); a CPU fallback's upload warns by itself.
  fractional <- set_diff(attr(expressions, "fractional_dates"), staged_temps)

  # Phase 5, task W3: any dot containing a window-function call (row_number(),
  # lag()/lead(), cumsum()/cummax()/cummin()/cumprod(), and their R desugars
  # cummean()/cumall()/cumany()/consecutive_id()) routes the WHOLE mutate()
  # call through mutate_window() instead of the plain single-ast_mutate path
  # below -- see that function's own docs and
  # scratchpad/phase5_window_design.md section 1.3.
  if (isTRUE(attr(expressions, "has_window"))) {
    return(mutate_done(mutate_window(
      .data, fallback_dots, expressions, orig_schema, orig_names, orig_groups,
      .keep, before_quo, after_quo, by_quo, fallback_data = fallback_data,
      drop = staged_temps, dropped = dropped, fractional = fractional, minmax = mm,
      origin = provenance$origin
    ), back_to_lazy))
  }

  # One ast_mutate node carries every expression from every dot -- lowered
  # to a single gpu_mutate_expr() call by lower_mutate() (R/lower.R), and a
  # fusion target for fuse_mutates() (R/optimizer.R)
  # across consecutive mutate() calls in lazy mode. Skipped entirely when
  # there are no expressions (e.g. `mutate(gdf, .keep = "none")`) -- an
  # ast_mutate with zero expressions would be a pure no-op anyway (see
  # R/ast.R::is_barrier()'s "empty mutate nodes are eliminated" comment on
  # the optimizer side), so there's nothing to gain by building one here.
  # The mutate alone when no select can follow it (the common `.keep = "all"`
  # call: mutate_needs_select()); otherwise an eager call runs the mutate and
  # the `.keep`/`.before`/`.after` select as one execution, push_chain().
  if (!mutate_needs_select(orig_names, expressions, .keep, before_quo, after_quo,
                           staged_temps, dropped, helper = isTRUE(cgid$used))) {
    result <- .data
    if (length(expressions) > 0) {
      result <- push_op(.data, ast_mutate(input_node(.data), expressions), input_schema = orig_schema)
    }
  } else {
    no_columns <- FALSE
    result <- push_chain(.data, function(x) {
      result <- x
      if (length(expressions) > 0) {
        result <- push_op(x, ast_mutate(input_node(x), expressions),
                          input_schema = orig_schema, carry = FALSE)
      }
      select_node <- mutate_keep_select_node(
        result, orig_names, orig_groups, expressions, .keep, before_quo, after_quo,
        drop = staged_temps, dropped = dropped,
        result_names = if (length(expressions) > 0) .subset2(result, "schema")$names else orig_names
      )
      if (identical(select_node, "zero_columns")) {
        no_columns <<- TRUE
      } else if (!is.null(select_node)) {
        result <- push_op(result, select_node, input_schema = .subset2(result, "schema"),
                          carry = FALSE)
      }
      result
    })
    if (no_columns) {
      # rows never change in mutate(): an n x 0 result (dplyr's, ungrouped)
      warn_fractional_dates(fractional)
      if (isTRUE(attr(expressions, "has_vec"))) warn_vector_constant_timestamps(expressions, staged_temps)
      return(mutate_done(zero_column_result(result, "mutate"), back_to_lazy))
    }
  }
  warn_fractional_dates(fractional)
  if (isTRUE(attr(expressions, "has_vec"))) warn_vector_constant_timestamps(expressions, staged_temps)
  if (back_to_lazy) plan_back_to_lazy(result) else result
}

# The result of a mutate() that ran its plan early (a min()/max() that needed the
# data, F124) goes back to lazy.
# @keywords internal
mutate_done <- function(result, back_to_lazy) {
  if (back_to_lazy) plan_back_to_lazy(result) else result
}

# A vector constant (`y = 1:4`) must be the table's row count (dplyr: "Can't
# recycle"). A lazy table would only fail at collect(), so it is checked at the
# verb against the row count: known for a table with nothing pending, otherwise
# the plan runs first (a plan break). An eager table is checked here too, so the
# error names the user's verb. Returns `.data`, the computed table in that case.
# @keywords internal
check_vector_constant_sizes <- function(.data, expressions, verb) {
  if (!isTRUE(attr(expressions, "has_vec"))) {
    return(.data)
  }
  vecs <- lapply(expressions, function(e) {
    ir <- .subset2(e, "ir")
    if (identical(.subset2(ir, "kind"), "vec")) ir
  })
  vecs <- vecs[!vapply(vecs, is.null, logical(1))]
  if (length(vecs) == 0L) {
    return(.data)
  }
  if (has_pending_ops(.data)) {
    cuplyr_plan_break_notify(
      verb, "a vector constant must match the row count, which the pending steps decide",
      data = .data
    )
    .data <- compute(.data)
  }
  n_rows <- base_dim(.data)[[1L]]
  if (!is.na(n_rows)) {
    for (vec in vecs) {
      if (length(.subset2(vec, "value")) != n_rows) {
        mutate_vector_size_error(n_rows, vec, verb)
      }
    }
  }
  .data
}

# Internal: window-bearing mutate() dispatch (Phase 5, task W3)
#
# Called from mutate.tbl_gpu() whenever at least one dot's parsed IR
# contains a window-function call. Implements
# scratchpad/phase5_window_design.md section 1.3's AST emission sequence
# (pre-mutate -> ast_window per stage -> the verb's own node -> trailing
# select dropping temps), generalized to interleave per BATCH (see
# window_batches()/plan_mutate_window_batches() below) rather than emitting
# every stage before a single combined final ast_mutate: a later batch's
# window-call arguments may reference an EARLIER batch's own dot output by
# name (e.g. `mutate(a = cumsum(x), b = lag(a))` -- this is exactly what
# forces "b" into its own batch, per window_batches()'s chunking rule), which
# requires "a" to already be a REAL materialized column (not just a schema
# entry) by the time "b"'s own window stage runs -- so each batch's own dots
# must be materialized via their own ast_mutate node before the NEXT batch's
# stages are pushed. Section 1.3's pseudocode is the correct picture for the
# (overwhelmingly common) single-batch case; interleaving generalizes it
# correctly for the cross-batch case without changing behavior when there is
# only one batch.
#
# Two-pass structure (plan, then emit) is mandatory, not just tidy: emitting
# AST nodes via push_op() executes immediately in eager mode, so we cannot
# discover mid-emission that some spec isn't lowerable yet and "undo" partial
# GPU work -- every spec across every batch must be validated BEFORE any
# push_op() call (see plan_mutate_window_batches()/window_spec_lowerable(),
# R/lower.R). This is the "detect at plan time... never half-lower"
# requirement from the design doc.
#
# @param .data The tbl_gpu to compute on (with cur_group_id()'s helper
#   column, if this call substituted one)
# @param dots The user's ORIGINAL dots (before across() expansion and
#   cur_group_id() substitution) -- only used by the CPU fallback path,
#   which re-runs the real dplyr::mutate() call on `fallback_data`
# @param expressions parse_mutate_dots()'s result: one make_mutate_expr()
#   struct per dot, built from the RAW (window-containing) per-dot IR,
#   parsed against `orig_schema` with the usual left-to-right dot-visibility
#   schema threading. Used here only as the source of per-dot raw IR (via
#   `$ir`) -- and, unchanged, handed straight to mutate_keep_select_node()
#   for `.keep`/`.before`/`.after` accounting, exactly as the non-window
#   path does: `$output_col`/`$input_cols` (dot output names / the USER's
#   own referenced columns, e.g. "x" for `cumsum(x)`) are identical whether
#   or not the dot happens to contain a window call, so no separate
#   accounting is needed for `.keep="used"` to correctly count "x" as used
#   even though the actual GPU computation reads a `..win*..` temp column,
#   never "x" directly, once decomposed
# @param orig_schema,orig_names `.data`'s schema/names before this call
# @param orig_groups The EFFECTIVE group columns to window over -- Phase 5
#   task W6's `verb_groups`: `by_cols` when `.by=` was supplied,
#   `.data$groups` otherwise (mutate.tbl_gpu() already resolved this before
#   calling here). Threaded straight into every ast_window() stage's
#   group_cols argument below, and into mutate_keep_select_node()'s
#   always-keep set (an on-the-fly `.by=` column is always kept in the
#   output, exactly like a `group_by()` column, verified empirically)
# @param keep,before_quo,after_quo As in mutate.tbl_gpu()
# @param by_quo The `.by=` quosure, as captured by mutate.tbl_gpu()
#   (`rlang::enquo(.by)`) -- only used if this call's plan turns out
#   unlowerable and we must re-run the original `dplyr::mutate()` call on
#   the CPU (mutate_window_fallback()), so that fallback re-run honors
#   `.by=` too
# @param fallback_data The tbl_gpu as it was before cur_group_id()
#   substitution; the CPU fallback runs on it so no helper column leaks
# @param drop Staged across() temp columns, removed from the result
# @param dropped Columns set to `NULL` by a dot (and not re-added), removed
#   from the result
# @param fractional Columns built from a floored fractional Date constant:
#   warned about only if the call stays native (the CPU fallback's upload
#   warns itself)
# @param origin The user dot each parsed dot comes from (the `provenance` of
#   expand_across_dots()), for the label of a min()/max(na.rm = TRUE) warning
# @return A new tbl_gpu
# @keywords internal
mutate_window <- function(.data, dots, expressions, orig_schema, orig_names, orig_groups,
                           keep, before_quo, after_quo, by_quo, fallback_data = .data,
                           drop = character(), dropped = character(),
                           fractional = character(), minmax = NULL, origin = NULL) {
  exprs_raw <- stats::setNames(
    lapply(expressions, `[[`, "ir"),
    vapply(expressions, `[[`, character(1), "output_col")
  )

  plan <- tryCatch(
    plan_mutate_window_batches(exprs_raw, orig_schema),
    error = function(e) NULL
  )

  all_lowerable <- !is.null(plan) &&
    all(vapply(plan$all_specs, window_spec_lowerable, logical(1)))

  if (!all_lowerable) {
    return(mutate_window_fallback(fallback_data, dots, keep, before_quo, after_quo, by_quo))
  }

  # F80: a lazy table runs a call with an integer sum() now, as an eager one
  # does (the type of the column is the data's to decide; see below), and the
  # result goes back to lazy with nothing pending. With cur_group_id()'s helper
  # column on `.data`, the notice counts the user's steps and a CPU rerun
  # starts from the computed table without the helper (not from the lazy
  # input, which would run the user's plan again).
  if (identical(.subset2(.data, "exec_mode"), "lazy") &&
      any(vapply(plan$all_specs, window_spec_int_sum, logical(1)))) {
    same <- identical(fallback_data, .data)
    now <- plan_run_now(.data, "mutate", "an integer sum() (result type depends on the data)",
                        notice_data = fallback_data)
    return(plan_back_to_lazy(mutate_window(
      now, dots, expressions, orig_schema, orig_names, orig_groups, keep, before_quo, after_quo,
      by_quo,
      fallback_data = if (same) now else plan_now_columns(now, current_schema(fallback_data)$names),
      drop = drop, dropped = dropped, fractional = fractional, minmax = minmax, origin = origin
    )))
  }

  # (#74) min()/max(na.rm = TRUE) over a group with no value left warns, once
  # for the verb: the stage that holds those calls signals it when it runs
  narm <- narm_warn_plan(expressions, plan, dots, origin, !quo_is_null_fast(by_quo), minmax)
  if (isFALSE(narm)) {
    return(mutate_window_fallback(
      fallback_data, dots, keep, before_quo, after_quo, by_quo,
      reason = "a min()/max() with na.rm = TRUE whose warning the GPU plan can't name (several stages, or empty groups too)."
    ))
  }

  # (#267) dplyr keeps the input's groups for the whole call and regroups only
  # at the end. The window stages after a batch that reassigned a group column
  # would find the groups by name and see the new values, so such a call (more
  # than one batch) copies each reassigned key to a temporary column first,
  # groups every window stage by the copies and drops them in the final select.
  # (one batch: its stages all run before its assignments, nothing to do)
  reassigned <- orig_groups[orig_groups %in% names(exprs_raw)]
  win_groups <- orig_groups
  group_copies <- NULL
  if (length(reassigned) > 0L && length(plan$batch_plans) > 1L) {
    taken <- c(orig_schema$names, names(exprs_raw), mutate_window_plan_names(plan))
    group_copies <- character(length(reassigned))
    for (k in seq_along(reassigned)) {
      group_copies[[k]] <- unique_temp_name(paste0("..wingrp", k, ".."), taken)
      taken <- c(taken, group_copies[[k]])
    }
    names(group_copies) <- reassigned
    win_groups[match(reassigned, orig_groups)] <- group_copies
    # the min()/max(na.rm = TRUE) warning names its groups: with the user's names
    if (!is.null(narm)) {
      narm$group_labels <- orig_groups
    }
  }

  # F124: a lazy plan that cannot know its row count carries the warning of an
  # empty input in its first window node (it fires when that node runs on none)
  minmax_prep <- minmax_win_lazy_prep(minmax)

  # Each push is handed the schema the previous one produced, so none of them
  # re-derives it from the pending chain.
  no_columns <- FALSE
  # (a result that keeps no column is n x 0 with the input's count)
  chain <- function(data) {
    res <- push_chain(data, emit)
    if (no_columns) zero_column_result(res, "mutate") else res
  }
  emit <- function(result) {
    sch <- orig_schema
    if (!is.null(group_copies)) {
      copy_exprs <- lapply(names(group_copies), function(g) {
        make_mutate_expr(group_copies[[g]], ir_col(g), orig_schema)
      })
      result <- push_op(result, ast_mutate(input_node(result), copy_exprs),
                        input_schema = sch, carry = FALSE)
      sch <- .subset2(result, "schema")
    }
    for (batch_plan in plan$batch_plans) {
      for (stage in batch_plan$stages) {
        if (length(stage$pre) > 0) {
          result <- push_op(result, ast_mutate(input_node(result), stage$pre),
                            input_schema = sch, carry = FALSE)
          sch <- .subset2(result, "schema")
        }
        stage_narm <- if (!is.null(narm) && any(vapply(stage$specs, narm_minmax_spec, logical(1)))) narm
        result <- push_op(result, ast_window(input_node(result), stage$specs, win_groups,
                                             minmax_warn = minmax_prep, narm_warn = stage_narm),
                          input_schema = sch, carry = FALSE)
        minmax_prep <<- NULL
        sch <- .subset2(result, "schema")
      }
      result <- push_op(result, ast_mutate(input_node(result), batch_plan$expressions),
                        input_schema = sch, carry = FALSE)
      sch <- .subset2(result, "schema")
    }

    select_node <- mutate_keep_select_node(
      result, orig_names, orig_groups, expressions, keep, before_quo, after_quo,
      drop = drop, dropped = dropped, result_names = sch$names
    )
    if (identical(select_node, "zero_columns")) {
      no_columns <<- TRUE
    } else if (!is.null(select_node)) {
      result <- push_op(result, select_node, input_schema = sch, carry = FALSE)
    }
    result
  }

  # F42: an integer/logical window sum() is declared INT32, but dplyr returns a
  # double when a sum leaves the integer range (one overflowing group makes the
  # whole column double, and `sum(x) + 1L` follows). The eager schema is only
  # known after the fact, so such a call is rerun whole by dplyr; overflow is
  # rare, so the CPU path costs nothing in the common case. A lazy table with
  # such a sum is run as an eager one above (F80), so a lazy plan reaching here
  # holds no integer sum (a BOOL8 sum is the exception: it can only overflow
  # with 2^31 TRUE rows in a group, and raises `cuplyr_error_sum_overflow`).
  if (identical(.subset2(.data, "exec_mode"), "eager")) {
    # The CPU rerun's upload warns about fractional dates itself.
    return(retry_on_sum_overflow(
      function() {
        # The whole chain (window stages, mutates, trailing select) runs as one
        # execution and builds one table.
        result <- chain(.data)
        warn_fractional_dates(fractional)
        minmax_win_emit(minmax)
        result
      },
      function() mutate_window_fallback(
        fallback_data, dots, keep, before_quo, after_quo, by_quo,
        reason = "an integer sum() overflowed in a window call; dplyr widens only the overflowing groups."
      )
    ))
  }
  result <- chain(.data)
  warn_fractional_dates(fractional)
  minmax_win_emit(minmax)
  result
}

# Every column name a window plan introduces (the temporaries of its stages and
# the outputs of its mutates), for choosing a name that collides with none.
# @keywords internal
mutate_window_plan_names <- function(plan) {
  unlist(lapply(plan$batch_plans, function(bp) {
    c(unlist(lapply(bp$stages, function(st) {
      c(vapply(st$specs, function(sp) sp$output_col, character(1)),
        unlist(lapply(st$pre, `[[`, "output_col")))
    })), vapply(bp$expressions, `[[`, character(1), "output_col"))
  }), use.names = FALSE) %||% character()
}

# Internal: pure planning pass for mutate_window() -- no push_op()/GPU work
#
# Splits `exprs` into window_batches() and, for each batch in order, drives
# decompose_window_group() (R/window.R) to a fixed point, then builds that
# batch's OWN final expressions (make_mutate_expr() per dot, from the
# batch's window-free "post" IR) threading the schema across the batch's
# dots exactly as mutate()'s own non-window loop does (parse_mutate_dots()/
# update_schema_for_expr()) -- so a later dot in the SAME batch that plainly
# references an earlier dot's output (no window call of its own, e.g.
# `mutate(a = cumsum(x), c = a * 2)`) resolves correctly.
#
# `..win<k>..`/`..winarg<k>..` temp name counters (`win_n`/`winarg_n`) are
# threaded across batches (not reset per batch) so names stay sequential
# and collision-free across the whole plan, mirroring plan_window_stages()'s
# own single-call threading.
#
# @param exprs A named list of per-dot RAW (window-containing) IR, in
#   verb-call order (see window_batches()'s own docs for the naming
#   requirement)
# @param schema `.data`'s schema before any dot of this mutate() call
# @return `list(batch_plans, all_specs)`: `batch_plans` is a list (one per
#   batch, in order) of `list(stages = <window_spec()-bearing stage list,
#   from decompose_window_group()>, expressions = <list of
#   make_mutate_expr() structs, one per dot in this batch>)`; `all_specs` is
#   the flat list of every window_spec() produced across every stage of
#   every batch, for window_spec_lowerable() validation
# @keywords internal
plan_mutate_window_batches <- function(exprs, schema) {
  batches <- window_batches(exprs)

  schema_cursor <- schema
  win_n <- 0L
  winarg_n <- 0L
  batch_plans <- vector("list", length(batches))
  all_specs <- list()

  for (bi in seq_along(batches)) {
    batch_idx <- batches[[bi]]
    batch_exprs <- exprs[batch_idx]

    decomposed <- decompose_window_group(batch_exprs, schema_cursor, win_n, winarg_n)
    win_n <- decomposed$win_n
    winarg_n <- decomposed$winarg_n

    for (stage in decomposed$stages) {
      all_specs <- c(all_specs, stage$specs)
    }

    batch_schema <- decomposed$schema
    batch_expressions <- vector("list", length(batch_idx))
    for (k in seq_along(batch_idx)) {
      nm <- names(exprs)[batch_idx[k]]
      step <- make_mutate_expr(nm, decomposed$post[[k]], batch_schema)
      batch_expressions[[k]] <- step
      batch_schema <- update_schema_for_expr(batch_schema, step)
    }

    # F41: a window spec that IS a dot's whole value carries the dot's name, so
    # a fractional Date warning can name the output column.
    for (k in seq_along(batch_idx)) {
      post <- decomposed$post[[k]]
      if (!identical(post$kind, "col")) next
      for (si in seq_along(decomposed$stages)) {
        for (pi in seq_along(decomposed$stages[[si]]$specs)) {
          if (identical(decomposed$stages[[si]]$specs[[pi]]$output_col, post$name)) {
            decomposed$stages[[si]]$specs[[pi]]$label <- names(exprs)[batch_idx[k]]
          }
        }
      }
    }

    batch_plans[[bi]] <- list(stages = decomposed$stages, expressions = batch_expressions)
    schema_cursor <- batch_schema
  }

  list(batch_plans = batch_plans, all_specs = all_specs)
}

# Internal: CPU fallback for a window-bearing mutate() call whose plan isn't
# (yet) fully lowerable. As of Phase 5 task W4, every window kind (shift/
# rank/scan/agg) has C++ support (see window_spec_lowerable(), R/lower.R),
# so what reaches it is a window spec that is still unlowerable: today
# roll_median() (CPU-only, window_spec_lowerable() excludes it), including
# one under order_by()/with_order(). An order_by()/with_order()-wrapped
# agg-kind call, the other way a window spec used to become unlowerable, now
# returns NULL from the parser -- see ir_parse_with_order(), R/ir.R -- so the
# whole call runs on the CPU, which raises dplyr's own error. Re-injects
# `.by=` (Phase 5 task W6) so the CPU re-run
# honors on-the-fly grouping too, exactly as the real call would have.
#
# @param .data The original tbl_gpu
# @param dots The original (already rlang::enquos()'d) dots
# @param keep,before_quo,after_quo As in mutate.tbl_gpu()
# @param by_quo The `.by=` quosure, as captured by mutate.tbl_gpu()
# @return A new tbl_gpu (via gpu_fallback(), which also emits the
#   cuplyr_fallback_notify() notification)
# @keywords internal
mutate_window_fallback <- function(.data, dots, keep, before_quo, after_quo, by_quo,
                                   reason = "a window call in this mutate() has no GPU plan (its stages cannot be lowered).") {
  gpu_fallback("mutate", .data, function(tbl) {
    cpu_verb_call(dplyr::mutate(
      .data = tbl, !!!dots, .by = !!by_quo, .keep = keep,
      .before = !!before_quo, .after = !!after_quo
    ), "mutate")
  }, reason = reason)
}

# Internal: whole-call CPU fallback for a mutate() call whose dots contain
# a deferred across()-family shape (Phase 10; dots_need_fallback(),
# R/across.R) -- pick()-as-data-frame, cur_group()/cur_group_rows()/
# cur_data()/cur_data_all()/c_across(), a nested (non-top-level) across()/
# if_any()/if_all(), or `across(.unpack = TRUE)`. Mirrors
# mutate_window_fallback() exactly (re-runs the real dplyr::mutate() call
# with the ORIGINAL dots, before any Phase 10 substitution/expansion).
# @keywords internal
mutate_across_fallback <- function(.data, dots, keep, before_quo, after_quo, by_quo) {
  gpu_fallback("mutate", .data, function(tbl) {
    cpu_verb_call(dplyr::mutate(
      .data = tbl, !!!dots, .by = !!by_quo, .keep = keep,
      .before = !!before_quo, .after = !!after_quo
    ), "mutate")
  }, reason = fallback_failed_reason(dots, across_fallback_default))
}

# Internal: whole-call CPU fallback for a mutate() call with at least one dot
# whose shape the expression IR doesn't recognize at all (Phase 11, task L1
# -- the "universal expression-level CPU fallback"; see
# scratchpad/phase11_design.md). Mirrors mutate_window_fallback()/
# mutate_across_fallback() exactly (same re-injection pattern). The caller
# passes the table and the ORIGINAL dots from BEFORE across() expansion and
# cur_group_id() substitution, so dplyr evaluates across() and
# cur_group_id() itself and the helper column never appears in the result.
# `consts`/`provenance` (parse_mutate_dots()'s recorded values) are inlined
# by inline_evaluated_dots() so dot values aren't computed twice.
# This is what subsumes identity()/ifelse()/scale()/lengths()/
# toupper()/local-closure mutate dots -- and, more generally, ANY
# unrecognized shape, not just window/across-family ones.
# @keywords internal
mutate_expr_fallback <- function(.data, dots, keep, before_quo, after_quo, by_quo,
                                consts = NULL, provenance = NULL, detail = NULL,
                                reason = detail) {
  # (#72: the fold warnings of the dots whose value is inlined below stay)
  fold_warn_keep(consts)
  gpu_fallback("mutate", .data, function(tbl) {
    # Inlined here, where the row count is known (see inline_evaluated_dots()).
    dots <- inline_evaluated_dots(dots, consts, provenance, nrow(tbl))
    cpu_verb_call(dplyr::mutate(
      .data = tbl, !!!dots, .by = !!by_quo, .keep = keep,
      .before = !!before_quo, .after = !!after_quo
    ), "mutate")
  }, reason = reason)
}

# Parse mutate()/transmute()'s `...` dots into a list of mutate expression
# structures (see make_mutate_expr(), R/ast.R). Shared by both verbs: they
# differ only in what they do with the finished `expressions` list
# afterwards (mutate.tbl_gpu() computes a `.keep`/`.before`/`.after`
# column set; transmute.tbl_gpu() always keeps just the dot outputs, in dot
# order, plus any un-dotted group columns prepended).
#
# @param dots A list of quosures, as returned by rlang::enquos(...)
#   (NOT yet auto-named -- this function names unnamed dots itself)
# @param schema The schema to parse/type expressions against (before this
#   call's dots -- i.e. .data's current schema)
# @param verb Character, the verb name for auto_name_dots()'s warning and
#   the unrecognized-expression error message
# @param warn_unnamed Logical, `TRUE` to warn on unnamed dots (mutate()'s
#   existing behavior, see auto_name_dots()), `FALSE` to silently name them
#   from their deparsed text instead -- transmute() passes `FALSE`, matching
#   real `dplyr::transmute()` (verified empirically: dplyr never warns for
#   an unnamed transmute dot, not even a bare column reference, which is
#   transmute's single most common idiom, e.g. `transmute(df, a = x + 1, y)`)
# @param stop_on_unparseable Logical (Phase 11, task L1). `TRUE` (default):
#   the historical behavior -- a dot whose expression `ir_parse_quo()`
#   doesn't recognize at all (returns `NULL`, as opposed to throwing a
#   genuine parse error) is a hard `stop()`. `FALSE`: instead of stopping,
#   the WHOLE FUNCTION returns `NULL` immediately (abandoning whatever
#   dots have already been parsed) the moment such a dot is found --
#   `mutate.tbl_gpu()`/`transmute.tbl_gpu()` read this `NULL` as "route the
#   whole call to the CPU fallback" (`mutate_expr_fallback()`). Either way,
#   a genuinely THROWN error from `ir_parse_quo()` (e.g. "object ... not
#   found") is never caught here -- it always propagates, which is exactly
#   the "NULL-vs-throw trigger rule" scratchpad/phase11_design.md specifies:
#   an unrecognized *shape* falls back, a genuine user error stays fast.
#   With `stop_on_unparseable = FALSE`, the old hard `stop()` becomes
#   unreachable from any real mutate()/transmute() call (both callers pass
#   `FALSE`) -- kept only as a defensive, internal-only safety net.
# @param ungrouped `TRUE` for a call with no groups and no `.by`. Only then
#   are evaluated constants recorded in `evaluated`.
# @param evaluated Optional environment. Each column-free dot (scalar, vector
#   or NULL) this function evaluates in an ungrouped call
#   (see mutate_constant_value()) is stored in `evaluated$consts`, a list
#   keyed by the dot's position (as.character(i)), as list(value). When the
#   function returns `NULL` the caller hands those values to the CPU route
#   (inline_evaluated_dots()) so dplyr doesn't evaluate the dot a second time.
# @param provenance Optional `"provenance"` attribute of expand_across_dots()
#   for `dots`: which user dot each expanded dot came from, and whether it is
#   an across()/if_any()/if_all() expansion (see the reader rule below).
# @param minmax Optional window min()/max() state of the verb call
#   (minmax_win_open(), R/minmax-warn.R): the parsed dots' min()/max() calls are
#   recorded in it, and its `double` casts the root of a dot whose type depends
#   on an empty group to a double.
# @param collect_folds `FALSE` for a parse that repeats an earlier one of the same
#   call (a warning its folds raise was recorded by the first, #72).
#
# Evaluate-once and fractional Dates (F37). dplyr evaluates each dot once. A
# column-free dot is evaluated here (mutate_constant_value()) and becomes a
# literal, so the native path evaluates it once too. A fractional Date value
# can't be a TIMESTAMP_DAYS literal (ir_check_ts_lit()); it is built from its
# floored value instead, which is the column the CPU route would give after
# the upload floor, and its name is listed in the `"fractional_dates"`
# attribute: the caller raises `cuplyr_warning_fractional_date` once it has
# committed to the native path (warn_fractional_dates()). That only holds
# while nothing in the call sees the fraction, so a later dot that may read
# the column (expr_may_read_cols(); a bare copy `b = dd` copies the floored
# column and isn't a reader, its output is floored too) sends the call to
# the CPU, where dplyr computes it from the real value. The same goes for the
# output of a whole-value mean()/median() of a Date/POSIXct (rounded to the
# column type on the GPU, dplyr's is a double). Any expansion of a
# later user dot's across()/if_any()/if_all() counts as a reader (its `.cols`
# was resolved before this call's columns existed, so it can't be checked
# by name); expansions of the across() that floored the value don't. A
# fractional Date vector constant is floored by its upload (lower_mutate(),
# which warns itself) and follows the same reader rule. Known limit: on a
# zero-row table nothing is floored, but the native path still warns.
# Accepted limit: in a call that takes the CPU route for any reason, dplyr
# evaluates again what wasn't inlined -- column-free across() bodies (passed
# to dplyr as written, so it resolves `.cols` against the columns earlier
# dots create), constants of a grouped or `.by` call, and column-free
# sub-calls folded inside other dots (`runif(1)` in `x + runif(1)`).
# @return A list of expression structures, one per dot (or `NULL`, only
#   possible when `stop_on_unparseable = FALSE`, see above). Carries an extra
#   `"has_window"` attribute (Phase 5, task W3): `TRUE` iff any dot's parsed
#   IR contains a window-function call anywhere (`ir_has_window()`) --
#   `mutate.tbl_gpu()` reads this to decide whether to route the whole call
#   through `mutate_window()` instead of pushing `expressions` straight into
#   a single `ast_mutate()` node (which would later hit `ir_bind()`'s window
#   guard at lowering time). `transmute.tbl_gpu()` ignores the attribute --
#   window-function support inside `transmute()` is not yet wired (W3 scope
#   is `mutate()` only, per `scratchpad/phase5_window_design.md` section 8's
#   W3 row). Also carries `"fractional_dates"`: the output names whose
#   final value is a floored fractional Date constant (see above).
# @keywords internal
parse_mutate_dots <- function(dots, schema, verb, warn_unnamed = TRUE,
                               stop_on_unparseable = TRUE, vector_literals = FALSE,
                               ungrouped = FALSE, evaluated = NULL, provenance = NULL,
                               minmax = NULL, collect_folds = TRUE) {
  # (#72: a fold of this loop that warns is recorded for the verb's one
  # condition, R/fold-warn.R, which reads `i` (the dot) and `provenance` (the
  # user's dot of each) by name from this frame; a parse that only repeats a
  # first one does not)
  if (collect_folds) {
    fold_sink <- fold_warn_arm(environment())
    if (!is.null(fold_sink)) {
      on.exit(fold_sink$loop <- NULL, add = TRUE)
    }
  }
  # (the unnamed-expression warning waits until every dot ran: a dot that errors
  # is dplyr's error, with nothing said about its name first)
  # (all named, the common case: nothing to name or warn about)
  dot_nms <- names(dots)
  unnamed_dots <- NULL
  if (is.null(dot_nms) || anyNA(dot_nms) || !all(nzchar(dot_nms))) {
    unnamed_dots <- if (warn_unnamed) dots
    dots <- name_dots_silently(dots)
  }
  # F124: the verb's window min()/max() state (minmax_win_open()): its calls are
  # counted per dot, and with an empty group a dot whose type depends on the
  # data gets its root cast to the double dplyr gives it (minmax_dot_root()).

  # (#75) a call of many dots looks names and types up in hashes, not by scanning
  # (an output name that can't key an environment is not hashed either)
  if (length(dots) >= MUTATE_HASH_MIN && names_hashable(names(dots))) schema <- schema_hash_new(schema)
  # (the type counts of a hash a NULL dot dropped, while a rebuild is due)
  rehash <- NULL

  expressions <- list()
  has_window <- FALSE
  has_vec <- FALSE
  has_const_names <- FALSE
  dropped <- character()
  # dplyr places a new column where its name first appears, even when that
  # dot is `col = NULL` (and a later dot fills it in).
  dot_order <- names(dots)
  if (length(dot_order) > 1L) dot_order <- unique.default(dot_order)

  # Record the value of the column-free dot at position `j`, so the CPU route
  # inlines it instead of evaluating it again. Only for an ungrouped call
  # (dplyr evaluates a grouped call per group, so a value computed once would
  # change what the CPU route does). A vector is recorded too;
  # inline_evaluated_dots() skips one whose vec_size() can't match the data. A
  # name an earlier `col = NULL` dot removed is NULL in dplyr's mask,
  # but was read from the environment here: dplyr must evaluate such a dot.
  # (A dot that can see the mask without naming a column, `exists("x")`, is
  # never a constant: mutate_constant_value() says "none" for it.)
  record_const <- function(j, const, quo) {
    if (!is.null(evaluated) && ungrouped &&
        (const$kind %in% c("scalar", "vector") || (identical(const$kind, "null") && isTRUE(const$evaluated))) &&
        !any(all.vars(rlang::quo_get_expr(quo)) %in% dropped)) {
      evaluated$consts[[as.character(j)]] <- list(value = const$raw %||% const$value)
    }
  }

  # Names whose column holds a floored fractional Date constant, in order,
  # with the user dot each came from (`provenance`) and whether it is a
  # vector constant (floored, and warned, when lower_mutate() uploads it).
  frac <- character()
  frac_origin <- integer()
  frac_vec <- logical()
  forget_frac <- function(nm) {
    if (length(frac) == 0L) {
      return(invisible())
    }
    keep <- frac != nm
    frac <<- frac[keep]
    frac_origin <<- frac_origin[keep]
    frac_vec <<- frac_vec[keep]
  }
  # The user dot an expanded dot came from (read only when a floored value is
  # in play).
  origin_of <- function(i) if (is.null(provenance)) i else provenance$origin[i]
  # (F88: the user dot that goes to the CPU, and why: the parser's cause, or
  # `reason`; read by the caller's fallback, fallback_failed_reason())
  fail <- function(i, reason = fallback_cause_take()) {
    fallback_dot_failed(origin_of(i), reason)
    NULL
  }
  dot_names <- names(dots)

  # (#30: an error a dot raises is dplyr's `dplyr:::mutate_error`: the handler
  # reads the dot's index `i` from this frame, see R/mutate-errors.R)
  withCallingHandlers(for (i in seq_along(dots)) {
    fallback_dot_begin()
    new_name <- dot_names[i]
    expr <- dots[[i]]

    # A dot that may read a floored fractional Date column must see the
    # fraction: CPU route. Checked before evaluating anything of this dot.
    # An across()/if_any()/if_all() expansion resolved `.cols` against the
    # running schema, which doesn't know which names an earlier user dot
    # floored, so it may read one without naming it (dplyr would select it):
    # conservatively a reader.
    # Expansions of the across() that floored the value don't read it.
    copied <- NA_integer_
    if (length(frac) > 0) {
      origin <- origin_of(i)
      from_across <- !is.null(provenance) && provenance$kind[i] %in% c("across", "combined")
      e <- rlang::quo_get_expr(expr)
      if (is.symbol(e)) {
        copied <- match(as.character(e), frac)
      }
      if (is.na(copied) &&
          (expr_may_read_cols(e, frac) || (from_across && any(frac_origin != origin)))) {
        if (!stop_on_unparseable) {
          return(fail(i, "it reads a fractional Date value an earlier expression made, which the GPU holds floored."))
        }
        stop(verb, "() can't read a fractional Date value on the GPU.\n",
             "Expression: ", rlang::quo_text(expr), call. = FALSE)
      }
    }

    const <- mutate_constant_value(expr, schema)
    # (a dot that is not a constant records nothing)
    if (!identical(.subset2(const, "kind"), "none")) record_const(i, const, expr)

    # `col = NULL` (or a constant that evaluates to NULL) drops the column:
    # later dots no longer see it, and a later dot of the same name re-adds it.
    # An if_any()/if_all() over one column collapses to its bare predicate, so
    # a NULL there is not a dropped column but dplyr's error, which it raises.
    if (identical(const$kind, "null") && !is.null(provenance) &&
        identical(provenance$kind[i], "combined")) {
      if (!stop_on_unparseable) {
        return(fail(i, "an if_any()/if_all() predicate that is NULL; dplyr reports the error."))
      }
      stop(verb, "() can't use an if_any()/if_all() predicate that is NULL.\n",
           "Expression: ", rlang::quo_text(expr), call. = FALSE)
    }
    if (identical(const$kind, "null")) {
      dropped <- set_union(dropped, new_name)
      keep_idx <- schema$names != new_name
      if (!isTRUE(all(keep_idx))) {
        schema$names <- schema$names[keep_idx]
        schema$types <- schema$types[keep_idx]
        # (#75: positions moved; the hash is built again before the next dot
        # that isn't NULL, so a run of NULL dots costs one build)
        if (!is.null(.subset2(schema, ".hash"))) {
          rehash <- .subset2(schema, ".hash")[["tcount"]]
          schema$.hash <- NULL
        }
      }
      schema <- set_schema_factor_levels(schema, new_name, NULL)
      forget_frac(new_name)
      next
    }
    if (!is.null(rehash)) {
      schema <- schema_hash_new(schema, rehash)
      rehash <- NULL
    }

    floored <- NULL
    floored_vec <- FALSE
    if (identical(const$kind, "scalar")) {
      # Build the literal from the value already computed: evaluating the
      # dot again (ir_parse_quo()) would run RNG/side effects twice. A
      # fractional Date is built floored (see this function's docs).
      floored <- floor_fractional_date(const$value)
      ir <- tryCatch(
        {
          lit <- ir_lit_or_unsupported(floored %||% const$value)
          if (!is.null(lit)) {
            ir_check_ts_lit(lit)
            # A Period/Duration/difftime value is the CPU's (F48); the signal
            # must not reach make_mutate_expr()'s ir_infer_type().
            ir_check_timespan_lit(lit$value)
          }
          lit
        },
        cuplyr_timestamp_needs_cpu = function(e) {
          fallback_cause(fallback_type_text(e))
          NULL
        },
        cuplyr_type_needs_cpu = function(e) {
          fallback_cause(fallback_type_text(e))
          NULL
        }
      )
    } else if (identical(const$kind, "vector")) {
      if (!vector_literals || !const$supported) {
        if (!stop_on_unparseable) {
          return(fail(i, if (!const$supported) {
            "a vector constant of this type cannot be uploaded as a column."
          } else {
            "a vector constant is recycled per group (or per row) by dplyr."
          }))
        }
        stop(verb, "() can't use a vector literal here.\n",
             "Expression: ", rlang::quo_text(expr), call. = FALSE)
      }
      loss <- timestamp_vector_loss(const$value)
      ir <- ir_vec(const$value, gpu_type_from_r(const$value), expr, new_name, loss = loss)
      has_vec <- TRUE
      # a lossy Date/POSIXct vector (fractional, +-Inf, out of range) is
      # stored floored or NA, so a later reader needs dplyr's value: CPU route
      floored_vec <- loss$lossy
    } else if (identical(const$kind, "attributed")) {
      fallback_cause("a constant with names or attributes, which dplyr keeps on the column.")
      ir <- NULL
    } else if (identical(const$kind, "failed")) {
      fallback_cause(if (isTRUE(const$declined)) {
        ir_fold_declined_text
      } else {
        "evaluating it outside the data mask raised an error; dplyr runs it and reports."
      })
      ir <- NULL
    } else {
      # A vector constant nested inside a larger expression (`x + 1:5`) is
      # dplyr's elementwise job: CPU fallback.
      ir <- tryCatch(
        ir_parse_quo(expr, schema),
        cuplyr_vector_literal = function(e) {
          fallback_cause("a vector constant inside a larger expression is recycled by dplyr.")
          NULL
        }
      )
    }

    if (is.null(ir)) {
      if (!stop_on_unparseable) {
        # Phase 11, task L1: signal "route the whole call to the CPU
        # fallback" instead of erroring -- see this function's own
        # `stop_on_unparseable` docs.
        return(fail(i))
      }

      # Defensive, internal-only path (Phase 11, task L1): both real
      # callers (mutate.tbl_gpu()/transmute.tbl_gpu()) pass
      # `stop_on_unparseable = FALSE`, so this stop() is unreachable from
      # any dplyr-facing call -- kept only as a safety net for any future
      # internal caller that doesn't want the fallback behavior.
      stop(
        verb, "() only supports column copies, arithmetic (+, -, *, /, ^, ",
        "%%, %/%), comparisons (==, !=, <, <=, >, >=), logical operators ",
        "(&, |, !, xor), is.na(), between(), near(), %in%, sqrt()/log()/log2()/",
        "log10()/exp()/abs()/floor()/ceiling()/sin()/cos()/tan()/round(), ",
        "if_else()/case_when()/coalesce()/na_if()/case_match()/recode_values()/",
        "replace_values()/replace_when()/when_all()/when_any(), or window ",
        "functions (row_number()/lag()/lead()/cumsum()/cummax()/cummin()/",
        "cumprod()/cummean()/cumall()/cumany()/consecutive_id(), ",
        "min_rank()/dense_rank()/percent_rank()/cume_dist()/ntile(), ",
        "mean()/sum()/min()/max()/n()/sd()/var()/median()/n_distinct()/",
        "first()/last()/nth(), ",
        "order_by()/with_order(), roll_mean()/roll_sum()/roll_min()/",
        "roll_max()/roll_sd() (data.table::frollmean()/frollsum()/frollmin()/",
        "frollmax()/frollsd() also accepted, align=\"right\" only)) ",
        "(some named arguments of these are not yet supported -- see ",
        "?mutate.tbl_gpu).\n",
        "Expression: ", rlang::quo_text(expr),
        call. = FALSE
      )
    }

    # A factor outside the places F18's rule allows (ir_factor_rule(): bare
    # copy, is.na()/n_distinct(), identical-level comparison) needs dplyr's
    # labels, warnings and errors. Same CPU route as an unparseable dot.
    if (ir_factor_rule(ir, schema) == "cpu") {
      if (!stop_on_unparseable) {
        return(fail(i, "a factor in this expression needs its labels, which dplyr combines (the GPU holds codes)."))
      }
      stop(
        verb, "() can't use a factor in this expression on the GPU.\n",
        "Expression: ", rlang::quo_text(expr),
        call. = FALSE
      )
    }

    if (ir_has_window(ir)) {
      has_window <- TRUE
    }
    if (!is.null(minmax)) {
      ir <- minmax_dot_root(minmax, i, ir, schema)
      if (is.null(ir)) {
        if (!stop_on_unparseable) {
          return(fail(i, "a min()/max() that is a double when a group is empty, in an expression whose type the GPU can't follow."))
        }
        stop(verb, "() can't type this min()/max() expression on the GPU.\n",
             "Expression: ", rlang::quo_text(expr), call. = FALSE)
      }
    }

    step <- make_mutate_expr(new_name, ir, schema)
    step$dot <- i
    # a constant's names go with its column (R/col-attrs.R)
    if (!is.null(const$names)) {
      step$const_names <- const$names
      has_const_names <- TRUE
    }

    # The GPU holds a factor as bare INT32 codes, so only a bare copy of a
    # factor column can stay native (its levels follow it, see
    # propagate_factor_levels()). Any other factor-valued expression
    # (if_else()/coalesce()/case_when()/lag() over factors) would compute on
    # the codes and lose or mislabel the levels.
    if (identical(unname(step$output_type), "DICTIONARY32") && !identical(ir$kind, "col")) {
      if (!stop_on_unparseable) {
        return(fail(i, "a factor-valued expression needs dplyr's levels (the GPU holds codes)."))
      }
      stop(
        verb, "() can't compute a factor-valued expression on the GPU.\n",
        "Expression: ", rlang::quo_text(expr),
        call. = FALSE
      )
    }

    expressions[[length(expressions) + 1L]] <- step
    if (length(dropped) > 0L) {
      dropped <- set_diff(dropped, new_name)
    }
    copied_vec <- !is.na(copied) && frac_vec[copied]
    # F41: a native mean()/median() of a Date/POSIXct is rounded to the column
    # type (a fractional Date mean is floored, lower_window() warns), where
    # dplyr's value is a double. Same reader rule as a floored constant; the
    # warning comes from the window lowering, so it isn't in `fractional`.
    ts_mean <- identical(.subset2(ir, "kind"), "call") && .subset2(ir, "op") %in% c("mean", "median") &&
      unname(step$output_type) %in% c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS")
    forget_frac(new_name)
    if (!is.null(floored) || floored_vec || ts_mean || !is.na(copied)) {
      frac <- c(frac, new_name)
      frac_origin <- c(frac_origin, origin_of(i))
      frac_vec <- c(frac_vec, floored_vec || ts_mean || copied_vec)
    }

    # Update the running schema so subsequent dots see this dot's output.
    # (#75) A many-dot call's simple step is done here, without the call and
    # the c() of update_schema_for_expr(), which is the rule. The append still
    # copies `names`/`types` (the step's checked-int cell and the type memo
    # hold the schema it was typed against), a plain copy per dot.
    if (!is.null(.subset2(schema, ".hash")) && is.null(.subset2(schema, "factor_levels")) &&
          is.null(.subset2(schema, "tz")) &&
          !(unname(step$output_type) %in% c("TIMESTAMP_MICROSECONDS", "DICTIONARY32"))) {
      existing_idx <- ir_schema_pos(schema, step$output_col)
      if (!is.na(existing_idx)) {
        schema_hash_retype(schema, existing_idx, step$output_type)
        schema$types[[existing_idx]] <- unname(step$output_type)
      } else {
        n_cols <- length(.subset2(schema, "names")) + 1L
        schema$names[[n_cols]] <- step$output_col
        schema$types[[n_cols]] <- unname(step$output_type)
        schema_hash_append(schema, step$output_col, step$output_type)
      }
    } else {
      schema <- update_schema_for_expr(schema, step)
    }
  }, error = function(cnd) {
    # `&&`/`||` of a column: one value per call, so dplyr gives the result of a
    # length-one one and its own error for a vector. Its to evaluate, whole.
    if (!stop_on_unparseable && inherits(cnd, "cuplyr_error_short_circuit")) {
      rlang::return_from(parent.env(environment()), fail(i, "`&&`/`||` of a column is evaluated by dplyr."))
    }
    mutate_dot_error(cnd, i, "eval", provenance, dot_names, verb)
  })

  if (!is.null(unnamed_dots)) {
    auto_name_dots(unnamed_dots, verb)
  }
  attr(expressions, "has_window") <- has_window
  attr(expressions, "has_vec") <- has_vec
  if (has_const_names) attr(expressions, "const_names") <- TRUE
  attr(expressions, "dropped") <- dropped
  attr(expressions, "dot_order") <- dot_order
  attr(expressions, "fractional_dates") <- frac[!frac_vec]
  expressions
}

# Classify a mutate()/transmute() dot that reads no column: `kind` is
# "null" (the dot is, or evaluates to, NULL), "vector" (an atomic vector of
# length != 1; `supported` says whether it can be uploaded as a column),
# "failed" (a call whose evaluation raised, with every name in it bound),
# "scalar" (an evaluated call/symbol with a length-1 atomic value, returned
# as `value` so the caller doesn't evaluate the dot a second time; a "null"
# also says, in `evaluated`, whether evaluating the dot was needed), or
# "none" (everything else). Evaluated in R, in the dot's environment,
# with an empty data mask so `.env` works. A call that needs the mask
# (`n()`, `ntile(n = 2)`, `exists("x")`) is "none" without being evaluated; so
# is a symbol or a call with an unbound name, which the parser reports.
# @keywords internal
mutate_constant_value <- function(quo, schema) {
  none <- list(kind = "none")
  # (F110) a call that provably reads a column is not a constant
  if (quo_reads_column_fast(quo, schema)) {
    return(none)
  }
  expr <- rlang::quo_get_expr(quo)
  if (is.null(expr)) {
    return(list(kind = "null"))
  }

  if (is.symbol(expr) || is.call(expr)) {
    if (expr_has_column_ref(expr, schema) || expr_has_mask_only_call(expr) ||
          expr_reaches_mask(expr, schema)) {
      return(none)
    }
    got <- ir_fold_eval(rlang::eval_tidy(quo, data = list()), pure = ir_const_pure(quo))
    # (F83: a call that warned, with the dots screened, is dplyr's, as a failed fold is)
    if (!is.null(got$declined)) {
      return(list(kind = "failed", declined = TRUE))
    }
    if (is.null(got)) {
      # A call that raised is dplyr's to run (only it can wrap the error, and
      # the failure out here is no proof it fails inside the mask). The parser
      # would fold it a second time, so the caller skips it. A bare symbol
      # keeps the parser's own error.
      # An unbound name in it is the typo error the parser raises natively.
      # (`$`/`@` operands and `pkg::` names are not variables here)
      bound <- is.call(expr) &&
        !expr_has_unbound_symbol(expr, rlang::quo_get_env(quo), schema)
      return(if (bound) list(kind = "failed") else none)
    }
    value <- got$value
    ran <- TRUE
  } else {
    value <- expr
    ran <- FALSE
  }

  if (is.null(value)) {
    return(list(kind = "null", evaluated = ran))
  }
  if (!is.atomic(value)) {
    return(none)
  }
  # Names stay on the column (the entry follows the table, R/col-attrs.R) and so
  # do other attributes, which the GPU can't hold: dplyr's (#21)
  nms <- if (ran) names(value)
  if (ran && col_value_has_attrs(value)) {
    return(list(kind = "attributed"))
  }
  if (!is.null(nms)) {
    # (one name repeated needs a name that exists)
    if (length(value) == 1L && is.na(nms)) return(list(kind = "attributed"))
    value_raw <- value
    value <- unname(value)
  }
  if (length(value) == 1L) {
    # A bare literal (no evaluation happened) takes the ordinary parse path.
    return(if (ran) list(kind = "scalar", value = value, raw = if (!is.null(nms)) value_raw, names = nms) else none)
  }

  supported <- (is.logical(value) || is.integer(value) || is.double(value) || is.character(value)) &&
    (!is.object(value) || identical(class(value), "Date")) &&
    is.null(dim(value))
  # `value` is unnamed for ir_vec(); `raw` keeps the names a CPU-route
  # recorded constant (record_const()) must still carry (`names(v)`).
  list(kind = "vector", value = if (supported) unname(value) else value,
       raw = if (!is.null(nms)) value_raw else value, supported = supported, names = nms)
}

# The CPU route must not evaluate again a column-free dot that
# parse_mutate_dots() already evaluated (RNG, counters, side effects).
# `dots` are the user's dots from before across() expansion; `consts` holds
# the values recorded per EXPANDED dot position, and `provenance` (see
# expand_across_dots()) says which original dot each expanded dot came from.
# A dot passed through unchanged ("dot") whose value was recorded is
# replaced by that value, under the name dplyr gives the original
# expression. Everything else stays as written for dplyr; in particular an
# across() dot, which dplyr resolves against the columns earlier dots
# create (its column-free bodies run again there, see parse_mutate_dots()).
# A recorded non-NULL value is inlined only if its vctrs::vec_size() is 1 or
# `n` (dplyr's own constant size rule): otherwise dplyr's size error would
# name the value ("<date>") instead of the user's expression, so the dot
# stays as written (and is evaluated again before the error). NULL is always
# inlined (dplyr doesn't size-check it). A value vec_size() errors on stays
# as written.
# @param dots list of quosures (user dots, before expansion)
# @param consts named list keyed by expanded-dot position, each list(value), or NULL
# @param provenance the `"provenance"` attribute of expand_across_dots()
# @param n row count of the data the CPU route runs on
# @keywords internal
inline_evaluated_dots <- function(dots, consts, provenance, n) {
  if (length(consts) == 0) {
    return(dots)
  }
  dot_names <- names(dots)
  if (is.null(dot_names)) {
    dot_names <- rep("", length(dots))
  }
  for (d in seq_along(dots)) {
    idx <- which(provenance$origin == d)
    if (length(idx) != 1L || !identical(provenance$kind[idx], "dot") ||
        !(as.character(idx) %in% names(consts))) {
      next
    }
    value <- consts[[as.character(idx)]]$value
    if (!is.null(value)) {
      size <- tryCatch(vctrs::vec_size(value), error = function(e) NA_integer_)
      if (!size %in% c(1L, n)) {
        next
      }
    }
    quo <- dots[[d]]
    if (is.na(dot_names[d]) || dot_names[d] == "") {
      # dplyr's own rule for an unnamed dot
      dot_names[d] <- dot_label(quo)
    }
    dots[[d]] <- rlang::new_quosure(value, rlang::quo_get_env(quo))
  }
  names(dots) <- dot_names
  dots
}

# The floored value of a column-free Date constant that isn't a whole day,
# or NULL for anything else. Floored like the upload (date_to_gpu()):
# -0.5 -> -1. Non-finite or out-of-int32 values keep going to the CPU.
# @keywords internal
floor_fractional_date <- function(value) {
  if (!inherits(value, "Date") || length(value) != 1L) {
    return(NULL)
  }
  v <- as.double(unclass(value))
  if (!is.finite(v) || v == floor(v) || abs(floor(v)) > .Machine$integer.max) {
    return(NULL)
  }
  structure(floor(v), class = "Date")
}

# TRUE iff dot expression `expr` may read a column named in `cols` when
# dplyr evaluates it. Syntactic and conservative: the names as symbols
# anywhere (also under `.env$`), the `.data` pronoun, or a call that can
# reach a mask column without naming it (expr_reaches_mask()). A top-level
# across()/if_any()/if_all() dot is already expanded when this runs (its
# `.cols` resolved against the pre-call columns, so the expansion never
# names a column an earlier dot of the call creates): parse_mutate_dots()
# treats those expansions as readers through their provenance instead.
# Not detected: a user function that calls pick()/cur_data() itself.
# @keywords internal
expr_may_read_cols <- function(expr, cols) {
  any(all.vars(expr) %in% c(cols, ".data")) || expr_reaches_mask(expr)
}

# The functions expr_reaches_mask() looks for. parse(), str2lang() and
# str2expression() are not among them: they only build language objects, and
# what evaluates one (eval(), do.call(), exec()...) is. match.fun() is: it can
# hand back exists() or get(), which read the calling frame, the mask, when the
# result is called in the dot (`match.fun("exists")("x")`).
mask_wide_fns <- c(
  "pick", "across", "c_across", "if_any", "if_all", "cur_data", "cur_data_all",
  "cur_group", "get", "get0", "mget", "exists", "dynGet", "eval", "evalq",
  "eval_tidy", "eval_bare", "environment", "current_env", "caller_env",
  "parent.frame", "sys.frame", "sys.frames", "sys.function",
  "as.environment", "ls", "objects", "do.call", "exec", "match.fun"
)

# The function name the head of call `e` reads as: call_head_name(), and also
# `pkg:::fn`, which call_head_name() leaves alone for its other callers.
# @keywords internal
mask_call_head_name <- function(e) {
  head <- e[[1L]]
  if (is.call(head) && length(head) == 3L && identical(head[[1L]], as.name(":::")) &&
      is.symbol(head[[3L]])) {
    return(as.character(head[[3L]]))
  }
  call_head_name(e)
}

# `get("thr")`, `get0("thr")` and `exists("thr")`, given the running schema: one
# unnamed string literal and no other argument, naming something that is not a
# column of the schema (nor a mask binding such as `.data`, `.env`). dplyr
# looks the name up in the mask first, so it finds the environment's value:
# the call reaches no mask column and folds like any column-free call. Without
# a schema (the callers that don't know the running columns) the answer is
# FALSE, the conservative one.
# @keywords internal
is_env_lookup_of_non_column <- function(e, head, schema) {
  if (is.null(schema) || !head %in% c("get", "get0", "exists") || length(e) != 2L ||
      !is.null(names(e)) && any(nzchar(names(e)))) {
    return(FALSE)
  }
  name <- e[[2L]]
  is.character(name) && length(name) == 1L && !is.na(name) && nzchar(name) &&
    !startsWith(name, ".") && !name %in% schema$names
}

# TRUE iff `expr` calls something that can reach dplyr's data mask without
# naming a column as a symbol: pick(), a nested across() and friends,
# cur_data(), get()/mget()/exists(), eval(), environment()... Such a dot's
# value depends on the mask, so it can't be computed outside it either.
# (`local()`, `with()` and `within()` are not: their body sees the mask as
# plain symbols, which the column tests find, and any of these calls inside it
# is found by the walk.)
# Syntactic: only a call spelled with one of these names counts (bare, `::` or
# `:::`). Not detected: an alias (`ex <- exists; ex("x")`), a function passed
# as a value, and a user function that makes such a call itself; those still
# run without a mask wherever a column-free piece is evaluated.
# @keywords internal
expr_reaches_mask <- function(expr, schema = NULL) {
  # (all.names() is a C walk over every symbol, call heads and embedded
  # quosures included, so a dot with none of the names costs no R-level walk)
  if (rlang::is_missing(expr) || !is.call(expr) || !any(all.names(expr) %in% mask_wide_fns)) {
    return(FALSE)
  }
  walk <- function(e) {
    if (rlang::is_missing(e) || !is.call(e)) {
      return(FALSE)
    }
    head <- mask_call_head_name(e)
    if (!is.null(head) && head %in% mask_wide_fns) {
      return(!is_env_lookup_of_non_column(e, head, schema))
    }
    for (part in as.list(e)) {
      if (walk(part)) {
        return(TRUE)
      }
    }
    FALSE
  }
  walk(expr)
}

# TRUE iff `expr` calls a function that only works inside dplyr's data mask
# (n(), zero-arg row_number(), cur_*(), pick(), across()...). Such a dot
# can't be pre-evaluated out here: evaluation would run its column-free
# sub-calls (`runif(1)` in `runif(1) + n()`) and then fail on the mask-only
# call, and ir_parse_quo() would run them a second time. A user function
# that calls n() internally is not detected (it double-evaluates as before).
# @keywords internal
expr_has_mask_only_call <- function(expr) {
  zero_arg <- c("n", "row_number", "cur_group_id", "cur_group_rows", "cur_column",
                "cur_group", "cur_data", "cur_data_all")
  any_arg <- c("pick", "across", "c_across", "if_any", "if_all")
  if (rlang::is_quosure(expr)) {
    return(expr_has_mask_only_call(rlang::quo_get_expr(expr)))
  }
  if (rlang::is_missing(expr) || !is.call(expr)) {
    return(FALSE)
  }
  head <- call_head_name(expr)
  if (!is.null(head) && ((head %in% zero_arg && length(expr) == 1L) || head %in% any_arg)) {
    return(TRUE)
  }
  # ntile() without an `x` (`ntile(n = 2)`) ranks row_number(), its default
  if (identical(head, "ntile") &&
      (length(expr) == 1L || (!is.null(names(expr)) && !any(names(expr)[-1L] %in% c("", "x"))))) {
    return(TRUE)
  }
  parts <- as.list(expr)[-1]
  for (i in seq_along(parts)) {
    # an empty subscript slot (`m[, 1]`) is the missing-argument sentinel:
    # reading it into a variable and forcing it errors
    if (rlang::is_missing(parts[[i]])) {
      next
    }
    if (expr_has_mask_only_call(parts[[i]])) {
      return(TRUE)
    }
  }
  FALSE
}

# dplyr refuses to drop a grouping column of a grouped table (`.by` allows it).
# @keywords internal
check_droppable_groups <- function(dropped, groups) {
  if (length(dropped) == 0L) {
    return(invisible(NULL))
  }
  bad <- set_intersect(dropped, groups)
  if (length(bad) > 0) {
    stop("Can't drop grouping column", if (length(bad) > 1) "s", " ",
         paste0("`", bad, "`", collapse = ", "), " with NULL.", call. = FALSE)
  }
  invisible(NULL)
}

# Fill in unnamed dots' names from their deparsed expression text, with no
# warning -- the silent counterpart to auto_name_dots() (R/execute.R), used
# by parse_mutate_dots(warn_unnamed = FALSE) for transmute().
# @keywords internal
name_dots_silently <- function(dots) {
  dot_names <- names(dots)
  if (is.null(dot_names)) {
    dot_names <- rep("", length(dots))
  }

  for (i in seq_along(dots)) {
    if (is.na(dot_names[i]) || dot_names[i] == "") {
      dot_names[i] <- dot_label(dots[[i]])
    }
  }

  names(dots) <- dot_names
  dots
}

# Build the ast_select node (if any) implementing mutate()'s `.keep`/
# `.before`/`.after` controls, per the empirically-verified rule (see
# mutate.tbl_gpu()'s roxygen "`.keep` semantics" section):
#
#   - Columns created or modified by any dot (`expr$output_col`, whether a
#     brand new name or an existing one being replaced), and every group
#     column, are ALWAYS kept.
#   - `.keep` controls which *other* original columns additionally survive
#     ("all" = all of them, "used" = ones referenced as an input to any
#     dot's expression, "unused" = the complement of "used", "none" =
#     none).
#   - Column order: original columns keep their original relative
#     position; genuinely new columns are appended at the end (or moved
#     via `.before`/`.after`, using the same tidyselect machinery as
#     relocate.tbl_gpu()); the final kept set is filtered down from that
#     ordered list, preserving relative order.
#
# @param result The tbl_gpu AFTER the mutate node has been pushed (or
#   .data unchanged if there were no expressions)
# @param orig_names Character vector, .data's column names BEFORE this
#   mutate() call
# @param orig_groups Character vector, .data's group columns
# @param expressions The finished expressions list (see parse_mutate_dots())
# @param keep One of "all"/"used"/"unused"/"none"
# @param before_quo,after_quo Quosures for `.before`/`.after` (already
#   checked not to be BOTH non-NULL)
# @param drop Temp columns (staged across() expansions) the result must not
#   keep: they are not new columns, but their inputs still count as used
# @param dropped Columns a dot set to `NULL` (and no later dot re-added)
# @return An ast_select node to stack on `result` via push_op(), the string
#   `"zero_columns"` when no column is kept, or `NULL`
#   if no select node is needed (the "all", no `.before`/`.after` case is
#   always a pure identity and is skipped to avoid an unnecessary AST node)
# @keywords internal
mutate_keep_select_node <- function(result, orig_names, orig_groups,
                                     expressions, keep, before_quo, after_quo,
                                     drop = character(), dropped = character(),
                                     result_names = current_schema(result)$names) {
  touched_cols <- unique(vapply(expressions, `[[`, character(1), "output_col"))
  new_cols <- touched_cols[!touched_cols %in% c(orig_names, drop, dropped)]
  # New columns sit where their name first appeared among the dots, which
  # includes a `col = NULL` dot that a later dot re-fills.
  dot_order <- attr(expressions, "dot_order")
  if (!is.null(dot_order)) {
    new_cols <- dot_order[dot_order %in% new_cols]
  }
  existing_touched <- touched_cols[touched_cols %in% orig_names]
  input_cols_union <- unique(unlist(lapply(expressions, `[[`, "input_cols")))

  mode_extra <- switch(keep,
    all = orig_names,
    used = input_cols_union,
    unused = set_diff(orig_names, input_cols_union),
    none = character()
  )

  always_kept <- set_union(orig_groups, existing_touched)
  kept_orig_names <- orig_names[orig_names %in% set_union(always_kept, mode_extra)]

  full_names <- result_names
  full_names <- c(full_names[!full_names %in% new_cols], new_cols)

  if (!quo_is_null_fast(before_quo) || !quo_is_null_fast(after_quo)) {
    # dplyr relocates whenever either is given, also with no new column
    # (`relocate(out, all_of(<new>), .before =, .after =)`): a column that
    # doesn't exist is an error then, and so are both arguments. Both are
    # relocate()'s own errors, unwrapped.
    if (!quo_is_null_fast(before_quo) && !quo_is_null_fast(after_quo)) {
      rlang::abort("Can't supply both `.before` and `.after`.", call = call("relocate"))
    }
    # A column dropped by `col = NULL` is already gone for .before/.after.
    full_names <- full_names[!full_names %in% dropped]
    name_vec <- stats::setNames(full_names, full_names)
    loc <- eval_relocate_dplyr(
      expr = rlang::expr(c(!!!rlang::syms(new_cols))), data = name_vec,
      before = before_quo, after = after_quo,
      before_arg = ".before", after_arg = ".after",
      error_call = call("relocate")
    )
    full_names <- full_names[loc]
  }

  final_order <- full_names[full_names %in% set_union(kept_orig_names, new_cols)]
  final_order <- final_order[!final_order %in% dropped]
  if (length(final_order) == 0L) {
    # nothing is kept (every column set to NULL, or `.keep` leaving none): the
    # caller builds the n x 0 result with zero_column_result()
    return("zero_columns")
  }

  if (identical(final_order, result_names)) {
    return(NULL)
  }

  ast_select(input_node(result), final_order)
}

# TRUE unless mutate_keep_select_node() is certain to find nothing to select:
# `.keep = "all"` with no `.before`/`.after`, no staged temp and no dropped
# column keeps every original column where it is, and the new columns land at
# the end in the order the dots introduced them, which is the order the mutate
# node appends them in; the one exception is a `col = NULL` dot that a later dot
# re-fills (dplyr puts the column where its NAME first appeared). `helper`: the
# input carries a cur_group_id() helper column, which the select drops.
# @keywords internal
mutate_needs_select <- function(orig_names, expressions, keep, before_quo, after_quo,
                                drop, dropped, helper = FALSE) {
  if (helper || !identical(keep, "all") || length(drop) > 0L || length(dropped) > 0L ||
      !quo_is_null_fast(before_quo) || !quo_is_null_fast(after_quo)) {
    return(TRUE)
  }
  dot_order <- attr(expressions, "dot_order")
  # (one output name, or none: its position among the new columns is moot)
  if (length(expressions) <= 1L && length(dot_order) <= 1L) {
    return(FALSE)
  }
  touched <- unique(vapply(expressions, `[[`, character(1), "output_col"))
  new_cols <- touched[!touched %in% orig_names]
  !is.null(dot_order) && !identical(dot_order[dot_order %in% new_cols], new_cols)
}

# Update the running schema after adding a mutate expression: a replacement
# keeps its existing position and just gets a new type; a new output column
# is appended. Shared by mutate.tbl_gpu()'s per-dot loop and (independently)
# by node_schema.ast_mutate() (R/ast.R), which recomputes the same result
# from a finished `expressions` list.
#
# @param schema List with names/types
# @param expr A mutate expression structure (see make_mutate_expr())
# @return Updated schema
# @keywords internal
update_schema_for_expr <- function(schema, expr) {
  # Nothing to carry (no factor levels, no zones) and an output that is neither
  # a factor nor a POSIXct: only the name and type change.
  if (is.null(schema$factor_levels) && is.null(schema$tz) &&
      !(unname(expr$output_type) %in% c("TIMESTAMP_MICROSECONDS", "DICTIONARY32"))) {
    hashed <- !is.null(.subset2(schema, ".hash"))
    existing_idx <- if (hashed) ir_schema_pos(schema, expr$output_col) else match(expr$output_col, schema$names)
    if (!is.na(existing_idx)) {
      if (hashed) schema_hash_retype(schema, existing_idx, expr$output_type)
      schema$types[existing_idx] <- expr$output_type
    } else {
      schema$names <- c(schema$names, expr$output_col)
      schema$types <- c(schema$types, expr$output_type)
      if (hashed) schema_hash_append(schema, expr$output_col, expr$output_type)
    }
    return(schema)
  }

  # The output name's levels, read BEFORE writing (`f = f` is its own
  # source). ir_factor_rule() reads these for the dots that follow.
  schema <- set_schema_factor_levels(
    schema, expr$output_col, mutate_output_levels(schema$factor_levels, expr)
  )

  # F32: a POSIXct output takes the zone of its expression (read before the
  # output name is overwritten, `t = t + 1` is its own source); anything else
  # has no zone.
  zone <- if (identical(unname(expr$output_type), "TIMESTAMP_MICROSECONDS")) {
    ir_infer_tz(expr$ir, schema)
  } else {
    "UTC"
  }

  existing_idx <- ir_schema_pos(schema, expr$output_col)

  if (!is.na(existing_idx)) {
    schema_hash_retype(schema, existing_idx, expr$output_type)
    schema$types[existing_idx] <- expr$output_type
  } else {
    schema$names <- c(schema$names, expr$output_col)
    schema$types <- c(schema$types, expr$output_type)
    schema_hash_append(schema, expr$output_col, expr$output_type)
  }

  set_schema_tz(schema, expr$output_col, zone)
}

# The factor levels one mutate output takes: a bare copy of a factor column
# takes its source's levels; anything else (including a copy whose source
# has no recorded levels) is not a known factor, so the output name's old
# entry must go (NULL). The one rule for update_schema_for_expr() and
# propagate_factor_levels()'s mutate branch.
# @param factor_levels The running `factor_levels` list (before this output)
# @param expr A mutate expression (output_col, output_type, ir)
# @keywords internal
mutate_output_levels <- function(factor_levels, expr) {
  if (identical(unname(expr$output_type), "DICTIONARY32") && identical(expr$ir$kind, "col")) {
    factor_levels[[expr$ir$name]]
  } else {
    NULL
  }
}

# Set (or, with NULL, drop) one column's entry in a running schema's
# `factor_levels`, leaving no empty list behind.
# @keywords internal
set_schema_factor_levels <- function(schema, name, levels) {
  fl <- schema$factor_levels %||% list()
  fl[[name]] <- levels
  schema$factor_levels <- if (length(fl) == 0L) NULL else fl
  schema
}

# dplyr's transmute.data.frame() starts with check_transmute_args(...), which
# rejects mutate()'s `.keep`, `.before` and `.after`, in that order, by the
# names written in the call (one spliced with `!!!` is a column there). The
# same check at entry, forcing no dot: native transmute would make a column of
# them, and the CPU route's direct splice hides the names from dplyr's own
# check (the splice rule after pronoun_call_name(), R/ir.R).
# @keywords internal
check_transmute_dots <- function(..., .keep, .before, .after, error_call = rlang::caller_env()) {
  if (!missing(.keep)) {
    rlang::abort("The `.keep` argument is not supported.", call = error_call)
  }
  if (!missing(.before)) {
    rlang::abort("The `.before` argument is not supported.", call = error_call)
  }
  if (!missing(.after)) {
    rlang::abort("The `.after` argument is not supported.", call = error_call)
  }
  invisible()
}

#' Create a new GPU table with only the specified columns
#'
#' Computes new columns (or replaces existing ones) from expressions, like
#' [mutate.tbl_gpu()], but keeps only the columns named or created by `...`
#' (plus grouping columns), as `dplyr::transmute()` does. dplyr supersedes
#' `transmute()` in favor of `mutate(.keep = "none")`; it still works here,
#' and its column order differs from `mutate(.keep = "none")`'s (see
#' "Details" below).
#'
#' @param .data A `tbl_gpu` object created by [tbl_gpu()].
#' @param ... Name-value pairs of expressions, exactly as for
#'   [mutate.tbl_gpu()]. A bare column name (`transmute(df, x)`) keeps that
#'   column.
#'
#' @return A `tbl_gpu` object with only the columns `...` names/creates,
#'   plus any group columns not otherwise mentioned.
#'
#' @details
#' As in dplyr, and unlike `mutate()` (which keeps existing columns where
#' they are and appends new ones at the end, see [mutate.tbl_gpu()]),
#' `transmute()`'s output order is the order of the dots, whether a dot is a
#' bare existing column or a new expression. Grouping columns not mentioned
#' in `...` come first (in `group_vars()` order); a grouping column that is
#' mentioned in `...` takes its dot's position instead.
#'
#' @export
#' @importFrom dplyr transmute
#'
#' @examplesIf has_gpu()
#' library(dplyr)
#' gpu_mtcars <- tbl_gpu(mtcars)
#'
#' result <- gpu_mtcars |>
#'   transmute(kpl = mpg * 0.425, cyl) |>
#'   collect()
transmute.tbl_gpu <- function(.data, ...) {
  check_transmute_dots(...)
  p <- sys.parent()
  inform_colwise_grouped(.data, "transmute", if (p > 0L) sys.function(p))
  check_unique_input_names(.data)
  # enquos(), not quos(): dplyr's transmute() captures its dots with enquos()
  # (check_transmute_args()), so a dot named like one of its arguments
  # (`.homonyms`, ...) binds to that argument here too.
  dots <- rlang::enquos(...)

  # (F88: the reasons this call's dots record for a CPU fallback, call-scoped)
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  fold_warn_begin()
  if (is_rowwise_gpu(.data)) {
    # as mutate_rowwise(): rewrite the row aggregates, attempt the native path,
    # else the whole call in dplyr
    cpu <- function(detail = NULL) {
      gpu_fallback("transmute", .data, function(tbl) {
        cpu_verb_call(dplyr::transmute(.data = tbl, !!!dots), "transmute")
      }, reason = detail)
    }
    # F77: a function of the user's with a native op's name runs in dplyr
    shadowed <- shadow_screen_text(dots)
    if (!is.null(shadowed)) {
      return(cpu(shadowed))
    }
    # (#72: as mutate_rowwise(), a fold that warns is given up for dplyr's)
    fallback_mark_screened()
    exact <- rowwise_exact_sums(.data, dots, TRUE, "transmute")
    if (!is.null(exact$now)) {
      return(plan_back_to_lazy(transmute.tbl_gpu(exact$now, !!!dots)))
    }
    rw <- if (exact$rewritten) {
      exact$rw
    } else if (length(dots) > 0L || length(.subset2(.data, "groups")) > 0L) {
      rowwise_rewrite_dots(.data, dots)
    }
    if (is.null(rw)) {
      return(rowwise_rerun(cpu, dots))
    }
    res <- rowwise_attempt(function() transmute_run(.data, rw, rowwise = TRUE))
    return(if (is.null(res)) rowwise_rerun(cpu, dots) else rowwise_column_order(res))
  }
  res <- transmute_run(.data, dots)
  fold_warn_signal("transmute", sys.nframe())
  res
}

# transmute.tbl_gpu()'s body on captured dots; `rowwise = TRUE` as in
# mutate_run(): the rowwise vars are the columns kept in front, not groups.
transmute_run <- function(.data, dots, rowwise = FALSE) {
  orig_dots <- dots
  # the groups every window/cur_group/vector-literal decision is made over
  eff_groups <- if (rowwise) character() else .subset2(.data, "groups")

  if (length(dots) > 0L && is_zero_column_with_rows(.data)) {
    return(gpu_fallback("transmute", .data, function(tbl) {
      cpu_verb_call(dplyr::transmute(.data = tbl, !!!dots), "transmute")
    }, reason = "the table has no columns but has rows."))
  }

  # No expressions on an ungrouped table: every column goes (n x 0 result).
  if (length(dots) == 0L && length(.subset2(.data, "groups")) == 0L) {
    return(zero_column_result(.data, "transmute"))
  }

  # F77: as mutate_run(): a shadowed head runs the whole call in dplyr.
  # (A rowwise call was screened by transmute.tbl_gpu(); its dots are rewritten.)
  if (!rowwise) {
    shadowed <- shadow_screen_text(dots)
    if (!is.null(shadowed)) {
      return(gpu_fallback("transmute", .data, function(tbl) {
        cpu_verb_call(dplyr::transmute(.data = tbl, !!!dots), "transmute")
      }, reason = shadowed))
    }
  }

  # F75: as mutate_run(), a grouped call with an impure column-free call runs
  # whole in dplyr.
  if (!rowwise && length(eff_groups) > 0L) {
    impure <- impure_const_call_text(dots, current_schema(.data))
    if (!is.null(impure)) {
      return(gpu_fallback("transmute", .data, function(tbl) {
        cpu_verb_call(dplyr::transmute(.data = tbl, !!!dots), "transmute")
      }, reason = impure))
    }
    fallback_mark_screened()
  }

  # Phase 10: across()/if_any()/if_all()/pick()/cur_*() -- see R/across.R
  # and mutate.tbl_gpu()'s own identical handling.
  # (#30: as in mutate_run(), an error in a dot loop reads `user_dots`,
  # `.data`/`fallback_data` and `eff_groups` of this frame)
  user_dots <- dots
  fold_warn_dots(user_dots)
  dots <- colwise_rewrite_dots(dots, current_schema(.data))
  dots <- rewrite_context_dots(dots, eff_groups, sequential = TRUE, name_unnamed = TRUE)
  if (dots_need_fallback(dots)) {
    return(gpu_fallback("transmute", .data, function(tbl) {
      cpu_verb_call(dplyr::transmute(.data = tbl, !!!user_dots), "transmute")
    }, reason = fallback_failed_reason(user_dots, across_fallback_default)))
  }
  expanded <- expand_across_dots(dots, current_schema(.data), eff_groups, "transmute")
  if (isTRUE(attr(expanded, "needs_fallback"))) {
    return(gpu_fallback("transmute", .data, function(tbl) {
      cpu_verb_call(dplyr::transmute(.data = tbl, !!!user_dots), "transmute")
    }, reason = fallback_failed_reason(user_dots, across_fallback_default)))
  }
  # As in mutate.tbl_gpu(): the CPU fallback runs on the pre-substitution
  # table with the ORIGINAL dots, so cur_group_id()'s helper column and the
  # staged temps can't leak and `.fns` values keep their own environment.
  staged_temps <- attr(expanded, "staged_temps")
  provenance <- attr(expanded, "provenance")
  fallback_data <- .data
  fallback_dots <- orig_dots
  cgid <- substitute_cur_group_id(.data, expanded, eff_groups, rowwise = rowwise)
  .data <- cgid$data
  schema <- current_schema(.data)
  dots <- cgid$dots
  # (#74) as mutate_run(): a window call sends the call to dplyr after the
  # parse below, and a min()/max(na.rm = TRUE) parses as one (narm_screen())
  if (!rowwise && length(eff_groups) == 0L) {
    impure <- narm_screen(dots, schema)
    if (!is.null(impure)) {
      return(gpu_fallback("transmute", fallback_data, function(tbl) {
        cpu_verb_call(dplyr::transmute(.data = tbl, !!!fallback_dots), "transmute")
      }, reason = impure))
    }
  }

  # Phase 11, task L1: same universal expression-level CPU fallback as
  # mutate.tbl_gpu() -- see mutate_expr_fallback()'s own docs for the full
  # "NULL-vs-throw trigger rule" derivation.
  evaluated <- new.env(parent = emptyenv())
  expressions <- parse_mutate_dots(dots, schema, "transmute", warn_unnamed = FALSE,
                                    stop_on_unparseable = FALSE,
                                    vector_literals = length(eff_groups) == 0 && !rowwise,
                                    ungrouped = length(eff_groups) == 0 && !rowwise,
                                    evaluated = evaluated, provenance = provenance)
  # A window call (mean()/cumsum()/lag()/..., also a timestamp mean()/median())
  # needs the staged plan of mutate_window(), which transmute() doesn't use:
  # without this the call died at lowering ("window op reached lowering").
  if (rowwise && !rowwise_expressions_ok(expressions)) {
    rowwise_bail("a window call or vector literal in a rowwise transmute()")
  }
  # a dot that reads a column with names or attributes: R decides what it keeps (#21)
  attrs_reason <- if (!is.null(expressions) &&
                      (!is.null(.subset2(.data, "col_attrs")) || isTRUE(attr(expressions, "const_names")))) {
    col_attrs_read_reason(names(.subset2(.data, "col_attrs")), expressions)
  }
  if (!is.null(attrs_reason)) {
    fold_warn_keep(evaluated$consts)
    return(gpu_fallback("transmute", fallback_data, function(tbl) {
      dots_cpu <- inline_evaluated_dots(fallback_dots, evaluated$consts, provenance, nrow(tbl))
      cpu_verb_call(dplyr::transmute(.data = tbl, !!!dots_cpu), "transmute")
    }, reason = attrs_reason))
  }
  if (is.null(expressions) || isTRUE(attr(expressions, "has_window"))) {
    fold_warn_keep(evaluated$consts)
    return(gpu_fallback("transmute", fallback_data, function(tbl) {
      dots_cpu <- inline_evaluated_dots(fallback_dots, evaluated$consts, provenance, nrow(tbl))
      cpu_verb_call(dplyr::transmute(.data = tbl, !!!dots_cpu), "transmute")
    }, reason = if (is.null(expressions)) {
      fallback_failed_reason(fallback_dots, "an expression has a form the GPU engine does not support.")
    } else {
      "a window call in transmute() is planned by mutate() only."
    }))
  }

  .data <- check_vector_constant_sizes(.data, expressions, "transmute")
  dropped <- attr(expressions, "dropped")
  if (rowwise && any(dropped %in% .subset2(.data, "groups"))) {
    rowwise_bail("a rowwise var is dropped")
  }
  check_droppable_groups(dropped, eff_groups)

  # Order: literal dot order (whether bare-column or newly computed), with
  # any un-dotted group column prepended -- see the roxygen "Details" above
  # for how this differs from mutate(.keep = "none")'s ordering rule.
  dot_output_cols <- set_diff(
    attr(expressions, "dot_order"), c(staged_temps, dropped)
  )
  missing_groups <- set_diff(.subset2(.data, "groups"), dot_output_cols)
  final_order <- c(missing_groups, dot_output_cols)

  # (An eager call runs the mutate and the select as one execution, push_chain().)
  result <- push_chain(.data, function(x) {
    result <- x
    if (length(expressions) > 0) {
      result <- push_op(x, ast_mutate(input_node(x), expressions),
                        input_schema = schema, carry = FALSE)
    }
    if (length(final_order) > 0L) {
      result <- push_op(result, ast_select(input_node(result), final_order),
                        carry = FALSE)
    }
    result
  })
  if (length(final_order) == 0L) {
    return(zero_column_result(result, "transmute"))
  }
  # As in mutate.tbl_gpu(): floored fractional Date constants, warned now
  # that the call is native.
  warn_fractional_dates(set_diff(attr(expressions, "fractional_dates"), staged_temps))
  if (isTRUE(attr(expressions, "has_vec"))) warn_vector_constant_timestamps(expressions, staged_temps)
  result
}

# dplyr's own (non-generic) colwise verbs and add_tally() reach the tbl_gpu
# methods through dplyr's generics; imported so they resolve inside the package
# (inform_colwise_grouped() compares against them, and the tests call them).
#' @importFrom dplyr mutate_all mutate_if mutate_at transmute_all transmute_if summarise_all add_tally
#' @name colwise-imports
#' @keywords internal
#' @noRd
NULL

# dplyr's check_grouped() for mutate_all()/mutate_if()/transmute_all()/
# transmute_if(): they inform that the grouping variables are ignored, but test
# is_grouped_df(), which is FALSE for a tbl_gpu. `caller` is the function that
# called the mutate()/transmute() generic (with UseMethod() dispatch the
# method's parent frame is the generic's caller), so only the colwise verbs
# trigger it.
inform_colwise_grouped <- function(.data, verb, caller) {
  # (dplyr's check_grouped() tests is_grouped_df(): a rowwise_df is not)
  if (length(.subset2(.data, "groups")) == 0L || is_rowwise_gpu(.data) || !is.function(caller)) {
    return(invisible())
  }
  # (the colwise verbs are dplyr's own: a caller from another namespace is
  # neither, without the two getExportedValue() lookups below; F110)
  if (!identical(environmentName(environment(caller)), "dplyr")) {
    return(invisible())
  }
  for (suffix in c("all", "if")) {
    fn <- getExportedValue("dplyr", paste0(verb, "_", suffix))
    if (identical(caller, fn)) {
      cols <- .subset2(.data, "groups")
      msg <- paste0(if (length(cols) == 1L) "Column " else "Columns ",
                    paste0(if (length(cols) > 6L) c(paste0("`", cols[1:5], "`"), "...")
                           else paste0("`", cols, "`"), collapse = ", "))
      alt <- if (suffix == "all") {
        sprintf("Use `%s_at(df, vars(-group_cols()), myoperation)` to silence the message.", verb)
      }
      rlang::inform(c(
        sprintf("`%s_%s()` ignored the following grouping variables:", verb, suffix),
        "*" = msg,
        i = alt
      ))
    }
  }
  invisible()
}

# A zero-column table with rows: dplyr recycles a constant `mutate(b = 1)` to
# the row count, but there is no column to size a constant against (and
# push_op() refuses the input, check_zero_column_input()). mutate() and
# transmute() hand such a call to dplyr on the CPU: there is no data to move,
# and dplyr's tidyselect then sees exactly the columns the user has (none),
# so if_all() over nothing is TRUE, if_any() FALSE and an empty across() adds
# nothing. FALSE when `.data` has columns, no rows, or an unknown row count
# (the usual checks then apply).
# @keywords internal
is_zero_column_with_rows <- function(.data) {
  n <- .subset2(.data, "nrow")
  length(current_schema(.data)$names) == 0L && !is.null(n) && !is.na(n) && n > 0L
}
