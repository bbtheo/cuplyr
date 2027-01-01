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
#'     of `...`'s expressions (union across all dots), a column read only as
#'     an `order_by()` / `order_by =` key included.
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
#'     pattern (`ignore.case`, `perl` and `useBytes` run on the CPU; see
#'     "Regular expressions" below)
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
#'         `roll_median()` runs on the CPU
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
#'     integer overflow" (once per call; at `collect()` for a lazy table),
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
#'     in R, unlike `abs()` below).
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
#'   \item `lag()`, `lead()`, `na_if()`, `replace_when()` and
#'     `replace_values()` that put a double column into an integer or logical
#'     `x`, or an integer column into a logical one: whether the values fit
#'     depends on the data. A constant that doesn't fit the type of `x`
#'     (`lag(i, default = 0.5)` of an integer) is dplyr's error
#'   \item `grepl()`, `sub()`, `gsub()`, `trimws()`, `substr()`, `nchar()`,
#'     `startsWith()`, `endsWith()`, `lag()`, `lead()`, `nth()`, `ntile()` and
#'     the rolling-window functions when an argument that sets how they work
#'     (`pattern`, `which`, `n`, `default`, ...) reads a column. A column wins
#'     over a variable of the same name, as in dplyr; write `.env$name` to read
#'     the variable and stay on the GPU
#'   \item `recode_values()`, `case_match()` and `replace_values()` with a
#'     formula built outside the call (spliced with `!!!` or `!!`, or made with
#'     `rlang::new_formula()`), unless each side is a constant or a variable of
#'     the formula's own environment that holds a vector. Inside `across()`,
#'     `if_any()` and `if_all()`, such a formula also runs on the CPU when it
#'     holds `.x`, a lambda's argument or `cur_column()`. In `case_when()` and
#'     `replace_when()` every formula built outside the call does
#' }
#'
#' ## Regular expressions
#' `grepl()`, `sub()` and `gsub()` give R's result on the GPU, apart from the
#' difference below, or run in dplyr on the CPU. Patterns are written here as in
#' an R string. These run on the CPU:
#' \itemize{
#'   \item the POSIX classes other than `[[:digit:]]`, `[[:xdigit:]]`,
#'     `[[:space:]]`, `[[:blank:]]` and `[[:cntrl:]]` (so `[[:alpha:]]`,
#'     `[[:punct:]]` and the rest)
#'   \item `"\\<"` and `"\\>"`, back-references in the pattern, and an interval
#'     with no lower bound (`"a{,2}"`)
#'   \item a counted repetition of `"\\S"`, `"\\D"`, `"\\W"` or of a negated
#'     class that holds a POSIX class, such as `"\\S{2}"`
#'   \item in `sub()` and `gsub()`, `"\\1"` to `"\\9"` in the replacement, and a
#'     pattern with `|`, a group, a lazy quantifier or an empty match (an empty
#'     pattern included); in `gsub()` also `"\\b"` and `"\\B"`
#'   \item patterns the GPU library can't compile, very large ones, groups
#'     nested more than 50 deep, and long chains of optional parts (`(a?|b?)`
#'     repeated 40 times)
#'   \item patterns that compile to about 2,048 bytes, a size that can make the
#'     GPU unusable. `"^a{118}$"` is one, and so is a shorter pattern with many
#'     bracket expressions such as `[a-c]`
#'   \item every regular expression when R's locale is not UTF-8
#'     (`fixed = TRUE` stays on the GPU)
#' }
#' One difference from R remains. `"\\w"`, `"\\W"`, `"\\b"` and `"\\B"` use the
#' GPU's Unicode set of word characters. It differs from R's on about 99,000
#' code points, mostly above U+FFFF (CJK Extension B, mathematical letters),
#' plus a few others such as superscript digits. A pattern R rejects raises R's
#' error when the verb is called, on a lazy table too.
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
  # (an argument forwarded from a caller's missing one keeps match.arg()'s error)
  .keep <- if (missing(.keep) && is.call(substitute(.keep))) "all" else match.arg(.keep)
  p <- sys.parent()
  caller_fn <- if (p > 0L) sys.function(p)
  inform_colwise_grouped(.data, "mutate", caller_fn)
  # dplyr's add_tally() builds this mutate() from its `wt`, so a fallback is reported
  # as add_tally()'s, for that wt. A still-lazy `wt` binding is the user's promise,
  # which reading would force. (The namespace test spares other callers the `::`.)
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

  # quos(...) gives what enquos(...) does at a seventh of its cost, except for dots
  # named like enquos()'s own arguments, where dplyr's dplyr_quosures() uses quos() too.
  dots <- rlang::quos(..., .ignore_empty = "all")
  # (a missing argument is the NULL quosure, which skips an enquo(). One forwarded from
  # a caller's missing argument is missing() too, but its substitute() is a symbol:
  # enquo() then keeps dplyr's error.)
  by_quo <- if (missing(.by) && is.null(substitute(.by))) null_quo else rlang::enquo(.by)
  before_quo <- if (missing(.before) && is.null(substitute(.before))) null_quo else rlang::enquo(.before)
  after_quo <- if (missing(.after) && is.null(substitute(.after))) null_quo else rlang::enquo(.after)

  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  if (is_rowwise_gpu(.data)) {
    return(mutate_rowwise(.data, dots, by_quo, .keep, before_quo, after_quo))
  }
  mutate_run(.data, dots, by_quo, .keep, before_quo, after_quo)
}

# mutate() of a rowwise table. Elementwise expressions are the vectorised mutate(), so
# the native path is mutate_run(rowwise = TRUE) (the rowwise vars are columns to keep,
# not groups) on dots whose row aggregates rowwise_rewrite_dots() turned into
# horizontal GPU ops. It is all-or-nothing (rowwise_attempt()): `.by` (an error in
# dplyr), a shape the rewrite or the parser does not know, a window call or any native
# failure reruns the whole call in dplyr with the user's dots.
mutate_rowwise <- function(.data, dots, by_quo, keep, before_quo, after_quo) {
  cpu <- function(reason = NULL) mutate_expr_fallback(.data, dots, keep, before_quo, after_quo, by_quo, reason = reason)
  if (!quo_is_null_fast(by_quo)) {
    return(cpu())
  }
  # a function of the user's with a native op's name runs in dplyr
  shadowed <- shadow_screen_text(dots)
  if (!is.null(shadowed)) {
    return(cpu(shadowed))
  }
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

# mutate.tbl_gpu()'s body on captured arguments. With `rowwise = TRUE` the dots are
# rowwise_rewrite_dots()'s, and the table's groups are the rowwise vars: kept, never
# computed over. An error in a dot loop reads `user_dots`, `.data`, `fallback_data`,
# `verb_groups`, `by_given` and `rowwise` from this frame (R/mutate-errors.R).
mutate_run <- function(.data, dots, by_quo, .keep, before_quo, after_quo, rowwise = FALSE) {
  # `.by` is resolved before any early return: dplyr raises its error on grouped data
  # even for a call without dots. A `.by` result is ungrouped because `.data` is:
  # push_op() propagates `.data$groups`, never `verb_groups`.
  by_given <- !quo_is_null_fast(by_quo)
  # (its errors report mutate(), the method's frame, as dplyr's do)
  by_cols <- if (rowwise || !by_given) {
    character()
  } else {
    resolve_by(.data, by_quo, ".by", call = parent.frame(), verb = "mutate")
  }
  verb_groups <- if (by_given) by_cols else if (rowwise) character() else .subset2(.data, "groups")
  ungrouped <- !rowwise && length(verb_groups) == 0L

  # dplyr runs a zero-column table with rows, once the arguments are validated against
  # `.data` (an invalid `.by` must still error).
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

  # A call to a function of the user's with a native op's name (a local `abs()`) sends
  # the whole call to dplyr, before any rewrite. (mutate_rowwise() has screened its dots.)
  if (!rowwise) {
    shadowed <- shadow_screen_text(dots)
    if (!is.null(shadowed)) {
      return(mutate_expr_fallback(.data, dots, .keep, before_quo, after_quo, by_quo, reason = shadowed))
    }
  }

  # dplyr evaluates a dot once per group, the native path folds a column-free call once:
  # only a pure call is the same either way, so any other sends the call to dplyr.
  if (!rowwise && length(verb_groups) > 0L) {
    impure <- impure_const_call_text(dots, orig_schema)
    if (!is.null(impure)) {
      return(mutate_expr_fallback(.data, dots, .keep, before_quo, after_quo, by_quo, reason = impure))
    }
    # (every column-free call is pure, so a fold that warns may be given up)
    fallback_mark_screened()
  }

  # across()-family calls (R/across.R): a shape with no GPU form sends the whole call to
  # dplyr, checked before cur_group_id() is materialized.
  user_dots <- dots
  dots <- colwise_rewrite_dots(dots, orig_schema)
  # (0L or 1L: the dots mention none of the names the next screens look for, which
  # would leave them unchanged; 1L: one names min() or max())
  scan <- if (length(dots) > 0L) dots_scan(dots) else 2L
  plain <- scan < 2L
  if (!plain) {
    dots <- rewrite_context_dots(dots, verb_groups, sequential = TRUE, name_unnamed = TRUE)
    if (dots_need_fallback(dots)) {
      return(mutate_expr_fallback(.data, user_dots, .keep, before_quo, after_quo, by_quo,
                                  reason = fallback_failed_reason(user_dots, across_fallback_default)))
    }
  }

  # Expanded before cur_group_id()'s substitution, so a call that falls back never pays
  # for its GPU work and `.cols` can't select the helper column.
  expanded <- if (plain) expand_plain_dots(dots) else expand_across_dots(dots, orig_schema, verb_groups, "mutate")
  if (isTRUE(attr(expanded, "needs_fallback"))) {
    return(mutate_expr_fallback(.data, user_dots, .keep, before_quo, after_quo, by_quo,
                                reason = fallback_failed_reason(user_dots, across_fallback_default)))
  }
  # The CPU fallbacks below run dplyr on the table and dots as the user wrote them: no
  # helper column or staged temp can leak, and `.fns` values keep their environment (an
  # inlined body would read the columns an earlier dot creates).
  staged_temps <- attr(expanded, "staged_temps")
  provenance <- attr(expanded, "provenance")
  fallback_data <- .data
  cgid <- if (plain) {
    list(data = .data, dots = expanded, used = FALSE)
  } else {
    substitute_cur_group_id(.data, expanded, verb_groups, by = by_given, rowwise = rowwise)
  }
  .data <- cgid$data
  if (isTRUE(cgid$used)) orig_schema <- current_schema(.data)
  dots <- cgid$dots
  # A min()/max(na.rm = TRUE) may send the call to dplyr after the parse, which has
  # folded the column-free calls of every dot by then: narm_screen() (a grouped call was
  # screened above).
  mentions_minmax <- if (plain) scan == 1L else minmax_dots_mention(dots)
  if (ungrouped) {
    impure <- narm_screen(dots, orig_schema, mentions = mentions_minmax)
    if (!is.null(impure)) {
      return(mutate_expr_fallback(fallback_data, user_dots, .keep, before_quo, after_quo, by_quo,
                                  reason = impure))
    }
  }

  evaluated <- new.env(parent = emptyenv())
  # A window min()/max() over an empty group is a double in dplyr whatever the argument's
  # type. The empty groups are found before the parse when the table can say
  # (minmax_win_open(), NULL when none is empty). A lazy table whose pending steps change
  # the rows is parsed as if none were, and asked below if a parsed call needs it.
  mm <- NULL
  back_to_lazy <- FALSE
  if (!rowwise && mentions_minmax) {
    # (the frame of mutate.tbl_gpu(), for the call head of the warning)
    verb_frame <- sys.parent()
    mm <- minmax_win_open(.data, by_given, "mutate", verb_frame,
                          user_dots, dots, provenance$origin)
    # A column-free call not known to be pure (`max(x + runif(1))`) must be evaluated
    # once, so the dots can't be parsed twice: the facts are found before the one parse,
    # by running the steps (an in-memory plan) or by a pruned query (a parquet scan,
    # never run whole). Only a dot that calls min()/max() can need a second parse, and on
    # a scan none whose type is the same whatever the data.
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
  expressions <- parse_mutate_dots(dots, orig_schema, "mutate", ungrouped = ungrouped,
                                   evaluated = evaluated, provenance = provenance, minmax = mm)
  if (rowwise && !rowwise_expressions_ok(expressions)) {
    rowwise_bail("a window call or vector literal in a rowwise mutate()")
  }
  # A lazy table that could not say whether a group is empty is asked when a parsed
  # min()/max() needs the answer: a dot whose type depends on it, or a grouping that
  # keeps empty groups the pending steps may leave (their warning names them). An
  # in-memory plan runs its steps now and the result goes back to lazy; a parquet plan
  # is answered by a pruned query and stays lazy. With an empty group the dots are parsed
  # again, which casts their roots to double and may route differently. That parse is
  # quiet: its warnings were the first one's, and dplyr evaluates each dot once.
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
        parse_mutate_dots(dots, orig_schema, "mutate", ungrouped = ungrouped,
                          evaluated = evaluated, provenance = provenance, minmax = mm),
        warning = function(w) tryInvokeRestart("muffleWarning"),
        message = function(m) tryInvokeRestart("muffleMessage")
      )
    }
  }
  # A type decided from a parquet footer's row count: the scan is marked, and the file is
  # refused if it has no row when the plan reads it (lower_scan()).
  if (!is.null(mm) && isTRUE(mm$footer) && minmax_win_type_decided(mm) && !isTRUE(mm$double)) {
    .data <- minmax_mark_scan(.data)
  }
  # (a dot that reads a column with names or attributes: R decides what its result keeps)
  reason <- if (is.null(expressions)) {
    fallback_failed_reason(user_dots, "an expression has a form the GPU engine does not support.")
  } else if (!is.null(.subset2(.data, "col_attrs")) || isTRUE(attr(expressions, "const_names"))) {
    col_attrs_read_reason(names(.subset2(.data, "col_attrs")), expressions)
  }
  if (!is.null(reason)) {
    return(mutate_done(mutate_expr_fallback(fallback_data, user_dots, .keep, before_quo, after_quo, by_quo,
                                            consts = evaluated$consts, provenance = provenance,
                                            reason = reason), back_to_lazy))
  }
  # A vector literal or a constant with names next to a window call isn't planned: the
  # window stages rebuild the table in batches.
  if (isTRUE(attr(expressions, "has_window")) &&
      (isTRUE(attr(expressions, "has_vec")) || isTRUE(attr(expressions, "const_names")))) {
    return(mutate_done(mutate_expr_fallback(fallback_data, user_dots, .keep, before_quo, after_quo, by_quo,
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
  # Floored fractional Date constants, warned once the native call has run (eager) or
  # been planned (lazy): a CPU fallback's upload warns by itself.
  fractional <- set_diff(attr(expressions, "fractional_dates"), staged_temps)

  if (isTRUE(attr(expressions, "has_window"))) {
    return(mutate_done(mutate_window(
      .data, user_dots, expressions, orig_schema, orig_names, orig_groups,
      .keep, before_quo, after_quo, by_quo, fallback_data = fallback_data,
      drop = staged_temps, dropped = dropped, fractional = fractional, minmax = mm,
      origin = provenance$origin
    ), back_to_lazy))
  }

  # One ast_mutate node carries every expression (none for `mutate(gdf, .keep = "none")`).
  # An eager call that also needs the `.keep`/`.before`/`.after` select runs both as one
  # execution, push_chain().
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

# `result`, back to lazy when the verb ran the pending steps early.
mutate_done <- function(result, back_to_lazy) {
  if (back_to_lazy) plan_back_to_lazy(result) else result
}

# A vector constant (`y = 1:4`) must be the table's row count (dplyr: "Can't recycle").
# Checked here so that the error names the user's verb and a lazy table does not fail
# only at collect(); pending steps that decide the row count run first (a plan break).
# Returns `.data`, the computed table in that case.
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

# mutate() with at least one window call. For each batch of dots (window_batches()): a
# pre-mutate and an ast_window per stage, then the batch's own ast_mutate, since a later
# batch's window arguments may read an earlier batch's output; at the end a select drops
# the temporaries. Everything is planned, and checked for lowerability, before the first
# push_op(), which executes at once on an eager table and can't be undone.
#
# @param dots,fallback_data The dots and the table as the user gave them, for a CPU rerun
# @param expressions parse_mutate_dots()'s result: the source of each dot's IR, and the
#   `output_col`/`input_cols` that `.keep` goes by (the user's columns, not temporaries)
# @param orig_groups The groups to compute over: the `.by` columns, or the table's
# @param drop Staged across() temporaries, removed from the result
# @param dropped Columns set to `NULL` by a dot (and not re-added)
# @param fractional Columns of a floored fractional Date constant, warned about only if
#   the call stays native (a CPU rerun's upload warns itself)
# @param minmax The window min()/max() state (minmax_win_open())
# @param origin The user dot each parsed dot comes from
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

  # (roll_median() has no GPU form)
  if (!all_lowerable) {
    return(mutate_expr_fallback(
      fallback_data, dots, keep, before_quo, after_quo, by_quo,
      reason = "a window call in this mutate() has no GPU plan (its stages cannot be lowered)."
    ))
  }

  # The type of an integer sum() is the data's to decide (see below), so a lazy table
  # runs such a call now, as an eager one, and the result goes back to lazy. The notice
  # counts the user's steps, and a CPU rerun starts from the computed table, both without
  # cur_group_id()'s helper column.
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

  # min()/max(na.rm = TRUE) over a group with no value left warns, once for the verb: the
  # stage that holds those calls signals it when it runs
  narm <- narm_warn_plan(expressions, plan, dots, origin, !quo_is_null_fast(by_quo), minmax)
  if (isFALSE(narm)) {
    return(mutate_expr_fallback(
      fallback_data, dots, keep, before_quo, after_quo, by_quo,
      reason = "a min()/max() with na.rm = TRUE whose warning the GPU plan can't name (several stages, or empty groups too)."
    ))
  }

  # dplyr keeps the input's groups for the whole call and regroups at the end. The window
  # stages after a batch that reassigned a group column would see its new values, so a
  # call of several batches groups every stage by a copy of each reassigned key.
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
    # (the min()/max(na.rm = TRUE) warning names the groups as the user does)
    if (!is.null(narm)) {
      narm$group_labels <- orig_groups
    }
  }

  # A lazy plan that cannot know its row count carries the warning of an empty input in
  # its first window node.
  minmax_prep <- minmax_win_lazy_prep(minmax)

  # (each push is handed the schema the previous one produced, not re-derived)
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

  # A window sum() of an integer is declared INT32, but in dplyr one overflowing group
  # makes the whole column double, and `sum(x) + 1L` follows: such an eager call is rerun
  # whole by dplyr. A lazy plan reaching here holds at most a logical sum, which
  # overflows only past 2^31 TRUE rows and then raises `cuplyr_error_sum_overflow`.
  if (identical(.subset2(.data, "exec_mode"), "eager")) {
    # The CPU rerun's upload warns about fractional dates itself.
    return(retry_on_sum_overflow(
      function() {
        result <- chain(.data)
        warn_fractional_dates(fractional)
        minmax_win_emit(minmax)
        result
      },
      function() mutate_expr_fallback(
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
mutate_window_plan_names <- function(plan) {
  unlist(lapply(plan$batch_plans, function(bp) {
    c(unlist(lapply(bp$stages, function(st) {
      c(vapply(st$specs, function(sp) sp$output_col, character(1)),
        unlist(lapply(st$pre, `[[`, "output_col")))
    })), vapply(bp$expressions, `[[`, character(1), "output_col"))
  }), use.names = FALSE) %||% character()
}

# The plan of mutate_window(): per batch (window_batches()) the window stages of
# decompose_window_group() and the dots' own expressions without window calls, typed
# against a schema threaded across the dots as parse_mutate_dots() does. The counters of
# the temporaries' names run across batches, so the names don't collide.
#
# @param exprs A named list of the dots' IR, in call order
# @param schema The table's schema before the call
# @return `list(batch_plans, all_specs)`: a `list(stages, expressions)` per batch, and
#   every window_spec() of the plan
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

    # A window spec that is a dot's whole value carries the dot's name, so a fractional
    # Date warning can name the output column.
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

# The whole mutate() call in dplyr on the CPU, on the table and the dots as the user wrote
# them. `consts`/`provenance`: the values parse_mutate_dots() already computed, inlined
# so that dplyr does not evaluate those dots again.
mutate_expr_fallback <- function(.data, dots, keep, before_quo, after_quo, by_quo,
                                 consts = NULL, provenance = NULL, reason = NULL) {
  gpu_fallback("mutate", .data, function(tbl) {
    # Inlined here, where the row count is known (see inline_evaluated_dots()).
    dots <- inline_evaluated_dots(dots, consts, provenance, nrow(tbl))
    cpu_verb_call(dplyr::mutate(
      .data = tbl, !!!dots, .by = !!by_quo, .keep = keep,
      .before = !!before_quo, .after = !!after_quo
    ), "mutate")
  }, reason = reason)
}

# Parse the dots of mutate()/transmute() into mutate expressions (make_mutate_expr()),
# each typed against the schema the dots before it leave. NULL as soon as a dot has no GPU
# form: the caller then runs the whole call in dplyr (fallback_failed_reason() says why).
# An error the parser throws (an unknown column) propagates.
#
# dplyr evaluates each dot once, so a column-free dot is evaluated here
# (mutate_constant_value()) and becomes a literal. A fractional Date can't be a
# TIMESTAMP_DAYS literal: its floored value is used, which is what the upload of dplyr's
# column gives, and the caller warns (warn_fractional_dates()). That holds only while
# nothing in the call reads the fraction, so a later dot that may read the column
# (expr_may_read_cols()) sends the call to the CPU. Any expansion of a later
# across()/if_any()/if_all() counts as a reader, because its `.cols` was resolved before
# the column existed; a bare copy does not, its output is floored too. The same rule
# holds for a lossy vector constant (its upload floors it and warns) and for a dot that
# is a mean()/median() of a Date/POSIXct (rounded on the GPU, a double in dplyr).
# Known limits: a zero-row table warns with nothing floored; in a call that goes to the
# CPU dplyr evaluates again what wasn't inlined (across() bodies, constants of a grouped
# call, column-free calls inside other dots).
#
# @param dots A list of quosures; unnamed ones are named here
# @param schema The table's schema before the call
# @param verb "mutate", which warns about unnamed dots, or "transmute", which as in
#   dplyr does not
# @param ungrouped `TRUE` for a call with no groups, no `.by` and not rowwise. Only then
#   are vector literals native and evaluated constants recorded: dplyr evaluates other
#   calls per group or row
# @param evaluated Environment whose `consts` gets `list(value)` of each dot evaluated
#   here, keyed by its position, for inline_evaluated_dots()
# @param provenance The `"provenance"` attribute of expand_across_dots() for `dots`
# @param minmax The window min()/max() state (minmax_win_open()): the calls are recorded in
#   it, and a dot whose type depends on an empty group gets its root cast to double
# @return A list of expressions with the attributes `has_window`, `has_vec`,
#   `const_names`, `dropped`, `dot_order` and `fractional_dates` (the outputs that are a
#   floored fractional Date constant)
parse_mutate_dots <- function(dots, schema, verb, ungrouped = FALSE, evaluated = NULL,
                              provenance = NULL, minmax = NULL) {
  # (the unnamed-expression warning waits until every dot ran: a dot that errors is
  # dplyr's error, with nothing said about its name first)
  dot_nms <- names(dots)
  unnamed_dots <- NULL
  if (is.null(dot_nms) || anyNA(dot_nms) || !all(nzchar(dot_nms))) {
    unnamed_dots <- if (identical(verb, "mutate")) dots
    dots <- name_dots_silently(dots)
  }

  # A call of many dots looks names and types up in hashes, not by scanning. (An output
  # name that can't key an environment is not hashed.)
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

  # Record the value of the column-free dot at position `j` for the CPU route. A name an
  # earlier `col = NULL` dot removed is NULL in dplyr's mask but was read from the
  # environment here: dplyr must evaluate such a dot.
  # (A dot that can see the mask without naming a column, `exists("x")`, is
  # never a constant: mutate_constant_value() says "none" for it.)
  record_const <- function(j, const, quo) {
    if (!is.null(evaluated) && ungrouped &&
        (const$kind %in% c("scalar", "vector") || (identical(const$kind, "null") && isTRUE(const$evaluated))) &&
        !any(all.vars(rlang::quo_get_expr(quo)) %in% dropped)) {
      evaluated$consts[[as.character(j)]] <- list(value = const$raw %||% const$value)
    }
  }

  # Names whose column holds a floored value, in order, with the user dot each came from
  # and whether its warning is raised elsewhere (a vector constant's upload, the window
  # lowering of a mean()/median()).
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
  # The user dot an expanded dot came from.
  origin_of <- function(i) if (is.null(provenance)) i else provenance$origin[i]
  # (records the user dot that goes to the CPU, and why: the parser's cause by default)
  fail <- function(i, reason = fallback_cause_take()) {
    fallback_dot_failed(origin_of(i), reason)
    NULL
  }
  dot_names <- names(dots)

  # (an error a dot raises is dplyr's `dplyr:::mutate_error`: the handler reads the dot's
  # index `i` from this frame, see R/mutate-errors.R)
  withCallingHandlers(for (i in seq_along(dots)) {
    fallback_dot_begin()
    new_name <- dot_names[i]
    expr <- dots[[i]]

    # A dot that may read a floored value goes to the CPU, before anything of it is
    # evaluated. (Expansions of the across() that floored the value don't read it.)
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
        return(fail(i, "it reads a fractional Date value an earlier expression made, which the GPU holds floored."))
      }
    }

    const <- mutate_constant_value(expr, schema)
    # (a dot that is not a constant records nothing)
    if (!identical(.subset2(const, "kind"), "none")) record_const(i, const, expr)

    # `col = NULL` (or a constant that evaluates to NULL) drops the column:
    # later dots no longer see it, and a later dot of the same name re-adds it.
    if (identical(const$kind, "null")) {
      # An if_any()/if_all() over one column collapses to its bare predicate, so
      # a NULL there is not a dropped column but dplyr's error, which it raises.
      if (!is.null(provenance) && identical(provenance$kind[i], "combined")) {
        return(fail(i, "an if_any()/if_all() predicate that is NULL; dplyr reports the error."))
      }
      dropped <- set_union(dropped, new_name)
      keep_idx <- schema$names != new_name
      if (!isTRUE(all(keep_idx))) {
        schema$names <- schema$names[keep_idx]
        schema$types <- schema$types[keep_idx]
        # (positions moved; the hash is built again before the next dot that isn't NULL,
        # so a run of NULL dots costs one build)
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
      # Built from the value already computed: evaluating the dot again
      # (ir_parse_quo()) would run RNG/side effects twice.
      floored <- floor_fractional_date(const$value)
      type_to_cpu <- function(e) {
        fallback_cause(fallback_type_text(e))
        NULL
      }
      ir <- tryCatch(
        {
          lit <- ir_lit_or_unsupported(floored %||% const$value)
          if (!is.null(lit)) {
            ir_check_ts_lit(lit)
            # A Period/Duration/difftime value is the CPU's; the signal must not
            # reach make_mutate_expr()'s ir_infer_type().
            ir_check_timespan_lit(lit$value)
          }
          lit
        },
        cuplyr_timestamp_needs_cpu = type_to_cpu,
        cuplyr_type_needs_cpu = type_to_cpu
      )
    } else if (identical(const$kind, "vector")) {
      if (!const$supported) {
        return(fail(i, "a vector constant of this type cannot be uploaded as a column."))
      }
      if (!ungrouped) {
        return(fail(i, "a vector constant is recycled per group (or per row) by dplyr."))
      }
      loss <- timestamp_vector_loss(const$value)
      ir <- ir_vec(const$value, gpu_type_from_r(const$value), expr, new_name, loss = loss)
      has_vec <- TRUE
      # (a fractional, +-Inf or out-of-range value is stored floored or NA)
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
      return(fail(i))
    }

    # A factor outside the places ir_factor_rule() allows needs dplyr's labels, warnings
    # and errors.
    if (ir_factor_rule(ir, schema) == "cpu") {
      return(fail(i, "a factor in this expression needs its labels, which dplyr combines (the GPU holds codes)."))
    }

    if (ir_has_window(ir)) {
      has_window <- TRUE
    }
    if (!is.null(minmax)) {
      ir <- minmax_dot_root(minmax, i, ir, schema)
      if (is.null(ir)) {
        return(fail(i, "a min()/max() that is a double when a group is empty, in an expression whose type the GPU can't follow."))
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
      return(fail(i, "a factor-valued expression needs dplyr's levels (the GPU holds codes)."))
    }

    expressions[[length(expressions) + 1L]] <- step
    if (length(dropped) > 0L) {
      dropped <- set_diff(dropped, new_name)
    }
    copied_vec <- !is.na(copied) && frac_vec[copied]
    # A native mean()/median() of a Date/POSIXct is rounded to the column type (the window
    # lowering warns), so it follows the reader rule of a floored constant.
    ts_mean <- identical(.subset2(ir, "kind"), "call") && .subset2(ir, "op") %in% c("mean", "median") &&
      unname(step$output_type) %in% c("TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS")
    forget_frac(new_name)
    if (!is.null(floored) || floored_vec || ts_mean || !is.na(copied)) {
      frac <- c(frac, new_name)
      frac_origin <- c(frac_origin, origin_of(i))
      frac_vec <- c(frac_vec, floored_vec || ts_mean || copied_vec)
    }

    # The running schema for the dots that follow. A many-dot call's simple step is done
    # here, without the call and the c() of update_schema_for_expr(), which is the rule.
    # The append still copies `names`/`types`: the step's checked-int cell and the type
    # memo hold the schema it was typed against.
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
    if (inherits(cnd, "cuplyr_error_short_circuit")) {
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

# Classify a mutate()/transmute() dot that reads no column, evaluated in R, in the dot's
# environment, with an empty data mask so `.env` works. `kind` is
# - "null": the dot is, or evaluates to, NULL (`evaluated`: evaluating it was needed)
# - "scalar": an evaluated length-1 atomic `value`; a bare literal is "none"
# - "vector": an atomic vector of length != 1; `supported`: it can be uploaded
# - "attributed": a value with attributes the GPU can't hold
# - "failed": a call that raised, with every name in it bound
# - "none": everything else. A call that needs the mask (`n()`, `exists("x")`) is not
#   evaluated; a symbol or call with an unbound name is the parser's to report.
mutate_constant_value <- function(quo, schema) {
  none <- list(kind = "none")
  # a call that provably reads a column is not a constant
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
    got <- ir_fold_eval(rlang::eval_tidy(quo, data = list()))
    # (a call that warned, with the dots screened, is dplyr's, as a failed fold is)
    if (!is.null(got$declined)) {
      return(list(kind = "failed", declined = TRUE))
    }
    if (is.null(got)) {
      # A call that raised is dplyr's to run: only it can wrap the error, and the failure
      # out here is no proof it fails inside the mask. The caller skips the parser, which
      # would fold it a second time. An unbound name in it is the typo error the parser
      # raises (`$`/`@` operands and `pkg::` names are not variables here), and a bare
      # symbol keeps the parser's own error.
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
  # Names stay on the column (the entry follows the table, R/col-attrs.R); other
  # attributes are dplyr's, the GPU can't hold them.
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
  # `value` is unnamed for ir_vec(); `raw` keeps the names for the CPU route.
  list(kind = "vector", value = if (supported) unname(value) else value,
       raw = if (!is.null(nms)) value_raw else value, supported = supported, names = nms)
}

# The user's `dots` for the CPU route, with the column-free ones already evaluated
# replaced by their value (RNG, counters and side effects must run once). `consts` holds
# the values by EXPANDED dot position, `list(value)` each, and `provenance` says which
# user dot each expanded dot came from. An across() dot stays as written: dplyr resolves
# it against the columns earlier dots create. So does a value whose vctrs::vec_size() is
# neither 1 nor `n`, the data's row count: dplyr's size error would name the value
# ("<date>") instead of the expression. `filter = TRUE`: only a logical without dim is
# inlined, and it stays unnamed (dplyr rejects a named filter input); a mutate() dot gets
# the name dplyr gives the original expression.
inline_evaluated_dots <- function(dots, consts, provenance, n, filter = FALSE) {
  if (length(consts) == 0) {
    return(dots)
  }
  dot_names <- names(dots) %||% rep("", length(dots))
  for (d in seq_along(dots)) {
    idx <- which(provenance$origin == d)
    if (length(idx) != 1L || !identical(provenance$kind[idx], "dot") ||
        !(as.character(idx) %in% names(consts))) {
      next
    }
    value <- consts[[as.character(idx)]]$value
    if (filter && !(is.logical(value) && is.null(dim(value)))) {
      next
    }
    # (dplyr doesn't size-check a NULL)
    if (!is.null(value)) {
      size <- tryCatch(vctrs::vec_size(value), error = function(e) NA_integer_)
      if (!size %in% c(1L, n)) {
        next
      }
    }
    quo <- dots[[d]]
    if (!filter && (is.na(dot_names[d]) || dot_names[d] == "")) {
      dot_names[d] <- dot_label(quo)
    }
    dots[[d]] <- rlang::new_quosure(value, rlang::quo_get_env(quo))
  }
  names(dots) <- dot_names
  dots
}

# The floored value of a column-free Date constant that isn't a whole day, or NULL for
# anything else. Non-finite or out-of-int32 values keep going to the CPU.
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

# TRUE iff dot expression `expr` may read a column named in `cols` when dplyr evaluates
# it. Syntactic and conservative: the names as symbols anywhere (also under `.env$`), the
# `.data` pronoun, or a call that can reach the mask without naming a column
# (expr_reaches_mask()). A top-level across()/if_any()/if_all() is already expanded here:
# parse_mutate_dots() counts its expansions as readers through their provenance.
# Not detected: a user function that calls pick() itself.
expr_may_read_cols <- function(expr, cols) {
  any(all.vars(expr) %in% c(cols, ".data")) || expr_reaches_mask(expr)
}

# The functions expr_reaches_mask() looks for. parse(), str2lang() and str2expression()
# only build language objects; what evaluates one (eval(), do.call(), exec()...) is
# listed. match.fun() can hand back exists() or get(), which read the calling frame.
mask_wide_fns <- c(
  "pick", "across", "c_across", "if_any", "if_all", "cur_data", "cur_data_all",
  "cur_group", "get", "get0", "mget", "exists", "dynGet", "eval", "evalq",
  "eval_tidy", "eval_bare", "environment", "current_env", "caller_env",
  "parent.frame", "sys.frame", "sys.frames", "sys.function",
  "as.environment", "ls", "objects", "do.call", "exec", "match.fun"
)

# call_head_name(e), and also the `fn` of `pkg:::fn`.
mask_call_head_name <- function(e) {
  head <- e[[1L]]
  if (is.call(head) && length(head) == 3L && identical(head[[1L]], as.name(":::")) &&
      is.symbol(head[[3L]])) {
    return(as.character(head[[3L]]))
  }
  call_head_name(e)
}

# `get("thr")`, `get0("thr")`, `exists("thr")`: one unnamed string literal and no other
# argument, naming no column of the running schema (nor a mask binding: `.data`, `.env`).
# dplyr then finds the environment's value, so the call folds like any column-free call.
# FALSE without a schema, the conservative answer.
is_env_lookup_of_non_column <- function(e, head, schema) {
  if (is.null(schema) || !head %in% c("get", "get0", "exists") || length(e) != 2L ||
      !is.null(names(e)) && any(nzchar(names(e)))) {
    return(FALSE)
  }
  name <- e[[2L]]
  is.character(name) && length(name) == 1L && !is.na(name) && nzchar(name) &&
    !startsWith(name, ".") && !name %in% schema$names
}

# TRUE iff `expr` calls something that can reach dplyr's data mask without naming a column
# as a symbol (mask_wide_fns), so it can't be computed outside it. (Not `local()`, `with()`
# and `within()`: the column tests and this walk see their body.) Syntactic: not detected
# are an alias (`ex <- exists; ex("x")`), a function passed as a value, and a user
# function that makes such a call.
expr_reaches_mask <- function(expr, schema = NULL) {
  # (all.names() is a C walk, embedded quosures included, so a dot with none of the
  # names costs no R-level walk)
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

# TRUE iff `expr` calls a function that only works inside dplyr's data mask (n(), cur_*(),
# across()...). Evaluated out here, such a dot would run its column-free sub-calls
# (`runif(1)` in `runif(1) + n()`), fail on the mask-only call, and run them again in
# the parser. A user function that calls n() is not detected.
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

# Fill in unnamed dots' names from their expression: auto_name_dots() (R/execute.R)
# without the warning.
name_dots_silently <- function(dots) {
  dot_names <- names(dots) %||% rep("", length(dots))

  for (i in seq_along(dots)) {
    if (is.na(dot_names[i]) || dot_names[i] == "") {
      dot_names[i] <- dot_label(dots[[i]])
    }
  }

  names(dots) <- dot_names
  dots
}

# The ast_select node of mutate()'s `.keep`/`.before`/`.after`; NULL when nothing changes;
# "zero_columns" when no column is kept (the caller builds the n x 0 result). Columns a
# dot made or modified and group columns are always kept, `.keep` says which other
# original columns are. Original columns keep their position, new ones come at the end or
# where `.before`/`.after` puts them.
#
# @param result The tbl_gpu after the mutate node (`.data` without expressions)
# @param orig_names,orig_groups The columns and groups before the call
# @param drop Staged across() temporaries: not new columns, but their inputs count as used
# @param dropped Columns a dot set to `NULL` (and no later dot re-added)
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
    return("zero_columns")
  }

  if (identical(final_order, result_names)) {
    return(NULL)
  }

  ast_select(input_node(result), final_order)
}

# FALSE when mutate_keep_select_node() is certain to find nothing to select. With `.keep =
# "all"`, no `.before`/`.after` and nothing to drop, the mutate node leaves the columns in
# dplyr's order, except when a `col = NULL` dot is re-filled by a later one (dplyr puts
# the column where its name first appeared). `helper`: the input carries a cur_group_id()
# helper column, which the select drops.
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

# The running schema after mutate expression `expr`: a replaced column keeps its position
# and gets a new type, a new one is appended. The one rule for the verbs and for
# node_schema() (R/ast.R).
update_schema_for_expr <- function(schema, expr) {
  # (the usual output: no factor levels or zones to carry, neither a factor nor a POSIXct)
  plain <- is.null(schema$factor_levels) && is.null(schema$tz) &&
    !(unname(expr$output_type) %in% c("TIMESTAMP_MICROSECONDS", "DICTIONARY32"))
  if (!plain) {
    # Both are read before the output name is overwritten: `f = f` and `t = t + 1` are
    # their own source.
    schema <- set_schema_factor_levels(
      schema, expr$output_col, mutate_output_levels(schema$factor_levels, expr)
    )
    zone <- if (identical(unname(expr$output_type), "TIMESTAMP_MICROSECONDS")) {
      ir_infer_tz(expr$ir, schema)
    } else {
      "UTC"
    }
  }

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

  if (plain) schema else set_schema_tz(schema, expr$output_col, zone)
}

# The factor levels one mutate output takes: a bare copy of a factor column takes its
# source's; anything else is not a known factor, so the output name's old entry goes (NULL).
mutate_output_levels <- function(factor_levels, expr) {
  if (identical(unname(expr$output_type), "DICTIONARY32") && identical(expr$ir$kind, "col")) {
    factor_levels[[expr$ir$name]]
  }
}

# Set (or, with NULL, drop) one column's entry in a running schema's
# `factor_levels`, leaving no empty list behind.
set_schema_factor_levels <- function(schema, name, levels) {
  fl <- schema$factor_levels %||% list()
  fl[[name]] <- levels
  schema$factor_levels <- if (length(fl) == 0L) NULL else fl
  schema
}

# dplyr's transmute.data.frame() starts with check_transmute_args(...), which rejects
# mutate()'s `.keep`, `.before` and `.after`, in that order, by the names written in the
# call (one spliced with `!!!` is a column there). The same check at entry, forcing no
# dot: native transmute would make a column of them, and the CPU route's splice hides the
# names from dplyr's own check.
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

  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  if (is_rowwise_gpu(.data)) {
    # as mutate_rowwise()
    cpu <- function(reason = NULL) transmute_fallback(.data, dots, reason)
    shadowed <- shadow_screen_text(dots)
    if (!is.null(shadowed)) {
      return(cpu(shadowed))
    }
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
  transmute_run(.data, dots)
}

# The whole transmute() call in dplyr on the CPU, as mutate_expr_fallback().
transmute_fallback <- function(.data, dots, reason = NULL, consts = NULL, provenance = NULL) {
  gpu_fallback("transmute", .data, function(tbl) {
    dots <- inline_evaluated_dots(dots, consts, provenance, nrow(tbl))
    cpu_verb_call(dplyr::transmute(.data = tbl, !!!dots), "transmute")
  }, reason = reason)
}

# transmute.tbl_gpu()'s body on captured dots; `rowwise`, the screens and the variables an
# error reads from this frame are as in mutate_run(), whose comments give the reasons.
transmute_run <- function(.data, dots, rowwise = FALSE) {
  user_dots <- dots
  # the groups every window/cur_group/vector-literal decision is made over
  verb_groups <- if (rowwise) character() else .subset2(.data, "groups")
  ungrouped <- !rowwise && length(verb_groups) == 0L

  if (length(dots) > 0L && is_zero_column_with_rows(.data)) {
    return(transmute_fallback(.data, dots, "the table has no columns but has rows."))
  }

  # No expressions on an ungrouped table: every column goes (n x 0 result).
  if (length(dots) == 0L && length(.subset2(.data, "groups")) == 0L) {
    return(zero_column_result(.data, "transmute"))
  }

  if (!rowwise) {
    shadowed <- shadow_screen_text(dots)
    if (!is.null(shadowed)) {
      return(transmute_fallback(.data, dots, shadowed))
    }
  }

  if (!rowwise && length(verb_groups) > 0L) {
    impure <- impure_const_call_text(dots, current_schema(.data))
    if (!is.null(impure)) {
      return(transmute_fallback(.data, dots, impure))
    }
    fallback_mark_screened()
  }

  dots <- colwise_rewrite_dots(dots, current_schema(.data))
  dots <- rewrite_context_dots(dots, verb_groups, sequential = TRUE, name_unnamed = TRUE)
  if (dots_need_fallback(dots)) {
    return(transmute_fallback(.data, user_dots, fallback_failed_reason(user_dots, across_fallback_default)))
  }
  expanded <- expand_across_dots(dots, current_schema(.data), verb_groups, "transmute")
  if (isTRUE(attr(expanded, "needs_fallback"))) {
    return(transmute_fallback(.data, user_dots, fallback_failed_reason(user_dots, across_fallback_default)))
  }
  staged_temps <- attr(expanded, "staged_temps")
  provenance <- attr(expanded, "provenance")
  fallback_data <- .data
  cgid <- substitute_cur_group_id(.data, expanded, verb_groups, rowwise = rowwise)
  .data <- cgid$data
  schema <- current_schema(.data)
  dots <- cgid$dots
  if (ungrouped) {
    impure <- narm_screen(dots, schema)
    if (!is.null(impure)) {
      return(transmute_fallback(fallback_data, user_dots, impure))
    }
  }

  evaluated <- new.env(parent = emptyenv())
  expressions <- parse_mutate_dots(dots, schema, "transmute", ungrouped = ungrouped,
                                   evaluated = evaluated, provenance = provenance)
  if (rowwise && !rowwise_expressions_ok(expressions)) {
    rowwise_bail("a window call or vector literal in a rowwise transmute()")
  }
  reason <- NULL
  if (is.null(expressions)) {
    reason <- fallback_failed_reason(user_dots, "an expression has a form the GPU engine does not support.")
  } else {
    # (a dot that reads a column with names or attributes: R decides what it keeps)
    if (!is.null(.subset2(.data, "col_attrs")) || isTRUE(attr(expressions, "const_names"))) {
      reason <- col_attrs_read_reason(names(.subset2(.data, "col_attrs")), expressions)
    }
    # A window call needs mutate_window()'s staged plan, which transmute() doesn't use.
    if (is.null(reason) && isTRUE(attr(expressions, "has_window"))) {
      reason <- "a window call in transmute() is planned by mutate() only."
    }
  }
  if (!is.null(reason)) {
    return(transmute_fallback(fallback_data, user_dots, reason, evaluated$consts, provenance))
  }

  .data <- check_vector_constant_sizes(.data, expressions, "transmute")
  dropped <- attr(expressions, "dropped")
  if (rowwise && any(dropped %in% .subset2(.data, "groups"))) {
    rowwise_bail("a rowwise var is dropped")
  }
  check_droppable_groups(dropped, verb_groups)

  # Dot order, after the group columns no dot names (see the "Details" above).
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
  warn_fractional_dates(set_diff(attr(expressions, "fractional_dates"), staged_temps))
  if (isTRUE(attr(expressions, "has_vec"))) warn_vector_constant_timestamps(expressions, staged_temps)
  result
}

# dplyr's own (non-generic) colwise verbs and add_tally() reach the tbl_gpu methods
# through its generics; imported so they resolve inside the package.
#' @importFrom dplyr mutate_all mutate_if mutate_at transmute_all transmute_if summarise_all add_tally
#' @name colwise-imports
#' @keywords internal
#' @noRd
NULL

# dplyr's check_grouped() for mutate_all()/mutate_if()/transmute_all()/transmute_if():
# they inform that the grouping variables are ignored, but test is_grouped_df(), which is
# FALSE for a tbl_gpu. `caller` is the function that called the generic, so only the
# colwise verbs trigger it.
inform_colwise_grouped <- function(.data, verb, caller) {
  # (dplyr's check_grouped() tests is_grouped_df(): a rowwise_df is not)
  if (length(.subset2(.data, "groups")) == 0L || is_rowwise_gpu(.data) || !is.function(caller)) {
    return(invisible())
  }
  # (a caller from another namespace is none of them: spares the lookups below)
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

# A zero-column table with rows: there is no column to size a constant `mutate(b = 1)`
# against, so mutate() and transmute() hand the call to dplyr (no data moves), whose
# tidyselect then sees exactly the user's columns: if_all() over nothing is TRUE,
# if_any() FALSE.
is_zero_column_with_rows <- function(.data) {
  n <- .subset2(.data, "nrow")
  length(current_schema(.data)$names) == 0L && !is.null(n) && !is.na(n) && n > 0L
}
