# cuplyr (development version)

cuplyr now installs without a compiler. Its GPU code is a separate library that
you get with `cuplyr_install()`, as a download or built on your machine. Run
that once after you upgrade, unless you use the conda package. `read_csv_gpu()`
is new and reads CSV files on the GPU. Reading parquet files and moving data
between R and the GPU got faster. cuplyr now needs dplyr 1.2.0 or later. An
upgrade can break a script that calls `cuplyr::bind_rows()` or
`install_cuplyr()`, or that relies on a result that differed from dplyr's.

## Breaking changes

* `bind_rows()` and `bind_cols()` are no longer exported, so loading cuplyr
  after dplyr no longer masks dplyr's functions. Write `dplyr::bind_rows()` and
  `dplyr::bind_cols()` in place of `cuplyr::bind_rows()` and
  `cuplyr::bind_cols()`, or attach dplyr and write `bind_rows()`. dplyr's
  functions, `rbind()` and `cbind()` still bind GPU tables on the GPU (#304).

* Installing cuplyr no longer compiles its GPU code. That code is now a separate
  library, the GPU binding, which you get with `cuplyr_install()` or as part of
  the conda package. Without it the package still loads, `has_gpu()` is `FALSE`,
  and a call that needs the GPU stops with an error that says what to do (#178,
  #180).

* cuplyr needs dplyr 1.2.0 or later (#76).

* `install_cuplyr()`, `detect_environment()` and `diagnose_loader()` are defunct
  and stop with an error, and `install.sh` no longer installs anything. Use
  `install.packages("cuplyr")` and then `cuplyr_install()`, or
  `cuplyr_install(source = TRUE, prefix = ...)` in place of the `method` and
  `configure_args` arguments; for `repo` and `ref`, install the version of the
  package you want first. `cuplyr_backend_info()` replaces `diagnose_loader()`,
  and `detect_environment()` has no replacement (#184, #280).

* `infer_schema()` is deprecated and will be removed in a later release. To see
  a table's columns and types, use `names()` or `glimpse()` (#172).

* `inner_join()` and the other joins of lazy tables, which are the default,
  raise the error of `unmatched = "error"`, or of a `relationship` such as
  `"one-to-one"`, when the plan runs, for example at `collect()`, and no longer
  when you call the join. A join that runs on the CPU, such as one on factors
  with different levels, still raises it when you call it. To check at once,
  pipe the join into `compute()` (#112).

* `year()`, `month()`, `yday()` and `wday()` from lubridate return doubles on a
  GPU table, as in lubridate, instead of integers. `second()` returns a double
  that keeps the fraction, `59.25` and not `59L`. If you need an integer, wrap
  the call in `as.integer()`, which runs it on the CPU (#74, #197).

* `roll_min()` and `roll_max()` return the type of their input. The type used to
  depend on where the call ran. On the GPU, data.table's `frollmin()` and
  `frollmax()` return a double, as in data.table, and with `na.rm = TRUE` they
  give `Inf` or `-Inf` for a complete window of only missing values. `?roll` has
  the types and the differences that remain (#171).

* `if_else()`, `case_when()` and `coalesce()` give dplyr's own error for values
  that can't be combined, such as a character and a number. `case_when()` also
  follows dplyr for conditions of one value: `NA ~ x` works, with dplyr's
  deprecation warning, and a call with only such conditions and a column as
  `.default` is an error where it used to return a value. Write
  `if (n() == 1) "single" else a`, which runs on the CPU, instead of
  `case_when(n() == 1 ~ "single", .default = a)` (#140).

* `lag()`, `lead()`, `na_if()`, `replace_when()` and `replace_values()` raise
  dplyr's error for a constant, or a value from a column, that doesn't fit the
  type of `x`. With an integer `i` and a double `d`, `lag(i, default = 0.5)` and
  `replace_when(i, i == 1L ~ d)` used to cut the value to a whole number. To
  keep the fraction, make `x` a double, as in
  `lag(as.double(i), default = 0.5)`, which runs on the CPU (#272).

* `bind_rows()` and the set operations, such as `union()`, give dplyr's error
  for two ordered factors with different levels, or an ordered factor and a
  plain one. They used to combine them; convert the columns with
  `as.character()` first. A factor with no levels, such as `factor(NA)`, next to
  one with levels no longer makes the GPU unusable for the session (#269).

* `tbl_gpu()`, `as_tbl_gpu()`, `collect()` and `compute()` stop on an argument
  they don't know, such as a misspelled `lazzy = FALSE`. `lazy` has to be named:
  write `tbl_gpu(df, lazy = FALSE)`, not `tbl_gpu(df, FALSE)` (#286).

* `pivot_longer()`, `drop_na()` and most other tidyr verbs stop on a GPU table
  with an error that says to `collect()` first, or names the dplyr verb that
  does the job on the GPU. Most of them already failed, but `replace_na()`
  returned the table unchanged (#305).

* `duplicated()`, `anyDuplicated()`, `unlist()` and `str()` on a GPU table stop
  with an error and a hint, where they used to give wrong answers. Use
  `distinct()`, `pull()` or `glimpse()`, or `collect()` first. `summary()` now
  collects the table and summarises the result (#284).

## Installation and requirements

* `cuplyr_install()` downloads what cuplyr needs to use the GPU, apart from the
  NVIDIA driver: the RAPIDS and CUDA libraries and a prebuilt binding, about 435
  MB in all. You need no conda and no compiler, but a binding has to be
  published for your R version and system, and
  `cuplyr_backend_info()$binding_available` says whether it is (#179, #181,
  #309, #310, #313).

* `cuplyr_install(source = TRUE, prefix = )` builds the binding on your machine,
  for an R version or Linux system without a prebuilt one. It needs a conda or
  pixi environment with RAPIDS 26.02 or later, a C++ compiler, `make` and the
  CUDA compiler (#183, #280, #306, #309, #334, #373).

* `cuplyr_backend_info()` shows which binding is in use, or why none is. cuplyr
  loads it with `library(cuplyr)` or at the first call that needs the GPU. If
  that fails, the error of a call that needs the GPU says how to fix it.
  `cuplyr_runtime_audit()` checks the installed files, and
  `cuplyr_cache_clean()` removes those that no installed cuplyr uses (#179,
  #180, #310, #358).

* `check_deps()` reports only what applies to your setup. With `source = TRUE`
  it checks what a source build needs, and with `verbose = TRUE` it prints what
  it looked at (#252, #374).

* `vignette("installation")` is new: the requirements, each way to install, and
  what the loading errors mean (#184, #306).

## New features

* `read_csv_gpu()` reads a CSV file on the GPU and, for most well-formed files,
  gives the columns and values of `readr::read_csv()`. A lazy table reads only
  the columns your pipeline uses, but a `filter()` runs after the read. It reads
  one file per call, and `?read_csv_gpu` lists the differences from readr (#226,
  #401).

* `collect(n = )` brings back only the first `n` rows, cut on the GPU before the
  copy. `print()` and `format()` also take `n`, the number of values to show per
  column (#286).

* `as_tbl_gpu()` makes a GPU table from a matrix, a list of columns or anything
  else `tibble::as_tibble()` accepts (#286).

* `filter()` on a lazy table can now run before an `arrange()`, a `rename()`, an
  inner, left or right join with any `relationship` and, when it reads only
  grouping columns, a grouped `summarise()` or window function, so that these
  work on fewer rows. It stays where moving it could change the result, a
  warning or an error, and `explain()` shows where it runs (#15, #112).

* `inner_join()` and the other joins of a lazy table with itself run the shared
  steps once when you `collect()`, so a warning from them comes once. Some steps
  can still run twice, and `vignette("query-optimization")` says which (#110).

* `mutate()` and `filter()` run more expressions on the GPU, such as
  `mean(x, na.rm = TRUE)`, and `%in%`, `n_distinct()` and `first()` of an
  `integer64` column. `?mutate.tbl_gpu` lists what runs there (#74).

* `write_parquet_gpu()` writes a table in slices, so a table with more rows than
  one row group (1e6 by default) needs less GPU memory (#34).

* `cuplyr_error_gpu_fatal` is the class of a CUDA error after which you have to
  restart R to use the GPU. Such an error used to be reported as running out of
  memory (#245).

* `readRDS()` and `load()` can't bring back the GPU data of a saved table. Using
  such a table now gives the error `cuplyr_error_table_invalid`, which says to
  `collect()` before saving (#285).

* `has_gpu()` is `FALSE` when a GPU is there but can't be queried, for example
  while another process has it in exclusive mode, and `gpu_details()` gives the
  reason. With the environment variable `CUPLYR_DISABLE_GPU` set to `"true"`,
  both report no GPU, so that you can test code that checks `has_gpu()`. Code
  that doesn't check still uses the GPU (#76, #138).

## Performance

* `tbl_gpu()` uploads a data frame of 1e7 rows with seven types of column in
  about a third of the time, and `collect()` brings it back in under half. On
  Linux systems whose `defrag` setting for memory pages is `defer`, which is not
  the usual one, `collect()` gains more: 1e7 rows of four numeric columns take
  41 ms instead of 75 (RTX 5070). `?collect.tbl_gpu` explains the setting (#8,
  #417).

* `collect()` and `pull()` are faster for text that repeats. 1e6 rows of 50,000
  distinct strings take a quarter of the time (#410).

* `arrange()`, grouped `summarise()`, window functions, `distinct()` and, in an
  ungrouped `summarise()`, `n_distinct()` skip work on large tables whose rows
  are already in order. At 1e7 rows with integer keys, `arrange()` is 6 times as
  fast, `n_distinct()` 13 times, `distinct()` 2 times, window functions 1.9
  times and `summarise()` 1.6 times. On unsorted data the check adds about 0.05
  ms, and `?arrange.tbl_gpu` says which columns don't gain (#16).

* `arrange()` and window functions are faster when they sort first by text that
  repeats a lot: 1e6 rows with 50,000 distinct values sort in about a fifth of
  the time. Some text takes longer than before, up to 1.9 times, and
  `?arrange.tbl_gpu` says which (#409).

* `filter()`, `mutate()`, `summarise()` and other verbs spend less time in R on
  each call. On a table of 1,000 rows, `filter()` takes about 11% less time,
  `mutate()` 19%, a grouped `summarise()` 8%, and a lazy pipeline of five verbs
  and `collect()` 16% (#8, #126).

* `read_parquet_gpu()` is faster for wide files, many small files and files from
  DuckDB or arrow. On an RTX 5070:
  - 300 integer columns read in about 3 ms instead of 16;
  - 50 small files read in about 7 ms instead of 16;
  - a DuckDB file of seven columns and 1e6 rows reads in about 11 ms instead of
    16, and with gzip in 28 instead of 79.

  Files of about 1,000 rows can take up to 0.1 ms longer (#301, #411).

* `read_parquet_gpu()` now uses up to four CPU threads for files that a GPU is
  slow at, and the new option `cuplyr.parquet_host_threads` sets how many. From
  files with very large pages, long or mostly different text reads up to 6 times
  as fast: on an RTX 5070, 1e6 different names from a DuckDB file take about 7
  ms instead of 25 (#411).

* `read_parquet_gpu()` needs less GPU memory for large files with factors from
  `write_parquet_gpu()`: 59 MB instead of 156 for ten factors of 1e6 rows.
  `?read_parquet_gpu` says which reads gain (#411).

* `head()`, `tail()`, `slice()` and `collect(n = )` on a lazy parquet table read
  only the part of the file that holds their rows. On an RTX 5070 the first ten
  of 1e6 rows of a DuckDB file take about 1.2 ms instead of 9.6. Damage in the
  rest of the file can then go unnoticed, and
  `options(cuplyr.parquet_pushdown = FALSE)` reads the whole file.
  `?read_parquet_gpu` says which steps still need all of it. A `filter()` no
  longer repeats a condition that the parquet reader has applied (#109, #412).

## Minor improvements and bug fixes

* `grepl()`, `sub()` and `gsub()` give R's result for a regular expression, or
  run on the CPU. Before, `[[:digit:]]` never matched, `.` didn't match a
  newline, `\\1` in a replacement was inserted as text, and some patterns could
  make the GPU unusable. `\\w` and `\\b` still treat some characters differently
  from R, as `?mutate.tbl_gpu` explains (#265, #266, #330).

* `sum()` and `mean()` of doubles give base R's value when the sum overflows on
  the way but the result fits, as in `mean(c(1e308, 1e308))`. On a rowwise table
  they can still overflow, and `?summarise.tbl_gpu` says which other functions
  can. The last bits can still differ from base R (#67, #263).

* `!`, `&` and `|` read `NaN` as missing, as base R does. Joins on `>=`, `<=`,
  `between()` and the like match a `NaN` key to a `NaN` key under
  `na_matches = "na"`, as dplyr does (#67).

* `^` follows R's rules for special values: `x^0` and `1^y` are 1, also for
  `NA`. The last bit of a power can still differ from R's. `cumprod()` of an
  integer column no longer wraps around past 2^63 (#123, #268).

* `sqrt()`, `log()`, `+` and other math on a character value raise dplyr's error
  when you call the verb (#115, #194).

* `mutate()` keeps the groups it started with when it overwrites a grouping
  column and then uses a window function, as dplyr does. With `.keep = "used"`
  or `"unused"`, a column read only as an `order_by` key counts as used (#68,
  #267).

* `mutate()`, `transmute()` and `add_tally()` no longer hang when they need the
  CPU inside a `%>%` pipe or another verb's argument (#375).

* `grepl()`, `substr()`, `lag()`, `slice()` and similar functions use a column,
  and not a variable of the same name, in arguments such as `pattern`, `n` and
  `default`, as dplyr does. Write `.env$name` to get the variable, which they
  used before (#223).

* `paste0()` pastes a named `sep` as one more value, as R does, and `paste()`
  and `paste0()` of a single value no longer fail (#139).

* `case_when()`, `case_match()`, `recode_values()`, `replace_values()` and
  `replace_when()` accept a trailing comma and an empty default. A formula
  spliced into `recode_values()`, `case_match()` or `replace_values()` with
  `!!!` uses the variables of the place where you wrote it, not of the place
  where you call `mutate()`. `if_else(l, NA, NA)` is logical, as in dplyr (#215,
  #270, #372).

* `dplyr::bind_rows()` and the set operations accept an all-`NA` logical column
  next to text, a factor, a `Date` or a `POSIXct`, and give it that type.
  `dplyr::bind_rows()` and `dplyr::bind_cols()` also accept an input named
  `call` (#274, #363, #385).

* `bind_rows()`, the set operations and the joins name the types of columns that
  can't be combined as dplyr's errors do. When they combine a `Date` with a
  `POSIXct`, a `Date` before the year 0 or after 9999 becomes `NA`, as in dplyr
  (#133, #332).

* `inner_join()` and the other joins no longer ignore a named `unmatched` value,
  such as `c(x = "error")`. Their `relationship` errors and many-to-many warning
  name the same row as dplyr's (#263, #385).

* `union()` and `union_all()` keep a table's `.drop = FALSE` setting, as in
  dplyr. `filter()` and `slice()` with `.preserve = TRUE` keep the groups of
  unused factor levels on a table grouped with `.drop = NA` (#68, #77).

* `print()`, `format()` and `glimpse()` show the columns of a GPU table as
  `glimpse()` shows a tibble's. `n_groups()` takes about 1 ms instead of 14 for
  1e6 rows with 2e5 distinct strings (#77).

* A `collect()`, `pull()` or `print()` that fails or is interrupted no longer
  keeps the table's GPU memory in use until R closes (#419).

* `read_parquet_gpu()` gives the right values for files whose gzip or zstd pages
  are made of several parts. Before, some values were arbitrary, without an
  error (#424).

* `read_parquet_gpu()` reads files with a BYTE_STREAM_SPLIT page in which every
  value is missing. With `PARQUET_VERSION V2` DuckDB writes one for each row
  group in which a column of doubles or floats has no value. Before, the read
  failed with "Parquet data decode failed" (#414).

* `read_parquet_gpu()` checks a file's statistics before a `filter()` uses them
  to skip rows, so malformed ones no longer lose rows or crash the session. A
  page index that doesn't fit the file is an error that names the file, where it
  used to make the GPU unusable. With a page index, an empty row group no longer
  ends the R session, and text sizes that don't add up no longer give wrong
  strings (#33, #411).

* `?cuplyr` is a new help page that lists where to start, and the other help
  pages have more examples. The installed vignettes show real output, with new
  timings in `vignette("performance")` and new memory measurements in
  `vignette("memory")` (#32, #138, #307, #404).

# cuplyr 0.2.0

cuplyr 0.2.0 brings most of dplyr to the GPU. Nearly every dplyr verb now
works on a `tbl_gpu`, cuplyr's GPU table. Most run on the GPU, and the rest
run in dplyr on the CPU with the same result. GPU tables are lazy by default,
so an optimizer runs the whole pipeline at `collect()`. Also new: `join_by()`
joins, window and rolling functions, `across()`, `rowwise()`, set operations,
Parquet files on the GPU, exact `integer64` columns and a conda package.
cuplyr now needs RAPIDS libcudf 26.02 or later and a GPU with compute
capability 7.5 or higher.

## Breaking changes

* GPU tables are lazy by default. `tbl_gpu()` returns a lazy table, each verb
  records a step, and `collect()`, `compute()` or `print()` run the plan.
  Errors in a verb's arguments are still raised by that verb, but dplyr's
  warnings, such as integer overflow or a many-to-many join, come when the
  plan runs, at every `print()` too. For eager tables, set
  `options(cuplyr.exec_mode = "eager")` or pass `lazy = FALSE`.

* On a lazy table with pending steps, `nrow()` and `dim()` run the plan,
  while `gpu_object_info()` and `gpu_memory_usage()` count the rows of the
  table it was made from and `verify_gpu_data()` can return `FALSE`. Call
  `compute()` first.

* cuplyr needs RAPIDS libcudf 26.02 or later and is tested on 26.10. RAPIDS
  25.12 is no longer supported (#94).

* The minimum GPU is compute capability 7.5 (Turing). The conda package and
  the pixi and conda install routes use a CUDA 13 build of RAPIDS, which has
  no code for Volta (#150).

* Results that differed from dplyr now match it:
  - Grouping follows dplyr. `summarise()` drops only the last grouping column
    by default (`.groups = "drop_last"`, with a message like dplyr's),
    `select()` keeps the grouping columns, joins keep `x`'s groups,
    `bind_rows()` keeps the first input's groups, `collect()` returns a
    `grouped_df`, and `tbl_gpu()` keeps the groups of a `grouped_df`. In 0.1.1
    each of these dropped the groups. `ungroup(x, col)` removes only `col`;
    0.1.1 removed every group.
  - `group_by()` evaluates its arguments as dplyr does. A tidyselect helper
    needs `pick()`, as in `group_by(pick(all_of(cols)))`, and a string such as
    `group_by("x")` makes one constant group; 0.1.1 took both as column names.
    `group_by()` with no arguments removes the grouping; 0.1.1 kept it.
  - `select(new = old)` renames the column; 0.1.1 kept the old name.
  - `summarise()` aggregates follow R's `na.rm = FALSE` default, so a group
    with an `NA` gives `NA`.
  - An ungrouped `summarise()` of zero rows, such as after a `filter()` that
    keeps none, returns one row, where `sum()` gives 0; 0.1.1 returned no
    rows.
  - `arrange(desc(x))` puts `NA` last, and `arrange(.by_group = TRUE)` sorts
    the group columns ascending, as dplyr does.
  - Grouped `summarise()` returns groups sorted by their keys, not in hash
    order, and keeps rows whose key is `NA` as a last group; 0.1.1 dropped
    those rows.
  - `full_join()` fills the keys of rows found only in `y`; 0.1.1 left them
    `NA`.
  - Integer `+`, `-` and `*` return integers, not doubles. An overflow gives
    `NA` with R's warning.
  - In `summarise()`, `sum()` of integers or logicals, such as `sum(x > 0)`,
    and an ungrouped `n()` return integers, not doubles, and `min()` and
    `max()` of a logical column return integers, not logicals. A `sum()` too
    large for an integer is a double, as in R.
  - `NaN` stays `NaN`; it used to become `NA` on upload.
  - `integer64` columns are exact and collect to `bit64::integer64`; they used
    to be uploaded as doubles, which corrupted them.
  - `POSIXct` columns keep their time zone instead of coming back in UTC.
  - A GPU table made from a `data.frame` collects to a `data.frame`, with its
    attributes.
  - Factor columns stay factors after `select()`, joins, `bind_rows()`,
    `bind_cols()`, a lazy `mutate()` and as `summarise()` group keys, and
    ordered factors stay ordered; 0.1.1 returned integer codes, or plain
    factors. Joins match factor keys by their labels; 0.1.1 matched the codes,
    which paired the wrong rows when the two tables' levels differed.

* Uploading a column with no GPU type (`difftime`, `hms`, `ts`, `POSIXlt`, a
  list, a matrix with several columns, ...) raises an error that names the
  column, instead of losing its class. So does a verb that makes a `difftime`
  on the CPU, such as `end - start` on dates. Returning such columns is an
  open issue (#65).

* `print()` uses a tibble-style `# A tbl_gpu: n x m` header, R type labels and
  factor labels.

* `show_query()` is now a method for dplyr's generic. Its argument is `x`, and
  it prints the plan as R code and returns `x` invisibly.

* `$`, `[[` and `length()` of a GPU table give its columns, as for a data
  frame, and `names<-` accepts `NA` and empty names. In 0.1.1, `$`, `[[` and
  `length()` gave the object's internal fields, such as `x$schema` and
  `x$ptr`, and `names<-` refused those names (#4). `split()`, `with()`,
  `subset()`, `t()`, `as.environment()`, `is.na()` and `anyNA()` of a GPU
  table raise an error; they used to act on the internal fields.

## Installation and requirements

* cuplyr is available as a conda package, `r-cuplyr`, on the `bbtheo` channel
  on anaconda.org. It is a binary for RAPIDS 26.10 and CUDA 13 that needs an
  NVIDIA driver for CUDA 13 but no CUDA toolkit or compiler. Install it with
  conda, mamba or pixi; the README has the commands (#135).

* `install.sh` and `install_cuplyr()` build cuplyr against libcudf from pixi,
  conda or the system (`--method=` picks one). The conda route installs
  RAPIDS 26.10 for CUDA 13 with the CUDA compiler, and the pixi environments
  carry the CUDA 13 build tools, so neither needs a system toolkit (#157).

* `./configure` stops with a clear message when libcudf is older than 26.02,
  and prefers the CUDA toolkit of a conda or pixi environment (#38, #94).

* New `check_deps()` checks the driver, CUDA toolkit, libcudf and R packages,
  `verify_installation()` runs a small GPU round trip, and `diagnostics()`
  reports versions, the GPU, the memory resource and every option for a bug
  report, as text or JSON. `diagnose_loader()` shows how cuplyr's shared
  library resolves libstdc++, libcudf and libcuda (#14, #49).

## New features

### Verbs

* Anything with no GPU form runs in dplyr on the CPU instead of failing.
  `options(cuplyr.fallback = "warn")` reports each fallback with its reason
  and the data moved; `"error"` forbids them.

* Newly on the GPU: `filter_out()`, `transmute()`, `rename()`,
  `rename_with()`, `relocate()`, `distinct()`, `pull()`, `count()`,
  `tally()`, `add_count()`, `add_tally()`, `reframe()`, the `slice()`
  family, `top_n()`, `sample_n()`, `group_split()`, `group_trim()`,
  `group_data()` and the other grouping functions, `rowwise()`, the
  `rows_*()` verbs and the `_at()`, `_all()` and `_if()` verbs.

* `group_map()`, `group_modify()`, `group_nest()`, `nest_by()`, `nest_join()`
  and `do()` run on the CPU.

* `.by` works in `mutate()`, `filter()`, `summarise()`, `reframe()` and the
  `slice()` family, and grouped verbs run per group on the GPU. `group_by()`
  takes computed keys and `.drop = FALSE`.

* `rowwise()` runs elementwise expressions and row aggregates such as
  `sum(c_across(a:e))` on the GPU. On 1e5 rows that takes milliseconds,
  where dplyr takes about twenty seconds.

* `[`, `[<-` for whole columns, `as.data.frame()`, `as_tibble()`,
  `glimpse()`, `head()`, `rbind()`, `cbind()`, `vctrs::vec_slice()`,
  `vctrs::vec_size()`, `dplyr::bind_rows()` and `purrr::map_dfr()` work on
  GPU tables.

### Lazy plans

* The optimizer now also prunes unused columns below `summarise()`,
  `arrange()` and other barriers.

* `explain()` and `show_query()` print the plan as R code without running it,
  including the columns a Parquet scan reads and the reason for each CPU
  fallback (#10).

* Printing a lazy table runs the whole plan to show the first rows and keeps
  nothing; a plan over a Parquet file prints its schema unless it only selects
  or renames columns.

* A step whose result type or error depends on the data (an integer `sum()`,
  a join with `unmatched = "error"`) runs at the verb, as in eager mode;
  `options(cuplyr.plan_break = "warn")` reports it.

### Expressions

* `filter()`, `mutate()` and `summarise()` share one expression engine that
  runs on the GPU:
  - arithmetic, comparisons, logic, `%in%`, `is.na()`, `is.nan()`,
    `between()`, `near()` and math functions, `round()` with R's rule;
  - `if_else()`, `case_when()`, `case_match()`, `coalesce()`, `na_if()`,
    `recode()` and dplyr 1.2's `recode_values()`, `replace_values()`,
    `replace_when()`, `when_any()` and `when_all()`;
  - window functions: `lag()`, `lead()`, the ranking and cumulative
    functions, `consecutive_id()`, `first()`, `last()`, `nth()`,
    `order_by()` and grouped aggregates such as `x - mean(x)`;
  - summaries: `median()`, `quantile()`, `n_distinct()`, `any()`, `all()`
    and the rest, of any expression and with arithmetic around them (#22);
  - base string functions: `paste()`, `substr()`, `nchar()`, `toupper()`,
    `trimws()`, `grepl()`, `sub()`, `gsub()`, `startsWith()`, ...;
  - factor comparisons with labels and `as.character()`;
  - `Date` and `POSIXct` literals, casts and `date + n`, lubridate's date
    parts (`year()`, `hour()`, `wday()`, ...) and fixed-unit `floor_date()`,
    `ceiling_date()` and `round_date()`.

* `across()`, `if_any()`, `if_all()`, `cur_group_id()` and `cur_column()` run
  on the GPU; `pick()` as a data frame and `cur_group()` run on the CPU.

* A function of your own named like one cuplyr runs on the GPU (`mean()`,
  `lag()`, ...) is the one called, as in dplyr.

### Joins and set operations

* The mutating joins, `semi_join()`, `anti_join()` and `cross_join()` run on
  the GPU, with `join_by()` equality, inequality, `between()`, `within()`,
  `overlaps()` and `closest()` conditions. `multiple`, `unmatched`,
  `relationship`, `na_matches`, `keep` and `suffix` follow dplyr, and keys of
  different types combine by vctrs' rules, an all-`NA` key included (#70).

* `union()`, `union_all()`, `intersect()`, `setdiff()`, `symdiff()` and
  `setequal()` run on the GPU. `bind_rows()` follows vctrs' type rules and
  binds factors to the union of their levels. Binds and set operations return
  a lazy table when any input is lazy (#20, #70).

### Parquet

* New `read_parquet_gpu()` and `write_parquet_gpu()` read and write Parquet
  files on the GPU; only compressed bytes cross the PCIe bus.

* A lazy read reads only the columns the plan uses and skips row groups for
  simple filters on integer, `integer64`, `Date` and `POSIXct` columns.
  `options(cuplyr.parquet_pushdown = FALSE)` turns this off; use it for
  untrusted files, as malformed statistics can crash the session.

### Types

* `integer64` comparisons, sorting, grouping, joins and binds run exactly on
  the GPU; arithmetic and aggregates follow bit64 on the CPU.

* `NaN` counts as missing in `is.na()`, comparisons, `arrange()` and the
  `na.rm = TRUE` reducers, as in R.

* An infinite or out-of-range `Date` or `POSIXct` value warns on upload and
  becomes `NA`; it used to give `NA` or a wrong date silently.

* Columns keep their element names, attributes and one-column matrix shape
  by dplyr's rules, and tables with rows but no columns work (#19, #21, #56).

* Strings go to the GPU as UTF-8, and columns with more than 2 GiB of
  characters work.

### Rolling windows

* New `roll_mean()`, `roll_sum()`, `roll_min()`, `roll_max()` and `roll_sd()`
  run on the GPU in `mutate()` and `filter()`, grouped or not, in time that
  doesn't depend on the window width. `data.table::frollmean()` and its
  siblings work as aliases. New `roll_median()` matches `stats::median()`
  exactly and runs on the CPU.

### Options, errors and memory

* New `cuplyr_options()` lists every option with its value and where it came
  from; `?"cuplyr-options"` documents them. An invalid value warns once, with
  class `cuplyr_warning_invalid_option`, and the default is used.

* Errors and warnings have dplyr's class, message and call for missing
  columns, calls dplyr rejects and the `min()` and `max()` warnings for empty
  groups. Errors in `mutate()` carry dplyr's class and its `In argument:`
  context (#13, #20, #24, #28, #30, #69).

* cuplyr installs CUDA's stream-ordered (`"async"`) memory resource when it
  loads. It reserves a quarter of the free GPU memory, at most 1 GiB, and
  keeps the memory of freed tables for reuse, so other processes see it as
  used until `gpu_gc()` returns it to the device and reports it in
  `released_bytes`. Each call frees its temporary GPU tables when it returns.
  Before loading, set `options(cuplyr.memory_resource = "pool")` for RMM's
  pool, `cuplyr.pool_initial` to reserve less, or `cuplyr.release_threshold`
  to release memory automatically (`vignette("memory")`).

* `gpu_memory_state()` reports the memory resource, `pool_bytes` and
  `pool_used_bytes`. `used_bytes` counts the memory the resource holds, so it
  no longer falls when a table is freed, and the `freed_bytes` of `gpu_gc()`
  counts memory freed inside the resource.

* New `gpu_sync()` waits for queued GPU work, for timing. A step that runs out
  of GPU memory is retried once after garbage collection, and the final error
  says what helps (#13).

* Loading cuplyr sets the environment variable
  `LIBCUDF_USE_DEBUG_STREAM_POOL` unless it is set, so that Parquet reads
  don't slow later verbs (`?read_parquet_gpu`).

* New `vignette("performance")` and `vignette("memory")`, and
  `vignette("query-optimization")` matches the optimizer. Help-page examples
  run (#39).

## Performance

* Recording a `mutate()` on a lazy table no longer slows down as the plan
  grows, and a column passed through a verb is shared instead of copied.

* Each `filter()` or `mutate()` call runs as one fused GPU kernel where it can,
  and computes a repeated `round()`, `%in%` or string call once (#17).

* A lazy `arrange(x) |> head(n)` on one numeric or date key, and
  `slice_min()`/`slice_max()` (grouped too), use a top-k selection instead of
  a full sort.

## Minor improvements and bug fixes

* `right_join()` works (it failed on every call) and returns dplyr's row
  order and keys.

* `summarise()` accepts `dplyr::n()` and `stats::sd()`, names an unnamed
  expression after its text, and works lazily with `sd()` and `var()`.

* Lazy plans with chained joins, or a `mutate()` that overwrites a column,
  give the right result.

* The namespace loads with only its stated dependencies (it failed when utils
  was not attached, which `R CMD check` reports), `rowwise()`'s method takes
  `data` like the generic, and the C++ code no longer uses the APIs libcudf
  26.10 deprecates (#166).

* `?tbl_gpu` explains what a GPU table is and how to work with one: lazy by
  default, `collect()`, `compute()`, `explain()`, eager mode and the column
  types. The verbs' help pages say what runs on the GPU, what runs in dplyr
  on the CPU and where the result differs from dplyr, without internal
  development notes (#159).

# cuplyr 0.1.1

## Bug fixes

* `collect()` now correctly restores factor columns with their original levels. Previously, factor columns were returned as integer codes instead of factors (#3).

* `names<-()` now validates the replacement value before assignment. It errors if the new names have wrong length, contain `NA` values, empty strings, or are not character (#4).

## Build system

* Fixed CCCL (CUDA Core Compute Libraries) header detection for RAPIDS 25.12+ in pixi/conda environments where headers are located in a `rapids/` subdirectory. The configure script now automatically detects `<cuda/stream_ref>` and related headers.

* Reordered include paths so CUDF/RMM headers take precedence over system CUDA headers, ensuring consistent CCCL versions.

## Documentation

* Added pkgdown documentation site with vignettes for getting started, complex analysis workflows, and query optimization.

# cuplyr 0.1.0

## Lazy evaluation

* `tbl_gpu()` gains a `lazy` argument to enable deferred execution. Operations build an AST (Abstract Syntax Tree) that is optimized and executed only when `collect()` or `compute()` is called. Set globally with `options(cuplyr.exec_mode = "lazy")` or `CUPLYR_EXEC_MODE=lazy` environment variable.

* Added an AST optimizer that applies multiple optimization passes before execution:
  - Projection pruning: push column selection close to data sources
  - Mutate fusion: combine consecutive mutate operations
  - Dead column pruning: remove unused intermediate columns
  - Filter pushdown: move filters earlier in the pipeline, including across joins
  - Filter reordering: execute cheaper filters first
  - Filter fusion: combine multiple filters into single GPU kernel

* `compute()` executes pending lazy operations and keeps the result on GPU.

* `collapse()` inserts an optimization barrier without executing.

* `as_lazy()` and `as_eager()` switch execution modes mid-pipeline.

* `is_lazy()` and `has_pending_ops()` check the current execution state.

* `show_query()` displays the pending operation tree for debugging.

## Join operations

* Added `inner_join()`, `left_join()`, `right_join()`, and `full_join()` for combining GPU tables (#2). Joins support automatic key detection (natural join), named vectors in `by` for different key names, `suffix` for column name conflicts, `keep` for retaining join keys, and `copy` to auto-transfer data frames to GPU.

## Bind operations

* Added `bind_rows()` for vertically combining GPU tables with automatic schema unification and type promotion.

* Added `bind_cols()` for horizontally combining GPU tables with `.name_repair` for duplicate column handling.

* Both bind functions automatically materialize lazy tables before binding.

# cuplyr 0.0.1

Initial release of cuplyr, a GPU-accelerated dplyr backend using NVIDIA's libcudf library.

## Core functionality

* `tbl_gpu()` transfers R data frames to GPU memory, returning a `tbl_gpu` object that works with dplyr verbs.

* `collect()` transfers GPU data back to R as a tibble.

* `as_tbl_gpu()` coerces data frames to GPU tables.

* `is_tbl_gpu()` tests if an object is a GPU table.

## dplyr verbs

* `filter()` supports scalar comparisons (`x > 5`, `x == "a"`) and column-to-column comparisons (`x > y`). Supports boolean vectors as filter masks.

* `select()` supports column selection by name, position, and tidyselect helpers.

* `mutate()` supports arithmetic operations (`+`, `-`, `*`, `/`, `^`) with scalars and between columns. Supports left-associative chains (e.g., `a + b + c`).

* `arrange()` sorts by one or more columns with `desc()` support for descending order. Supports `.by_group = TRUE` for grouped tables.

* `group_by()` sets grouping metadata for subsequent aggregation. `ungroup()` removes grouping.

* `summarise()` computes grouped aggregations with support for `sum()`, `mean()`, `min()`, `max()`, `n()`, `sd()`, and `var()`. Supports expressions inside aggregation functions (e.g., `sum(x > 0)`).

## Type support

* Supported R types: numeric (FLOAT64), integer (INT32), character (STRING), logical (BOOL8), Date (TIMESTAMP_DAYS), and POSIXct (TIMESTAMP_MICROSECONDS).

* factor columns are converted to INT32 codes.

* integer64 columns are converted to FLOAT64 with a warning about precision loss for values exceeding 2^53.

## GPU memory utilities

* `gpu_memory_usage()` estimates GPU memory footprint of a `tbl_gpu` object.

* `gpu_memory_state()` returns current GPU memory usage (total, free, used).

* `gpu_gc()` forces garbage collection to free GPU memory from unreferenced tables.

* `gpu_object_info()` returns detailed information about a GPU table.

* `verify_gpu_data()` confirms data resides on GPU, not in R memory.

* `gpu_size_comparison()` compares R object size vs GPU data size.

## GPU information

* `has_gpu()` checks if a compatible GPU is available.

* `gpu_details()` returns GPU device information (name, compute capability, memory).
