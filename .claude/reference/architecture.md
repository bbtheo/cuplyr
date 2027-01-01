# cuplyr architecture reference

How the code works, for anyone about to read or change it. Process rules and commands are in
`.claude/CLAUDE.md`, contributor setup in `.github/CONTRIBUTING.md`. Files and concepts are named
rather than every helper: grep for the concept. When this file and the code disagree the code
wins, and this file gets fixed in the same change.

## How a verb runs

```
dplyr verb -> dots parsed to IR (R/ir.R) -> one AST node (R/ast.R) -> push_op() (R/execute.R)
  eager:  lower_and_execute() (R/lower.R) at once, no optimizer
  lazy:   the node becomes $lazy_ops; compute()/collect() run optimize_ast() (R/optimizer.R),
          then lower_and_execute()
no GPU form:  gpu_fallback() (R/fallback.R) collects, runs dplyr's own verb, uploads the result
```

- `push_op()` (joins: `push_join()`) is the only place that branches on eager or lazy, and
  `lower_and_execute()` the only execution path. There are no separate eager and lazy
  implementations of a verb.
- Tables are **lazy by default**: `resolve_exec_mode()` takes the `lazy` argument, then
  `options(cuplyr.exec_mode)`, then `CUPLYR_EXEC_MODE`. A result carries its input's mode. A
  multi-table verb's result is lazy when any GPU input is; a data frame input never decides it.
- Only `compute()` (and `collect()` through it) runs an optimized plan. `explain()`/`show_query()`
  call the optimizer to print the plan and run nothing.
- `dim()`/`nrow()` of a lazy table with pending steps run the plan (on the GPU, the caller's table
  is untouched); `ncol()` comes from the schema. Internal code that wants a cheap size calls
  `base_dim()`, which never executes.
- `print()`/`glimpse()` of a lazy table run the plan once, show it and keep nothing; a failing
  plan is reported, not raised. A plan over a file is never run for a preview.
- A fallback is always the **whole call with the user's original dots**, never half of it, so
  dplyr gives its own result or its own error. A CPU result comes back through `tbl_gpu()`; one
  with a list or data frame column stays a plain tibble.
- A few eager verbs need several nodes (a window `mutate()` is window -> mutate -> select).
  `push_chain()` lowers them as one execution, so frame metadata is carried once and errors name
  the chain.

## The `tbl_gpu` object

`new_tbl_gpu()` (`R/tbl-gpu.R`) is the only constructor. The fields after `lazy_ops` exist only
when they apply, so an ordinary table pays one `NULL` test for each.

| Field | Holds |
|---|---|
| `ptr` | external pointer to a `GpuTable` (`NULL` for a lazy join or file scan) |
| `schema` | `names`, `types` (GPU type strings), and per-column metadata: `factor_levels`, `tz` |
| `groups`, `group_drop` | `group_by()` columns and `.drop`: metadata only, applied by the verb that groups |
| `exec_mode`, `lazy_ops` | `"lazy"` or `"eager"`; the pending AST |
| `nrow` | row count of a table with no columns |
| `fixed_keys` | group keys that may have no rows, see "Groups" |
| `unspecified` | names of columns uploaded from `vctrs::unspecified()` |
| `bare_df` | the table came from a plain data.frame and collects as one |
| `rowwise` | `TRUE` on a rowwise table: `groups` then holds the rowwise vars, **which are not groups** |
| `col_attrs` | element names and extra attributes of columns |
| `origin` | text history of a CPU step, for `explain()` |

- **Field access.** For user code `x$g` is a column. For package code (the caller's top
  environment is the namespace) the names in `tbl_gpu_fields` are the raw fields. Tests opt in
  through `.cuplyr_internal_access` (`tests/testthat/helper-gpu.R`); code elsewhere uses
  `unclass(x)$field`. On per-call paths read fields with `.subset2(x, "field")`: `$` walks the
  caller's environments. A new field goes in `tbl_gpu_fields`, and it may not appear on a table it
  doesn't apply to: the conformance harness recognises uploaded fixtures by their fields.
- **Dropping metadata is the safe default.** A constructor that leaves out `fixed_keys`,
  `col_attrs`, `unspecified` or a zone loses an attribute; one that copies it where it no longer
  holds gives a wrong result.
- **Zero-column tables.** libcudf can't hold rows without columns, so the count lives in `$nrow`.
  Every constructor that copies a table passes `nrow = x[["nrow"]]`. An unknown count is an error
  in `collect()` and most verbs, so a dropped count can't become a silent 0.
  `zero_column_result()` is the one builder. Joins and set operations with a zero-column side
  answer from the counts, or join on a one-column all-null stand-in made on the device.
- **Schemas must match the device.** The R type strings and the real column types have to agree. A
  new type means `gpu_type_from_r()` (`R/utils.R`), the upload and `collect_column()`
  (`inst/binding/src/transfer_io.cpp`), and round-trip tests.

## Types

| R | Schema type | Notes |
|---|---|---|
| logical, integer, double, character | BOOL8, INT32, FLOAT64, STRING | |
| Date | TIMESTAMP_DAYS | whole days only |
| POSIXct | TIMESTAMP_MICROSECONDS | UTC on the device, zone in `schema$tz` |
| factor | DICTIONARY32 (logical), INT32 (physical) | 1-based codes, labels in `schema$factor_levels` |
| integer64 | INT64 | exact; collects as a double (warning past 2^53) without bit64 |

**Common types.** `resolve_common_col_type()` (`R/bind.R`) is the one rule for `bind_rows()`, set
operations and join keys, and it is vctrs' rule: logical < integer < double, logical and integer
widen to INT64, a factor with a character is a character, two factors union their levels.
Everything else has no common type and raises dplyr's error: a number with a string, INT64 with a
double, an ordered factor with a plain one or with other levels. A Date next to a POSIXct becomes
a POSIXct. One exception, shared by joins, `bind_rows()` and the set operations: a logical column
that is all NA (vctrs' "unspecified") takes the type of a character, factor, `Date` or `POSIXct`
partner (`unspecified_partner_type()`, `R/bind.R`). Only the values say whether a column is one, so
the pair is checked on the data (`bool_column_unspecified()`); a `vctrs::unspecified()` column is
known (`$unspecified`) and needs no check.

**Factors.** cuplyr does not use libcudf's dictionary columns. A factor is an INT32 column of R's
codes, and `"DICTIONARY32"` exists only in the schema. `gpu_physical_type()` converts between the
two views.
- Code that talks to the column (null columns, casts) must pass the type through it: the C++ has
  no DICTIONARY32 case.
- Code that cares whether the column *is* a factor (the arithmetic guard, join key types, memory
  accounting) must not, or factors with different levels join as if they shared one integer
  domain.
- `gpu_remap_codes()` moves codes to another level order and `gpu_decode_factor()` gives the
  labels. Factor to string is always the decode, never `gpu_cast_column()`.
- Comparisons and `%in%` of a bare factor column with labels are rewritten to code comparisons at
  parse time. `as.character(f)` is native only when every level is UTF-8 and no non-UTF-8 literal
  sits in the same expression.

**Strings.** libcudf holds UTF-8 bytes. Every R string that becomes device data goes through
`r_strings.hpp`, and every string read back is marked UTF-8. A string column is a parent with one
offsets child.
- Offsets are INT32, or INT64 once the characters reach `cudf::strings::get_offset64_threshold()`.
  A libcudf result can be either, so never assume 32 bits.
- `strings_column_view::offsets()` and `chars_begin()` don't apply the view's `offset()`: row i of
  a sliced view is at `offset() + i`. Never use `col.data<char>()`, which adds that row count to a
  byte pointer.
- A 0-row strings column can have no children: check `num_children()` before `child(0)`.
- With large strings disabled, `tbl_gpu()` refuses an oversized column before anything is uploaded
  (`cuplyr_error_string_too_large`).

**Other libcudf types** come only from files. `collect_column()` is the one GPU to R converter,
behind `collect()`, the previews and slices. It never assumes `offset() == 0`, never returns a
silent NA and never raises: it marks the columns R can't hold or that lose precision, and
`raise_collect_issues()` (`R/collect.R`) raises once for all of them.

**Duplicated and blank names** are allowed on ungrouped tables only. `push_op()` refuses a by-name
node on such a table, with dplyr's message, unless `node_is_position_safe()` says it works by
position. `ast_select()` and `ast_rename()` take `positions =` there, and factor levels and zones
are matched by position. A new verb that builds a by-name node gets the error, not the first
column.

### Column names and attributes

The device holds values. What else R keeps on a column (element names, `label`, `scaled:center`,
the shape of a one-column matrix) rides in `$col_attrs` (`R/col-attrs.R`), keyed by column name.
`push_op()` carries it once per node through `col_origin()`, a map from each output column to the
input column it is an unchanged copy of.
- Row-aligned names are never carried through a node that can move rows: a verb that must keep
  them takes the CPU route first. Constant attributes are carried.
- A `mutate()` dot that reads an attributed column in anything but a bare copy goes to dplyr,
  since R's attribute rules are per function (`f + 1` keeps them, `f > 1` drops them).
- `quantile()` output has one name on every row (`names_const`), which survives row moves.
- On a plain data.frame dplyr's `summarise()` and `reframe()` drop element names and keep the
  other attributes; on a tibble or a grouped table they keep both.
- Constant attributes are restored with `vctrs::vec_restore()` from a zero-length prototype, so
  one that R checks against the length (`tsp`) can't fail a collect.
- Known gaps lose attributes and never misplace them.

### Dates and date-times

- **Fractional Dates at upload** are floored, with one `cuplyr_warning_fractional_date` naming the
  columns. Every upload goes through `tbl_gpu()`, so a CPU result with fractional days gets the
  same treatment. A column-free `mutate()` dot whose value is a fractional Date is floored
  natively the same way, unless a later dot may read it.
- **Values the device can't hold**: infinite and out-of-range Dates and POSIXct become NA, with
  one classed warning per upload (`cuplyr_warning_timestamp_unrepresentable`).
- **Two different Date to POSIXct casts.** Base R's `as.POSIXct()` keeps every day that fits int64
  microseconds and warns beyond that. vctrs' cast (binds, set operations, join keys) nulls the
  days outside years 0 to 9999 silently. `gpu_cast_column()` is the vctrs one: don't use it for
  the base cast. Both go through `days_to_micros()` (`inst/binding/src/ops_common.hpp`).
- **Zones** (`R/tz.R`). `schema$tz` maps a column name to its zone for every POSIXct column that
  is not `"UTC"`. `""` is local time and `NA` an absent attribute, which becomes `""` wherever
  dplyr slices or combines values. No entry means UTC, so a missed propagation shows as a wrong
  attribute, never a wrong instant. `tz_fold()` is vctrs' rule for combining zones. In an
  expression, every op that can return a POSIXct needs a rule in `ir_tz_rules`; one without a rule
  goes to the CPU.
- Calendar accessors (`hour()`, `wday()`, ...) on a zone that is not UTC-equivalent, and a Date
  combined with a non-UTC POSIXct, run on the CPU: R uses its zone database, and that cast is to
  local midnight.
- **Timestamp operands are an allowlist** (`ir_ts_native_ops`): same-type comparisons, `is.na()`,
  `if_else()` and its relatives, shifts, `first`/`last`/`nth`/`min`/`max`, ranks, casts and
  accessors. The rule goes by type, so it also covers nested and desugared calls.
  `Date + <whole number>` is native; `POSIXct + n` and `ts - ts` are not.
- **`mean()`/`median()` of a timestamp** are native only as the whole value of a dot, because a
  surrounding expression would have to see the unrounded double. They are computed in doubles, so
  a POSIXct mean can be a microsecond or a few off.

## The binding

The package is pure R (no `src/`, no `LinkingTo`, no `useDynLib`). Its C++ is a separate Rcpp
library, the *binding*, built from `inst/binding/` as `inst/binding/cuplyr.so` and loaded at the
first GPU call.

- **Build.** `make -C inst/binding` (what `tools/build` runs) runs `configure` when `src/Makevars`
  is missing, then `R CMD SHLIB` in `src/`. `configure` writes `src/Makevars` from `Makevars.in`
  only when the content changed. SHLIB doesn't track headers, so the Makefile rebuilds every
  object when a header or Makevars is newer than one.
- **Generated, by `tools/document`** (`tools/binding/generate.R`; never by hand):
  `inst/binding/src/RcppExports.cpp`, `R/native.R` (the wrappers), `inst/native-symbols.tsv` (the
  routines the package expects, with their argument counts), `inst/binding-source.sha256` (the
  hash of the sources, which a test recomputes) and `inst/binding/src/source_hash.cpp` (that hash
  as a constant the binding reports in `cuplyr_build_versions()`; the hash leaves this one file
  out, as do `cuplyr_binding_tree_files()` and the test helpers that hash). Two runs in a row
  change nothing.
- **Loading** (`R/binding.R`). `.onLoad` loads no native code and creates nothing: every entry of
  `.cuplyr_native` gets an active binding whose getter runs `cuplyr_require_backend()`. The first
  wrapper call, `has_gpu()` (unless `CUPLYR_DISABLE_GPU`) or `library(cuplyr)` (`.onAttach`) loads
  the first of: `CUPLYR_BINDING` (a missing file is an error naming it, no fallback);
  `binding/cuplyr.so` in the package (under `load_all()`, `inst/binding/cuplyr.so`); a source
  build made by `cuplyr_install(source = TRUE)` for this R and these binding sources; the managed
  runtime that `cuplyr_install()` downloads (`R/runtime.R`), whose libraries are loaded first, in
  dependency order, with `local = TRUE`.
  Every `dyn.load` goes through `cuplyr_dyn_load(path, local)`. A `cuplyr` DLL already in the
  session is reused, never loaded twice and never `dyn.unload()`ed (its column finalizers and
  the memory resource point into it). `getDLLRegisteredRoutines()` is compared with the
  manifest; `cuplyr_build_versions()` (`r`, `cuda_runtime`, `libcudf`) and
  `gpu_driver_version()` give the R, driver and (managed) libcudf checks. On acceptance every
  entry is replaced by its plain `NativeSymbolInfo` (no per-call check; wrapper form in
  `R/native.R` unchanged), then `cuplyr_backend_setup()` runs the set-up `.onLoad` used to do
  (option `cuplyr.gpu_available`, `memory_resource_install()`; neither under the switch).
  Failures are classed `cuplyr_error_backend_{not_installed,r_version,platform,no_driver,
  old_driver,unsupported_gpu,noexec,corrupt,system_library,libcudf_conflict,cudart_conflict}`
  (`unsupported_gpu`: `cuplyr_device_compute_capability()`, the `gpu_info` routine's capability,
  below `cuplyr_min_compute_capability()`: 7.5 for a binding built with CUDA 13, else 7.0; `noexec`: dlopen could not map a library; a source hash the binding reports
  (`cuplyr_build_versions()$source_sha256`, from the generated `src/source_hash.cpp`, which the
  hash leaves out) that differs from `cuplyr_source_hash()` is `corrupt`) (all also
  `cuplyr_binding_error`), each message naming the fix. Failures before any `dyn.load` are
  re-checked on every call; those after one are kept in `.cuplyr_binding$failure` (no second
  dlopen). `.cuplyr_binding` holds `loaded`, `path`, `source`, `error` and `failure`. The two
  process checks read the mapped files through one parser, `cuplyr_mapped_files()`
  (`/proc/self/maps`: unique paths, ` (deleted)` removed), which `loaded_libcudf_path()` also
  uses. Before loading, for the managed runtime only (the dev build, the conda package, a
  source build and `CUPLYR_BINDING` take their libcudart from their own environment, and cuplyr
  has no copy of its own to compare with), `cuplyr_cudart_conflict()` refuses any mapped
  `libcudart.so.<N>` (the soname major of the runtime's copy; another major is no conflict)
  that is not the runtime's file: the downloaded binding has `NEEDED libcudart.so.13` and the
  dynamic linker binds it to the first object of that soname in the process. After loading,
  and before anything calls into the binding (`cuplyr_check_loaded()`), the same check runs on
  a fresh read for a copy the load itself pulled in: a sticky failure, whose message says to
  look at `LD_PRELOAD` / `LD_LIBRARY_PATH` (loading cuplyr first is what the user did). The DLL
  stays loaded and bound to the wrong runtime, so that refusal is also recorded in the option
  `cuplyr.binding_refusal` (the DLL's path, class, message), which outlives the namespace: a
  namespace reload (`unloadNamespace()`, `load_all()`) finds the DLL again and the plan reports
  the recorded problem for it (a copy another package maps after cuplyr loaded cleanly refuses
  nothing). The rule for who reads what: the loader's
  decisions before any `dyn.load` are `cuplyr_backend_plan()` (`cuplyr_resolve_binding()`, the
  libcudf and libcudart conflicts, the runtime's load order; read-only); `cuplyr_backend_load()` fails with
  the plan's `problem` exactly. Every report (`cuplyr_backend_info()`, `check_deps()`,
  `verify_installation()`, `diagnostics()`) reads only `cuplyr_backend_state()` (loaded, else
  the failure kept for the session, else the plan's problem; `load = TRUE` first tries to
  load), so it can't disagree with the loader. `gpu_details()`, `show_gpu()` and `.onAttach`
  use the loader's own condition. A driver that reports CUDA version 0 after the binding
  loaded (the CUDA 13 runtime libraries load without `libcuda.so.1`) is refused by
  `cuplyr_check_loaded()` as `no_driver`, after the routines, R version and libcudf pin
  were checked. `cuplyr_elf_dynamic()` opens files through `cuplyr_open_binary()`, which
  turns R's warning into the error (the file and the cause named, nothing printed). The tools export
  `CUPLYR_BINDING=<worktree>/inst/binding/cuplyr.so` from `tools/lib.sh`, so every tool and
  child process runs the worktree's own build. Tests: `skip_if_no_gpu()` /
  `skip_if_no_binding()` load the backend on first use.

## Source map

R files are named after their verb. The ones that aren't, or that hold more than their name says:

| File | Holds |
|---|---|
| `R/execute.R` | `push_op()`, `push_join()`, `push_chain()`, metadata carrying, plan breaks, the zero-column builder |
| `R/ast.R`, `R/optimizer.R`, `R/lower.R` | node constructors and schemas; optimizer passes; AST to C++ calls |
| `R/plan-share.R`, `R/plan-text.R` | subplans used twice; the text of `explain()` |
| `R/ir.R` | parsing and typing of expressions, the call registry, type gates, purity and shadowing screens |
| `R/window.R`, `R/across.R`, `R/colwise.R`, `R/pow.R`, `R/regex.R`, `R/roll.R` | window planning; `across()` expansion; `mutate_at()` and friends; `^`; regular expressions; `roll_*()` |
| `R/summarise-post.R`, `R/minmax-warn.R` | arithmetic around reducers; dplyr's warning for `min()`/`max()` of nothing |
| `R/fallback.R`, `R/verb-errors.R`, `R/mutate-errors.R` | the CPU route and its reasons; dplyr's error calls and contexts |
| `R/io.R`, `R/io-csv.R`, `R/pushdown.R`, `R/parquet-rows.R` | parquet, CSV, what a file scan takes from the plan; the rows it is asked for by position |
| `R/tz.R`, `R/col-attrs.R`, `R/vctrs.R`, `R/generics.R` | zones; column attributes; the vctrs contract; dplyr's extension generics, `[`, `$` and assignment |
| `R/binding.R`, `R/runtime.R`, `R/options.R`, `R/gpu-memory.R` | loading, installing, the options registry (`cuplyr_opt()`), memory reporting and the memory resource |

C++ in `inst/binding/src/`: `ops_<verb>.cpp` holds the kernels of a verb, and

| File | Holds |
|---|---|
| `gpu_table.hpp` | the table behind `$ptr`: shared columns, `get_table_view()`, `make_gpu_table_xptr()` |
| `ops_expr.cpp`, `expr_eval.hpp`, `expr_cse.hpp` | expression entry points; the evaluator; common subexpressions |
| `ast_builder.hpp` | building libcudf AST expressions, for the evaluator and the arithmetic around reducers and rolling windows |
| `groupby_aggs.hpp`, `int_sum.hpp`, `zero_sign.hpp`, `ts_agg.hpp` | R's reducers as libcudf aggregations, with R's missing-value, integer, signed-zero and overflow rules; timestamp means |
| `ops_rolling.*`, `roll_median.cpp` | rolling windows whose cost doesn't grow with their width; `roll_median()` runs on the CPU |
| `type_names.hpp`, `column_utils.hpp`, `cuda_utils.hpp` | the type strings of `schema$types`; host-side questions about a column; checked CUDA calls |
| `transfer_io.cpp`, `transfer_staging.*`, `r_strings.hpp`, `r_to_column.hpp` | upload and collect |
| `io_parquet.cpp`, `parquet_footer.*`, `io_csv.cpp`, `io_common.hpp` | file readers, the footer check, what the readers share |
| `parquet_host_pages.*`, `parquet_pages.hpp`, `parquet_text_pages.hpp`, `parquet_snappy.hpp` | decompressing Parquet pages on the host and rewriting those of text: which chunks, the threads, the page headers, the strings |
| `parquet_rows.*`, `parquet_row_pages.hpp`, `parquet_host_work.hpp` | rows of a Parquet file by position: which row groups or pages, their cost, the upload; the decoder of single pages; files, threads and pinned slots, shared with `parquet_host_pages.cpp` |
| `r_unwind.hpp` | `UnwindToken`: R calls that can jump out of C++ |
| `sorted_path.*` | the sorted fast paths |
| `memory_resource.cpp`, `cuplyr_mr.hpp`, `gpu_scope.cpp` | the memory resource, its RMM shims, release scopes |
| `cuplyr_compat.hpp` | every difference between libcudf 26.02 and 26.10 |
| `alloc_tracking.cpp`, `oom_inject.cpp`, `test_fixture_column.cpp`, `parquet_layout_hook.cpp` | test hooks |

## Adding a verb or a kernel

`select()` is the smallest real example.

```r
# R/ast.R: constructor, and the node's output names and types
ast_<verb> <- function(input, ...) ast_node("<verb>", input = input, ...)
#   and a case for "<verb>" in infer_schema_from()

# R/<verb>.R
<verb>.tbl_gpu <- function(.data, ...) {
  schema <- current_schema(.data)                       # after the pending steps
  # parse and validate the arguments against `schema`
  push_op(.data, ast_<verb>(input_node(.data), ...))
}

# R/lower.R: a case in lower_and_execute()
lower_<verb> <- function(ast, source_ptr) {
  input_ptr <- lower_and_execute(ast$input, source_ptr)
  gpu_<verb>(input_ptr, ...)                            # column indices are 0-based in C++
}
```

1. Decide what the optimizer may do with the node: make it a barrier (`is_barrier()`) and give it
   a case in `barrier_input_required()`, or teach every pass about it.
2. A verb that reads `$groups` needs a row in the table under "Rowwise tables".
3. Give the node a line in `R/plan-text.R`. No internal op or temp column name may reach the plan
   text.
4. A CPU route claims its reason where the decision is made (see "CPU fallbacks").
5. In C++, write `// [[Rcpp::export]]`, take an `Rcpp::XPtr<GpuTablePtr>`, bounds-check indices,
   and return `make_gpu_table_xptr(...)`. Then run `tools/document` and commit what it
   regenerates.
6. Every R call that makes a GPU table goes through `wrap_gpu_call()` (see "Release scopes and the
   OOM retry").
7. Test eager and lazy against dplyr (see "Testing").

## Lazy plans

### Schemas

- `current_schema(.data)` is the stored `$schema`, never a walk of the plan. Every writer of
  `lazy_ops` stores the schema the plan implies, factor levels and zones included. Code that
  changes `lazy_ops`, or the schema of a table with pending steps, must keep the two in step.
  `options(cuplyr.check_schema_cache = TRUE)` (or `CUPLYR_CHECK_SCHEMA_CACHE=1`, which the test
  tools pass on) checks it on every read.
- `push_op()` derives a node's schema from the input schema it already has, so a verb costs the
  same at any plan depth. Plan walkers recurse per node, so depth must not grow with the number of
  dots: one node per dot overflowed R's node stack at about 1,000 dots.
- Inside one `compute()` or optimizer run, schemas are remembered by node identity
  (`infer_schema_memo()`). Passes and `lower_*()` functions call that, not `node_schema()`.
  Nothing is cached on the nodes. The exported `infer_schema()` is deprecated and must not be used
  in the package.

### Plan breaks

A plan's schema is fixed before it runs. A lazy verb whose result type or error depends on the
data computes the pending steps at the verb, runs as an eager table would, and hands back a lazy
table (`plan_run_now()`, `plan_back_to_lazy()`). `cuplyr_plan_break_notify()` signals it when
steps were pending. The cases:

- **Integer `sum()`.** dplyr gives an integer unless the sum leaves the integer range, then a
  double. A GPU column has one type, so an overflow in a window sum reruns the whole call on the
  CPU, and the verb must run now to find out. This covers `summarise()`, `mutate()`, `filter()`,
  `reframe()` and rowwise sums. A sum of a *logical* stays in the plan (it needs 2^31 `TRUE`s to
  overflow) and raises `cuplyr_error_sum_overflow` at `collect()`.
- **`min()`/`max()`** whose type or warning depends on empty groups: an integer one over nothing
  is `Inf`, a double. An integer one in `summarise()` always runs at the verb, and the schema is
  corrected from the result. In `mutate()` and `filter()` over a file the plan isn't run: a query
  pruned to the columns it needs answers the question.
- **A vector constant** (`mutate(y = 1:4)`, a logical vector in `filter()`), whose length must
  match the row count.
- **A logical join key against another type**, joinable only when it is all NA, and a
  `by = character()` join with a cardinality check. Every other cardinality check stays in the
  plan.
- **A logical column of a set operation against a character, factor, `Date` or `POSIXct` one**
  (`check_set_op_compatible()`): compatible only when it is all NA, so a lazy side with such a
  plain logical column is computed at the verb. `bind_rows()` has no break (it computes its
  inputs anyway).
- A result with no columns (only its row count is left), and `summarise()` with no dots.

A notice counts and names the user's steps and columns only: a verb that put helper columns on
`.data` first passes the user's table as `notice_data`. The CPU rerun after a break starts from
the computed table, never from the lazy input, which would run the user's plan twice. Expression
arguments of `summarise()` (`mean(x * y)`) do not break: their temp columns are one `mutate` node
in the plan.

### Plan sharing

A table used twice in one plan (a self-join, a table joined again further up) runs once per
`collect()`, as a data frame would (`R/plan-share.R`).

- "The same step" means the same R object, found by address: a join side holds the plan object of
  the user's table, never a copy. Two pipelines written separately are two evaluations even when
  the text is equal.
- Every use becomes a stub source; the shared body is optimized on its own, for the union of the
  columns its users read, and lowered the first time a stub is reached. A filter only one user
  applies runs on the shared result.
- A bare parquet scan that every use filters with a predicate the reader takes is not shared, so
  each read keeps its own pushdown, unless the read could raise the precision warning twice.
- The run cache is made fresh inside the `wrap_gpu_call()` expression, so an OOM retry never sees
  released tables.
- Not covered: steps a verb runs on the spot (CPU routes, plan breaks), and set operations or
  `rows_*()` with one table on both sides.

## The optimizer

`optimize_with_barriers()` cuts the plan at each barrier (`is_barrier()`: every node but filter,
mutate, select and join, plus a positional select) and optimizes one segment at a time. The
segment above a barrier ends in a stub source with the barrier's schema. What that segment reads
of the stub, mapped through `barrier_input_required()`, is what the plan below has to deliver, so
columns are pruned across barriers too. `collapse()` is a barrier that needs everything.

### Optimizer Passes

In order, on one segment (`optimize_segment()`):

1. **Projection** (`push_down_projections()`) adds selects marked `pruned` above the source. A
   later filter pushdown leaves a filter above a pruning select; a user's own select lets it
   through.
2. **Mutate fusion** (`fuse_mutates()`): at most 8 expressions, and 4 intermediate columns. Order
   is kept: lowering is sequential, so overwrites are safe.
3. **Dead columns** (`prune_dead_columns()`) drops mutate outputs nothing reads. Under a barrier's
   narrower requirement only columns are pruned and unread expressions still run, since they can
   warn, as in dplyr.
4. **Filter pushdown** (`push_down_filters()`), below.
5. **Filter merging** (`reorder_filters()`) joins stacked filters into one node, sorted by
   estimated cost. The order only changes the printed plan. Filters with different `grouped` or
   `rowwise` marks stay apart, and one with a checked integer takes in the filters above it, never
   the ones below.
6. **Pushdown into a file** (`push_into_scan()`), see "File scans".

`segment_features()` skips the passes that have nothing to act on. For a plain chain of filters
and mutates `settled_chain()` skips projection and dead columns, and every pass when each filter
sits on the source and no mutate sits on another. Both must give the plan that running every pass
gives; tests compare them on random chains. A filter node is always one kernel: `lower_filter()`
joins its predicates with `&`.

**Rows that warn.** dplyr evaluates every predicate of one `filter()`, and every expression of a
`mutate()`, on the same rows, and an integer overflow, an out-of-range `as.POSIXct()` or a rowwise
`min()`/`max()` warns by the rows it sees. So a mutate with a checked integer or a rowwise
`min()`/`max()` keeps every filter above it, and that expression is never pruned. A predicate with
one of those, or with `as.POSIXct()` of a Date, moves only where it still sees dplyr's rows: below
an arrange or rename, or into the preserved side of a left or right join. When it stays above, its
whole filter stays. The integer flag is worked out on demand: read it only through `record_checked_int()`.

**Below mutates and selects** a filter keeps sinking while its predicates don't read the outputs.
It moves whole or stays: a second filter costs a second mask and a full gather.

**Below a barrier** (`cross_barrier_filters()`), one predicate at a time:

| Barrier | A predicate crosses iff |
|---|---|
| `arrange` | always (the sort is stable) |
| `rename` | it isn't positional and the predicate is a plain expression; names are mapped back, the order keys in a call's `meta` too |
| `summarise` | it reads only group keys of an exact type that the node doesn't recompute, it doesn't warn by its rows, and there is no `min`/`max`/`quantile` |
| `window` | the same rule on the window's group columns, and no `min`/`max`/`quantile`, no planned warning, and no `cumsum()` over an integer |

"Exact" excludes doubles: 0 and -0 share a group. A rowwise filter never crosses. The
bottom filter of a segment can end up in two parts. When that filter sits on a mutate it is split
only over an `arrange` or `window`, where the measured gain pays for the second filter. It stays above `distinct()`: moving it gained nothing and lost when the
filter keeps every row.

**Into a join** a predicate must read one side only. Inner: either side. Left: left only. Right:
right only. Full: none. In addition:
- nothing goes to the right side when `multiple` is `"first"`, `"last"` or `"any"`, or the join
  has a `closest()`: the pick is among all of an x row's matches;
- a predicate that warns by its rows enters only the preserved side of a left or right join;
- a merged key that was cast to a common type takes no predicate;
- the predicate is renamed from the output name (`v.x`) to the side's own.
- Pruning must not change an output name, so the other side keeps the column that causes a suffix.
  A keyless side keeps at least one column, or its row count is lost.

### Join checks

dplyr checks the many-to-many warning, the relationship errors and `unmatched = "error"` on the
keys of the full inputs, before any later filter. When predicates move into a join that has such a
check, the node records the unfiltered key plans in `check`, and the join itself runs unchecked on
the filtered inputs.

- The check lowers a side's key plan next to the filtered plan, so that side may only hold steps
  that signal nothing. Otherwise its predicates stay above the join.
- `lower_join_check()` first counts distinct keys, which can only rule a violation out. Anything
  it can't rule out runs the exact check, the same join on the keys alone. Its tables are freed in
  a scope of their own; no plan may be lowered inside that scope, or a shared subplan's cached
  table would be released.
- Keys of two types are counted after the cast, since a cast need not be injective.

### Top-k

`arrange(x) |> head(n)` on one numeric, Date or POSIXct key is rewritten to a rank slice, also
when a filter between the two crossed the sort. It is not rewritten inside a join input.
`gpu_slice_rank()` then finds the cut value with `cudf::top_k_order()` when at most a quarter of
the rows are asked for.
- `top_k_order()` is fast only for a non-null, non-float key: nulls are dropped first and a float
  is mapped to an ordered INT64. The cut is compared on the original values, so -0 ties 0.
- Grouped `slice_min()`/`slice_max()` on such a key is one node with its own kernel; other keys
  use a window plan. `cudf::segmented_top_k_order()` can't replace it: it isn't stable, takes one
  k for all groups and has no ties.
- `cuplyr.topk_path` forces a route in tests.

## Expressions

`ir_parse_quo()` (`R/ir.R`) turns a dot into IR nodes: `col`, `lit`, `vec` (a vector constant) and
`call`. `ir_bind()` replaces names with column indices. In C++, `expr_eval.hpp` fuses what
libcudf's AST can express into one `compute_column()` call and runs every other op as a handler
that materializes a column.

- **`NULL` from the parser means the CPU**, for `mutate()` as for `filter()`: the whole call runs
  in dplyr.
- Special heads (`ir_pre_registry_fns`) are tried before `ir_call_registry`. `ir_internal_ops` are
  built by the parser only: a user's call with such a name never reaches them.
- A named argument is native only when each name is the exact formal at its own position and
  nothing falls into `...`. The spelling is `na.rm` for base reducers and `n_distinct()`, `na_rm`
  for dplyr's `first()`, `last()` and `nth()`. The other spelling goes to the CPU.
- **Type gates** (`ir_native_arg_types`, `ir_ts_native_ops`): a string in arithmetic, a string
  compared with a number, string ordering or `min()`/`max()` outside a C collation, and Period or
  Duration values go to the CPU. The gate signals `cuplyr_type_needs_cpu` or
  `cuplyr_timestamp_needs_cpu`, and `ir_parse_quo()` catches it.
- A constant the GPU can't type goes to the CPU. `NULL` is not a literal.
- A dot without a name is named by `dot_label()`, the one naming rule.

### When a dot must go to dplyr unevaluated

These screens run on the user's dots before anything is parsed. Each one exists because cuplyr
gave a wrong answer or evaluated user code a different number of times than dplyr.

- **Shadowed heads.** dplyr finds a function by lookup from the quosure's environment, cuplyr by
  name. `shadow_screen_text()` sends the call to the CPU when a head resolves to anything but the
  canonical function, `stats::lag` and data.table's `between`, `first` and `last` included. The
  lookup happens on every call and is never cached. An attached package that masks a head (bit64's
  `%in%`) sends such calls to the CPU. Default arguments of function literals aren't walked. Code
  that builds a call for the user must qualify it (`dplyr::n()`), or a user's own `sum` is picked
  up.
- **Purity.** dplyr evaluates a dot once per group and the parser folds a column-free call once.
  `impure_const_call_text()` decides from the syntax: in a `summarise()` or a grouped verb every
  column-free call must be on the allowlist of pure functions. Higher-order functions (`sapply`,
  `Reduce`, `with_order`) are never pure.
- **Reaching the data mask by name.** `exists("x")`, `get()`, `eval()`, `do.call()` and
  `cur_data()` see dplyr's mask, which cuplyr doesn't have. `expr_reaches_mask()` finds the listed
  spellings only: an alias of `exists` isn't detected.
- **Evaluated once.** An ungrouped column-free dot is evaluated once by cuplyr. If the call then
  takes the CPU route, dplyr gets the value, not the code. A dot that fails runs twice.
- **`across()`, `if_any()`, `if_all()`** are expanded on the quosures before parsing
  (`R/across.R`). `.cols` is resolved against a running schema that earlier dots update. When a
  column's type or existence isn't certain, a selection that depends on it goes to dplyr.
- **`top_n()`/`top_frac()`** reach `filter()` as a `top_n_rank()` dot and are rewritten to
  `min_rank()`.
- **A window call over one value per group** (`lag(max(k))`) works on length 1 in dplyr.
  `ir_rewrite_group_scalar()` reduces such calls, and the rest go to the CPU.

### Numbers as R computes them

- **NaN is a value on the device.** Only R's `NA` becomes null at upload, and arithmetic,
  `is.nan()`, group keys and join keys keep NaN. What R treats as missing, each consumer reads as
  null through `nan_nulled_copy()` or `eval_ctx::nan_as_null()`: `is.na()`, the six comparisons,
  `coalesce()`, `recode()` keys, the sort keys of `arrange()`, windows and `slice_min()`/
  `slice_max()`, `cummax()`/`cummin()`, rowwise `min()`/`max()`, join keys under
  `na_matches = "never"`, every reducer under `na.rm = TRUE`, and `min`, `max`, `median`,
  `quantile`, `sd` and `var` always (`agg_reads_nan_as_null()`). Don't add a NaN guard inside the AST: it forces the nullable kernel,
  which made comparisons 50 to 90% slower. A null literal, or a null mask on any operand, does the
  same to the whole AST.
- **Integer `+ - *` are checked.** A result outside the integer range is `NA` with R's warning,
  and `%/%` or `%%` by `0L` is `NA`. A chain fuses up to `kMaxFusedChecked` nodes, and a proof
  from `minmax()` skips the check. C++ never warns: flags travel as attributes on the pointer and
  R warns once per call, at the verb when eager and at `collect()` when lazy. `cumsum()` is `NA`
  from the first overflow on.
- **Double `%%` and `%/%`** are not libcudf's PYMOD and FLOOR_DIV. They use `fmod` with R's sign
  rules, and `%/%` reproduces R's long double rounding (`apply_double_mod()`).
- **`round(x, d)`** is the algorithm of R 4.0 and later (`round(1.05, 1)` is 1), not libcudf's.
  `signif()` runs on the CPU.
- **`^`** is expanded by `R/pow.R` into what R computes: `x^0` and `1^y` are 1 even for `NA`,
  `x^2` is `x * x`, a -0 base is a 0 base. The IR keeps `^` for `explain()`. The last bit of a
  general power can differ from R's.
- **`%in%`** converts the set to the column's type, not the column to the set's.
- **Signed zero.** `cudf::numeric_scalar<double>(-0.0)` stores +0, so every double scalar from a
  user's value goes through `make_f64_scalar()`. Unary minus of a double is `-1 * x`. R's `sum()`
  and `cumsum()` never give -0, so double sums are unsigned afterwards, and a double `mean()` is
  the unsigned sum over the count. Code that compares values or IR for reuse must compare bits
  (`identical(num.eq = FALSE)`), because `identical(0, -0)` is `TRUE`.
- **A double `sum()` or `mean()` that leaves the double range** is settled as R's long double sum
  would be (`zero_sign.hpp`), only for a group that overflowed.
- **Logical operands**: `max()`, `min()` and unary minus of a logical are integers and `round()`
  of one is a double, so the parse hooks cast first.
- **AST operand types.** libcudf defines `sqrt/exp/log/sin/cos/tan/floor/ceil` for FLOAT64 only
  and `abs()` for signed types, `^` on two integers is an integer power, and BITWISE_XOR doesn't
  exist for BOOL8. `build_ast()` casts first, and `xor()` is NOT_EQUAL.
- **Common subexpressions** (`expr_cse.hpp`): a materialized subtree that repeats within one
  entry-point call is computed once. Cheap double arithmetic is left inline, since hoisting it
  measured slower.

### Windows

`plan_window_stages()` (`R/window.R`) cuts nested window calls into stages. The kernel sorts by
group and order keys, computes, and scatters back to the input order.

- `transmute()` with a window call runs on the CPU.
- `mean(na.rm = TRUE)` is native, and `min()`/`max(na.rm = TRUE)` for doubles only: an integer
  one's type depends on the data.
- dplyr folds the "no non-missing arguments" warnings of `min()`/`max()` into one condition.
  `R/minmax-warn.R` builds it, and a verb that can't plan the warning sends the call to the CPU.
- `row_number(x)` under `order_by()` ranks `x` and breaks its ties by the order.
- `order_by(o, f(x))` reads `o` even when the order can't change the value, and `.keep = "used"`
  counts it. The key's columns are in the call's `meta$order_reads`; `ir_cols()` reports them and
  `meta$order_override$col` through `ir_order_cols()`, so pruning, pushdown, `.keep` and
  `ir_is_const()` see them. A bare column or a literal has no node to carry the read: CPU.
- The window CSE key hashes `meta`, so `lag(x, order_by = o)` and `order_by(o, lag(x))` are two
  window specs.
- `roll_*()` run in time independent of the width (`ops_rolling.cpp`). Below measured widths
  libcudf's own rolling is used. `roll_median()` is a CPU algorithm. `cuplyr.roll_path` forces a
  path in tests.

### Regular expressions

R's default engine is TRE (POSIX, leftmost-longest). cuDF's is leftmost-first with its own
character classes. `regex_gpu_plan()` (`R/regex.R`) decides from the pattern's text, by whitelist,
and gives either the cuDF pattern or a reason for the CPU.

- **Rewrites**: `$` becomes `\Z` (cuDF's `$` also matches before a final newline), `\d` becomes
  `[0-9]`, `\s` and the POSIX classes become explicit sets, and a backslash inside brackets is a
  literal.
- **DOTALL only when the pattern has a `.` outside brackets.** libcudf answers literal patterns
  without the regex engine under DEFAULT flags only, and the engine needs working memory per row.
- **Patterns that crash or hang libcudf are declined**: a quantified group that can match nothing
  (error or stack overflow at compile), an estimated program over `regex_max_cost` instructions
  (large programs read out of bounds and lose the GPU), groups nested deeper than
  `regex_max_depth`, and more than `regex_max_paths` empty paths (compile time is exponential).
- **A program that could be exactly 2,048 bytes is declined** (`regex_shmem_decline()`, the last rule
  of `regex_gpu_plan()`): libcudf asks for shared memory when the program is smaller than 2,048 bytes
  but uses it up to and including 2,048, so the kernel writes into a zero-byte buffer. The size is
  `H + 16 I + 16 ceiling(S/4) + 16 C + 8 L`; `I` (instructions) comes from a host compile
  (`gpu_regex_fast_path()`), and `regex_parse()` counts the rest: `C` exactly, `L` from both sides
  (exact for a bracket of ASCII only), and `S` (start ids: the leaves of `build_start_ids()`, which
  walks ORs only, so an anchor or a capture marker is a leaf, `regex_leaf_seq()`) from above. A
  pattern within 16 bytes of 2,048 goes to the CPU: 120 to 123 instructions for a pattern with at
  most three start ids (`^a{118}$`, `\b(foo|bar)\b`), wider with more. A pattern libcudf's literal
  fast path answers without the kernel stays, on the releases read (26.04 to 26.12,
  `regex_fast_path_read()`). The rule can go once the minimum libcudf has the fix.
- **Patterns where the engines disagree are declined**: `{,m}`, which TRE misreads, and a counted
  repetition of a negated class, for which TRE's answer on a row depends on the other rows.
  `sub()`/`gsub()` also decline `|`, groups, lazy quantifiers and patterns that match the empty
  string, and `gsub()` declines `\b` and `\B`.
- No regular expression runs on the GPU when the session isn't UTF-8. `\w` and `\b` differ from R
  on rare code points.

## Verbs

### filter()

- A dot becomes a predicate record (`make_predicate()`). Optimizer passes read `pred$cols`, never
  the IR.
- Constant predicates never reach the GPU engine. They are evaluated once in R with no data mask.
  A logical vector is checked against the input's row count, the vectors are ANDed, and the result
  is applied as one mask, or as a temporary column beside other predicates.
- `filter_out()` is one filter with the predicate `is.na(P) | !P` over the ANDed dots.

### summarise()

- The node gives `[keys, aggregates]`. Groups come in key order with `NA` last. With `.by` they
  come in order of first appearance, computed inside the node by one extra `MIN` request.
- `summarise_output_index()` is the one permutation from that layout to the output, used by the
  schema and by lowering. An aggregate named like a key replaces it in place.
- All aggregations go into one `aggregate()` call. An ungrouped aggregation is a groupby on one
  constant key marked sorted.
- An argument that is an expression (`mean(x * y)`) becomes a temporary column, and arguments with
  equal IR share one. A logical argument is cast to INT32 except for `any`, `all`, `first`, `last`
  and `nth`, whose result has the argument's type.
- A dot whose reducer reads a name an earlier dot made goes to the CPU.
- **Arithmetic around reducers** (`mean(x) + 1`, `s / n()`) is split by `R/summarise-post.R` into
  temporary aggregates and one mutate on the result. It declines what dplyr would see differently:
  an expression that reads the name of a *later* dot, a window call, a vector constant, and `&`,
  `|` or `!` on doubles, whose NaN is `NA` in R.
- **`quantile()`** is R's type 7. libcudf's LINEAR isn't: it blends even when the fraction is 0,
  and `0 * Inf` is NaN. The LOWER and HIGHER results are blended at R's index instead. Its labels
  follow `OutDec` and are never cached.
- `min()`/`max()` over nothing give `Inf`/`-Inf` with R's warning, so an integer column becomes a
  double.

### Groups

- `group_by()` is metadata. `collect()` gives a grouped data frame, and `collect_frame()` is the
  plain tibble every internal caller uses.
- **`$fixed_keys`** holds the group keys when some may have no rows: after a slice, filter or
  semi/anti join with `.drop = FALSE` or `.preserve = TRUE`. Read it only through
  `fixed_keys_of()`. Set it through `row_slice_prepare()` and `row_slice_finish()` (`R/slice.R`;
  `slice_sample()` and `rows_delete()` follow the same rule themselves), and only when a group can
  have been lost: it can cost a key download in a later `summarise()`, and it sends `reframe()`
  and `rows_*()` to the CPU. A verb that regroups must not carry it.
- `summarise_with_empty_groups()` adds the empty groups with one gather from an identity row, the
  same aggregations on a 0-row slice. Aggregates never pass through R, since an upload could
  change them.
- Every join keeps x's groups that survive in the output, and its `.drop`.

### reframe(), count(), select()

- `reframe()`: a dot of known size k becomes k scalar aggregations in a wide table, which is
  expanded on the device. Only an allowlist of shapes does this. The rest goes to the CPU.
- `count()` and `tally()` are built on `summarise()` and `mutate()`. Computed keys of `count()`,
  `add_count()` and `distinct()` parse through `parse_key_ir()`.
- `select()`, `relocate()`, `rename()` and `rename_with()` share one resolver,
  `resolve_selection()` (`R/select.R`). A selection that needs only names and types is resolved on
  a one-row proxy. A predicate that reads values computes the table once and resolves on the
  collected data.
- Grouped `select()` adds the group columns, as dplyr's does. Internal code that wants a
  projection uses `ast_select()`, never `select()`.

### Joins

- Each side's `$ptr` is stored on the join node (`left_ptr`, `right_ptr`), so a side's source
  finds its own table.
- **libcudf's join maps are unordered.** `build_join_result()` (`ops_join.cpp`) is the one
  pipeline of every mutating join: it replaces no-match sentinels (both `< 0` and `>= nrows`) with
  `nrows`, stable-sorts by left then right row, applies `multiple =`, computes diagnostics,
  gathers with NULLIFY and coalesces the keys. A negative index left in a gather map wraps around.
- A right join is an inner join plus the unmatched y rows, not a swapped left join.
- **Cardinality checks run after `multiple =`**, as in vctrs, so `relationship =` and
  `unmatched =` see only the kept matches. The row an error names follows vctrs' visiting order.
  Where vctrs may split the keys (`join_by_may_split()`: `between()`, `within()`, `overlaps()`, an
  inequality or `closest()` before an `==`) dplyr is rerun on the keys to raise its own error.
- dplyr gives the advisory many-to-many warning only when the user calls the join directly
  (`join_is_direct()`).
- **`keep = NULL` resolves per condition**: an `==` pair drops y's key, an inequality pair keeps
  both columns.
- **Inequalities** use a side-aware AST (`build_join_ast()`). Columns are resolved by side, not by
  name, or a self-join breaks. Strings can't be compared in the AST, so both sides get dense-rank
  codes first.
- **`closest()`** has its own sort-and-search kernel. An inequality join followed by a maximum
  builds O(n*m) pairs. Two `closest()` conditions, one next to another inequality, and factor or
  logical rolling keys go to the CPU.
- **Key types** are resolved at the verb by `resolve_join_key_types()`, with dplyr's error text. A
  merged key is cast on both sides. `keep = TRUE`, semi and anti joins match on temporary copies
  and keep the original types.
- `by = character()` is a normal node with `cross_by`, answered from the two row counts at run
  time. It is never a hash join on a constant.
- `nest_join()` and `multiple = "error"` or `"warning"` run on the CPU.

### Binds, set operations, rows_*()

- cuplyr exports neither `bind_rows()` nor `bind_cols()` (#304): `dplyr::bind_rows()`/`bind_cols()` reach
  the GPU through `vec_proxy.tbl_gpu()` (`R/vctrs.R`), and `rbind()`/`cbind()` call `gpu_bind_rows()`/
  `gpu_bind_cols()` (`R/bind.R`; internal callers use these or `bind_rows_list()`, never dplyr's).
  No formal but `.id`/`.name_repair` follows their `...`: it would take a user's input of that
  name. They flatten their arguments as dplyr does, compute lazy inputs first, find each column's type by the rule under
  "Common types", and fill missing columns with nulls. A list or data frame column sends the call
  to dplyr.
- Set operations are distinct, semi and anti joins on ungrouped rows. x's groups are put back at
  the end.
- `rows_*()` run dplyr's own verb on 0-row prototypes first, which raises every error that depends
  on the schema only. `rows_native_ok()` (`R/rows.R`) is the positive allowlist of what then runs
  on the GPU. Errors that depend on the data come from the CPU.
- **vctrs** (`R/vctrs.R`): `vec_proxy()` is a data frame of row handles (source id, row number)
  and `vec_restore()` turns them into one gather. A source stays pinned until the vctrs call
  returns.

### Rowwise tables

`rowwise()` is metadata: `$rowwise = TRUE`, and `$groups` holds the rowwise vars. **Those are not
groups**, so code that reads `$groups` as groups computes a silently wrong result. A `tbl_gpu`
method is therefore either rowwise-aware, or its first statement sends the whole call to dplyr
with `rowwise_cpu()`. A new verb that reads `$groups` gets a row here.

| Verb | On a rowwise table |
|---|---|
| `rowwise`, `group_by`, `ungroup`, the `group_vars` and `group_data` families, `group_trim`, `collect`, `compute`, `collapse`, `as_lazy`, `as_eager`, `as_tibble`, `print`, `glimpse`, `pull`, `dim`, `names` | native |
| `arrange`, `rename`, `rename_with`, `select`, `relocate`, `head`, `tail`, `[`, whole-column assignment, `dplyr_row_slice`, `dplyr_col_modify`, the joins | native, rowwise kept |
| `mutate`, `transmute`, `filter`, `filter_out`, `summarise` | native for elementwise expressions and the row aggregates below, otherwise the whole call in dplyr |
| `slice*`, `sample_*`, `distinct`, `count`, `tally`, `add_count`, `reframe`, `group_split`, the set operations, `rows_*`, binds with a rowwise first input, `group_map`, `group_modify`, `group_nest`, `nest_by`, `nest_join`, `do` | whole call in dplyr |

- **The native attempt is all or nothing** (`rowwise_attempt()`). A window call, a vector
  constant, an impure call, a CPU request inside it or any error abandons it and reruns the user's
  original dots in dplyr. Only out of memory and a lost GPU are raised from an attempt.
- **Row aggregates.** `sum`, `mean`, `min`, `max` and `prod` over `c_across()`, `c(<columns>)` or
  several columns, and `n()` and `length()`, are rewritten to horizontal kernels (`rw_agg_*`).
  `mean(a, b)` isn't: `b` is `trim`.
- An integer row sum that overflows, or an integer `min()`/`max()` of an all-`NA` row, changes the
  column's type. An eager verb probes for it first, a lazy one runs at the verb.

## Sorted fast paths

Tables carry no "is sorted" flag. Every verb would have to keep it right, and a wrong flag is a
wrong result. Instead each site asks `cudf::is_sorted()` about the exact keys it would sort or
group by, and skips the work when they are in order (`sorted_path.hpp`, `sorted_path.cpp`).

- The check costs about 0.045 ms and one host sync, so each route has a row threshold: `arrange`
  4,000,000, `arrange_string` 10,000, `window` 100,000, `summarise` 100,000, `distinct` 3,000,000,
  `n_distinct` 10,000, `collect_text` 50,000 (not a sortedness check: the row threshold of
  `collect()`'s text route, see "Transfers and streams"), `text_rank` 10,000 (not one either:
  the text rank route below).
- **Exact class** (`arrange`, `window`): the check uses the sort's own comparator, orders and null
  order, so the stable permutation would be the identity. Any key type may take it.
- **Switching class** (`summarise`, `distinct`, `n_distinct`): another algorithm with its own
  equality, so only an allowlist of key types takes it. Doubles never do, because grouping and
  sorting treat NaN, `NA` and -0 differently. `distinct` leaves out strings, where it is slower.
- `cudf::unique_count()` returns 0 for an all-null column. `n_distinct()` of one is 1.
- **Text rank** (`text_rank.hpp`, route `text_rank`, hit site `text_rank`): the text key that
  leads the sort becomes the INT32 rank of its string among the distinct strings
  (`dictionary::encode()`, then a sort of the keys and its inverse), so the row sort sorts
  integers there. Same order and ties as the strings (libcudf compares bytes). The leading key is
  `arrange()`'s first key (with `.by_group`, the first group key), a window's first group key,
  or in an ungrouped window the first order key (not the constant key). Every later text key
  keeps the string sort with no extra GPU work: the sort compares it only between rows tied on
  the keys before it, and no cheap estimate told well when ranking pays there (later-key ranking
  is a possible follow-up). It runs after the sorted check, which sees the strings, and only
  when a sort is needed. Threshold 10,000 rows (`gpu_sorted_min_rows()["text_rank"]`; 0 skips
  every limit below and ranks any leading text key with a value, which is what the `sorted0`
  shard exercises). Above it, `rank_pays()` decides, and `kRankLimits` says how many of the
  values that are neither `NA` nor `""` may be distinct:

  | rows from | at most a quarter `NA` or `""` | at most half | more |
  |---|---|---|---|
  | 500,000 | 50 % | 25 % | never |
  | 300,000 | 15 % | 7.5 % | never |
  | 10,000 | 7.5 % | 7.5 % | never |

  With fewer than 225,000 rows that are neither `NA` nor `""`, at most 2,000 values may be distinct
  as well (`kSmallKey`; from about 26,700 such rows on that is less than 7.5 %). When a few long
  values hold most of the rows there, the string sort is quick, and ranking the thousands of others
  took up to 2.2 times as long (2e5 rows, 45 % `NA`, 200 bytes: 18 ms, ranked 40). A shape like
  that can't be told from the estimate, so text that repeats evenly is given up with it.

  Below 300,000 rows a key more than a quarter `NA` whose values are under 5 bytes long on average
  is not ranked either (`kShortText`): a rank of such codes saves less than a millisecond, and
  near the limit it costs time.

  A placeholder such as `"-"` in most rows adds rows and one distinct value, so distinct text
  beside it passes these limits, and nearly all of a rank's time goes into sorting distinct
  strings. `longer_distinct()` therefore looks again once the key is encoded, before its strings
  are sorted: the string sort runs when the distinct strings are on average more than 1.5 times as
  long as the rows that are neither `NA` nor `""` (`kLongerDistinct`, at any size). Names of 3 to
  30 characters with frequencies of 1/rank come out between 0.8 and 1.4. With few distinct values
  about one such column in ten is over 1.2, and ranked it sorts in a third of the time or less.
  That is why the limit is not 1.2.

  The checks run cheapest first: the `NA` count, the length of short text with many `NA` (one
  offset read back), one `approx_distinct_count()`, and only for a key that passes it the count of
  `""` (runs of equal offsets, `unique_count()`). The estimate
  keeps the default arguments, which leave `NA` out: with `null_policy::INCLUDE` libcudf 26.02
  estimates far too high. The limits rise with the rows because the string sort jumps between
  200,000 and 250,000 rows (about 2x for 25-byte text, 1.6x for 8-byte), and fall with `NA` and
  `""` because it passes over such rows cheaply while the rank costs the same on every row. They
  come from a grid of 1e4 to 1e6 rows, 1 to 75 % distinct, 0 to 75 % `NA`, 4 to 200 byte text
  (RTX 5070). What is left, `arrange()` against the string sort alone:
  - A key refused before the encode pays for the checks: up to 0.1 ms for text of up to 25 bytes at
    1e4 and 1e5 rows (up to 11 %), up to 0.2 ms for 98 and 200 bytes from 5e4 to 4e5 rows (at most
    1.5 %), and when it is mostly `""` 0.06 to 0.09 ms at 1e4 rows (up to 20 % for 8 bytes) and up
    to 0.2 ms for codes at 1e6.
  - The length of the text sets no limit. The estimate reads every byte, 5 to 8 us per MB, so long
    text whose values are all distinct takes 1.3x as long at 1,000 bytes and 1.6x at 10,000 (100 MB
    of text: 0.5 and 0.8 ms more). Long text that repeats gains the most: 1e4 rows of 100 values of
    1,000 bytes take 1.0 ms ranked instead of 65.
  - Ranked text that repeats evenly is at most 3 % slower from 8 bytes on. Codes of 4 to 6 bytes
    near the limit take up to 10 % longer at 1e4 rows (0.1 ms). Codes that `kShortText` turns down pay
    0.02 ms; with few distinct values a rank would save them up to 0.4 ms at 2e5 rows and 0.9 at
    290,000.
  - A key that `longer_distinct()` turns down also paid for its encode: about 0.2 ms at 1e4 and 1e5
    rows, 0.2 to 0.55 at 2e5 to 4e5, 0.3 to 0.75 at 5e5 and 0.35 to 1.7 at 1e6. That is 1 to 16 %
    where the sort takes over 3 ms (4e5 rows, 95 % `"-"` beside 6,000 98-byte URLs: 11.6 ms, the
    string sort 11.2, ranked 19.5) and up to 1.4x where it takes under 1. Long text that differs at
    its start pays more, because the string sort hardly reads it: 1e6 rows, 90 % `"-"` beside 400
    bytes, 3.3 ms become 4.4.
  - The check does not see frequent values about as long as the others, and `kSmallKey` turns down
    most such keys, not all. Beside distinct URLs, which have a long common start, frequent values
    without that start are cheap for the string sort. Such a key can still lose just inside the
    2,000 values, and from 225,000 filled rows to about 400,000. It loses most when 20
    to 2,000 about equally common values, two thirds as long as the others, hold most of the rows
    (`arrange()`, string sort to ranked, by the length of the values that occur once):

    | rows, `NA`, distinct values | 98 bytes | 200 | 400 | 1,000 |
    |---|---|---|---|---|
    | 50,000, 45 %, 1,900 | 5.2 to 8.2 ms | 9.9 to 16.5 | 18.3 to 32.0 | 42 to 71 |
    | 226,000, none, 10,000 | 11.8 to 21.1 ms | 21.9 to 40.1 | 58.6 to 90.4 | |
    | 411,000, 45 %, 10,000 | 11.7 to 20.0 | 24.7 to 44.3 | | |

    The worst is 1.83x, and 32 ms; larger ones may exist. As a window's key it is up to 1.67x. With
    20 frequent values as long as the others it was up to 1.35x, and only with many `NA`. With
    frequencies of 1/rank the worst was 1.28x (412,000 SQL statements, 45 % `NA`: 62 to 79 ms). At
    1e6 rows these keys gain. No perf test has this shape. The time goes into libcudf's sort of
    the distinct strings, which is slow for long strings with a common start.
  - Gains `kSmallKey` gives up, for text that repeats evenly: 1e5 rows of 7,000 values take 5.8 ms
    with 25 bytes, ranked 4.1, and 9.9 with 200 bytes, ranked 1.6; 220,000 rows of 2,200 98-byte
    URLs take 53, ranked 10.6.
  - Gains `longer_distinct()` gives up: every key whose frequent values are much shorter than the
    rest, also when the longer ones repeat. 1e6 rows, 60 % `"(direct) / (none)"` beside 20,000
    98-byte URLs: 95 ms, ranked 24. Names of 3 to 30 characters whose frequent values are the
    shortest: 1e6 rows of 50 names 8.3 ms, ranked 0.8.

  In `arrange()` and as a window's group key a NA row takes a rank past the others on the side
  the key sorts last (the number of distinct strings ascending, -1 descending), so the rank has
  no null mask. Where the rank is the only sort key (`arrange(g)`, `group_by(g)` without an
  order) the INT32 sort then takes libcudf's radix path. With a second key, and in every
  ungrouped window, whose constant key sorts first, it is the comparison sort, on integers. An
  ungrouped window's order key keeps its nulls, which the rank scans and `percent_rank()`'s
  count read. One hit per key ranked. Only a lack of GPU memory (`rmm::out_of_memory`) inside
  the route is absorbed (the string sort runs, no hit); the OOM retry is not involved.
  `arrange()` frees the rank before its gather. In a window the value columns keep their
  strings; `ops_window.cpp` lists the readers of the ranked key position.
  `slice_min()`/`slice_max()`, joins and `summarise()` sort strings themselves and don't use it.
- Measured and dropped: a sort-merge join for sorted keys, and `distinct()` on sorted strings.
- Tests set the thresholds with `gpu_sorted_min_rows()` and count the paths taken with
  `gpu_sorted_hits()`. `cuplyr.sorted_min_rows` sets them for a whole process.

## File scans

A lazy `read_parquet_gpu()` or `read_csv_gpu()` is a source node with a `scan` record: format,
paths, the file's columns (the fingerprint), the columns to read, the pushed predicates.
`lower_scan()` checks the files again (`scan_check_files()`) and fails if they changed since the call.

- The optimizer narrows `scan$columns` to what the plan reads (`scan_project()`).
- Printing a projection of a scan reads the first rows only, and only when the row groups that
  hold them are small enough. Any other plan over a file prints its schema.

### Parquet

- **Opening walks the footer; it does not run the reader.** `parquet_open_footer()`
  (`parquet_footer.cpp`) reads each file's footer with one or two `pread`s and walks the thrift bytes
  once: names, the types libcudf's reader gives, rows, row groups, the key-values R reads
  (`ARROW:schema`, `cuplyr.*`), the statistics verdict and where the page index lies. Every length
  is bounded by the file size and the bytes left, counts by the bytes left, nesting is capped, and
  it never throws; it keeps only the key-values R reads and takes no footer above 64 MB (`known = false`,
  libcudf parses it). `known = false` for anything it has no rule for (nested columns, durations,
  unknown annotations or wire types, row counts that disagree, a page index in an odd place): that
  file goes to `gpu_parquet_probe()`, libcudf's metadata read plus a 0-row read, as does every
  file when `parquet_footer_walk(FALSE)` (the tests' oracle). Many files are walked on up to 8
  threads (plain C++ only, never more than the cores, one per 4 files). Files that give the same
  answer are compared once in R (`which`); the answers are looked up by a hash, so files that all
  differ (pandas puts the row count in `ARROW:schema`) are not compared with each other.
  `scan_check_files()` walks the footers again at each run, compares fingerprints and gives the
  read the statistics verdict of those fresh footers (an eager read has the open's, a moment old);
  the footers are not kept between calls.
- **One libcudf parse per read.** Opening walks each footer once; `gpu_parquet_read()` hands libcudf
  one parse of the footers (`read_parquet_footers()`)
  and reads with `read_parquet(sources, metadata, options)`; the returned names and types are
  checked against the scan's. libcudf reads a file with text columns from its first column index on,
  and a file with an offset index but no statistics has none, so it would copy the whole file to
  host memory per parse. `FooterSource` hands it the page index alone for that one read. Before
  the read, `check_page_index()` holds the page index of every column chunk to its footer entry:
  the data pages one after the other to the chunk's end, rows ascending from 0 so that each page
  holds rows and the last ends within the row group, the byte sizes, null counts and histograms
  (a level per page) as long as the pages, no null count above its page's rows. libcudf goes by the
  index unchecked, and one whose pages don't fit their column chunk breaks the GPU, or ends R: its
  `column_info_for_row_group()` goes over the chunks of ALL columns on the host, those that aren't
  read too, by page number. So a bad index of a column that is read (a pushed filter's included) is
  `cuplyr_error_parquet_invalid` at the read (the open succeeds, since the walk does not read the
  index), and a bad one of any other column is dropped from the metadata libcudf gets.
  Two things that a valid file can have are dropped whether the column is read or not: the index of
  a chunk without pages in a row group without rows (libcudf takes the first page of the empty
  list), and the text sizes per page (`unencoded_byte_array_data_bytes`), because libcudf sizes its
  text buffer by them. 26.10 works the sizes out itself, so there they are always dropped. 26.02
  would go by the page headers for the whole read, so there they stay if none is negative and they
  add up to the chunk's total in the footer's `size_statistics`; sizes moved between pages under the
  right total are not seen.
  `null_pages`, `min_values` and `max_values` are not checked: only libcudf's experimental hybrid
  scan reads them. That is so in 26.02 and 26.10; look again when libcudf changes.
- **Host decompression** (`parquet_host_pages.cpp`). The GPU gives a page one thread block, so a read
  takes at least as long as its largest page. `parquet_host_plan()` picks column chunks for the
  host, gives each an offset past the end of the file and the codec UNCOMPRESSED in the footer struct
  libcudf gets, and wraps the sources in `HostSource`, which makes those bytes when libcudf asks for
  them: up to `cuplyr.parquet_host_threads` threads decompress runs of pages into pinned slots
  (two of 1.25 MB per thread and up to eight for looks, kept between reads). A thread runs no R API and throws nothing; the
  first error is rethrown on the calling thread, after every copy that is under way has ended.
  - *Which chunks* (`pick_faster()`, `cost_of()`): estimated costs per codec, fitted on two cards.
    They scale with the GPU's clock and number of units and with the number of threads, not with the
    CPU's speed: a much slower CPU beside a fast GPU gets the host more often than it should. Refit
    with `parquet_host_pages("all")` and `("rewrite")` against the option at 0; a wrong choice for the host
    is the worse mistake. The footers come first (`shape_of()`): what they leave open (the number of pages, in
    files of DuckDB and older writers; how long a dictionary's strings are) is taken as what speaks most for the
    host, and only if that gives the host anything are page headers read, one or two per column and not per
    chunk, all asked of the disk at once (`ask_headers()`).
  - *Filters* (`may_match()`): a row group that the pushed conditions rule out by its statistics is left to
    libcudf, which won't ask for it: it doesn't count in the rule, no header of it is read and the disk isn't
    asked for it. That is a guess at what libcudf's own statistics filter does; a wrong one costs time, never a row.
  - *Text* (`rewrite()`, `make_text()`, `parquet_text_pages.hpp`): libcudf goes through the strings of a
    dictionary or PLAIN page, and through the dictionary indices of any other, one after the other, one thread
    per page. That is the slow part of arrow's 1 MB dictionaries, of DuckDB's pages of 122,880 rows and of
    older arrow's pages of a million indices. Such a chunk of a flat text column is rewritten: v1 pages of
    about 16,384 rows or 512 KB, DELTA_LENGTH_BYTE_ARRAY, no dictionary. `rewrite()` runs in the plan: it
    reads the page headers and the dictionary and works out how large the new pages can get, because the chunk
    needs a place before libcudf asks for it. The new pages follow one another, so the units of a chunk take
    their places in order (`Job::turn`). `pick_faster()` weighs this walk (`text_cost()`, `walk_ms`) beside
    the decompression and tries a few limits for it. A chunk with other encodings, over 2^24 rows, or that
    would grow more than 64 times stays as it is; a length, level or index that doesn't fit is refused, and
    libcudf alone reads the file. A page of many rows of numbers is as slow in libcudf and isn't cut.
  - *Page headers* (`parse_page_header()`): libcudf sees new ones, so what it refuses in the old ones is refused here,
    field by field: compare with its `page_hdr.cu` when libcudf changes. `test-parity-411b-page-headers.R`
    changes every byte of a few headers and compares with libcudf alone.
  - *Which chunks must go* (`PageLook`): libcudf decompresses only the first member of a gzip
    page and the first frame of a zstd page, and says nothing. A range with gzip or zstd chunks that are
    left to libcudf is therefore read by `Passing`, through pinned slots, and the look goes from page to
    page while the bytes pass: no second read, no open file of our own, whatever the option says. A
    hit throws `HostPagesNeeded`, and the read starts again with those chunks on the host. The members'
    checksums are compared then, the last one's too.
  - *BYTE_STREAM_SPLIT pages without a value* (`may_split()`, `seems_empty()`, `is_empty()`): every row of the page is
    missing, so it has levels and no value bytes, and libcudf 26.06 to 26.12 call that damage (0x800;
    NVIDIA/cudf#25372, mended in 27.02). DuckDB's V2 files have one per all-missing row group of a double or float. The
    page would be the same in PLAIN, so the host makes the chunk and the header's encoding byte becomes PLAIN. Only the
    page's own levels decide that, never a null count: a damaged page keeps its header and libcudf's error. No header
    is read for this before libcudf has refused a page. Then `read_files()` sets `HostRequest::split` and reads once more:
    the plan looks at the chunks whose footer names the encoding and doesn't say that nothing is missing, and the host
    makes those with such a page, uncompressed ones too. If that is refused too, `HostRequest::filter` goes and every row group is
    looked at (libcudf drops none by statistics when no file's first one has any for the filter's columns). So a read
    of such a file costs about two reads, rarely three, and others nothing. With a codec the host
    doesn't have the error names the column (`HostPlan::split_columns`). All of it can go when libcudf 27.02 is the minimum.
  - *What makes no sense* (`sensible()`): the footer entry of a chunk that is taken is replaced, so what is
    wrong with it would be hidden from libcudf. One such entry among the columns that are read and
    the whole read is libcudf's (`HostUse::Alone`).
  - *Errors* (`read_files()`): whatever the host refuses is read again from new footers with only
    the chunks that must go, and if that doesn't work either, by libcudf alone. Before libcudf reads
    alone every gzip and zstd chunk is looked at, and a page of several parts is an error, as is one that
    doesn't decompress. All else has libcudf's error.
  - *Cold files*: before anything else of a chunk is read, a few are looked at (`cold()`, once: the question
    itself makes the kernel fetch those bytes). If one isn't in the page cache, one thread asks for all chunks
    that the host could take and that will be read (`start_ahead()`, `read_ahead()`), whoever then decompresses
    them: not those of row groups that a filter rules out or that begin after a preview's last row
    (`HostRequest::rows`, counted over all files as libcudf does), or printing a table would read the whole file. With
    `==` on a column that has bloom filters libcudf may leave out more, so the disk is asked once libcudf has
    said what it wants (`ahead_late`). Pages that are there are made before the headers of the next chunk are
    read; the other order waits for the whole file first.
  - *Short of something*: `Reader` opens at most one file per thread, for speed; without a descriptor, or
    when the path names another file by now, it reads through libcudf's source. A slot that can't be pinned
    is ordinary memory, and work whose thread doesn't start is done by the others.
    `gpu_parquet_host_simulate()` makes each of these fail. `.onUnload()` frees the pinned slots.
  - `parquet_pages.hpp`, `parquet_text_pages.hpp` and `parquet_snappy.hpp` read untrusted bytes. They need neither libcudf nor
    R, so they can run under a sanitizer on their own: do that after changing them.
  - `parquet_last_read()$host_chunks` is the number of chunks the host took, `$host_text` how many of
    them it rewrote.
- **Rows by position** (`R/parquet-rows.R`, `parquet_rows.cpp`). libcudf reads whole column chunks whatever its row
  limit says. So `head()`, `tail()` and `slice()` hand their positions to the scan below them, and it brings the rows'
  pages or row groups.
  - *Which plans*: `scan_rows_wanted()` alone says so, for `lower_slice()` and for `explain()`. Between the step
    and the scan only `select()`, `rename()`, `collapse()` and `mutate()`s that neither signal nor hold a vector constant;
    no pushed condition, preview or shared scan; no column whose read can signal (`scan_quiet_types`): a row that
    isn't read can't have warned.
  - *The rows* become ascending ranges by the row counts of the check's footers (`scan_rows_request()`,
    `WantedRows`). Only files that hold some are opened. Another count in the read's own parse means that the file
    changed in between: everything is read.
  - *Pages* (`gpu_parquet_read_pages()`): goes by cuplyr's own footer walk (`FooterPlaces`; libcudf's parse alone takes
    longer than such a read when there are many row groups), then from page header to page header; the threads
    decode the pages that hold rows (`parquet_row_pages.hpp`) and columns share upload buffers of up to 1 MB.
    The walk is the one of the check a moment before (`WalkedFooter`, for up to 64 files), so that a "no" costs next to nothing:
    the estimate needs no file. Before anything is read by it, `parquet_footer_still()` reads the footer again and compares
    every byte (past 1 MB of footer: another walk's result); a footer that changed is left to the row groups.
    `NULL`: not this way. It words no error; whatever it finds odd goes to the row groups and from there to the
    routes of `read_files()`, so errors are those of an ordinary read. Only a lack of memory passes through, for
    `wrap_gpu_call()`. A page that is read is checked to its end, and so is its dictionary. Not known to it: nested
    columns, DELTA_BYTE_ARRAY, BYTE_STREAM_SPLIT, lz4, brotli, and the types that `kind_of()` leaves out.
  - *Row groups* (`keep_row_groups()`): the others are taken out of the `FileMetaData` of each parse in `read_files()`,
    before the host plan, the INT_MIN check and `want_dictionaries()`, so these see a smaller file.
    `gpu_slice_ranges()` then maps `slice()`'s positions to the rows that came.
  - *The choice* (`estimate()`, `groups_ms()`): estimated times, fitted on an RTX 5070 and a desktop CPU. Refit with
    `parquet_rows_route("pages")` against `("groups")`. Where a footer doesn't say how many pages a chunk has, that
    is taken for one, and only if that speaks against pages are page headers read, in the first row group with wanted rows
    and only for columns over 64 KB uncompressed there (a smaller one stays at one page). First one, of the largest chunk: its
    rows stand for the pages of all columns, and if the pages lose by that, it stays at one (a gain can be missed where
    other columns have more pages than that one). Else one per column, and a cold disk is asked for all of them before the next is
    waited for: one after the other they took 0.05 ms each, with 300 columns as long as the whole read.
    Some older writers (Polars before February 2026, parquet-mr 1.8) don't name a chunk's dictionary and give its place as
    that of the first data page. There the first page is the dictionary, so the header behind it is read too and says how many
    pages there are; how large the dictionary is (`Task::dict`, from the footer otherwise) its own header says. If the largest
    chunk has one, the first guess gives all columns one. Headers that lie past the KB read with the first ones are asked of a
    cold disk all at once as well: two waits for all columns, not two for each. Anything but one dictionary with a data page
    behind it goes to the row groups. Where no header is read, such a chunk counts as one without a dictionary.
    Work is counted while
    pages are read, by the sizes their headers say: past 1.25 times what the row groups would take, and the time the levels'
    table took, the read stops and goes there (what was done is lost then, so not for a little).
    Snappy has no fixed cost per MB: it takes time by the pairs of copies a page is made of, and
    `snappy_pairs()` says how many that can be, from how small the page got. None where nothing got smaller (integers over
    a wide range), one per value for numbers of 8 bytes, fewer for long text. To refit it, time `snappy_decode()` alone
    on the pages of a few files and count the pairs. A factor also takes time by the strings that are looked up among its
    levels: a chunk's dictionary, or every row of its pages where it has none. And the table they are looked up in has to be
    made of *all* levels, for however few rows (`rows::Levels`, one flat table: 25 ms for a million, 1 ms for 75,000). The row
    groups need the levels on the GPU too, so only extra time counts (`levels_ms()`, from 15,000 levels a column on, and more
    than the table takes by now: pages would still pay a bit past 100,000 levels). On the other side a factor whose
    dictionary is large costs the row groups a lookup per row. Together, `head()` leaves the pages at about 100,000 levels.
    A CPU slower than the desktop's makes pages look too cheap (nothing measures it while pages are read).
    The time of the row groups has a term for the longest page to decompress, one for a text page's dictionary (its size
    and its indices) and one for the strings of a text page without one, each of which one thread of the GPU goes through.
    The first is no longer than the host's threads would take for all of the pages: a few small chunks go to them.
    They count where the number of pages is known, from the footer or from the header read above.
    Whether a file is cold is asked last (`cold()` makes the kernel fetch bytes, and the host plan would take the
    chunks for being there), of the first chunk by `mincore()` (`absent()`), which fetches nothing. If it goes to the row
    groups after that, nothing has been asked of the disk but those page headers, where the footer has no page counts: the
    host plan does that itself, on a thread of its own.
    If it stays with the pages, one more thread, which decodes nothing, asks for the chunks that are read in one go while
    the others decode (also with `cuplyr.parquet_host_threads` at 1, as in the host plan; only 0 rules it out), and
    these go by the file's order, not the longest chunk first. A warm file has neither. Asking takes 0.2 ms per MB:
    before the decoding, that made slices of a cold file slower than reading all of it.
  - `parquet_last_read()$route` is "file", "groups" or "pages", `$rows_read` the rows that came to the GPU.
  - `parquet_row_pages.hpp` reads untrusted bytes: the same holds as for `parquet_pages.hpp`.
- **Factors come as dictionaries** when they are the only text of a read of cuplyr's own files (libcudf 26.10,
  `output_dict_columns`; 26.02 has no such option). libcudf then gives the distinct strings and an index per
  row, and `dictionary_to_codes()` looks the strings up among the levels: no string per row is made, which is
  most of a factor's GPU memory and part of its time.
  - *When*: libcudf's option holds for every flat text column, and with a filter or a row limit (a preview) it
    makes the strings first and then a dictionary of them. So `gpu_parquet_read()` offers the factors only without
    other text, a pushed condition or a limit, and `want_dictionaries()` decides from the footers, at each parse in
    `read_files()`. The files need 1,000,000 rows together (`parquet_dictionary_rows()`; all
    rows of the files that are read, also when only some of their row groups are, but not files that `head()`, `tail()`
    or `slice()` leave out), and every chunk with
    rows of every factor has to be dictionary coded in version 1 data pages by its `encoding_stats`, with as
    many values as its row group has rows. Otherwise the whole read stays on strings. A chunk of nothing but
    nulls has no dictionary, so one row group in which a factor is all `NA` is enough.
  - *Why 1,000,000 rows*: with fewer, one to three factors of few levels gain about 0.3 ms, but 30 or more
    factors, or ten over 50 files, are slower (100 at 100,000 rows by 21 %, ten over 50 files at 400,000 by 8 %).
    At 1,000,000 rows dictionaries took the same time or less in every table that was timed (up to 100 factors, 200
    files and 1,000 row groups) but one: libcudf stacks the dictionaries of all row groups and drops the
    duplicates, so long labels in small row groups cost more than a string per row. Three factors of 10,000 labels
    of 70 characters in row groups of 5,000 rows take 25.8 ms instead of 23.1, with 334 MB instead of 466.
  - *Whose files*: only those whose `created_by` begins with "cudf version". libcudf doesn't compare the number of
    values of a version 2 data page with its number of rows, and with several row groups follows the index
    of a row that no value was written for: one damaged byte loses the GPU, where the strings mostly give an error.
    So version 2 pages have to be told apart, and arrow's footers call them version 1. Arrow writes no
    levels of its own but keeps cuplyr's when it writes such a file anew.
  - *The host* decides first, as for any other text. A chunk that it rewrites loses its dictionary and its
    `encoding_stats`, so `want_dictionaries()`, which looks at the footers after `parquet_host_plan()`, leaves
    the whole read on strings. That is the faster way: one factor of 60,000 to 100,000 levels and 1,000,000 rows
    took 2 to 7 ms longer as a dictionary. A chunk that is only decompressed, or that `rewrite()` declines, keeps
    its dictionary. Each pass of `read_files()` decides anew: one without the host can have dictionaries where
    the first had strings.
  - *What the file can get wrong*: a key that is no level is an error only if a row has it. libcudf (26.10.2)
    reports an index past the keys itself. An index that nobody wrote can be anything: past the keys it
    gives null, and a null more than libcudf reported is the same error. A footer that calls strings a
    dictionary costs time and memory only. Two false counts that cancel out are the one case that can give wrong
    levels without an error, since libcudf only compares the totals: two row groups of 1,000 rows whose rows and
    values are 1,010 and 990 by the footer, or whose data pages hold 1,001 and 999 values by their headers. Rows
    then take an index nobody wrote or one of their neighbours', or the GPU is lost. By way of strings such a
    file loses the GPU too.
  - `parquet_last_read()$dictionaries` counts the factor columns that came this way.
- **The INT_MIN check trusts statistics.** A column is not reduced when every row group's min
  statistic (from the read's own parse) is above the sentinel, the chunk has the schema's physical
  type and no integer annotation of another width, the column order is TYPE_ORDER, the bounds are
  consistent and the walk did not mark the column's statistics untrusted (`stats_bad` of the
  footers as they are at the run). The other short columns are concatenated and reduced
  once. A file with a false minimum AND INT_MIN stored as a value keeps it as a number; pushdown
  trusts the same statistics.
- `parquet_footer_counts()` counts walks (open and check; not the walk that finds a page index),
  libcudf footer parses, 0-row reads, INT_MIN reductions
  and page-index-only handovers, the page headers that a read by position chose by, and the pages at which it gave up
  (for tests).
- The schema holds mapped types only (`parquet_type_map()`), so no verb sees a type the file
  introduced. An INT_MIN or INT64_MIN in a file is nulled at read: it is R's `NA`.
- libcudf compares the schemas of several files element by element, annotations included, so files
  whose columns agree can still be refused.
- libcudf strips `ARROW:schema` from the metadata it returns. cuplyr finds it in the footer bytes,
  bounds-checked, and never unserializes anything from a file.
- kvikio is put in compatibility mode unless `KVIKIO_COMPAT_MODE` is set. Its default writes a
  `cufile.log` into the working directory.
- `.onLoad` sets `LIBCUDF_USE_DEBUG_STREAM_POOL=1` unless the variable exists. Otherwise the
  reader forks streams, and later verbs run a few percent slower under the async memory resource.
  libcudf tests for the variable's presence, not its value, and only before the first read.

**Predicate pushdown** (`R/pushdown.R`, `cuplyr.parquet_pushdown`). The reader applies a pushed
conjunct to every row and also skips row groups by their statistics.
- A conjunct is pushed only as `col <cmp> literal` on an INT32, INT64, Date or POSIXct column whose
  file type is the schema type, with a literal that converts exactly (whole seconds for a POSIXct,
  within 2^53 for INT64), or as `!is.na(col)` on an INT32 or INT64 column.
- **Never strings or doubles.** libcudf skips a row group whose double bounds are NaN, which loses
  rows, and it reads a string column's deprecated statistics, whose byte order differs. The filter runs above the scan instead, and only the row-group skipping is lost.
- The reader sees R's integer `NA` as a number, so `<`, `<=` and `!=` carry an extra `col > MIN`.
  `is.na()` is never pushed.
- Nothing is pushed from a grouped or rowwise filter, or from one that holds a checked integer.
- What isn't pushed stays above the scan. A part that isn't a complete logical expression alone
  (`scan_part_standalone()`) keeps the whole filter there.
- **Footer statistics are checked first** (`parquet_footer.cpp`), because libcudf trusts them: a
  bound of the wrong width crashed the session, and an inverted bound or a wrong null count drops
  rows. A column with statistics that can't be right is never pushed, and a footer the walk can't
  parse means no column is. Statistics that are consistent but false can't be seen.

**Writing** goes to a temporary file that is renamed into place. The table is written in slices of
whole row groups, since libcudf sizes its buffers per write. libcudf ends a row group only at a
whole page fragment, so slices start at multiples of the real group size, which gives the row
groups of a single write. Nullability is set per column, or the chunked writer marks every column
optional.

### CSV

- libcudf's CSV reader takes no predicate.
- Every column is read as a string. `R/io-csv.R` guesses the types with a port of vroom's guesser,
  on the rows vroom would sample, and `io_csv.cpp` converts with readr's rules. libcudf's typed
  parse differs from readr's. Doubles have the bits of `bsd_strtod()`, which isn't correctly
  rounded: `to_double()` takes libcudf's `to_floats()` where the two agree (at most 18 digits, a
  decimal exponent of -28 to 28) and repeats the arithmetic in `parse_double()` elsewhere.
- Each type has a fast path for the ordinary text and a general path for the rest, and the results
  are the same (`test-parity-401-*.R`). Doubles: see above; a row with more than 18 digits (zeros in
  front count, so `0.000123456789012345` too) or a decimal exponent past 28 either way goes to
  `parse_double()`, which reads a written exponent from its digits after the sign and the zeros in
  front of them (the first 18, more being a huge exponent) and clamps it at 307 as vroom does;
  readr's exponent is a 32-bit int, so from 2^31 on the two differ (the help page says so). Integers
  (INT32 and INT64): `to_integer()` takes a row that is an optional `-` and 1 to 9 digits (18 for
  INT64) straight from `to_integers()`, and the rest through `integer_any()` (a regex, the range,
  and the count of values too large for the type), scattered back. The fast class is decided from
  `count_bytes()` and `starts_with()`, not from `is_integer()` alone, which takes `+5` and a lone
  `-` (readr reads `+5` as NA and a lone `-` as 0), so those two are excluded in the AST whatever
  the libcudf version. Date-times: `to_datetime()` reads the shape of the first text that has one on
  the host, parses the column by that format and keeps the rows that write back to their text, then
  goes round again on the rows left (a few shapes at most); what is left after that goes to
  `datetime_any()` (at once all `NA` when no row is a date-time), which relies on `to_timestamps()`
  reading a clock that stops early (`10:30` against `%S`) as zeros for the rest: libcudf's header
  leaves that undefined, and `test-parity-401-datetimes.R` ("a clock cut short") is the check when
  libcudf moves.
- An eager read whose types are guessed parses the file once: `gpu_csv_sample(keep = )` keeps
  the text of every column the read returns, `csv_make_scan()` puts it in `scan$text` and
  `csv_lower_scan()` converts it with `gpu_csv_convert()`. A lazy table keeps no text (the plan
  reads the file as it is when it runs). The kept text is a table of the `read_csv` call's
  release scope, so an out-of-memory retry (which repeats the call) frees the first attempt's text
  before it parses the file again; `test-parity-401-reads.R` and `-cost.R` inject the error into
  `gpu_csv_convert()` for that.
- Two hooks for tests, like `parquet_write_slice_bytes()`: `csv_slice_rows()` (the rows
  converted at a time, `2^20`) and `csv_small_file_bytes()` (a file up to this size, `4 MiB`, is
  read into host memory and its bytes looked at, to skip the trimming and the quote pass on the
  GPU; 0 turns that off). With no argument they return the setting; with one they set it and
  return the old value invisibly. Both are arguments of the binding, not C++ state.
- **Two inputs fault the GPU inside libcudf**: `detect_whitespace_around_quotes`, which must stay
  off, and a file whose last byte opens a quoted field, which `csv_check_tail()` refuses first.
- Which lines count as blank or short depends on the line alone, never on the columns the plan
  reads.
- Conversions run 2^20 rows at a time, so their memory is bounded.

## Memory

### Shared columns

A `GpuTable` (`gpu_table.hpp`) is a vector of columns with shared ownership.
- **A column that belongs to a table is immutable.** Never release, move, or take a mutable view
  of an input's column, or set its null mask. Change a column only while the kernel that made it
  still owns it.
- Pass an input column through with `get_shared_column()`. `select()`, `rename()`, untouched
  mutate columns and `bind_cols()` allocate nothing.
- Don't keep a raw `cudf::column_view` across calls: it is valid only while some table holds the
  column.
- Each chunk of `group_split()` owns one packed buffer, so a kept chunk holds only its own rows.

### Release scopes and the OOM retry

Intermediate tables are freed when the user's call returns, not at the next garbage collection
(`gpu_scope.cpp`, `wrap_gpu_call()` in `R/utils.R`).

- **Ownership.** A table belongs to the user-level call that made it: the innermost cuplyr
  function whose caller isn't cuplyr code (`gpu_entry_frame()`). Under `load_all()` a test's
  environment descends from the namespace, so `topenv()` can't decide this.
- `wrap_gpu_call()` opens a step scope around every GPU step, and tables reachable from its value
  survive it. The search goes through lists, attributes and ALTREP payloads. **It doesn't enter
  environments or closures**: a table returned only there, or parked in a cache, is released, and
  using it raises "GPU table was released".
- A function that leaves by a non-local return must settle its scope with the value first.
- **`expr` in `wrap_gpu_call()` must be safe to run twice**, because the outermost wrapper retries
  once when out of memory. It draws no random numbers and assigns nothing it reads.
  `slice_sample()` wraps the gather only.
- A GPU call outside `wrap_gpu_call()` gets neither the release nor the retry.
- After some CUDA errors every later allocation fails as if out of memory. Those raise
  `cuplyr_error_gpu_fatal` ("restart R") at once, tested before the OOM case. A condition that R
  code classed on purpose passes through unchanged.

### The memory resource

`memory_resource.cpp` and `R/gpu-memory.R` install one RMM resource per process at the first GPU
call: `async` by default, or `pool`, or `cuda` for none. `async` gives freed memory back to the
device at `gpu_gc()`. `pool` keeps its high-water mark. `?gpu_memory_state` documents the
switches, which are read only by the load that creates the resource.

- **It is never freed.** Columns and libcudf's own map point into it, also from a second copy of
  the library, and every copy stays mapped (`RTLD_NODELETE`).
- **The release threshold is unset by default.** RMM then keeps everything it has freed: 26.02
  documents the default as the device's total memory, 26.10 as the largest 64-bit value. A
  threshold you set caps the whole reservation, memory in use included, at every sync, and a
  session that holds more than it ran 23 to 34% slower.
- **On RMM 26.02** the resource must also be installed through the legacy setter, or libcudf's
  default allocations bypass it. `cuplyr_mr.hpp` is the only file that knows either RMM API.
- `gpu_allocatable_bytes()` answers "will it fit". Free device memory doesn't, since the resource
  holds memory that is free to cuplyr.
- `gpu_info()` costs about 0.7 ms. Code on a verb's path uses `gpu_mem_info()`.

### Transfers and streams

- Uploads and `collect()` go through at most four pinned 4 MiB buffers and one private stream
  (`transfer_staging.cpp`). A transfer of up to 64 KiB is a plain copy. A failed pinned allocation
  makes a transfer slower, never an error.
- Device buffers are allocated and used on the default stream, and events order the two. Nothing
  is in flight when control returns to R, and no libcudf call runs on the transfer stream.
- A staging chunk has 16 readable zero bytes past its end (`kSlack`), which the string code reads.
  Keep them for every new source of chunks.
- The buffer pool is never destroyed by a static destructor: CUDA may be gone at exit.
- A verb returns when its work is queued. A timing needs `gpu_sync()`. `collect()` and `print()`
  wait by themselves.
- **Text to R** (`fill_character()`, `transfer_io.cpp`): R's lookup of one string per row is
  most of a `collect()` of text. From `collect_text` rows (the sorted-path threshold, so
  `gpu_sorted_min_rows()` and `cuplyr.sorted_min_rows` reach it) the column is encoded with
  `cudf::dictionary::encode()` when `cudf::approx_distinct_count` is at most a share (0.7) of its
  **non-null** rows: a null row costs no lookup on either route and the sketch leaves nulls out,
  so nulls count neither for nor against; a column with no non-null row never takes it, a share
  of 0 or less never, a share >= 1 always (no sketch). R then makes one string per key and every
  row gets its key by its code (null rows are NA; the index under a null is never read).
  `std::bad_alloc` in the sketch or the encode gives today's route, as does a column that does not
  qualify or whose keys hold a NUL byte (or a string past R's limit): today's route then raises
  today's error, naming the first such string in row order. A wrong estimate costs time, never a
  value. Every path to R takes it (`collect()`, `pull()`, group keys, `group_split()`, CPU
  fallbacks); factor levels never do (`may_encode = false`: keys are distinct by definition).
  The keys' offsets and bytes (64-bit offsets possible) come down to host buffers first, the NUL /
  length check runs on them, and the codes stream afterwards into a loop that allocates no R memory
  (`fill_from_dictionary()`). Test hooks:
  `gpu_collect_text_max_share(x)` (NA reads) and `gpu_sorted_hits()[["collect_text"]]`, one hit per
  column filled from codes.
- **An R error on the way to R** (`gpu_collect()`, `gpu_collect_slice()`, `gpu_head()`: `collect()`,
  `pull()`, `print()`). R's out-of-memory error and an embedded NUL in `Rf_mkCharLenCE()` leave the
  C++ code by `longjmp`, past every destructor: an `Rcpp::XPtr` or any Rcpp-preserved object stays in
  Rcpp's precious list (the table's external pointer is then never collected and the table stays on
  the card for the session), host buffers and the table's `shared_ptr` are never released. The rules
  for everything these three call (the block comment above the download code in
  `transfer_io.cpp` has them; `test-parity-419-collect-unwind.R` tests them):
  1. **Nothing Rcpp-preserved and no copy of the table's `shared_ptr` is alive at an R call that can
     jump.** The exports take `SEXP` (never `CharacterVector`: the generated wrapper preserves it),
     reach the table through `get_table_view_raw()` (the address, no named `XPtr`; the `.Call`
     argument keeps the pointer alive) and make R objects with `Rf_allocVector()` under
     `PROTECT`/`Rcpp::Shield`, or as an element of the protected result list. R resets its own
     protect stack on a jump.
  2. **An R call that can jump while a C++ object with a destructor is alive runs in a region of the
     export's `UnwindToken`.** The token is made first in the export, before any C++ object exists, and
     serves every region in turn (a region's value is kept in it until the next region ends: store it
     in the protected result at once). One region makes one column's vector and attributes
     (`new_vector()`, through `Slot`) and one makes the strings of one staging chunk (`fill_strings()`);
     never one per string (a `setjmp` per 4 MiB is free, one per string is not).
  3. **A region holds R's own calls and plain loops only**: nothing that throws (`check_cuda`, `new`,
     `std::vector::insert`, `Rcpp::stop`) and nothing with a destructor. Work that can throw is done
     before the region (the carry of a string spanning chunks, the check for a string past R's limit).
     `UnwindToken` is in `r_unwind.hpp`; `gpu_parquet_read()` follows the same rules (its pointer is
     made before there is any device memory, the notes on it in one region).
  4. **Exports are `// [[Rcpp::export(rng = false)]]`**: the generated `RNGScope` raises a counter
     inside Rcpp, shared by every Rcpp package, which a skipped destructor leaves raised.
  The error the user sees is R's own, unchanged. **Any R allocation can jump**, with an error (out of
  memory, a NUL byte) or with an interrupt: R's garbage collector ends with `END_SUSPEND_INTERRUPTS`
  and delivers a pending Ctrl-C at the first allocation that triggers a collection. That is why every
  allocation on these routes runs in a region, and why no allocation is "too small to fail". No C++
  on them raises an R warning, so `options(warn = 2)` is not a source of jumps. Device memory in a
  skipped frame (the staging pool) is waited for and freed by the next operation's
  `begin_operation()`. A new converter takes a `Slot`, allocates its vector with `slot.make()` and
  writes into it; it never builds an Rcpp vector. Other exports that hold an `XPtr` while they call R
  do not follow these rules. Code whose caller holds a device column (`decimal_to_f64_column()`, for
  the parquet reader) makes no R object at all: an allocation there would leak the column. The
  exports R calls after the transfer (`factor_from_codes_cpp()`, `int64_bits_to_double()`,
  `gpu_dim()`, `gpu_dim_or_gone()`) keep rules 1 and 4 too: with an Rcpp vector as the argument, a
  failed allocation of the result keeps the collected column in R's memory for the session. A
  `SEXP` argument is not coerced, so they check its type and the R caller passes the exact one.
- **Huge pages for a large result** (`collect()`, `pull()`; not `print()`, which collects about ten
  rows). R takes a large vector's memory fresh from the system, and the first write to each 4 KiB
  page is a page fault: about half the time of a 1e7-row, four-column `collect()`. `Slot::make()`
  calls `advise_huge_pages()` (`transfer_io.cpp`), `madvise(MADV_HUGEPAGE)` on the whole huge pages
  inside the new numeric, integer or logical vector's data (start rounded up, end down, so never a
  byte outside the vector), after R allocates it and before the first write. The advice is therefore
  only given for a vector made through `slot.make()`; a new converter that allocates in any other
  way gets none, and a vector R initialises itself (character, list) is written before cuplyr can
  ask, so those get none either. Any error from the call is ignored. **It is given only where the
  kernel's THP `defrag` setting (the bracketed word in
  `/sys/kernel/mm/transparent_hugepage/defrag`) is `defer` or `never`**, read once together with
  `hpage_pmd_size` (2 MiB if absent); `enabled` = `never`, any other `defrag` (the kernel default
  `madvise`, `defer+madvise`, `always`) or a missing file means no advice. Under those settings a
  fault in an advised range may stall to compact memory directly, which on a host whose memory is
  full of page cache could make `collect()` slower and push cached file data out; that could not be
  measured on the development machine (`defrag` = `defer`), so the gain is only claimed where
  nothing can stall (maintainers' decision, #417). A factor's codes and a POSIXct outside UTC are
  copied again in R afterwards, so the gain there is smaller. Test hooks: `gpu_collect_hugepages(on)`
  (logical; NA reads; returns the old setting; default TRUE) switches the advice, and
  `gpu_collect_hugepage_count()` counts the vectors advised with a successful call in this process
  (`test-parity-417-collect-hugepages.R`).

## Per-call cost

At 1,000 rows a verb is almost all R, about 0.4 ms. `eager_verb_floor_1e3` in the perf gate,
`test-parity-F68b-floor.R` and `test-parity-F110-verb-cost.R` guard it.

- **A fast path** may skip work only when it proves the general path's answer from cheap facts:
  one `all.names()` pass, a type, a length. It takes the general path for anything else. Nothing
  is cached across calls, and every check still runs at the verb.
- **Capture**: `filter()`, `filter_out()`, `mutate()` and `summarise()` capture their dots with
  `rlang::quos(...)`, at a seventh of the cost of `enquos()`. dplyr does the same. `transmute()`,
  `arrange()`, `group_by()`, `select()`, `rename()` and `relocate()` keep `enquos(...)`, as dplyr
  does.
- When no dot mentions a name in `dots_screen_fns` (`R/across.R`), the rewrites are skipped. A new
  rewrite that looks for a name adds it there.
- Read fields with `.subset2()`. Use `set_union()`, `set_diff()` and `set_intersect()` instead of
  base's set functions, loops instead of `vapply()` closures, and no `structure()` for IR nodes.
- `sys.frames()` and `sys.parents()` are quadratic in the depth of the stack.

## CPU fallbacks

`gpu_fallback()` (`R/fallback.R`) runs a call in dplyr and signals it as `cuplyr.fallback` says.
Its reason must come from the code that made the decision.

- The parser records why it gave up with `fallback_cause()`. The code that judges the dots claims
  the failing one with `fallback_dot_failed()`. The fallback reads the claim with
  `fallback_failed_reason()`, right after. Don't write a helper that looks at the dots a second
  time: it disagrees with the parser sooner or later.
- A parse made only to test something runs inside `fallback_probe()`, so it can't supply a reason.
- "`f()` has no GPU implementation." comes only from `fallback_no_gpu_text()`, which checks that
  it is true.
- A verb built on another reports under its own name (`fallback_notice_as()`).

**Errors** should be dplyr's, with dplyr's call and context (`verb_error_call()`,
`mutate_dot_error()`). While `dplyr::bind_rows()`/`bind_cols()` hands a bind to cuplyr, the
entry frame is `vec_proxy.tbl_gpu()`; `error_entry_frame()` names dplyr's binder frame instead. A native error for a missing column is raised only when nothing before it
could have failed first.

**Plan text.** `show_query()` and `explain()` print from `R/plan-text.R`, and
`tests/testthat/_snaps/parity-10-explain.md` pins the format. An op whose IR differs from the
user's call needs a case there. The history of CPU steps (`origin`) is plain text: a stored AST
would keep a GPU table alive.

## libcudf notes

- Every difference between 26.02 and 26.10 goes through `cuplyr_compat.hpp`. Deprecated functions
  are replaced there, and nothing in the sources may silence a deprecation:
  `tools/check-deprecations` turns one into an error. `regex_literal_fast_path()` detects the
  member `regex_program::get_literal_fast_path()`, not the version: 26.02 lacks it, and the call
  answers `nullopt` there.
- **Joins** are in `cudf/join/`: `join.hpp` (inner, left, full, cross), `filtered_join.hpp` (semi
  and anti, a class built once and probed), `mixed_join.hpp` (equality keys and a predicate),
  `conditional_join.hpp` (a predicate only).
- `bitmask_allocation_size_bytes()` is in `cudf/null_mask.hpp`. There is no `cudf/bitmask.hpp`.
- `cudf::gather()` takes a `negative_index_policy` on 26.10 but not on 26.02, so join maps are
  made non-negative first.
- On 26.10 `cudf/ast/expressions.hpp` needs `<variant>` included before it.
- `cudf::dictionary::encode()` gives its keys in order of first appearance, not sorted as its
  header says; `text_rank()` sorts them itself. The indices are INT32 for any string column
  (the row count is below 2^31, 64-bit offsets or not).
- Device-side Thrust needs nvcc, which the build doesn't use.
- A stream is a `cuda::stream_ref`. Only `cuplyr_mr.hpp` names `rmm::cuda_stream_view`.
- A header that can't be found: look in `$CONDA_PREFIX/include/cudf` and at
  `inst/binding/src/Makevars`. `tools/build` rebuilds from scratch when the active RAPIDS isn't
  the one recorded in `inst/binding/src/.cuplyr-build-env`.

## Testing

The commands are in `.claude/CLAUDE.md`, how the suite is split in `.github/CONTRIBUTING.md`.

| Helper (`tests/testthat/helper-*.R`) | Use |
|---|---|
| `skip_if_no_gpu()`, `skip_if_no_binding()` | first line of a test that needs the GPU, or only the library |
| `expect_same_as_dplyr()`, `expect_same_as_dplyr_lazy()` | run a pipeline on both and compare values, column types, NaN positions and groups |
| `expect_parquet_same_as_dplyr()` | the same for a pipeline over a file |
| `gpu_alloc_snapshot()`, `gpu_alloc_used_bytes()` | what this session has allocated; memory tests use these, not device memory |
| `gpu_own_device_used_bytes()`, `run_with_pool_off()` | claims about the device itself |
| `gpu_child_r()` | the only way to start a child R process: it frees cached GPU memory first |
| `timing_medians()`, `timing_retry()` | timings, instead of `proc.time()` loops |

- `ignore_col_types =` and `ignore_nan =` take a reason as text. `arrange_by =` is only for
  results whose row order dplyr doesn't define.
- Compare an eager and a lazy result through `tibble::as_tibble()`.
- C++ test hooks: `gpu_oom_inject(n)` fails the next allocations, `gpu_alloc_tracking()` counts
  them, `gpu_test_make_column()` makes any libcudf type, `gpu_transfer_simulate_failure()` breaks
  a transfer, and `parquet_last_read()` and `csv_last_read()` tell what a reader was asked for.
- To check that a verb leaks nothing, measure what a full `gc()` frees with the result still
  referenced (`test-parity-F58-free.R`).
- What happens at load is tested in a child process.
- **Never compile while the suite runs.** The runner builds the binding once, and its children
  load it with `compile = FALSE`. `load_all(compile = TRUE)` deletes the library under the other
  processes.
- `CUPLYR_DISABLE_GPU=true` makes `has_gpu()` `FALSE` without loading the binding, and
  `tools/check --no-gpu` checks the package that way. Examples that need the device carry
  `@examplesIf has_gpu()`.

**Vignettes** ship with their output. Edit `vignettes/<name>.Rmd.orig`, run
`tools/vignettes-knit <name>`, and commit both files. A change to the prose may be made by hand in
both.
- The suite compares a checksum of the code and the text outside the chunks. Output that has
  changed shows only in `tools/vignettes-knit --check`, which needs a GPU and which nothing runs
  by itself.
- A warning fails the knit unless the chunk sets `cuplyr.expect_warning = TRUE`. Mark output that
  depends on the machine with `cuplyr.volatile = TRUE`.
- The knit attaches cuplyr before the vignette runs, which loads the backend and creates the memory
  resource. So the vignette's own `library(cuplyr)` prints nothing, and an option meant to come
  before it (`cuplyr.memory_resource`) has no effect.
- Figures, `kable()` tables and `results = "asis"` read as out of date, so no vignette uses them.

## Checklist for a change

- The type strings in R agree with the columns the C++ makes, and a new type is handled by
  `collect_column()`.
- The optimizer knows the new node: a barrier with a case in `barrier_input_required()`, or a rule
  in every pass.
- `$fixed_keys`, zones, factor levels and column attributes are carried where they still hold and
  dropped elsewhere.
- Rows come out in dplyr's order, `NA` included.
- A rowwise table is handled or sent to the CPU.
- A new CPU route has a reason claimed at the decision.
- `tools/document` was run after a change under `inst/binding/` or to roxygen comments.
- Tests compare eager and lazy with dplyr.
- This file still tells the truth.
