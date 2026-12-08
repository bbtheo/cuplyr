# Changelog

## cuplyr (development version)

- [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html),
  grouped
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  and [`count()`](https://dplyr.tidyverse.org/reference/count.html),
  window functions in
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) and
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html),
  [`distinct()`](https://dplyr.tidyverse.org/reference/distinct.html)
  and
  [`n_distinct()`](https://dplyr.tidyverse.org/reference/n_distinct.html)
  in an ungrouped
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  skip work when the rows are already in the order they need, for
  example right after
  [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html) or
  on data that arrives sorted. At 1e7 rows with integer keys:
  [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html) 6x,
  [`n_distinct()`](https://dplyr.tidyverse.org/reference/n_distinct.html)
  13x,
  [`distinct()`](https://dplyr.tidyverse.org/reference/distinct.html)
  2x, window functions 1.9x and grouped
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  1.6x faster, and
  [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html) on a
  sorted string key about 100x. The check runs on the GPU each time, so
  nothing depends on a stored “sorted” flag, and only for tables above a
  size set per operation (10,000 to 4 million rows); on unsorted data it
  adds about 0.05 ms. Joins and
  [`distinct()`](https://dplyr.tidyverse.org/reference/distinct.html) on
  string keys keep their current route, which measured faster
  ([\#16](https://github.com/bbtheo/cuplyr/issues/16)).

- [`install_cuplyr()`](https://bbtheo.github.io/cuplyr/reference/install_cuplyr.md)
  is deprecated and will be removed in 0.4.0. Use
  `install.packages("cuplyr")` and then
  [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md).
  [`install_cuplyr()`](https://bbtheo.github.io/cuplyr/reference/install_cuplyr.md)’s
  `method` and `configure_args` arguments are replaced by
  `cuplyr_install(source = TRUE, prefix = ...)`. `repo` and `ref` have
  no counterpart: install the version of the package you want and run
  [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md).
  A call warns once, naming the argument when it is one of those four
  ([\#184](https://github.com/bbtheo/cuplyr/issues/184)).

- [`detect_environment()`](https://bbtheo.github.io/cuplyr/reference/detect_environment.md)
  and
  [`diagnose_loader()`](https://bbtheo.github.io/cuplyr/reference/diagnose_loader.md)
  are deprecated and will be removed in 0.4.0.
  [`diagnose_loader()`](https://bbtheo.github.io/cuplyr/reference/diagnose_loader.md)
  is replaced by
  [`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
  (it did not see a source build, the downloaded runtime or
  `CUPLYR_BINDING`);
  [`detect_environment()`](https://bbtheo.github.io/cuplyr/reference/detect_environment.md)
  has no replacement
  ([\#184](https://github.com/bbtheo/cuplyr/issues/184)).

- `install.sh` prints a deprecation notice on stderr and will be removed
  in 0.4.0.
  [`verify_installation()`](https://bbtheo.github.io/cuplyr/reference/verify_installation.md)
  no longer sets `LD_LIBRARY_PATH` on Colab and cloud GPUs, which had no
  effect after the process started, and
  [`check_deps()`](https://bbtheo.github.io/cuplyr/reference/check_deps.md)
  and
  [`verify_installation()`](https://bbtheo.github.io/cuplyr/reference/verify_installation.md)
  point to
  [`?cuplyr_install`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
  ([\#184](https://github.com/bbtheo/cuplyr/issues/184)).

- New article
  [`vignette("installation")`](https://bbtheo.github.io/cuplyr/articles/installation.md):
  the requirements,
  [`install.packages()`](https://rdrr.io/r/utils/install.packages.html)
  followed by
  [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md),
  the cache and mirror settings, managing the runtime, the conda and
  source-build alternatives, and what each loader error means. The
  README and the getting-started vignette now lead with the same route
  ([\#184](https://github.com/bbtheo/cuplyr/issues/184)).

- A verb,
  [`compute()`](https://dplyr.tidyverse.org/reference/compute.html),
  [`collect()`](https://dplyr.tidyverse.org/reference/compute.html) or
  [`read_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md)
  that hits a CUDA error leaving the GPU unusable for the rest of the R
  session (an illegal memory access, a kernel launch failure) now raises
  `cuplyr_error_gpu_fatal` at once, with a message that names the CUDA
  error and says to restart R. Before, that error and every later GPU
  step were reported as running out of memory: cuplyr ran
  [`gc()`](https://rdrr.io/r/base/gc.html) and
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md),
  retried, and advised freeing tables, and
  [`read_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md)
  called the file invalid
  ([\#245](https://github.com/bbtheo/cuplyr/issues/245)).

- `cuplyr_install(source = TRUE, prefix = )` builds the GPU binding on
  your machine from the sources that ship with cuplyr, against the
  RAPIDS headers and libraries of a conda or pixi environment (`prefix`,
  by default the active conda environment). It needs a compiler and
  `make` and downloads nothing, so it is the way to use cuplyr with an R
  version or Linux platform that has no prebuilt binding. The build is
  checked like a download (a test load in a separate R process and the
  routines against what cuplyr expects), kept in the cache, and loaded
  after a binding shipped in the package and before the managed runtime
  (`cuplyr_backend_info()$binding_source` is `"source"`;
  `source_build_path` and `source_build_prefix` say where it is and what
  it was built against).
  [`cuplyr_cache_clean()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
  removes builds for sources no installed cuplyr has, also on a platform
  with no managed runtime. On Colab and cloud GPUs, the check after
  [`install_cuplyr()`](https://bbtheo.github.io/cuplyr/reference/install_cuplyr.md)
  looks at the binding the install just wrote. The conda package’s test
  now checks that the package loads its own binding.
  `install_cuplyr(method = "conda")`,
  `install_cuplyr(method = "system")` and `install.sh` build the binding
  in `inst/binding` again, which they stopped doing when the C++ moved
  there ([\#183](https://github.com/bbtheo/cuplyr/issues/183)).

- [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
  is the installer for the runtime that cuplyr will run on without conda
  or a compiler. It downloads the RAPIDS and CUDA libraries (the PyPI
  wheels pinned in the package’s lockfiles) and a prebuilt binding,
  checks every file against its pinned size and sha256, relinks the
  libraries with patchelf and test-loads them in a separate R process
  before they count as installed. An interrupted or failed install
  leaves nothing behind that does, and two installs at once wait for
  each other. It installs into `CUPLYR_CACHE_DIR` (default
  `tools::R_user_dir("cuplyr", "cache")`), can fetch from a `https://`
  or `file://` mirror (`CUPLYR_BACKEND_MIRROR`), and downloads only when
  you call it, never when cuplyr is loaded, installed or checked.
  [`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
  shows what is pinned and installed,
  [`cuplyr_runtime_audit()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
  re-checks the installed files against the inventory written at install
  time, and
  [`cuplyr_cache_clean()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
  removes what no cuplyr installation uses. No prebuilt binding is
  published yet ([\#181](https://github.com/bbtheo/cuplyr/issues/181)),
  so for now
  [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
  stops at “no prebuilt cuplyr binding is published”
  ([\#179](https://github.com/bbtheo/cuplyr/issues/179)).

- [`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
  and
  [`has_gpu()`](https://bbtheo.github.io/cuplyr/reference/has_gpu.md):
  cuplyr now loads its GPU backend on first use, not when the package
  loads. The first call that needs the GPU
  ([`library(cuplyr)`](https://github.com/bbtheo/cuplyr) is one) loads
  the first complete binding of `CUPLYR_BINDING`, the one shipped in the
  package, or the managed runtime that
  [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
  installed; loading the package itself loads no native code and creates
  nothing. Each way it can fail is an error that names the fix: the
  runtime is not installed (run
  [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md),
  with the download size), no binding for this R version or platform, no
  NVIDIA driver or one too old for CUDA 13 (with the CUDA version it
  supports), a damaged file
  ([`cuplyr_runtime_audit()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md),
  then `cuplyr_install(reinstall = TRUE)`), a system library older than
  the binding needs, or another libcudf in the process.
  [`has_gpu()`](https://bbtheo.github.io/cuplyr/reference/has_gpu.md) is
  `FALSE` without a message in each case, and a runtime installed during
  the session is found by the next call.
  [`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
  reports `binding_source` and `binding_error`, and
  [`check_deps()`](https://bbtheo.github.io/cuplyr/reference/check_deps.md),
  [`verify_installation()`](https://bbtheo.github.io/cuplyr/reference/verify_installation.md)
  and
  [`diagnostics()`](https://bbtheo.github.io/cuplyr/reference/diagnostics.md)
  say which binding was chosen and why; on the managed runtime they give
  its libcudf version, and
  [`check_deps()`](https://bbtheo.github.io/cuplyr/reference/check_deps.md)
  no longer asks for a CUDA toolkit. Without a backend,
  [`show_gpu()`](https://bbtheo.github.io/cuplyr/reference/show_gpu.md)
  and
  [`gpu_details()`](https://bbtheo.github.io/cuplyr/reference/gpu_details.md)
  (`backend_error`) give the loader’s reason
  ([\#180](https://github.com/bbtheo/cuplyr/issues/180)).

- [`read_csv_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_csv_gpu.md)
  is new: it reads a CSV file on the GPU, eagerly or as a lazy scan that
  a later
  [`select()`](https://dplyr.tidyverse.org/reference/select.html) or
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  prunes to the columns it uses
  ([`explain()`](https://dplyr.tidyverse.org/reference/explain.html)
  shows `csv scan:`). For most well-formed files it gives the columns
  and values of
  [`readr::read_csv()`](https://readr.tidyverse.org/reference/read_delim.html):
  the column types are guessed from the rows readr samples,
  `col_types =` declares types by R type name, and `col_names`, `skip`,
  `n_max`, `delim`, `quote`, `na` and `decimal_mark` work as in readr,
  with doubles that have readr’s bits. A value that is not of its
  column’s type is `NA` with a `cuplyr_warning_csv_parse` warning. A
  lazy table has no reader filter, one file is read per call, and a
  column readr guesses as `number` or `time` is `character`. How a file
  that is not well-formed reads, the few well-formed values that read
  differently (such as `"Yes"`, a quoted word followed by a space, which
  reads as `Yes`), and the other differences from readr are in
  [`?read_csv_gpu`](https://bbtheo.github.io/cuplyr/reference/read_csv_gpu.md)
  ([\#226](https://github.com/bbtheo/cuplyr/issues/226)).

- The C++ is no longer compiled when the package is installed. The
  package is pure R (`NeedsCompilation: no`, so it installs without a
  compiler, CUDA or libcudf), and the GPU code is a separate library,
  `cuplyr.so`, built from `inst/binding/` and loaded at the first GPU
  call ([\#180](https://github.com/bbtheo/cuplyr/issues/180)). Without
  it the package still loads and
  [`has_gpu()`](https://bbtheo.github.io/cuplyr/reference/has_gpu.md) is
  `FALSE`, and a call that needs the GPU says that the binding is
  missing and what to do. For development, `CUPLYR_BINDING` names the
  library to load, and a library whose routines don’t match the
  package’s list of them is refused with the differing routines named.
  `install_cuplyr(method = "conda")`,
  `install_cuplyr(method = "system")` and
  `install.sh --method=conda|system` run `./configure` at the top of the
  source tree, which no longer exists, so they fail until the new
  installers arrive
  ([\#183](https://github.com/bbtheo/cuplyr/issues/183),
  [\#184](https://github.com/bbtheo/cuplyr/issues/184)). The pixi route
  of `install.sh` and `pixi run install` still work
  ([\#178](https://github.com/bbtheo/cuplyr/issues/178)).

- [`grepl()`](https://rdrr.io/r/base/grep.html),
  [`sub()`](https://rdrr.io/r/base/grep.html),
  [`gsub()`](https://rdrr.io/r/base/grep.html),
  [`trimws()`](https://rdrr.io/r/base/trimws.html),
  [`substr()`](https://rdrr.io/r/base/substr.html),
  [`nchar()`](https://rdrr.io/r/base/nchar.html),
  [`startsWith()`](https://rdrr.io/r/base/startsWith.html),
  [`endsWith()`](https://rdrr.io/r/base/startsWith.html),
  [`lag()`](https://dplyr.tidyverse.org/reference/lead-lag.html),
  [`lead()`](https://dplyr.tidyverse.org/reference/lead-lag.html),
  [`nth()`](https://dplyr.tidyverse.org/reference/nth.html),
  [`ntile()`](https://dplyr.tidyverse.org/reference/ntile.html), the
  rolling-window functions and
  [`slice()`](https://dplyr.tidyverse.org/reference/slice.html) give
  dplyr’s result when an argument that sets how they work (`pattern`,
  `replacement`, `which`, `start`, `n`, `default`, …) reads a column
  named like an environment variable: such a call now runs through
  dplyr, which reads the column, instead of using the variable.
  `.env$name` in these arguments now stays on the GPU and reads the
  variable. `trimws(which = )` with a vector that is not one string or
  `c("both", "left", "right")` raises dplyr’s error instead of using its
  first element ([\#223](https://github.com/bbtheo/cuplyr/issues/223)).

- `second()` from lubridate on a POSIXct column gives lubridate’s value:
  a double that keeps the fractional seconds (`59.25`, not `59L`), also
  before 1970; on a Date it is a double `0`
  ([\#197](https://github.com/bbtheo/cuplyr/issues/197)).

- [`inner_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html),
  [`left_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html)
  and
  [`right_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html)
  of lazy tables now move the conditions of a
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html) after
  them into the join’s inputs with the default `relationship`, a stated
  `relationship` and `unmatched = "error"`, where before only
  `relationship = "many-to-many"` did, so
  [`explain()`](https://dplyr.tidyverse.org/reference/explain.html)
  shows them at the inputs and a parquet input skips the rows dropped by
  the conditions its reader can apply. dplyr’s many-to-many warning and
  its `relationship` and `unmatched` errors are unchanged (same text,
  row numbers and class): they are checked on the join keys of the
  unfiltered inputs, as dplyr does, and
  [`explain()`](https://dplyr.tidyverse.org/reference/explain.html)
  marks the join with a `check:` line. A join with a stated
  `relationship` or `unmatched = "error"` stays in the lazy plan and
  raises its error at
  [`collect()`](https://dplyr.tidyverse.org/reference/compute.html) or
  [`compute()`](https://dplyr.tidyverse.org/reference/compute.html).
  Conditions stay above the join when the input they would move into is
  not a plain table or parquet read with
  [`select()`](https://dplyr.tidyverse.org/reference/select.html),
  [`rename()`](https://dplyr.tidyverse.org/reference/rename.html),
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html) and
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) steps
  (an [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html),
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html),
  [`distinct()`](https://dplyr.tidyverse.org/reference/distinct.html),
  [`slice()`](https://dplyr.tidyverse.org/reference/slice.html), a
  window step or another join). Nothing moves below a `by = character()`
  join with a stated check, which still raises at the verb
  ([\#112](https://github.com/bbtheo/cuplyr/issues/112)).

- [`bind_rows()`](https://bbtheo.github.io/cuplyr/reference/bind_rows.md),
  the set operations
  ([`union_all()`](https://dplyr.tidyverse.org/reference/setops.html),
  [`union()`](https://generics.r-lib.org/reference/setops.html),
  [`intersect()`](https://generics.r-lib.org/reference/setops.html),
  [`setdiff()`](https://generics.r-lib.org/reference/setops.html),
  [`symdiff()`](https://dplyr.tidyverse.org/reference/setops.html),
  [`setequal()`](https://generics.r-lib.org/reference/setops.html)) and
  the joins that combine a `Date` with a `POSIXct` give `NA` for a
  `Date` before the year 0 or after 9999, as dplyr does, instead of a
  wrapped or out-of-range date-time
  ([\#133](https://github.com/bbtheo/cuplyr/issues/133)).

- [`inner_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html)
  and the other joins with a non-equi condition (`>=`, `<=`,
  [`between()`](https://dplyr.tidyverse.org/reference/between.html),
  [`within()`](https://rdrr.io/r/base/with.html), `overlaps()`) match a
  `NaN` key to a `NaN` key under `na_matches = "na"`, as dplyr does;
  they never matched a `NaN` key
  ([\#67](https://github.com/bbtheo/cuplyr/issues/67)).

- `!`, `&` and `|` on a double read `NaN` as `NA`, as base R does
  (`!NaN` is `NA`, `NaN & TRUE` is `NA`), for a column and for a `NaN`
  computed in the expression
  ([\#67](https://github.com/bbtheo/cuplyr/issues/67)).

- [`sum()`](https://rdrr.io/r/base/sum.html) and
  [`mean()`](https://rdrr.io/r/base/mean.html) of doubles in
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  and in [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html)
  no longer give `Inf` (or `NaN`) when a partial sum overflows but the
  result fits, as in `mean(c(1e308, 1e308))`. A double
  [`sum()`](https://rdrr.io/r/base/sum.html) or
  [`mean()`](https://rdrr.io/r/base/mean.html) can still differ from
  base R in the last bits of the largest values added, and the sign of a
  zero from [`min()`](https://rdrr.io/r/base/Extremes.html),
  [`max()`](https://rdrr.io/r/base/Extremes.html) or
  [`median()`](https://rdrr.io/r/stats/median.html) can differ;
  [`sd()`](https://rdrr.io/r/stats/sd.html),
  [`var()`](https://rdrr.io/r/stats/cor.html),
  [`cumsum()`](https://rdrr.io/r/base/cumsum.html),
  [`cummean()`](https://dplyr.tidyverse.org/reference/cumall.html),
  [`roll_sum()`](https://bbtheo.github.io/cuplyr/reference/roll.md),
  [`roll_mean()`](https://bbtheo.github.io/cuplyr/reference/roll.md) and
  rowwise sums near the double limit can still overflow
  ([\#67](https://github.com/bbtheo/cuplyr/issues/67)).

- `^` in
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html),
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html) and
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  now follows R’s rules for its special values: `x^0` and `1^y` are 1
  for any `x` and `y` (`NA` and `NaN` included), `x^2` is `x * x`, a
  `-0` base is a `0` base, and a negative base with an infinite exponent
  or a `-Inf` base with a fractional exponent is `NaN`. A power around a
  reducer (`summarise(m = mean(x)^0.5)`) runs on the GPU instead of
  falling back to dplyr. The last bit of a finite power can differ from
  R’s, which computes it in extended precision: `x^0.5` and `x^-1` are
  `sqrt(x)` and `1 / x`, correctly rounded
  ([\#123](https://github.com/bbtheo/cuplyr/issues/123)).

- [`inner_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html)
  and the other joins of a lazy table with itself (or of a table joined
  again further up the plan) run the shared steps once at
  [`collect()`](https://dplyr.tidyverse.org/reference/compute.html) or
  [`compute()`](https://dplyr.tidyverse.org/reference/compute.html), as
  dplyr evaluates a table once, so a warning of such a step, like an
  integer overflow in
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html), comes
  once. A lazy
  [`read_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md)
  table joined with itself is read once; if every use filters it with a
  condition the reader can apply and none reads a DECIMAL or nanosecond
  timestamp column, each use reads the file with its own filter instead.
  Pipelines written separately stay two evaluations, as in dplyr. Steps
  that cuplyr runs when a verb is called, before
  [`collect()`](https://dplyr.tidyverse.org/reference/compute.html), can
  still run twice: for example the input of a step that runs on the CPU,
  of
  [`nest_join()`](https://dplyr.tidyverse.org/reference/nest_join.html)
  when `y` is built from `x`, or of
  [`semi_join()`](https://dplyr.tidyverse.org/reference/filter-joins.html)
  on a grouped table with `.drop = FALSE`, and a table given twice to a
  set operation, `rows_*()`,
  [`bind_rows()`](https://bbtheo.github.io/cuplyr/reference/bind_rows.md)
  or
  [`bind_cols()`](https://bbtheo.github.io/cuplyr/reference/bind_cols.md).
  Results are unchanged
  ([\#110](https://github.com/bbtheo/cuplyr/issues/110)).

- [`case_when()`](https://dplyr.tidyverse.org/reference/case-and-replace-when.html)
  with a bare `NA` or other one-value condition (`NA ~ x`, `TRUE ~ x`)
  now gives dplyr’s result and its size-1 deprecation warning, and a
  condition that isn’t logical gives dplyr’s error.
  [`if_else()`](https://dplyr.tidyverse.org/reference/if_else.html),
  [`case_when()`](https://dplyr.tidyverse.org/reference/case-and-replace-when.html)
  and
  [`coalesce()`](https://dplyr.tidyverse.org/reference/coalesce.html)
  values that can’t be combined (a character with a number, …) give
  vctrs’ own error (same class, message and call), eager and lazy.
  Before, a bare `NA` condition, a non-logical condition and values that
  can’t be combined gave cuplyr’s own errors, and other one-value
  conditions ran without dplyr’s warning. A
  [`case_when()`](https://dplyr.tidyverse.org/reference/case-and-replace-when.html)
  whose conditions all have one value and whose `.default` is
  column-sized (a grouped
  `case_when(n() == 1 ~ "single", .default = a)`) gives dplyr’s
  recycling error where it used to return a value
  ([\#140](https://github.com/bbtheo/cuplyr/issues/140)).

- `if_else(l, NA, NA)` and `case_when(l ~ NA)` are logical, as in dplyr,
  so [`filter()`](https://dplyr.tidyverse.org/reference/filter.html)
  accepts them and keeps no row
  ([\#215](https://github.com/bbtheo/cuplyr/issues/215)).

- [`write_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md)
  writes the table in slices of whole row groups instead of encoding it
  all at once, so the GPU memory a write needs beyond the table is a
  multiple of one slice (a few hundred megabytes of table data) rather
  than of the whole table: about twice the slice with snappy, four to
  five times with zstd at the default slice size. One row group is the
  smallest slice, so only a table with more rows than one row group (1e6
  by default) saves memory; factor columns are still decoded to strings
  for the whole table first. A wide table that ran the card out of
  memory when written with zstd now writes. The row groups, row counts,
  statistics, schema and footer metadata are those of a single write;
  the page boundaries of a string column can differ
  ([\#34](https://github.com/bbtheo/cuplyr/issues/34)).

- [`write_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md)
  refuses a `row_group_size` above the largest integer
  (`.Machine$integer.max`) with a `cuplyr_error_parquet` instead of
  writing row groups of the default size after a coercion warning
  ([\#34](https://github.com/bbtheo/cuplyr/issues/34)).

- [`filter()`](https://dplyr.tidyverse.org/reference/filter.html),
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html),
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html),
  [`count()`](https://dplyr.tidyverse.org/reference/count.html) and
  other verbs spend less time in R on each call. On a 1,000-row table,
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html) takes
  about 11% less time,
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) 19%
  and a grouped
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  8%; a lazy chain of
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html),
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html),
  [`group_by()`](https://dplyr.tidyverse.org/reference/group_by.html),
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html),
  [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html) and
  [`collect()`](https://dplyr.tidyverse.org/reference/compute.html)
  takes 16% less, part of it from the faster
  [`collect()`](https://dplyr.tidyverse.org/reference/compute.html)
  ([\#8](https://github.com/bbtheo/cuplyr/issues/8)). `+`, `-`, `*`, `/`
  and comparisons of integer and double columns and numbers are parsed
  in one pass,
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  takes a shorter path for
  [`n()`](https://dplyr.tidyverse.org/reference/context.html) and
  summaries like `mean(x)`, and each verb finds more cheaply the call
  whose return frees its temporary GPU memory. Results, warnings and
  errors are unchanged
  ([\#126](https://github.com/bbtheo/cuplyr/issues/126)).

- A [`filter()`](https://dplyr.tidyverse.org/reference/filter.html) on a
  lazy
  [`read_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md)
  table no longer repeats on the GPU the conditions it gave to the
  parquet reader: `filter(x > 1000L, y == 3.5)` checks `x > 1000L` only
  while reading, and
  [`explain()`](https://dplyr.tidyverse.org/reference/explain.html)
  shows each condition once
  ([\#109](https://github.com/bbtheo/cuplyr/issues/109)).

- [`paste0()`](https://rdrr.io/r/base/paste.html) on a GPU table pastes
  a named `sep =` as one more value, as R does, instead of using it as a
  separator. [`paste()`](https://rdrr.io/r/base/paste.html) and
  [`paste0()`](https://rdrr.io/r/base/paste.html) of a single value no
  longer fail. [`paste()`](https://rdrr.io/r/base/paste.html) reads a
  `sep` column before an environment variable of the same name, and a
  `recycle0` given as a string is left to R instead of being pasted as a
  value. `recycle0 = FALSE`, written or held in a variable, now stays on
  the GPU ([\#139](https://github.com/bbtheo/cuplyr/issues/139)).

- [`read_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md)
  checks the statistics in a file’s footer before it uses them to skip
  row groups for a filter. A column whose statistics are malformed (a
  minimum or maximum of the wrong width, a minimum above its maximum, or
  a null count below zero, above the row group’s number of values, or
  saying “all missing” next to a minimum or maximum), or whose type
  annotation doesn’t fit the way its values are stored, is filtered
  after the read instead, so the rows are the file’s rows and the
  session no longer crashes, fails the read or loses them; the other
  columns of the same file still skip row groups. Doubles and strings
  still never skip row groups
  ([\#33](https://github.com/bbtheo/cuplyr/issues/33)).

- [`infer_schema()`](https://bbtheo.github.io/cuplyr/reference/infer_schema.md)
  is deprecated. It reads a table’s internal query plan and was not
  meant to be exported; it still works, with a deprecation warning, and
  will be removed in a later release. To see a table’s columns and types
  use [`names()`](https://rdrr.io/r/base/names.html) or
  [`glimpse()`](https://pillar.r-lib.org/reference/glimpse.html)
  ([\#172](https://github.com/bbtheo/cuplyr/issues/172)).

- [`sqrt()`](https://rdrr.io/r/base/MathFun.html),
  [`log()`](https://rdrr.io/r/base/Log.html) (and
  [`log2()`](https://rdrr.io/r/base/Log.html),
  [`log10()`](https://rdrr.io/r/base/Log.html)),
  [`exp()`](https://rdrr.io/r/base/Log.html),
  [`abs()`](https://rdrr.io/r/base/MathFun.html),
  [`floor()`](https://rdrr.io/r/base/Round.html),
  [`ceiling()`](https://rdrr.io/r/base/Round.html),
  [`sin()`](https://rdrr.io/r/base/Trig.html),
  [`cos()`](https://rdrr.io/r/base/Trig.html),
  [`tan()`](https://rdrr.io/r/base/Trig.html) and the arithmetic
  operators `+ - * / ^ %% %/%` (and unary `-`) of a character value (a
  column, a character literal such as `mpg + "a"`, or any expression
  that gives text) now raise dplyr’s own error at the verb, eager and
  lazy, in
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html),
  [`transmute()`](https://dplyr.tidyverse.org/reference/transmute.html),
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html),
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  and the computed keys of
  [`group_by()`](https://dplyr.tidyverse.org/reference/group_by.html),
  [`count()`](https://dplyr.tidyverse.org/reference/count.html) and
  [`distinct()`](https://dplyr.tidyverse.org/reference/distinct.html).
  Before, they gave a libcudf error or cuplyr’s own “does not support
  arithmetic on STRING columns” message
  ([\#115](https://github.com/bbtheo/cuplyr/issues/115),
  [\#194](https://github.com/bbtheo/cuplyr/issues/194)).

- [`vignette("memory")`](https://bbtheo.github.io/cuplyr/articles/memory.md)
  has new measurements of the default `"async"` memory resource against
  `"pool"`, on RAPIDS 26.10. On tables of real size (1e6 to 2.5e7 rows)
  `"async"` runs within 1-3% of the pool, reserves less, and
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)
  returns all of it, while the pool grows by doubling and never gives
  memory back. On very small tables (1,000 rows) the pool is 3-8% faster
  per call (0.007 to 0.11 ms;
  [`select()`](https://dplyr.tidyverse.org/reference/select.html) ties),
  and the vignette now says so, with advice for loops of many small
  calls. The default stays `"async"`
  ([\#32](https://github.com/bbtheo/cuplyr/issues/32)).

- cuplyr now requires dplyr 1.2.0 or later, the release that added
  [`filter_out()`](https://dplyr.tidyverse.org/reference/filter.html)
  ([\#76](https://github.com/bbtheo/cuplyr/issues/76)).

- [`has_gpu()`](https://bbtheo.github.io/cuplyr/reference/has_gpu.md) is
  `FALSE` when a device is found but its memory can’t be queried
  (exclusive mode, a busy or full device), and
  [`gpu_details()`](https://bbtheo.github.io/cuplyr/reference/gpu_details.md)
  and
  [`show_gpu()`](https://bbtheo.github.io/cuplyr/reference/show_gpu.md)
  report the CUDA error instead of a GPU with 0 bytes. The start-up
  message and the out-of-memory error name the failed query too, and the
  out-of-memory error no longer advises freeing tables when the device
  itself can’t be queried
  ([\#76](https://github.com/bbtheo/cuplyr/issues/76)).

- Reading `cuplyr.memory_pool` or `cuplyr.memory_resource` never fails:
  a value that can’t be read (a function, a symbol, a call) is reported
  as an invalid option and the default is used, instead of loading
  cuplyr without a memory resource
  ([\#76](https://github.com/bbtheo/cuplyr/issues/76)).

- The vignettes installed with cuplyr now show real output, from a run
  on a GPU, and building or reading them needs no GPU. Help-page
  examples that need a GPU are skipped on a machine without one
  ([\#138](https://github.com/bbtheo/cuplyr/issues/138)).

- [`has_gpu()`](https://bbtheo.github.io/cuplyr/reference/has_gpu.md)
  follows a new testing switch: with the environment variable
  `CUPLYR_DISABLE_GPU` set to `"true"` or `"1"`,
  [`has_gpu()`](https://bbtheo.github.io/cuplyr/reference/has_gpu.md)
  and
  [`gpu_details()`](https://bbtheo.github.io/cuplyr/reference/gpu_details.md)
  report no GPU, and loading cuplyr does not query the device or set up
  GPU memory ([\#138](https://github.com/bbtheo/cuplyr/issues/138)).

- `mean(x, na.rm = TRUE)` of a logical, integer or double in
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) and
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html),
  [`min()`](https://rdrr.io/r/base/Extremes.html)/`max(x, na.rm = TRUE)`
  of a double in
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html)
  ([`filter()`](https://dplyr.tidyverse.org/reference/filter.html)
  leaves that one to dplyr), `row_number(x)` and `ntile(x, n)` inside
  [`order_by()`](https://dplyr.tidyverse.org/reference/order_by.html)/[`with_order()`](https://dplyr.tidyverse.org/reference/with_order.html),
  integer64 `%in%`,
  [`first()`](https://dplyr.tidyverse.org/reference/nth.html)/[`last()`](https://dplyr.tidyverse.org/reference/nth.html)/
  [`nth()`](https://dplyr.tidyverse.org/reference/nth.html),
  [`n_distinct()`](https://dplyr.tidyverse.org/reference/n_distinct.html),
  [`percent_rank()`](https://dplyr.tidyverse.org/reference/percent_rank.html),
  [`cume_dist()`](https://dplyr.tidyverse.org/reference/percent_rank.html)
  and
  [`lag()`](https://dplyr.tidyverse.org/reference/lead-lag.html)/[`lead()`](https://dplyr.tidyverse.org/reference/lead-lag.html)
  with an integer64 or integer `default` (a double `default` stays on
  the CPU), and a type-based `across(where(...))` after
  [`n()`](https://dplyr.tidyverse.org/reference/context.html),
  [`row_number()`](https://dplyr.tidyverse.org/reference/row_number.html),
  [`ntile()`](https://dplyr.tidyverse.org/reference/ntile.html),
  `year()` or `roll_*()` in the same
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) now
  run on the GPU instead of the CPU.
  [`min()`](https://rdrr.io/r/base/Extremes.html)/`max(x, na.rm = TRUE)`
  of an all-`NA` group gives `Inf`/`-Inf` with dplyr’s warning, as in
  dplyr ([\#74](https://github.com/bbtheo/cuplyr/issues/74)).

- lubridate’s `year()`, `month()`, `yday()` and `wday()` on a `tbl_gpu`
  now return doubles, as lubridate does, instead of integers
  ([\#74](https://github.com/bbtheo/cuplyr/issues/74)).

- [`tbl_gpu()`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md)
  and [`collect()`](https://dplyr.tidyverse.org/reference/compute.html)
  move data between R and the GPU about twice as fast: a 1e7-row data
  frame with integer, double, logical, Date, POSIXct, factor and
  character columns uploads in about a third of the time and collects in
  under half, with every value unchanged. Copies go through a small,
  bounded pool of pinned host buffers with asynchronous copies, so
  converting one chunk overlaps the transfer of the previous one. After
  its first large transfer the R process keeps up to 16 MiB of
  page-locked host memory (4 MiB buffers, up to four) for the next one;
  a system that can’t provide page-locked memory still transfers,
  through ordinary memory and more slowly
  ([\#8](https://github.com/bbtheo/cuplyr/issues/8)).

## cuplyr 0.2.0

cuplyr 0.2.0 brings most of dplyr to the GPU. Nearly every dplyr verb
now works on a `tbl_gpu`, cuplyr’s GPU table. Most run on the GPU, and
the rest run in dplyr on the CPU with the same result. GPU tables are
lazy by default, so an optimizer runs the whole pipeline at
[`collect()`](https://dplyr.tidyverse.org/reference/compute.html). Also
new: [`join_by()`](https://dplyr.tidyverse.org/reference/join_by.html)
joins, window and rolling functions,
[`across()`](https://dplyr.tidyverse.org/reference/across.html),
[`rowwise()`](https://dplyr.tidyverse.org/reference/rowwise.html), set
operations, Parquet files on the GPU, exact `integer64` columns and a
conda package. cuplyr now needs RAPIDS libcudf 26.02 or later and a GPU
with compute capability 7.5 or higher.

### Breaking changes

- GPU tables are lazy by default.
  [`tbl_gpu()`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md)
  returns a lazy table, each verb records a step, and
  [`collect()`](https://dplyr.tidyverse.org/reference/compute.html),
  [`compute()`](https://dplyr.tidyverse.org/reference/compute.html) or
  [`print()`](https://rdrr.io/r/base/print.html) run the plan. Errors in
  a verb’s arguments are still raised by that verb, but dplyr’s
  warnings, such as integer overflow or a many-to-many join, come when
  the plan runs, at every [`print()`](https://rdrr.io/r/base/print.html)
  too. For eager tables, set `options(cuplyr.exec_mode = "eager")` or
  pass `lazy = FALSE`.

- On a lazy table with pending steps,
  [`nrow()`](https://rdrr.io/r/base/nrow.html) and
  [`dim()`](https://rdrr.io/r/base/dim.html) run the plan, while
  [`gpu_object_info()`](https://bbtheo.github.io/cuplyr/reference/gpu_object_info.md)
  and
  [`gpu_memory_usage()`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_usage.md)
  count the rows of the table it was made from and
  [`verify_gpu_data()`](https://bbtheo.github.io/cuplyr/reference/verify_gpu_data.md)
  can return `FALSE`. Call
  [`compute()`](https://dplyr.tidyverse.org/reference/compute.html)
  first.

- cuplyr needs RAPIDS libcudf 26.02 or later and is tested on 26.10.
  RAPIDS 25.12 is no longer supported
  ([\#94](https://github.com/bbtheo/cuplyr/issues/94)).

- The minimum GPU is compute capability 7.5 (Turing). The conda package
  and the pixi and conda install routes use a CUDA 13 build of RAPIDS,
  which has no code for Volta
  ([\#150](https://github.com/bbtheo/cuplyr/issues/150)).

- Results that differed from dplyr now match it:

  - Grouping follows dplyr.
    [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
    drops only the last grouping column by default
    (`.groups = "drop_last"`, with a message like dplyr’s),
    [`select()`](https://dplyr.tidyverse.org/reference/select.html)
    keeps the grouping columns, joins keep `x`’s groups,
    [`bind_rows()`](https://bbtheo.github.io/cuplyr/reference/bind_rows.md)
    keeps the first input’s groups,
    [`collect()`](https://dplyr.tidyverse.org/reference/compute.html)
    returns a `grouped_df`, and
    [`tbl_gpu()`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md)
    keeps the groups of a `grouped_df`. In 0.1.1 each of these dropped
    the groups. `ungroup(x, col)` removes only `col`; 0.1.1 removed
    every group.
  - [`group_by()`](https://dplyr.tidyverse.org/reference/group_by.html)
    evaluates its arguments as dplyr does. A tidyselect helper needs
    [`pick()`](https://dplyr.tidyverse.org/reference/pick.html), as in
    `group_by(pick(all_of(cols)))`, and a string such as `group_by("x")`
    makes one constant group; 0.1.1 took both as column names.
    [`group_by()`](https://dplyr.tidyverse.org/reference/group_by.html)
    with no arguments removes the grouping; 0.1.1 kept it.
  - `select(new = old)` renames the column; 0.1.1 kept the old name.
  - [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
    aggregates follow R’s `na.rm = FALSE` default, so a group with an
    `NA` gives `NA`.
  - An ungrouped
    [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
    of zero rows, such as after a
    [`filter()`](https://dplyr.tidyverse.org/reference/filter.html) that
    keeps none, returns one row, where
    [`sum()`](https://rdrr.io/r/base/sum.html) gives 0; 0.1.1 returned
    no rows.
  - `arrange(desc(x))` puts `NA` last, and `arrange(.by_group = TRUE)`
    sorts the group columns ascending, as dplyr does.
  - Grouped
    [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
    returns groups sorted by their keys, not in hash order, and keeps
    rows whose key is `NA` as a last group; 0.1.1 dropped those rows.
  - [`full_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html)
    fills the keys of rows found only in `y`; 0.1.1 left them `NA`.
  - Integer `+`, `-` and `*` return integers, not doubles. An overflow
    gives `NA` with R’s warning.
  - In
    [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html),
    [`sum()`](https://rdrr.io/r/base/sum.html) of integers or logicals,
    such as `sum(x > 0)`, and an ungrouped
    [`n()`](https://dplyr.tidyverse.org/reference/context.html) return
    integers, not doubles, and
    [`min()`](https://rdrr.io/r/base/Extremes.html) and
    [`max()`](https://rdrr.io/r/base/Extremes.html) of a logical column
    return integers, not logicals. A
    [`sum()`](https://rdrr.io/r/base/sum.html) too large for an integer
    is a double, as in R.
  - `NaN` stays `NaN`; it used to become `NA` on upload.
  - `integer64` columns are exact and collect to
    [`bit64::integer64`](https://bit64.r-lib.org/reference/bit64-package.html);
    they used to be uploaded as doubles, which corrupted them.
  - `POSIXct` columns keep their time zone instead of coming back in
    UTC.
  - A GPU table made from a `data.frame` collects to a `data.frame`,
    with its attributes.
  - Factor columns stay factors after
    [`select()`](https://dplyr.tidyverse.org/reference/select.html),
    joins,
    [`bind_rows()`](https://bbtheo.github.io/cuplyr/reference/bind_rows.md),
    [`bind_cols()`](https://bbtheo.github.io/cuplyr/reference/bind_cols.md),
    a lazy
    [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) and
    as
    [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
    group keys, and ordered factors stay ordered; 0.1.1 returned integer
    codes, or plain factors. Joins match factor keys by their labels;
    0.1.1 matched the codes, which paired the wrong rows when the two
    tables’ levels differed.

- Uploading a column with no GPU type (`difftime`, `hms`, `ts`,
  `POSIXlt`, a list, a matrix with several columns, …) raises an error
  that names the column, instead of losing its class. So does a verb
  that makes a `difftime` on the CPU, such as `end - start` on dates.
  Returning such columns is an open issue
  ([\#65](https://github.com/bbtheo/cuplyr/issues/65)).

- [`print()`](https://rdrr.io/r/base/print.html) uses a tibble-style
  `# A tbl_gpu: n x m` header, R type labels and factor labels.

- [`show_query()`](https://dplyr.tidyverse.org/reference/explain.html)
  is now a method for dplyr’s generic. Its argument is `x`, and it
  prints the plan as R code and returns `x` invisibly.

- `$`, `[[` and [`length()`](https://rdrr.io/r/base/length.html) of a
  GPU table give its columns, as for a data frame, and `names<-` accepts
  `NA` and empty names. In 0.1.1, `$`, `[[` and
  [`length()`](https://rdrr.io/r/base/length.html) gave the object’s
  internal fields, such as `x$schema` and `x$ptr`, and `names<-` refused
  those names ([\#4](https://github.com/bbtheo/cuplyr/issues/4)).
  [`split()`](https://rdrr.io/r/base/split.html),
  [`with()`](https://rdrr.io/r/base/with.html),
  [`subset()`](https://rdrr.io/r/base/subset.html),
  [`t()`](https://rdrr.io/r/base/t.html),
  [`as.environment()`](https://rdrr.io/r/base/as.environment.html),
  [`is.na()`](https://rdrr.io/r/base/NA.html) and
  [`anyNA()`](https://rdrr.io/r/base/NA.html) of a GPU table raise an
  error; they used to act on the internal fields.

### Installation and requirements

- cuplyr is available as a conda package, `r-cuplyr`, on the `bbtheo`
  channel on anaconda.org. It is a binary for RAPIDS 26.10 and CUDA 13
  that needs an NVIDIA driver for CUDA 13 but no CUDA toolkit or
  compiler. Install it with conda, mamba or pixi; the README has the
  commands ([\#135](https://github.com/bbtheo/cuplyr/issues/135)).

- `install.sh` and
  [`install_cuplyr()`](https://bbtheo.github.io/cuplyr/reference/install_cuplyr.md)
  build cuplyr against libcudf from pixi, conda or the system
  (`--method=` picks one). The conda route installs RAPIDS 26.10 for
  CUDA 13 with the CUDA compiler, and the pixi environments carry the
  CUDA 13 build tools, so neither needs a system toolkit
  ([\#157](https://github.com/bbtheo/cuplyr/issues/157)).

- `./configure` stops with a clear message when libcudf is older than
  26.02, and prefers the CUDA toolkit of a conda or pixi environment
  ([\#38](https://github.com/bbtheo/cuplyr/issues/38),
  [\#94](https://github.com/bbtheo/cuplyr/issues/94)).

- New
  [`check_deps()`](https://bbtheo.github.io/cuplyr/reference/check_deps.md)
  checks the driver, CUDA toolkit, libcudf and R packages,
  [`verify_installation()`](https://bbtheo.github.io/cuplyr/reference/verify_installation.md)
  runs a small GPU round trip, and
  [`diagnostics()`](https://bbtheo.github.io/cuplyr/reference/diagnostics.md)
  reports versions, the GPU, the memory resource and every option for a
  bug report, as text or JSON.
  [`diagnose_loader()`](https://bbtheo.github.io/cuplyr/reference/diagnose_loader.md)
  shows how cuplyr’s shared library resolves libstdc++, libcudf and
  libcuda ([\#14](https://github.com/bbtheo/cuplyr/issues/14),
  [\#49](https://github.com/bbtheo/cuplyr/issues/49)).

### New features

#### Verbs

- Anything with no GPU form runs in dplyr on the CPU instead of failing.
  `options(cuplyr.fallback = "warn")` reports each fallback with its
  reason and the data moved; `"error"` forbids them.

- Newly on the GPU:
  [`filter_out()`](https://dplyr.tidyverse.org/reference/filter.html),
  [`transmute()`](https://dplyr.tidyverse.org/reference/transmute.html),
  [`rename()`](https://dplyr.tidyverse.org/reference/rename.html),
  [`rename_with()`](https://dplyr.tidyverse.org/reference/rename.html),
  [`relocate()`](https://dplyr.tidyverse.org/reference/relocate.html),
  [`distinct()`](https://dplyr.tidyverse.org/reference/distinct.html),
  [`pull()`](https://dplyr.tidyverse.org/reference/pull.html),
  [`count()`](https://dplyr.tidyverse.org/reference/count.html),
  [`tally()`](https://dplyr.tidyverse.org/reference/count.html),
  [`add_count()`](https://dplyr.tidyverse.org/reference/count.html),
  [`add_tally()`](https://dplyr.tidyverse.org/reference/count.html),
  [`reframe()`](https://dplyr.tidyverse.org/reference/reframe.html), the
  [`slice()`](https://dplyr.tidyverse.org/reference/slice.html) family,
  [`top_n()`](https://dplyr.tidyverse.org/reference/top_n.html),
  [`sample_n()`](https://dplyr.tidyverse.org/reference/sample_n.html),
  [`group_split()`](https://dplyr.tidyverse.org/reference/group_split.html),
  [`group_trim()`](https://dplyr.tidyverse.org/reference/group_trim.html),
  [`group_data()`](https://dplyr.tidyverse.org/reference/group_data.html)
  and the other grouping functions,
  [`rowwise()`](https://dplyr.tidyverse.org/reference/rowwise.html), the
  `rows_*()` verbs and the `_at()`, `_all()` and `_if()` verbs.

- [`group_map()`](https://dplyr.tidyverse.org/reference/group_map.html),
  [`group_modify()`](https://dplyr.tidyverse.org/reference/group_map.html),
  [`group_nest()`](https://dplyr.tidyverse.org/reference/group_nest.html),
  [`nest_by()`](https://dplyr.tidyverse.org/reference/nest_by.html),
  [`nest_join()`](https://dplyr.tidyverse.org/reference/nest_join.html)
  and [`do()`](https://dplyr.tidyverse.org/reference/do.html) run on the
  CPU.

- `.by` works in
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html),
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html),
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html),
  [`reframe()`](https://dplyr.tidyverse.org/reference/reframe.html) and
  the [`slice()`](https://dplyr.tidyverse.org/reference/slice.html)
  family, and grouped verbs run per group on the GPU.
  [`group_by()`](https://dplyr.tidyverse.org/reference/group_by.html)
  takes computed keys and `.drop = FALSE`.

- [`rowwise()`](https://dplyr.tidyverse.org/reference/rowwise.html) runs
  elementwise expressions and row aggregates such as
  `sum(c_across(a:e))` on the GPU. On 1e5 rows that takes milliseconds,
  where dplyr takes about twenty seconds.

- `[`, `[<-` for whole columns,
  [`as.data.frame()`](https://rdrr.io/r/base/as.data.frame.html),
  [`as_tibble()`](https://tibble.tidyverse.org/reference/as_tibble.html),
  [`glimpse()`](https://pillar.r-lib.org/reference/glimpse.html),
  [`head()`](https://rdrr.io/r/utils/head.html),
  [`rbind()`](https://rdrr.io/r/base/cbind.html),
  [`cbind()`](https://rdrr.io/r/base/cbind.html),
  [`vctrs::vec_slice()`](https://vctrs.r-lib.org/reference/vec_slice.html),
  [`vctrs::vec_size()`](https://vctrs.r-lib.org/reference/vec_size.html),
  [`dplyr::bind_rows()`](https://dplyr.tidyverse.org/reference/bind_rows.html)
  and
  [`purrr::map_dfr()`](https://purrr.tidyverse.org/reference/map_dfr.html)
  work on GPU tables.

#### Lazy plans

- The optimizer now also prunes unused columns below
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html),
  [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html) and
  other barriers.

- [`explain()`](https://dplyr.tidyverse.org/reference/explain.html) and
  [`show_query()`](https://dplyr.tidyverse.org/reference/explain.html)
  print the plan as R code without running it, including the columns a
  Parquet scan reads and the reason for each CPU fallback
  ([\#10](https://github.com/bbtheo/cuplyr/issues/10)).

- Printing a lazy table runs the whole plan to show the first rows and
  keeps nothing; a plan over a Parquet file prints its schema unless it
  only selects or renames columns.

- A step whose result type or error depends on the data (an integer
  [`sum()`](https://rdrr.io/r/base/sum.html), a join with
  `unmatched = "error"`) runs at the verb, as in eager mode;
  `options(cuplyr.plan_break = "warn")` reports it.

#### Expressions

- [`filter()`](https://dplyr.tidyverse.org/reference/filter.html),
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) and
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  share one expression engine that runs on the GPU:

  - arithmetic, comparisons, logic, `%in%`,
    [`is.na()`](https://rdrr.io/r/base/NA.html),
    [`is.nan()`](https://rdrr.io/r/base/is.finite.html),
    [`between()`](https://dplyr.tidyverse.org/reference/between.html),
    [`near()`](https://dplyr.tidyverse.org/reference/near.html) and math
    functions, [`round()`](https://rdrr.io/r/base/Round.html) with R’s
    rule;
  - [`if_else()`](https://dplyr.tidyverse.org/reference/if_else.html),
    [`case_when()`](https://dplyr.tidyverse.org/reference/case-and-replace-when.html),
    [`case_match()`](https://dplyr.tidyverse.org/reference/case_match.html),
    [`coalesce()`](https://dplyr.tidyverse.org/reference/coalesce.html),
    [`na_if()`](https://dplyr.tidyverse.org/reference/na_if.html),
    [`recode()`](https://dplyr.tidyverse.org/reference/recode.html) and
    dplyr 1.2’s
    [`recode_values()`](https://dplyr.tidyverse.org/reference/recode-and-replace-values.html),
    [`replace_values()`](https://dplyr.tidyverse.org/reference/recode-and-replace-values.html),
    [`replace_when()`](https://dplyr.tidyverse.org/reference/case-and-replace-when.html),
    [`when_any()`](https://dplyr.tidyverse.org/reference/when-any-all.html)
    and
    [`when_all()`](https://dplyr.tidyverse.org/reference/when-any-all.html);
  - window functions:
    [`lag()`](https://dplyr.tidyverse.org/reference/lead-lag.html),
    [`lead()`](https://dplyr.tidyverse.org/reference/lead-lag.html), the
    ranking and cumulative functions,
    [`consecutive_id()`](https://dplyr.tidyverse.org/reference/consecutive_id.html),
    [`first()`](https://dplyr.tidyverse.org/reference/nth.html),
    [`last()`](https://dplyr.tidyverse.org/reference/nth.html),
    [`nth()`](https://dplyr.tidyverse.org/reference/nth.html),
    [`order_by()`](https://dplyr.tidyverse.org/reference/order_by.html)
    and grouped aggregates such as `x - mean(x)`;
  - summaries: [`median()`](https://rdrr.io/r/stats/median.html),
    [`quantile()`](https://rdrr.io/r/stats/quantile.html),
    [`n_distinct()`](https://dplyr.tidyverse.org/reference/n_distinct.html),
    [`any()`](https://rdrr.io/r/base/any.html),
    [`all()`](https://rdrr.io/r/base/all.html) and the rest, of any
    expression and with arithmetic around them
    ([\#22](https://github.com/bbtheo/cuplyr/issues/22));
  - base string functions:
    [`paste()`](https://rdrr.io/r/base/paste.html),
    [`substr()`](https://rdrr.io/r/base/substr.html),
    [`nchar()`](https://rdrr.io/r/base/nchar.html),
    [`toupper()`](https://rdrr.io/r/base/chartr.html),
    [`trimws()`](https://rdrr.io/r/base/trimws.html),
    [`grepl()`](https://rdrr.io/r/base/grep.html),
    [`sub()`](https://rdrr.io/r/base/grep.html),
    [`gsub()`](https://rdrr.io/r/base/grep.html),
    [`startsWith()`](https://rdrr.io/r/base/startsWith.html), …;
  - factor comparisons with labels and
    [`as.character()`](https://rdrr.io/r/base/character.html);
  - `Date` and `POSIXct` literals, casts and `date + n`, lubridate’s
    date parts (`year()`, `hour()`, `wday()`, …) and fixed-unit
    `floor_date()`, `ceiling_date()` and `round_date()`.

- [`across()`](https://dplyr.tidyverse.org/reference/across.html),
  [`if_any()`](https://dplyr.tidyverse.org/reference/across.html),
  [`if_all()`](https://dplyr.tidyverse.org/reference/across.html),
  [`cur_group_id()`](https://dplyr.tidyverse.org/reference/context.html)
  and
  [`cur_column()`](https://dplyr.tidyverse.org/reference/context.html)
  run on the GPU;
  [`pick()`](https://dplyr.tidyverse.org/reference/pick.html) as a data
  frame and
  [`cur_group()`](https://dplyr.tidyverse.org/reference/context.html)
  run on the CPU.

- A function of your own named like one cuplyr runs on the GPU
  ([`mean()`](https://rdrr.io/r/base/mean.html),
  [`lag()`](https://dplyr.tidyverse.org/reference/lead-lag.html), …) is
  the one called, as in dplyr.

#### Joins and set operations

- The mutating joins,
  [`semi_join()`](https://dplyr.tidyverse.org/reference/filter-joins.html),
  [`anti_join()`](https://dplyr.tidyverse.org/reference/filter-joins.html)
  and
  [`cross_join()`](https://dplyr.tidyverse.org/reference/cross_join.html)
  run on the GPU, with
  [`join_by()`](https://dplyr.tidyverse.org/reference/join_by.html)
  equality, inequality,
  [`between()`](https://dplyr.tidyverse.org/reference/between.html),
  [`within()`](https://rdrr.io/r/base/with.html), `overlaps()` and
  `closest()` conditions. `multiple`, `unmatched`, `relationship`,
  `na_matches`, `keep` and `suffix` follow dplyr, and keys of different
  types combine by vctrs’ rules, an all-`NA` key included
  ([\#70](https://github.com/bbtheo/cuplyr/issues/70)).

- [`union()`](https://generics.r-lib.org/reference/setops.html),
  [`union_all()`](https://dplyr.tidyverse.org/reference/setops.html),
  [`intersect()`](https://generics.r-lib.org/reference/setops.html),
  [`setdiff()`](https://generics.r-lib.org/reference/setops.html),
  [`symdiff()`](https://dplyr.tidyverse.org/reference/setops.html) and
  [`setequal()`](https://generics.r-lib.org/reference/setops.html) run
  on the GPU.
  [`bind_rows()`](https://bbtheo.github.io/cuplyr/reference/bind_rows.md)
  follows vctrs’ type rules and binds factors to the union of their
  levels. Binds and set operations return a lazy table when any input is
  lazy ([\#20](https://github.com/bbtheo/cuplyr/issues/20),
  [\#70](https://github.com/bbtheo/cuplyr/issues/70)).

#### Parquet

- New
  [`read_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md)
  and
  [`write_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md)
  read and write Parquet files on the GPU; only compressed bytes cross
  the PCIe bus.

- A lazy read reads only the columns the plan uses and skips row groups
  for simple filters on integer, `integer64`, `Date` and `POSIXct`
  columns. `options(cuplyr.parquet_pushdown = FALSE)` turns this off;
  use it for untrusted files, as malformed statistics can crash the
  session.

#### Types

- `integer64` comparisons, sorting, grouping, joins and binds run
  exactly on the GPU; arithmetic and aggregates follow bit64 on the CPU.

- `NaN` counts as missing in
  [`is.na()`](https://rdrr.io/r/base/NA.html), comparisons,
  [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html) and
  the `na.rm = TRUE` reducers, as in R.

- An infinite or out-of-range `Date` or `POSIXct` value warns on upload
  and becomes `NA`; it used to give `NA` or a wrong date silently.

- Columns keep their element names, attributes and one-column matrix
  shape by dplyr’s rules, and tables with rows but no columns work
  ([\#19](https://github.com/bbtheo/cuplyr/issues/19),
  [\#21](https://github.com/bbtheo/cuplyr/issues/21),
  [\#56](https://github.com/bbtheo/cuplyr/issues/56)).

- Strings go to the GPU as UTF-8, and columns with more than 2 GiB of
  characters work.

#### Rolling windows

- New
  [`roll_mean()`](https://bbtheo.github.io/cuplyr/reference/roll.md),
  [`roll_sum()`](https://bbtheo.github.io/cuplyr/reference/roll.md),
  [`roll_min()`](https://bbtheo.github.io/cuplyr/reference/roll.md),
  [`roll_max()`](https://bbtheo.github.io/cuplyr/reference/roll.md) and
  [`roll_sd()`](https://bbtheo.github.io/cuplyr/reference/roll.md) run
  on the GPU in
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) and
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html),
  grouped or not, in time that doesn’t depend on the window width.
  [`data.table::frollmean()`](https://rdrr.io/pkg/data.table/man/froll.html)
  and its siblings work as aliases. New
  [`roll_median()`](https://bbtheo.github.io/cuplyr/reference/roll.md)
  matches [`stats::median()`](https://rdrr.io/r/stats/median.html)
  exactly and runs on the CPU.

#### Options, errors and memory

- New
  [`cuplyr_options()`](https://bbtheo.github.io/cuplyr/reference/cuplyr-options.md)
  lists every option with its value and where it came from;
  [`?"cuplyr-options"`](https://bbtheo.github.io/cuplyr/reference/cuplyr-options.md)
  documents them. An invalid value warns once, with class
  `cuplyr_warning_invalid_option`, and the default is used.

- Errors and warnings have dplyr’s class, message and call for missing
  columns, calls dplyr rejects and the
  [`min()`](https://rdrr.io/r/base/Extremes.html) and
  [`max()`](https://rdrr.io/r/base/Extremes.html) warnings for empty
  groups. Errors in
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) carry
  dplyr’s class and its `In argument:` context
  ([\#13](https://github.com/bbtheo/cuplyr/issues/13),
  [\#20](https://github.com/bbtheo/cuplyr/issues/20),
  [\#24](https://github.com/bbtheo/cuplyr/issues/24),
  [\#28](https://github.com/bbtheo/cuplyr/issues/28),
  [\#30](https://github.com/bbtheo/cuplyr/issues/30),
  [\#69](https://github.com/bbtheo/cuplyr/issues/69)).

- cuplyr installs CUDA’s stream-ordered (`"async"`) memory resource when
  it loads. It reserves a quarter of the free GPU memory, at most 1 GiB,
  and keeps the memory of freed tables for reuse, so other processes see
  it as used until
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)
  returns it to the device and reports it in `released_bytes`. Each call
  frees its temporary GPU tables when it returns. Before loading, set
  `options(cuplyr.memory_resource = "pool")` for RMM’s pool,
  `cuplyr.pool_initial` to reserve less, or `cuplyr.release_threshold`
  to release memory automatically
  ([`vignette("memory")`](https://bbtheo.github.io/cuplyr/articles/memory.md)).

- [`gpu_memory_state()`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_state.md)
  reports the memory resource, `pool_bytes` and `pool_used_bytes`.
  `used_bytes` counts the memory the resource holds, so it no longer
  falls when a table is freed, and the `freed_bytes` of
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)
  counts memory freed inside the resource.

- New
  [`gpu_sync()`](https://bbtheo.github.io/cuplyr/reference/gpu_sync.md)
  waits for queued GPU work, for timing. A step that runs out of GPU
  memory is retried once after garbage collection, and the final error
  says what helps ([\#13](https://github.com/bbtheo/cuplyr/issues/13)).

- Loading cuplyr sets the environment variable
  `LIBCUDF_USE_DEBUG_STREAM_POOL` unless it is set, so that Parquet
  reads don’t slow later verbs
  ([`?read_parquet_gpu`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md)).

- New
  [`vignette("performance")`](https://bbtheo.github.io/cuplyr/articles/performance.md)
  and
  [`vignette("memory")`](https://bbtheo.github.io/cuplyr/articles/memory.md),
  and
  [`vignette("query-optimization")`](https://bbtheo.github.io/cuplyr/articles/query-optimization.md)
  matches the optimizer. Help-page examples run
  ([\#39](https://github.com/bbtheo/cuplyr/issues/39)).

### Performance

- Recording a
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) on a
  lazy table no longer slows down as the plan grows, and a column passed
  through a verb is shared instead of copied.

- Each [`filter()`](https://dplyr.tidyverse.org/reference/filter.html)
  or [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html)
  call runs as one fused GPU kernel where it can, and computes a
  repeated [`round()`](https://rdrr.io/r/base/Round.html), `%in%` or
  string call once ([\#17](https://github.com/bbtheo/cuplyr/issues/17)).

- A lazy `arrange(x) |> head(n)` on one numeric or date key, and
  [`slice_min()`](https://dplyr.tidyverse.org/reference/slice.html)/[`slice_max()`](https://dplyr.tidyverse.org/reference/slice.html)
  (grouped too), use a top-k selection instead of a full sort.

### Minor improvements and bug fixes

- [`right_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html)
  works (it failed on every call) and returns dplyr’s row order and
  keys.

- [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  accepts
  [`dplyr::n()`](https://dplyr.tidyverse.org/reference/context.html) and
  [`stats::sd()`](https://rdrr.io/r/stats/sd.html), names an unnamed
  expression after its text, and works lazily with
  [`sd()`](https://rdrr.io/r/stats/sd.html) and
  [`var()`](https://rdrr.io/r/stats/cor.html).

- Lazy plans with chained joins, or a
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) that
  overwrites a column, give the right result.

- The namespace loads with only its stated dependencies (it failed when
  utils was not attached, which `R CMD check` reports),
  [`rowwise()`](https://dplyr.tidyverse.org/reference/rowwise.html)’s
  method takes `data` like the generic, and the C++ code no longer uses
  the APIs libcudf 26.10 deprecates
  ([\#166](https://github.com/bbtheo/cuplyr/issues/166)).

- [`?tbl_gpu`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md)
  explains what a GPU table is and how to work with one: lazy by
  default,
  [`collect()`](https://dplyr.tidyverse.org/reference/compute.html),
  [`compute()`](https://dplyr.tidyverse.org/reference/compute.html),
  [`explain()`](https://dplyr.tidyverse.org/reference/explain.html),
  eager mode and the column types. The verbs’ help pages say what runs
  on the GPU, what runs in dplyr on the CPU and where the result differs
  from dplyr, without internal development notes
  ([\#159](https://github.com/bbtheo/cuplyr/issues/159)).

## cuplyr 0.1.1

### Bug fixes

- [`collect()`](https://dplyr.tidyverse.org/reference/compute.html) now
  correctly restores factor columns with their original levels.
  Previously, factor columns were returned as integer codes instead of
  factors ([\#3](https://github.com/bbtheo/cuplyr/issues/3)).

- `names<-()` now validates the replacement value before assignment. It
  errors if the new names have wrong length, contain `NA` values, empty
  strings, or are not character
  ([\#4](https://github.com/bbtheo/cuplyr/issues/4)).

### Build system

- Fixed CCCL (CUDA Core Compute Libraries) header detection for RAPIDS
  25.12+ in pixi/conda environments where headers are located in a
  `rapids/` subdirectory. The configure script now automatically detects
  `<cuda/stream_ref>` and related headers.

- Reordered include paths so CUDF/RMM headers take precedence over
  system CUDA headers, ensuring consistent CCCL versions.

### Documentation

- Added pkgdown documentation site with vignettes for getting started,
  complex analysis workflows, and query optimization.

## cuplyr 0.1.0

### Lazy evaluation

- [`tbl_gpu()`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md)
  gains a `lazy` argument to enable deferred execution. Operations build
  an AST (Abstract Syntax Tree) that is optimized and executed only when
  [`collect()`](https://dplyr.tidyverse.org/reference/compute.html) or
  [`compute()`](https://dplyr.tidyverse.org/reference/compute.html) is
  called. Set globally with `options(cuplyr.exec_mode = "lazy")` or
  `CUPLYR_EXEC_MODE=lazy` environment variable.

- Added an AST optimizer that applies multiple optimization passes
  before execution:

  - Projection pruning: push column selection close to data sources
  - Mutate fusion: combine consecutive mutate operations
  - Dead column pruning: remove unused intermediate columns
  - Filter pushdown: move filters earlier in the pipeline, including
    across joins
  - Filter reordering: execute cheaper filters first
  - Filter fusion: combine multiple filters into single GPU kernel

- [`compute()`](https://dplyr.tidyverse.org/reference/compute.html)
  executes pending lazy operations and keeps the result on GPU.

- [`collapse()`](https://dplyr.tidyverse.org/reference/compute.html)
  inserts an optimization barrier without executing.

- [`as_lazy()`](https://bbtheo.github.io/cuplyr/reference/as_lazy.md)
  and
  [`as_eager()`](https://bbtheo.github.io/cuplyr/reference/as_eager.md)
  switch execution modes mid-pipeline.

- [`is_lazy()`](https://bbtheo.github.io/cuplyr/reference/is_lazy.md)
  and
  [`has_pending_ops()`](https://bbtheo.github.io/cuplyr/reference/has_pending_ops.md)
  check the current execution state.

- [`show_query()`](https://dplyr.tidyverse.org/reference/explain.html)
  displays the pending operation tree for debugging.

### Join operations

- Added
  [`inner_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html),
  [`left_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html),
  [`right_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html),
  and
  [`full_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html)
  for combining GPU tables
  ([\#2](https://github.com/bbtheo/cuplyr/issues/2)). Joins support
  automatic key detection (natural join), named vectors in `by` for
  different key names, `suffix` for column name conflicts, `keep` for
  retaining join keys, and `copy` to auto-transfer data frames to GPU.

### Bind operations

- Added
  [`bind_rows()`](https://bbtheo.github.io/cuplyr/reference/bind_rows.md)
  for vertically combining GPU tables with automatic schema unification
  and type promotion.

- Added
  [`bind_cols()`](https://bbtheo.github.io/cuplyr/reference/bind_cols.md)
  for horizontally combining GPU tables with `.name_repair` for
  duplicate column handling.

- Both bind functions automatically materialize lazy tables before
  binding.

## cuplyr 0.0.1

Initial release of cuplyr, a GPU-accelerated dplyr backend using
NVIDIA’s libcudf library.

### Core functionality

- [`tbl_gpu()`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md)
  transfers R data frames to GPU memory, returning a `tbl_gpu` object
  that works with dplyr verbs.

- [`collect()`](https://dplyr.tidyverse.org/reference/compute.html)
  transfers GPU data back to R as a tibble.

- [`as_tbl_gpu()`](https://bbtheo.github.io/cuplyr/reference/as_tbl_gpu.md)
  coerces data frames to GPU tables.

- [`is_tbl_gpu()`](https://bbtheo.github.io/cuplyr/reference/is_tbl_gpu.md)
  tests if an object is a GPU table.

### dplyr verbs

- [`filter()`](https://dplyr.tidyverse.org/reference/filter.html)
  supports scalar comparisons (`x > 5`, `x == "a"`) and column-to-column
  comparisons (`x > y`). Supports boolean vectors as filter masks.

- [`select()`](https://dplyr.tidyverse.org/reference/select.html)
  supports column selection by name, position, and tidyselect helpers.

- [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html)
  supports arithmetic operations (`+`, `-`, `*`, `/`, `^`) with scalars
  and between columns. Supports left-associative chains (e.g.,
  `a + b + c`).

- [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html)
  sorts by one or more columns with
  [`desc()`](https://dplyr.tidyverse.org/reference/desc.html) support
  for descending order. Supports `.by_group = TRUE` for grouped tables.

- [`group_by()`](https://dplyr.tidyverse.org/reference/group_by.html)
  sets grouping metadata for subsequent aggregation.
  [`ungroup()`](https://dplyr.tidyverse.org/reference/group_by.html)
  removes grouping.

- [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  computes grouped aggregations with support for
  [`sum()`](https://rdrr.io/r/base/sum.html),
  [`mean()`](https://rdrr.io/r/base/mean.html),
  [`min()`](https://rdrr.io/r/base/Extremes.html),
  [`max()`](https://rdrr.io/r/base/Extremes.html),
  [`n()`](https://dplyr.tidyverse.org/reference/context.html),
  [`sd()`](https://rdrr.io/r/stats/sd.html), and
  [`var()`](https://rdrr.io/r/stats/cor.html). Supports expressions
  inside aggregation functions (e.g., `sum(x > 0)`).

### Type support

- Supported R types: numeric (FLOAT64), integer (INT32), character
  (STRING), logical (BOOL8), Date (TIMESTAMP_DAYS), and POSIXct
  (TIMESTAMP_MICROSECONDS).

- factor columns are converted to INT32 codes.

- integer64 columns are converted to FLOAT64 with a warning about
  precision loss for values exceeding 2^53.

### GPU memory utilities

- [`gpu_memory_usage()`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_usage.md)
  estimates GPU memory footprint of a `tbl_gpu` object.

- [`gpu_memory_state()`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_state.md)
  returns current GPU memory usage (total, free, used).

- [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)
  forces garbage collection to free GPU memory from unreferenced tables.

- [`gpu_object_info()`](https://bbtheo.github.io/cuplyr/reference/gpu_object_info.md)
  returns detailed information about a GPU table.

- [`verify_gpu_data()`](https://bbtheo.github.io/cuplyr/reference/verify_gpu_data.md)
  confirms data resides on GPU, not in R memory.

- [`gpu_size_comparison()`](https://bbtheo.github.io/cuplyr/reference/gpu_size_comparison.md)
  compares R object size vs GPU data size.

### GPU information

- [`has_gpu()`](https://bbtheo.github.io/cuplyr/reference/has_gpu.md)
  checks if a compatible GPU is available.

- [`gpu_details()`](https://bbtheo.github.io/cuplyr/reference/gpu_details.md)
  returns GPU device information (name, compute capability, memory).
