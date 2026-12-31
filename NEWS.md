# cuplyr (development version)

## Breaking changes

* `bind_rows()` and `bind_cols()` are no longer exported, so loading
  cuplyr after dplyr no longer masks dplyr's two functions, and
  `cuplyr::bind_rows()` / `cuplyr::bind_cols()` no longer exist. Write
  `dplyr::bind_rows()` / `dplyr::bind_cols()` (or attach dplyr): they bind a
  `tbl_gpu` on the GPU as before. `rbind()` and `cbind()` on a `tbl_gpu` still
  work. Binds of plain data frames are now dplyr's alone, so every
  `.name_repair` dplyr accepts works. ``?`tbl_gpu-rbind` `` holds what the two help
  pages said about binding a `tbl_gpu`. `?roll` now states that RcppRoll also
  exports `roll_mean()` and the like with different defaults, and says to write
  `cuplyr::roll_mean()` to be sure (#304).

* The C++ is no longer compiled when the package is installed. The package is
  pure R (`NeedsCompilation: no`, so it installs without a compiler, CUDA or
  libcudf), and the GPU code is a separate library, `cuplyr.so`, built from
  `inst/binding/` and loaded at the first GPU call (#180). Without it the package
  still loads and `has_gpu()` is `FALSE`, and a call that needs the GPU says
  that the binding is missing and what to do. For development, `CUPLYR_BINDING`
  names the library to load, and a library whose routines don't match the
  package's list of them is refused with the differing routines named. `pixi
  run install` still works (#178).

* cuplyr now requires dplyr 1.2.0 or later, the release that added
  `filter_out()` (#76).

* `install_cuplyr()` is defunct in 0.3.0: it stays exported with its arguments
  and stops at once with an error, whatever they are (`dry_run = TRUE`
  included), instead of installing packages, renaming CUDA stub libraries in
  a conda environment, writing the loader configuration under `/etc` or
  running `R CMD INSTALL`. Use `install.packages("cuplyr")` and then
  `cuplyr_install()`. The `method` and `configure_args` arguments are replaced
  by `cuplyr_install(source = TRUE, prefix = ...)`; `repo` and `ref` have no
  counterpart: install the version of the package you want and run
  `cuplyr_install()` (#184, #280).

* `detect_environment()` and `diagnose_loader()` are defunct in 0.3.0: they
  stay exported and stop with an error. `diagnose_loader()` is replaced by
  `cuplyr_backend_info()` (it did not see a source build, the downloaded
  runtime or `CUPLYR_BINDING`); `detect_environment()` has no replacement
  (#184, #280).

* `install.sh` no longer installs anything: it prints a notice on stderr that
  names `install.packages("cuplyr")` and `cuplyr_install()`, and exits with
  status 1, whatever its arguments and also when piped into `bash`. It is not
  part of the built package. `verify_installation()` no longer sets
  `LD_LIBRARY_PATH` on Colab and cloud GPUs, which had no effect after the
  process started, and `check_deps()` and `verify_installation()` point to
  `?cuplyr_install` (#184, #280).

* `infer_schema()` is deprecated. It reads a table's internal query plan and
  was not meant to be exported; it still works, with a deprecation warning,
  and will be removed in a later release. To see a table's columns and types
  use `names()` or `glimpse()` (#172).

* lubridate's `year()`, `month()`, `yday()` and `wday()` on a `tbl_gpu` now
  return doubles, as lubridate does, instead of integers (#74).

* `second()` from lubridate on a POSIXct column gives lubridate's value: a
  double that keeps the fractional seconds (`59.25`, not `59L`), also before
  1970; on a Date it is a double `0` (#197).

* `roll_min()` and `roll_max()` return the type of their input (integer,
  logical, double, `Date`, `POSIXct` with its time zone, or an exact
  `integer64`) on a plain vector, on the GPU and in a `mutate()` that runs on
  the CPU; the type used to depend on where the call ran. data.table's
  `frollmin()` and `frollmax()` return a double on the GPU, as data.table does,
  and with `na.rm = TRUE` give `Inf` or `-Inf` for a complete window of only
  missing values; without `na.rm` they read `NaN` as missing, where data.table
  keeps it (#171).

* `case_when()` with a bare `NA` or other one-value condition (`NA ~ x`,
  `TRUE ~ x`) now gives dplyr's result and its size-1 deprecation warning,
  and a condition that isn't logical gives dplyr's error. `if_else()`,
  `case_when()` and `coalesce()` values that can't be combined (a character
  with a number, ...) give vctrs' own error (same class, message and call),
  eager and lazy. Before, a bare `NA` condition, a non-logical condition and
  values that can't be combined gave cuplyr's own errors, and other one-value
  conditions ran without dplyr's warning. A `case_when()` whose conditions all
  have one value and whose `.default` is column-sized (a grouped
  `case_when(n() == 1 ~ "single", .default = a)`) gives dplyr's recycling
  error where it used to return a value (#140).

* `lag()`, `lead()`, `na_if()`, `replace_when()` and `replace_values()` raise
  dplyr's error, when the verb is called, for a constant `default`, `y` or
  replacement value that vctrs can't cast to the type of `x`: a lossy cast
  (`lag(i, default = 0.5)` on an integer, `na_if(l, 2)` on a logical) is no
  longer truncated, and an incompatible type (a string default for a number)
  gets the same treatment. A double column into an integer or logical `x`,
  and an integer column into a logical one, run on the CPU, where the cast
  depends on the data. Casts without loss
  (`lag(i, default = 2)`, `na_if(x, 2L)`, `lag(i, default = TRUE)`) stay on the
  GPU (#272).

* `bind_rows()` and the set operations (`union()`, `union_all()`, `intersect()`,
  `setdiff()`, `symdiff()`, `setequal()`) on a factor with no levels, such as
  `factor(NA)`, next to a factor with levels no longer fail with a CUDA
  illegal-address error that leaves the GPU unusable for the session; the
  factor's rows come back `NA`, as in dplyr. Remapping factor codes onto a new
  level set (including in `group_trim()`) is bounds-checked, so a code outside
  the levels gives `NA`. Two ordered factors with different levels, and a plain
  factor next to an ordered one, now raise dplyr's incompatible-type error
  instead of being combined (#269).

* `tbl_gpu()`, `as_tbl_gpu()`, `collect()` and `compute()` on a `tbl_gpu` stop
  with an error naming the call when given an argument they don't know
  (`tbl_gpu(df, lazzy = FALSE)`, `compute(x, nme = "a")`); `compute(name = )` is
  still accepted. For an unnamed argument to `tbl_gpu()` or `as_tbl_gpu()`
  (`tbl_gpu(df, FALSE)`) the error says that `lazy` has to be named (#286).

* tidyr verbs (`pivot_longer()`, `pivot_wider()`, `drop_na()`, `fill()`,
  `unite()`, `separate()`, `complete()`, `expand()`, `nest()`, `uncount()`,
  `gather()`, `spread()`, `unnest()` with `cols`, and the others that dispatch
  on the data) on a `tbl_gpu` now stop with a `cuplyr_error_unsupported_tidyr`
  error that says to `collect()` first. Where a dplyr verb does the same job
  on the GPU, the message names it. Before, they failed with "no applicable
  method", and `tidyr::replace_na()` returned the table unchanged. tidyr is a
  suggested package (#305).

* `duplicated()`, `anyDuplicated()`, `unlist()` and `str()` on a `tbl_gpu` now
  stop with a `cuplyr_error_unsupported_base` error and a hint, where they ran
  on the table's internal fields and answered wrongly. `summary()` collects the
  table once and returns the summary of the result (#284).

## Installation and requirements

* `cuplyr_install()` is the installer for the runtime that cuplyr will run on
  without conda or a compiler. It downloads the RAPIDS and CUDA libraries (the
  PyPI wheels pinned in the package's lockfiles) and a prebuilt binding,
  checks every file against its pinned size and sha256, relinks the libraries
  with patchelf and test-loads them in a separate R process before they count
  as installed. An interrupted or failed install leaves nothing behind that
  does, and two installs at once wait for each other. It installs into
  `CUPLYR_CACHE_DIR` (default `tools::R_user_dir("cuplyr", "cache")`), can
  fetch from a `https://` or `file://` mirror (`CUPLYR_BACKEND_MIRROR`), and
  downloads only when you call it, never when cuplyr is loaded, installed or
  checked. `cuplyr_backend_info()` shows what is pinned and installed,
  `cuplyr_runtime_audit()` re-checks the installed files against the
  inventory written at install time, and `cuplyr_cache_clean()` removes what
  no cuplyr installation uses. The release workflow builds the bindings and
  drafts their release (#181), but nothing is published yet, so until it is,
  `cuplyr_install()` stops at "no prebuilt cuplyr binding is published" and
  points to `cuplyr_install(source = TRUE)` (#179).

* `cuplyr_install(source = TRUE, prefix = )` builds the GPU binding on your
  machine from the sources that ship with cuplyr, against the RAPIDS headers
  and libraries of a conda or pixi environment (`prefix`, by default the
  active conda environment). It needs a compiler and `make` and downloads
  nothing, so it is the way to use cuplyr with an R version or Linux platform
  that has no prebuilt binding. The build is checked like a download (a test
  load in a separate R process and the routines against what cuplyr expects),
  kept in the cache, and loaded after a binding shipped in the package and
  before the managed runtime (`cuplyr_backend_info()$binding_source` is
  `"source"`; `source_build_path` and `source_build_prefix` say where it is
  and what it was built against). `cuplyr_cache_clean()` removes builds for
  sources no installed cuplyr has, also on a platform with no managed runtime.
  The conda package's test now checks that the package loads its own binding
  (#183).

* `cuplyr_backend_info()` and `has_gpu()`: cuplyr now loads its GPU backend
  on first use, not when the package loads. The first call that needs the GPU
  (`library(cuplyr)` is one) loads the first complete binding of
  `CUPLYR_BINDING`, the one shipped in the package, or the managed runtime
  that `cuplyr_install()` installed; loading the package itself loads no
  native code and creates nothing. Each way it can fail is an error that
  names the fix: the runtime is not installed (run `cuplyr_install()`, with
  the download size), no binding for this R version or platform, no NVIDIA
  driver or one too old for CUDA 13 (with the CUDA version it supports), a
  damaged file (`cuplyr_runtime_audit()`, then `cuplyr_install(reinstall =
  TRUE)`), a system library older than the binding needs, or another libcudf
  in the process. `has_gpu()` is `FALSE` without a message in each case, and a
  runtime installed during the session is found by the next call.
  `cuplyr_backend_info()` reports `binding_source` and `binding_error`, and
  `check_deps()`, `verify_installation()` and `diagnostics()` say which
  binding was chosen and why; on the managed runtime they give its libcudf
  version, and `check_deps()` asks for a CUDA toolkit only when a build from
  source needs one. Without a backend, `show_gpu()` and `gpu_details()`
  (`backend_error`) give the loader's reason (#180).

* New article `vignette("installation")`: the requirements, `install.packages()`
  followed by `cuplyr_install()`, the cache and mirror settings, managing the
  runtime, the conda and source-build alternatives, and what each loader error
  means. The README and the getting-started vignette now lead with the same
  route (#184).

* The installation docs start with the route that works for the development
  version, as commands (a RAPIDS environment, then `pak::pak("bbtheo/cuplyr")`
  and `cuplyr_install(source = TRUE, prefix = ...)`), and say how to tell
  whether a binding is published (`cuplyr_backend_info()$binding_available`).
  They state the libcudf and CUDA toolkit floors of a source build, the disk
  the runtime takes and how to remove it, that an R upgrade needs
  `cuplyr_install()` again, and that downloads follow R's proxy settings.
  `?verify_installation` describes the round trip it runs, and
  `?cuplyr_backend_info` and `?has_gpu` tell attaching cuplyr from loading its
  namespace. The site's "Get started" link has a target (#306).

* `cuplyr_install()` stops before it downloads anything on an R built without
  `--enable-R-shlib` (no `libR.so`, which the prebuilt binding links to), and
  names the source build as the way out. A binding that fails to load on
  `libR.so` is a `cuplyr_error_backend_platform` error that gives the same
  cause and the way out for where that binding came from. The
  refusal of a GPU below compute capability 7.5 says its floor once and names
  the downloaded runtime only when that is what is loaded (#310).

* `cuplyr_install()` warns before it downloads anything when no NVIDIA driver
  is found or the driver is older than the runtime needs (the install goes on),
  and stops before the download when the cache is on a `noexec` filesystem.
  Before R 4.5 it checks glibc and the published bindings before it asks to
  install digest. The driver is also found through `nvidia-smi` where the
  kernel module has no report (WSL2), on the `PATH` or in `/usr/lib/wsl/lib`.
  Loading refuses a GPU below compute capability 7.5, the supported minimum (a
  binding built from source against CUDA 12 is not refused on a Volta GPU, but
  it is untested there), and a binding built from other sources than the
  package's, and names a `noexec` cache as such instead of calling the runtime
  damaged; an interactive session is told when the downloaded or source-built
  runtime loads. A failed source build's log stays in the cache as
  `source-build-failed.log` (#309).

* `check_deps(verbose = TRUE)` prints under each check the environment variables
  it read (`CUDA_HOME`, `CUDF_HOME`, `CONDA_PREFIX`, `CUPLYR_BINDING`, or "not
  set"), the files and directories it tested in order and whether each exists,
  the `nvidia-smi` and `nvcc` commands it ran, the loaded libcudf and the R
  package versions, and why a check that was not evaluated searched nothing; the
  default output, the JSON and the returned list are unchanged (#374).

* `cuplyr_install(source = TRUE)` reads the libcudf version in `prefix` and
  stops before building when it is older than the build accepts (26.02),
  naming the version found and the floor (#306).

* Loading the downloaded GPU binding in an R process that already holds another
  `libcudart.so.13` (loaded by reticulate and a CUDA Python library, a conda
  runtime or `LD_PRELOAD`) now stops with the error
  `cuplyr_error_backend_cudart_conflict`, which names the file and says what
  to do (#358).

* `cuplyr_install(source = TRUE)` builds against RAPIDS 26.02, the documented
  minimum, again: the C++ binding no longer calls a libcudf function that 26.02
  lacks (the test hook `gpu_regex_fast_path()` answers `NA` for the kind and the
  literal there). The pre-merge gate now compiles the sources against 26.02
  beside the deprecation check (`tools/check-deprecations --env rapids2602
  --compile-only`), so a later break of the minimum release fails before a
  merge (#373).

* `cuplyr_install(source = TRUE)` refuses, before building, a libcudf installed
  with pip (its libnvcomp, libnvrtc and libnvJitLink are in other wheels, so the
  binding could not load) and says to use `cuplyr_install()` or a conda
  environment, and a prefix whose path has characters the build cannot write
  into its makefile (a space, `$`, `#` ...). `configure` stops with an error
  naming the path and where it came from instead of writing a broken
  `src/Makevars`. `check_deps(source = TRUE)` judges the toolkit `configure`
  would pick with a `CUDA_HOME` and no `CONDA_PREFIX`, and the libcudf of
  `CONDA_PREFIX` as the build would, not a loaded one or `CUDF_HOME` (#334).

* `cuplyr_install()` stops when the binding zip it downloaded has no
  `THIRD-PARTY-LICENSES.txt`, or one that is empty or a symlink, and keeps the
  file in the cache beside the binding (`cuplyr_runtime_audit()` checks it).
  Each binding zip now carries it: cuplyr's licence, `inst/COPYRIGHTS` and the
  licence texts of what `cuplyr.so` is compiled against (#313).

* `cuplyr_install()` also downloads the CUDA runtime, `libcudart.so.13` from
  the `nvidia-cuda-runtime` wheel (about 2 MB), keeps the wheel's licence in
  `licenses/`, and the downloaded `cuplyr.so` links it dynamically, so
  `cuplyr.so` no longer contains the CUDA runtime (it linked
  `libcudart_static.a` before). The download is still about 435 MB (#313).

* `?cuplyr_install` and the README now say that the download includes
  RAPIDS and NVIDIA software under their own licences, and where the licence
  files are (#313).

* The package has a `Copyright:` field in `DESCRIPTION` and a new
  `inst/COPYRIGHTS`, which says the package holds no compiled code and no
  runtime library and names the components of the binding with their versions
  and licences. The "RAPIDS Team" copyright-holder entry is gone, since no
  libcudf code is part of the package (#313).

* `check_deps()` reports only what applies: a machine with no GPU runtime now
  fails one check, the GPU binding, whose fix is `cuplyr_install()`, instead of
  also failing the CUDA toolkit, libcudf and GPU access. The toolkit and libcudf
  search are for a source build, so they are not evaluated when a binding is
  loaded or none is and no source build is in use; `check_deps(source = TRUE)`
  asks for them. The "driver installed but unusable" message names a stub
  `libcuda.so.1` on `LD_LIBRARY_PATH`, a `CUPLYR_BINDING` file that does not load
  or match says how to fix it, and `cuplyr_install(source = TRUE)` checks
  before building that the CUDA compiler and headers `configure` will pick
  (`CUDA_HOME`'s when it is set to a directory, the prefix's when `CUDA_HOME`
  is not set, else a system toolkit's)
  exist, and names the conda packages `cuda-nvcc` and `cuda-cudart-dev` when
  they don't, or says to unset a `CUDA_HOME` that hides the prefix's toolkit.
  `check_deps(source = TRUE)` judges the toolkit of the active conda
  environment the way the build would, and with the managed runtime loaded it
  still checks the toolkit and looks for a libcudf with headers (#252).

* A source build (`cuplyr_install(source = TRUE, prefix = )`) no longer writes
  into the RAPIDS prefix it builds against: the binding's `configure` used to
  link `librmm.so`, `libkvikio.so` and `librapids_logger.so` into the prefix's
  library directory so that libcudf's `$ORIGIN` runtime path found them in a
  pip-style layout; the binding now links those libraries itself and finds them
  through its own runtime path. Every error `configure` prints now goes to
  stderr (#280).

## New features

### Verbs

* `collect(x, n = )` brings back only the first `n` rows of the result, cut on
  the GPU before the copy: it collects `head(x, n)`, as dbplyr does. On a lazy
  table the limit is part of the plan, so `arrange(x, k) |> collect(n = 10)` is
  a top-k; a scan of a file is still read in full before the cut. The rows
  kept are regrouped and keep their element names, and a rowwise table stays
  rowwise. `n` must be one number of at least 0, and is truncated to a whole
  number; it is checked before anything runs (#286).

* `print()` and `format()` of a `tbl_gpu` take `n =` for the number of rows
  shown per column (default 10; an unusable `n`, such as a negative one, gives
  the default, as for a tibble). They also accept tibble's `max_extra_cols` and
  `max_footer_lines` and ignore them. `?print.tbl_gpu` documents the arguments
  (#286).

* `as_tbl_gpu()` turns a matrix, a list of columns or anything else
  `tibble::as_tibble()` accepts into a GPU table, as its help page says;
  `tbl_gpu()` of such an object is an error that says to use `as_tbl_gpu()`
  (#286).

### Lazy plans

* `filter()` in a lazy plan now runs before `arrange()` and `rename()`, and
  before a grouped `summarise()` or a grouped window `mutate()` when it reads
  only their grouping columns, so those steps work on fewer rows and the filter
  can reach the parquet reader (`explain()` shows the new order). A filter stays
  after the step wherever moving it could change the result, its warnings or
  its errors: on a `double` key, after an ungrouped step, and after a step with
  `min()`, `max()`, `quantile()` or an integer `cumsum()` (#15).

* `inner_join()`, `left_join()` and `right_join()` of lazy tables now move the
  conditions of a `filter()` after them into the join's inputs with the default
  `relationship`, a stated `relationship` and `unmatched = "error"`, where
  before only `relationship = "many-to-many"` did, so `explain()` shows them at
  the inputs and a parquet input skips the rows dropped by the conditions its
  reader can apply. dplyr's many-to-many warning and its `relationship` and
  `unmatched` errors are unchanged (same text, row numbers and class): they
  are checked on the join keys of the unfiltered inputs, as dplyr does, and
  `explain()` marks the join with a `check:` line. A join with a stated
  `relationship` or `unmatched = "error"` stays in the lazy plan and raises its
  error at `collect()` or `compute()`.
  Conditions stay above the join when the input they would move into is not a
  plain table or parquet read with `select()`, `rename()`, `filter()` and
  `mutate()` steps (an `arrange()`, `summarise()`, `distinct()`, `slice()`, a
  window step or another join). Nothing moves below a `by = character()` join
  with a stated check, which still raises at the verb (#112).

* `inner_join()` and the other joins of a lazy table with itself (or of a
  table joined again further up the plan) run the shared steps once at
  `collect()` or `compute()`, as dplyr evaluates a table once, so a warning of
  such a step, like an integer overflow in `mutate()`, comes once. A lazy
  `read_parquet_gpu()` table joined with itself is read once; if every use
  filters it with a condition the reader can apply and none reads a DECIMAL or
  nanosecond timestamp column, each use reads the file with its own filter
  instead. Pipelines written separately stay two evaluations, as in dplyr.
  Steps that cuplyr runs when a verb is called, before `collect()`, can still
  run twice: for example the input of a step that runs on the CPU, of
  `nest_join()` when `y` is built from `x`, or of `semi_join()` on a grouped
  table with `.drop = FALSE`, and a table given twice to a set operation,
  `rows_*()`, `bind_rows()` or `bind_cols()`. Results are unchanged (#110).

### Expressions

* `mean(x, na.rm = TRUE)` of a logical, integer or double in `mutate()` and
  `filter()`, `min()`/`max(x, na.rm = TRUE)` of a double in `mutate()`
  (`filter()` leaves that one to dplyr), `row_number(x)` and `ntile(x, n)`
  inside `order_by()`/`with_order()`, integer64 `%in%`, `first()`/`last()`/
  `nth()`, `n_distinct()`, `percent_rank()`, `cume_dist()` and
  `lag()`/`lead()` with an integer64 or integer `default` (a double `default`
  stays on the CPU), and a type-based `across(where(...))` after `n()`,
  `row_number()`, `ntile()`, `year()` or `roll_*()` in the same `mutate()` now
  run on the GPU instead of the CPU. `min()`/`max(x, na.rm = TRUE)` of an
  all-`NA` group gives `Inf`/`-Inf` with dplyr's warning, as in dplyr (#74).

### Parquet

* `write_parquet_gpu()` writes the table in slices of whole row groups instead
  of encoding it all at once, so the GPU memory a write needs beyond the table
  is a multiple of one slice (a few hundred megabytes of table data) rather
  than of the whole table: about twice the slice with snappy, four to five
  times with zstd at the default slice size. One row group is the smallest
  slice, so only a table with more rows than one row group (1e6 by default)
  saves memory; factor columns are still decoded to strings for the whole
  table first. A wide table that ran the card out of memory when written with
  zstd now writes. The row groups, row counts, statistics, schema and footer
  metadata are those of a single write; the page boundaries of a string column
  can differ (#34).

### CSV

* `read_csv_gpu()` is new: it reads a CSV file on the GPU, eagerly or as a
  lazy scan that a later `select()` or `summarise()` prunes to the columns it uses
  (`explain()` shows `csv scan:`). For most well-formed files it gives the
  columns and values of `readr::read_csv()`: the column types are guessed from the rows
  readr samples, `col_types =` declares types by R type name, and `col_names`,
  `skip`, `n_max`, `delim`, `quote`, `na` and `decimal_mark` work as in readr,
  with doubles that have readr's bits (doubles, integers and date-times are
  converted on fast paths that give readr's values, and an eager read with
  guessed types parses the file once). A value that is not of its column's type
  is `NA` with a `cuplyr_warning_csv_parse` warning. A lazy table has no reader
  filter, one file is read per call, and a column readr guesses as `number` or
  `time` is `character`. How a file that is not well-formed reads, the few
  well-formed values that read differently (such as `"Yes" `, a quoted word
  followed by a space, which reads as `Yes`), and the other differences
  from readr are in `?read_csv_gpu` (#226, #401).

### Options, errors and memory

* `cuplyr_options()` lists a new internal switch, `cuplyr.sorted_min_rows`
  (`CUPLYR_SORTED_MIN_ROWS`), the row threshold of every sorted fast path, read
  once when the GPU binding loads. The test suite now runs its dplyr parity
  tests a second time with it at 0, so the fast paths of `arrange()`,
  `summarise()`, `distinct()`, `n_distinct()` and window functions are checked
  against dplyr on small tables too (#317).

* `has_gpu()` follows a new testing switch: with the environment variable
  `CUPLYR_DISABLE_GPU` set to `"true"` or `"1"`, `has_gpu()` and `gpu_details()`
  report no GPU, and loading cuplyr does not query the device or set up GPU
  memory (#138).

* Reading `cuplyr.memory_pool` or `cuplyr.memory_resource` never fails: a value
  that can't be read (a function, a symbol, a call) is reported as an invalid
  option and the default is used, instead of loading cuplyr without a memory
  resource (#76).

* `has_gpu()` is `FALSE` when a device is found but its memory can't be
  queried (exclusive mode, a busy or full device), and `gpu_details()` and
  `show_gpu()` report the CUDA error instead of a GPU with 0 bytes. The start-up
  message and the out-of-memory error name the failed query too, and the
  out-of-memory error no longer advises freeing tables when the device itself
  can't be queried (#76).

* A verb, `compute()`, `collect()` or `read_parquet_gpu()` that hits a CUDA
  error leaving the GPU unusable for the rest of the R session (an illegal
  memory access, a kernel launch failure) now raises `cuplyr_error_gpu_fatal`
  at once, with a message that names the CUDA error and says to restart R.
  Before, that error and every later GPU step were reported as running out of
  memory: cuplyr ran `gc()` and `gpu_gc()`, retried, and advised freeing
  tables, and `read_parquet_gpu()` called the file invalid (#245).

* A `tbl_gpu` restored by `readRDS()`, `load()` or `unserialize()` has lost its
  GPU data, and every use of it (a verb, `collect()`, `dim()`, `nrow()`, a
  join, `bind_rows()`, a set operation, `compute()` of a lazy plan; eager or
  lazy) now raises one error of class `cuplyr_error_table_invalid` that says so
  and to `collect()` before saving, instead of "GPU table pointer is NULL" in
  different classes. `print()` and `glimpse()` show that message in place of the
  rows. `gpu_object_info()` reports `pointer_valid = FALSE` and `valid = FALSE`
  for such a table, and `valid = FALSE` for a lazy plan that reads one.
  `?tbl_gpu` documents saving and corrects which verbs keep a
  `vctrs::unspecified()` column (#285).

* The errors for tidyr verbs and for base functions with no `tbl_gpu` method
  (`cuplyr_error_unsupported_tidyr`, `cuplyr_error_unsupported_base`) both
  inherit from `cuplyr_error_unsupported_generic`, so one class catches them
  all (#305, #284).

* `sqrt()`, `log()` (and `log2()`, `log10()`), `exp()`, `abs()`, `floor()`,
  `ceiling()`, `sin()`, `cos()`, `tan()` and the arithmetic operators `+ - * /
  ^ %% %/%` (and unary `-`) of a character value (a column, a character
  literal such as `mpg + "a"`, or any expression that gives text) now raise
  dplyr's own error at the verb, eager and lazy, in `mutate()`, `transmute()`,
  `filter()`, `summarise()` and the computed keys of `group_by()`, `count()`
  and `distinct()`. Before, they gave a libcudf error or cuplyr's own "does
  not support arithmetic on STRING columns" message (#115, #194).

## Performance

* `collect()` and `pull()` of a large table are faster on Linux systems whose
  `defrag` setting for large memory pages is `defer`: collecting 1e7 rows of
  four numeric columns takes 41 ms instead of 75 ms (medians, RTX 5070), with
  the same values and the same memory use. About half of the time went to
  getting memory for the result in pieces of 4 KB, and cuplyr now asks Linux
  for pieces of 2 MB. It also asks where the setting is `never`, which we did
  not measure. With any other setting nothing changes, and that includes
  `madvise`, the usual one, because asking could then make the system stop to
  clear space. Nothing changes either where Linux already gives every program
  such pages (its `enabled` setting is `always`). Both settings are files in
  `/sys/kernel/mm/transparent_hugepage/`, and the word in square brackets is the
  one in use. Factors and date-times in a time zone other than UTC gain less,
  because R copies them once more. Text columns gain nothing (#417).

* `tbl_gpu()` and `collect()` move data between R and the GPU about twice as
  fast: a 1e7-row data frame with integer, double, logical, Date, POSIXct,
  factor and character columns uploads in about a third of the time and
  collects in under half, with every value unchanged. Copies go through a
  small, bounded pool of pinned host buffers with asynchronous copies, so
  converting one chunk overlaps the transfer of the previous one. After its
  first large transfer the R process keeps up to 16 MiB of page-locked host
  memory (4 MiB buffers, up to four) for the next one; a system that can't
  provide page-locked memory still transfers, through ordinary memory and more
  slowly (#8).

* `collect()` of a text column whose values repeat makes each distinct string
  once instead of one per row, so it returns sooner: 1e6 rows of 50,000
  distinct strings take a quarter of the time they did. From 50,000 rows on,
  when at most about 70% of the values (not counting `NA`) differ, the GPU
  encodes the column and R looks up only the distinct strings; the vector is
  the same, `NA`, `""` and encodings included, and `pull()`, `group_split()`
  and group keys gain the same way. Columns that hardly repeat, and factor
  levels, keep the old route. `vignette("performance")` explains when R's own
  garbage collector takes much of the time, and what postponing it with
  `R_VSIZE` costs in memory (#410).

* `arrange()`, grouped `summarise()` and `count()`, window functions in
  `mutate()` and `filter()`, `distinct()` and `n_distinct()` in an ungrouped
  `summarise()` skip work when the rows are already in the order they need, for
  example right after `arrange()` or on data that arrives sorted. At 1e7 rows
  with integer keys: `arrange()` 6x, `n_distinct()` 13x, `distinct()` 2x, window
  functions 1.9x and grouped `summarise()` 1.6x faster, and `arrange()` on a
  sorted string key about 100x. The check runs on the GPU each time, so nothing
  depends on a stored "sorted" flag, and only for tables above a size set per
  operation (10,000 to 4 million rows); on unsorted data it adds about 0.05 ms.
  Joins and `distinct()` on string keys keep their current route, which measured
  faster (#16).

* `filter()`, `mutate()`, `summarise()`, `count()` and other verbs spend less
  time in R on each call. On a 1,000-row table, `filter()` takes about 11% less
  time, `mutate()` 19% and a grouped `summarise()` 8%; a lazy chain of
  `filter()`, `mutate()`, `group_by()`, `summarise()`, `arrange()` and
  `collect()` takes 16% less, part of it from the faster `collect()` (#8).
  `+`, `-`, `*`, `/` and comparisons of integer and double columns and numbers
  are parsed in one pass, `summarise()` takes a shorter path for `n()` and
  summaries like `mean(x)`, and each verb finds more cheaply the call whose
  return frees its temporary GPU memory. Results, warnings and errors are
  unchanged (#126).

* `read_parquet_gpu()` opens and reads files faster: opening a file reads its
  footer once and no longer runs libcudf's reader, a read hands libcudf a single
  parse of the footers (it was parsed twice at open and again by every read), a
  file with text columns and a page index but no statistics is no longer copied
  whole into host memory to find the index, and the check for R's integer `NA`
  stored as a value uses the footer's statistics instead of a reduction per
  integer column. On an RTX 5070 a file of 300 integer columns reads in about
  3 ms instead of 16 and 50 small files in about 7 ms instead of 16. Values,
  types and warnings are unchanged, and so are the classes and headlines of the
  errors. A file with a page index whose pages don't fit their column chunk (its
  footer is intact) now fails at the read with `cuplyr_error_parquet_invalid`,
  naming the file, and not when a lazy table is made; before, it broke the GPU
  for the rest of the session. Only the columns that are read are held to this.
  A file that holds `INT_MIN` as a value while its statistics wrongly give a
  larger minimum keeps that number instead of reading it as `NA`. A valid file
  with a page index and a row group without rows no longer ends the R session,
  and text sizes in a page index that don't add up to the footer's total are
  ignored; before, they broke the GPU or gave a wrong string (#411, #301).

* `read_parquet_gpu()` reads files with large pages faster, as DuckDB and arrow
  write them: up to four CPU threads decompress the snappy, gzip and zstd column
  chunks that a GPU is slow at. On an RTX 5070 a DuckDB file of seven columns
  and 1e6 rows reads in about 11 ms instead of 16, and the same file with gzip
  in 28 instead of 79. Most files whose pages suit the GPU take the time they
  took; files of about 1,000 rows take up to 0.1 ms longer. Only the row groups
  that a `filter()` needs count: 1 of the 33 of a DuckDB file of 4e6 rows takes
  10 ms instead of 42. The new option `cuplyr.parquet_host_threads` sets the
  number of threads (0 to 16; 0 leaves the work to the GPU). The text sizes per
  page that a page index can hold are no longer used with libcudf 26.10: sizes
  moved from one page to another gave wrong strings (#411).

* `read_parquet_gpu()` reads long or mostly different text up to 6 times faster from
  files with one large page of it, or with the large dictionary that arrow starts
  and gives up. A GPU goes through the strings of a page one after the other, so
  the same CPU threads rewrite such a column into smaller pages without a
  dictionary on its way to the GPU. On an RTX 5070 1e6 different names of a DuckDB
  file read in about 7 ms instead of 25, and from a file laid out as arrow's in 7
  instead of 17 (#411).

* `read_parquet_gpu()` reads factors from files written by
  `write_parquet_gpu()` with less GPU memory and in the same or less time: it
  looks up the levels of the distinct values, which the file stores once, and
  no longer makes a string for every row. On an RTX 5070 a factor of 500 levels
  and 1e6 rows needs 8 MB of GPU memory while it is read instead of 37 and
  takes 1.8 ms instead of 2.4, and ten factors need 59 MB instead of 156 and
  take 5.3 ms instead of 7.3. This needs libcudf 26.10, 1,000,000 rows or more,
  and factors as the only text that is read (choose them with `columns =` or
  `select()`). Other reads work as before: with a character column, with a
  `filter()` that the reader applies, with a factor that is all `NA` in some
  row group or has so many or such long levels that the file doesn't store them
  once, and where the CPU threads rewrite the text (see above), as for one
  factor of 100,000 levels in 1e6 rows. Values, levels and errors are unchanged
  (#411).

* A `filter()` on a lazy `read_parquet_gpu()` table no longer repeats on the
  GPU the conditions it gave to the parquet reader: `filter(x > 1000L, y ==
  3.5)` checks `x > 1000L` only while reading, and `explain()` shows each
  condition once (#109).

* `arrange()` and the window functions (`row_number()`, `lag()`, `min_rank()`,
  ...) are much faster on tables of 10,000 rows or more when they sort by a text
  column first and its values repeat a lot: 1e6 rows with 50,000 distinct values
  sort in about a fifth of the time. The row order is unchanged. Other text, and
  text columns after the first, sort as before, apart from a check that usually
  takes a fraction of a millisecond. Long text gets slower when its values are
  all different (from 1,000 bytes, by just under 1 ms per 100 MB). A column took
  up to 1.9 times as long when equally common values fill most of its rows and
  thousands of longer ones that share a long start, such as links with a session
  id, occur once (#409).

## Minor improvements and bug fixes

* `read_parquet_gpu()` gives the right values for a file whose gzip pages hold
  several gzip members, or whose zstd pages hold several frames. libcudf
  decompresses only the first of them, so the rest of such a page was arbitrary,
  without an error. These column chunks are now decompressed on the CPU. A page
  whose members don't give the size in its header, or have a wrong checksum, is
  a `cuplyr_error_parquet_invalid` that names the file. Looking for such pages
  costs a little: one column of 200 small zstd files reads in 9 ms instead of 8
  (#424).

* `collect()`, `pull()` and `print()` of a `tbl_gpu` that fail while R makes
  the result (a string with an embedded NUL byte, R out of memory) or that you
  interrupt (Ctrl-C) now give the GPU memory of the table back. Before, the
  failed call kept the table on the GPU until the R session ended, and the
  columns already made stayed in R's memory too, so each failed call cost the
  table's size again. The error message is the same as before (#419).

* `grepl()`, `sub()` and `gsub()` on a `tbl_gpu` run a pattern that compiles to
  a GPU program of about 2,048 bytes on the CPU, with the usual notice. A plain
  pattern such as `^a{118}$` is one of them, and so is a shorter one with many
  bracket expressions such as `[a-c]`. libcudf's regex kernel writes past its
  shared memory for a program of exactly that size, which can make the GPU
  unusable (#330).

* `head()` and `tail()` of a grouped `tbl_gpu` keep a `vctrs::unspecified()`
  column unspecified instead of making it logical. `head()` and `tail()`, and
  an ungrouped `slice_head()` or `slice_tail()`, that keep every row no longer
  copy the table on the GPU (#286).

* `summarise(.groups = )` on a grouped or rowwise `tbl_gpu` rejects a value
  that is not one of the allowed strings, with dplyr's message, at the verb in
  eager and lazy mode alike (#286).

* `bind_rows()`, `union()`, `union_all()`, `intersect()`, `setdiff()`,
  `symdiff()` and `setequal()` on `tbl_gpu` tables accept a logical column that
  is all `NA` (or `vctrs::unspecified()`) next to a character, factor, `Date` or
  `POSIXct` column, in either order, and give it that type, as dplyr does. A
  logical column with a `TRUE` or `FALSE` still raises dplyr's error, and with
  `.id` the `bind_rows()` error names the inputs by their names (#274, #363).

* A join on a `tbl_gpu` with a named `unmatched` value, such as
  `unmatched = c(x = "error")`, raises dplyr's error for unmatched rows. The
  value was ignored (#385).

* `dplyr::bind_rows()` and `dplyr::bind_cols()` on a `tbl_gpu` accept an input
  named `call`, as in `dplyr::bind_rows(first = x, call = y, .id = "source")`,
  instead of stopping with "formal argument "call" matched by multiple actual
  arguments" (#385).

* `mutate()` and `transmute()` on a `tbl_gpu` that fall back to the CPU, and
  `add_tally()` whose `wt` calls `min()` or `max()`, no longer hang when called
  in a magrittr `%>%` pipe, inside another verb's argument or through
  `rlang::eval_tidy()` (#375).

* `case_when()`, `case_match()`, `recode_values()`, `replace_values()` and
  `replace_when()` no longer stop with an internal error on a trailing comma
  or an empty `.default = ` (`default = ` in `recode_values()`): both give
  dplyr's result on the GPU. Their other empty options (`.ptype = `,
  `from = `), and a trailing comma or an empty `na_rm = ` in `when_any()` and
  `when_all()`, now stay on the GPU too instead of falling back to the CPU. An
  empty argument that dplyr rejects (`case_when(x > 1 ~ 2, , x < 2 ~ 3)`)
  gives dplyr's error instead of an internal one (#372).

* `union()` and `union_all()` on a table grouped with `.drop = FALSE` keep that
  setting (`union_all()` of tables whose factor levels differ lost it, `union()`
  always), so a following `summarise()` or `count()` has a row for each empty
  group, as in dplyr (#68).

* `mutate(.keep = "used")` and `.keep = "unused"` count a column read only as
  an order key (`order_by()`, `with_order()`, `order_by =` of `lag()`, `lead()`,
  `first()`, `last()` and `nth()`) as used, as dplyr does (#68).

* `group_trim()` takes any `.drop` that `if (.drop)` accepts, as dplyr does
  (`1` is `TRUE`, `0` is `FALSE`), and fails with R's own error from `if` for
  `NA`, `NULL` and a vector of length 2, instead of its own `is_bool()` error
  (#68).

* `bind_rows()`, `union()`, `union_all()`, `intersect()`, `setdiff()`,
  `symdiff()`, `setequal()` and the joins on a `tbl_gpu` label factor and
  date-time columns in their incompatible-type errors as dplyr does, the set
  operations list every incompatible column in one error and report the verb
  as the call, and `bind_rows()`'s message is no longer wrapped (#332).

* `log10()`, `log2()`, `log(x, 10)` and `log(x, 2)` on a `tbl_gpu` can differ
  from base R by a few units in the last place, because they are computed as
  `log(x) / log(base)` for speed, so `log10(1000) == 3` can be `FALSE`.
  `?mutate.tbl_gpu` shows what to write instead (#271).

* `print()`, `format()` and `glimpse()` of a `tbl_gpu` show the rows the way
  pillar shows a tibble's: the `$ name <type> values` lines are pillar's
  `glimpse()` lines for the first rows (doubles as `1.5, 2.0`, quoted strings,
  ticked names, pillar's ellipsis, its colours), and `glimpse()` follows
  `pillar.width` and `tibble.width`, gives pillar's error for a `width` that is
  not finite, and counts the groups as the header does (so `.drop = FALSE`
  groups and keys kept by `slice(.preserve = TRUE)` count). `format()` returns
  the lines `print()` writes, with the `A tbl_gpu` header, and reads no more
  rows than the preview shows. The footer of a lazy table wraps at the width
  like pillar's footers, and every line of the lazy-only views is styled and
  wrapped. `Rows:`, `Columns:` and the group count use pillar's thousands mark
  (`100,000`, or `.` when `OutDec` is `","`), a column with an `NA` or empty
  name shows as `collect()` names it, and `print(x, width = Inf)` caps the
  body at the console width, as tibble does. `n_groups()` and the group count
  in the `print()` header count the keys with a hash set instead of sorting
  them, which is faster with many string keys (about 1 ms instead of 14 ms for
  1e6 rows holding 2e5 distinct strings), and counting the groups of a
  `.drop = FALSE` table grouped by a factor no longer downloads every row's
  index. `filter()`, `filter_out()` and `slice()` with `.preserve = TRUE` on a
  table grouped with `.drop = NA` keep the groups of unused factor levels, as
  dplyr does, so `group_keys()`, `n_groups()`, `summarise()` and `count()`
  include them (#77).

* `recode_values()`, `case_match()` and `replace_values()` give dplyr's result
  for a formula built outside the call (spliced with `!!!` or `!!`, or made
  with `rlang::new_formula()`): its sides are read in the formula's own
  environment, so a helper's variables are found and a variable of the same
  name where `mutate()` is called is no longer used. Such a formula stays on
  the GPU when each side is a constant or a variable of its environment holding
  a vector. Any other (a call such as `toupper("a")` or `c("a", "b")`, a
  variable its environment does not have, or one that holds `.x`, a lambda's
  argument or `cur_column()` inside `across()`, `if_any()` or `if_all()`), and
  any such formula in `case_when()` or `replace_when()`, runs in dplyr with the
  usual fallback notice (#270).

* `inner_join()`, `left_join()`, `right_join()` and `full_join()`: a
  `relationship` error and the many-to-many warning name the same `x` or `y`
  row as dplyr. For a `join_by()` with more than one condition from its first
  inequality or `closest()` on (`between()`, `within()`, `overlaps()`, two
  inequalities, an inequality before an equality), the GPU finds the error and
  dplyr, run on the key columns of both inputs, names the row (#263).

* `summarise()` and `mutate()`: `sum()` and `mean()` of doubles give base R's
  value for a group whose parallel GPU sum overflows to `Inf` or `NaN`: `1e308`
  2000 times then `-1e308` 2000 times sums to `0` (it gave `7.66e294`), and a
  group holding `Inf`, `-Inf` or `NaN` gets base R's `Inf`, `-Inf` or `NaN`
  (#263).

* `sub()` and `gsub()` with `\\1` to `\\9` in the replacement now return R's
  strings: the call runs on the CPU with the usual fallback notice (the GPU
  inserted the text `\1`). `\\\\` and the other escapes in the replacement follow
  R on the GPU too (#265).

* `grepl()`, `sub()` and `gsub()` give R's rows and strings for regular
  expressions, or run on the CPU with the fallback notice (#266):
  * On the GPU, the POSIX classes `[[:digit:]]`, `[[:xdigit:]]`, `[[:space:]]`,
    `[[:blank:]]` and `[[:cntrl:]]` now match (they never did), `.` matches a
    newline, `$` matches only at the end of the string, `\\d` is `0-9` only,
    `\\s` is R's whitespace set (not U+00A0), and a backslash inside `[...]` is
    a literal.
  * On the CPU: the other POSIX classes (`[[:alpha:]]`, `[[:punct:]]`, ...),
    `\\<` and `\\>`, back-references in the pattern, an interval with no lower
    bound (`a{,2}`: R reads `{,1}` as exactly one and `{,m}` as `{0,m+1}`), a
    counted repetition of `\\S`, `\\D`, `\\W` or a negated class holding a POSIX
    class (`\\S{2}`: R's answer for a row depends on whether other text in the
    column is non-ASCII), and in `sub()`/`gsub()` patterns with `|` (R takes the
    longest alternative, the GPU the first), groups, lazy quantifiers or an
    empty match (an empty pattern included), and `\\b` or `\\B` in `gsub()`.
  * A pattern R rejects raises R's error when the verb is called, on a lazy
    table too (the GPU raised libcudf's text at `collect()`), and so does an
    empty `fixed = TRUE` pattern in `sub()`/`gsub()`.
  * Patterns libcudf cannot compile, whose compiled program would be very
    large, whose groups nest more than 50 deep, or whose optional parts chain
    into so many empty paths that libcudf's compiler hangs (`(a?|b?)` repeated
    40 times) run on the CPU instead of failing or crashing the GPU session.
  * When R's locale is not UTF-8, every regular expression runs on the CPU
    (`fixed = TRUE` stays on the GPU).
  * Still different: `\\w`, `\\W`, `\\b` and `\\B` use the GPU's Unicode word
    set, which differs from R's on about 99,000 code points, mostly above
    U+FFFF (CJK Extension B, mathematical letters) plus a few others such as
    superscript digits.

* `mutate()` with a window function after a reassigned group column (for
  example `group_by(g) |> mutate(g = 5L, y = x, m = mean(y))`, or with `.by`)
  now computes the window per group of the input, as dplyr does, not per group
  of the new values (#267).

* `cumprod()` of an integer column in `mutate()` and `filter()` no longer wraps
  past 2^63; the product is a double, as in dplyr (#268).

* The `?cuplyr-options` example runs its withr part only when withr is
  installed (#195).

* `grepl()`, `sub()`, `gsub()`, `trimws()`, `substr()`, `nchar()`, `startsWith()`,
  `endsWith()`, `lag()`, `lead()`, `nth()`, `ntile()`, the rolling-window
  functions and `slice()` give dplyr's result when an argument that sets how
  they work (`pattern`, `replacement`, `which`, `start`, `n`, `default`, ...)
  reads a column named like an environment variable: such a call now runs
  through dplyr, which reads the column, instead of using the variable.
  `.env$name` in these arguments now stays on the GPU and reads the variable.
  `trimws(which = )` with a vector that is not one string or
  `c("both", "left", "right")` raises dplyr's error instead of using its first
  element (#223).

* `bind_rows()`, the set operations (`union_all()`, `union()`, `intersect()`,
  `setdiff()`, `symdiff()`, `setequal()`) and the joins that combine a `Date`
  with a `POSIXct` give `NA` for a `Date` before the year 0 or after 9999, as
  dplyr does, instead of a wrapped or out-of-range date-time (#133).

* `inner_join()` and the other joins with a non-equi condition (`>=`, `<=`,
  `between()`, `within()`, `overlaps()`) match a `NaN` key to a `NaN` key under
  `na_matches = "na"`, as dplyr does; they never matched a `NaN` key (#67).

* `!`, `&` and `|` on a double read `NaN` as `NA`, as base R does (`!NaN` is
  `NA`, `NaN & TRUE` is `NA`), for a column and for a `NaN` computed in the
  expression (#67).

* `sum()` and `mean()` of doubles in `summarise()` and in `mutate()` no longer
  give `Inf` (or `NaN`) when a partial sum overflows but the result fits, as in
  `mean(c(1e308, 1e308))`. A double `sum()` or `mean()` can still differ from
  base R in the last bits of the largest values added, and the sign of a zero
  from `min()`, `max()` or `median()` can differ; `sd()`, `var()`, `cumsum()`,
  `cummean()`, `roll_sum()`, `roll_mean()` and rowwise sums near the double
  limit can still overflow (#67).

* `^` in `mutate()`, `filter()` and `summarise()` now follows R's rules for
  its special values: `x^0` and `1^y` are 1 for any `x` and `y` (`NA` and `NaN`
  included), `x^2` is `x * x`, a `-0` base is a `0` base, and a negative base
  with an infinite exponent or a `-Inf` base with a fractional exponent is
  `NaN`. A power around a reducer (`summarise(m = mean(x)^0.5)`) runs on the
  GPU instead of falling back to dplyr. The last bit of a finite power can
  differ from R's, which computes it in extended precision: `x^0.5` and `x^-1`
  are `sqrt(x)` and `1 / x`, correctly rounded (#123).

* `if_else(l, NA, NA)` and `case_when(l ~ NA)` are logical, as in dplyr, so
  `filter()` accepts them and keeps no row (#215).

* `write_parquet_gpu()` refuses a `row_group_size` above the largest integer
  (`.Machine$integer.max`) with a `cuplyr_error_parquet` instead of writing row
  groups of the default size after a coercion warning (#34).

* `paste0()` on a GPU table pastes a named `sep =` as one more value, as R
  does, instead of using it as a separator. `paste()` and `paste0()` of a
  single value no longer fail. `paste()` reads a `sep` column before an
  environment variable of the same name, and a `recycle0` given as a string
  is left to R instead of being pasted as a value. `recycle0 = FALSE`,
  written or held in a variable, now stays on the GPU (#139).

* `read_parquet_gpu()` checks the statistics in a file's footer before it uses
  them to skip row groups for a filter. A column whose statistics are malformed
  (a minimum or maximum of the wrong width, a minimum above its maximum, or a
  null count below zero, above the row group's number of values, or saying
  "all missing" next to a minimum or maximum), or whose type annotation
  doesn't fit the way its values are stored, is filtered after the read
  instead, so the rows are the file's rows and the session no longer crashes,
  fails the read or loses them; the other columns of the same file still skip
  row groups. Doubles and strings still never skip row groups (#33).

* `vignette("memory")` has new measurements of the default `"async"` memory
  resource against `"pool"`, on RAPIDS 26.10. On tables of real size (1e6 to
  2.5e7 rows) `"async"` runs within 1-3% of the pool, reserves less, and
  `gpu_gc()` returns all of it, while the pool grows by doubling and never gives
  memory back. On very small tables (1,000 rows) the pool is 3-8% faster per call (0.007
  to 0.11 ms; `select()` ties), and the vignette now says so, with advice for
  loops of many small calls. The default stays `"async"` (#32).

* The vignettes installed with cuplyr now show real output, from a run on a
  GPU, and building or reading them needs no GPU. Help-page examples that need
  a GPU are skipped on a machine without one (#138).

* `?cuplyr` is a new help page that lists where to start. Every help page of
  an exported function now has an example, except the defunct and deprecated
  ones. The
  reference index of the website is grouped by topic. The type table in
  `vignette("getting-started")` and the memory notes in `vignette("memory")`
  are corrected (#307).

* The timings in the README, `vignette("performance")` and `?collect.tbl_gpu`
  come from one new benchmark run (2026-12-29, cuplyr 0.2.0.9000, RTX 5070),
  and the pages name the card, version and date. `vignette("performance")`
  also reports a same-day check of the collect time with a different memory
  allocator setting, and two figures from an earlier run that keep that run's
  date. The README, `vignette("getting-started")`,
  `vignette("complex-analysis")` and `vignette("performance")` say in the same
  words when the GPU pays off: for a five-verb pipeline, from the smallest
  table measured (10 rows), with the data on the GPU and with the upload
  counted. The README, `vignette("performance")` and
  `?collect.tbl_gpu` say that most of the 75.2 ms to collect 1e7 rows is R
  getting memory for the result, not the copy from the GPU. In
  `vignette("query-optimization")`, "below" always means closer to the source
  and "above" closer to the result (#404).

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
