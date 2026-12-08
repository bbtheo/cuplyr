# What the managed runtime is and what is installed

`cuplyr_backend_info()` reports the runtime and binding this version of
cuplyr pins and whether they are installed in the cache. It only reads:
it creates nothing and downloads nothing. `cuplyr_runtime_audit()`
re-checks every installed file against the inventory written at install
time. `cuplyr_cache_clean()` removes what no cuplyr installation uses
any more.

## Usage

``` r
cuplyr_backend_info()

cuplyr_runtime_audit()

cuplyr_cache_clean(all = FALSE, quiet = FALSE)
```

## Arguments

- all:

  Remove everything cuplyr keeps in the cache (the runtime and binding
  directories, the source builds and the leftovers of killed installs,
  which are the `.cuplyr-staging-*`, `.cuplyr-trash-*` and
  `.cuplyr-lock-*` directories; a `.cuplyr-lock-*` directory younger
  than 60 seconds may be another process's claim in flight and is kept),
  then the cache directory itself if that leaves it empty and it is not
  a symbolic link. Other files in it are never touched. The default
  removes only what no visible cuplyr installation uses: leftovers of
  interrupted installs, runtimes whose id none of their lockfiles gives,
  bindings of this R version they don't list, and source builds of this
  R version for binding sources no visible cuplyr has (an upgrade leaves
  the old build). Bindings and source builds of other R versions are
  left alone. It stops with an error, removing nothing, if this version
  of cuplyr's own lockfiles can't be read. On a platform it has no
  runtime lock for (only a source build serves it) it keeps the runtimes
  and bindings and removes the rest. To drop only a source build, so
  that the managed runtime is used again, remove its directory
  (`source_build_path` of `cuplyr_backend_info()`) or use `all = TRUE`,
  which also removes the managed runtime.

- quiet:

  Don't say so when waiting for a running install to finish.

## Value

`cuplyr_backend_info()` returns a list of class `cuplyr_backend_info`:
`cache_dir`, `platform`, `r_version` (the minor version bindings are
built for, such as `"4.6"`), `rapids` and `cuda` (the pinned versions),
`runtime_id` (what identifies the pinned libraries),
`runtime_installed`, `runtime_path`, `binding_available` (whether a
binding is published for this platform, R version and cuplyr),
`binding_installed`, `binding_path` (the directory holding
`lib/cuplyr.so`; `NA` when none is published), `loaded_binding` (the
library this session loaded, `NA` when none), `binding_source` (where
the binding comes from: `"CUPLYR_BINDING"`, `"package"`, `"source"` (a
build made by `cuplyr_install(source = TRUE)`) or `"managed"`; the
loaded one, else the one the next load would use, found without loading;
`NA` when there is none), `source_build_path` and `source_build_prefix`
(the directory of the complete source build for this R version and these
binding sources and the RAPIDS prefix it was built against; `NA` when
there is none, whether or not it is the one in use) and `binding_error`
(why no binding can be used: a load that failed in this session, or what
the next load would find now, such as no runtime installed; `NA` when
there is no problem).

`cuplyr_runtime_audit()` returns a data frame with `path` and `status`,
one of `"ok"`, `"missing"`, `"modified"` (the content or link differs
from the inventory, or the inventory's lock hash is not the current
lock's) or `"unexpected"` (a file the inventory doesn't list), for the
runtime and binding of this version of cuplyr. It has no rows when
nothing is installed.

`cuplyr_cache_clean()` returns the removed paths, invisibly.

## Which binding is used

Loading cuplyr loads no native code. The first call that needs the GPU
([`library(cuplyr)`](https://github.com/bbtheo/cuplyr) is one, and so is
any verb, but
[`has_gpu()`](https://bbtheo.github.io/cuplyr/reference/has_gpu.md)
under `CUPLYR_DISABLE_GPU` is not) loads the GPU binding, the first of:

1.  the file named by the environment variable `CUPLYR_BINDING` (a
    missing file is an error naming it; there is no fallback),

2.  the binding shipped in the package (`binding/cuplyr.so`: a conda
    package, or an install from a checkout),

3.  the complete source build for this R version and these binding
    sources that `cuplyr_install(source = TRUE)` made in the cache
    (`binding_source` `"source"`),

4.  the managed runtime for this version of cuplyr that
    [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
    put in the cache. It is only read: nothing is created, downloaded or
    asked for, and no file is hashed. Where the runtime would be is
    named by a hash of the lock, which R before 4.5 makes only with the
    digest package: without it the runtime counts as not installed, and
    the message says to run `install.packages("digest")` and then
    [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md).

A failure is an error that inherits from `cuplyr_binding_error` and says
what to do.
[`has_gpu()`](https://bbtheo.github.io/cuplyr/reference/has_gpu.md) is
`FALSE` in each case, without a message.

- Not installed (`cuplyr_error_backend_not_installed`): run
  [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md);
  the message gives the download size. A runtime installed during the
  session is found by the next call.

- No binding for this R version (`cuplyr_error_backend_r_version`), also
  when a binding was built for another R: use an R version it exists
  for, or build one with `cuplyr_install(source = TRUE, prefix = )`.

- Not Linux x86_64 with a recent enough glibc
  (`cuplyr_error_backend_platform`): a source build is the way out on
  other Linux machines.

- No NVIDIA driver (`cuplyr_error_backend_no_driver`: `libcuda.so.1` is
  missing, or a driver is installed but the CUDA runtime gets nothing
  from it, so check that `nvidia-smi` works) or one too old for CUDA 13
  (`cuplyr_error_backend_old_driver`; the message gives the CUDA version
  the driver supports, or the driver version when the library failed to
  load): install, repair or update the driver.

- A binding or runtime that cannot be used
  (`cuplyr_error_backend_corrupt`). The message says which, and the fix
  depends on it. For a damaged or mismatched managed runtime or binding,
  run `cuplyr_runtime_audit()`, then `cuplyr_install(reinstall = TRUE)`.
  When `CUPLYR_BINDING` names a file that is missing or not called
  `cuplyr.so`, fix or unset the variable. When cuplyr's lock files
  cannot be read, reinstall cuplyr. When a binding shipped in the
  package (the conda package carries one) does not load or does not
  match, reinstall that package. When a source build no longer loads,
  run `cuplyr_install(source = TRUE, reinstall = TRUE)`.

- A system library older than the binding needs
  (`cuplyr_error_backend_system_library`, such as `libstdc++` shadowed
  by an older copy on `LD_LIBRARY_PATH`).

- Another libcudf already in the process
  (`cuplyr_error_backend_libcudf_conflict`): restart R.

A failure that happened after a library was loaded is kept for the
session, which has to be restarted once the cause is fixed. Failures
before that are checked again by every call.

## See also

[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)

## Examples

``` r
cuplyr_backend_info()
#> <cuplyr backend>
#>   cache:    /home/theo/.cache/R/cuplyr
#>   runtime:  RAPIDS 26.10.2, CUDA 13.3 (linux-x86_64, id 758066db3b7ab45e): not installed
#>   binding:  R 4.6: none published
#>   loaded:   /home/theo/cuplr/inst/binding/cuplyr.so
#>   source:   CUPLYR_BINDING

if (FALSE) { # \dontrun{
cuplyr_runtime_audit()
cuplyr_cache_clean()
} # }
```
