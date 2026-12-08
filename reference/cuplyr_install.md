# Install the GPU runtime and binding

`cuplyr_install()` downloads the RAPIDS and CUDA libraries cuplyr runs
on (the PyPI wheels pinned in the package's lockfiles) and a prebuilt
binding for your R version, checks every file against the pinned size
and sha256, relinks the libraries so they find each other, and
test-loads them in a separate R process. It needs Linux on x86_64 with
glibc 2.28 or newer; the GPU itself needs an NVIDIA driver, which is
never downloaded.

## Usage

``` r
cuplyr_install(
  mirror = Sys.getenv("CUPLYR_BACKEND_MIRROR"),
  reinstall = FALSE,
  quiet = FALSE,
  source = FALSE,
  prefix = NULL
)
```

## Arguments

- mirror:

  Where to download from instead of the URLs in the lockfiles: a
  `https://` or `file://` location holding the files by name. The
  default is the environment variable `CUPLYR_BACKEND_MIRROR`; empty
  means the lockfiles' URLs. Ignored when `source = TRUE`.

- reinstall:

  Download and install again even if this version is already installed
  (with `source = TRUE`: build again). The old install stays in place
  until the new one has passed every check.

- quiet:

  Don't report progress.

- source:

  Build the binding from source against a RAPIDS in `prefix` instead of
  downloading one. `FALSE` by default.

- prefix:

  With `source = TRUE`, the directory holding the RAPIDS headers and
  libraries to build against (it must have `include/cudf/types.hpp`).
  `NULL` means the active conda environment, the environment variable
  `CONDA_PREFIX`. An error without `source = TRUE`.

## Value

[`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md),
invisibly. Errors have class `cuplyr_install_error`.

## Details

With `source = TRUE` it builds the binding on this machine instead,
against a RAPIDS you already have (see the section on source builds).

## Nothing downloads except on this explicit call

The download happens only when you call `cuplyr_install()`. Nothing is
downloaded when cuplyr is loaded, on first use, when the package is
installed, or by `R CMD check`, and the examples are not run. Calling
the function is the consent: it asks for no confirmation before it
downloads. (On R 4.3 and 4.4 it needs the digest package to hash files,
and an interactive session is offered to install it first.) A source
build downloads nothing at all.

## Where the files go

The files go under the directory named by the environment variable
`CUPLYR_CACHE_DIR`, or when that is unset
`tools::R_user_dir("cuplyr", "cache")`. The runtime (about 650 MB
unpacked) lives in `runtime-v1/<platform>/<id>/`, where the id changes
when the pinned libraries do, and the binding in `bindings-v1/`, one per
R version and runtime. An install is complete only once it has passed
every check and been renamed into place, so an interrupted one leaves
nothing that counts as installed. Two installs at once wait for each
other (up to `cuplyr.install_lock_timeout` seconds, 3600 by default; see
[cuplyr-options](https://bbtheo.github.io/cuplyr/reference/cuplyr-options.md)).

## Mirrors

Set `CUPLYR_BACKEND_MIRROR` (or pass `mirror`) to a `https://` or
`file://` location to fetch every file from `<mirror>/<file name>`
instead of PyPI and the project's release page. The same size and sha256
checks apply, so a mirror cannot change what is installed. Plain
`http://` is refused.

## Building the binding from source

`cuplyr_install(source = TRUE, prefix = )` compiles the binding from the
C++ sources that ship with the package against the RAPIDS headers and
libraries in `prefix`: a conda or pixi environment with libcudf, librmm
and the CUDA compiler and headers, or any prefix laid out like one.
`prefix` defaults to the active conda environment (`CONDA_PREFIX`). It
needs a C++ compiler, `make` and Linux (any CPU, any glibc); it needs no
published binding and no runtime lock row, so it is the way out for an R
version or platform that has no prebuilt binding. The compile takes
several minutes.

The build is made in a scratch directory in the cache and its log is
kept in the result; when it fails the error shows the end of the log and
where the whole log was saved, and nothing is installed. The finished
binding is test-loaded in a separate R process and checked against the
routines this version of cuplyr expects, like a downloaded one, and goes
to `source-builds-v1/<platform>/r-<R version>/<source id>/` in the
cache. cuplyr loads it when the package carries no binding of its own
and `CUPLYR_BINDING` is unset, before the managed runtime
([`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)`$binding_source`
is `"source"`). It links to the libraries in `prefix`, which must stay
where they are. There is one build per R version and version of the
sources: building against another `prefix` replaces it, and calling
again with the same `prefix` builds nothing unless `reinstall = TRUE`.
Upgrading cuplyr needs a new build;
[`cuplyr_cache_clean()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
removes builds no installed cuplyr uses.

## See also

[`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md),
[`cuplyr_runtime_audit()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md),
[`cuplyr_cache_clean()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)

## Examples

``` r
if (FALSE) { # \dontrun{
cuplyr_install()

# from a local mirror, into a chosen cache
Sys.setenv(CUPLYR_CACHE_DIR = "/data/cuplyr-cache")
cuplyr_install(mirror = "file:///data/wheels")

# build the binding against a RAPIDS environment you already have
cuplyr_install(source = TRUE, prefix = "~/miniforge3/envs/rapids")
} # }
```
