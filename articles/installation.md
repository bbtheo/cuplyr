# Installing cuplyr

cuplyr is two pieces: the R package, and a GPU binding (a compiled
library built on RAPIDS cuDF) that the package loads the first time you
use the GPU. `install.packages("cuplyr")` installs the first. Then
[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
downloads the second, already built, so cuplyr itself compiles nothing.

## Requirements

- Linux on x86_64, with glibc 2.28 or newer. Windows works through WSL2:
  use the Linux instructions inside it, with the NVIDIA driver installed
  on Windows. That driver is the one WSL2 uses; do not install a Linux
  driver inside WSL2. macOS can install the R package, but cuplyr has no
  GPU binding for it.
- An NVIDIA GPU with compute capability 7.5 (Turing) or newer. Volta
  (7.0) GPUs are not supported.
- An NVIDIA driver for CUDA 13, version 580.65.06 or newer. The driver
  is never downloaded; on Linux, install it with your system’s package
  manager or from NVIDIA.
- R 4.3 or newer. On R 4.3 and 4.4, also the digest package;
  [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
  offers to install it (in a session that cannot ask, run
  `install.packages("digest")` first).

The route below needs no CUDA toolkit, and cuplyr compiles none of its
own code. On Linux,
[`install.packages()`](https://rdrr.io/r/utils/install.packages.html)
may still compile cuplyr’s dependencies, such as dplyr, when your
repository has no binary packages of them.

## Install the package and the GPU runtime

Until cuplyr 0.3.0 is on CRAN, use the conda package (see “conda and
pixi” below), or install the R package from GitHub with
`pak::pak("bbtheo/cuplyr")` and build the binding from source (see
“Building the binding from source” below). Once it is on CRAN:

\
[`install.packages`](https://rdrr.io/r/utils/install.packages.html)`(``"cuplyr"``)`\
`cuplyr``::`[`cuplyr_install`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)`(``)`

[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
downloads the CUDA and RAPIDS libraries and the binding for your R
version, checks each file against the size and checksum cuplyr pins, and
installs them. It asks for no confirmation before it downloads: calling
it is the consent. The download is about 435 MB and takes a few minutes;
it happens once per version of cuplyr. Nothing is downloaded when the
package is installed or loaded, and nothing is compiled.

The files go into your user cache directory,
`tools::R_user_dir("cuplyr", "cache")`. The loader looks there in every
session, not only when you install, so to put them somewhere else, set
`CUPLYR_CACHE_DIR` in your `.Renviron` file
([`usethis::edit_r_environ()`](https://usethis.r-lib.org/reference/edit.html)
opens it):

    CUPLYR_CACHE_DIR=/data/cuplyr-cache

A variable set in the shell before R starts works too, as long as it is
set for every session that uses cuplyr.

### Machines without internet access

Copy the files cuplyr needs to a directory or web server you control,
and set `CUPLYR_BACKEND_MIRROR` (or pass `mirror`) to a `https://` or
`file://` location.
[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
then fetches every file from `<mirror>/<file name>` instead of the
public sites. The same size and checksum checks apply, so a mirror
cannot change what is installed.

The files to copy are named in the lock files that ship with the
package, in `system.file("runtime", package = "cuplyr")`. In
`linux-x86_64.tsv`, take the `filename` of every row whose `role` is
`runtime` or `tool`; in `binding.tsv`, the `filename` of the row for
your platform, R version and cuplyr version. Put each file directly in
the mirror under that name, with no subdirectories.

\
[`cuplyr_install`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)`(``mirror ``=`` ``"file:///data/cuplyr-mirror"``)`

## Check the installation

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`cuplyr`](https://github.com/bbtheo/cuplyr)`)`\
[`cuplyr_backend_info`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)`(``)`\
[`verify_installation`](https://bbtheo.github.io/cuplyr/reference/verify_installation.md)`(``)`

[`verify_installation()`](https://bbtheo.github.io/cuplyr/reference/verify_installation.md)
prints one line per check and ends with a summary:

\
[`verify_installation`](https://bbtheo.github.io/cuplyr/reference/verify_installation.md)`(``)`\
`#> Checking package load... OK`\
`#> Checking GPU binding... OK (managed: <cache>/bindings-v1/...)`\
`#> Checking libcudf version... OK (26.10.2)`\
`#> Checking GPU access... OK (NVIDIA GeForce RTX 5070)`\
`#> Running round-trip test... OK (0.00s)`\
`#> --------------------------------------------------`\
`#> cuplyr is working correctly!`\
`#> GPU: NVIDIA GeForce RTX 5070`

[`library(cuplyr)`](https://github.com/bbtheo/cuplyr) attaches the
package whether or not the GPU runtime is installed. When it is not,
[`library()`](https://rdrr.io/r/base/library.html) prints a startup
message marked `WARNING` that says what to do, and a GPU call then stops
with one of the errors under “Troubleshooting” below. So a
[`library(cuplyr)`](https://github.com/bbtheo/cuplyr) that ran does not
by itself mean the install worked: read the startup message, and run
[`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
or
[`verify_installation()`](https://bbtheo.github.io/cuplyr/reference/verify_installation.md).
[`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
tells you which binding is in use and where it came from, and why none
is when there is a problem.
[`verify_installation()`](https://bbtheo.github.io/cuplyr/reference/verify_installation.md)
also runs a small GPU round trip.
[`diagnostics()`](https://bbtheo.github.io/cuplyr/reference/diagnostics.md)
prints the system details to paste into a bug report.

## Manage the runtime

\
[`cuplyr_backend_info`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)`(``)``               ``# what is installed and which binding loads`\
[`cuplyr_runtime_audit`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)`(``)``              ``# compare the installed files with their inventory`\
[`cuplyr_install`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)`(``reinstall ``=`` ``TRUE``)``    ``# download and install again`\
[`cuplyr_cache_clean`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)`(``)``                ``# remove runtimes no installed cuplyr uses`

[`cuplyr_runtime_audit()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
returns a table of files with a status of `"ok"`, `"missing"`,
`"modified"` or `"unexpected"`. After upgrading cuplyr, run
[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
again;
[`cuplyr_cache_clean()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
then frees the space the old runtime used.

## Alternatives

### conda and pixi

The conda package `r-cuplyr` on the `bbtheo` channel carries its own
binding, built against RAPIDS 26.10 and CUDA 13, so it needs no
[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md),
no compiler and no CUDA toolkit. It does need the NVIDIA driver. Install
it into an active conda environment (for a new one, run
`conda create -n cuplyr` and `conda activate cuplyr` first):

``` bash
conda install -c bbtheo -c rapidsai -c conda-forge -c nvidia r-cuplyr
```

`mamba` takes the same arguments. If your conda configuration sets
strict channel priority and the solve fails, add
`--no-channel-priority`. With pixi, create a project with the same
channels and add the package:

``` bash
pixi init -c bbtheo -c rapidsai -c conda-forge -c nvidia cuplyr-project
cd cuplyr-project
pixi add r-cuplyr
```

Then start R in the project with `pixi run R` (or `pixi shell`, then
`R`).

### Building the binding from source

To compile the binding on your machine against a RAPIDS you already
have, for an R version or Linux platform that has no downloadable
binding, install the R package (until cuplyr 0.3.0 is on CRAN, from
GitHub with `pak::pak("bbtheo/cuplyr")`), then run:

\
[`cuplyr_install`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)`(``source ``=`` ``TRUE``, prefix ``=`` ``"/path/to/rapids"``)`

`prefix` is a conda or pixi environment that holds libcudf, librmm and
the CUDA compiler and headers (it must contain
`include/cudf/types.hpp`); it defaults to the active conda environment.
The build needs a C++ compiler, `make`, and the CUDA compiler and
headers, which come from the conda packages `cuda-nvcc` and
`cuda-cudart-dev` in `prefix` or from a system CUDA toolkit. It takes
several minutes, and downloads nothing. The finished binding is
test-loaded in a separate R process and kept in the cache. It links to
the libraries in `prefix`, which must stay where they are. A source
build is loaded after a binding shipped in the package and before the
downloaded runtime; `cuplyr_backend_info()$binding_source` is then
`"source"`. Calling it again with the same `prefix` builds nothing
unless you pass `reinstall = TRUE`.

## Troubleshooting

A GPU call that cannot load the binding stops with an error whose class
says why. Each class below also inherits from `cuplyr_binding_error`;
[`has_gpu()`](https://bbtheo.github.io/cuplyr/reference/has_gpu.md) is
`FALSE` in each case. The message names the cause and the fix for your
case, so follow it; the list says what each class covers.

- `cuplyr_error_backend_not_installed`: the GPU runtime has not been
  downloaded for this version of cuplyr. Run
  [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md).
  The message gives the download size and where cuplyr looked.
- `cuplyr_error_backend_r_version`: no binding exists for this R
  version, or the binding on disk was built for another R. Use an R
  version a binding is published for, install a cuplyr release built for
  your R, or build the binding yourself (see “Building the binding from
  source” above).
- `cuplyr_error_backend_platform`: this is not Linux on x86_64 with
  glibc 2.28 or newer. Use a supported machine, or on another Linux
  machine build the binding yourself (see above). macOS ends up here.
- `cuplyr_error_backend_no_driver`: cuplyr found no working NVIDIA
  driver. Either `libcuda.so.1` is missing, so install the driver, or a
  driver is installed but the CUDA runtime cannot use it: check that the
  NVIDIA kernel module is loaded and that `nvidia-smi` works. In a
  container, pass the GPU in (`--gpus all`).
- `cuplyr_error_backend_old_driver`: the driver is older than the CUDA
  13 libraries need (580.65.06 or newer for the downloaded runtime). The
  message gives the CUDA version the driver supports, or, when the
  library failed to load, the driver version it found. Update the
  driver.
- `cuplyr_error_backend_corrupt`: cuplyr found a binding or runtime it
  cannot use. The message says which, and the fix depends on it:
  - A file of the downloaded runtime or binding is damaged, missing or
    does not match what this cuplyr expects: run
    [`cuplyr_runtime_audit()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
    to see which files differ, then `cuplyr_install(reinstall = TRUE)`.
  - `CUPLYR_BINDING` names a file that does not exist or is not called
    `cuplyr.so`: fix the variable, or unset it. Reinstalling the runtime
    changes nothing here, because `CUPLYR_BINDING` is used before it.
  - cuplyr’s own lock files cannot be read: reinstall the cuplyr
    package.
  - A binding that ships inside the package (the conda package
    `r-cuplyr` carries one; the message says it is “from package”) does
    not load or does not match: reinstall that package. Reinstalling the
    runtime changes nothing here, because a binding in the package is
    used before it.
  - A binding you built from source no longer loads, for example because
    RAPIDS moved or was upgraded: build it again with `reinstall = TRUE`
    (see “Building the binding from source” above), or delete the build
    directory the message names to go back to the downloaded runtime.
- `cuplyr_error_backend_system_library`: a system library is older than
  the binding needs, for example `libstdc++` shadowed by an older copy
  earlier on `LD_LIBRARY_PATH` (conda environments and module systems
  add one). Remove that entry from `LD_LIBRARY_PATH` or update the
  library.
- `cuplyr_error_backend_libcudf_conflict`: another copy of libcudf is
  already loaded in this R process, by another package. Restart R and
  load cuplyr first.

A failure that happened after a library was loaded is kept for the
session: restart R once the cause is fixed. Failures before that are
checked again on the next call, so installing the runtime and retrying
works without a restart.

## Deprecated install helpers

These are deprecated as of cuplyr 0.3.0 and will be removed in 0.4.0:

| Deprecated | Use instead |
|----|----|
| [`install_cuplyr()`](https://bbtheo.github.io/cuplyr/reference/install_cuplyr.md) | `install.packages("cuplyr")` and [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md). Its `method` and `configure_args` arguments are replaced by `cuplyr_install(source = TRUE, prefix = ...)`, which builds the binding against your own RAPIDS. `repo` and `ref` have no counterpart: to get another version of cuplyr, install that version of the package (for example `pak::pak("bbtheo/cuplyr@<ref>")`) and run [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md). For a version with no published binding, such as a development version, build the binding from source instead (see “Building the binding from source”). |
| `install.sh` | The same: `install.packages("cuplyr")` then [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md) in R. The script prints a notice and still works until 0.4.0. |
| [`detect_environment()`](https://bbtheo.github.io/cuplyr/reference/detect_environment.md) | Nothing: [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md) and the loader need no environment-specific setup. |
| [`diagnose_loader()`](https://bbtheo.github.io/cuplyr/reference/diagnose_loader.md) | [`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md), and [`cuplyr_runtime_audit()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md) for the downloaded runtime. [`diagnose_loader()`](https://bbtheo.github.io/cuplyr/reference/diagnose_loader.md) does not see a source build, the downloaded runtime or `CUPLYR_BINDING`. |

The Colab-specific setup that
[`install_cuplyr()`](https://bbtheo.github.io/cuplyr/reference/install_cuplyr.md)
did (disabling CUDA stubs, registering library paths) is not needed with
[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md).
