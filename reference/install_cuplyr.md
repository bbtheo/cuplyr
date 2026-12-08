# Install cuplyr from source (deprecated)

**\[deprecated\]**

`install_cuplyr()` is deprecated as of cuplyr 0.3.0 and will be removed
in 0.4.0. Install the package with `install.packages("cuplyr")` and then
run
[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md),
which downloads the GPU runtime and needs no compiler. To build the
binding against your own RAPIDS, use
`cuplyr_install(source = TRUE, prefix = ...)`; it replaces `method` and
`configure_args` here. `repo` and `ref` have no counterpart: to get
another version of cuplyr, install that version of the package (from
GitHub, say) and run
[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md).

## Usage

``` r
install_cuplyr(
  method = c("auto", "pixi", "conda", "system"),
  repo = NULL,
  ref = "main",
  conda_prefix = NULL,
  configure_args = character(),
  dry_run = FALSE,
  verbose = FALSE
)
```

## Arguments

- method:

  How to obtain build dependencies:

  `"auto"`

  : Try methods in order: pixi, conda, system

  `"pixi"`

  : Use pixi to manage a reproducible environment

  `"conda"`

  : Use conda/mamba to install RAPIDS into a prefix

  `"system"`

  : Assume CUDA and cuDF are already installed on the system

- repo:

  GitHub repository URL or local path to cuplyr source. If `NULL`,
  assumes current directory is the cuplyr source tree.

- ref:

  Git branch or tag to install. Only used when `repo` is a URL.

- conda_prefix:

  Path for the conda environment when `method = "conda"`. Defaults to
  the active conda environment (unless it is `base`), then
  `"/opt/rapids"` on Colab and cloud GPUs, then
  `~/.local/share/cuplyr/rapids` (or under `XDG_DATA_HOME`). An existing
  environment is added to, never replaced.

- configure_args:

  Extra arguments passed to the binding's `./configure`
  (`inst/binding/configure`).

- dry_run:

  If `TRUE`, print what would be done without executing.

- verbose:

  If `TRUE`, print detailed progress.

## Value

Invisibly returns `TRUE` on success.

## Details

It installs cuplyr by setting up build dependencies (if needed),
building the GPU binding (`inst/binding`: `./configure` and `make`) and
installing the package, which carries the binding as
`binding/cuplyr.so`. Supports multiple methods for providing CUDA/cuDF
dependencies.

### Method details

**auto** (default): Tries methods in order of preference:

1.  If `pixi` is on PATH and the source tree has `pixi.toml`, use pixi

2.  If `mamba` or `conda` is on PATH, use conda

3.  If CUDA and cuDF are already available, use system

**pixi**: Runs `pixi run install` which handles everything. Requires
[pixi](https://pixi.prefix.dev/) to be installed.

**conda**: Installs RAPIDS 26.10 for CUDA 13, with the CUDA compiler and
headers, into a conda environment, then configures and builds cuplyr
against it. Requires `mamba` or `conda`.

**system**: Assumes `CUDA_HOME` and `CONDA_PREFIX`/`CUDF_HOME` are
already set. Builds the binding in `inst/binding` (`./configure`, then
`make`) and runs `R CMD INSTALL .` directly.

### Pre-flight

Before building, `install_cuplyr()` runs
[`check_deps()`](https://bbtheo.github.io/cuplyr/reference/check_deps.md)
and reports any missing dependencies. With `method = "conda"`, missing
RAPIDS packages are installed automatically.

## See also

[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
(the replacement),
[`check_deps()`](https://bbtheo.github.io/cuplyr/reference/check_deps.md)
for dependency checking,
[`verify_installation()`](https://bbtheo.github.io/cuplyr/reference/verify_installation.md)
for post-install verification,
[`diagnostics()`](https://bbtheo.github.io/cuplyr/reference/diagnostics.md)
for troubleshooting

## Examples

``` r
if (FALSE) { # \dontrun{
# Auto-detect best method
install_cuplyr()

# Use conda explicitly
install_cuplyr(method = "conda")

# System install (CUDA/cuDF already available)
install_cuplyr(method = "system")

# Preview what would happen
install_cuplyr(dry_run = TRUE)

# Install from GitHub
install_cuplyr(repo = "https://github.com/bbtheo/cuplyr.git")
} # }
```
