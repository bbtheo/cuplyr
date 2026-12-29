# cuplyr <img src="man/figures/logo.png" align="right" height="138" />

<!-- badges: start -->
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
[![R-CMD-check](https://github.com/bbtheo/cuplyr/actions/workflows/R-CMD-check.yaml/badge.svg?branch=main)](https://github.com/bbtheo/cuplyr/actions/workflows/R-CMD-check.yaml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bbtheo/cuplyr-material/blob/main/notebooks/try-cuplyr-colab.ipynb)
<!-- badges: end -->

cuplyr runs dplyr code on an NVIDIA GPU. It is a dplyr backend, like dbplyr, built on [RAPIDS cuDF](https://github.com/NVIDIA/cudf). Upload a data frame with `tbl_gpu()`, use the dplyr verbs you already know, and `collect()` the result back into R. See [Installation](#installation) to set it up.

```r
library(cuplyr)
library(dplyr)

set.seed(1)
n <- 1e5
sales <- data.frame(
  year    = sample(2018:2024, n, replace = TRUE),
  region  = sample(c("north", "south", "east", "west"), n, replace = TRUE),
  quarter = sample(1:4, n, replace = TRUE),
  amount  = rnorm(n, mean = 50, sd = 30),
  price   = runif(n, 1, 10)
)
regions <- data.frame(
  region  = c("north", "south", "east", "west"),
  manager = c("Ana", "Ben", "Chi", "Dev")
)

tbl_gpu(sales) |>
  filter(year >= 2020, amount > 0) |>
  mutate(revenue = amount * price) |>
  group_by(region, quarter) |>
  summarise(total = sum(revenue), .groups = "drop") |>
  inner_join(tbl_gpu(regions), by = "region") |>
  arrange(desc(total)) |>
  collect()
```

No GPU? The [Colab notebook](https://colab.research.google.com/github/bbtheo/cuplyr-material/blob/main/notebooks/try-cuplyr-colab.ipynb) installs cuplyr on a free T4 and runs a few pipelines.

cuplyr is experimental. Expect breaking changes before 1.0.

## What runs on the GPU

The goal is every dplyr verb, with dplyr's results. Any difference from dplyr is a bug. The test suite checks cuplyr against dplyr, including dplyr's own tests.

These run on the GPU:

- `filter()`, `mutate()`, `transmute()`, `select()`, `rename()`, `relocate()`, `arrange()`, `distinct()`, `pull()`
- `group_by()`, `summarise()`, `reframe()`, `count()`, `tally()`, `rowwise()`
- `slice()` and its variants, including grouped `slice_min()` and `slice_max()`
- every join: mutating, filtering and cross joins, and `join_by()` with inequality, `between()`, `within()`, `overlaps()` and `closest()` conditions
- `bind_rows()`, `bind_cols()`, the set operations and the `rows_*()` verbs
- `across()`, `if_any()` and `if_all()`
- inside expressions:
  - arithmetic, comparisons, `if_else()`, `case_when()`, `case_match()`, `coalesce()`, `na_if()` and `between()`
  - window functions: `lag()`, `lead()`, the ranking functions, `cumsum()` and the other cumulative functions
  - summaries: `first()`, `last()`, `nth()`, `n_distinct()`, `median()`, `quantile()`, `sd()` and `var()`
  - base string functions such as `paste()`, `substr()`, `nchar()`, `grepl()`, `sub()`, `gsub()` and `toupper()`
  - date parts: `year()`, `month()`, and fixed-unit `floor_date()` and `round_date()`
- rolling windows with `roll_mean()`, `roll_sum()`, `roll_min()`, `roll_max()` and `roll_sd()` (`roll_median()` runs on the CPU)
- Parquet files, read and written on the GPU with `read_parquet_gpu()` and `write_parquet_gpu()`, and CSV files read on the GPU with `read_csv_gpu()`, which gives the columns and values of `readr::read_csv()` for most well-formed files (see `?read_csv_gpu` for the differences)

Anything else falls back to the CPU. cuplyr collects the data, runs dplyr and uploads the result. Your code still works, but the data makes a round trip. The fallback is silent by default. Set `options(cuplyr.fallback = "warn")` to see each fallback with its expression and reason, or `"error"` to forbid them.

Some base and tidyr calls have no GPU route and no CPU fallback. tidyr verbs (`pivot_longer()`, `drop_na()`, `unite()`, `nest()` and the rest) stop with an error that says to `collect()` first. For some, such as `drop_na()` and `unite()`, it also names the dplyr verb that does the same job on the GPU. tidyr's functions that are not generics, such as `separate_wider_delim()`, give tidyr's own "must be a data frame" error. `duplicated()`, `anyDuplicated()`, `unlist()` and `str()` stop with an error and a hint (`distinct()`, `pull()`, `glimpse()`). The errors for the tidyr verbs and for these four base functions all inherit from `cuplyr_error_unsupported_generic`.

`summary()` is different: it collects the whole table and summarises the result.

Column types:

| R | GPU |
|---|---|
| logical | BOOL8 |
| integer | INT32 |
| double | FLOAT64 |
| character | STRING |
| factor | DICTIONARY32, levels kept |
| Date | TIMESTAMP_DAYS |
| POSIXct | TIMESTAMP_MICROSECONDS, time zone kept |
| integer64 | INT64, exact; `collect()` gives back `bit64::integer64` |

Not supported: list columns, other column classes and more than one GPU. Uploading a `difftime`, `hms` or `ts` column raises an error. The [open issues](https://github.com/bbtheo/cuplyr/issues) track what is planned, in priority order on the [roadmap board](https://github.com/users/bbtheo/projects/1).

## Lazy by default

`tbl_gpu()` is lazy. Each verb checks its arguments and records a step, so a typo or type error still fails at the verb that caused it. Nothing runs until you `collect()` the result into R or `compute()` it into a table that stays on the GPU. Then cuplyr optimizes the whole plan, runs it and frees every intermediate column.

Printing a lazy table runs the plan to show the first rows and keeps nothing. Print it twice and it runs twice. `compute()` a table you want to look at often.

`explain()` prints the plan the optimizer will run as R code: the steps in order, the columns each source reads, and any step that fell back to the CPU, with the reason. `show_query(optimized = FALSE)` prints the steps as you wrote them. Neither runs anything:

```r
tbl_gpu(mtcars) |>
  filter(mpg > 20) |>
  mutate(kpl = mpg * 0.425) |>
  select(cyl, kpl) |>
  explain()
```

The optimizer drops columns the result never reads, fuses consecutive `mutate()` calls, pushes filters below mutates, selects and some joins, and merges consecutive filters into one. `vignette("query-optimization")` describes each pass.

For a single pipeline, lazy is as fast as eager up to 1e6 rows and 0.72 ms slower at 1e7 (5.78 against 5.05 ms, from the run described under "Performance" below). In exchange it holds no GPU memory between calls. Eager mode keeps intermediate results on the GPU until R's next `gc()`: 324 MB per call at 1e7 rows. In a loop on big tables they pile up and fill the card.

Eager mode runs each verb as soon as you call it, which is easier when you step through code by hand:

```r
tbl_gpu(mtcars, lazy = FALSE)          # one table
options(cuplyr.exec_mode = "eager")    # every table created afterwards
```

`cuplyr_options()` lists the other options.

## Performance

Measured on 2026-12-29 with cuplyr 0.2.0.9000 on an NVIDIA GeForce RTX 5070 (12 GB), driver 620.85.02. A five-verb pipeline (`filter`, `mutate`, `group_by`, `summarise`, `arrange`), lazy cuplyr against dplyr, median ms per call. Data already on the GPU, so the upload is left out:

| rows | cuplyr | dplyr | dplyr / cuplyr |
|---|---|---|---|
| 10 | 1.75 | 2.70 | 1.54 |
| 1e3 | 1.77 | 3.32 | 1.87 |
| 1e6 | 2.05 | 21.3 | 10.4 |
| 1e7 | 5.78 | 263 | 45.5 |

The same pipeline from a data frame, with `tbl_gpu(df)`, the pipeline and `collect()` in each call:

| rows | cuplyr | dplyr | dplyr / cuplyr |
|---|---|---|---|
| 10 | 1.98 | 2.71 | 1.37 |
| 1e3 | 2.02 | 3.31 | 1.64 |
| 1e6 | 6.64 | 22.1 | 3.33 |
| 1e7 | 44.4 | 228 | 5.14 |

Each table has its own dplyr column, and each ratio uses the dplyr time next to it. The two tables were timed in different processes, and dplyr's time for the same pipeline on the same data differed between them by up to 22% (at 3e5 rows; 15% at 1e7). The three processes of each table agreed within 8.5%. We did not measure why the two tables differ. A guess, not tested: memory allocation in R, which depends on what ran earlier in the process.

The GPU pays off from the smallest table we measured, 10 rows, for a pipeline of five verbs. dplyr was slower at every size up to 1e7 rows. That holds with the data already on the GPU and with the upload counted. Up to 1e4 rows the gain is under 2 ms, so it rarely matters. On a small table, one `filter()` or `mutate()` takes about as long as in dplyr, and a `filter()` with the upload and the collect counted is slower. All figures are from warm runs, not from the first call of a session, on 2026-12-29 on an RTX 5070.

Transfers cost more than most verbs. Uploading 1e7 rows of 4 columns (280 MB) takes 38.4 ms and collecting all of them takes 75.2 ms. Most of the collect time is R getting fresh memory from the system for the 280 MB result, not the copy from the GPU. These times were measured without 2 MB memory pages (large blocks that Linux can hand out faster), which is what a system with the usual Linux setting, `madvise`, gets. Where the setting is `defer`, `collect()` asks for 2 MB pages and the same table takes 40.9 ms (measured 2026-12-29 on the same machine). `collect()` also asks for them where the setting is `never`, which we did not measure. The file `/sys/kernel/mm/transparent_hugepage/defrag` shows your setting in square brackets. Keep data on the GPU between steps and collect once at the end, after the rows are filtered and the columns chosen.

`vignette("performance")` has the method, eager timings, memory per call and the other cases where dplyr wins. `vignette("memory")` explains how cuplyr allocates GPU memory and when `gpu_gc()` gives it back.

## Installation

cuplyr needs Linux on x86_64 (Windows works through WSL2). The download and the conda package need no CUDA toolkit; a source build needs one. It needs:

| | |
|---|---|
| NVIDIA GPU | compute capability 7.5 (Turing) or newer |
| NVIDIA driver | one that supports CUDA 13 (580.65.06 or newer) |
| glibc | 2.28 or newer |
| R | 4.3 or newer; on 4.3 and 4.4 also the digest package. The download needs an R built with `--enable-R-shlib` (it has a `libR.so`; most packaged R builds do) |
| RAPIDS libcudf | 26.02 or newer, only for a source build (developed and tested on 26.10) |
| CUDA toolkit | 12.2 or newer, only for a source build (the conda packages `cuda-nvcc` and `cuda-cudart-dev` provide one) |

Volta GPUs are not supported: the CUDA 13 libraries have no code for them. A binding built from source against a CUDA 12 RAPIDS is not refused on a Volta GPU, but it is untested there.

`cuplyr_install()` downloads a binding only when one is published for your cuplyr and R. After installing cuplyr, `cuplyr::cuplyr_backend_info()$binding_available` says whether one is. Until cuplyr 0.3.0 is on CRAN, install the development version from GitHub. It usually has no published binding, so the commands below build one from source. When `binding_available` is `TRUE`, `cuplyr::cuplyr_install()` downloads the binding instead (see "When a binding is published: download it").

### The development version: build the binding from source

Create a conda (or mamba) environment with RAPIDS 26.10, the series cuplyr is tested with, and the CUDA compiler (the conda package `cuda-nvcc`) and CUDA headers (`cuda-cudart-dev`). The build also needs a C++ compiler and `make` on your system.

```bash
conda create -y -p ~/cuplyr-rapids --no-channel-priority \
  -c rapidsai -c conda-forge -c nvidia \
  libcudf=26.10 librmm=26.10 libkvikio=26.10 "cuda-version>=13,<14" \
  cuda-nvcc cuda-cudart-dev
```

Then, in R, install cuplyr from GitHub and build the binding against that environment (it takes several minutes):

```r
# install.packages("pak")
pak::pak("bbtheo/cuplyr")
cuplyr::cuplyr_install(source = TRUE, prefix = "~/cuplyr-rapids")
```

The built binding links to the libraries in the environment, so keep the environment where it is. A build is for one R minor version and one version of cuplyr's binding sources: after upgrading R to a new minor version, or cuplyr, build again. `cuplyr_install()` checks the libcudf version in `prefix` before it compiles.

### When a binding is published: download it

When a binding is published for your cuplyr and R (`binding_available` is `TRUE`; a CRAN release is the usual case), install the package if you haven't yet (for a CRAN release, `install.packages("cuplyr")`), then download the GPU runtime once:

```r
install.packages("cuplyr")   # a CRAN release; skip if cuplyr is installed
cuplyr::cuplyr_install()
```

`cuplyr_install()` asks for no confirmation before it downloads about 435 MB into your user cache directory (`CUPLYR_CACHE_DIR` moves it, and `CUPLYR_BACKEND_MIRROR` points it at your own mirror). On R 4.3 and 4.4 it first offers to install digest if that is missing. Nothing is downloaded or compiled when the package is installed or loaded. The download includes RAPIDS and NVIDIA software, which stay under their own licences: the licence files are in `licenses/` in the runtime directory of the cache, and the binding's own notices are in `THIRD-PARTY-LICENSES.txt` in the binding's directory of the cache, beside its `lib/`.

### conda

If you use conda or pixi, the `r-cuplyr` package from the `bbtheo` channel is a release of cuplyr, which can be older than the development version these pages describe. It carries its own binding and needs no `cuplyr_install()`. Install it into an active conda environment (for a new one, run `conda create -n cuplyr` and `conda activate cuplyr` first):

```bash
conda install -c bbtheo -c rapidsai -c conda-forge -c nvidia r-cuplyr
```

### Check the installation

After any of these routes, check the result from R:

```r
library(cuplyr)
verify_installation()
```

The [installation article](https://bbtheo.github.io/cuplyr/articles/installation.html) (`vignette("installation")`) has the requirements, pixi, building from source and what each error message means.

## Learn more

- [Documentation site](https://bbtheo.github.io/cuplyr/), with the reference and the vignettes
- `vignette("getting-started")` and `vignette("complex-analysis")` for longer examples
- [CONTRIBUTING.md](.github/CONTRIBUTING.md) for the scope, known differences from dplyr, the developer setup and how pull requests work

## Acknowledgments

cuplyr is built on [RAPIDS cuDF](https://github.com/NVIDIA/cudf), NVIDIA's open-source GPU data frame library, by the RAPIDS team.
