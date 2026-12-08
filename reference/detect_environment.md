# Detect the runtime environment (deprecated)

**\[deprecated\]**

`detect_environment()` is deprecated as of cuplyr 0.3.0 and will be
removed in 0.4.0. It has no replacement:
[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
and the binding loader need no environment-specific setup, and
[`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
reports what is installed.

## Usage

``` r
detect_environment(override = Sys.getenv("CUPLYR_ENV"))
```

## Arguments

- override:

  Explicit override, e.g. from `CUPLYR_ENV` env var.

## Value

One of `"local"`, `"colab"`, `"container"`, `"cloud_gpu"`.

## Details

It identifies whether we're running on Colab, in a container, on a cloud
GPU instance, or locally, for the deprecated
[`install_cuplyr()`](https://bbtheo.github.io/cuplyr/reference/install_cuplyr.md).
