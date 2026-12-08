# Verify cuplyr installation

Performs a post-install runtime verification by running a small GPU
round-trip: creates a GPU table, performs a filter, and collects back to
R. This confirms that the package loads, GPU is accessible, and basic
operations work.

## Usage

``` r
verify_installation()
```

## Value

Invisibly returns a list with:

- ok:

  Logical: `TRUE` if all checks pass

- package_loaded:

  Logical: package loads without error

- gpu_available:

  Logical: GPU detected and accessible

- gpu_name:

  Character: GPU model name, or `NA`

- binding_source:

  Character: where the GPU binding was loaded from (`"CUPLYR_BINDING"`,
  `"package"`, `"source"` (a source build) or `"managed"`, see
  [`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)),
  or `NA`

- libcudf_version:

  Character: the libcudf version cuplyr was built against (such as
  `"26.10.2"`), or `NA` when it is unknown

- roundtrip_ok:

  Logical: data round-trip succeeded

- time_seconds:

  Numeric: time for the round-trip test

## Details

This function runs five checks in sequence:

1.  **Package load**:
    [`library(cuplyr)`](https://github.com/bbtheo/cuplyr) succeeds

2.  **GPU binding**: the GPU binding loads (when it can't, the message
    says what to do, such as running
    [`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md))

3.  **libcudf version**: the libcudf cuplyr was built against is 26.02
    or newer (an unknown version passes)

4.  **GPU detection**:
    [`gpu_details()`](https://bbtheo.github.io/cuplyr/reference/gpu_details.md)
    shows an available GPU

5.  **Round-trip**: `tbl_gpu(mtcars) |> filter(mpg > 20) |> collect()`
    returns correct results

## See also

[`check_deps()`](https://bbtheo.github.io/cuplyr/reference/check_deps.md)
for pre-install dependency checks,
[`diagnostics()`](https://bbtheo.github.io/cuplyr/reference/diagnostics.md)
for full system diagnostics

## Examples

``` r
result <- verify_installation()
#> Checking package load... OK 
#> Checking GPU binding... OK (CUPLYR_BINDING: /home/theo/cuplr/inst/binding/cuplyr.so)
#> Checking libcudf version... OK (26.10.2)
#> Checking GPU access... OK (NVIDIA GeForce RTX 5070)
#> Running round-trip test... OK (0.01s)
#> -------------------------------------------------- 
#> cuplyr is working correctly! 
#> GPU: NVIDIA GeForce RTX 5070
if (result$ok) {
  message("cuplyr is working!")
}
#> cuplyr is working!
```
