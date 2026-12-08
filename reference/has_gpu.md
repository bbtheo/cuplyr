# Check GPU availability

Tests whether a CUDA-capable GPU is available and accessible. This
function is useful for conditional code that should only run when GPU
acceleration is possible.

## Usage

``` r
has_gpu()
```

## Value

`TRUE` if a GPU is available and CUDA is properly configured, `FALSE`
otherwise (also when a device is found but its memory can't be queried:
a GPU you can't use counts as no GPU, and
[`gpu_details()`](https://bbtheo.github.io/cuplyr/reference/gpu_details.md)
says why). Returns `FALSE` (not an error) if CUDA libraries are not
found.

## Details

This function checks:

1.  CUDA driver is loaded

2.  At least one CUDA device is present

3.  Device is accessible: its memory can be queried (this fails when
    another process has it in exclusive mode, or it is busy or out of
    memory)

### Testing switch

Setting the environment variable `CUPLYR_DISABLE_GPU` to `"true"` or
`"1"` (case-insensitive) makes `has_gpu()` return `FALSE` without asking
the device or loading the GPU backend, makes
[`gpu_details()`](https://bbtheo.github.io/cuplyr/reference/gpu_details.md)
and
[`show_gpu()`](https://bbtheo.github.io/cuplyr/reference/show_gpu.md)
report no GPU, and makes the backend, when something else loads it, skip
the device query and the memory resource set-up. Any other value, or
leaving it unset, leaves the check on. The variable is read on every
call. It exists to test code, examples and vignettes as they run where
no GPU is present. It changes what cuplyr reports and skips the set-up;
it does not stop GPU code that you call directly.

### The GPU backend

Loading cuplyr loads no native code. The first call that needs the GPU
(`has_gpu()` is one, unless the switch above is on) loads the backend;
see
[`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
for which binding it uses and what each failure says. When the backend
is not installed or can't be loaded, `has_gpu()` returns `FALSE` and
raises no error and prints nothing; it loads nothing when nothing is
installed. After a runtime is installed with
[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
the next call finds it, without restarting R.

## See also

[`gpu_details`](https://bbtheo.github.io/cuplyr/reference/gpu_details.md)
for detailed GPU information,
[`show_gpu`](https://bbtheo.github.io/cuplyr/reference/show_gpu.md) for
formatted GPU info display

## Examples

``` r
if (has_gpu()) {
  message("GPU acceleration available!")
  gpu_df <- tbl_gpu(mtcars)
} else {
  message("No GPU found, using CPU")
}
#> GPU acceleration available!
```
