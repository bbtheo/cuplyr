# Diagnose dynamic linker configuration for cuplyr (deprecated)

**\[deprecated\]**

`diagnose_loader()` is deprecated as of cuplyr 0.3.0 and will be removed
in 0.4.0. Use
[`cuplyr_backend_info()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
to see which GPU binding is loaded and why one is not, and
[`cuplyr_runtime_audit()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_backend_info.md)
to check the managed runtime.

## Usage

``` r
diagnose_loader(verbose = FALSE)
```

## Arguments

- verbose:

  If TRUE, print full ldd output.

## Value

Invisibly returns a list with diagnostic results.

## Details

It prints how the cuplyr shared library will resolve its dependencies
(libstdc++, libcudf, libcuda), but it only looks at a binding inside an
installed package. It does not see a source build, the managed runtime
that
[`cuplyr_install()`](https://bbtheo.github.io/cuplyr/reference/cuplyr_install.md)
downloads, or a binding named by `CUPLYR_BINDING`.

## Examples

``` r
if (FALSE) { # \dontrun{
diagnose_loader()
} # }
```
