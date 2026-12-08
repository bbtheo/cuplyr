# Find installed cuplyr shared object path

The binding a cuplyr install carries is
`<library>/cuplyr/binding/cuplyr.so` (`libs/cuplyr.so` in an install
from before the binding moved out of the package's compiled code, which
is only a fallback).

## Usage

``` r
find_installed_cuplyr_so(lib = NULL)
```

## Arguments

- lib:

  The library to look in (the one `R CMD INSTALL` wrote to). `NULL`
  looks at the loaded package's install, then each of
  [`.libPaths()`](https://rdrr.io/r/base/libPaths.html).

## Value

Path to installed cuplyr shared object, or NULL if not found.
