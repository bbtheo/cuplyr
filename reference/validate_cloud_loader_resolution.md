# Validate cloud runtime loader resolution after install

Confirms cuplyr.so RUNPATH includes conda lib and that ldd resolves
libstdc++.so.6 from the conda prefix (not system path).

## Usage

``` r
validate_cloud_loader_resolution(conda_prefix, verbose = FALSE, lib = NULL)
```

## Arguments

- conda_prefix:

  RAPIDS/conda prefix.

- verbose:

  Logical; print pass details.

- lib:

  The library the package was just installed into; the binding checked
  is the one in it, never one of an older install elsewhere.
