# Output schema of a query plan (deprecated)

`infer_schema()` was deprecated in cuplyr 0.3.0. It reads a table's
internal query plan, which was not meant for users. To see a table's
columns and types use [`names()`](https://rdrr.io/r/base/names.html) or
[`dplyr::tbl_vars()`](https://dplyr.tidyverse.org/reference/tbl_vars.html),
and [`glimpse()`](https://pillar.r-lib.org/reference/glimpse.html) or
[`print()`](https://rdrr.io/r/base/print.html).

## Usage

``` r
infer_schema(node)
```

## Arguments

- node:

  A node of a table's internal query plan.

## Value

A list with the plan's output column `names` and `types`.
