# Create a source AST node (leaf node)

Create a source AST node (leaf node)

## Usage

``` r
ast_source(
  schema,
  source_ptr = NULL,
  scan = NULL,
  origin = NULL,
  shared = NULL
)
```

## Arguments

- schema:

  List with names and types vectors

- source_ptr:

  External pointer to the table the plan starts from

- scan:

  A parquet scan record
  ([`read_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md)),
  or NULL

- origin:

  The CPU step that produced the table (`plan_origin()`, R/plan-text.R:
  plain text only), or NULL. Read only by
  [`explain()`](https://dplyr.tidyverse.org/reference/explain.html) and
  [`show_query()`](https://dplyr.tidyverse.org/reference/explain.html).

- shared:

  The id of a plan the run lowers once and reads from every place that
  uses it
  ([`plan_share()`](https://bbtheo.github.io/cuplyr/reference/plan_share.md),
  R/plan-share.R), or NULL. The node is a stub holding that plan's
  schema.

## Value

An ast_source node
