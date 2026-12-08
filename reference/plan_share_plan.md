# Cut and optimize a plan that uses a subtree more than once

[`plan_share()`](https://bbtheo.github.io/cuplyr/reference/plan_share.md)
and
[`plan_share_optimize()`](https://bbtheo.github.io/cuplyr/reference/plan_share_optimize.md),
with one exception: a shared parquet scan that every one of its uses
filters (a filter directly on its stub, or on the select on the stub, in
the optimized plans) with a filter the reader takes predicates of is not
shared. Each use then reads the file with its own predicates pushed into
the read, as it did before plans were shared; one read without
predicates would bring every row to the device. When any use reads the
scan unfiltered (or with a filter the reader can't take, or with the
pushdown off), one read serves them all (never more rows than that use
reads alone). So does a scan whose read may round a value
(`scan_read_may_signal()` of the optimized definition's scan, which
reads the columns every use needs): each read would warn.

## Usage

``` r
plan_share_plan(ops, fallback = NULL)
```

## Arguments

- ops:

  The plan (an AST node)

- fallback:

  The pointer the plan's lowering starts with (`x$ptr`)

## Value

`NULL` when nothing is shared (optimize `ops` as usual), else
[`plan_share_optimize()`](https://bbtheo.github.io/cuplyr/reference/plan_share_optimize.md)'s
result
