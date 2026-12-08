# Optimize a cut plan and its shared definitions

The main plan as usual; then each definition in consumer order, told
what its occurrences read of it: the union of the pruning selects on its
stub over the optimized main plan and the definitions optimized so far
(the barrier rule of
[`optimize_with_barriers()`](https://bbtheo.github.io/cuplyr/reference/optimize_with_barriers.md),
over all occurrences). A stub used without such a select means every
column.

## Usage

``` r
plan_share_optimize(shared)
```

## Arguments

- shared:

  [`plan_share()`](https://bbtheo.github.io/cuplyr/reference/plan_share.md)'s
  result

## Value

`list(main, defs, fallbacks)`: the first two optimized
