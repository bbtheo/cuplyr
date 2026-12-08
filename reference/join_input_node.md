# Build one side of a join's AST

Like
[`input_node()`](https://bbtheo.github.io/cuplyr/reference/input_node.md),
but a lazy table with nothing pending gets a source that carries
`tbl$ptr`
([`input_node()`](https://bbtheo.github.io/cuplyr/reference/input_node.md)
deliberately leaves it unset and relies on
[`lower_and_execute()`](https://bbtheo.github.io/cuplyr/reference/lower_and_execute.md)'s
single `source_ptr` argument as a fallback, filled in later by
[`compute()`](https://dplyr.tidyverse.org/reference/compute.html)/[`collect()`](https://dplyr.tidyverse.org/reference/compute.html)).
A join has *two* independent input trees, so that single fallback can't
serve both:
[`push_join()`](https://bbtheo.github.io/cuplyr/reference/push_join.md)
records each side's pointer on the join node (`left_ptr`/`right_ptr`)
and
[`lower_join()`](https://bbtheo.github.io/cuplyr/reference/lower_join.md)
lowers the side with it as the fallback. A table with pending steps
gives its plan as it is, the same object every time, so a table joined
with itself is one plan that appears twice (R/plan-share.R runs it
once). `tbl$ptr` is always a valid pointer to that side's own (possibly
stale, pre-pending-ops) base table:
[`push_op()`](https://bbtheo.github.io/cuplyr/reference/push_op.md)
carries it forward unchanged across lazy operations, only
[`compute()`](https://dplyr.tidyverse.org/reference/compute.html)/[`collect()`](https://dplyr.tidyverse.org/reference/compute.html)
ever replace it.

## Usage

``` r
join_input_node(tbl)
```

## Arguments

- tbl:

  A `tbl_gpu` object (one side of a join)

## Value

An `ast_node`: `tbl$lazy_ops`, or a new source holding `tbl$ptr`
