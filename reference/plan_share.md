# Find the subtrees a plan uses more than once and cut them out

A table a user joins twice is one plan object that two places of the
plan hold
([`join_input_node()`](https://bbtheo.github.io/cuplyr/reference/join_input_node.md)
gives a side's plan as the table holds it), while two pipelines written
separately are two objects, as in dplyr. So "the same step" is the same
object and nothing is compared by content. The plan is walked as a DAG
carrying the pointer its leaves fall back to (`fallback` at the root; a
join side's recorded `left_ptr`/`right_ptr` below a join, when it has
one); a node is named by its address and its fallback's, and one reached
through two or more parent edges is shared. Its children are walked on
the first visit only.

## Usage

``` r
plan_share(ops, fallback = NULL, exclude = character())
```

## Arguments

- ops:

  The plan (an AST node)

- fallback:

  The pointer the plan's lowering starts with (`x$ptr`)

- exclude:

  Keys (`keys` of an earlier result) of nodes not to share: each of
  their occurrences stays in the plan and runs on its own

## Value

`NULL` when nothing is shared. Otherwise
`list(main, defs, fallbacks, keys)`: the plan with each shared node
replaced by a stub source (`shared = <id>`, holding the node's schema),
the shared nodes' own plans (themselves cut) in consumer order, a
definition before the ones it uses; the fallback pointer each definition
is lowered with (`defs[[id]]`, `fallbacks[[id]]`); and the key naming
each shared node.
