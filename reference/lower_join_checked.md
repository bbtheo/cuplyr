# Lower a join whose filters were pushed into its inputs (#112)

dplyr checks a join's `relationship` (the many-to-many warning of the
default included) and `unmatched = "error"` on the key columns of the
inputs it is given, before any filter above the join runs. The optimizer
moved such a filter into the inputs and left the user's checks in
`ast$check` (`left` / `right`: the key-only plan of an input that
received predicates, `NULL` for one that did not; `relationship`,
`unmatched`). In dplyr's order: each input without a check plan is
lowered (x, then y; the join reuses it), the check runs on the
unfiltered keys, then the filtered inputs are lowered and joined. The
node's own `relationship`/`unmatched` check nothing any more.

## Usage

``` r
lower_join_checked(ast, check, source_ptr)
```
