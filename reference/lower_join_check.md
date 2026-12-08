# Run a join's check on the unfiltered inputs' keys

First a precheck that can only conclude "nothing to report". A
multiplicity violation: an x row matches several y rows only if y's key
values are not distinct, and a y row matches several x rows only if x's
are not (equi join, so a count of distinct keys against the row count
decides it without any join). NA and NaN keys count as equal, which can
only report a duplicate that vctrs would not see, and that goes to the
exact check. `unmatched = "error"`: an anti join of x's keys against y's
(x side) or of y's against x's (y side, only for `multiple = "all"`:
with first/last/any a y row can be left over while it has an x match)
that returns no row leaves nothing unmatched. The anti join matches keys
the way the join itself does (the same C++ key views, `na_matches`
included), so it never calls a row matched that the exact check would
call unmatched. A key pair of two types (`by$key_casts`) is prechecked
on the values the join compares: each side's key table is cast to the
pairs' common types first (`cast_join_key_side()`, as
[`apply_join_key_casts()`](https://bbtheo.github.io/cuplyr/reference/apply_join_key_casts.md)
does for the join). A cast need not keep distinct values distinct (a
Date outside a date-time's range is NA, \#233), so the uncast keys would
not do. Anything the precheck can't rule out (a duplicate key, an
unmatched row, a non-equi or rolling join, an all-NA logical key whose
values decide its cast, one key column in two pairs next to a cast) runs
the same join on the key-only inputs with the user's
`relationship`/`unmatched` through
[`lower_join_sides()`](https://bbtheo.github.io/cuplyr/reference/lower_join_sides.md),
whose
[`check_join_cardinality()`](https://bbtheo.github.io/cuplyr/reference/check_join_cardinality.md)
raises dplyr's condition (relationship before unmatched, x side before y
side); its result is discarded.

## Usage

``` r
lower_join_check(ast, check, ptrs, fallback)
```

## Arguments

- ptrs:

  The tables of the inputs without a check plan

- fallback:

  The pointer each side's leaves fall back to
