# `unmatched = "error"`, y-side: "Each row of y must be matched by x"

Mirrors dplyr's internal `rethrow_error_join_matches_remaining()`
exactly.

## Usage

``` r
abort_join_matches_remaining(right_unmatched)
```
