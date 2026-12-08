# Is `by` one of the three spellings dplyr treats as a cross join?

Mirrors dplyr's internal `is_cross_by()`:
[`character()`](https://rdrr.io/r/base/character.html), a named
`character(0)`, or `list(x = character(), y = character())`.

## Usage

``` r
is_cross_by(by)
```
