# Parse `paste0(..., collapse = NULL, recycle0 = FALSE)` / `paste(..., sep = " ", collapse = NULL, recycle0 = FALSE)`

`collapse=` (reduce-to-one-string) is not supported – a non-NULL one
falls back. Arguments after `...` match by exact name only, so the only
named controls are `collapse` and `recycle0` (both functions) and `sep`
([`paste()`](https://rdrr.io/r/base/paste.html) only). Every other named
argument, including a `sep =` given to
[`paste0()`](https://rdrr.io/r/base/paste.html), is a value pasted in
argument order (`paste0("a", "b", sep = "-")` is `"ab-"`);
[`paste0()`](https://rdrr.io/r/base/paste.html)'s separator is always
`""`. A `sep` must be a constant string, and one that names a column
falls back (R reads the column before an environment variable of that
name). `recycle0` is ignored when it evaluates to `FALSE` (written or
held in a variable) and otherwise falls back, where R gives the result
or the error. Every value must resolve to a STRING-typed IR node – ANY
non-STRING value (numeric, logical, ...) falls back rather than
replicating R's
[`as.character()`](https://rdrr.io/r/base/character.html) formatting
rules (verified empirically: `paste0("x", 4)` is `"x4"`, NOT `"x4.0"` –
faithfully reproducing
[`as.character()`](https://rdrr.io/r/base/character.html)'s
numeric-formatting edge cases for every type is explicitly out of
scope). The lowered `ir_call("paste_cols", ...)` node's LAST argument is
always a STRING literal carrying the separator (never a per-row value) –
`apply_handler()`'s `narep = "NA"` reproduces R's own "a genuine NA
argument becomes the literal two-character string `\"NA\"`" behavior
(verified: `paste0("a", NA, "b")` is `"aNAb"`, not `NA`). A single value
is padded with an empty-string literal and the `""` separator (cuDF's
concatenate needs two columns), which gives the value with NA as `"NA"`.

## Usage

``` r
ir_parse_paste_call(expr, env, schema, fn_name)
```
