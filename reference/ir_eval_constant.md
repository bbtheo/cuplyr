# Evaluate a raw (unparsed) expression as a constant in `env`

dplyr's data mask reads a column before an environment variable of the
same name, so an expression that reads a column of `schema`
(`expr_has_column_ref()`) is not a constant: `ok = FALSE`, unevaluated.
The rest is evaluated against an empty data mask, so `.env$x` reads
`env` and anything else that `env` cannot resolve raises an ordinary R
error, caught here and reported as `ok = FALSE` rather than propagating.
An integer64 value is `ok = FALSE`, and so, unevaluated, is a call that
reaches the data mask by name (`expr_reaches_mask()`).

## Usage

``` r
ir_eval_constant(raw_expr, env, schema, allow_int64 = FALSE)
```

## Arguments

- raw_expr:

  A language object (not a quosure)

- env:

  The environment to evaluate against

- schema:

  The running schema: an argument that reads one of its columns is not a
  constant (`ok = FALSE`)

- allow_int64:

  Keep an integer64 value instead of declining it

## Value

`list(ok = <logical>, value = <the evaluated R value, or NULL>)`
