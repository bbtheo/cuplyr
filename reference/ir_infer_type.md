# Infer the GPU output type of an IR node

Recurses; for arithmetic call nodes this delegates to the existing
[`infer_mutate_output_type()`](https://bbtheo.github.io/cuplyr/reference/infer_mutate_output_type.md)
unchanged, so its rules (and its pinned DICTIONARY32/TIMESTAMP\_\* error
messages) apply verbatim. A STRING operand of arithmetic or a math
function never gets there: it signals `cuplyr_type_needs_cpu` first
(ir_check_type_operands(), \#115). Every other op class is resolved via
its
[ir_call_registry](https://bbtheo.github.io/cuplyr/reference/ir_call_registry.md)
entry's `type` function.

## Usage

``` r
ir_infer_type(ir, schema)
```

## Arguments

- ir:

  An IR node

- schema:

  List with `names`/`types` to resolve column types against

## Value

GPU type string
