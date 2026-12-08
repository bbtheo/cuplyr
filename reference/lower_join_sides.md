# Lower a join node from its lowered inputs

The join itself, given the two input tables (`ast$left`/`ast$right` are
read for their schemas only).

## Usage

``` r
lower_join_sides(ast, left_ptr, right_ptr)
```
