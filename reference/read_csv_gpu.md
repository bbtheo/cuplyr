# Read a CSV file straight onto the GPU

`read_csv_gpu()` parses a CSV file on the GPU with libcudf and, for most
well-formed files, gives the result readr's `read_csv()` gives: the same
column types, the same missing values, the same values (what differs,
and how a file that is not well-formed reads, is listed under
"Differences from readr"). Like
[`tbl_gpu()`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md) it
respects the execution mode: a lazy table (the default) holds a *scan*
that reads the file when the plan runs, so a later
[`select()`](https://dplyr.tidyverse.org/reference/select.html) or
[`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
reads only the columns it uses; an eager one reads it now.

## Usage

``` r
read_csv_gpu(
  path,
  columns = NULL,
  col_types = NULL,
  col_names = TRUE,
  delim = ",",
  quote = "\"",
  na = c("", "NA"),
  skip = 0,
  n_max = Inf,
  decimal_mark = ".",
  guess_max = min(1000, n_max),
  lazy = NULL
)
```

## Arguments

- path:

  One CSV file. (libcudf reads one source at a time; read several files
  one by one and combine them with
  [`bind_rows()`](https://bbtheo.github.io/cuplyr/reference/bind_rows.md).)

- columns:

  Optional character vector (not empty): read only these columns,
  returned in this order, as readr's `col_select` does. Columns not read
  are never parsed or guessed.

- col_types:

  `NULL` (guess every column), or a named character vector or list of R
  type names for some of the columns: `"logical"`, `"integer"`,
  `"double"` (`"numeric"` is accepted too), `"character"`, `"Date"`,
  `"POSIXct"` and `"integer64"`. The names are the file's column names;
  the other columns are guessed. There is no factor type: a CSV column
  of text reads as `character`, as in readr.

- col_names:

  `TRUE` (the first line after `skip` names the columns), `FALSE` (no
  header: the columns are `X1`, `X2`, ...) or a character vector of
  names (the first line is data).

- delim:

  The field delimiter, one character.

- quote:

  The quote character, one character, or `""` for none. A quote inside a
  quoted field is written twice.

- na:

  Character vector of strings that are missing values. A field equal to
  one of them (after the spaces around it are trimmed, quoted or not) is
  `NA`. libcudf's own list (`"NULL"`, `"n/a"`, ...) is not used.

- skip:

  Lines to skip before the header (or the first row). A quoted field
  with a line end in it is one line.

- n_max:

  Most data rows to read (not counting the header), `Inf` for all. With
  `col_names = FALSE`, `n_max = 0` gives a table with no columns and no
  rows, as in readr; with a header or given names it gives the named
  columns.

- decimal_mark:

  The decimal mark of the numbers: `"."` or `","`.

- guess_max:

  Number of rows the column types are guessed from, as in readr: up to
  this many rows spread over the file (rows 1, 1 + k, 1 + 2k, ... and
  always the last one), not the first rows.

- lazy:

  `TRUE`, `FALSE`, or `NULL` for the session default, as in
  [`tbl_gpu()`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md).

## Value

A `tbl_gpu`.

## Details

### Types

Columns are guessed as in readr (vroom 1.7): a column whose values are
all `T`, `F`, `TRUE`, `FALSE`, `true`, `false`, `True` or `False` is
`logical`; one that holds only numbers is `double` (whole numbers are
doubles too: use `col_types` for `integer` or `integer64`; a leading
zero that is not followed by the decimal mark, as in `007`, is not a
number); `YYYY-MM-DD` and `YYYY/MM/DD` are `Date`; ISO 8601 date-times
are `POSIXct` in UTC (`T` or a space between date and time, optional
seconds and fraction, `Z` or an offset that is applied: `10:00+02:00` is
08:00 UTC); a column with no value at all is `logical`; anything else is
`character`. A value further down the file that is not of the guessed
type is `NA`, with a warning of class `cuplyr_warning_csv_parse`. An
`integer` column is read as a 64-bit integer first and a whole number
outside R's integer range (`-2147483647` to `2147483647`) is `NA` with
that warning; `integer64` columns are exact.

Doubles are parsed with the arithmetic of readr's parser, so they have
the same bits as readr's, which for numbers written with 16 or 17 digits
is not always the nearest double.

The types are decided when `read_csv_gpu()` is called, by parsing the
file once (as text, the columns that `col_types` does not declare) to
find the rows readr samples. When `col_types` declares every column that
is read, only the header is read then and nothing else until the plan
runs. The plan reads the file again every time it runs, with the types
that were decided.

### Differences from readr

- One file only, not a vector of files or a URL. A compressed file
  (gzip, zip, bzip2, xz or zstd) is an error: decompress it first.

- `col_types` takes R type names, not
  [`readr::cols()`](https://readr.tidyverse.org/reference/cols.html);
  there is no `factor`, `time` (hms), `number` or `skip` type, and no
  `col_guess()` per column (leave a column out of `col_types` to guess
  it).

- A column that readr guesses as `number` (digits with grouping marks
  such as `1,000`) or as `time` (`10:00:00`, an `hms`) is `character`
  here. Compact ISO 8601 date-times without separators
  (`20200101T100000`) are `character` too; with `col_types = "POSIXct"`
  they are `NA`.

- A date-time offset is applied, as in readr; a fraction of a second is
  cut at microseconds, which is what a GPU `POSIXct` holds.

- An `integer64` text of more than 19 digits (past 64 bits) is `NA`;
  readr's parser wraps it around to some other number.

- `trim_ws`, `escape_backslash`, `comment`, `skip_empty_rows` and
  `locale` have no argument: spaces and tabs around a field are always
  trimmed (a quoted field too), backslash escapes and comments are not
  read, blank lines are skipped, and `decimal_mark` is the one locale
  setting. `delim` and `quote` must be one byte.

- `read_csv_gpu()` has no `name_repair`: duplicate and empty names are
  made unique as readr does (`a...1`, `a...2`, `...3`, with its
  message).

- A field a row doesn't have (the row has too few) reads as an empty
  one, as in readr: `NA` with the default `na`, and `""` in a text
  column when `na` lacks `""`. As in readr too, the file's last line,
  when no line end follows it, is not a row if it has too few fields. A
  row with too many: readr puts the rest of the line, delimiters
  included, in the last column and warns; here the extra fields are
  dropped and nothing is said.

- A file with no row at all (empty, or only blank lines, or nothing
  after `skip`) is an error of class `cuplyr_error_csv_invalid`; readr
  gives a table with no rows and no columns.

- A line of only spaces or tabs is skipped, like a blank line, as in
  readr, whatever the delimiter (a line of only tabs in a tab-delimited
  file too), and a line with a delimiter in it, such as ` ,`, is a row
  of `NA`, as in readr. Which rows a read returns never depends on the
  columns it reads. What differs: a line that is only a quoted empty or
  blank text (`""`, `" "`) is skipped in a file of several columns, and
  `" "` in a file of one column (readr reads a row of `NA`). Whether a
  line ends in CR LF is taken from the header's line end, so in a file
  that mixes line ends an empty line or a line of spaces ending in CR LF
  under a header ending in LF is a row of `NA` (readr skips it), and a
  line ` ,` ending in LF under a header ending in CR LF is skipped.

- A quote opens a quoted field only as the first byte of a field, as in
  readr's data rows and libcudf (`5" pipe` is plain text). In the
  header, or a line `skip` skips, readr takes any quote as the start of
  a quoted field that runs to the next one (to the end of the file if
  none follows: a header with `len 5" pipe` in it makes the rest of the
  file the header); here a quote there is plain text as well. Spaces
  before a quoted field and after its closing quote are dropped and the
  quotes taken off, as readr does, but a delimiter or a line end inside
  a field that starts after a space ends the field or the record: put
  the quote first. A lone quote between spaces (a ditto mark,
  `socks, "`) is an empty field, so `NA`, as in readr.

- Quotes inside a value are kept, as in readr:
  [`write.csv()`](https://rdrr.io/r/utils/write.table.html) and
  [`readr::write_csv()`](https://readr.tidyverse.org/reference/write_delim.html)
  write the value `"to be" or not "to be" ` as
  `"""to be"" or not ""to be"" "`, which reads as readr reads it,
  `"to be" or not "to be"` (the trailing space trimmed). Two cases
  differ. A value that begins and ends with a quote, has a space or tab
  before the first quote or after the last, and has no single quote
  between those two (doubled ones, or none) loses those two quotes, and
  a doubled quote between them is one: the value `"Yes" `, written
  `"""Yes"" "`, reads as `Yes` (readr's is `"Yes"`). libcudf hands it
  over as `"Yes"`, which is how a quoted field with a space outside its
  quotes looks too. And a field with spaces outside its quotes and a
  single quote inside them, such as ` "x"y"` (not well-formed: a quote
  inside a quoted field is doubled), keeps all its quotes and reads as
  `"x"y"`; readr's is `xy`.

- A file whose last byte is a quote that opens a field (`2,"`, a file
  cut short) is an error of class `cuplyr_error_csv_invalid`; readr
  reads that field as `NA`.

- A lazy table does not use a reader filter: libcudf's CSV reader has
  none, so a
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html) runs
  on the GPU after the read. Column pruning does reach the reader.

- The [`print()`](https://rdrr.io/r/base/print.html) and
  [`glimpse()`](https://pillar.r-lib.org/reference/glimpse.html) of a
  lazy table over a file of at most 128 MB read its first rows, and do
  not know its row count (`??`); a larger file prints its columns only.
  [`dim()`](https://rdrr.io/r/base/dim.html) of a lazy table reads one
  column of the file (a text one if it has one), and the ones that tell
  a blank line from a row: the first two (three when lines end in CR
  LF), and with a space or tab delimiter the others, a batch at a time,
  while a line might still be blank; and the last column when the file
  doesn't end in a line end.

### If the file changes

A lazy table remembers the column names and types the file had when
`read_csv_gpu()` was called. If the names are different when the plan
runs, the read stops with an error of class
`cuplyr_error_csv_schema_changed`. If only the data changed the new data
is read, with the old types (a value that no longer fits is `NA`).

### Errors

All errors have class `cuplyr_error_csv`, and a more specific one that
names the file: `cuplyr_error_csv_not_found`, `_unknown_column`
(`columns` or `col_types` names a column the file doesn't have),
`_schema_changed` and `_invalid` (libcudf could not read the file). A
wrong argument is a plain `cuplyr_error_csv`. Running out of GPU memory
is `cuplyr_error_gpu_oom`; a sticky CUDA error (restart R; see
[`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)) is
`cuplyr_error_gpu_fatal`.

## See also

[`read_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md),
[`tbl_gpu()`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md),
[`collect.tbl_gpu()`](https://bbtheo.github.io/cuplyr/reference/collect.tbl_gpu.md)

## Examples

``` r
library(dplyr)
path <- tempfile(fileext = ".csv")
write.csv(mtcars, path, row.names = FALSE)
read_csv_gpu(path, col_types = c(cyl = "integer")) |>
  filter(mpg > 25) |>
  collect()
#> # A tibble: 6 × 11
#>     mpg   cyl  disp    hp  drat    wt  qsec    vs    am  gear  carb
#>   <dbl> <int> <dbl> <dbl> <dbl> <dbl> <dbl> <dbl> <dbl> <dbl> <dbl>
#> 1  32.4     4  78.7    66  4.08  2.2   19.5     1     1     4     1
#> 2  30.4     4  75.7    52  4.93  1.62  18.5     1     1     4     2
#> 3  33.9     4  71.1    65  4.22  1.84  19.9     1     1     4     1
#> 4  27.3     4  79      66  4.08  1.94  18.9     1     1     4     1
#> 5  26       4 120.     91  4.43  2.14  16.7     0     1     5     2
#> 6  30.4     4  95.1   113  3.77  1.51  16.9     1     1     5     2
unlink(path)
```
