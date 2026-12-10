# cuplyr architecture reference

Deep reference for agents that read or change cuplyr's code (PM, coder,
reviewer). Process rules and commands live in `.claude/CLAUDE.md`; this file
is only about how the code works. When it disagrees with the code, the code
wins -- and fix this file in the same change.


## Quick Reference

### Core Data Structures
```r
# tbl_gpu structure (R/tbl-gpu.R)
list(
  ptr = <externalptr>,           # XPtr to cudf::table
  schema = list(
    names = c("col1", "col2"),   # column names
    types = c("FLOAT64", "INT32"), # GPU type strings
    # optional metadata: factor_levels (factor labels), tz (POSIXct zones)
  ),
  groups = c("col1"),            # group_by columns (can be empty)
  exec_mode = "lazy",            # "lazy" (default, F80) or "eager"
  lazy_ops = list()              # AST for lazy evaluation
  # rowwise = TRUE               # ONLY on a rowwise table (F49); `groups` then holds
  #                              # the rowwise vars -- see "Rowwise tables" below
  # origin = list(...)           # ONLY on a lazy result of a CPU step (#10): plain text
  #                              # history for explain(), see "Plan text (#10)" below
  # col_attrs = list(...)        # ONLY when a column has element names, extra attributes
  #                              # or is a one-column matrix (#21): "Column names and attributes"
)
```

### Type Mappings
| R Type | GPU Type (schema/logical) | Notes |
|--------|----------|-------|
| logical | BOOL8 | |
| integer | INT32 | |
| double | FLOAT64 | |
| character | STRING | |
| Date | TIMESTAMP_DAYS | |
| POSIXct | TIMESTAMP_MICROSECONDS | |
| factor | DICTIONARY32 (physical: INT32) | codes only, 1-based, `schema$factor_levels` holds labels |
| integer64 | INT64 | exact (`gpu_type_from_r()`); collected as `bit64::integer64`, a double with a warning past 2^53 when bit64 is absent |

#### Collecting every libcudf type (F105)

`collect_column()` (`inst/binding/src/transfer_io.cpp`, behind `gpu_collect()`, `gpu_head()`,
`gpu_collect_slice()`) is the one GPU -> R mapping; F85 (parquet) reuses it.
Static by type: INT8/16, UINT8/16 -> integer; UINT32 -> double; INT64/UINT64 ->
integer64 bits (`int64_columns_to_r()` makes a double without bit64);
TIMESTAMP_S/MS/NS -> POSIXct (UTC); DURATION_DAYS -> difftime days, other
DURATION_* -> difftime secs; DECIMAL* -> the nearest double; a DICTIONARY32 with
string keys -> factor (a real dictionary, unlike a cuplyr factor, which is INT32
+ `schema$factor_levels`). Nothing is ever returned as silent NA. C++ never
raises: it returns NULL for a column R cannot hold (LIST, STRUCT, UINT64 past
INT64_MAX, DECIMAL past the double range, non-string dictionary keys) and sets
the `cuplyr_unholdable` / `cuplyr_lossy` attributes on the column list;
`raise_collect_issues()` (`R/collect.R`) turns them into
`cuplyr_error_unsupported_gpu_type` / one `cuplyr_warning_collect_precision`
naming all the columns. Previews read the NULL as a placeholder and never raise.
`pull()` and `$` collect only the column they return. `schema_type_abbr()`
labels are `vec_ptype_abbr()` of the collected column. Test hook:
`gpu_test_make_column()` (`inst/binding/src/test_fixture_column.cpp`); its types
`STRING_NULL_BYTES` and `DICTIONARY32_NULL_INDEX_MAX` keep bytes (a NUL among
them) under null string rows and an INT32_MAX index under null dictionary rows,
which collect must never read.

#### Transfers (#8)

`tbl_gpu()` and `collect()` move column data through a bounded pool of pinned host
buffers (`inst/binding/src/transfer_staging.cpp`): up to 4 buffers of `chunk_bytes` (default
4 MiB, so at most 16 MiB pinned, plus 16 bytes of slack per buffer that
`pinned_bytes` counts; `gpu_transfer_set_chunk_bytes()` takes 4096 bytes
to 64 MiB), allocated lazily, one CUDA event per buffer, and ONE private
non-blocking stream. The GPU has one copy engine per direction, so what overlaps is
the host fill/convert of chunk k+1 with the DMA of chunk k. A column is never
pinned whole, and a transfer of at most `min(64 KiB, chunk_bytes)` (a `%in%` set, a
literal, factor levels) takes a plain synchronous copy and never creates the pool.
The pool is a heap singleton, never destroyed by a static destructor (CUDA may be gone
at exit); `.onUnload` calls `gpu_transfer_release_staging()` because a library copy
is never really unloaded (see `inst/binding/src/memory_resource.cpp`).

The pool may be smaller than four buffers: a pinned allocation that fails stops
growth (`grow_failed`, until the pool is released), and
`gpu_transfer_set_max_buffers(n)` (test hook, 1 to 4; frees the pool) caps it on
purpose. A transfer never fails for that: `download_chunks()` runs with the
buffers it got (depth = what `pool_try_acquire()` handed out), and an `UploadSink`
that finds every buffer held (a strings upload fills a characters and an offsets
sink at once) fills its chunk in pageable memory and copies it synchronously on the
default stream, as the small-transfer bypass does. With no buffer at all (the
first pinned allocation failed, or the pool's stream or fence couldn't be made:
`pool_get()` returns nullptr and `g_pool_failed` holds until `release()`), every
chunk goes that pageable way, `download_chunks()` through `download_pageable()`:
slower, same result, 0 buffers and 0 pinned bytes. The failed call's CUDA error is
cleared (libcudf links its own static cudart, so only cuplyr's code could read
it). The test hook `gpu_transfer_simulate_failure("pinned" | "stream" | "none")`
makes the pool fail that way ("pinned" asks `cudaHostAlloc` for 2^62 bytes, a
real failure), and `gpu_transfer_take_cuda_error()` reads and clears the
runtime's last error; `test-transfer-staging-limits.R` uses both. Every chunk
handed to a consumer has 16 readable zero bytes after it (`download_chunks()`
writes them), which is what the string cache's two-load key relies on.

Stream-ordering invariant: device buffers are allocated and consumed on
`cudf::get_default_stream()`; the transfer stream waits on an event recorded there
before it touches a device buffer (`UploadSink` constructor, `download_chunks()`),
the default stream waits on an event from the transfer stream when an upload ends
(`UploadScope::finish()`), and no transfer is in flight when control returns to R: each
column's operation ends with `cudaStreamSynchronize`, `UploadScope`'s destructor
does the same on the exception path (declared after the device buffers, so it runs
first), and every operation starts with a synchronize and clears the buffer
`busy` flags, so a longjmp that skipped a destructor cannot let a buffer be reused
mid-copy. Nothing from libcudf runs on the transfer stream. The pool is
single-threaded like the R API.

#### Parquet scans (F85)

`read_parquet_gpu()` (`R/io.R`, `inst/binding/src/io_parquet.cpp`) reads with libcudf's reader.
A lazy read is `new_tbl_gpu(ptr = NULL, lazy_ops = ast_source(schema, scan = ))`:
the `scan` field exists only on such a source (`format`, `paths`, `file_names` /
`file_types` = the reader's columns before normalising = the fingerprint, `nrow`,
`columns` (NULL = all), `predicates` (the pushed conjuncts, see below), `meta`).
`lower_and_execute()`'s `"source"` case calls `lower_scan()`, which probes the
footers again, compares them with the fingerprint (`cuplyr_error_parquet_schema_changed`),
reads and normalises. Several files are compared with each other when opened
(`cuplyr_error_parquet_schema_mismatch` naming the file that differs); libcudf is stricter, it
compares the footers' schemas element by element (type annotations included: DuckDB sets
`converted_type = INT_32` where arrow sets none), so files whose columns agree can still fail
at the read, and `parquet_cpp_error()` maps its "All sources must have the same schema" to the
same class, naming the files. The reader's type -> the R-facing type is `parquet_type_map()`
(FLOAT32/UINT32/DECIMAL -> FLOAT64, INT8/16/UINT8/16 -> INT32, UINT64 -> INT64 after a
max check, s/ms/ns timestamps -> microseconds, a STRING with `cuplyr.levels.<col>` in the
footer -> codes + `factor_levels`). The schema carries only mapped types, so no verb sees
a new type; a real DICTIONARY32 never comes back from the reader (it is refused as
unsupported). An INT32/INT64 file value equal to INT_MIN/INT64_MIN (R's and bit64's NA) is
nulled at read (`null_int_min()`, one min() per column): the GPU never holds it, and F42
would call it an overflow. Pandas metadata is switched off in every read (libcudf would put
an index column first) and the reader's column names are checked against the scan's.
kvikio is put in compatibility mode at the first parquet file operation (read, write or
footer probe; `kvikio_defaults()`) unless the user set `KVIKIO_COMPAT_MODE`: its AUTO default
loads libcufile, which writes a `cufile.log` into the working directory. `.onLoad`
(`R/zzz.R`), first of all, sets `LIBCUDF_USE_DEBUG_STREAM_POOL=1` unless the variable exists
with any value. It is a libcudf debug switch, documented in the 25.12 header
`/home/theo/cuplr/.pixi/envs/default/include/cudf/detail/utilities/stream_pool.hpp`: with the variable set, the
pool always returns `cudf::get_default_stream()` (:91-94), and 25.12 has one global pool,
created once (`create_global_cuda_stream_pool()`, :77-85). libcudf tests only for presence
(the 26.12 source, `stream_pool.cpp:155-168`, where pools are per thread), so no value, `0`
included, selects the forking pool. `Sys.unsetenv()` after loading cuplyr and before the first
`read_parquet_gpu()` or `write_parquet_gpu()` call in the session does. A lazy read counts:
every `read_parquet_gpu()` call, lazy or eager, runs libcudf's reader with `num_rows(0)` when
called (`parquet_make_scan()` -> `parquet_probe()` -> `gpu_parquet_probe()` in
`inst/binding/src/io_parquet.cpp`). After that the pool exists and unsetting has no effect. Without the switch,
under the async memory resource (not the pool resource), later `arrange`, `filter` and
`summarise` calls ran 1-8% slower by verb (median per call at 1e3 rows; `mutate` did not move)
once parquet reads or writes had forked streams, and `gc(); gpu_gc()` did not undo it. With it the
rise is gone, and reads with a warm page cache up to 1e8 rows and a cold one at 1e7 rows, and
writes up to 1e8 rows, ran at the same speed (1e8 is one 3-column file, read warm and written
with snappy; on/off ratios 0.98-1.02; `scratchpad/parity/features/F85-a2.md`,
B7 and the N10 measurement). #32 asked it again on RAPIDS 26.10 (libcudf pools are per
thread there; `bench/memory-resource.R`, verbs step, `streams` and `io` settings): six
1,000-row verbs timed interleaved, fresh and after parquet IO, switch on and off, async and
pool. After a light IO step (1e6-row write and read) nothing moved by more than ~1%. After
cuplyr's own parquet test files (`io = "suite"`, 106 tests, process threads 6 -> 16 with the
switch on or off), after_io/fresh medians: switch off (25.12's condition) async 1.04-1.05
(select 1.02), pool 1.03-1.04; switch on (default) async 1.02-1.04 (select 1.01), pool
1.02-1.03 (select 1.00). So most of the rise is not streams (the pool shows it, and on 25.12
with the switch on there was none: arrange 147.4 vs 148.6 us); whether it is new in 26.10 or
comes from the heavier step (25.12's probe ran only `test-io-parquet.R`) is open. The switch's
own part, per-pair quotient (forked after/fresh) / (debug after/fresh), median: async 1.005
(arrange, mutate) to 1.015 (filter, join), pairs 0.97-1.03; pool 1.00-1.01. Debug processes
ran before forked ones in every pair, so that quotient is tied to run order. The switch stays.
A write goes to a temporary file in the target's
directory and is renamed into place. `gpu_parquet_write()` (#34) goes through
`cudf::io::chunked_parquet_writer`, one `write()` per slice of whole row groups
(`cudf::slice` views), because libcudf sizes its encode buffers for one `write()`
call. "Whole row groups" is what libcudf makes, not `row_group_size`: libcudf closes a
row group only at a whole page fragment (writer_impl.cu, the greedy loop over row-group
fragments, l.1935-1980), and cuplyr sets the fragment to F = min(R, 5000) rows for
`row_group_size` R (`default_max_page_fragment_size` = 5000 by default, where R = 1e6). A full group is therefore
G = F * floor(R / F) rows (R = 7000: 5000; R = 65536: 65000), and a single write cuts
groups of G rows until the rows left are <= R, then ONE last group takes them all (21000
rows at R = 7000: 5000 5000 5000 6000). Rows per slice = G * max(1, floor(budget /
(bytes_per_row * G))), the budget `parquet_write_slice_bytes()` (256 MiB by default),
bytes_per_row the table's average device bytes per row: sized by the average, so a skewed
string column can make one slice several times the budget. Slices start at multiples of G,
so their fragments align with the single write's; a cut at c reproduces its groups iff
n - c > R - G, so when the next cut would leave n - c <= R - G rows the current slice runs
to n. `row_group_rows` is G. The rule is exact unless one fragment's page exceeds 2 GB
(26.12's `compute_smaller_fragment_size()` then shrinks F; `MAX_PARQUET_PAGE_SIZE` =
INT32_MAX, parquet_gpu.hpp) or a column chunk exceeds 4 GB (26.12 then cuts the row group
early, `is_chunk_size_exceeded`, UINT32_MAX); no test reaches either (400-character strings
don't). What a sliced file shares with a single
write: row groups, row counts, statistics, schema, key-values; the page boundaries of a
string column can differ, so don't expect identical bytes. Memory beyond the table is a
multiple of one slice: measured ~2x with snappy (41 cols x 1e6, a 314 MB slice: 622 MB) and
~4.4-5x with zstd (1377 MB there; 3 cols x 1e8 in 260 MB slices: 1296 MB), whose nvcomp
workspace grows with the slice from a floor of ~170 MB per write call (a tiny slice: 176 MB).
Factor columns are decoded to strings (`gpu_decode_factor()`) for the whole table before
the write, not per slice. A table of at most one row group (1e6 rows by default) is one
slice and saves nothing. Nullability is set per column
(`set_nullability(column.nullable())`): the chunked writer otherwise marks every
column OPTIONAL where a single write marks a column without a null mask REQUIRED.
Hooks for tests: `parquet_write_slice_bytes()`, `parquet_last_write()` (slices,
slice_rows, row_group_rows, nrow, table_bytes) and `parquet_footer_layout(path)`
(the footer parsed through libcudf's `hybrid_scan_reader`, `inst/binding/src/parquet_layout_hook.cpp`).
C++ reports conversions through attributes on the
returned pointer (`lossy`, `u64_over`, ...) and R raises. libcudf erases `ARROW:schema` from the key-values
it returns, so `footer_arrow_schema()` finds it in the footer bytes and `parquet_arrow_tz()`
walks the flatbuffer (bounds-checked; nothing from a footer is ever unserialized).
`print()`/`glimpse()`: `scan_plan_kind()` is "projection" (a bare scan or a select/rename
chain: `scan$limit` reads only the first rows, the row count comes from the footer, but
only when the row groups holding them have at most 65,536 rows and 128 MB of column data,
`scan_preview_table()`; the
preview shows a placeholder for a LIST/STRUCT/DURATION column, `scan$preview`) or "other" (a
schema-only print, no read). `dim()` of a bare scan is the footer row count.
`parquet_last_read()` is the test hook for what the reader was asked (columns, pushed
conjunct texts, rows read, `row_groups_total` / `row_groups_after_stats` from libcudf's
metadata).

#### CSV scans (#226)

`read_csv_gpu()` (`R/io-csv.R`, `inst/binding/src/io_csv.cpp`) makes the same scan node with
`scan$format = "csv"`; `lower_scan()` hands it to `csv_lower_scan()`, and the places that
read a scan dispatch on the format (`scan_project()`, `scan_row_count_column()`,
`scan_absorb_filter()` (a CSV scan never takes a predicate: libcudf's CSV reader has no
filter), `scan_read_may_signal()`, `minmax_lazy_rows()`, `dim()`, the preview and
`plan_source_block()`). Types are decided when the function is called, in R, as readr
decides them: the header is read in R (`csv_head()`, a window of the file at a time: the
first record after `skip` records and any lines of only spaces or tabs, where a quote opens
a quoted field only as a field's first byte, as in libcudf and readr, and the number of records
before it is the `skiprows` libcudf gets), the undeclared columns are parsed as STRING by
libcudf and `gpu_csv_sample()` picks the rows vroom samples (`collectors.h`: rows `j * step`
and always the last, which needs the row count, hence the whole parse; only the sample leaves
C++), `csv_guess_type()` (a port of vroom's `guess_type__()`) guesses each column from them.
`scan$file_types` holds GPU types, NA for a
column `columns =` leaves out. A read (`gpu_csv_read()`) parses the columns it needs
as STRING with `na_filter(false)` and libcudf's default quoting (never
`detect_whitespace_around_quotes`: it reads one byte before a lone quote's field and faults the
GPU; a file whose last byte is a quote that opens a field faults it even without the flag, so
`csv_head()` refuses one first, `csv_check_tail()`; the scan that tells an opening quote from a closing one, `csv_tail_opens_field()`, is O(file) in R, so its answer is cached per path for the file's size, mtime, ctime, data start, delimiter and quote: ctime moves on every write and can't be set by user tools, so a same-size rewrite with its mtime restored still rescans, and two writes inside one clock tick read the same). `read_raw()` drops the lines readr skips
with a rule that depends on the line alone, never on the plan's columns: with
`skip_blank_lines(false)` (several columns) libcudf reads a field a line lacks as null and an
empty one as "", so a blank line is a row whose first field is only spaces or tabs and whose
second is null (a CR LF line end adds one empty field, taken from the header's line end; a
column past the file's is read for a two-column file); one column keeps `skip_blank_lines(true)`;
a space or tab delimiter needs every field blank (other columns read in batches of 8 doubling to 64, only while
candidates are left). The first two columns are read in the same pass as the plan's. In a
file with no line end after its last line, that line is a row only when it has a field for
every column, as in readr (the last column, and the one before after a final delimiter, are
read for it). With no
line end at the end, libcudf is asked for `nrows + 1` rows: the last line can be told from
a row cut off by the limit only when the read ends before the limit, and a read that does stop at
it with lines dropped is redone until `nrows + 1` rows are kept or the file ends (else row
`nrows` could be a short last line). When dropped lines leave fewer than `nrows`, the limit
doubles. Then everything else runs on the GPU
in this file, a slice of 2^20 rows at a time so the memory of a conversion is bounded: a
null (a field the row lacks) is "", trim spaces and tabs, take off the quotes libcudf left
around a field with spaces outside them when every quote inside is doubled (a single one means
libcudf already unquoted it: write.csv()'s ` "a" and "b"`) (`clean_text()`), null the `na`
strings, then convert by type. libcudf's typed parse is not
used because readr's differs (spaces, a text that is not of the type, `Inf`, logical
spellings, a date that doesn't exist) and, above all, its doubles are `bsd_strtod()`'s,
which is not correctly rounded: `to_double()` repeats its arithmetic (two integers of at most
9 digits, `1e9 * a + b`, a power of ten built from a table) column by column, so the bits
are readr's. A text that can't be converted is null and counted: `bad` and `int_over`
attributes on the pointer, raised as `cuplyr_warning_csv_parse` in R. `csv_last_read()` is
the test hook (columns, rows_read). A preview (`print()`, `glimpse()`) reads the first rows
of a file of at most `scan_preview_max_bytes`; the row count is unknown (`??`).

**Pushdown (`R/pushdown.R`, option `cuplyr.parquet_pushdown`, default on).**
*Projection*: the `"source"` case of `push_down_projections()` narrows the scan instead of
inserting a pruning select (`scan_project()`: `scan$columns` and the schema, rebuilt from
`scan$meta` by `parquet_schema_for()`; the schema's order is kept, a plan that reads nothing
keeps one readable column). `settled_chain()` returns 0 for a chain over a scan, so neither
the projection nor the predicate pass is skipped. `summarise_run_now()` appends a select of
the columns it reads (`plan_keep_columns()`) so the plan it computes early reads only them;
the other `plan_run_now()` callers do not (they read the whole scan).
*Predicates*: `push_into_scan()` is the last pass of `optimize_segment()` (a segment under
a barrier gets it like the top one; both sides of a join are walked). A `filter` directly on
a scan gives the reader what `scan_atom()` accepts. What is not pushed stays above:
a predicate fully pushed is dropped, one with some parts pushed (a split `a & b`) keeps its
unpushed parts ANDed left to right (`make_predicate()`), the rest are kept as written (#109). The
reader already applies row by row what it was given, so the residual sees the same rows. A part
alone is not the expression it was beside its siblings (a bare NA or `if_else(l, NA, NA)` takes
its sibling's type and is FLOAT64 on its own, which `gpu_filter_expr()` refuses), so
`scan_part_standalone()` gates every residual part (a column, no missing literal anywhere in
its tree, `ir_infer_type()` BOOL8; `ir_infer_type()` alone says BOOL8 for a bare NA). If any
part fails, the whole filter stays above as the user wrote it, pushed conjuncts included. A filter fully pushed has no node left above. Nothing is pushed from a `grouped` filter (`ast_filter(grouped =)`,
set by `filter_run()` for grouped, `.by` and rowwise; the optimizer carries it, and
`reorder_filters()` does not merge filters of different `grouped`; a rowwise filter also
carries `rowwise = TRUE` (`ast_filter(rowwise =)`, field present only then, carried by
`ast_filter_like()` and kept apart by `reorder_filters()` the same way; only the plan text
reads it), nor from a filter node
holding an F70 checked-integer predicate (every predicate of one filter() sees the same rows,
and the overflow warning is about the rows its siblings would drop). The same F70 rule keeps
a filter above a checked-integer `mutate()` (`id + 1L`) from moving to the scan.
An atom is `col <cmp> literal` (literal first is flipped) or `!is.na(col)` of an integer
or integer64 column, and only on a column whose SCHEMA type equals its FILE type and is INT32,
INT64, TIMESTAMP_DAYS or TIMESTAMP_MICROSECONDS (no cast column; a factor's schema type is
DICTIONARY32 although the file says STRING). The literal must convert exactly:
INT32 a whole number in +-(2^31-1) (a double included); INT64 an integer or an integer64
literal below 2^53 in magnitude (a whole double literal is retyped INT64 by
`ir_int64_retype_cmp()`, has no integer64 class, and stays above); Date a whole day count;
POSIXct whole seconds; NA, logical and everything else stay above. **STRING is never pushed,
for any comparison** (`scan_pushable_types`): libcudf 25.12 uses a string column's deprecated
min/max footer fields, which hold signed byte order, as byte-order bounds, so it can skip a
row group wrongly and lose its rows. A string filter runs above the scan with the same rows;
what is lost is row-group skipping on strings only.
**FLOAT64 is never pushed, for any comparison**:
libcudf 25.12 takes a NaN in a row group's footer min or max for a bound and skips the group,
losing its rows, and the Parquet spec says to ignore such a statistic (the 26.12 source does). A
double filter runs above the scan: the rows are identical, and what is lost is row-group
skipping on doubles only. Pushing them again would also need the reader's `!=` (TRUE on NaN)
kept above, and `==` with a zero (-0 and 0 differ in the bits a Bloom filter holds).
INT32/INT64: the reader sees R's NA value as a number, so `<`, `<=` and `!=`
carry an extra `col > MIN` atom, and `!is.na(col)` is just that atom (the literal can never be
MIN). `is.na()` is never pushed, and `!is.na()` only on an integer or integer64 column, as the `col > MIN`
atom: IS_NULL itself is not used, since it decides from each column's null count, which a
writer may leave out next to min/max (the 26.12 source fixed an uninitialized read there).
`col > MIN` on such a file is tested: `tests/testthat/fixtures/parquet/no_null_count_stats.parquet`
is a patched footer with no null count, and the filter over it passes. **Footer statistics are checked first (#33)**: libcudf's stats filter reads
`sizeof(T)` bytes of a row group's min/max without checking the length (a zero-byte
statistic crashed the session on 25.12, 26.10 raises `CUDF_EXPECTS(stats_size == sizeof(T))`,
a short one was read past its end), a min above its max skips a row group that holds
matching rows, and every pushed comparison is ANDed with "the chunk is not all null"
(`push_non_null_guard()`, stats_filter_helpers.cpp), taken from the chunk's `null_count`
against its `num_values` (row_group_stats_helpers.hpp): equal means all null and the row group
is skipped, above it the read fails ("Invalid null count"), and a missing `num_values` is 0.
For a pushed INT32/INT64/DATE/TIMESTAMP comparison (or `col > MIN` atom) the reader reads the
column's schema element (its LogicalType, else its ConvertedType, picks the column type the
bounds are cast to, without looking at the physical type: reader_impl_helpers.cpp
`to_type_id()`) and, per row group: the chunk found by `path_in_schema`, its ColumnMetaData
`type` (the bounds are decoded by it, not by the schema's type), `num_values`, and the
Statistics `min_value`, `max_value`, deprecated `min`/`max` and `null_count`. For `==` it also
reads the chunk's Bloom filter (`bloom_filter_offset`/`length` and the filter bytes,
predicate_pushdown.cpp); Bloom filters are outside the pass by agreement. Nothing else
(`distinct_count`, the `is_*_exact` flags, `nan_count` and `column_orders` are not read
there). The pass checks every one of them but the Bloom filter. `inst/binding/src/parquet_footer.cpp` reads the footer on its own (the bytes
`gpu_parquet_probe()` reads once and shares with `footer_arrow_schema()`): a bounds-checked,
depth-capped thrift-compact walk that never trusts a count it hasn't checked against the
bytes left, skips unknown fields by wire type, and gives `parsed = FALSE` for anything
malformed (a footer cut short included; the stop byte of FileMetaData is required; a field the
pass reads with a wire type other than the format's; a varint past 64 bits or an i32 past 32,
refused rather than cut). A field id given twice within one struct is `parsed = FALSE` too, in
every struct (`Reader::fields()`): libcudf keeps the last value of a scalar, merges a struct or
a list of structs into the one it already read (`parquet_field_struct`,
`parquet_field_struct_list`: a row group listing its `columns` twice gets chunks made of both
copies, so two copies that are each consistent can merge into an inverted pair or an "all null"
next to bounds) and replaces an optional list, and the pass models none of that; no writer
repeats a field. The
chunk is taken by path, as in the reader: a chunk with a `meta_data` whose path is not the full
path of the leaf it sits at (the chunk count must equal the leaf count) is `parsed = FALSE`.
Sibling names may repeat (`path_is_leaf()` accepts a chunk at either leaf of a repeated name;
a file with repeated top-level names is refused on the R side before anything is pushed). A
top-level column is untrusted when its annotations ask for another physical type than its own
(LogicalType INTEGER of 8/16/32 bits, DATE or TIME(MILLIS) outside INT32; INTEGER of 64 bits,
TIMESTAMP or TIME(MICROS/NANOS) outside INT64; the same for the ConvertedTypes; both are checked,
and every member of a LogicalType union; an INT64 column read as INT32 or as days would have
its bounds cut to 32 bits), or when in any row group its chunk has no `meta_data` or a
physical type other than the schema's; a present min/max/min_value/max_value has a width its
type doesn't (INT32/FLOAT 4, INT64/DOUBLE 8, INT96 12, FIXED_LEN_BYTE_ARRAY `type_length`;
BOOLEAN and BYTE_ARRAY are not width-checked); a present `null_count` is negative, above
`num_values`, or equal to a positive `num_values` while any bound is present (a chunk with a
bound holds a value; any type); a physical INT32/INT64 column has a lower bound above its
upper bound; or its `column_orders` entry isn't TYPE_ORDER alone. The bounds compared are the ones
the reader takes, each on its own (`min_value` if present else the deprecated `min`, and
`max_value` if present else `max`, so a pair split between the two field sets is compared
too), and also the current pair alone and the deprecated pair alone (another libcudf build
may pair them otherwise; a sound file never has either inverted). The check is signed
whatever the signedness the annotations say (an unsigned column is never pushed, so an
unsigned column loses nothing). No NaN rule (doubles are never pushed). What the footer can't show is statistics
that are consistent but false: bounds that aren't the chunk's real min/max, or a null count
equal to `num_values` on a chunk with no bounds that does hold values (the reader skips that
row group for every pushed comparison; no check short of reading the data sees it).
Nested columns are ignored. `gpu_parquet_probe()` returns the names as `stats_bad` (every
column when the footer didn't parse); `parquet_make_scan()` keeps the union over the files as
`scan$stats_bad`, `scan_atom()`'s `col_ok()` refuses those columns (the conjunct stays above
the scan, like a double; other columns still push), and `lower_scan()` aborts with
`cuplyr_error_parquet_schema_changed` when a column carrying a pushed atom is untrusted in the
footers it probes again (the plan has no IR for the pushed conjuncts to rebuild the filter
above the scan). `parquet_stats_untrusted(footer)` is the internal export the tests call with
raw footer bytes; `tests/testthat/test-33-footer-rules.R` builds footers by hand for the rules
no fixture covers. Fixtures (`tests/testthat/fixtures/parquet/`): `malformed_{empty,short,long,
deprecated}_stats` (widths), `inverted_stats`, `inverted_cross_{min,max}_stats` and
`inverted_deprecated_stats` (bounds), `swapped_path_stats` (chunks by path),
`annotated_unsigned_stats` (signed check whatever the ConvertedType), `nullcount_all_stats`
and `nullcount_over_stats` (null counts), `dup_columns_{bounds,nullcount}_stats` (a row group
listing its chunks twice); reads of them run in a child process, the checks
having been written when the crash was real. The pass costs about 0.1 us per chunk (11 ms on
a 100,000-chunk footer), twice per lazy collect (open and read); the
`parquet_read_many_row_groups` benchmark guards it on a 10,000-chunk footer.
`options(cuplyr.parquet_pushdown = FALSE)` still turns the whole pushdown off.
The `&`s of a predicate
are split only when every operand is
logical (`ir_infer_type()`). The atoms reach `gpu_parquet_read()` as a list and become libcudf
AST nodes with `column_name_reference` (so projection cannot shift a column), ANDed with
`LOGICAL_AND`. The comparisons also skip row groups from the statistics
(`row_groups_after_stats`) and, for `==`, from a Bloom filter if the file has one
(`row_groups_after_bloom`). **The Bloom assumption**: an `==` atom's literal has the bits of
every value R calls equal to it, since a Bloom filter probes a value's bits. INT32/INT64 are one
bit pattern per value, and a timestamp is pushed only when its file unit is the literal's.
`tests/testthat/test-parquet-pushdown-fuzz.R` fuzzes the
atoms; `test-parquet-pushdown-bloom.R` runs them over a DuckDB-written file with Bloom filters.

#### Logical vs. physical type: factor columns (Phase 11 L2)

cuplyr deliberately does **not** adopt cudf's real `DICTIONARY32` column
type (a dictionary-encoded keys+indices structure). A factor is uploaded
and stored as a plain **INT32** column of 1-based R factor codes (R's own
`TYPEOF(x)` for a factor is `INTSXP`, so it flows through the exact same
`integer_to_gpu()` path as a real integer column, `inst/binding/src/transfer_io.cpp`);
the label strings live only in `schema$factor_levels[[col]]` on the R
side, never on the GPU. `"DICTIONARY32"` is therefore a **logical**
schema type only.

`gpu_physical_type()` (`R/utils.R`) is the single conversion point between
the two views: `"DICTIONARY32" -> "INT32"`, every other type unchanged.
Call sites split into two camps:
- **Physical-column sites** (talk to the actual `cudf::column`, which is
  always INT32 for a factor): must route the type string through
  `gpu_physical_type()` first -- e.g. `gpu_make_null_column()` (bind
  null-column padding), `gpu_cast_column()`'s target-type dispatch. These
  C++ primitives have no `DICTIONARY32` case at all and would error if
  handed the logical label directly.
- **Logical-semantics sites** (care whether a column IS a factor, not what
  bytes back it): must keep seeing `"DICTIONARY32"` verbatim, never routed
  through `gpu_physical_type()` -- the mutate arithmetic guard
  (`infer_mutate_output_type()`, R/ast.R), join key type resolution
  (`resolve_join_key_types()`, R/join.R), memory accounting
  (`R/gpu-memory.R`). Silently treating a factor as a plain integer here
  would let arithmetic on a factor slip through, or let two differently-
  leveled factor keys join as if they shared one integer domain.

Two GPU primitives (`inst/binding/src/ops_bind.cpp`) operate directly on factor codes
without ever needing a real dictionary type:
- `gpu_remap_codes(xptr, col_idx, map)`: remaps a factor column's codes
  onto a *different* level ordering (`bind_rows()`'s LEVEL-UNION contract
  for two factors with different level sets, and the native `union()`/
  `intersect()`/etc. set-op path, Phase 8/11).
- `gpu_decode_factor(xptr, col_idx, levels)`: decodes a factor column to
  its label strings (dplyr's factor + character -> character contract).

F50 runs label operations on a bare factor column natively by rewriting them
at parse time (`ir_parse_factor_cmp()`, `ir_parse_factor_in()`,
`ir_parse_factor_conversion()` in `R/ir.R`, only when the levels are known,
the schema names are unique and no level is NA): `f == "a"`, `%in%` and (for
ordered factors) `<`/`<=`/`>`/`>=` become comparisons of `factor_codes(f)`
(stripped to the column by `ir_bind()`) with the label's level position;
`as.character(f)` is the `factor_labels` handler (gathers the levels by code,
`inst/binding/src/factor_gather.hpp`); `as.integer`/`as.numeric` give the codes.
`ir_factor_rule()` allows `factor_codes`/`factor_labels` over a bare column.
Strings reach the GPU as their raw bytes, so `as.character(f)` decodes
natively only when every level is UTF-8 (`ir_strings_are_utf8()`) and no
non-UTF-8 string literal sits in the same expression, `meta` included
(`ir_decode_meets_non_utf8()`); otherwise it runs on the CPU. The names in
`ir_internal_ops` (`factor_codes`, `factor_labels`, `cast_int32`,
`cast_float64`, `second_dbl`, `rw_agg_i32`, `rw_agg_f64`, `recode_lookup`)
are registry entries only the parser builds: a user call by those names is
never dispatched to them.

Both gather a small per-level lookup table (an uploaded INT32 map or
STRING levels column) using the physical codes as the index -- see
`inst/binding/src/ops_bind.cpp` for the null-sanitization details (codes are 1-based
and cudf's `gather()` needs a non-nullable, 0-based index).

Factor levels follow their column by position too when a name is duplicated
or blank (`names_need_position()`): `levels_from_positions()` tags the list
`by_position`, and `levels_by_position()` reads the k-th factor column of a
name from the k-th entry of that name, counted by position (a blank name never
matches in a by-name lookup). `propagate_factor_levels()` takes that path for
select, and for rename/distinct/slice/barrier when either side has such a name
(dplyr refuses filter/arrange/mutate on blank names, so those never get there). A
table whose levels came through any other by-name node has no levels for its
blank-named factors (they collect as codes).

#### Column names and attributes (#21)

The GPU holds values only. What R puts on a column besides its class (element
names, `label`, `scaled:center`, a one-column matrix's shape) rides on the table
as `$col_attrs` (`R/col-attrs.R`), a named list keyed by column name that exists
only when some column has any, like `$unspecified`: a table without them pays
one `NULL` test per verb, `push_op()` and `collect_frame()`. One entry per column:
`attrs` (the constant attributes, everything but names/dim/dimnames/class/levels/
tzone, which the type owns), `names` (row-aligned element names, or a matrix's
rownames), `names_const` (ONE name on every row: what an upload stores when all
names are equal, and quantile()'s `"50%"`, which needs no row count),
`matrix`/`colnames` (the shape; `dim` is `c(nrow, 1)` again at collect).

- **Upload** (`tbl_gpu.data.frame()` -> `col_attrs_extract()`): O(ncol), nothing per
  element; a column whose name can't key an entry (blank, `NA`, duplicated) gets
  none. The GPU copy is untouched (it ignores attributes). **Collect**
  (`collect_frame()` -> `col_attrs_restore()`, the one hub for `collect()`,
  `pull()`, `$`, `[[`, `as_tibble()` and every CPU route) puts them back;
  a `names` vector whose length isn't the row count is skipped, never misplaced.
  Every CPU route re-uploads through `tbl_gpu()`, so a CPU result keeps dplyr's
  names and attributes with no per-verb work.
- **Carry**: `push_op()` calls `carry_col_attrs()` once, on the column-origin map
  `col_origin(node, old_names, new_names)` (output column -> the input column it is
  an unchanged copy of, or the entry the node makes itself; `carry_unspecified()`
  reads the same map). select/rename/relocate/barrier/window and mutate (an untouched column and a
  bare copy `b2 = b`; an overwritten one loses its entry) carry the whole entry.
  filter/arrange/slice/distinct/summarise carry the **constant** parts only
  (`col_attrs_without_names()`): a summarise group key keeps its attributes, a
  reducer's output none, and a `quantile()` output gets `names_const` from the
  aggregation's `qnames`. Joins (`push_join()` -> `join_col_attrs()`): x's columns
  keep x's, y's kept columns y's. A merged key is dplyr's `vec_cast()` of x's key
  to the common type: it keeps x's entry when only y's key was cast (`key_casts`
  with `cast_left = FALSE`: a double x against an integer y, a character x against
  a factor or all-`NA` y), and has none when x's key was cast or is a factor;
  `keep = TRUE` keeps both columns as they are. Two cases where dplyr keeps more
  (lost here, never misplaced): vctrs skips the factor rebuild when both keys share
  one levels vector (a self-join, a summary of x joined back), so dplyr keeps x's
  attributes there; and a Date key cast to POSIXct keeps its names in dplyr. A `names_const` rides along (below). `group_by()`,
  `ungroup()`, `compute()`, `names<-`, `count()`, `bind_cols()` copy or re-key the
  field; every other `new_tbl_gpu()` call that rebuilds a table leaves it out, which
  drops the metadata (wrong never, only absent).
- **Safety rule**: row-aligned `names` are never carried through a node that can
  move rows. A verb that must keep them takes its CPU route first:
  `rowwise_cpu(.data, verb, reason = col_names_reason(.data))` (dplyr's own verb on
  the collected frame, the call rebuilt from the method's call; a set operation or
  rows_*() that already forced `y` passes `values = list(y = y)`, so `y` is never
  evaluated twice) at the top of filter/filter_out,
  arrange, slice and its family, distinct, reframe, summarise (only when a group
  key has names: `summarise_key_names_cols()`, before any other path of
  `summarise.tbl_gpu()`, `.groups = "rowwise"` included, and in `reframe.tbl_gpu()`
  for rebuilt keys), and `dplyr_row_slice()`; joins use their `fallback_args()`
  (`join_names_need_cpu()`: row-aligned names on either side, for a filtering join
  x's only; a `names_const` only on a side the join null-extends, y's in left/full
  joins and x's in right/full ones, where dplyr names the added rows `""`; on every
  other side each output row comes from a row of its side, so the one name holds
  and the join stays on the GPU, cross joins included);
  bind_rows(), the set operations and rows_*() when an input has names of any kind
  or a one-column matrix (`col_bind_reason()`: dplyr concatenates names with `""`
  for an unnamed input and stacks matrices); constant attributes are dropped by a
  bind and a set operation, as in dplyr.
- **mutate()/transmute()**: a dot that reads a column with an entry in anything but a
  bare copy goes to dplyr (`col_attrs_read_reason()`: R's attribute rules are per
  function: `f + 1` keeps them, `f > 1` drops them), and so does a constant with
  attributes besides names (`col_value_has_attrs()`, `mutate_constant_value()` kind
  `"attributed"`). A constant's own names are native: the expression carries
  `const_names` (`names_const` for a scalar, `names` for a vector the length of the
  table), `push_op()` turns them into the output's entry; a window mutate with one
  goes to dplyr (its stages rebuild the table in batches). A dot that doesn't read an
  attributed column stays native whatever else the table holds. A later dot reads
  the output of a constant with names like any attributed column (a bare copy
  keeps the entry, anything else goes to dplyr).
- **summarise()**: a bare `quantile(x, p)` dot is native and its output column
  carries `names_const` (`extract_quantile_probs()` evaluates `names=` and `digits=`
  to `qnames`); `quantile()` inside a larger expression, or a dot reading its
  result, goes to dplyr (R's rules decide what survives). `reframe()`'s native
  quantile still drops the names. On a plain data.frame (`$bare_df`, so ungrouped
  or `.by`) dplyr's `summarise.data.frame()`/`reframe.data.frame()` end with
  `as.data.frame()`, which drops every element name and keeps the other
  attributes: `summarise.tbl_gpu()`/`reframe.tbl_gpu()` end with
  `col_attrs_drop_names()` there (a `group_by()` table is a tibble in dplyr and
  keeps them).
- **`.drop = FALSE` keys** (`group_keys_rebuilt()`): dplyr's `compute_groups()`
  rebuilds the keys only when some key is a factor. A factor key is then
  `new_factor(codes, levels)` (no other attribute, no names), any other key
  `vec_slice(vec_unique(key), index)`: attributes kept, each row named like the
  first row of the first group (key order) with its value, `""` under a parent key
  with no rows. `group_keys_col_attrs()` does this for `group_data()`/`group_keys()`;
  a summarise drops the factor keys' entries and a non-factor key's `names_const`
  (`col_attrs_rebuilt_keys()` in `push_op()`; the empty-group rebuild takes the
  observed result's entries, the zero-dot `summarise_group_keys()` the input's
  through the same function), and a rebuilt key with a `names_const` sends
  summarise() and reframe() to dplyr first (`summarise_key_names_cols()`), so the
  drop only guards a path that misses the check. Without a factor key,
  `.drop = FALSE` keys are those of `.drop = TRUE`. Fixed keys (`$fixed_keys`: a
  `.drop = FALSE` table after a `filter()`/`slice()`/`semi_join()` that lost a
  group, or `slice(.preserve = TRUE)`) hold values only. dplyr's row slice keeps
  the group data `group_by()` built, so `group_keys_col_attrs(fixed = TRUE)` gives
  them the keys' attributes by the same rebuilt-key rule and no names; the zero-dot
  summarise and `gpu_fallback()`'s regroup (`with_fixed_groups()`) use it too.
- Not carried (names/attributes lost, as before #21; lost, never misplaced):
  `vec_ptype2`/vctrs paths, `group_split()`, `group_trim()`, a grouped
  `head()`/`tail()`, `slice_sample()`'s internal gather, a grouped
  `slice_sample()`, zero-column joins, and the key names of fixed-key group data
  (`group_data()`/`group_keys()`, a CPU-route summarise over fixed keys: dplyr keeps the names the keys had at `group_by()`, here they are
  dropped). A one-column matrix with rownames and no colnames as a `.by` key of a
  plain data.frame comes back without dimnames, where dplyr's `as.data.frame()`
  leaves `dimnames = list(NULL, NULL)` (R's `dimnames<-` turns that list into
  `NULL`). A rowwise table's summarise keeps its vars' names: its rows stay in
  place (`summarise_rowwise()` is a transmute). A `[` that may add rows (an NA or out-of-range position) goes
  to dplyr when a column has `names_const`, since the added rows' names are `NA`.
  `reframe()`'s native quantile drops quantile()'s names while its CPU route keeps
  them. Row-aligned names (accidental ones included: `mutate(n = sapply(s, nchar))`)
  send every later row-moving verb to the CPU; tracking them natively through a
  row-index gather is a follow-up, as is native attribute propagation through
  arithmetic in `mutate()`.
- **Restore**: a column's constant attributes are put back with `vctrs::vec_restore()`
  from a zero-length prototype made at upload (`col_attrs_ptype()`), as `vec_slice()`
  does, so an attribute R checks against the length (`tsp`) never fails a collect.
  `group_data()`/`group_keys()` give the keys their attributes and the names of each
  group's first row (`group_keys_col_attrs()`).

#### POSIXct time zones (F32)

The GPU holds every POSIXct as UTC microseconds (cudf has no tz-aware type);
the column's `tzone` is R-side metadata in `schema$tz`, the sibling of
`schema$factor_levels` (helpers and propagation in `R/tz.R`):

- `schema$tz` is a named character vector, column name -> zone, only for
  TIMESTAMP_MICROSECONDS columns whose zone is not `"UTC"`. `""` is local time,
  `NA_character_` a column whose tzone attribute is absent. Like dplyr,
  absent becomes `""` wherever values are sliced or combined (filter, arrange,
  slice, distinct, summarise, joins, binds, set ops, `if_else()`/`coalesce()`/
  `lag()`/... and window outputs: `tz_localize()`); it stays absent through
  select/rename/relocate, a bare `mutate(t2 = t)` copy and `t +/- n`. No entry means `"UTC"`, which is also what every path
  that does not know the zone produces, so a missing propagation shows up as a
  wrong attribute, never a wrong instant. With duplicated column names the
  vector holds one entry per TIMESTAMP_MICROSECONDS column in column order,
  tagged `by_position` (`tz_by_position()` / `tz_from_positions()`, like
  `levels_by_position()`).
- Written at upload (`tbl_gpu.data.frame()`), restored by `collect_frame()`
  (`restore_tz()`, the C++ collect tags every column "UTC") and by
  `print()`/`glimpse()` previews. Carried by `propagate_schema_meta()`
  (`R/execute.R`: `push_op()` stores it on the table, `infer_schema_full()` re-derives it, and `compute()`/`current_schema()` read the stored one)
  through `propagate_tz()`; joins (`build_join_output_info()`, a merged key
  takes `tz_fold()` of the two sides, `keep = TRUE` and other columns keep
  their own), `bind_rows()`/set ops (`compute_unified_schema()`,
  `check_set_op_compatible()`), `bind_cols()`, `names<-`, vctrs restore,
  `group_data` keys, the empty-group summarise. `node_schema.ast_join()` reads
  its children through `infer_schema_full()`, so metadata survives a join over
  lazy ops.
- mutate/transmute: `update_schema_for_expr()` sets the output zone with
  `ir_infer_tz()` (`R/ir.R`, the `ir_infer_type()` sibling): column -> its
  zone, POSIXct literal -> its `tzone`, and every op that can return a
  POSIXct has an explicit rule in `ir_tz_rules`: `x` ops (`na_if()`,
  `replace_when()`/`replace_values()`, `lag()`/`lead()`, `first()`/`last()`/
  `nth()`, `min()`/`max()`, `roll_min()`/`roll_max()`) take `x`'s zone, since
  dplyr casts the other values to `x`; `common` ops (`if_else()` true/false/
  missing, `case_when()` values then `.default`, `coalesce()`) take
  `tz_fold()` of the value operands in order (vctrs' rule: the first zone,
  unless it is local, then the next); `as.POSIXct()` keeps a POSIXct's zone
  and makes a Date UTC. An op without a rule (unary `-`, `abs()`,
  `cummax()`/`cummin()`, which R rejects on a POSIXct) signals
  `cuplyr_timestamp_needs_cpu` from `ir_tz_of()`; `ir_parse_quo()` runs it
  over every POSIXct-valued call (`ir_check_tz_rules()`), so such an
  expression goes to the CPU instead of claiming a zone. Window ops and
  summarise `min/max/first/last/nth` keep the value column's zone. Set
  operations treat a zone that differs from the common one as needing
  alignment (`tz_matches_target()`, like the factor levels), so
  `align_to_schema()` hands back the target's zones for `intersect()`/
  `setdiff()`/`semi_join()` sides; a zone-only difference just rewrites
  `schema$tz` (no column copy).
- **Fallback rule**: the calendar accessors (`hour()`, `wday()`, ... and the
  user-callable `lubridate::as_date()`) on a POSIXct whose zone is not
  UTC-equivalent (`tz_is_utc()`: `""`/`NA` resolve to the session zone first)
  return `NULL` from the IR parser, so the verb's whole-call CPU fallback
  computes them with R's tz database (exact on DST days). `summarise()` falls
  back for an aggregate over such an accessor by the existing
  `ir_parse_quo()` -> `NULL` rule. `as.Date()` stays native (R 4.6: UTC). A
  Date unified with a non-UTC POSIXct (join keys, equi and non-equi:
  `join_date_posixct_needs_cpu()`; `bind_rows()` / set ops:
  `compute_unified_schema()$cpu_tz` / `check_set_op_compatible()`) goes to the
  CPU, since dplyr casts the Date to *local midnight of that zone*. UTC pairs
  keep the native UTC cast, which nulls the days outside
  [-719528, 2932896] (0000-01-01..9999-12-31) without a warning, as vctrs'
  `vec_cast()` does (#133; `cuplyr::days_to_micros()`, `inst/binding/src/ops_common.hpp`). `t + n` / `t - n`
  (one timestamp operand, the other numeric), `if_else()`/`case_when()`/`coalesce()` mixing a Date with a
  POSIXct, and a Date + POSIXct mix in `na_if()`/`replace_when()` (the GPU
  cast would reinterpret the ticks; a `lag()`/`lead()` default whose type
  differs from a timestamp `x` makes `ir_parse_shift_call()` return `NULL`
  for the same reason) signal `cuplyr_timestamp_needs_cpu` (a subclass of
  `cuplyr_factor_needs_cpu`: parse returns `NULL`, whole-call CPU fallback).
  `ir_parse_quo()` runs the type inference after the parse and re-raises only
  that subclass, so a factor expression still comes back as IR for
  `ir_factor_rule()`. `Date + Date` and `n - d` keep their plain
  errors (other operators on a timestamp go to the CPU, see F37 below).
- **Typed allowlist (F48)**: `ir_infer_type()` also runs `ir_check_type_operands()` (R/ir.R) beside `ir_check_ts_operands()`. `ir_native_arg_types` lists, per reducer/window op, the GPU types of its first argument that are native (numeric reducers and `cum*`/`roll_*`: BOOL8/INT32/INT64/FLOAT64; `median`: FLOAT64/INT64, since an integer/logical median's R type depends on the data; `cummax`/`cummin`: no BOOL8, R gives integers; `any`/`all`/`cumall`/`cumany`: BOOL8 only; `min`/`max`: STRING only when `session_collation_is_c()`). Any other STRING/BOOL8/INT32/INT64/FLOAT64 argument signals `cuplyr_type_needs_cpu` (`stop_type_needs_cpu()`, a subclass of `cuplyr_factor_needs_cpu` that `ir_parse_quo()` re-raises), so the dot takes the CPU fallback. A math function (`sqrt`/`log`/`exp`/`abs`/`floor`/`ceil`/`sin`/`cos`/`tan`, `ir_string_math_ops`) or arithmetic operator (`+ - * / ^ %% %/%`, unary `-`) with a STRING operand (column, literal or computed; #115) takes it too, so dplyr raises base R's "non-numeric argument" error at the verb; a DICTIONARY32 operand stays `ir_factor_rule()`'s. Comparisons and `%in%` mixing a STRING with a number/logical, and `< <= > >=` on strings outside a C collation, take it too; `between()`'s desugared comparisons carry `meta$c_order` (vctrs order) and skip only the collation rule. `cumall()`/`cumany()`/`cummean()` desugar at parse time, so their parse hooks call `ir_type_gate()` themselves. A Period/Duration/Interval/difftime value (a literal, `lag()`'s `n`/`default`) is `cuplyr_type_needs_cpu` too (`ir_check_timespan_lit()`). `summarise_dots_parseable()` asks the same `ir_type_gate()` with the aggregate's argument type. A Period/Duration/difftime also goes to the CPU where a call reads it as a parameter (`ntile()`/`nth()`/`roll_*()` `n`, summarise's `nth()` `n` and `quantile()` `probs`, `slice()` indices; each tests `is_timespan_value()` and returns `NULL`/signals `cuplyr_type_needs_cpu` to the pre-pass), and a column-free mutate() constant catches the signal itself (`parse_mutate_dots()` builds that literal without `ir_parse_quo()`). The STRING collation rule lives only in `ir_type_gate()` (`ir_collated_ops`: `min`/`max` and the ordering comparisons, which `ir_check_type_operands()` asks). `ntile()` runs dplyr's FLOAT64 formula and ends in `cast_int32` (a `cudf::cast` handler, integer result; an INT32 chain paid F42's range checks per node, 33 ms vs 19 ms at 1e6 rows). Values `ir_unify_types()` can't combine at all (a STRING with a non-STRING, an unranked type) signal it too, as does `type_case_when()` for a non-BOOL8 condition column, so `if_else()`/`case_when()`/`coalesce()` raise vctrs' own error (#140). `ir_parse_case_when()` types a bare NA condition BOOL8 and sends a non-logical literal condition to the CPU; when every condition is one value (`ir_is_group_scalar()`) and some value or the `.default` isn't (and not `rowwise_groups_are_rows()`), it returns `NULL` so dplyr gives its size-1 deprecation warning or `.default` error (the `if_else()` hook's rule). `ir_resolve_value_nas()` types all-bare-NA values BOOL8 (vctrs: unspecified is logical; #215).
- **Logical operands that R types differently (F19-a2)**: window `max()`/`min()` and unary `-` of a logical are integers in R and `round()` of a logical is a double (cuDF's round rejects BOOL8). The parse hooks of those registry entries (`ir_parse_bool8_cast()`, the unary branch of `ir_parse_ts_arith("-")`; helper `ir_cast_bool8_first()`) wrap a BOOL8 first argument in `cast_int32` (`cast_float64` for `round()`), so the node's inferred type, the lazy schema and the evaluated column agree and the colwise/across() rewrites inherit it. `ir_native_arg_types` still lists BOOL8 for `min`/`max` (summarise's own max()/min() are INT32 through make_aggregation()'s cast). `summarise_dots_parseable()` treats any error of `extract_agg_shape_param()` (quantile `type != 7`, a `probs` or `nth()` shape the native path can't take) as "not parseable": the CPU gives dplyr's value or error. The CPU fallbacks of mutate/transmute/summarise pass the table as `.data =`, so a dot named `.` isn't partially matched to `.data`.
- **round() digits (F67)**: `round(x, digits)` is the rule of fround() in base R >= 4.0.0: the two candidates `floor`/`ceil(|x| * 10^d) / 10^d`, the one closer to `|x|` in double arithmetic, ties to the even scaled value (not cudf's half-even on the scaled value, which gives `round(1.05, 1) = 1.1` where base R gives 1). `ir_parse_round()` (`R/ir.R`) needs a column-free `digits` that evaluates to one non-NA numeric/logical (`-1`, `k + 1`, `-(2)`, `Inf`) and passes it on as a FLOAT64 literal holding the raw double; a column, NA/NaN, a vector or a third argument returns `NULL` (the CPU fallback gives dplyr's value or error); `round` is in `ir_native_arg_types`, so a STRING argument takes the CPU too (dplyr's "non-numeric argument" error). The `round` handler (`apply_handler()`) works on FLOAT64 (INT32/BOOL8 x are cast first; the result is a double, as in base R, and for `digits >= 0` it is just that cast): host-side `dig = floor(digits + 0.5)`, 10^dig from R's own `R_pow_di()`, digits > 323 identity, digits < -308 zero, `digits == 0` `RINT`; the per-row `logb()` "no rounding needed" test becomes the host-computed threshold `|x| >= 2^emin`. The arithmetic is cudf's AST interpreter (`compute_column()`, helper `f64_ast`), each AST op evaluated on its own so R's operation order holds, in three trees that pass columns between them (`i10 = floor(|x| * p)`; `dif = (xu - |x|) - (|x| - xd)`, whose sign is exactly the order of `du` and `dd`; the signed result, with `(i10 + up * k) / p` as the exact select of `xu`/`xd`, `k` = `x10 > i10`), then a `copy_if_else` that keeps x for 0, +-Inf, NaN and `|x| >= 2^emin`. At most three FLOAT64 columns besides the result are alive (peak 24 bytes per row; a tree that held every temporary at once ran out of memory at 1.2e8 rows). The cost is FP64 arithmetic in the interpreter, about 6 ms at 1e7 rows (`round(x)` is 1 ms). `signif()` is a different algorithm (`fprec()`) and still runs on the CPU.
- **Signed zero (F67)**: unary minus of a float is `MUL(-1.0, x)` in `build_ast()` (the old `0 - x` gave `-(+0) = +0`, so `x / -0`, a `z = -0` dot and `-x` of a zero column lost the sign; integers keep `SUB(0, x)`). A `-0` that R evaluates (`z <- -0`, `!!(-0)`, a folded `k * 0`, a `lag()` default) reaches the GPU as a double `-0` in the IR, but `cudf::numeric_scalar<double>(-0.0)` holds +0: its constructor stores the value with `device_uvector::set_element_async()`, which memsets the element when `value == 0`, so every literal, fill column, `copy_if_else` operand and shift fill built from it was +0. `make_f64_scalar()` (`inst/binding/src/expr_eval.hpp`, used by `build_scalar()`) builds a -0 scalar from a placeholder and copies the -0 bits in with `cudaMemcpyAsync`; every FLOAT64 scalar made from a user value goes through it, and downstream consumers copy the bits unchanged. Anything that reuses work by comparing IR, expressions or argument values must compare bitwise, since `identical(0, -0)` is TRUE: summarise()/reframe()'s temp-column reuse (`preprocess_agg_expressions()`) and the colwise memo (`colwise_fn_plan()`, on both the function and its extra arguments: a closure built with a -0 value in its body differs from one with 0) use `identical(..., num.eq = FALSE)`; window CSE keys on `rlang::hash()`, which already tells them apart. R's `sum()` and `cumsum()` of doubles accumulate from +0, so they never return -0, where cudf's reductions and scans start from the first value; `mean()` divides that sum by n, so it is -0 when a negative sum (a negative subnormal) rounds to zero on the division and +0 when the sum is zero. `unsign_zero_sum()` (`inst/binding/src/zero_sign.hpp`, adds +0.0) runs on double sum results in `gpu_summarise()` (one row per group), on the window agg family before its broadcast, and on the cumsum scan result (`cummean()` is `cumsum() / row_number()`). A double `mean()` in `gpu_summarise()` and the window agg family is requested as `[SUM, COUNT_VALID]` (what cudf derives MEAN from), the sum is unsigned and then divided (`finish_mean()` / the `split_mean` job), never the mean itself; Date/POSIXct and integer means keep MEAN. The pass allocates a column, so a result longer than 65536 rows is searched first (`has_negative_zero()`: `cudf::contains()` of INT64_MIN on a zero-copy INT64 `bit_cast` view, the only bits of -0) and kept as is when it has no -0 (the search's temporary storage is about 6 KB); an ungrouped cumsum scan is one group, whose first row in scan order decides (a running sum is -0 only while every value so far is -0, and a first-row NA makes every later row NA), so it reads one element (`unsign_zero_scan_one_group()`). Data without -0 then allocates no extra column (F57's window memory bound). The rowwise `sum`/`mean` fold (`rw_agg_f64`) starts from `first operand + 0` instead of a copy of it. `min()`/`max()`/`median()` zero signs and the group-key representative of a +0/-0 group are not handled.
- **Overflowing double `sum()`/`mean()` (#67, #263)**: `overflowed_sum_rows()` (`inst/binding/src/zero_sign.hpp`) says whether a groupby's double SUM has a +-Inf/NaN group (a host read of up to 4096 result rows, else one reduction; nothing else on the normal path). Only then `rescan_overflowed_sum()` settles the flagged groups as R does. One more `gb.aggregate()` takes the MIN and MAX per group of the values' non-finite rows (+-Inf as is, NaN as 0, finite rows null): R's long double sum of finite doubles can't overflow, so a group with a NaN or both infinities is NaN and one with a single infinity is that infinity (sum and mean alike), settled with no host copy of its values. Its result rows are aligned to the first call's by `sorted_order` of both k-row key tables (`align_key_rows()`) unless `gb` is sorted (`same_order`: a sorted groupby returns its groups in key order on every call). Only when a flagged group holds finite values only does `gb.get_groups()` run (on the hash route a stable sort of every key column): of the values, plus a row index where the order isn't known (`perm` in `gpu_window()`, where the work table is gathered by group and order columns, or the hash route), aligned the same way (`ordered` also means a group's rows are in input order). Those groups are replayed: their rows are gathered (and ordered by the row index when `!ordered`) into device buffers of up to 2^22 rows, copied to the host one buffer at a time (a longer group streams through the host in 2^22-row chunks per pass), then `r_sum_replay()` (R's `rsum()`) or `r_mean_replay()` (R's `real_mean()`, all branches, counting the values on its first pass) run in `long double`, so the transfers don't grow with the number of flagged groups; `copy_if_else` writes the values over the flagged rows. `sum_replay_groups()` (R) counts the groups replayed since the session started (tests). Those groups equal base R bit for bit; groups whose plain sum is finite keep cudf's parallel sum.
- **Named arguments in registry calls (F19-a2)**: `ir_parse_expr()` checks every registry call with `ir_args_bind_by_position()` before parsing its arguments by position. Formals come from the real R function (`ir_op_formals()`: base, then dplyr, stats, lubridate, via `formals(args(fn))`, cached). A call stays native only if every named argument has the exact name of the formal at its own position (before any `...`) and no positional argument would fall into `...`; anything else (reordered, partial, unknown or post-`...` names such as `.ptype`) returns NULL and the verb's CPU fallback runs dplyr. Base `max()`/`min()` ignore names in their `...` and are exempt. A new registry entry with no R function behind it takes unnamed arguments only. Hooks that read names themselves (`rlang::call_match()` against a proto: lag/lead, first/last/nth, ntile, string helpers, roll_*) keep doing so.
- **NA-flag spelling (F19-a2)**: each reducer takes only its own spelling (`na.rm` for base reducers and `n_distinct()`, `na_rm` for dplyr's first/last/nth; `summarise_na_flag` in R/summarise.R). The other spelling, a flag that isn't a single non-NA TRUE/FALSE evaluated outside the data mask (`ir_na_flag_value()`), or a duplicate makes the dot not parseable, so dplyr gives its value or error.
- **Date arithmetic (F37)**: the `+`/`-` registry entries have a parse hook
  (`ir_parse_ts_arith()`, R/ir.R) because only the parsed args show whether a
  literal is whole. `Date +/- n` with `n` an INT32 expression or a finite
  whole literal in int32 range (`+` either order, `-` date minus number)
  becomes `date_add_days`/`date_sub_days` (typed TIMESTAMP_DAYS, handler in
  `apply_handler()`: INT32 bit_cast to DURATION_DAYS, then cudf timestamp
  +/- duration), so it is native in mutate, filter and grouped mutate; int32
  day overflow wraps. Any other Date shift (double column, fractional or NA
  literal) and POSIXct `t +/- n` take the CPU route. `ts - ts` (a difftime)
  a unary `-ts`/`+ts` also signal `cuplyr_timestamp_needs_cpu`, so dplyr computes
  them (`as.numeric(d2 - d)`, `filter(d2 - d > 3)` work; a difftime result
  column hits F18's `cuplyr_error_unsupported_class` at re-upload, hint
  `as.numeric()`; `-d` errors and `+d` returns `d`, as in base R). Making the shift native removed
  the CPU route that used to hide the GPU's timestamp gaps, so one rule in
  the type inference sends them back: `ir_check_ts_operands()` (R/ir.R), run
  by `ir_infer_type()` on every call node, so it covers parser-built nodes,
  desugars (`between()`) and any nesting. A timestamp argument is native only
  for the ops in `ir_ts_native_ops` (`+`/`-`, same-type comparisons,
  `is.na`, `if_else`/`case_when`/`coalesce`/`na_if`/`replace_when` with
  matching types, `lag`/`lead`/`first`/`last`/`nth`/`min`/`max`/
  `n_distinct`, the rank functions, the casts and the datetime accessors);
  anything else (`%in%`, a comparison with a number/string or another
  timestamp type, math, cumulative, `sum`/`mean`/`median`/`sd`/`var`,
  string functions) signals `cuplyr_timestamp_needs_cpu`. The rule goes by
  type, never by node kind: a bare Date column gets the same treatment, so
  `filter(d < 5)` and `filter(d %in% dates)` give dplyr's result through the
  CPU. A
  timestamp mixed with another type in `ir_unify_types()` /
  `ir_check_cast_to_x()` goes to the CPU too (vctrs' error). summarise()
  aggregates aren't IR calls, so `summarise_dots_parseable()` keeps its own
  list: only `min`/`max`/`first`/`last`/`nth`/`n_distinct` take a timestamp.
  The `+`/`-` hook returns early when the schema and the literal args hold no
  timestamp (`ir_args_may_be_timestamp()`); that only costs native-ness,
  because the type inference repeats each of the hook's CPU decisions
  (`ir_check_ts_operands()`: unary `+`/`-`, a bare-NA shift;
  `infer_mutate_output_type()`: a shift, `ts - ts`). Literals: a Date literal
  is an int32 day count on the GPU (`build_scalar()` truncates), so
  `ir_check_ts_lit()` (run by `ir_infer_type()` on every literal, by
  `ir_parse_shift_call()` on a `lag()`/`lead()` `default`, and by
  `parse_mutate_dots()` on a constant dot) sends any Date literal with a
  non-whole value (`seq(a, b, length.out = k)` midpoints) to the CPU, in any
  slot; a fractional Date in the result is then floored at upload. The one
  exception is a whole column-free mutate()/transmute() dot, see
  "Evaluate-once" below.
- **Unrepresentable timestamps at upload (F81)**: `date_to_gpu()` and `posixct_to_gpu()` (`inst/binding/src/transfer_io.cpp`) take a `TimestampUpload` (`inst/binding/src/r_to_column.hpp`) and make one range test per element (Date: `v >= -2^31 && v < 2^31` before the floor; POSIXct: `x * 1e6` in `[-2^63, 2^63)`), false for NA/NaN/+-Inf, so no undefined cast. Only the rare branch separates +-Inf (`infinite`), finite out of range (`out_of_range`) and NA/NaN (silent null). `df_to_gpu()` flags the columns and counts as `infinite_timestamps` / `out_of_range_timestamps` attributes (column indices carrying an `n` attribute) on the pointer; `tbl_gpu.data.frame()` warns through `warn_unrepresentable_timestamps()` (`R/tbl-gpu.R`): one warning per class per upload listing every column with its count, classes `cuplyr_warning_infinite_timestamp` / `cuplyr_warning_timestamp_out_of_range`, both also `cuplyr_warning_timestamp_unrepresentable`. The `%in%` set upload ignores the counts. Every CPU fallback result re-uploads through `tbl_gpu()`, so it warns the same; `lower_mutate()`'s vector-constant upload passes the user's output names (not the `..vecN..` temps) but muffles the timestamp warnings of the vectors marked `warned`: `parse_mutate_dots()` computes `timestamp_vector_loss()` once per Date/POSIXct vector constant (the upload's own tests) and stores it on the `ir_vec()` (`loss`, with `warned = loss$lossy`), and `mutate()`/`transmute()` raise the warnings once for the call, when it is made (`warn_vector_constant_timestamps()`, R/tbl-gpu.R, behind a `has_vec` check), so a lazy plan doesn't repeat them at every `collect()`/`compute()`/print/join. `lower_mutate()` mutes nothing when a Date/POSIXct vector isn't marked (another producer of `ir_vec()`), so that warning isn't lost. A vector staged by across() (computed into an `..across_k..` temp, then copied) is warned for under the user column that copies the temp (`staged_copy_names()`). A later dot reading a lossy vector constant (fractional, +-Inf, out of range; `timestamp_vector_loss()$lossy`) takes the CPU route (the `floored_vec` reader rule of `parse_mutate_dots()`), where dplyr sees the real value.
- **`as.POSIXct()` of a Date beyond int64 microseconds**: a GPU POSIXct holds +-106751991 days; the `as_posixct` cast in `inst/binding/src/expr_eval.hpp` (TIMESTAMP_DAYS source only) runs one `cudf::minmax()` of the days, and only when a value is outside that range nulls those rows before the cast and sets `ctx.ts_out_of_range`, which `finish_expr_result()`/`gpu_mutate_expr()` hand to R as a `ts_out_of_range` pointer attribute (as F42's `int_overflow`). `warn_int_overflow()` (R/lower.R) raises `cuplyr_warning_timestamp_out_of_range` (also `..._unrepresentable`) once per verb call (at the verb when eager, at `collect()` when lazy). A filter predicate on such a value is NA, so the row is dropped. This is the base-R cast (the value is kept, bounded by `kMicrosMaxDays`); the vctrs cast of `bind_rows()`/set ops/join keys is a different one with tighter bounds and no warning. Both go through `cuplyr::days_to_micros()` (`inst/binding/src/ops_common.hpp`); don't reuse `gpu_cast_column()` for a base-R cast.
- **Timestamp literals (F37, F81)**: `ir_check_ts_lit()` (`R/ir.R`) sends a Date literal that is not a whole int32 day, and a POSIXct literal that is +-Inf or outside int64 microseconds (the upload's range test), to the CPU, so `filter()` gets dplyr's result and a `mutate()` re-uploads with the F81 warning. `build_scalar()` (`inst/binding/src/expr_eval.hpp`) additionally makes any such literal a null scalar rather than an undefined cast; R routes them away first.
- **Fractional Dates at upload**: a TIMESTAMP_DAYS column holds whole days, so
  `date_to_gpu()` (`inst/binding/src/transfer_io.cpp`) floors every double Date while it
  already loops over the column, and `df_to_gpu()` flags the columns it had to
  change in a `fractional_dates` attribute of the returned pointer;
  `tbl_gpu()` strips it and warns once (`cuplyr_warning_fractional_date`,
  naming the columns). No extra pass over whole Dates. Every upload goes
  through `tbl_gpu()`, so this is also what a CPU fallback producing `d + 0.5`
  or a fractional `mean(<Date>)` goes through.
- **Shadowed function heads (F77)**: dplyr finds a call head by ordinary
  function lookup from the quosure's env, so a user `abs()` (local, enclosing or
  global) wins over `base::abs()`, where the IR maps a call by its name.
  `shadow_screen_text()` (R/ir.R, after `impure_const_call_text()`) runs first
  in every expression-taking verb on the user's own dots (before any rewrite,
  expansion or parse, ungrouped and rowwise too; the colwise rewrite's
  function-object heads are checked by the rewrite itself, see below):
  `mutate_run()`/ `mutate_rowwise()`, `transmute_run()`/`transmute.tbl_gpu()`'s
  rowwise branch, `filter_run()`/`filter_rowwise()` (so `top_n()`/`top_frac()`),
  `summarise_impl()` (skipped inside a native reframe()'s wide step, whose dots
  are rewritten; `reframe.tbl_gpu()` screens its own) and `summarise_rowwise()`,
  `arrange.tbl_gpu()` (a top-level `desc()` is not looked up: dplyr strips it by
  name), `group_by`, `distinct`, `count`/`add_count` (the grouping dots; `wt` is
  screened by the summarise/mutate that sums it), `slice()`, `slice_min/max()`
  (`order_by`). A hit sends the whole call to the verb's CPU fallback with the
  user's quosures and a `gpu_fallback(detail =)` naming the dot and the head. A
  head is shadowed (`ir_head_is_shadowed()`) iff its name is checked (in
  `ir_pure_names()`, or has a canonical function in `ir_canonical_fns()`: F75's
  table, no second one) and the function it resolves to (`get0(mode =
  "function")`, or `pkg::fn` as R's `::` finds it: the export only, `pkg:::fn`
  the namespace without its imports) is identical to none of the name's native
  canonical functions. A bare head that does not resolve is not a shadow; a
  `pkg::fn` that does not resolve is (`dplyr::abs` is not exported: dplyr's
  error, not base's abs). Homonyms (`ir_shadow_homonyms`) are taken out of the
  native set: `stats::lag` (`dplyr::lag` shifts), and data.table's
  `between`/`first`/`last` and the lubridate accessors it also exports
  (`second()` is integer there, a double in lubridate). Cost: the screen runs on every verb, so a dot
  is first reduced to the names it CALLS (two `all.names()` passes, one with
  `functions = FALSE`; a column or variable is never looked up, so no promise
  bound to one is forced, as dplyr leaves it alone), and each that is checked at
  all (`ir_shadow_name_checked()`) is looked up once per verb call (`st$cache`,
  one cache per env). Only a dot with a head that resolves to a non-canonical
  function, or with a formula (an embedded quosure may have another env), a
  `pkg::` qualification, across()/if_any()/if_all() or with_order() (they take
  functions as values), is walked (`ir_shadow_walk()`: embedded quosures with
  their own env, lambda and formula bodies, the `.fns` of
  across()/if_any()/if_all() and the `fun` of with_order() written as a name or
  `pkg::name`, skipping syntax heads and pronoun calls). A `.fns` VALUE (a
  closure or formula held in a variable) is inlined by `across_value_spec()`
  only after `ir_shadow_hit()` found no shadow in its body, in the value's own
  env; a function value is lowered by name only when it is identical to one of
  that name's native canonical functions (`across_known_fn_name()` uses
  `ir_native_canonical_fns()`, never an inheriting lookup from a namespace,
  whose chain reaches the global env). The scoped verbs' dots have
  function-object heads (`<fn>(x)`), which neither `all.names()` nor the walk
  sees: they are checked where the colwise rewrite (`colwise_rewrite_dots()`,
  after the screen) resolves them, by the same `across_value_spec()` for a
  function and by `ir_shadow_hit()` in `colwise_body_plan()` for a formula or
  lambda body in its own env. A hit gives up the rewrite; the dot keeps its
  function-object head, which the IR does not parse, so the verb falls back to
  dplyr with the user's dots. count()/tally()/add_count() build
  `base::sum()`/`dplyr::n()` (as dplyr's `tally_n()`) so a user `sum`/`n` is
  never called by them. Known limits: an attached package that masks a native
  name (bit64's `%in%`, plyr's `desc`) sends the call to the CPU; a default
  argument of a `function` literal is not walked; a checked name inside a
  call-valued head (`c` in `fs[[c]](x)`) is looked up although it is no head
  (any other name there is not: only checked names are,
  `ir_shadow_name_checked()`); a quosure is read by its representation
  (`.subset2(q, 2L)`, the `.Environment` attribute) because rlang's `[[` and
  `length()` methods on it cost 100+ microseconds.
- **Evaluate-once for column-free dots (F75 on top of F37)**: dplyr evaluates
  each dot once per group (`eval_all_summarise()`/`eval_all_mutate()`/
  `eval_all_filter()` loop over the groups), so a column-free call (`bump()`,
  `runif(1)`) runs once per group and each group sees its own value, where the
  parser folds it once in R and broadcasts. That is the same only for a pure
  call, so `impure_const_call_text()` (R/ir.R,
  next to `expr_has_column_ref()`) decides from the syntax, evaluating nothing:
  every call node that reads no column must have a head that resolves in the
  quosure's env to the IDENTICAL function as the canonical one of an
  allowlisted name (`ir_pure_names()`: registry ops, the `ir_pre_registry_fns`
  natives, deterministic constructors/coercions/math/strings/`head`/`format`/
  `getOption`, the stats d/p/q distribution functions, `choose`/`gamma`-style math and
  `NROW`/`is.list`-style helpers (F83; criteria in the comment at `ir_pure_extra_names`), lubridate
  parsers, tidyselect helpers, and everything the
  native `.cols` resolver accepts: `base_type_test_names`, `inherits` and
  `name_builder_fns` from R/select.R, plus `grep`, so `where(~ is.double(.x))`
  or `any_of(colnames(lk))` stays native; a resolver change must keep that
  list covered). A higher-order function, one that calls a function it is
  given, is never pure, because the function may be a user closure passed by
  name: `with_order()` stays in `ir_pre_registry_fns` for the parser but is
  set-diffed out of `ir_pure_names()` (`with_order(o, bumpv, x)` folded once was
  silent wrong); `sapply`/`Reduce`/`do.call`/`match.fun`/`outer`/`Map`/... are
  not listed. across()/if_any()/if_all() call their `.fns` only as a whole
  dot, inlined over a column; where() runs its predicate once per column as
  tidyselect does in dplyr. The canonical functions
  are base's plus those exported by the already-loaded namespaces dplyr, stats,
  lubridate, utils, methods, data.table, cuplyr and tidyselect
  (`ir_canonical_fns()` never loads a namespace; its per-name memo records the
  namespaces that were not loaded and is redone once one of them is); a user
  `c <- function(...)` masking `base::c` is impure. In dplyr 1.2.1 only
  across()/if_any()/if_all()/pick() are recognised by name; n(), cur_*() and
  c_across() must resolve from the env, and the classifier takes them as pure
  even when they do not (dplyr then fails the same way); tidyselect supplies
  its helpers itself. `(`, `{`, `if`, and `~`/`function` outside an inlined
  `.fns` are transparent; `pkg::fn` as a value is not a call; pick() and c_across() count as reading
  a column and their arguments are not walked (both send the call to dplyr
  whole before cuplyr evaluates the selection, so neither they nor a call over
  them is reported as impure). That holds because every pre-screen parse
  declines such a dot first; for top_n()/top_frac() the guard is
  `top_n_rank_decline()`, called from `filter_run()` before any dot is parsed,
  which sends the whole filter() call to dplyr. The `.cols` of across()/if_any()/if_all() IS
  walked: dplyr evaluates it once, but cuplyr's expansion
  (`resolve_across_cols()`) evaluates it too, and a CPU exit after the
  expansion runs the original call, so `all_of(cols_fn())` must go to dplyr up
  front. An embedded quosure uses its own env. Lambda formals count as column
  references only where the across() expansion substitutes them
  (`ir_across_fns_root()`, `ir_impure_walk_fns()`): the `.fns` (a lambda, a
  `list()` of them, through `{{ }}` quosures) of an across()/if_any()/if_all()
  that is a whole dot (unnamed for across()), with no extra `...` arguments and
  no `.unpack`, and only a lambda `parse_single_fn()` inlines: `.x`/`.` of a
  one-sided formula without `.y`/`..N`/return(), the single formal of a
  `function` literal without return(). There `~ roll_mean(.x, 2)` is a call
  over a column (it becomes `roll_mean(<col>, 2)`), `~ .x + bump()` is still
  caught at `bump()`, and a two-sided `~` inside the lambda
  (`~ case_when(.x > 1 ~ f(.x))`) inherits the formals. Anywhere else the names
  are ordinary variables: `case_when(x > 0 ~ bump(.x))` with a caller's `.x`,
  the formal of `with_order(o, function(v) bump(v), x)`, a lambda of a nested
  across(). The walk returns 0 none / 1 formals only / 2 a column, and an
  inlined lambda reads a column only through a name that is not its formal, so
  it never makes the call around it look column-ful. One bottom-up walk. An
  impure call sends the whole call to dplyr, unevaluated, before any rewrite or parse (the fallback notice names
  the dot and the call: `gpu_fallback(detail =)`): every `summarise()`
  (`summarise_impl()`, grouped, ungrouped, `.by`, empty groups), and a grouped
  or `.by` `mutate()`/`transmute()`/`filter()` (`mutate_run()`,
  `transmute_run()`, `filter_run()`). A verb that passes the screen marks its
  reason collector (`fallback_mark_screened()`), and then a fold that raises a
  plain warning (`x * qnorm(2)`; a classed one passes through) is given up like a
  failed fold (`ir_fold_eval()`), so dplyr raises its own per-group warning; the
  mark ends with the call, so a nested verb has none. A rerun is safe because
  every column-free call in the dots is pure. An ungrouped top_n()/top_frac()
  is screened and marked too, on its `n` and `wt` (`top_n_rank_mark_screened()`).
  Where no screen ran (ungrouped mutate()/filter(), whose sibling calls may be
  impure) the fold keeps its one evaluation and bare warning, as before. A
  rowwise mutate()/filter() has no mark either, but `rowwise_rewrite_dots()`
  sends a call with a column-free sub-call outside `rowwise_pure_fns` and the
  registry (`qnorm(2)`) whole to dplyr, which raises its per-row warnings; a
  column-free registry op (`sqrt(-1)`) folds natively with no warning. They keep the
  native path below. Ungrouped filter() evaluates a
  column-free predicate once (F82): `filter_run()` evaluates it with no data
  mask and does not parse it, and the dplyr fallbacks get the value inlined
  (top_n()'s `wt` is screened, see the filter section). `class`, `typeof`,
  `mode`, `storage.mode`, `abbreviate` and `unname` are left off the list because
  each can return a string, and a fold to a string reaches native ops that don't
  guard a string operand.
  Known limits: purity is by name, so an
  S3 method or an active binding behind an allowlisted name can hide a side
  effect; default arguments of a `function` literal are not walked; a `.fns`
  given as a value (`f <- ~ .x + c(1)`, then `across(x, f)`) is not walked
  (the expansion inlines it only when every head is native by name).
- **Summarise parses each aggregate argument once (F75)**:
  `summarise_dots_parseable()` keeps the IR it parses in an `ir_cache`
  environment (by dot position, with the argument expression to check it is the
  same dot); `preprocess_agg_expressions()`, `summarise_empty_value_on_cpu()`,
  `summarise_by_desugar()` and both `summarise_core()` calls of the
  empty-groups path read it through `agg_arg_ir()`. The value `extract_na_rm()`
  and `extract_agg_shape_param()` take out of a dot (`na.rm =`, `probs =`,
  nth()'s `n =`) is kept there too (`agg_dot_parts()`), so it is evaluated
  once. A pure call's warning (`sum(y + as.integer("a"))`) is raised once. count()/tally()/add_count()
  splice the `wt` quosure (`build_count_agg_call()`, as dplyr's `tally_n()`), so
  `wt` keeps the caller's env; a bare name stays a symbol for the
  `sum(<column>)` fast path only when it names a column of the grouped table
  (else it is the caller's variable, and the quosure is spliced).
- **Evaluate-once for column-free mutate()/transmute() dots (F37)**: dplyr evaluates
  each dot once (per group). `parse_mutate_dots()` evaluates a dot that reads
  no column itself (`mutate_constant_value()`, empty data mask) and builds the
  literal from that value, so `runif(1)`, a counter or `f()` runs once on the
  native path of an UNGROUPED call (a grouped one with an impure call never
  gets here, see above). When the call then takes the CPU route anyway (some other dot
  is unparseable), the values of directly written column-free dots of an
  ungrouped call are recorded by expanded position and
  `inline_evaluated_dots()` hands dplyr the value instead of the expression,
  under dplyr's label for an unnamed dot (the `"provenance"` attribute of
  `expand_across_dots()` maps expanded dots back to user dots). across() dots
  go to dplyr as written, since dplyr resolves `.cols` against the columns
  earlier dots create. Known limit: on the CPU route, column-free across()
  bodies and column-free sub-calls folded inside other dots (`x + runif(1)`)
  run again. Open note: grouped `slice(bump())` evaluates once (dplyr per
  group).
- **Evaluate-once and silent-wrong follow-ups (F111)**: (1) a NULL value is no
  literal: `ir_lit_or_unsupported(NULL)` (Case 5's source `NULL`, a variable, and
  the column-free date fold, where `floor_date(NULL)` is NULL) records a cause
  and returns NULL, so `x > cfg$trh` or `mutate(y = x + nul)` goes to dplyr for
  its size-0 error. A whole dot that is NULL is decided before the parser and
  still drops the column natively, except the collapse of a one-column
  `if_any()`/`if_all()` (provenance kind `"combined"`), which goes to dplyr for
  its error. `x %in% NULL` and `coalesce(x, NULL)` take the CPU; a literal
  `missing = NULL` of `if_else()` is "not supplied" and is dropped before its
  arguments are parsed (native). (2) `mutate_constant_value()` treats a dot with
  `expr_reaches_mask()` as not constant, and `resolve_slice_dots()` stops at one
  before `eval_tidy()`, so `mutate(z = exists("flag"))` and
  `slice(if (exists("flag")) ...)` are dplyr's. `expr_has_mask_only_call()` also
  counts `ntile()` without an `x` (its default is `row_number()`), so
  `ntile(n = 2)` is parsed natively, not evaluated outside the mask. (3) A bound
  name that cannot be read (a missing argument, a promise that errors, the empty
  symbol of an empty call argument) in Case 2 (symbol), Case 4 (`.env$`) and
  `pronoun_call_name()`'s `.env[[sym]]` subscript sends the dot to the CPU, so
  dplyr wraps the error; an unbound name keeps the native "object not found"
  error. (4) A non-trailing empty dot: mutate/filter/summarise/reframe capture
  their dots with `.ignore_empty = "all"` (dplyr's rule; a named empty `y = ` is
  kept and errors in dplyr), and `shadow_screen_text()` returns a reason for an
  empty dot so the verbs that keep it (transmute, slice, distinct) go to dplyr
  for its error. (5) A column-free CALL dot whose evaluation raised, with every
  name in it bound (`expr_has_unbound_symbol()`: `$` operands and `pkg::` names
  are not variables), is `kind = "failed"` in `mutate_constant_value()` and goes
  to the CPU at once without a second fold: a failing dot runs twice (cuplyr
  once, dplyr once), not three times. (6) An if_any()/if_all() piece, a call or a
  bare variable body (`~ ab`), that reads an active binding
  (`expr_reads_active_binding()`) sends the call to dplyr before the type probe,
  so the binding is read as many times as dplyr reads it. Known limits, not
  fixed: a failing column-free dot still runs twice (an error outside the mask
  proves nothing about dplyr); a side-effecting call folded inside a dot that a
  type rule then sends to the CPU (`filter(g > bump())`) runs again; across()
  lambdas are handed to dplyr as written and cannot be replayed;
  `expr_reaches_mask()` is syntactic (an alias of `exists`, or a user function
  calling it, is evaluated without a mask); a two-column `if_any()` over a NULL
  predicate raises dplyr's `mutate_error` from the expanded `a | b`, whose parent
  differs from the one dplyr's own `if_any()` gives.
- **Running schema for across()/if_any()/if_all() (F45)**: this qualifies the
  across() sentence above. `expand_across_dots()` resolves each such dot's
  `.cols` against `run`: the input schema updated by every earlier dot
  (created/overwritten columns with the type the native path infers via
  `ir_parse_quo()` + `make_mutate_expr()`, `x = NULL` removes, an across()'s
  outputs typed from its expansion on the pre-dot schema, if_any/if_all BOOL8).
  `run` is only advanced up to the last such dot, and expansion stops at the
  first dot that needs dplyr (the verbs rerun the original dots then). A type of
  NA is "exists, type unknown", which a column-free dot gets because it must
  not be evaluated a second time just to learn it. Every output whose type
  `across_infer_output()` can't give (column-free calls, mask-only calls like
  n(), unknown factor levels, every summarise output) is NA-typed and also goes
  in `run$maybe`, because its value may be NULL (`z = v`, `z = c()`) and then
  creates nothing (mutate also removes an existing column):
  `resolve_across_cols()` returns `NULL` (whole-call dplyr) unless the
  selection comes out identical with and without those columns and picks none
  of them. Setting a `run$maybe` column again when it isn't the last column
  sets `run$unknown_set`: dplyr's mask appends a column it re-creates after a
  NULL, so its position isn't known (`across_run_set()`). A literal `x = NULL`
  in mutate removes `x` from `run` and a later `x = ...` appends it, like the
  mask. `resolve_across_cols()` also returns `NULL` for a selection that is not
  name-only over an NA-typed column, for every selection once
  `run$unknown_set` is set (also by an unnamed dot that may return a data
  frame), and for a tidyselect error caused by a removed column. An if_any()/if_all()
  piece whose type is NA is dplyr's to check (`check_across_predicate_piece()`).
  summarise outputs are always NA-typed. A type is recorded only when it is the
  type R gives the column (`across_r_typed()`): every call must be in the
  allowlist `across_r_typed_fns` (a `pkg::` prefix must name the function's own
  package), minus `median()` of a non-double, `max()`/`min()`/`cummax()`/
  `cummin()`/unary `-` of a logical and environment values of other classes
  than Date/POSIXct. Anything else the IR parses (any call outside
  `across_r_typed_fns`) is NA-typed but not `maybe`, so name-only selections
  over it stay native. (`ntile()`, lubridate's accessors including `second()`,
  and `roll_*()` are in the allowlist and typed.) An unnamed bare
  symbol naming a `run$maybe` column sets `run$unknown_set` (it may be an
  environment value, appended, unpacked or skipped).
- **Fractional Date constants (native floor)**: a column-free dot whose value
  is a fractional Date (finite, int32 range) is built from its floored value
  (`floor_fractional_date()`, -0.5 -> -1, like `date_to_gpu()`), grouped and
  `.by` calls included, and the verb raises the upload's warning
  (`warn_fractional_dates()`, `cuplyr_warning_fractional_date`) once it has
  committed to the native path, at verb time in eager and lazy mode, naming
  the columns whose final value is floored (not staged across() temps, not a
  column a later dot drops or overwrites). That gives the column the CPU
  route plus upload would give, with one evaluation, as long as nothing in the
  call sees the fraction: a later dot that may read the name sends the call
  to the CPU route. Readers are found syntactically: `expr_may_read_cols()`
  (the symbol anywhere, `.data`, or a call that reaches the mask without
  naming a column, `expr_reaches_mask()`: `pick()`, a nested `across()`,
  `cur_data()`, `get()`/`exists()`/`eval()`/`environment()` and similar; an
  alias of one, or a user function calling `pick()` itself, is not detected). A top-level
  `across()`/`if_any()`/`if_all()` is already expanded by then, against the
  running schema at its dot (F45), so a name-only selection does reach the floored
  column; every expansion of such a dot (provenance kind `"across"` or
  `"combined"`) after the user dot that floored a value counts as a reader;
  expansions of the across() that produced the value don't. A bare copy
  (`ee = dd`, also a staged across() assignment) isn't a reader: it copies
  the floored column and is floored itself. A fractional Date vector
  constant (uploaded by `ir_vec()`, floored and warned there) follows the
  same reader rule. A column-free dot that reaches the mask
  (`y = exists("x")`) is not inlined on the CPU route, so there dplyr
  evaluates it in its mask (the native path still takes its no-mask value). Known limit: on a zero-row table the native path still warns
  although nothing is floored.

- **Timestamp mean()/median() (F41)**: a mean()/median() that is the whole value of a summarise() aggregate or mutate() dot over a Date/POSIXct is native (`inst/binding/src/ts_agg.hpp`: the integer rep as FLOAT64, aggregate, convert back; a Date floors and `lower_*()` warns `cuplyr_warning_fractional_date` from the `ts_fraction` attribute, a POSIXct rounds half away from zero in one AST kernel, `t = trunc(f)` then `t + (f - t >= 0.5) - (f - t <= -0.5)`, exact at every magnitude of `f`; `cudf::round()` is deprecated and `floor(|f| + 0.5)` ties to even past 2^52. The rounding is exact but `f` is not. libcudf's MEDIAN is `0.5*lo + 0.5*hi`, exact below 2^52 us (1827 to 2112); past that a half-us tie rounds to even before the kernel sees it. Its MEAN is a FLOAT64 SUM/COUNT, and the quotient sits on the double grid (0.25 us for 2005-2041, 0.5 us for 2041-2112), so an exact mean of k + 0.4 is stored as k + 0.5 and rounds up: about one 5-row present-day group in five is 1 us off (either direction at 10 rows; none seen in 1973). Past about five present-day rows the SUM also passes 2^53 and rounds, so a mean over ~1e6 rows or more is off by a few us (tens at ~1e7, worse grouped). The help pages give the two functions separate rules ("double precision", "a few rows"); an exact integer-sum mean is a follow-up). Inside any other expression it is CPU (`ir_check_ts_operands()`). In `parse_mutate_dots()` its output name follows the floored-constant reader rule above (tracked in the same list, but warned by the lowering, not by `"fractional_dates"`): a later dot that may read it, `d < m`, sends the call to the CPU, where dplyr compares the real double. A bare copy `m2 = m` stays native. `transmute()` has no window plan, so a window-bearing transmute (any `mean()`/`cumsum()`/`lag()`..., not only timestamps) takes the CPU route.

- **Integer semantics (F42)**: R's integer `+`, `-`, `*` give NA (warning "NAs produced by integer overflow") outside +-`.Machine$integer.max`, and `%/%`/`%%` by `0L` give NA. Double arithmetic is untouched.
  - *Checked nodes.* A binary node of those ops whose operands are all INT32/BOOL8 (`checked_int_kind()`, `inst/binding/src/expr_eval.hpp`; a bare NA literal adopts its sibling's type) is not an AST op itself: `op_dispatches_to_ast()` says no and `apply_checked_int()` evaluates it, but `ast_expressible()` says yes, so its ancestors still fuse into one AST that references the materialized result like a column. A chain of checked `+`/`-`/`*` (up to `kMaxFusedChecked` = 4 nodes, charged in pre-order on entry; a node past the cap is a leaf that `materialize()` evaluates as its own chain, so cost stays linear in chain length) is two `compute_column()` calls without a null literal (the nullable AST path is slow) plus a reduction: `value` (the chain in INT32, wrapping) and `ok` (BOOL8, the `NULL_LOGICAL_AND` of one `ABS(r) <= M` test per node over an unguarded INT64 tree `r`). `ok` is false only where a node's operands were valid and its result left the range, so `all(ok)` is exactly "no overflow" (a null in another branch can't hide one); on overflow the mask of `value` becomes `bools_to_mask(ok)` and `ctx.int_overflow` is set. A node with a null literal (the IR `na` flag is only set for a logical NA; `NA_integer_` is an INT32 literal with value NA, see `checked_lit_is_null()`) is NA on every row and never an overflow. `%/%`/`%%` (kind 2) stay a separate INT64 kernel plus a cast.
  - *Double `%%` / `%/%` (F123, kind 3).* `checked_int_kind()` also returns 3 for a `%%`/`%/%` node with a FLOAT64 operand (the rest INT32/BOOL8/FLOAT64): a handler node like the checked integers (`apply_double_mod()`), not cudf's PYMOD/FLOOR_DIV. Operands are AST column references (cast in the tree) or AST literals (a unary minus of a literal is folded on the host, so `x %/% -2` is a literal divisor): no copies, no literal columns; fmod's remainder is materialized once (8 B/row) where several kernels or a column divisor's sign test read it. `%%` is `fmod(x, y)` (exact) plus `y` where the remainder and `y` have strictly different signs (R's branch for `|y| > 1/LDBL_EPSILON` and `x %% +-Inf` fall out), `+ 0.0` to turn fmod's -0 into R's +0, and NaN for `y == 0` (also for NA `x`: only overlaid when `x` can be null). A finite nonzero literal divisor (`|y| <= 2^63`) is one AST kernel (`+ y * adj`, `adj` 0/1, can't make a NaN of a finite `y`), and so is a column divisor with no NaN/Inf (INT32/BOOL8, or a FLOAT64 one whose sum is finite, `column_sum_is_finite()`; a sign flip restores R's -0 for `-0 %% y`, `y > 2^63`); otherwise `adj`, `r + y` and `r` are three kernels and a `copy_if_else`. An added zero term `x / y - x / y` gives R's NaN where the quotient overflows (left out for `|y| >= 1` literals and INT32/BOOL8 divisors), and a `1 - 2 * cond` factor on it gives R's -0 where R returns `x` itself (`x == +-0`, `|y| > 1/LDBL_EPSILON`). `%/%` is R's `myfloor()` value: `q = x / y` where `y == 0`, `q` is infinite or `|q| > 2^63` (R's threshold is `1/LDBL_EPSILON` on x86-64, checked with `tools/r`), R's `|q| < 1` rule, and otherwise `floor(q) + floorl(T / y)` with `T = x - P`, `P = floor(q) * y`, both rounded to long double (64 bits). That is not always the floor of the exact quotient (`floor(q) * y` can need 106 bits), so R's rounding is reproduced, not the exact floor. Every row first gets `RINT((x - fmod(x, y)) / y - adj)` (Python's float floor division, the floor of the exact quotient; `adj` = signs differ). It is R's value except (a) `|q| >= 2^50` (`x - mod` and the division round by more than 1/2), (b) rows where R's 64-bit `P` is off the exact product by more than the residual `x - floor(q) * y` (which is `mod` or `mod -+ y`), flagged as `mod != 0 && |mod| <= 2^-61 |x|` or `|y| - |mod| <= 2^-61 |x|` (such a residual is a multiple of `ulp(y) / 2`, so it needs `|floor(q)| > 2^10`), (c) `|y| < 2^-960`. One mask kernel and an `any()` look for those rows and R's `q` rows (usually none; an infinite column divisor is neither, as `fmod(x, +-Inf)` is `x` and the first pass gives R's `|q| < 1` rule; with nothing flagged the mask is reused as the `q` mask). The flagged rows are gathered (`apply_retention_mask`) into a sub-context, recomputed the way R does, and scattered back (`boolean_mask_scatter`); then R's `q` is copied in (`copy_if_else`). The recomputation (`fix` in `apply_double_mod()`) has exact pieces only: `floor(q) * y = p + e` by Dekker's product (the AST has no FMA; a literal of at most 26 significant bits needs no split), `d = x - p` (Sterbenz), `P = p + rint(e / g) * g` on the 64-bit grid `g = 2^-63 * ufp(p)` (half that below a power-of-two `p`; Rump's `ufp()`), `T = d - (P - p)`; below `|floor(q)| = 2^53` the answer is the sign of `T` against `y`, above it `n = rint(T / y)` and the exact `r = T - n * y` decide whether R's 64-bit `T / y` rounds up to `n`. A FLOAT64 divisor outside `[2^-960, 2^900]` is scaled by `2^-+128` there (x alike). A finite literal divisor `d` skips the mask when `x` is provably finite and `|x| <= 2^10 |d|`: a finite sum (`column_sum_is_finite()`: `minmax` alone compares with `<`, so a NaN can hide an infinity), then `minmax` (none for an INT32/BOOL8 `x` when the bound reaches 2^31). A power-of-two literal divisor makes the quotient and every product exact: `floor(x / y)`, minus 1 where `x / y` underflowed to 0 with signs that differ. Peak memory is 8 B/row for `%%` by a finite literal up to 2^63, for `%/%` by a power of two and for `%/%` by a literal under the skip; 16 B/row for `%%` by a finite column divisor; 17 B/row for `%/%` by a column or by a literal without the skip (the remainder, the result, a mask), 25 when some row takes R's `q`, 34 when every row is recomputed (the gathered operands plus `fix`'s `floor(q)`, `e` and `T`) and 58 when that needs a scaled divisor (measured with `gpu_alloc_tracking()`, 1e6 rows); 33 B/row for `%%` by a column holding NaN/Inf or a literal above 2^63 (the remainder plus three kernels). Nulls propagate through the AST, the gather and `copy_if_else`. Where R's `%%` warns "probable complete loss of accuracy" (`|x / y| > 1/LDBL_EPSILON`, finite) R's long-double value can't be reproduced; the `fmod` value is returned and nothing warns. Integer `%%`/`%/%` (kind 2) and `wday()` are unchanged; `ntile()` now builds `floor(a / b)` (dplyr's own step) instead of `%/%`, so it never reaches this handler. Eager `mutate()`, 1e7 doubles, min ms (ref `x / y` 0.38): `x %/% y` 5.5 (the mask is about 20 AST ops; 9.4 with one zero divisor, 28 when every row is recomputed), `x %/% 2` and `x %/% -2` 1.4, `x %/% 3` 1.8, `x %/% 0.1` 1.6, `x %% y` 5.1, `x %% 2` 1.0.
  - *`%in%` typing (F123).* `match()` compares in the common type of `x` and the set (logical < integer < double). The set is small and `x` is not, so the SET is rewritten to `x`'s type, not `x` lifted: for an INT32 `x` a double set keeps the whole values within the int range, for a BOOL8 `x` an integer/double set keeps 0 and 1 (as FALSE/TRUE); NA stays as `set_has_na`, anything else is dropped (an empty result is FALSE, or `is.na(x)` when the set has an NA). `TRUE %in% 4L` and `1L %in% 1.5` are FALSE and `int_col %in% c(4, 6)` costs what it did before (no n-row cast). A narrower set is cast up to `x`'s type as before. `replace_values()`/`case_match()`/`recode_values()` (`ir_parse_value_match_clauses()`, `ir_parse_replace_values()`) cast the left-hand values to `x`'s type like dplyr's `vec_cast()`; `ir_value_match_lossy()` makes a lossy literal return `NULL` (CPU, so dplyr raises its own error).
  - *Interval fast path (F61).* `fuse_checked()` also carries, per fused node, an interval `[lo, hi]` of its exact value over the valid rows: a literal is exact, a leaf column is its `cudf::minmax()` (nulls ignored, an empty/all-null column is `[0, 0]`; one call per column per evaluation, cached in `eval_ctx::range_cache`), and `+`/`-`/`*` combine intervals in INT64 (operands are inside the int32 range or the proof has already stopped). When every node's interval lies in +-`.Machine$integer.max`, no row can overflow and only the `value` pass runs (no `ok` tree, no `all()`, no host sync beyond the minmax reads). Anything else, including a leaf that is not INT32, takes the exact two-pass path unchanged. Measured at 5e6 rows (ms, before -> after): `x + y` 1.4 -> 0.8, `(x + y) * 2L - x` 2.6 -> 1.2; a chain whose bounds can overflow pays the minmax reads on top (about 8% slower).
  - *CSE (#17).* A call subtree that the evaluator would materialize twice is computed once. `cse::mark_list()` / `cse::mark_one()` (`inst/binding/src/expr_cse.hpp`) run at the start of `gpu_mutate_expr()` (over all the dots), `gpu_filter_expr()` and `gpu_compute_column()`, on the IR as it arrives from R: one bottom-up pass gives every call a 64-bit structural hash (op, argument names, meta, child hashes; a `col` is its bound index, so a column overwritten between two uses differs; a literal is its value bits, type and `na`), and only when two calls share a hash are they confirmed with `R_compute_identical()` using `identical(num.eq = FALSE, single.NA = FALSE)`'s flags (bitwise numbers, so 0/-0 and NA/NaN differ). Tags go on COPIES of the nodes (`cse = <id>`; `remap_virtual_col_indices()` clones them along), on the maximal repeats only: occurs >= 2 times and, in some occurrence, its parent occurs fewer times (top level = 0), so a repeated chain is tagged at its root. The pass lists the calls and stops unless two share an op name (nothing is hashed, only one small vector allocated), then hashes and stops unless two share a hash; nothing repeating returns the input SEXP untouched and leaves `eval_ctx::cse_on` false so the evaluator never looks for a tag. That is the common case and costs nothing measurable: `gpu_compute_column()` on `x * 2 + y` and `gpu_filter_expr()` on `x > 0.5` over 10 rows, 3000-call blocks with the pass on and off, read 35.2 vs 35.5 us and 56.9 vs 57.1 us (about 0.1 us either way), against a ~0.4 ms verb. (The first version marked in R and cost 11-20 us per verb, which failed that gate.) Because the pass sees one entry point's trees, sharing is within one call: an eager `summarise()` computes each temp column in its own `gpu_mutate_expr()` call and a rowwise data-dependent probe is its own `gpu_compute_column()`, so neither shares across calls (a repeat inside one temp is shared). `eval_ctx::cse_slots` maps id -> slot: `materialize()` of a tagged call returns the slot (and bumps `cse_reuse_counter()`, read by the internal `gpu_cse_reuse_count()`; `gpu_cse_enable(FALSE)` switches the pass off, for timing a build without it) or evaluates and stores it; `release_from()` erases entries at or above the mark; the memo is neither read nor written while `nan_leaves` is set (F55). *Checked chains.* On the F61 proven path a checked chain is one AST kernel, so a shared `i + j` column (4 B/row written and read, one more `compute_column()`) is the same hoist the design rejects for FLOAT64 `x + y`: an earlier version made every tagged checked child a leaf and measured `s = (i + j) * (i + j)`, `(i + j) * k + (i + j)` and `s = (i + j) * 2L, t = (i + j) - k` 8-16% slower. `fuse_checked()` therefore makes a tagged checked child (not the chain root itself) a leaf only where sharing can't lose (`cse_checked_is_leaf()`): the memo holds it; some occurrence evaluates it as a chain of its own anyway (`cse_materialized_anyway()`: one walk over every tree of the evaluation, the first time it is asked, charging the budget the way `fuse_checked()` does with sharing off; a top-level dot, the operand of anything but a fusable `+ - *` (`/`, a comparison, a handler argument, a `+ - *` that a double operand or a null literal keeps off the checked path) or a node past `kMaxFusedChecked`; `col`s are typed as they will be when their dot runs, from `eval_ctx::cse_types` = input types then the dots' declared output types, because later dots' IR is not remapped yet); or its chain doesn't fit the room left in this one (`checked_chain_fits()`). Otherwise it is fused, and only after the walk, when its own interval is known, is it converted: a subtree the proof doesn't cover (the exact path, where every use pays its range tests) is computed once from what was just built (`cse_push_checked()`: its value and its own tests `ct.oks[oks_from..]`), its nodes are taken back out of the parent chain (oks, budget, `proven` restored) and it is read as a leaf. No minmax is added for the decision: the interval comes from the leaves `fuse_checked()` would range anyway. A shared chain files what its readers need: a proven one its interval under its slot (`range_cache`, returned with the column by `apply_checked_int_add()` / `cse_push_checked()`, so a chain that reads the slot runs no `minmax()`; the interval is a superset of the column's, which can only send a chain to the exact path); an unproven one is `cse_unbounded`, so a shared use takes the exact path as it would fused instead of a `minmax()` of it (a later dot naming the slot still gets its minmax); one where some row left the range keeps R's NA in the slot for every other reader, but its shared chains read `cse_wrapped`: a view of the data without the null mask plus its BOOL8 tests, ANDed into theirs, because a null mask puts every kernel that reads it on libcudf's nullable AST path (`may_evaluate_null()` is per referenced column), which the fused subtree never paid: that cost 39% at 1e7 rows. The decision walks read the IR through the C API (`cse::scan()`, `cse_fusable()`, which types columns, literals and nested integer arithmetic itself and defers anything else to `checked_fusable()`): through Rcpp's name lookups `checked_int_kind()` costs about 1.5 us a node, and the walks cost 10-13 us per verb. Measured (median of 41-61 interleaved runs, `gpu_cse_enable()` on vs off; 1e7 INT32 rows unless stated): the three shapes above 0 reuses, on vs off within the order noise (off first: 0.887 vs 0.886 at 1e6, 1.454 vs 1.457, 1.711 vs 1.684, 2.118 vs 2.104 ms; two identical arms differ by up to 1.7%); `s = a + b, p = a * c, q = (a + b) * 2L - c` at 1e6 (perf id `int_arith_eager`'s shape, the top-level dot is shared) 0.997 vs 1.024 off first, 1.022 vs 1.002 on first; `s = a + b, q = (a + b) - c` whose interval leaves int32 at 1e6 0.99 vs 1.10; bounds that can overflow but no row does, `s = (bi + bj) * 1L, t = (bi + bj) - k` 4.07 vs 4.81 and the same as a `filter()` 4.73 vs 5.47; 16% of the rows overflowing 4.62 vs 5.08 (1% NA operands: 7.91 vs 8.22; the other use under `/`: 4.65 vs 5.42). Host cost when something is tagged and nothing is shared: 3-5 us per `gpu_mutate_expr()` call (10 rows), of which marking is 2.7-3.7. Every `eval_ctx` (the three entry points in `inst/binding/src/ops_expr.cpp`; `apply_double_mod()`'s gathered `sub` context only runs AST objects, never IR) has its own memo, and no slot is modified after `push()`. Measured at 1e6 rows, the mutate alone (`gpu_sync()`, `gpu_cse_enable()` on/off, median of 41 interleaved): `a = round(x, 2) + 1, b = round(x, 2) * z, c = round(x, 2) - y, d = round(x, 2) / 3` 2.0 ms against 4.2 (perf id `mutate_repeated_handler_eager`); a repeated `round(x, 2)` plus a repeated `if_else(id %in% ...)` over four dots 2.3 against 3.1. Hoisting cheap FLOAT64 arithmetic into a column (`(x + y)` twice) measured 14% SLOWER than recomputing it in the AST, so an AST-inlined subtree is deliberately not hoisted just because it repeats (build_ast() inlines it as before and only reaches the memo through its own `materialize()` calls); there is no per-op cost model.
  - *Warning.* The flag travels as an `int_overflow` attribute of the pointer returned by `gpu_mutate_expr()`/`gpu_filter_expr()`/`gpu_compute_column()`; `warn_int_overflow()` (R/lower.R) warns once per call, never from C++: at `lower_and_execute()` time, i.e. at the verb when eager, at `collect()` when lazy; summarise's temp columns are plan mutates on a lazy table (F101, `push_agg_temps()`), so theirs warns at `collect()` too, unless the verb-time route below runs (the table is then computed at the verb). An eager table still warns at the verb (`create_temp_column()`).
  - *cumsum().* `cumsum()` of INT32/BOOL8 scans in INT64 (cudf's SUM target type), one `minmax` says whether anything left the range, and only then are the rows from the first overflow of a group on nulled (second MAX scan) and `cumsum_overflow` flagged; `cummean()` desugars on `x + 0` (double).
  - *Window sum().* Window `sum()` of INT32/BOOL8 is declared INT32 (`type_window_int_sum()`); `gpu_window()` narrows like F34 and flags `sum_overflow` (FLOAT64 column): `lower_window()` then raises `cuplyr_error_sum_overflow` (`abort_sum_overflow()`) unless the node is flagged `ast_window(on_sum_overflow = "double")`. `gpu_window()`'s `sum_overflow` attribute has one flag per spec (out_pos), and a spec's own `on_sum_overflow` field, when present, overrides the node's. In dplyr only the overflowing groups' sums become doubles; the others stay integers and arithmetic on them still overflows to NA. One GPU column can't hold both, so every verb reruns exactly on the CPU where it can:
    - `mutate()`: eager `mutate_window()` catches the error and reruns the call through `gpu_fallback()`; a lazy table with an INT32 sum runs the whole call as eager (F80, see "Lazy by default"), so only a BOOL8 sum is left to a lazy plan, which lets the error through (F34's lazy rule).
    - `filter()`: `plan_window_stages(sums = "lenient")` keeps every sum INT32 so arithmetic on it is checked. Eager pushes the window nodes with `"error"` and reruns any overflow through `filter_window_fallback()`. Lazy pushes them with `"double"`: a top-level sum only turns FLOAT64 when it really overflows (the C++ evaluator types `col` operands from the real column), which is inexact only when another group's in-range sum meets overflowing integer arithmetic (known residual); a sum nested in another window call's arguments (`max(x * sum(y))`, `ir_nested_window_sum_keys()`) gets spec-level `"error"`, because a later stage was typed from its INT32, and fails at `collect()`.
    - `summarise()`: the window-argument path plans with `"int"`. A lazy table plans the window arguments of a call together in `resolve_deferred_agg_windows()`: one integer window `sum()` anywhere in that joint plan makes the call compute its pending ops and every window stage at the verb (the other arguments' stages and a bare window column included), and a call with none keeps its stages in the plan (F101). An eager table plans one argument at a time in `preprocess_agg_expressions()` and runs each stage when it is pushed; a lazy call that may emit empty groups (`summarise_wants_empty_groups()`: fixed keys, or `.drop = FALSE` with a factor key) is computed first (`summarise_with_empty_groups()`) and takes that eager route. On overflow either path raises `cuplyr_summarise_rerun`, and `summarise.tbl_gpu()` reruns the whole call with the original dots through `gpu_fallback()`.
    - The retries go through `retry_on_sum_overflow()` (R/execute.R), which holds back the attempt's warnings and drops them when the rerun takes over.

**Window calls over one value per group (F123).** dplyr evaluates a window call on the group's value and recycles the result, so `sum(n())` is `n()`, `var(n())` is NA, `lag(max(k))` is NA and `row_number(n())` is 1. The window machinery would run them over n broadcast copies. `ir_parse_quo()` therefore runs `ir_rewrite_group_scalar()` (R/ir.R) on every parsed expression that holds a window call: bottom-up, a window call whose first argument satisfies `ir_is_group_scalar()` (a scalar literal, `n()`, the `..cur_group_id..` helper column: the exact names `substitute_cur_group_id()` made, registered in `ir_group_scalar_state` by `ir_cgid_helper_scope()` until the verb's frame (`mutate_run()`, `transmute_run()`, `filter_run()`) exits, so quosures rebuilt by the if_any()/if_all()/across() expansions still see them (`check_across_predicate_piece()` registers its own typing helper for its own frame); a user column with a similar name is a column, an aggregate of anything, an elementwise call of those, a shift/scan/rank/rolling call of those; never a column, bare `row_number()` or a window temp) becomes the length-1 value (`ir_group_scalar_call()`): `sum`/`cumsum` -> the argument (BOOL8 via `cast_int32`), `var`/`sd` -> NA, `cumprod` -> `cast_float64`, `lag`/`lead` -> the argument for `n = 0`, else the default or a typed NA, `nth` -> the argument for `n` in {1, -1}, else NA, `row_number` -> `if_else(is.na(v), NA, 1L)`, `percent_rank` -> NA or `0/0` (NaN). A constant result stays tied to `v` (`ir_tied_const()`, `if_else(is.na(v), c, c)`): `filter()` reads a column-free, window-free IR as a constant it evaluates outside the mask, and `.keep = "used"` counts the columns `v` reads. `mean`/`median`/`min`/`max`/`first`/`last`/`n_distinct`/`cummax`/`cummin`/`min_rank`/`dense_rank`/`cume_dist` already give the length-1 answer and are left alone; `roll_*()`, a `lag()` default of another type, `lag`/`lead`/`nth` of a POSIXct (the result must keep `v`'s zone) and any window call with an `order_by` override (dplyr raises "`order_by` must have size 1") signal `cuplyr_group_scalar_cpu` (CPU, dplyr's own result or error). A type error of `v` leaves the call alone (the verb raises it, as before). The desugars decide before building their window calls: `cummean`, `cumall`/`cumany`, `consecutive_id` (`1L`, tied to the argument) and `ntile()` check `ir_is_group_scalar()` of their argument first, because their internal `row_number()`/`n()` must not be split from the call they belong to.

## The binding

The package is pure R (`NeedsCompilation: no`, no `src/`, no `LinkingTo`, no
`useDynLib`). Its C++ is a separate Rcpp library, the *binding*, built from
`inst/binding/` as `inst/binding/cuplyr.so` (DLL name `cuplyr`, so `R_init_cuplyr` and
the ALTREP registration are unchanged) and loaded by the package at the first GPU call
(not at `.onLoad`; see **Loading** below).

- **Build.** `make -C inst/binding` (what `tools/build` runs, through
  `cuplyr_ensure_optimized_dll()` in `tools/ensure-optimized.R`): runs
  `inst/binding/configure` when `src/Makevars` is missing, then `R CMD SHLIB` in `src/`
  (R's compiler and flags, `CXX_STD=CXX20` from Makevars; the objects stay in
  `src/`). configure writes `src/Makevars` from `Makevars.in` only when the content
  changed, and takes Rcpp's include directory (what `LinkingTo` gave) from
  `system.file("include", package = "Rcpp")` (`RCPP_INCLUDE` overrides it).
  `make -C inst/binding clean` removes objects, the .so and Makevars. Wheel mode
  (`CUPLYR_WHEEL_PREFIX`, #177) is configure's, unchanged. An old root `src/` with only
  build outputs in it (left by a merge) is removed by `cuplyr_ensure_optimized_dll()`.
- **Generated, by `tools/document`** (`tools/binding/generate.R`; never by hand):
  `inst/binding/src/RcppExports.cpp` (compileAttributes on a temporary skeleton, copied
  back only if it changed), `R/native.R` (the wrappers: ``.Call(.cuplyr_native$`_cuplyr_x`, ...)``),
  `inst/native-symbols.tsv` (`symbol<TAB>nargs`, one row per routine in `CallEntries`) and
  `inst/binding-source.sha256` (the hash of `inst/binding/` without build outputs;
  `test-parity-178-binding.R` recomputes it). Two runs in a row change nothing.
- **Loading** (`R/binding.R`, #180). `.onLoad` loads no native code and creates nothing: it
  gives every entry of `.cuplyr_native` (an environment) an active binding whose getter runs
  `cuplyr_require_backend()`. The first wrapper call, `has_gpu()` (unless `CUPLYR_DISABLE_GPU`)
  or `library(cuplyr)` (`.onAttach`) loads the first complete binding of: `CUPLYR_BINDING`
  (a missing file is an error naming it, no fallback); `binding/cuplyr.so` in the package
  (`cuplyr_package_binding_path()`; under `load_all()` `inst/binding/cuplyr.so`); the managed
  runtime of the lock (`cuplyr_install()`, R/runtime.R: `runtime/lib` preloaded in
  `cuplyr_load_order()` order with `local = TRUE`, then `binding/lib/cuplyr.so`; read-only).
  Every `dyn.load` goes through `cuplyr_dyn_load(path, local)`. A `cuplyr` DLL already in the
  session is reused, never loaded twice and never `dyn.unload()`ed (its column finalizers and
  the memory resource point into it). `getDLLRegisteredRoutines()` is compared with the
  manifest; `cuplyr_build_versions()` (`r`, `cuda_runtime`, `libcudf`) and
  `gpu_driver_version()` give the R, driver and (managed) libcudf checks. On acceptance every
  entry is replaced by its plain `NativeSymbolInfo` (no per-call check; wrapper form in
  `R/native.R` unchanged), then `cuplyr_backend_setup()` runs the set-up `.onLoad` used to do
  (option `cuplyr.gpu_available`, `memory_resource_install()`; neither under the switch).
  Failures are classed `cuplyr_error_backend_{not_installed,r_version,platform,no_driver,
  old_driver,corrupt,system_library,libcudf_conflict}` (all also `cuplyr_binding_error`), each
  message naming the fix. Failures before any `dyn.load` are re-checked on every call; those
  after one are kept in `.cuplyr_binding$failure` (no second dlopen). `.cuplyr_binding` holds
  `loaded`, `path`, `source`, `error` and `failure`. The rule for who reads what: the loader's
  decisions before any `dyn.load` are `cuplyr_backend_plan()` (`cuplyr_resolve_binding()`, the
  libcudf conflict, the runtime's load order; read-only); `cuplyr_backend_load()` fails with
  the plan's `problem` exactly. Every report (`cuplyr_backend_info()`, `check_deps()`,
  `verify_installation()`, `diagnostics()`) reads only `cuplyr_backend_state()` (loaded, else
  the failure kept for the session, else the plan's problem; `load = TRUE` first tries to
  load), so it can't disagree with the loader. `gpu_details()`, `show_gpu()` and `.onAttach`
  use the loader's own condition. A driver that reports CUDA version 0 after the binding
  loaded (the CUDA 13 runtime libraries load without `libcuda.so.1`) is refused by
  `cuplyr_check_loaded()` as `no_driver`, after the routines, R version and libcudf pin
  were checked. `cuplyr_elf_dynamic()` opens files through `cuplyr_open_binary()`, which
  turns R's warning into the error (the file and the cause named, nothing printed). The tools export
  `CUPLYR_BINDING=<worktree>/inst/binding/cuplyr.so` from `tools/lib.sh`, so every tool and
  child process runs the worktree's own build. Tests: `skip_if_no_gpu()` /
  `skip_if_no_binding()` load the backend on first use.
- **Adding a C++ entry point**: write it with `// [[Rcpp::export]]` in
  `inst/binding/src/`, run `tools/document` (regenerates the four files above, builds,
  roxygenises), and commit them with the C++.

## Source Map

### C++ Files
| File | Purpose |
|------|---------|
| `inst/binding/src/gpu_table.hpp` | The `tbl_gpu$ptr` payload (F57): `GpuTable` = a vector of `SharedColumn`s (a column view plus the owner of its memory, F61), `GpuTablePtr` (what the XPtr holds), `make_gpu_table_xptr()` (from a fresh `cudf::table` or from shared columns), `get_table_view()`, `get_shared_column()`, `share_column()`; see "Shared columns" |
| `inst/binding/src/memory_resource.cpp` | The RMM memory resource installed at the first GPU call (F57): `gpu_mr_install()`/`gpu_mr_exists()`/`gpu_mr_state()`/`gpu_mr_kind()`/`gpu_mr_release()`/`gpu_mr_release_threshold()`, plus `gpu_sync_device()` (`cudaDeviceSynchronize()` behind `gpu_sync()`); see "Memory resource" |
| `inst/binding/src/cuda_utils.hpp` | `check_cuda()` error helper |
| `inst/binding/src/r_strings.hpp` | R string <-> cudf boundary (F53): `r_string_utf8()`/`r_scalar_utf8()` translate every R string that becomes cudf data to UTF-8 (a "bytes" string is an error); `r_mk_utf8_char()` marks strings read back from cudf as UTF-8. Use them at any new site that sends R strings to cudf. |
| `inst/binding/src/ops_common.hpp` | `get_compare_op()` (used by `expr_eval.hpp`'s string-comparison handler) |
| `inst/binding/src/transfer_io.cpp` | `df_to_gpu()`, `gpu_collect()`, `gpu_head()`, `gpu_dim()`. Large strings (F97): `character_to_gpu()` gives the STRING offsets child INT64 when the column's bytes reach `cudf::strings::get_offset64_threshold()` (INT32 below; libcudf's own rule), and with large strings disabled `tbl_gpu()` refuses such a column before any upload (`check_string_columns_fit()` in `R/tbl-gpu.R` asks `large_strings_limit_if_disabled()` and `first_string_column_over()`, class `cuplyr_error_string_too_large`); `character_to_gpu()` keeps a plain C++ error as the backstop for its other callers. Collect is one converter, `collect_column()`, behind `gpu_collect()`, `gpu_head()` (a `cudf::slice` of the table) and the test hook `gpu_collect_slice()`; it never assumes `offset() == 0` (`HostValidity` reads the null mask at bit `offset()+i`; strings dispatch once on the offsets width and read chars from the first offset). Internal hooks `gpu_string_offsets_width()` and `gpu_collect_slice()` are not exported. Every column's bytes move through the staging pool of `inst/binding/src/transfer_staging.{hpp,cpp}` (see "Transfers (#8)"): fused converters fill a pinned chunk and build the validity words 64 rows at a time (`stage_rows()`/`upload_fixed()`), strings are scanned once (`scan_strings()`: validity, byte total, the "bytes" refusal, all before any device allocation) and streamed without a per-string allocation, downloads convert chunk by chunk (`download_convert()`/`download_copy()`) and apply nulls from the mask a byte at a time (`HostValidity::for_each_null()`). `factor_from_codes_cpp()` is the one-pass factor builder behind `factor_from_codes()` in `R/collect.R`. |
| `inst/binding/src/transfer_staging.{hpp,cpp}` | The pinned staging pool behind `tbl_gpu()` and `collect()` (#8) and the hooks `gpu_transfer_staging_info()`, `gpu_transfer_set_chunk_bytes()`, `gpu_transfer_set_max_buffers()`, `gpu_transfer_simulate_failure()`, `gpu_transfer_take_cuda_error()`, `gpu_transfer_release_staging()` (see "Transfers (#8)"). |
| `inst/binding/src/ops_filter.cpp` | `gpu_filter_bool()`, `gpu_filter_mask()` — CPU-eval fallback mask application only; every IR-parseable predicate now goes through `gpu_filter_expr()` (`ops_expr.cpp`) |
| `inst/binding/src/expr_eval.hpp` | Expression-IR evaluator shared by filter/mutate/summarise temp columns (`eval_ctx`, `ast_expressible()`, `build_ast()`, `materialize()`, `apply_handler()`); `recode_lookup` (F61, internal op built only by `ir_parse_recode()`): `recode()` with literal keys is one node whose key and value vectors are literals; the handler finds each row's key with one `cudf::inner_join` (null/NaN rows read as null never match; -0 matches 0), `gather`s the values and `scatter`s them over `.default`/`x`, then `.missing` takes the missing rows (5000 keys at 1e6 rows: 2-4.6 s -> 37 ms); `build_join_ast()` (Phase 7 J7) is a side-aware sibling for non-equi `join_by()` conditions — emits `column_reference(LEFT\|RIGHT)`, never retrofitted into `build_ast()` |
| `inst/binding/src/expr_cse.hpp` | #17: the common-subexpression marking pass (`cse::mark_list()`/`mark_one()`), run at the start of `gpu_mutate_expr()`/`gpu_filter_expr()`/`gpu_compute_column()`; see the *CSE* bullet under the expression engine |
| `inst/binding/src/int_sum.hpp` | `narrow_int_sum()`/`is_int_sum()` (F34/F42): INT64 total of an integer/logical `sum()` -> INT32, or FLOAT64 plus a flag when it leaves R's integer range; shared by `gpu_summarise()` and the window "agg" family |
| `inst/binding/src/ops_expr.cpp` | `gpu_compute_column()`, `gpu_filter_expr()`, `gpu_mutate_expr()` — the IR entry points |
| `inst/binding/src/ops_select.cpp` | `gpu_select()` |
| `inst/binding/src/ops_groupby.cpp` | `gpu_summarise()`. An ungrouped call (no group columns) builds one device-side constant INT32 key column and one sorted-keys `cudf::groupby::groupby` per call, shared by every aggregation and the quantile batch (F61; 6 aggregations at 1e7 rows 50.8 -> 7.2 ms). All `quantile()` aggregations of one call that read the same value column share one groupby request (`QuantileRequests`), so cudf sorts it once however many probabilities there are (F22: reframe's k rewritten dots). `median()` of a float column is one of them, at 0.5 (keeping median's NA propagation for na.rm = FALSE, not quantile's error); an integer median stays cudf MEDIAN. The value is R's type 7, which cudf LINEAR is not exactly: it blends `(1-f)*lo + f*hi` even at f = 0 (`0 * Inf = NaN`, noise next to a far neighbour such as 8 next to 1e9), where R takes `x[lo]`, and R's index `1 + (n-1)*p` rounds in two steps, so it can be whole where cudf's position is not. So EVERY quantile request (FLOAT64 and INT32 columns, and the float median) carries COUNT_VALID (once per request) + LOWER + HIGHER, each over all of the request's distinct probabilities at once (no LINEAR), and `QuantileRequests::type7()` recomputes R's index in separate (non-FMA) AST operations, with `n1 = max(count-1, 0)` once per request: a whole index takes its element (LOWER or HIGHER), the lower value is used wherever LOWER == HIGHER, and otherwise `(1-h)*lo + h*hi`, each product rounded. LOWER/HIGHER of an INT32 column are INT32 and are cast to FLOAT64 first. `type7()` does that arithmetic in chunks of whole groups (2^19 / K groups), each copied into one preallocated output, so a wide request holds LOWER, HIGHER, the output and one chunk; with a null in LOWER/HIGHER (an all-NA group under na.rm = TRUE) the output gets an all-valid mask that each chunk's copy writes, and its null count is taken once at the end. `take()` hands out a probability's G values, the K > 1 results gathered probability-major once. A quantile label is worked out on every call, never cached (it follows `options(OutDec)`): with the default digits it is written out with `formatC()` as `stats:::format_perc()` does; an explicit `digits` goes through `stats::quantile()` itself, whose `digits >= 1` check (and its warning past 50) sends the call to dplyr (`R/summarise.R`). GPU-computed NaN (`0 / 0`; an upload already turns R's NaN into null) is missing like in R: `inspect_float_column()` (one sum reduction as the gate, exact checks only when the sum isn't finite) finds NaN/Inf once per float column, and every na.rm = TRUE aggregation, plus min/max/median/quantile under na.rm = FALSE (`agg_reads_nan_as_null()`), reads the column with NaN made null, so quantile() errors and min/max/median give NA (R: NaN/NA). sum/mean/sd/var keep cudf's NaN; n_distinct/first/last/nth with na.rm = FALSE see the value |
| `inst/binding/src/io_csv.cpp` | #226: `gpu_csv_read()`, libcudf's CSV read as text plus readr's trimming, `na` strings and typed conversions (doubles with `bsd_strtod()` arithmetic); see "CSV scans" |
| `inst/binding/src/io_parquet.cpp` | F85: parquet probe / read (normalisation, INT_MIN nulling, the pushed AST filter) / write, footer netstrings and `ARROW:schema` time zones; see "Parquet scans" |
| `inst/binding/src/parquet_footer.cpp`, `.hpp` | #33: the fail-safe thrift walk of the footer that names the columns with untrusted statistics (`parquet_stats_untrusted()`); plain C++, no libcudf |
| `inst/binding/src/ops_arrange.cpp` | `gpu_arrange()` |
| `inst/binding/src/ops_reframe.cpp` | `gpu_reframe_expand()` (F22): wide one-row-per-group table -> k rows per group on the device (`cudf::repeat` for keys/size-1 results, `cudf::interleave_columns` for a size-k result, a `sequence % m` gather map for literals) |
| `inst/binding/src/ops_join.cpp` | join logic (equi hash joins, native `semi`/`anti`/`cross`/`right`, `gpu_cond_join()` for non-equi `join_by()` via `mixed_join`/`conditional_join`, `gpu_rolling_join()` for `closest()` (F24), `gpu_string_codes()` for non-equi STRING conditions) with the shared device-side sanitize→stable-sort→diag→`multiple=`-filter→gather/coalesce pipeline (`build_join_result()`) for dplyr row-order/cardinality parity |
| `inst/binding/src/ops_bind.cpp` | `gpu_bind_rows_aligned()`, `gpu_bind_cols_impl()`, `gpu_cast_column()`, `gpu_cast_to_string()`; factor fidelity (Phase 11 L2): `gpu_remap_codes()`, `gpu_decode_factor()` |
| `inst/binding/src/ops_gather.cpp` | vctrs support (F02): `gpu_handle_src()` (constant ALTREP source-id vector for row handles), `gpu_gather_rows()` (gather by (source,row) handles from one or several same-layout tables, NA -> null row) |
| `inst/binding/src/ops_rolling.cpp`, `inst/binding/src/ops_rolling.hpp` | F59: `roll_sum`/`roll_mean`/`roll_sd`/`roll_min`/`roll_max` for `gpu_window()`'s rolling family, in time independent of the window width: segments of w rows, a head scan plus a mirrored tail scan per segment (SUM, or MIN/MAX for van Herk min/max), sums of squares about a member of each window part, NA/Inf from prefix counts, sd overflow recomputed on a 2^-k-scaled column; exact INT64 integer sums; `roll_native()` holds the measured crossover widths below which `ops_window.cpp` keeps cudf's `grouped_rolling_window()`; the internal option `cuplyr.roll_path` (env `CUPLYR_ROLL_PATH`, read in `R/roll.R`, passed in each rolling spec) forces either path for tests and benchmarks. The algorithm is described at the top of the .cpp |
| `inst/binding/src/roll_median.cpp` | F59: CPU sliding median (`roll_median_cpp()`, a Fenwick tree over value ranks, O(n log n) whatever the width) behind `roll_median_sorted()` in `R/roll.R` |
| `inst/binding/src/gpu_info.cpp` | device availability/info; every memory read goes through `query_mem()`, which clears a failed call's CUDA error and honours the test hook `gpu_query_error_inject()` (#76: a device whose memory can't be queried is no GPU) |
| `inst/binding/src/ops_window.cpp` | `gpu_window()`: shift/scan/rank/agg windows; its rolling branch hands numeric `roll_*()` specs to `ops_rolling.cpp` and keeps `cudf::grouped_rolling_window()` only for what that file does not cover |
| `inst/binding/src/gpu_scope.cpp` | release scopes (F58): step and call scopes; free a user-level call's intermediate tables on return; `gpu_env_kind()`/`gpu_frame_find()`, the two environment tests of the stack walk (#126) |
| `inst/binding/src/oom_inject.cpp` | `gpu_oom_inject()` test hook (F58) |
| `inst/binding/src/cuplyr_mr.hpp` | cuplyr's memory-resource handle/node model on RMM's `resource_ref` API, with the 26.02 / 26.10 compat block (#94); see "Memory resource" |
| `inst/binding/src/cuplyr_compat.hpp` | The libcudf 26.02 / 26.10 API differences no single call covers, one block under `CUPLYR_CUDF_NEW_API`: `make_filtered_join()`, the `distinct_count` header (#94), and the ports of what 26.10 deprecates (#166): `apply_retention_mask()` (26.02 `apply_boolean_mask`), `nan_null_mask()` (the NaN-as-null mask only, no column copy; 26.02 `nans_to_nulls`), `slice_strings_range()`, `parquet_builder_column_names()`. Source calls the wrappers, never the deprecated names, and nothing in `src/` silences a deprecation (#146: `tools/check-deprecations` compiles every translation unit with `-Werror=deprecated-declarations`, and a test greps `src/` for `diagnostic ignored "-Wdeprecated`, `-Wno-deprecated` and the like). |

### R Files
| File | Purpose |
|------|---------|
| `R/tbl-gpu.R` | `tbl_gpu()`, `new_tbl_gpu()`, `is_tbl_gpu()`, `resolve_exec_mode()` (argument > `options(cuplyr.exec_mode)` > `CUPLYR_EXEC_MODE` > **lazy**, F80). `dim()`/`nrow()` of a lazy table with pending ops (a join/set-op result has a NULL `ptr`) run the plan on the GPU (`compute()`, no collect, caller untouched); `ncol()`/`NCOL()` are answered from the schema (`dim.tbl_gpu` checks that its caller is `base::ncol`/`NCOL`). Internal code that only needs a cheap size uses `base_dim()` (base table's dims, never executes). |
| `R/utils.R` | `gpu_type_from_r()`, `col_index()` |
| `R/io-csv.R` | #226: `read_csv_gpu()`, the header, the type guess (port of vroom's `guess_type__()`), `csv_lower_scan()`; see "CSV scans" |
| `R/io.R`, `R/pushdown.R` | F85: `read_parquet_gpu()`/`write_parquet_gpu()`, the scan record, `lower_scan()`, previews; the scan's projection and predicate pushdown (see "Parquet scans") |
| `R/tz.R` | POSIXct time zone metadata (F32): `tz_is_utc()`, `tz_fold()`, `tz_by_position()`/`tz_from_positions()`, `propagate_tz()`, `propagate_schema_meta()`, `restore_tz()`; see "POSIXct time zones" above |
| `R/col-attrs.R` | #21: `$col_attrs` (element names, extra attributes, one-column matrices): `col_attrs_extract()`, `col_attrs_restore()`, `col_origin()`, `carry_col_attrs()`; see "Column names and attributes" above |
| `R/execute.R` | unified execution helpers: `push_op()` (the sole exec_mode branch point; carries `groups` and `.drop` -- `.drop` only while a group column survives; `input_schema=` skips re-deriving a schema the caller has, `carry = FALSE` leaves the frame metadata to the caller), `push_chain()` (an eager verb's several nodes as one execution, see "Eager chains"), `input_node()`, `current_schema()` (the stored `$schema`, see "Schemas of lazy plans"), `infer_schema_full()`, `infer_push_schema()`, `propagate_groups()`, `propagate_factor_levels()`, `auto_name_dots()`, `dot_label()` (the one naming rule for an unnamed dot: dplyr's `as_label()` with infix labelling off; every auto-naming site uses it), `quo_is_variable_reference()`/`dots_need_mutate()`/`variable_reference_names()` (dplyr's two-branch `add_computed_columns()` rule, used by `distinct()`, `count()`/`add_count()` and `group_by()`), `cuplyr_fallback_notify()`, join analogues `join_input_node()`/`push_join()` |
| `R/ir.R` | Expression IR shared by filter/mutate: `ir_parse_quo()`, `ir_cols()`, `ir_cost()`, `ir_is_const()`, `ir_bind()`, `ir_infer_type()`, `ir_call_registry` |
| `R/filter.R` | filter verb — parses expressions via `ir_parse_quo()` into `make_predicate()` records, builds one `ast_filter` node via `push_op()`; constant expressions (TRUE/FALSE/vectors) are evaluated in R, not the GPU IR path; an ungrouped call's logical vectors (F79) are sized against the input, combined with `&` into one mask, and applied by `filter_eval_mask()` (mask-only call) or as one temp BOOL8 column (`ir_vec`) next to the other predicates, so every dot sees the same rows |
| `R/mutate.R` | mutate verb — parses expressions into `make_mutate_expr()` structs, builds one `ast_mutate` node via `push_op()`; type inference lives in `R/ast.R::infer_mutate_output_type()` |
| `R/verb-errors.R` | The error call and missing-column errors every verb shares (#13). `verb_error_call(frame)` is dplyr's `dplyr_error_call()` walk started at the user-level call (`gpu_entry_frame()`): the frame of `filter()`/`count()`/`add_tally()`, following dplyr's `.__dplyr_error_call__.` bindings; every error cuplyr raises itself uses it as `call =`. `gpu_fallback()` runs its `expr_fn` through `fallback_error_call()`, which binds that frame as `.__dplyr_error_call__.` in the closure's frame, so dplyr's own errors on any CPU route report the user's verb (only `nest_join()`, which dplyr reports from its own frame, checks the join columns itself first). `mutate_dot_error()` (R/mutate-errors.R) also serves `filter()` (its dot loop in `filter_run()`; an `if_any()` expansion error) and `summarise()` (an `across()` expansion error); `summarise_missing_column_check()` raises a summarise dot's unbound name or `.data$col` before any fallback is decided. `certain_eval_walk()` is the walk: it follows R's evaluation order through an allowlist (`certain_head_rule`, a comment per entry on why), only when the head is that function as found from the dot's environment (or `base::`/`stats::`/`dplyr::` it): builtins and `log()`/`round()`/`signif()` evaluate every argument in written order; `mean()`/`median()`/`quantile()`/`IQR()`/`first()`/`last()`/`nth()` force `x` first and the walk reads only `x` (the `...` of a generic may never be forced, and `mean.default()` returns before reading `na.rm` for a non-numeric `x`); `var()`/`sd()`/`mad()` read `na.rm` before `x`, so `x` only when every other argument is a literal; `n()`; `n_distinct()`'s unnamed arguments. Verdicts: a name no column has and bound nowhere ("object not found"), a name bound to a missing function argument (R's error from evaluating it, `missing_arg_error()`; `mget()` reads the binding where `get()` would raise), a call whose function is found nowhere from the dot's environment ("could not find function", except for the heads dplyr rewrites itself, `certain_syntax_heads`), `.data$col`. A verdict needs everything evaluated before it to be certain not to fail: column lookups and literals, and calls that return one number or logical on such inputs (operators and math on numeric columns, `mean()`/`median()`/`var()`/`sd()`/`mad()` of `x` with at most a literal `na.rm`, `n()`, `n_distinct()` of one vector, `first()`/`last()` of `x` alone, which keep x's kind). Anything else (another call, `...`/`..1`, an unforced promise or active binding, `.env$v`, a string column fed to an operator, an error inside the walk) stops the walk with no verdict (`certain_walk()`, the verdict in `state$hit`). Across dots: a dot is only checked when every dot before it is certain to evaluate without an error to a vector (dplyr would report that one first; a function value is dplyr's error at its dot) and to make known columns: its name, or its label when unnamed and certainly atomic (a data frame would be unpacked); a dot certain to be NULL makes none and is skipped; the check ends at the first dot that isn't (so `summarise(d, a = log(g), b = mean(xx))` takes its normal route and dplyr's error names `a`). A dot that reads only columns is not walked at all (one `all.vars()` per dot), so a misspelt function there takes the normal route. The same walk raises `arrange(d, .data$xx)` and `arrange(d, xx + 1)` natively (`expr_first_certain_missing()`). `count()`/`add_count()`/`distinct()` parse their computed keys with `parse_key_ir()`, under `computed_key_error()` (dplyr's `dplyr:::mutate_error` "In argument: `<key>`." with the user's name, no group bullet: dplyr computes keys on the ungrouped data); a key the parser leaves to dplyr (`computed_key_to_cpu`: a `&&` of a column, a vector constant inside a larger expression) gives NULL and the call goes to dplyr. `group_by()`'s mutate() of computed dots names unnamed ones by their label; `group_by_mutate_error()` gives its error back the dot as the user wrote it; a variable reference no dot made after a pick()/computed dot is the mutate's error (`group_by_abort_unbound()`). Known limit: `group_by(d, pick(x), xx, yy + 1)` reports `yy + 1` (the mutate of the computed dots runs before the references are checked), where dplyr reports `xx`. `arrange()` raises `dplyr:::mutate_error` "In argument: `..<i> = <key>`." itself (`arrange_abort_missing()`); a name bound outside the table is not missing (a NULL is dropped, anything else runs on dplyr). `stop_data_pronoun_missing()` has rlang raise its own `.data$col` error. `eval_relocate_dplyr()` is dplyr's `eval_relocate()` ("Can't select columns..."). `check_join_cols_unique()` also raises dplyr's "Join columns in `x` must be present in the data.". There is no "did you mean" hint, as in dplyr. |
| `R/mutate-errors.R` | dplyr's error context for `mutate()`/`transmute()` (#30), built like dplyr's own `dplyr_error_handler(i_sym = "i")`: `parse_mutate_dots()` (phase "eval") and `expand_across_dots()` (phase "expand") run their dot loop inside one `withCallingHandlers(error = )` whose handler (`mutate_dot_error()`) reads the loop's `i` from the loop frame, and the user's dots, table and groups from the frame of `mutate_run()`/`transmute_run()` (names `user_dots`, `.data`/`fallback_data`, `verb_groups`/`by_given`/`eff_groups`); nothing is recorded per call or per dot. It re-raises as `dplyr:::mutate_error` ("In argument: `<label>`.", the group bullet unless the dot is an unnamed `across()` without `...` being expanded or the table has no rows, parent = the error or, for an across()/if_any() that failed computing a column, dplyr's "Can't compute column" layer, call = `verb_error_call()`, the user's call). cuplyr's own runtime errors (`mutate_error_passthrough`) and rowwise calls (whose native attempt abandons on any error) are not wrapped. CPU routes (`gpu_fallback()` closures, `mutate_vector_size_error()`) call dplyr through `cpu_verb_call()`, which binds dplyr's `.__dplyr_error_call__.` in the calling frame to the environment of the `mutate.tbl_gpu()`/`transmute.tbl_gpu()` frame on the stack (`cpu_verb_frame()`), so dplyr builds and signals its own errors and warnings with the user's call as written (`mutate()`, `dplyr::mutate()`); bound to a call object instead, dplyr's warning handler fails (`trace_back(bottom =)` takes a frame). With no verb frame on the stack (a plan run at `collect()`), an error naming `dplyr::mutate()` is re-signalled through `rlang::cnd_signal()` with `call(verb)`. The across() selection's "`.fns` first" check (`across_resolve_or_fns_first()`) and `resolve_across_cols()`'s "a dropped column broke it" check decide inside `withCallingHandlers()` and leave through a restart, so a selection error is never re-raised with base `stop()` (it keeps rlang's format and `last_error()`). |
| `R/select.R` | select verb — parses tidyselect, builds one `ast_select` node via `push_op()` |
| `R/arrange.R` | arrange verb — parses sort specs (incl. `.by_group`), builds one `ast_arrange` node via `push_op()` |
| `R/group-by.R` | `group_by()`, `ungroup()`, `group_vars()` — metadata-only, no AST node |
| `R/reframe.R` | native `reframe()` (F22): `reframe_native_plan()` screens the dots (`quantile(x, <const probs>, na.rm=)`, `range(x, na.rm=)`, column-free literals, scalar aggregations; anything else, and any sequential/`across()`/`pick()` dot, is the whole-call CPU fallback, decided before GPU work), rewrites each size-k dot into k scalar aggregations, runs `summarise_impl()` for the WIDE table, then pushes one `ast_reframe` node (barrier; `lower_reframe()` -> `gpu_reframe_expand()`). Call heads must resolve in the quosure env to the real function (a user's own `range` goes to the CPU), literals are plain vectors without `dim`. `reframe_wide_dots_ok()` is a POSITIVE allowlist, so reframe() doesn't inherit plain summarise()/IR/window divergences: each wide dot is `n()` or `sum/mean/min/max/sd/var/median/quantile(arg, na.rm = <literal>)`, `arg` a bare column or a column-reading expression walked by `reframe_arg_info()` over INT32/FLOAT64/BOOL8 columns, literals and `reframe_arg_fns` only (no window/aggregate call, no `^`/sqrt/log, no string operand; comparisons, `!`, `&`, `|`, is.na() only on NaN-free integer/logical operands, since a GPU NaN compares as a number), with per-aggregation types (`reframe_agg_arg_types()`: median() doubles only, quantile() INT32/FLOAT64, a bare timestamp, or a bare STRING under `session_collation_is_c()` (R/utils.R), only for min()/max()). The k dots of one expression share one summarise temp column (`preprocess_agg_expressions()` reuses a temp column for an identical parsed IR whose `keep_bool` matches, and a window argument's resolved bare column whatever the `keep_bool`). A 0-group table with a size-k result raises vctrs' "Can't recycle" at lowering. `%%`/`%/%` of an integer by a double is native only for a finite, non-zero, whole literal divisor with |d| <= `.Machine$integer.max` (exact on the GPU); a fractional divisor (`1L %/% 0.1` is 9 in R, floor(x / y) gives 10) is the CPU's. A `sum()` of an INT32 argument can leave R's integer range (a double in dplyr), which a lazy plan can't type, so `reframe_wide_dots_ok()` returns the names of such dots (`plan$int32_sum`): on a lazy input the call computes the pending ops and runs the wide summarise eagerly (the reconcile in `summarise_impl()` widens the type), then the reframe node goes back to lazy; with pending ops this fires the `cuplyr_fallback_notify()` notice naming just those user-facing dots, mirroring `summarise_run_now()`. The wide step suppresses `notify_materialization()` notices (summarise's early compute of pending ops) |
| `R/summarise.R` | summarise/groupby verb — `parse_aggregations()` builds aggregation structs (cudf-accepted function names), builds one `ast_summarise` node via `push_op()`; temp-column preprocessing for expressions inside agg calls |
| `R/join.R` | join verbs — parse join spec (incl. `join_by()`, equi and non-equi) via `parse_join_by()`, dispatch through `push_join()` (join analogue of `push_op()`); `build_join_schema()`, `build_join_output_info()` (propagates `factor_levels` keyed by post-suffix output name, Phase 11 L2), `check_join_cardinality()` (`multiple=`/`unmatched=`/`relationship=`); `join_by_natively_supported()`/`join_by_rolling_native()` is the positive allowlist for non-equi shapes (see Join-Specific Notes); routes two `closest()`s, `closest()` next to another inequality, factor/logical/Date-vs-POSIXct rolling keys, STRING-vs-non-STRING non-equi conditions, degenerate `suffix=c("",...)` collisions, and same-named equi keys that are factor-typed on both sides with different level sets (`join_factor_key_levels_conflict()`) to the notified CPU fallback (`join_route_to_fallback()`) |
| `R/rows.R` | `rows_insert/append/update/patch/upsert/delete` (F26): one driver `rows_run()`: dplyr's check order (`check_dots_empty`, in_place, `auto_copy`, so a non-GPU `y` needs `copy = TRUE`), then the real dplyr verb on 0-row `gpu_proto()` tables for every schema-level error/message (messages held back and replayed only if the native path completes; a CPU fallback makes dplyr emit them itself). `rows_native_ok()` is the positive allowlist (BOOL8/INT32/FLOAT64/STRING/Date/POSIXct, y column = x's type or INT32 to FLOAT64, BOOL8 to INT32/FLOAT64, equal named/UTC zones, no `fixed_keys`); anything else and every data-dependent error (conflict, unmatched or duplicated y keys, found with anti_join/distinct row counts) goes to `gpu_fallback()` so dplyr gives the result or the exact error. Native = `bind_rows_gpu`, `anti_join`, `left_join` of x with y's value columns under temp names plus a matched marker, then `if_else()` per column (`rows_patch_from()`): update takes y's value on a matched row; patch fills only a missing x value (FLOAT64: `is.na(v) | !(v == v)`, so a GPU-computed NaN counts) and takes a FLOAT64 y value only when it isn't missing itself (`if_else(t == t, t, NA_real_)`: x and y both missing gives NA like dplyr's `coalesce()`, never NaN); x's groups/frame meta/exec mode restored by `rows_finish()`. A `.drop = FALSE` `rows_delete()` that empties a group stores x's `slice_group_keys()` as `fixed_keys` (`rows_delete_keys()`, only when the distinct group-key count drops, like `result_fixed_keys()`); a repeated `by` column (`by = c("id", "id")`) goes to the fallback. A proto error with a logical y column against a character/Date/POSIXct x column falls back (an all-NA logical casts in dplyr, a 0-row proto can't tell) |
| `R/bind.R` | `bind_rows()`, `bind_cols()` (plain functions, not S3 generics, so `!!!` splices work; errors cite the user's call; `bind_rows()` keeps the first input's groups/`.drop` and NA-pads zero-column inputs; `bind_cols()` follows vctrs' size rules: size-1 recycles, zero-column inputs give their size) with schema unification; `compute_unified_schema()` computes a factor level UNION (Phase 11 L2 Bug 2), `align_to_schema()`/`cast_column()` remap (`gpu_remap_codes()`) or decode (`gpu_decode_factor()`, Bug 3) factor columns as needed |
| `R/collect.R` | pulls data to R, warns on INT64 precision loss. `collect_frame()` is the UNGROUPED tibble (what every internal caller that needs rows uses: fallbacks, pull, sets, joins, vctrs, `$`); `collect()` = `collect_frame()` + `dplyr::grouped_df()` with the table's `.drop` (dplyr/dbplyr contract: a grouped tbl_gpu collects grouped). `as.data.frame()`/`as_tibble()` (ungrouped)/`as.list()`/`as.matrix()` also go through `collect_frame()` |
| `R/generics.R` | dplyr backend generics (`dplyr_col_modify()` etc.), `[`, and the base-R object contract (F04): `$`, `[[`, `$<-`, `[[<-`, `[<-`. For user code `gt$x` / `gt[["x"]]` fetch ONE column (ungroup + select + collect), `gt$x <- v` / `gt[[j]] <- v` are a GPU column modification (`gpu_assign_column()` -> `apply_col_changes()`: upload the new columns, `bind_cols()`, reorder; exec_mode and surviving groups kept), `[<-` and cell assignment are loud errors pointing at `mutate()`. Subscript checks, recycling and messages are tibble's own, run on a placeholder "stub" tibble; `[[`, `[[<-` and `$<-` take `(x, ...)` and forward the user's original promises to tibble (subscripts are evaluated once, in their own frame; labels in messages stay the user's expressions). A plain non-missing length-one `$<-`/`[[<-` value becomes a literal `mutate()` (a lazy plan is extended, not run); `x[[i, j]]` gathers one row on the GPU. **Internal fields**: a field name (`tbl_gpu_fields`) read/written by package code (caller's `topenv()` is the namespace, or its env chain below the global env holds the test marker `.cuplyr_internal_access` from `tests/testthat/helper-gpu.R`) is the raw list element; anything else (user code, other packages, global-env functions) gets the column. Code that must reach a field from elsewhere uses `unclass(x)$field` |
| `R/compute.R` | `compute()`, `collapse()`, `as_lazy()`, `as_eager()`, `show_query()`, `explain()` — `compute()` (via `compute_plan()`, which `collect()` also uses) is the only caller of `optimize_ast()` that runs a plan; the plan text (`plan_node_text()`) calls it too, to print what would run |
| `R/plan-text.R` | the readable plan `show_query()`/`explain()` print, and the CPU-step history (`plan_origin()`): see "Plan text (#10)" |
| `R/ast.R` | AST node constructors (`ast_source`, `ast_filter`, etc.), `node_schema()` methods, `infer_schema_from()`/`infer_join_schema()` (schema from a known input schema) and the schema memo (`infer_schema_memo()`), see "Schemas of lazy plans". The exported `infer_schema()` is deprecated (soft-deprecated in 0.3.0): package code must not call it, internal code uses `node_schema()` |
| `R/optimizer.R` | AST optimization passes (projection, filter pushdown, fusion) — runs only via `compute()`, never on the eager single-op path |
| `R/lower.R` | `lower_and_execute()` — the single execution path for every AST node in both eager and lazy modes |
| `R/gpu-memory.R` | memory reporting and GC helpers: `gpu_memory_state()`, `gpu_gc()`, `gpu_sync()`, and the load-time resource switches (`memory_resource_config()`, `memory_resource_install()`, called by `cuplyr_backend_setup()` when the backend first loads) |
| `R/gpu.R` | `has_gpu()`, `gpu_details()` |
| `R/print.R` | `tbl_sum.tbl_gpu()` (the header; group count from `count_groups()`, counts through `count_label()` with pillar's thousands mark), `format.tbl_gpu()` and `print.tbl_gpu()` (`print()` writes the lines of `format()`). The header is pillar's own `tbl_format_header()` (`tbl_gpu_header()`); the body is pillar's `glimpse()` of `preview_frame()`, the first 10 rows from one `gpu_head()` call finished by `finish_collected_frame()` (R/collect.R, shared with `collect()`), at `body_width()`. `refresh_pillar_colours()` refreshes pillar's colour cache before anything is styled. A lazy table with pending ops runs `compute()` once inside `tryCatch` and shows the result with `A tbl_gpu [lazy]` in line 1 and `lazy_footer()`, wrapped like pillar's footers (`wrap_text()`); nothing is cached. A plan over a parquet file is not run (`scan_plan_kind()`): a bare scan or select/rename chain previews its first rows, anything else prints `unmaterialized_lines()`. A failing plan (any error, OOM included) prints `lazy_failure_lines()`: `??` header, grouping, schema, pending-step count, message. `glimpse.tbl_gpu()` (R/glimpse.R) uses the same preview plus `Rows:`/`Columns:`/`Lazy:` lines. Nothing pending: the eager print. |
| `R/rowwise.R` | rowwise tables (F49): `is_rowwise_gpu()`, `rowwise.tbl_gpu()`, the CPU route `rowwise_cpu()`, the all-or-nothing native attempt `rowwise_attempt()`, the horizontal-aggregate rewrite `rowwise_rewrite_dots()`, rowwise `summarise()` -- see "Rowwise tables" |
| `R/vctrs.R` | vctrs contract (F02): `vec_proxy()` returns a two-column frame of row handles (`.src` = integer source id, constant ALTREP `gpu_handle_src()`; `.row` = `seq_len(n)`), so `vec_size()` is O(1); `vec_restore()` decodes them into one GPU gather. Source registry holds sources weakly with ids that are never reused; `vec_proxy()` also pins the source strongly until the enclosing vctrs entry closure (innermost non-generic vctrs frame, `vctrs_entry_frame()`) returns, because vctrs copies handle values out of the proxy and may drop the table before restoring. A dead source is a loud `cuplyr_error_vctrs_dead_source`. `vec_proxy_equal/compare/order` and cross-layout casts collect (via `cuplyr_fallback_notify()`); `vec_ptype2`/`vec_cast` against tbl_gpu/tibble/data.frame (result stays a tbl_gpu); `length.tbl_gpu` = number of columns. `names()`/`names<-` answer vctrs (row names) with NULL / no-op, see `called_from_vctrs()` in `R/tbl-gpu.R`. `dplyr::bind_rows()` and `dplyr::bind_cols()` on a tbl_gpu return a tbl_gpu (plain, named inputs, `.id`, a data frame among the inputs): dplyr's binders are delegated to cuplyr's own bind (F47, `vctrs_delegate_dplyr_binder()`). Only a direct `vctrs::vec_rbind()`/`vec_cbind()` on a tbl_gpu raises `cuplyr_error_vctrs_bind_unsupported`; `purrr::list_rbind()`/`list_cbind()` error before cuplyr runs; incompatible column types give vctrs' own `vctrs_error_incompatible_type`, as in dplyr. The binders live in `cuplyr::bind_rows()`/`bind_cols()` (`R/bind.R`: `bind_rows_inputs()`/`bind_cols_inputs()` replicate dplyr 1.2.1's argument flattening -- single-bare-list unwrap, `vctrs::obj_is_list()` splicing, NULLs dropped -- then any tbl_gpu among the inputs routes to the GPU and everything else goes to dplyr unchanged). A lazy input's `compute()` is memoized per vctrs entry call (`vctrs_computed()`), released with the pins |

### Benchmark Files
| File | Purpose |
|------|---------|
| `benchmark/benchmark_memory.R` | lazy vs eager memory/time comparison |
| `benchmark/benchmark_filter_pushdown.R` | auto vs manual filter placement |

## Implementing a New dplyr Verb

### Step 1: C++ Implementation (`inst/binding/src/ops_<verb>.cpp`)

```cpp
#include "gpu_table.hpp"
#include "cuda_utils.hpp"
#include <cudf/...>  // operation-specific headers
#include <Rcpp.h>

using namespace Rcpp;

// [[Rcpp::export]]
SEXP gpu_<verb>(SEXP xptr, /* params */) {
    using namespace cuplyr;

    // 1. Get table view
    Rcpp::XPtr<GpuTablePtr> ptr(xptr);
    cudf::table_view view = get_table_view(ptr);

    // 2. Validate inputs
    if (col_idx < 0 || col_idx >= view.num_columns()) {
        Rcpp::stop("Column index out of bounds: %d", col_idx);
    }

    // 3. Perform cuDF operation
    auto result = cudf::some_operation(view, ...);

    // 4. Return new table
    return make_gpu_table_xptr(std::move(result));
}
```

### Step 2: R wiring (verb -> AST node -> lowering)

Verbs never call C++ directly. A verb parses its arguments, builds ONE AST
node on `input_node(.data)`, and hands it to `push_op()` (`R/execute.R`), the
only place that branches on eager vs lazy. Execution happens in
`R/lower.R::lower_and_execute()`. `select()` is the smallest real example:

```r
# R/ast.R -- constructor + schema inference
ast_<verb> <- function(input, ...) ast_node("<verb>", input = input, ...)
node_schema.ast_<verb> <- function(node) { ... }   # output names/types, via infer_schema_from()

# R/<verb>.R -- the verb
#' @export
#' @importFrom dplyr <verb>
<verb>.tbl_gpu <- function(.data, ...) {
  schema <- current_schema(.data)          # schema after pending lazy ops
  # ... parse/validate args against `schema`
  push_op(.data, ast_<verb>(input_node(.data), ...))
}

# R/lower.R -- add a case to the switch(ast$type, ...) in lower_and_execute()
lower_<verb> <- function(ast, source_ptr) {
  input_ptr <- lower_and_execute(ast$input, source_ptr)
  input_schema <- infer_schema_memo(ast$input)
  gpu_<verb>(input_ptr, ...)               # 0-based column indices
}
```

If the optimizer must reason about the new node (projection pruning, filter
pushdown), teach `R/optimizer.R` about it too, or make sure it is treated as a
barrier. Joins use `join_input_node()`/`push_join()` instead.

### Step 3: Update Exports

Run `tools/document` (it runs `tools/binding/generate.R`, which runs
`Rcpp::compileAttributes()` on a temporary skeleton; then it builds and runs roxygen,
under the GPU lock). Never hand-edit `NAMESPACE`, `inst/binding/src/RcppExports.cpp`,
`R/native.R`, `inst/native-symbols.tsv` or `inst/binding-source.sha256`: they are
generated, and every change under `inst/binding/` needs a `tools/document` run (the
recorded source hash is checked by `test-parity-178-binding.R`). See "The binding".

### Step 4: Tests (`tests/testthat/test-<verb>.R`)

```r
test_that("<verb>() basic case works", {
  skip_if_no_gpu()

  df <- data.frame(x = c(1, 2, 3))
  gpu_df <- tbl_gpu(df)

  result <- gpu_df |>
    dplyr::<verb>(...) |>
    collect()

  expect_equal(result$x, expected)
})
```

## AST & Lazy Evaluation

### One execution path
Every verb follows the same shape: parse its arguments, build **one** AST
node wrapping `input_node(.data)`, and hand it to `push_op()` (or, for
joins, `push_join()`) in `R/execute.R`. `push_op()` is the *only* place
that branches on `exec_mode`:
- **lazy**: the node is stored as the new `$lazy_ops`; no GPU work happens.
- **eager**: the node is lowered and executed immediately via
  `lower_and_execute()` (`R/lower.R`), with no optimizer pass — a
  single-op AST has nothing to optimize, and running the optimizer eagerly
  risks routing a multi-predicate filter through the fused kernel
  incorrectly (see design decision D2 in
  `scratchpad/unification_design.md` if present).

`optimize_ast()` (`R/optimizer.R`) only ever runs from `compute()`, which
is invoked by `collect()`/explicit `compute()` calls on a
lazy table with pending ops (`show_query()`/`explain()` optimize a plan only to
print it). `R/lower.R::lower_and_execute()` is the single
execution path for every AST node in both schedules — there are no
separate eager/lazy implementations (`*_lazy()`/`*_one()` functions) per
verb any more.

### Plan sharing (#110)
A table a lazy plan uses more than once (a self-join, a table joined again
further up) runs once per `collect()`/`compute()`, as dplyr evaluates a data
frame once however often it is used. Only `compute_plan()` does this
(`R/plan-share.R`); `explain()`/`show_query()` print the plan as written and the
eager path has nothing to share. A plan with no join node pays one walk of its
`$input` chain.
- **Detection**: `plan_share(ops, fallback)` walks the plan as a DAG. "The
  same step" means the same R object: a join side is the plan object the user's
  table holds (`join_input_node()` returns `tbl$lazy_ops` unchanged, never a
  copy), so `x <- mutate(t, ...); inner_join(x, x)` holds one object twice,
  while two pipelines written separately (the same text typed twice, or two
  `read_parquet_gpu()` calls on one file) are two objects and stay two
  evaluations, as in dplyr. Nothing is compared by content (no `identical()`:
  equal content is not "the same verb call"). A node is keyed by `obj_address()`
  plus the address of the fallback pointer in effect (`x$ptr` at the root, a
  join side's `left_ptr`/`right_ptr` when it has one, as `lower_join()` uses
  them); a key reached through two or more parent edges is shared and its
  children are walked on the first visit only. A source that does no work (it
  has a `source_ptr`, or no scan) never is.
- **Cut**: every occurrence becomes a stub `ast_source(<schema>, shared = id)`;
  the shared bodies (themselves cut) are listed in consumer order.
- **Optimize**: `plan_share_optimize()` optimizes the main plan, then each
  definition with `optimize_with_barriers(body, required)`, `required` = the
  union over every occurrence of its stub of the `pruned` select on it (a bare
  stub: all columns). A filter only one consumer applies above the shared input
  therefore runs on its result instead of being pushed into it. The body is
  optimized under that barrier rule alone, so a `mutate()` column no consumer
  reads is still computed there (as dplyr evaluates it). Exception
  (`plan_share_plan()`): a shared definition that is a bare parquet scan, every
  occurrence of which has a filter directly on its stub (or on the pruning
  select on it) that the reader takes predicates of (`scan_absorb_filter()`
  on the scan pushes something), is not shared: `plan_share(exclude = )` cuts
  again without it and each side reads the file with its own predicate
  pushdown, as before sharing. One occurrence read unfiltered (or through a
  filter the reader can't take, or with the pushdown off) keeps the single
  read, and so does a scan whose read may round a value
  (`parquet_scan_may_round()`: a DECIMAL32/64/128 or TIMESTAMP_NANOSECONDS file
  type among the columns the optimized definition's scan reads, the only
  sources of the reader's `lossy` flag): each read would raise the precision
  warning (`parquet_raise_read_issues()`).
- **Lower**: `lower_and_execute()`'s `"source"` case reads the `shared` field
  first and calls `lower_shared()`, which lowers the definition once, with the
  fallback pointer recorded for it (`.shared_run$fallbacks`), and caches the
  pointer in `.shared_run$ptrs`. `compute_plan()` saves/restores
  `.shared_run` (nested runs) and makes `ptrs` fresh inside the
  `wrap_gpu_call()` expression, so an OOM retry never reads the first attempt's
  released tables. No lowering function frees or changes an input table.
- **Computed at the verb**: a verb that computes one side of a join before the
  plan runs (a grouped `.drop = FALSE` semi/anti join, F71's
  `row_slice_prepare()`) gives `y` the result where y holds x's plan
  (`join_side_reuse()`: y is x, or `plan_replace()` swaps x's plan object for a
  source of the computed table). The CPU join routes (`join_route_to_fallback()`,
  `nest_join()`, a zero-column join) compute a table joined with itself once
  (`same_pending_plan()`, `gpu_fallback(computed = )`), but only when both sides
  are the same table: a `y` derived from `x` still runs x's steps again there.
- **Not covered**: a step a verb runs on the spot (F71's compute of a grouped
  `.drop = FALSE` input in `filter()`/`semi_join()`/`anti_join()` when `y`
  holds only part of x's plan, a CPU-fallback step, a CPU join route with `y`
  derived from `x`) runs there and again where the plan uses it; set
  operations and `rows_*()` with the same table on both sides run it twice.
  NEWS says so.

### Warnings: folded values and lazy plans (#72)
dplyr signals ONE condition per verb call ("There was 1 warning in `mutate()`.",
"In argument:", "Caused by warning in `f()`:"). Two mechanisms give that here:
- **Folds in R** (`R/fold-warn.R`). The parser evaluates a column-free call once
  at parse time (`ir_fold_eval()`, `ir_eval_pure_op()`); in an ungrouped call
  that is dplyr's own evaluation, so a plain warning it raises is recorded with
  the dot it came from (`fold_warn_record()`: it reads `i`, and `provenance` or
  `origin`, by name from the frame of the loop armed with `fold_warn_arm()`) and
  muffled, and the verb signals dplyr's condition when its native route
  succeeded (`fold_warn_signal()`, the text built by `dplyr_warning_signal()`
  in `R/minmax-warn.R`). A call that goes to the CPU drops what it collected
  (`gpu_fallback()`), except the dots whose value the rerun inlines. A screened
  call (grouped, `.by`, rowwise, `summarise()`) never records: the fold gives
  the call up for dplyr's per-group warning. A verb that computes its keys or
  weight with an inner `mutate()` gives that call a sink of its own and signals
  under its own name (`group_by()`, `count()`, `add_count()`, `distinct()`).
  `slice_min()`/`slice_max()` open the collector with no dots to name, so their
  folds' warnings go out bare (dplyr's `slice()` does not wrap) once the native
  route stands, and are dropped on a CPU route; a grouped or `by` one goes to
  dplyr whole when `order_by` has a column-free call not known to be pure
  (F75's rule) and is screened otherwise (`slice_order_screen()`). A rowwise
  call is screened before its rewrite parses anything (`rowwise_exact_sums()`,
  `rowwise_rewrite_dots()`).
  **Rule R1** (`ir_fold_eval()`, the one place a fold's plain warning is
  decided). Inside a verb call (a reason collector is open) it is taken only by
  the armed collector of a verb that reports its folds (`$warned`: the value is
  still the fold's). In every other case inside a verb call (a screened call, a
  probe or pre-parse no loop has armed, a verb that reports no folds) the fold
  *declines*: the warning is muffled and `list(declined = TRUE)` returned, which
  every caller treats as a failed fold (never a default: `type_val` NULL is not
  type 7), so the dot's armed parse evaluates the value again and records it, or
  the call goes to dplyr, which raises its own. Outside a verb call it passes
  through bare; a classed warning always passes through. The exception is
  `ir_eval_pure_op()` (`decline = FALSE`): a pure op has a GPU op to stand in
  for the fold, so its own handler swallows the warning and the op is not
  folded (the armed parse records it); outside a verb call that handler raises
  it bare, outside `ir_fold_eval()`'s `tryCatch()`, and folds a non-NaN value
  (an overflow's `NA`) so the GPU does not warn again.
  **Rule P** (promises; the same handler, on the warning path only). No handler
  of ours unwinds out of an evaluation: R1's decline is a flag (note the
  warning, `muffleWarning`, let the evaluation finish), because an exiting
  handler interrupts a promise being forced inside the evaluation and R then
  adds "restarting interrupted promise evaluation" to the next force. R forces
  a promise once, so a warning raised while it is forced (a variable bound to
  an argument of the user's function nothing has evaluated yet) is raised once:
  neither the armed parse nor dplyr's rerun would raise it again. So a fold of a
  call known to be pure (the verb screened its dots, or `ir_const_pure()`: every
  call head in it is pure, a promise the caller passes as `pure`, forced only
  here) is evaluated once more (`ir_fold_warned()`, `ir_fold_again()`), and
  `fold_warn_split()` matches the two runs' warnings by message. What comes
  again is the call's own (declined or recorded, as R1 says); what does not came
  from a promise: the fold keeps its value and does not decline, and the warning
  is queued on the verb call's collector (`fallback_queue_warning()`), raised as
  base R's bare warning by `fallback_reasons_close()` when the verb call ends,
  whatever its route, outside every `tryCatch()` of ours (so `options(warn = 2)`
  converts it). Outside a verb call the warning is bare at once. A call not
  known to be pure is never run twice (dplyr runs it once): its warning is
  recorded (armed) or declined as under R1. The probes get the same test:
  `ir_probe_run()` replaces `suppress_probe_warnings()` and the caller's
  `tryCatch(error = )` at the type probes of `if_any()`/`across()`
  (`check_across_predicate_piece()`, `across_infer_parsed()`) and at
  `narm_minmax_dot()` (the callers have checked purity); `ir_probe_eval()`
  (reframe's constants, `across_piece_is_null()`) returns `warned = TRUE` for a
  warning that comes again, queues one that does not, and returns its error
  case as `on_error`. A literal reframe output is not probed. Sites checked for
  an exiting handler (a `stop()` in a calling handler, `tryCatch(warning = )`)
  around user code: only `ir_fold_eval()` had them; the two left are
  `quantile()`'s label in `extract_quantile_probs()` (values already evaluated,
  no user code runs) and `tryCatch(as.double(rep_names), warning = )` in
  `R/ir.R` (names, no user code).
  Two direct evaluations outside the chokepoint have a handler of their own,
  on rare paths only: `reframe_constant_value()` (a column-free reframe
  output) and `across_piece_is_null()` (a column-free `if_any()`/`if_all()`
  piece), both through `ir_probe_eval()`. A plain warning there that comes
  again means "not a constant" / "not NULL" (muffled, calling handler: an
  exiting one could interrupt a promise), and the value is evaluated again by
  the parse or by dplyr. Every other `eval()` of user code while a call is
  parsed is listed under "Not covered".
- **A plan that runs more than once** warns once. Every non-source AST node
  carries `$warned`, an environment (a scan's source too): the cell of the plan
  that node is the root of. `compute_plan()` counts the warnings a run raises in
  the root's cell and mutes those an earlier run of the same root already raised
  (`plan_warnings_once()`, R/compute.R). The cell lives and dies with the plan
  (no registry), and a copy of the root that rewrites its input keeps it. A plan
  built on top (a new step) is a new root and warns again. An attempt whose
  warnings are dropped (`retry_on_sum_overflow()`) takes back what it wrote to
  the cells (`plan_journal_*()`), so the CPU rerun can raise them, and so does
  one whose held warnings are raised and one does not return (`retry_release()`).
  A run's counts are stored only once it returned: a warning made an error
  (`options(warn = 2)`) or taken by an exiting handler was not given, and the
  next run raises it; one a calling handler muffled counts.
- **Not covered** (documented known differences, `?mutate.tbl_gpu` and
  CONTRIBUTING): GPU-detected warnings (integer overflow, `cumsum()`) are
  base R's plain warning without dplyr's argument/group lines; GPU math gives
  NaN with no "NaNs produced" (the maintainers' decision: no scan of the data).
  A value computed while the call is *planned*, not while the expression is
  evaluated, warns bare: a symbol bound to an unforced argument (a promise),
  read in `ir_parse_expr()` or `read_side()` (raised once, bare, by R where
  nothing of ours muffles it, else when the verb call ends under rule P), and
  `across()`'s `.fns`, `.names` and `...` arguments (`R/across.R`); a handler on
  each would cost every call (E4, E5). Rule P loses such a warning in one case:
  the argument is passed to a function not known to be pure (`my_f(v)`) in a
  call that is folded once and then runs in dplyr, whose rerun finds the
  promise forced (the fold's record is dropped; the call is not run twice).
  `slice()` evaluates its index in `resolve_slice_dots()` with no
  handler (an exiting one on the caller's `tryCatch()` would interrupt a
  promise): a grouped or `.by` `slice()` warns once where dplyr warns once per
  group (E3). The "Caused by warning in" line of a folded argument can name
  another call than dplyr's, which names where its own code forced the
  argument (C1). The regrouping message of `summarise()` is dplyr's text built
  by hand (`regroup_text()`; `regroup_condition()` makes the `rlang_message`
  object once per key, the key being the options the layout follows, not cli's
  terminal and locale probes; cli builds the text for more than 20 names or an
  unusual name, with colours and hyperlinks off), uncoloured, with the help link
  written out (M1); a console with colours or hyperlinks gets the same words
  unstyled. Signalling a condition of class `rlang_message` costs about 0.02 ms
  alone and 0.06 ms inside a verb call (R's `signalCondition()` calls
  `conditionMessage()`, which rlang implements with `cnd_message()`): the one
  cost the cached condition cannot avoid. The text goes to rlang's message
  file as `regroup_message_file()` decides (stdout in an interactive session
  with no sink, else stderr).

### Schemas of lazy plans (F68a)
Recording a lazy verb and running a plan are linear in the plan's depth, so a
pipeline of any length costs the same per verb:
- **`current_schema(.data)` is the stored `$schema`.** Every writer of
  `lazy_ops` stores the schema the plan implies (`push_op()`, `push_join()`,
  `compute()`, `collapse()`'s barrier, the callers that copy both fields from a
  table), so `schema == infer_schema_full(lazy_ops)` always holds, factor levels
  and POSIXct zones included. A new code path that changes `lazy_ops` or
  `$schema` of a table with pending ops must keep the two in step (the same
  holds for rewriting the stored schema alone, as `align_set_op_side()` used to
  do: such a write is only legal on a table without pending ops). Debug switch:
  `options(cuplyr.check_schema_cache = TRUE)` or the environment variable
  `CUPLYR_CHECK_SCHEMA_CACHE=1` (read once per session) makes `current_schema()`
  compare the stored schema with `infer_schema_full()` and abort with
  `cuplyr_error_internal` and an `all.equal()` difference on a mismatch; off by default
  (`tools/test-file` and `tools/test` pass the variable through).
- **`push_op()` derives the new node's schema from the `input_schema` it has**,
  `infer_schema_from(node, input_schema)` (R/ast.R; the body of every
  `node_schema.ast_*()` method), never by walking the pending plan.
  `infer_push_schema()` handles a verb's short chain of fresh nodes (a rename
  over a select) by walking only down to `input_node(.data)`. `push_join()` uses
  `infer_join_schema()` with `current_schema(x)`/`current_schema(y)`.
  `infer_schema_full()` is one bottom-up pass (not a recursion that re-infers
  each level).
- **The schema memo** (`infer_schema_memo()`, R/ast.R): inside one outermost
  `compute()` (`compute_plan()`), an eager `push_chain()` lowering or
  `optimize_ast()`, node schemas are remembered by node identity
  (`obj_address()`; the entry holds the node, so the address cannot be reused,
  and `node$input <- ...` copies a shared node, so a rewritten node is a new key).
  A scope saves `.schema_memo$plain`, registers the `on.exit()` that restores it
  and only then calls `schema_memo_open()` (which creates the memo unless one is
  active), so an interrupt can't leave a scope open; a nested scope shares the
  outer one.
  Optimizer passes and every `lower_*()` call `infer_schema_memo()`, not
  `node_schema()`. Nothing is cached on the nodes themselves.
- **Optimizer skipping**: `optimize_segment()` runs the projection pass, then
  scans the segment (`segment_features()`) and runs `fuse_mutates()`,
  `prune_dead_columns()`, `push_down_filters()` and `reorder_filters()` only
  when the scan finds what they act on (mutate over mutate; any mutate/select;
  filter over mutate/select/join; filter over filter), rescanning after a pass
  that ran. The plans are the same as running all five.
  `opt_union()`/`opt_diff()`/`opt_intersect()` replace the base set functions
  there.
- `collect()` of a lazy table uses `compute_plan()` (pointer + schema) without
  building the intermediate `tbl_gpu` that `compute()` returns.

### Lazy Mode Mechanics
- Lazy tables defer execution by building an AST in `$lazy_ops`
- Operations return new `tbl_gpu` with updated AST, no GPU work
- `collect()` triggers AST lowering and execution

### Lazy by default (F80)
`resolve_exec_mode()` gives `"lazy"` unless the `lazy` argument, `options(cuplyr.exec_mode)` or `CUPLYR_EXEC_MODE` (in that order) says `"eager"`. Every verb result carries its input's mode; a multi-input verb's result is lazy when any GPU-table input is (`push_join()`'s rule, applied to `bind_rows()`/`bind_cols()`/the set operations by `result_mode_of_inputs()` (R/bind.R, `set_op_mode()` in R/sets.R) and to a rowwise `x` that leaves through `rowwise_cpu()`); a data-frame input never decides it. `print()`/`glimpse()` of a lazy table with pending steps run the plan once into a local (`compute()`), render it like an eager table under `# A tbl_gpu [lazy]:` and keep nothing; a failing plan is reported, never raised. The plan can't know three things before it runs, and a lazy verb that meets one runs at the verb, as an eager table would, instead of recording a step the schema can't describe. Each is a plan break (`cuplyr_plan_break_notify()`, only when steps are pending) that computes the pending plan, runs the verb on it as an eager table and hands back a lazy table (`plan_run_now()`/`plan_back_to_lazy()`, R/execute.R):
- **A logical join key against a key of another type** (an all-NA check on the data, #70; `join_key_check_reads_data()`): dplyr raises its error at the verb, so `push_join()` records the join and computes it at once (the result has nothing pending, and is not run twice). The notice says the join ran at the verb (`own_step = TRUE`), not that it ran steps early. A restrictive join (`unmatched = "error"`, or a `relationship` of one-to-one/one-to-many/many-to-one, `join_check_reads_data()`) is NOT a plan break any more (#112): it stays in the plan and its check runs when the plan does ("Join check" below), so its error comes at `collect()`/`compute()`. The exception is a `by = character()` join: it has no key to run the check on (the optimizer pushes nothing below it), and dplyr raises its error at the verb, so it still computes at once with the same notice. With nothing pending on either side `warn_if_join_too_large()` still runs in the lazy branch (the row counts come from `base_dim()`); with pending steps there is no row count to read, so it is skipped. Its memory read is `gpu_memory_state()`, which uses `gpu_mem_info()` (inst/binding/src/gpu_info.cpp: `cudaMemGetInfo()` only, ~0.02 ms); `gpu_info()`/`gpu_details()` also call `cudaGetDeviceProperties()` (~0.7 ms) and must stay out of per-verb paths.
- **A vector constant** (`mutate(y = 1:4)`, `group_by(k = c(...))`, an ungrouped table): its length must be the row count (dplyr: "Can't recycle"). `check_vector_constant_sizes()` (R/mutate.R) checks it at the verb against `base_dim()` when nothing is pending, and otherwise computes the pending plan first (a plan break), so the error is dplyr's, at the verb. Grouped and rowwise calls already decide it per group.
- **An integer sum()** (below). A value the GPU can't type (an environment, a function, a list, a complex or POSIXlt value) never reaches the IR: `ir_lit_or_unsupported()` (R/ir.R) returns `NULL` for a literal typed `"UNKNOWN"`, so the whole call takes the verb's CPU route and dplyr gives its own result or error at the verb in both modes.

**Integer sum() on a lazy table (F34/F42/F80).** dplyr's `sum()` of an integer is an integer unless it leaves the integer range, then a double (for the whole column; `sum(x) + 1L` follows). A plan's schema is fixed before it runs, so a lazy plan can't hold that. The rule: on a lazy table
- `summarise()` with an aggregate `sum()` of an INT32 argument (`agg$fn == "sum"`, `agg$input_type == "INT32"`, after temp-column preprocessing) goes through `summarise_run_now()` in `summarise_core()`, the way an INT32 `min()`/`max()` always did: the pending ops are computed (notice reason "an integer sum() (result type depends on the data)"), the verb runs as eager (`on_sum_overflow = "double"`, `reconcile_summarise_types()` fixes the schema from the result) and the result goes back to lazy;
- `mutate()` (grouped, `.by`, ungrouped) whose window plan holds a `sum()` spec of an INT32 argument (`window_spec_int_sum()`: the spec's `input_type`, set in `extract_one_window_call()`) runs `mutate_window()` again on the computed table as eager (so the CPU rerun of F42 applies to an overflow), then goes back to lazy;
- `filter()`/`filter_out()` whose window plan (`filter_plan_window()`) holds such a spec computes `.data` in `filter_run()` right after planning and finishes the call in place as eager (`back_to_lazy` wraps both exits): the dots are parsed once and the standalone constants evaluated once, so nothing warns or runs twice. dplyr widens only the overflowing groups' sums, so the eager rule (any overflow reruns the whole call on the CPU) is the only exact one; a lazy FLOAT64 sum gave wrong rows when groups mixed (`x * sum(x) > 0L`), and a nested sum errored at `collect()`;
- a rowwise verb (mutate/transmute/summarise/filter) whose dots hold an integer `sum()` over several columns does the same: `rowwise_exact_sums()` makes a planning pass over the dots (`rowwise_rewrite_dots()` sets `rowwise_state$int_sum`), and on a hit the caller runs again on the computed eager table;
- a `sum()` of a BOOL8 argument stays in the plan (it overflows only with 2^31 TRUE rows in a group): `cuplyr_error_sum_overflow` at `collect()`, F34's lazy rule; in `filter()` its window node is flagged `"double"` (a top-level sum compares the real value; a nested one raises). `sum(l, na.rm = TRUE)` (`coalesce(l, 0L)`) and `add_count(wt = l)` are INT32 arguments and break like one; a summarise temp column built from a logical expression (`sum(x > 0)`) is a cast of BOOL8, so it stays in the plan (`preprocess_agg_expressions()` returns `bool_temps`, which `summarise_core()` leaves out of `sum_now`).
- The notice counts the user's steps only. A verb that put a helper step on `.data` before the break passes the user's input as `notice_data` (`plan_run_now()`; `summarise_core()`/`preprocess_agg_expressions()`/`summarise_run_now()` take it for a caller whose `.data` holds helper steps of its own; `summarise_by_desugar()` no longer adds any, #50), and the reason names user columns only. The CPU rerun after a break starts from the computed table: with cur_group_id()'s helper column on `.data`, `plan_now_columns()` gives the computed table without it (a lazy select, run only if the rerun happens), never the lazy input (which would run the user's plan again).
**Summarise expression arguments (F101).** `summarise(g, m = mean(x * y))` on a lazy table puts the temp column in the plan, and nothing computes at the verb. `preprocess_agg_expressions()` only classifies on a lazy table: the window arguments of the whole call go through one `plan_window_stages()` call (`resolve_deferred_agg_windows()`), so stages follow the nesting depth and not the dot count, then `push_agg_temps()` pushes one `mutate` node holding every plain temp and every non-bare window temp (declared INT32 for a logical expression unless `agg_keeps_bool()`), and the `summarise` node follows. Plan depth must not grow with the dot count: the plan walkers recurse per node, and one node per dot overflowed R's node stack around 1000 dots. What still computes at the verb: INT32 `min()`/`max()` and `sum()` (above), and a call whose window plan holds an INT32 window `sum()` (F42: the pending ops and the stages run at the verb, so an overflow reruns the call on the CPU; one notice, naming the first dot that holds one; its temp mutate stays pending). Temp names go through `unique_temp_name()` against the table's columns and the names the call already reserved. An eager table still builds one temp at a time (`create_temp_column()`).
The eager table, `reframe()` (`plan$int32_sum`) and the rest are as before. `summarise(.by = )` orders its groups inside the summarise node (`group_order = "first"`), so nothing is left pending after the step that ran.

### Optimizer Passes
The optimizer transforms the AST before execution. Pass order matters:

1. **Projection Pruning** (`push_down_projections`): Inserts `select` nodes to drop unused columns early
   - `build_join_output_info()` maps output columns back to left/right sources
   - Dead columns are dropped before expensive operations

2. **Mutate Fusion** (`fuse_mutates`): Combines consecutive mutate nodes
   - Guards: max 8 expressions, max 4 intermediates (lower outputs the upper reads)
   - Concatenates in original order (lowering is sequential, so overwrites need no reordering)

3. **Dead Column Pruning** (`prune_dead_columns`): Removes unused mutate outputs
   - Walks root to leaves tracking required columns
   - Empty mutate nodes are eliminated
   - F70: a `checked_int` expression is kept even when dead, and its input columns
     stay required (next to the vector-literal rule). `checked_int` is the flag
     `record_checked_int()` works out, on demand and once, for a predicate or
     mutate-expression record (F110; see "the F110 shortcuts"): a binary `+ - *`
     over INT32/BOOL8 operands, without a null-literal operand (C++ never
     reports overflow there); read it only through `record_checked_int()`, as
     the record's `checked_int` field is a cell, not a logical. The detector
     is one walk that types each call operand bottom-up with `ir_call_type()`
     (the per-node step of `ir_infer_type()`), so it stays linear in chain length
   - Join pruning (here and in `push_down_projections`) shares
     `join_side_requirements()`: pruning must not change a required column's
     output name, so the collision partner of a suffixed (`v.x`) column is kept
     on the other side (verified by recomputing names on the pruned schemas)

4. **Filter Pushdown** (`push_down_filters`): Moves filters closer to data sources
   - Pushes across mutate when predicates don't depend on outputs
   - #15 sinking: a moved filter is not revisited by the bottom-up walk, so
     `sink_filter()` keeps it going through further mutate/select nodes by the
     same per-step rules (`filter_swap_below()`), linear in the distance moved;
     it never enters a join (a filter that reaches one stays above it). A filter
     moves whole or not at all here: one that some predicate keeps above a mutate
     stays there entirely, as before #15 (a second filter node costs a second mask
     and a full-width gather, more than a cheap mutate saves on fewer rows)
   - #15 barrier crossing (`cross_barrier_filters()`, called from
     `optimize_with_barriers()` after the segment above a barrier is optimized):
     the filter at the segment's bottom (on the stub, or on the `pruned = TRUE`
     select on it) gives the predicates that commute with the barrier to the
     barrier's input as a filter of their own (`ast_filter_like()`), repeated while
     a filter moves completely (order kept). Rules (`barrier_crossing_mask()`):
     C1 a rowwise filter stays; C2 if a staying predicate warns by its rows
     (`join_pred_row_signals()`) nothing moves. (There is no rule for a vector
     literal: a vector `filter()` becomes a `..filtermask..` vec mutate plus a column
     predicate, so no predicate holds one, and that mutate stops the sinking.)
   - #15 split, the only one: when the bottom is a mutate with a filter on it (the
     filter stayed because some predicate reads the mutate's outputs; a grouped
     window mutate is `window -> mutate(c = ..win1..) -> select`) and the barrier
     is an `arrange` or a `window` (`barrier_split_types`: a rename is free and a
     cheap summarise lost at 1e6 rows, so a split there only adds a pass), the
     predicates that read none of its outputs and cross the barrier go below it,
     the rest stay (`split_crossing_mask()`: the mutate's own guards, vector
     literal / rowwise flag aggregate / checked integer, block it, and so does C2
     over everything that stays). Summarise is left out on a single measurement,
     `mean()` + `n()` (0.96x at a 10% predicate), so a
     summary with sort-based aggregations (`median()`, `n_distinct()`) might gain
     from the split: a follow-up candidate
   - #15 after a crossing, `narrow_stub_select()` makes the pruning select on the
     stub keep only what the segment still reads (the select above the bottom
     filters, plus their predicate columns): a column only a moved predicate read
     is read below the barrier, so `arrange(x) |> filter(y > 2L) |> select(x)`
     sorts `x` alone. A select left on it with the same columns is dropped
   - A `slice(head)` whose input comes back from the optimizer as an arrange (a filter
     crossed it) is rewritten to the top-k slice then (`rewrite_slice_over_arrange()`
     runs again after the input is optimized, only for slices and only with the switch on)

     | Barrier | A predicate crosses iff |
     |---|---|
     | `arrange` | always (stable sort, row-local predicate; a predicate that warns by its rows sees the same rows either way) |
     | `rename` | `positions` NULL and the IR is plain (`ir_is_plain()`: col/call/lit, no `reads`, no list in a call's `meta`); names mapped new -> old in one lookup; the `checked_int` cell is untouched (it keeps the IR and schema under the names above the rename) |
     | `summarise` | grouped; every column read (>= 1) is a group key the node does not recompute, of an exact type (`barrier_exact_types`: no FLOAT64, 0 and -0 share a group); the predicate itself does not warn by its rows (`join_pred_row_signals()`: below, it would run on every input row instead of once per group); no min/max/quantile/identity aggregation |
     | `window` | grouped; same key rule on `group_cols` (no signalling key predicate either); no `minmax_warn`/`narm_warn`, no min/max/quantile spec, no cumsum over INT32/BOOL8/unknown |

     A key predicate is constant per group, so it keeps or drops whole groups.
     No other barrier is crossed (`barrier_crossing_types`). A filter stays after
     `distinct()`, even one that reads only the distinct columns (exact, but
     measured at 1e6 rows the move gained nothing, and it lost when the filter
     keeps every row: the filter then runs over the whole input instead of the
     distinct rows).
     `barrier_filter_pushdown(FALSE)` (internal switch, not an option) turns off
     the sinking, the crossing, the split and the narrowing: plans are those before #15
   - F70: not below a mutate holding a `checked_int` expression (vector-literal
     and F49 rowwise-flag guards sit next to it)
   - F70: a `checked_int` predicate goes into a join input only for the left input of a
     left join or the right input of a right join (every such row reaches the output);
     never inner/cross/semi/anti
   - F70: all predicates of one filter node see the same rows in dplyr, so if a
     `checked_int` predicate stays above a join the whole node stays (nothing is
     pushed, semi/anti included); a checked predicate that does move takes its
     siblings by the usual rules
   - Join pushdown rules:
     - Inner join: left-only predicates -> left, right-only -> right
     - Left join: only left-only predicates pushed
     - Right join: only right-only predicates pushed
     - Full join: no side-only pushdown allowed
     - A join that has a check (#112) -- dplyr's many-to-many warning of a
       default relationship (`relationship = NULL`, `multiple = "all"`), a
       stated one-to-one/one-to-many/many-to-one relationship, or
       `unmatched = "error"` -- pushes by the same per-type rules: dplyr checks
       the key columns of the FULL inputs before any later filter, so the
       optimizer records the unfiltered key plans on the node (`check`, see
       "Join check") and the join itself runs on the filtered inputs with
       `relationship = "many-to-many"`, `unmatched = "drop"`. A receiving side
       must be re-readable (`join_side_key_plan()`: only select/rename/filter/
       mutate over a source, no checked integer, rowwise step, `as_posixct`
       or vector literal, a parquet read that can't round a value), else its
       predicates stay above, under the names they had above the join. A cross
       join (`by = character()`) with a stated check pushes nothing (and runs at
       the verb). A predicate that warns by its rows (checked integer, rowwise
       flag aggregate, `as.POSIXct()`: `join_pred_row_signals()`) only enters
       the left input of a left join or the right input of a right join, as
       the F70 rule always had it for checked integers. `relationship = "many-to-many"` and the joins
       dplyr doesn't check have no check: nothing extra.
     - No right-side pushdown when `multiple` is first/last/any (the pick is
       among all of an x row's y matches); left-side pushdown is unaffected
     - A pushed predicate is rewritten from output names (`v.x`) to the side's
       source names (`join_source_predicate()`)

**Top-k slice (F98)**: `gpu_slice_rank(xptr, col, desc, amount, is_prop, with_ties, na_rm, path = "auto")` (`inst/binding/src/ops_slice.cpp`) has two routes and sets `attr(result, "topk")` to the one that ran (`lower_slice()` strips it and passes `cuplyr_opt("topk_path")`: `"auto"`, `"topk"`, `"sort"`). Top-k needs a key of INT32/INT64/FLOAT32/FLOAT64/TIMESTAMP_DAYS/TIMESTAMP_MICROSECONDS, `1 <= size <= valid rows` (valid: non-null after NaN becomes null; a larger size puts NA rows in the result, so the sort route does it), `path != "sort"` and, under `"auto"`, `size <= kTopkFraction * nrow` (0.25, measured; no minimum table size). `cudf::top_k_order()` only takes its radix fast path for a non-null, non-float key (anything else is a full `stable_sorted_order`), so nulls are dropped first and a float is mapped to an INT64 with `bits ^ ((bits >> 63) & INT64_MAX)` (`sortable_int64()`). The cut value t is the max (asc) / min (desc) of the original-domain keys of those `size` rows (so -0 ties +0); rows `key <= t` / `>= t` (null and NaN compare to null and drop out) are boolean-masked together with a row-position sequence, stable-sorted, truncated to `size` when `!with_ties`, and the full table is gathered once (cost independent of the column count). Timestamps are compared as their integer ticks (`cudf::bit_cast`). `with_ties = FALSE` off the top-k route is `stable_sorted_order` + first `size` (+ NA drop for `na_rm`) + gather, not the two-pass rank. `rewrite_slice_over_arrange()` (`R/optimizer.R`) turns `slice(mode = "head")` directly over an ungrouped one-key `arrange()` of a column of those types into `ast_slice(arrange$input, mode = "rank", with_ties = FALSE, na_rm = FALSE, top_k = TRUE)` (`head(n)` over a stable NA-last sort is `slice_min(with_ties = FALSE)`, same `compute_slice_size()`); `optimize_with_barriers()` calls it at both barrier sites before the slice's input is optimized and, with `barrier_filter_pushdown()` on, again after it when the input came back changed: a filter between the two that crossed the arrange (#15) leaves the head directly on it, so `arrange(x) |> filter(p) |> head(n)` becomes `filter(p)` under a top-k slice. Every call sits behind a `type == "slice"` test so other plans pay nothing. Only lazy plans get it (an eager `arrange()` has sorted before `head()` runs); eager `slice_min()/slice_max()` use the route directly. Grouped slices never reach it.

**Grouped top-k slice (F115)**: `group_by()`/`by=` `slice_min()`/`slice_max()` on a key whose type is in `topk_key_types` (and `cuplyr_opt("topk_path") != "sort"`) is one `ast_slice(mode = "rank_grouped", group_cols, by_first, ...)` node built by `slice_rank_grouped()` (`R/slice.R`; a computed `order_by` sits under an `ast_mutate` and is dropped again by `order_is_temp`), lowered to `gpu_slice_rank_grouped(xptr, group_idx, order_col_idx, descending, amount, is_prop, with_ties, na_rm, by_first)` (`inst/binding/src/ops_slice.cpp`). Other keys, and the option value `"sort"`, take `slice_grouped_native()`'s window desugar unchanged. `barrier_input_required()` keeps `group_cols` as well as `order_col` for a slice. The C++: NaN in the key becomes null (`nan_nulled_copy()`); the key is filled with 0 where missing, a float is normalised with `+ 0.0` (so -0 ties 0) and mapped to INT64 (`sortable_int64()`); then LSD stable radix passes over row positions: key (direction), `is_null(key)` ascending (missing rows last, in row order, in either direction), group columns ascending/NA last (a comparator sort for several or non-integer group columns). The key and group columns are gathered once in that order; `cudf::groupby` with `null_policy::INCLUDE, sorted::YES` (as `gpu_window()`, so NaN and NA group keys partition the same) gives the 1-based in-group position through a COUNT_ALL scan. `with_ties = FALSE` ranks by that position; `with_ties = TRUE` subtracts the offset to the start of the run of equal keys (`NULL_EQUALS` of adjacent sorted keys, `seq * run_start_flag` MAX scan; all missing keys are one run). Size is dplyr's `get_slice_size()` in FLOAT64 (Inf works), kept where `rank0 < size` (no clamp needed); `n >= 0` is one INT32 scalar and skips the group sizes, `prop` and negative `n` repeat the per-group COUNT_ALL. `na_rm` ANDs key validity. Survivors are `apply_retention_mask()` of the position column; `by_first` also carries the per-group MIN of the original position (a sorted groupby aggregate, repeated to rows) and stable-sorts the survivors by it. One `gather` of the table. `cudf::segmented_top_k_order()` is not used (not stable, one k for all segments, no ties). Measured at 1e7 rows, 1e5 groups, `n = 1`: 18 ms vs 73 ms for the desugar.

**Barriers (F99)**: `optimize_with_barriers(ast, required)` optimizes a plan one segment at a time. `required` is what the consumer reads of the node's output (`NULL`: all; a plan with no barrier takes today's path, including the `settled_chain(ast, NULL) == 2L` shortcut). The segment above a barrier ends in a stub `ast_source` holding the barrier's output schema (not a NULL `$input`), so every schema lookup in it is real. After `optimize_segment()`, `segment_stub_requirement()` reads what the pruning select directly on the stub keeps (`pruned = TRUE`; no such node: all; a select higher up, such as the one a filter wraps itself in, is not the requirement), `barrier_input_required(barrier, that)` maps it to what the barrier needs below it, and that goes to `optimize_with_barriers()` for the barrier's input; the barrier then replaces the stub (`replace_segment_stub()`). `barrier_input_required()` is the one rule table (summarise: groups + aggregation inputs; arrange: required + keys + groups; distinct: keys, all with `.keep_all`/positions; window: required + partition + value/order columns; rename: required mapped new -> old plus every old name; slice: required + `order_col`; collapse(), reframe, positional select and duplicated input names: all) and `push_down_projections()`/`prune_dead_columns()` use it for their barrier cases. A select inserted by `push_down_projections()`'s source case carries `pruned = TRUE`, and `push_down_filters()` leaves a filter above it (it would otherwise undo the pruning); user-written selects still let the filter through. The "select" case of `push_down_projections()` narrows its `columns` to the requirement. `settled_chain()` with a narrower `required_cols` walks the requirement down as the two passes do, so a segment that prunes nothing keeps its shortcut. A segment run under a narrower requirement (`required` non-NULL) calls `optimize_segment(keep_mutates = TRUE)`: the pass removes columns only, so `prune_dead_columns()` does not run and a mutate expression nothing reads stays and is computed (it can warn, as in dplyr; its inputs stay required).

5. **Filter Reordering** (`reorder_filters`): Executes cheaper filters first
   - Collects consecutive filter chains
   - Sorts by `estimated_cost` field
   - F70: the chain collected top-down ends at (and includes) the first node with a
     `checked_int` predicate: it absorbs filters above, never those below (a later
     filter() call sees only the earlier calls' rows)

There is no separate filter-fusion pass: `lower_filter()` always folds every
predicate in a filter node together with `&` into one IR expression and
evaluates it as a single `gpu_filter_expr()`/`compute_column()` kernel, so a
filter node with N predicates is already exactly one fused kernel.

### Join check (#112)
dplyr's `join_rows()` evaluates the many-to-many warning, the one-to-one /
one-to-many / many-to-one errors and `unmatched = "error"` on the join KEY
columns of the full inputs; a `filter()` after the join runs later. So the
optimizer may move a filter into the inputs if the check still sees the
unfiltered keys:
- **Record** (`push_down_filters()`, `join_side_key_plan()`, R/optimizer.R): when
  predicates move into a side of a join that needs a check, the node gets
  `check = list(left, right, relationship, unmatched)`. `left`/`right` is the
  side's plan as it was before the push, projected to its key columns and
  optimized on its own (`optimize_with_barriers()`: a parquet scan reads only
  the keys, with the filters written below the join as reader predicates), or
  `NULL` for a side that received nothing (the check then reads the join's own
  input). `relationship`/`unmatched` are the user's; the node's own become
  `"many-to-many"`/`"drop"` (it checks nothing any more). A node that already
  holds a check keeps it, and a side keeps its check plan. A second push is
  therefore a pure addition.
- **Re-readable sides**: the check lowers a receiving side's key plan next to
  the filtered plan, so the side's chain may only hold steps whose lowering
  signals nothing (select, rename, filter, mutate over a source; no F42 checked
  integer, F49 rowwise flag, `as_posixct`, vector literal; a parquet read that
  can't round a value). A shared stub (#110) qualifies: the run cache serves the
  second use. Other sides keep their predicates above the join as before.
  `plan_restub()` (R/plan-share.R) restubs the check plans too.
- **Run** (`lower_join()` -> `lower_join_checked()` -> `lower_join_check()`,
  R/lower.R), in dplyr's order: sides without a check plan are lowered first (x,
  then y; the join reuses them); then the check; then the filtered sides and the
  join. The check is a precheck by distinct key counts
  (`gpu_distinct_key_count()` vs `gpu_dim()`, y before x, only the sides it
  needs): y's keys distinct rules out the many-to-many warning and many-to-one,
  x's one-to-many, both one-to-one. It only ever concludes "no violation"
  (NA/NaN count as equal); all-`==` joins only. A factor key is counted on its
  codes (a GPU join only sees factor pairs with the same levels, or a factor
  decoded against a character key). A pair of two types (`by$key_casts`) is
  counted on the values the join compares: each side's key table is cast with
  `cast_join_key_side()` first (a cast need not be injective: an out-of-range
  Date is an NA date-time, #233); an all-NA logical key checked on its values,
  or a key column in two pairs next to a cast, takes the exact check.
  `join_check_trace$path` records the path taken ("precheck" / "exact") for the
  tests. `unmatched = "error"` has its
  own precheck, after the multiplicity one: an anti join of the key tables
  (`gpu_semi_anti_join()`, `na_matches` as the join has it, so it calls a row
  matched exactly when the exact check's join does) with no row left rules out
  the x side (inner/right) and, for `multiple = "all"` only (first/last/any can
  leave over a y row that has an x match), the y side (inner/left). Anything it
  can't rule out runs the exact check: the same join on the key-only
  inputs through `lower_join_sides()` with the user's `relationship`/`unmatched`
  and the node's `multiple`, whose `check_join_cardinality()` raises dplyr's
  condition; the result is dropped. The anti join and the exact join's tables are
  made in a step scope of their own (`wrap_gpu_call()` with a `NULL` value), so
  they are freed when the check ends; no plan is lowered inside it (a shared
  stub's run cache would keep a released table). A join with no `check` takes
  today's path.
- **Plan text**: `plan_join()` prints the user's `relationship`/`unmatched` from
  `check` and a `check: ... on the join keys of the unfiltered inputs` line that
  names what dplyr checks (relationship: a default one of a `multiple = "all"`
  join or a restrictive stated one; unmatched).

### Join-Specific Notes
- Lazy joins build `ast_join` with two inputs, each the plan object its table
  holds (never a copy: see "Plan sharing")
- Each side's source pointer is recorded on the join node (`left_ptr`/`right_ptr`,
  the side table's `$ptr`; absent for a lazy join result, whose own join node
  holds its pointers, and for a lazy `read_parquet_gpu()` table, whose `$ptr`
  is NULL: its scan reads the file). `lower_join()` lowers a side with `left_ptr %||%
  source_ptr` as its fallback, so a side's ptr-less leaf finds its own table
- Schema inference: `node_schema.ast_join` uses `build_join_schema()` in `R/join.R`
- Right join (Phase 7 J4): native `gpu_right_join()` (`cudf::inner_join()` for
  matched pairs + a `filtered_join` anti-join for unmatched-y rows), NOT a
  swapped left join + column reorder (that helper was deleted in J4). Shares
  the same device-side join-map pipeline as every other mutating join type
  (see "Join Ordering & Unmatched Rows" below) to reproduce dplyr's
  x-matched-then-unmatched-y-tail row order.
- Non-equi/mixed `join_by()` conditions (Phase 7 J7): `ir_bind_join()`
  resolves each condition's columns by the spec's explicit side tag
  (`0`=left/`1`=right, not name-lookup order — required for self-joins with
  identical schemas), and `build_join_ast()` (`inst/binding/src/expr_eval.hpp`, a
  side-aware sibling of `build_ast()`, NOT a retrofit of it) emits
  `column_reference(LEFT|RIGHT)` nodes for `gpu_cond_join()`
  (`cudf::mixed_join()` when ≥1 equi condition, `cudf::conditional_join()`
  otherwise).
- Key type coercion (F06/A3): `resolve_join_key_types()` (verb time, schema
  only) walks every key pair (equi and non-equi) with
  `resolve_common_col_type()` (R/bind.R, shared with bind_rows/set ops) and
  raises `dplyr_error_join_incompatible_type` with dplyr's text (type labels
  from `vctrs::vec_ptype_full()`, so factor hashes match). Compatible-but-
  different equi pairs go in `join_spec$key_casts` (travels on `ast$by`);
  matching types leave it `NULL` and lowering is untouched (perf). Merged keys
  (`keep != TRUE`, mutating) are cast in place on both sides and the output
  key has the common type (`build_join_output_info()`, also `cast_keys` so
  the optimizer won't push a predicate on such a key below the join).
  `keep = TRUE`, semi/anti and non-equi columns keep their original types:
  `apply_join_key_casts()` (R/lower.R) matches on cast copies (only the side
  that needs a cast) appended as trailing temp columns and
  `drop_join_key_temps()` removes them afterwards (not via `right_drop`, which
  would also switch on right/full coalescing). Non-equi pairs are recorded in
  `key_casts` too, except numeric pairs (`INT32`/`INT64`/`FLOAT64`), which the
  AST evaluator widens itself (it can only cast to INT64/FLOAT64, so Date vs
  POSIXct or logical vs integer need the copies). The condition IR is bound
  against the schemas extended with the copies (`cond_by` names them), so the
  evaluator never sees mismatched operand types. `cast_join_key_column()`
  errors clearly on a factor key whose levels are unknown (NULL).
  Factor -> STRING uses `gpu_decode_factor()`, never `gpu_cast_column()`.
  `gpu_cast_column()` is the vctrs cast: a Date -> POSIXct (microseconds)
  cast nulls the days outside [-719528, 2932896] silently, as dplyr's
  `vec_cast()` does for `bind_rows()`, set ops, `rows_*()` and join keys (#133).
  A Date sent to the other TIMESTAMP_* targets is a plain cast (unreachable).
  An all-NA logical key against a STRING/factor/Date/POSIXct key (#70) is not
  rejected by the schema: `resolve_join_key_types()` records an
  `unspecified = TRUE` cast (with `marker` for a `vctrs::unspecified()` column,
  from the tbls' `$unspecified`; the partner's zone and levels ride in the
  entry). When the join runs, `apply_join_key_casts()` first checks the values
  of every such pair in `by` order on its source column
  (`check_unspecified_join_key()`: all null with rows, else the
  incompatible-type error), whichever side holds it and before any temp copy
  is made, so the first bad pair is named; `cast_unspecified_join_key()` then
  replaces the column with a null column of the other side's physical type. Whether the column is
  all NA is the data's, and dplyr raises that error at the verb, so a lazy
  `push_join()` that holds an unmarked cast (`join_key_check_reads_data()`)
  is a plan break: it records the join and computes it at once. A pair with no common type after such an unchecked pair is stored as
  `join_spec$key_abort` (dplyr names the first bad pair in `by` order, and the
  earlier pair is only known from the data); `apply_join_key_casts()` raises it
  after the earlier pairs' checks. `check_unspecified_key_result()` reproduces
  dplyr's `vctrs_error_cast` for a merged x-side key without marker when the
  join returns no rows. Non-equi/rolling pairs with such a key go to the CPU
  (`join_key_fallback_reason()`); the optimizer's "push no filter below such a
  join" rule (unmarked casts only: a marker key has no data check) is a guard
  for a hand-built plan. The output key takes the
  cast type, the factor side's levels (either side) and the POSIXct side's zone.
- Rolling joins (F24): `join_by(<== keys>, closest(x$t <op> y$s))` with exactly
  one `closest()` (`>=`, `>`, `<=`, `<`) is native when the rolling pair is one
  type in `join_rolling_types` (INT32, FLOAT64, Date, POSIXct, STRING) or an
  INT32/FLOAT64 mix (recorded in `key_casts`; the cast copy is searched).
  `parse_join_by()` carries `filter` as a vector parallel to `op`;
  `lower_join()` sends the `filter != "none"` condition to `gpu_rolling_join()`
  (`inst/binding/src/ops_join.cpp`), never to the AST join (an inequality join plus a
  per-row max is O(n*m) pairs). The kernel: stable-sort y by (equi keys,
  rolling key), nulls first; `lower_bound`/`upper_bound` give each x row's equi
  group and boundary candidate; validity checks (group range, null rules:
  non-null x needs a non-null candidate, null x matches only a null candidate
  and only for `>=`/`<=` with `na_matches = "na"`, `"never"` drops any x row
  with a null key); a FLOAT64 rolling value has three kinds (present, null,
  NaN from GPU arithmetic: cudf sorts NaN after +Inf), a candidate must have
  the x row's kind, a missing kind matches like null does, and under `"never"`
  a NaN in any FLOAT64 key of the x row matches nothing; a second search gives the tie block; scan/repeat/sequence
  expand blocks into gather maps (right/full append y rows nobody picked with
  the left sentinel), then `build_join_result()` runs unchanged, so
  `multiple=`/`unmatched=`/`relationship=` act on the post-filter matches like
  dplyr. semi/anti keep x rows with/without a block. The optimizer never
  pushes a right-only predicate below a `closest()` join (`right_push_ok`).
- Non-equi STRING pairs (F24): cudf's AST can't compare strings, so
  `resolve_join_key_types()` records a `string_codes` cast and
  `apply_join_key_casts()` appends one INT32 code column per side from
  `gpu_string_codes()` (dense rank of both columns concatenated, nulls stay
  null, bytewise UTF-8 = vctrs' C locale); `cond_by` names them. STRING against
  a non-STRING stays on the fallback.
- `multiple = "error"`/`"warning"` (undocumented, defunct in dplyr's NEWS but
  still working through vctrs) never reach the native code: `mutating_join()`
  sends them to the CPU fallback for every join shape, before validation, so
  `build_join_result()`/`apply_multiple_filter()` only see all/any/first/last
  (anything else is an internal error). `join_route_to_fallback()` runs dplyr
  from a frame that inherits the global env when the user's call was direct, so
  dplyr's own advisory many-to-many warning survives the fallback. Under
  right/full `multiple = "first"/"last"/"any"`, `apply_multiple_filter()` lists
  each y row no kept pair uses once as unmatched (not once per capped-out pair).
  `join_map_stats()` runs on the maps AFTER that filter: vctrs resolves
  `multiple` first, so `relationship=` and the "remaining y rows" of
  `unmatched = "error"` see only the kept matches.
- Which row a relationship error or the many-to-many warning names (#263): vctrs
  (`expand_compact_indices()`) visits the x rows in increasing order; at x row i
  the x-side check comes first (more than one match: "x" error at i), then i's
  matches in y's key order, and the first y row an earlier x row already
  matched is the "y" error (one-to-one, one-to-many) and the warning's y row.
  `join_map_stats()` (`ops_join.cpp`) reports `left_multi_first`,
  `right_multi_at` (the x row where the first y repeat is met: the minimum over
  y rows of their second-smallest matcher) and `right_multi_first` (the y row
  met there: the smallest row for an equi/rolling join, ordered by the y
  non-equi column for one inequality); `check_relationship_one_to_one()` raises
  the x error when `left_multi_first <= right_multi_at`, else the y error. The
  y row costs a hash of the matched pairs, so it is only worked out when the R
  side reads it: `join_multi_need()` turns the `relationship` (`rel_arg` of the
  `gpu_*_join()` calls, `""` for none) and `multiple` into which of the three
  are computed (default `multiple = "all"` relationship: the y row only when an
  x row has several matches too). A default left join of facts onto a
  dimension table pays nothing new. The rule is exact for one nesting
  container. vctrs splits y's keys into several (`compute_nesting_container_info()`)
  when more than one key column remains from the first non-equi condition on
  (`between()`, `within()`, `overlaps()`, an inequality written before an `==`,
  `closest()` before one), and then meets an x row's matches container by
  container, each with its own size: `join_by_may_split()` detects the shape, and
  once the GPU has found a one-to-one/one-to-many violation,
  `check_nonequi_cardinality()` (R/lower.R) recollects the key columns of the two
  inputs the check ran on and runs the real dplyr verb on them
  (`join_relationship_recheck()`, R/join.R), re-raising its relationship error
  (only the three `dplyr_error_join_relationship_*` classes). When dplyr raises
  no relationship error (it finds no violation because the GPU kept other
  matches, e.g. `multiple = "any"`, or it fails for another reason), the GPU's
  own error is raised with the GPU's row. This error path copies both inputs'
  full key columns to the host, and vctrs allocates the join's whole match
  count before it raises. The many-to-one error and the existence of a
  violation don't depend on the order.
  dplyr warns about many-to-many for equi joins only, so no warning is affected.
- `by = character()` (F06/A4): detected by `is_cross_by()` in every join verb;
  the lifecycle warning is raised once from the verb (`warn_join_cross_by()`,
  `env` = dplyr's namespace so it says "dplyr 1.1.0"). A join that ends on the
  CPU fallback (`join_route_to_fallback()`, `nest_join()`) warns from the verb
  too and mutes the copy dplyr raises inside
  (`mute_cross_by_warning()`). The node is a normal `join_type` join with an empty spec, `keep = TRUE`, `cross_by = TRUE`;
  `lower_cross_by_join()` decides at execution time from the two row counts
  (cartesian via `gpu_cross_join()`, NA-padded outer results for an empty
  side, semi/anti = "y has rows"), synthesizes the cardinality diag for
  `check_join_cardinality()` (default relationship many-to-many). Never a
  hash join on a constant key. A keyless side may not be pruned to zero
  columns (row count lost): `join_keep_a_column()` in the optimizer.
- Join validation (F36): `check_join_cols_unique()` (R/join.R) is dplyr's
  `check_join_vars()` ("Join columns in `x` must be unique.", plain
  `rlang_error`), run on the raw `by` in every join verb before any routing.
  The advisory many-to-many warning follows dplyr's `compute_join_relationship()`:
  `mutating_join()` decides at the verb call (`join_may_warn_many_to_many()`:
  all-`==` spec and `join_is_direct(user_env)`, a port of `is_direct()`); when it
  may not warn, a default `relationship` becomes `"many-to-many"` on the node
  (a no-op check, survives optimizer rebuilds). A filter above such a join may
  move into the inputs: the warning is raised from the unfiltered keys, so its
  row numbers are dplyr's ("Join check", #112). Cast-key temp
  columns in `apply_join_key_casts()` get names absent from both schemas
  (`.cuplyr_key_x1`, then `_1`, ...). `vctrs::unspecified()` columns upload as
  BOOL8 and are named in `$unspecified` (tbl field, like `fixed_keys`); only
  `push_op()` row-only nodes (filter/arrange/slice/barrier), group_by/ungroup,
  compute and semi/anti joins (`push_join()`, x side) carry it, and
  `collect_frame()` restores the class for still-BOOL8 all-NA columns. `select`,
  `rename` (also rename_with(), relocate()), `mutate` and `window` nodes carry it too
  (`carry_unspecified()`, R/execute.R, from the node's name map; a table with no
  marker returns at once): a mutate keeps the names no expression overwrites plus
  a bare copy of an unspecified column; a window node (the first step of a window
  mutate()/filter()) keeps all of them, its outputs being temps.
  Every other verb drops it (plain logical). The two places that bypass `push_op()`
  keep it honest: `names<-.tbl_gpu` remaps it by position (dropping a name
  that ends up duplicated), and the same-layout shortcut of
  `cast_gpu_to_gpu()` keeps only markers that `to` also has.
- Groups (F06): every join type keeps `intersect(x$groups, output names)`
  and `x$group_drop` (`push_join()`); there is no D3 "joins clear groups" rule
  any more. `gpu_fallback()` regroups with `.drop = x$group_drop` and reads
  `.drop` back from the result, so CPU-fallback joins keep it too.
- `nest_join()` is still a CPU fallback; its default `name` is
  `as_label(enexpr(y))` and it warns for `by = character()` from the verb.
- Ensure desired column names exist before calling `gpu_select`

- Matrix / list / data frame columns (#70): `unsupported_column_labels()`
  (R/tbl-gpu.R) is the one rule for "no GPU form" -- a class with no GPU type,
  a matrix with ncol != 1 (or > 2 dims), a list or a data frame column. A
  one-column matrix uploads as a plain column. `tbl_gpu()` raises
  `cuplyr_error_unsupported_class`; `gpu_fallback()` raises the
  `..._result_class` subclass for a CPU result, except a result with a list /
  data frame column, which stays a plain tibble (`has_list_column()` first).

### Optimizer Barriers
- Barrier reattachment uses a helper to avoid R copy-on-modify pitfalls
- Be careful when modifying AST nodes in place

## Common Patterns

### Expression Parsing (R side)
```r
# Capture unevaluated expressions
dots <- rlang::enquos(...)

# Get expression text
expr_text <- rlang::quo_text(expr)

# Get raw expression
raw_expr <- rlang::quo_get_expr(expr)

# Check if symbol (bare column name)
if (is.symbol(raw_expr)) col_name <- as.character(raw_expr)

# Check if call (function application)
if (is.call(raw_expr)) {
  fn_name <- as.character(raw_expr[[1]])  # e.g., "desc", "-"
  arg <- raw_expr[[2]]                     # first argument
}
```

### Column Index Conversion
```r
# R uses 1-based, C++ uses 0-based
col_idx_r <- match(col_name, .data$schema$names)  # 1-based, NA if not found
col_idx_cpp <- col_idx_r - 1L                      # 0-based for C++
```

### Validation Patterns (C++)
```cpp
// Bounds check
if (col_idx < 0 || col_idx >= view.num_columns()) {
    Rcpp::stop("Column index out of bounds: %d (table has %d columns)",
               col_idx, view.num_columns());
}

// NA check in LogicalVector
if (LogicalVector::is_na(value[i])) {
    Rcpp::stop("NA values not allowed in parameter");
}

// Row count limit (int32 for indices)
if (view.num_rows() > static_cast<cudf::size_type>(INT32_MAX)) {
    Rcpp::stop("Table too large (max ~2.1 billion rows)");
}
```

## Known Issues & Sharp Edges

### Environment-Specific cuDF Issues
_Reference notes below were written against cuDF 25.12.0; cuplyr is now developed and tested on cuDF 26.10 (minimum 26.02), see `cudf/version_config.hpp`. Where a note says "25.12", re-check it on 26.10 before relying on it._

libcudf 26.x behaviour that differs from 25.12 and that cuplyr works around (#94; each has a test in `tests/testthat/test-libcudf26-ast.R` or the F105 file):
- AST functors take only the operand types they are defined for (25.12 let C++ convert silently): `sqrt/exp/log/sin/cos/tan/floor/ceil` need FLOAT64 operands, `abs()` a signed one, `^` on two integers is an integer power (so `^` always computes in doubles), and BITWISE_XOR is not defined for BOOL8 (`xor()` lowers to `NOT_EQUAL`). `build_ast()` casts the operand of the float functions and `^` first (`target` / `retype_unary`); a BOOL8 `abs()` operand is cast to INT32 in the IR instead (`ir_parse_bool8_cast("abs", "cast_int32")`, R/ir.R), so the node's static type is INT32 wherever a parent reads it.
- `cudf::dictionary::encode()` returns its keys in order of first appearance, not sorted as its header says; only the F105 test fixture builds dictionaries (`with_sorted_keys()`), production code reads whatever key order a file has.
- Parquet statistics (#33), probed with libcudf's own reader on the F85 fixtures (not through cuplyr): a row group whose footer min/max is NaN is still skipped wrongly on 26.10.2 (`d > 1` on `nan_footer_stats.parquet` loses rows 2 and 3), so double comparisons stay above the scan. The string probes on `deprecated_string_stats.parquet` all returned the right rows on 26.10.2; string pushdown stays off all the same until it is proved on more files.
- **Header locations differ by version**: `bitmask_allocation_size_bytes` is in `cudf/null_mask.hpp`. There is no `cudf/bitmask.hpp` file in this version at all.
- **Join headers**: Use `<cudf/join/join.hpp>`, not `<cudf/join.hpp>`. That header declares `inner_join`, `left_join`, `full_join`, and `cross_join`. It also still declares free-function `left_semi_join`/`left_anti_join`, but both are marked `[[deprecated]]` in favor of the object-oriented API below.
  - Non-deprecated semi/anti joins: `<cudf/join/filtered_join.hpp>`, class `cudf::filtered_join` — construct once from a build table, then call `.semi_join(probe)` / `.anti_join(probe)` (each returns a `device_uvector<size_type>` of left-table indices).
  - Condition/mixed joins: `<cudf/join/conditional_join.hpp>` (AST-predicate joins) and `<cudf/join/mixed_join.hpp>` (equality keys + AST residual condition).
- **cuDF gather API**: `cudf::gather()` (in `cudf/copying.hpp`) takes an `out_of_bounds_policy bounds_policy` parameter (`NULLIFY` or `DONT_CHECK`, default `DONT_CHECK`) but has **no** `negative_index_policy` parameter — that enum only exists on the detail-namespace overload in `cudf/detail/gather.hpp`, not on the public API.
- **Avoid device-side Thrust** unless compiling with nvcc

### NaN vs NA (F55)
NaN is a value on the device: upload (`numeric_to_gpu()`, only `R_IsNA`
becomes null), arithmetic, collect, `is.nan()`, group keys and join keys keep
it. A fixed list of missingness-sensitive consumers reads a FLOAT64 operand
with NaN as null, via `nan_nulled_copy()` (`inst/binding/src/ops_common.hpp`) and
`eval_ctx::nan_as_null()` (`inst/binding/src/expr_eval.hpp`, cached per ctx index, a no-op
when the column holds no NaN so the AST kernel stays non-nullable): `is.na()`
and the six comparisons (`build_ast()`; a NaN literal there is a null scalar),
every `coalesce()` argument, `arrange()` keys (descending or holding nulls; an
ascending null-free key relies on libcudf sorting NaN last and tying NaN with
NaN, pinned by `test-166-arrange-nan-ascending.R`), `cummax()`/`cummin()` input,
equi-join keys under `na_matches = "never"`. Don't add an in-AST NaN guard:
it forces the nullable kernel (+50-90% on comparisons). `is.nan()` is an
`apply_handler()` op (valid and NaN).

### Type Consistency
R schema types MUST match actual GPU column types. If changing type handling:
- Update `R/utils.R::gpu_type_from_r()`
- Update `inst/binding/src/transfer_io.cpp::df_to_gpu()`
- Update tests for round-trip behavior

### String Column Operations
A STRING column is a parent (null mask, row offset) with one child: the offsets
column. Its width is INT32, or INT64 once the column's characters reach
`cudf::strings::get_offset64_threshold()` (default INT32_MAX, env
`LIBCUDF_LARGE_STRINGS_THRESHOLD`); a cudf-made result can be either, so never
assume 32 bits.
- Read through `cudf::strings_column_view`: `offsets()` is the offsets child and
  `chars_begin(stream)` is the first byte of the chars buffer. Neither applies the
  view's `offset()`: row i of a sliced view uses offsets `[offset() + i]` and
  `[offset() + i + 1]`, and its bytes start at `chars_begin() + offsets[offset()]`.
  Never use `col.data<char>()`: the parent's data buffer is the chars, but
  `data<T>()` adds `offset()`, a row count, to that byte pointer.
- A 0-row strings column from cudf can have no children (`num_children() == 0`),
  so check before `child(0)`.
- Upload (`character_to_gpu()` in `inst/binding/src/transfer_io.cpp`): the width is chosen once
  per column from its total UTF-8 bytes (`>= threshold` -> INT64, libcudf's rule).
  With large strings disabled (`LIBCUDF_LARGE_STRINGS_ENABLED` not exactly `"1"`)
  `tbl_gpu()` refuses such a column up front (`check_string_columns_fit()` in
  `R/tbl-gpu.R`, class `cuplyr_error_string_too_large`, before any column is
  uploaded); `character_to_gpu()` keeps a plain C++ error for its other callers.
  A GPU op whose result crosses the limit fails with libcudf's own error
  (`cuplyr_error_gpu`).
- Collect (`gpu_to_character()` -> `fill_strings<OffT>()`): `HostValidity` copies
  only the mask bytes the view's rows cover and applies the bit offset, so a
  sliced view reads correctly for every column type.
- Test hooks (internal): `gpu_string_offsets_width(ptr, col_idx)` (32L/64L/NA) and
  `gpu_collect_slice(ptr, names, begin, end)` (collect a zero-copy `cudf::slice`).

### Memory Semantics
- Ops that build new rows (filter, arrange, slice, joins, summarise, bind_rows) allocate new columns; ops that pass columns through (select, relocate, rename, the untouched columns of mutate/transmute, a bare copy `a = x`, the input columns of a window mutate, bind_cols) **share** the input's columns, so they allocate nothing for them (see "Shared columns")
- Peak memory for sorting: ~2x table size
- `gpu_memory_state()` monitors it: `used_bytes` is the device (all processes, includes what the pool reserved), `pool_used_bytes` is what this session has allocated from its memory resource; see "Memory resource"
- GC frees GPU memory via pointer release: a column is freed when the last table sharing it is finalized. Under the pool this lowers `pool_used_bytes`, not the device's `used_bytes`
- **Release scopes (F58)** free a user-level call's intermediates when it returns instead of at the next GC (below). What a user-level call returns belongs to the user and is never freed early; a `tbl_gpu` the user made and dropped (the `group_by()` result of a one-line pipeline) still waits for GC, and so does the inner result of a verb dplyr builds from several cuplyr verb calls (`add_tally(sort = TRUE)` = `mutate()` then `arrange()`, each its own user-level call)
- Tests that ask how much a table occupies or that memory comes back measure the allocator (`gpu_alloc_used_bytes()`, `gpu_alloc_snapshot()` in `tests/testthat/helper-memory.R`, or F56's `gpu_alloc_tracking()`); a claim about the CUDA driver (device-level usage) runs in a pool-off subprocess (`run_with_pool_off()`)

#### Release scopes and the OOM retry (F58)

**Ownership rule.** A GPU table belongs to the *user-level call* that made it: the innermost cuplyr function on the stack whose caller is not cuplyr code (`gpu_entry_frame()`, `R/utils.R`). A verb called from the console, a user function, a data mask (a `filter()` predicate, a join's `y` promise), or another package is a user-level call. A cuplyr function called by cuplyr code, also through a dplyr generic (UseMethod gives the method its generic's caller), works for the user-level call around it. Base closures that call back (`lapply`, `vapply`, `Map`, `Reduce`) are looked through. "cuplyr code" means a frame whose function's environment is the namespace, or a closure made by a running cuplyr frame. A test file's environment descends from the namespace under `load_all()`, so `topenv()` can't decide it. A caller that is no running frame (a data mask, an `eval()` environment) counts as user code: when in doubt the table is the user's and is left to GC.

**Two kinds of scope** share one stack in `inst/binding/src/gpu_scope.cpp`:
- A *step scope*: `wrap_gpu_call()` opens one around every GPU step. While it is innermost, `make_gpu_table_xptr()` (the only place a `GpuTable` is made) records each new table in it. On close, it releases what it recorded that is not reachable from the step's value; the reachable tables move to the scope below.
- A *call scope*: the first step of a user-level call opens it, just below that step's scope (`gpu_call_scope_ensure()`). It stores its id in the call's frame (`.__cuplyr_call_scope__`, set from C++ together with the push) and registers `gpu_call_scope_exit(frame, returnValue(NULL))` on that frame with `do.call(on.exit, ..., envir = frame)`, before it opens. It records nothing. It collects what the call's steps kept, and on exit releases every one not reachable from the call's return value; a failed or interrupted call keeps nothing. What it keeps is **not** handed down: no enclosing scope ever sees a user-level call's result. This is what makes a `tbl_gpu()` evaluated inside a verb's argument, predicate or memoised helper safe.

So every multi-step verb (window filter stages, the keys `cur_group_id()` joins on, `reframe(.by)`, a lazy input that `slice_sample()`/`bind_rows()`/`bind_cols()` computes, `group_trim()` loops) frees its step tables with no per-verb code. Nothing else opens scopes.

Rules for code in the package:
- `keep` is walked through lists, pairlists (dotted ones too), attributes (a `list_of`'s ptype) and ALTREP payloads (`gpu_handle_src()`, the `vec_proxy()` row-handle vector, holds its source table); it does not enter environments, closures or calls. A table returned only there, or parked in a cache that outlives the call, is released when the call returns. The walk runs only if the closing scope still holds a live table, and visits a shared list, pairlist or ALTREP once.
- A call that returns by a non-local return (`rlang::return_from()` in `vctrs_delegate_dplyr_binder()`) settles its scope with the value first (`gpu_call_scope_settle()`). An unwind would otherwise close it with nothing kept.
- A GPU op outside `wrap_gpu_call()` is not recorded (left to GC) and gets no OOM retry, so every op that creates a table goes through one. `gpu_head()` (the `print()`/`glimpse()` previews) returns host data and makes no table.
- A released table raises "GPU table was released" from `get_table_view()`/`get_shared_column()`; it never looks empty. Only tables a step created are ever released, so inputs, lazy sources, and the table `filter(TRUE)`/`rename()` hand back are safe. Closing an id also closes any scope left open above it (a call scope left open there is dropped without releasing anything, since its call may have returned what it holds); an unknown id is a no-op. Ids are doubles from a 64-bit counter.

**`wrap_gpu_call(op, expr, reword = TRUE)`** (`R/utils.R`) wraps every GPU step: `push_op()`/`push_chain()`/`push_join()`, `compute()`, `collect()`, `tbl_gpu()`'s upload, the casts/null columns/remaps of `bind_rows()` and set-operation alignment, `slice_sample()`'s gathers, the `.drop = FALSE` summarise assembly, vctrs null tables. In the outermost active wrapper only, it retries once on an OOM (`gc()` + `gpu_gc()`, then `expr` is evaluated again in the caller's frame, with the first attempt's warnings muffled in the retry); a second OOM raises `cuplyr_error_gpu_oom` (`gpu_oom_abort()`, R/gpu-memory.R: the user's call, `$memory` = `gpu_memory_state()` read then, the allocator's error as `$parent`, a message with the device and session sizes and what helps). A multi-step verb retries the failed step, not the whole verb. So **`expr` must be safe to run twice**: it reads its inputs, assigns nothing it reads before assigning, and draws no random numbers (`slice_sample()` wraps only the gather after `sample.int()`). It rewords only what the GPU layer raised (a `C++Error`, or a plain `stop()`); a condition R code classed on purpose (`cuplyr_summarise_rerun`, `cuplyr_error_rowwise_retype`, `dplyr_error_join`, rlang errors) passes through unchanged. `compute()` passes `reword = FALSE`: a lazy plan's lowering errors read as they did before F58. A sticky CUDA error (`is_gpu_fatal_error()`: `cudf::fatal_cuda_error`, or a message of a GPU-layer error or allocation failure that holds the name of one of `gpu_fatal_cuda_errors` (the errors CUDA's header says the process must restart after: IllegalAddress, LaunchFailure, ExternalDevice, ...) or CUDA's `cudaGetErrorString()` text for it, which is all cuplyr's own `check_cuda()` says; every later allocation then fails as a `bad_alloc`) is checked before the OOM test, on the first attempt and on the retry, and raises `cuplyr_error_gpu_fatal` at once, by the innermost wrapper, so the headline can name an internal step (`gpu_fatal_abort()`: no `gc()`, no retry, "restart R"); `csv_cpp_error()`/`parquet_cpp_error()` let it through. `rowwise_attempt()`/`rowwise_rewrite_dots()` re-raise a `cuplyr_error_gpu_oom` or `cuplyr_error_gpu_fatal` instead of rerunning on the CPU.

To check a verb, measure what a full `gc()` releases with the result still referenced (`tests/testthat/test-parity-F58-free.R`). `gpu_oom_inject(n)` (`inst/binding/src/oom_inject.cpp`) is the test hook: the next `n` RMM allocations throw `rmm::out_of_memory`.

### Shared columns (F57)
`inst/binding/src/gpu_table.hpp`: the XPtr behind `tbl_gpu$ptr` holds a `GpuTable`, a vector of `SharedColumn`s (F61: a `cudf::column_view` plus a `std::shared_ptr<const void>` owner of the device memory behind it; `operator->` returns the column itself, so `col->view()` reads the same as for the old `shared_ptr<const cudf::column>`). `view()` builds a `cudf::table_view`, so every `get_table_view()` caller works unchanged. Rules for C++ ops:
- A column that belongs to a table is **immutable**. Nothing may `release()`/move a column out of an input table, take a `mutable_view()` of one, or `set_null_mask()` it; the `const` makes that a compile error. Ops mutate (`set_null_mask()`, ...) only columns they just created, while they still own them as `std::unique_ptr<cudf::column>`, then hand them over with `share_column()`/`make_gpu_table_xptr()`.
- To pass an input column through, put `get_shared_column(ptr, i)` into the result's column vector (`gpu_select`, `gpu_bind_cols_impl`, `gpu_window`'s input columns, `gpu_mutate_expr`'s untouched columns, the unreplaced columns of `gpu_remap_codes`/`gpu_decode_factor`/`gpu_cast_column`/`gpu_cast_to_string`), then `make_gpu_table_xptr(std::vector<SharedColumn>)`. `make_gpu_table_xptr(std::unique_ptr<cudf::table>)` still exists for freshly built tables.
- `gpu_mutate_expr()`: a bare column copy (`mutate(a = x)`) is an alias slot of the evaluation context (`eval_ctx::push_alias()`, `materialize_top_level(alias_ok = true)`), which the result resolves back to the input column; `gpu_compute_column()` keeps copying (its result must be an owned column). Two outputs on one computed slot share it.
- A column's device memory is freed when the last table (or, inside an op, view holder) sharing it goes; a result stays valid after its source table is garbage collected.
- Do not hold raw `cudf::column_view`s across calls: they are valid only while some table holds the column.
- **Chunk-owned buffers (F61)**: a `SharedColumn` made from a `unique_ptr<cudf::column>` is its own owner. `group_split()` (`gpu_split_rows()`, `inst/binding/src/ops_slice.cpp`) gathers the rows into group order (skipped for ungrouped input) and cuts the result with ONE `cudf::contiguous_split`, which allocates one packed buffer per chunk. A chunk's `SharedColumn`s are the views of `packed_table.table`, all with that chunk's `rmm::device_buffer` as owner, so a kept chunk holds exactly its own rows' bytes (plus alignment), used or not, and the gathered table and the input are free once the split returns. Other ops need no special case: `get_shared_column()`/`select`/`bind_cols` pass a chunk's column on and keep only that chunk's buffer alive. A single group (ungrouped input or one key) skips the split: its table shares the gathered (or input) columns. Measured at 1e6 rows, 4 columns (ms, median): `group_split` 100 groups 14, 10k groups 57 (tibble 25 / 112); `gpu_split_rows` alone 2 / 16.

### Sorted fast paths (#16)
Tables carry **no sortedness metadata** (dropped with numbers in the #16 design: every verb that filters, reorders, joins or falls back to the CPU would have to keep, update or clear a flag, a wrong flag is a wrong result, and the flag would only save the check below). Instead each site runs `cudf::is_sorted()` at run time on the exact keys it would sort or group by, and takes a cheaper route when they are already in order. `inst/binding/src/sorted_path.hpp/.cpp` hold the helpers: `check(route, keys, orders, nulls)` (rows >= the route's threshold and `is_sorted`), `check_arrange()` (the arrange route, or `arrange_string` when a key is a string), `check_ascending(route, keys)` (every column on the allowlist, ascending, nulls AFTER), `hit(site)`.
- **Hooks (tests)**: `gpu_sorted_min_rows(n)` takes and returns a named integer vector, one entry per route (`arrange, arrange_string, window, summarise, distinct, n_distinct`): `NA_integer_` reads, one number sets every entry, a named vector sets the entries it names (an unknown name is an error); the return value is the vector as it was, so passing it back restores everything. `gpu_sorted_hits()` gives named counts `arrange, window, summarise, distinct, n_distinct` of fast paths taken in this process. A table with fewer rows than its route's threshold (and a 0-row table) never runs a check. Tests that want the paths on small tables set the thresholds to 0.
- **Thresholds, from measurement** (`scratchpad` grid: eager tables, `gpu_sync()` before the clock, median of 11, OFF/ON/OFF/ON, int key with 1e4 distinct values and the same as strings): the check is one launch + comparator setup + a host sync, about 0.045 ms end to end whatever the size (random data fails at the first inversion; sorted data scans it all, +0.03 ms at 1e6 to +0.12 ms at 1e7 for one int key). A default is the size from which that is <= ~5% of the op on unsorted input. Unsorted int key, ON vs OFF: arrange 0.22 ms -> +19% at 1e5, +15% at 1e6, +8.6% at 3e6, +4.6% at 4e6, +1.3% at 1e7, so **arrange 4,000,000**; distinct +13% at 1e6, +5.1% at 2e6, +3.7% at 3e6, so **distinct 3,000,000**; arrange of a string key (1+ ms from 1e4 rows) +4.3% at 1e4, +2% at 1e5, so **arrange_string 10,000**; summarise +3.9% at 1e5, +4.7% at 3e5 (strings +3.7%), **summarise 100,000**; window +2-3% from 1e4 up, **window 100,000**; n_distinct +2% at 1e4 (the op is 1.5 ms), **n_distinct 10,000**. Sorted input at the defaults: arrange 1e7 1.96 -> 0.32 ms (6x), 4e6 0.73 -> 0.26; arrange string 1e6 6.1 -> 0.26 (23x), 1e7 57 -> 0.56; summarise 1e7 2.6 -> 1.7 ms, strings 4.1 -> 2.1, 1e6 0.8 -> 0.6; window 1e7 4.8 -> 2.5, string 1e6 7.2 -> 1.3; distinct 1e7 1.5 -> 0.73, 3e6 0.63 -> 0.44; n_distinct 1e7 17.1 -> 1.3 (13x), 1e6 2.8 -> 0.62, strings 1e7 59 -> 1.6. Worst case for the check is data that is sorted except at the very end (the scan runs, then the sort runs): arrange +7.6% at 1e7, +8.7% at 4e6; distinct +9% at 3e6-1e7; summarise +4-6%; window +2-5%; n_distinct +1-2%. The hook is internal (not exported; `cuplyr:::gpu_sorted_min_rows()` outside the package); the defaults were measured on one GPU (RTX 5070) and one key shape, not tuned per GPU. String-key summarise sorted except at the end: +1.6% at 1e6, +8.6% at 1e7 (review 2). The arrange default was tuned on one non-null INT32 key, which libcudf sorts with its radix path; a multi-key, string or nullable sort is a comparator sort, several times dearer (two keys, 3e6 rows: 5.04 ms sorted below the threshold vs 0.31 ms with the check, 9.95 ms unsorted), so a lower threshold there would pay: not done.
- **Each check is a host sync**: `is_sorted()` returns a bool, so every guarded op at or above its threshold blocks the stream once, and the n_distinct route also round-trips a scalar to the host and back. That is part of the 0.045 ms, and why nothing below 1e4 rows is checked (F110's per-call bound is sensitive to ~25 us; `eager_verb_floor_1e3` was 1.04x with the checks in).
- **Exact class** (any key type, floats included): `gpu_arrange()` (keys after `nan_nulled_copy()`, the sort's own orders and null precedence; sorted -> returns the input columns shared, no copy) and the window sort in `gpu_window()` (group + order columns, so ungrouped windows with an order such as `min_rank(x)` too; sorted -> `work_view = needed_view`, no perm, gather or scatter). The identity argument: `cudf::is_sorted()` uses the same `self_comparator::less` (physical element comparator) as `stable_sorted_order()`, on the SAME views, orders and null precedence, so for a table it calls sorted the stable permutation is the identity (ties keep input order either way, so NaN/NA ties, -0/0 ties, strings and factor codes are all covered), and skipping it gives the identical result.
- **Switching class** (`summarise`, `distinct`, `n_distinct`): a different algorithm with its own equality rules, so only an **allowlist** of tested key types takes it (`switch_key_type()`): INT8, INT16, INT32 (factor codes), INT64 (integer64), BOOL8, TIMESTAMP_DAYS (Date), TIMESTAMP_MICROSECONDS (POSIXct) and STRING (STRING not for distinct). FLOAT32/64 (dplyr groups NaN apart from NA but -0 with 0, while arrange ties NaN with NA, so "sorted" doubles can interleave NaN and NA), DICTIONARY32, DECIMAL*, DURATION*, UINT*, other timestamp units and nested types keep today's route. The check is ascending with nulls after (dplyr's group order).
  - `gpu_summarise()` grouped: `groupby(INCLUDE, sorted::YES, ASC, AFTER)`; the result already is dplyr's group order and first appearance, so F33's key sort and #50's first-row request and sort are skipped (`first_row_req`); the hit masks need no reorder either. Still one `gb.aggregate()` for every request.
  - `gpu_distinct()`: `cudf::unique(KEEP_FIRST, EQUAL)` over the key columns (equal key tuples are adjacent; the first of a run is dplyr's first occurrence, in input order) instead of `stable_distinct()`. No STRING key: `cudf::unique` is slower than `stable_distinct()` on strings (the string check adds 0.06-0.39 ms too).
  - ungrouped `n_distinct()` (`AggKind::NUNIQUE`, `num_groups == 0`): `cudf::unique_count(col, na_rm ? EXCLUDE : INCLUDE, NAN_IS_VALID)` as a 1-row INT32 column. **All-null column**: `unique_count()` returns 0 for any all-null column whatever the policy, but today's groupby counts that one NA, so `null_count == size` returns `na_rm ? 0 : 1` (`n_distinct()` of an all-NA column is 1, dplyr's answer).
- **Measured and dropped**: (1) a sort-merge join for inner/left joins with sorted x keys (libcudf `sort_merge_join`, skipping the map sort) won only on single-INT32-key shapes whose output is about x's size (1.08-1.75x on left joins), and lost elsewhere end to end at 1e6-1e7 rows: two keys 0.59-0.71x, y keys repeated 0.75-0.84x, a small x against a 1e7-row y 0.83x, string keys 0.22-0.27x (0.75x in the best shape); libcudf 26.10 sorts y on every call and binary-searches every x row, and its map order is undocumented, so it also needed an order guard. (2) `distinct()` on sorted STRING keys through `cudf::unique`: 0.43x-0.98x in five of six shapes (1e6 rows 0.59-0.72x, 1e7 rows x 1e5 keys 0.43x), only 1e7 rows x 1e7 keys gained (1.32x). (3) Sortedness metadata and `is_sorted` at upload / parquet read (above). Round 1 also had no per-route thresholds: one 100000-row threshold made unsorted arrange +16-20% and distinct +9-12% at 1e5-1e6 rows.
- Tests: `test-parity-16-sorted-arrange-window.R`, `test-parity-16-sorted-group-distinct-join.R`, `test-parity-16-sorted-thresholds.R` (every path asserted by hit count, results by `expect_same_as_dplyr()`, eager and lazy; joins are result-only). Perf ids (`tests/testthat/test-perf-regression.R`): `arrange_sorted_eager`, `arrange_sorted_string_eager`, `summarise_sorted_keys_eager`, `distinct_sorted_eager`, `n_distinct_sorted_eager`, `window_sorted_grouped_eager`, `join_inner_sorted_eager` (hash route on sorted keys), and the guards for the thresholds `arrange_unsorted_eager`, `distinct_unsorted_eager` (1e6 rows, int key) and `distinct_sorted_string_eager`.
- Not done: ungrouped `n_distinct()` of UNSORTED data could use `cudf::distinct_count()` (1.25-6.1 ms vs 16.3 ms at 1e7); not a sortedness item.

### Memory resource (F57)
`cuplyr_backend_setup()` (`R/binding.R`, run by the first native call) calls `memory_resource_install()` (`R/gpu-memory.R`) when a GPU is present (there is no `.onUnload` step). `inst/binding/src/memory_resource.cpp` creates a cuplyr-owned resource and makes it current (`cuplyr::mr::make_current()`, see "Resource handles and nodes" below): `"async"` (default since F65) is a `cuda_async_memory_resource`, `"pool"` a `pool_memory_resource` over a cuplyr-owned `cuda_memory_resource`; both sit under a cuplyr `StatsNode` (the installed object), so bytes in use are exact. Pool and async measured the same within noise at F65 (per-call 1e3/1e6 rows and a 1e7-row window mutate, 3 processes). #32 re-measured them on RAPIDS 26.10 (`bench/memory-resource.R`, 6 processes per resource, ABBA order, `vignette("memory")` has the tables): at 1e3 rows async is 3-6% (0.007-0.03 ms) slower per call on arrange/mutate/filter/summarise and 8% (0.11 ms) on a left join, `select()` ties; at 1e6-2.5e7 rows (pipeline, join, group-by, arrange, README, parquet read/write) async is a consistent 0.5-3% slower in the median pair on five of seven (slower in all six pairs; arrange and parquet write tie); async reserves its peak plus up to ~70 MB (after `gpu_gc()` trimmed the 1 GiB priming) and `gpu_gc()` returns all of it, the pool keeps 1 GiB and doubles (README, 2.5 GB peak -> 4.3 GB); in a fragmentation pattern (192 MB request, six 64 MB holes, less than the request never used) the pool doubled 2.1 -> 4.3 GB while async's reservation stayed put. The default stays async: the pool's small-table advantage is 0.01-0.1 ms a call, async is the only one that gives memory back (the pool keeps its high-water mark until exit). F65: async gets `initial_pool_size` = `cuplyr.pool_initial` (priming only; `nullopt` for 0) and, by default, `release_threshold` = `nullopt` (RMM: the device total, so no automatic release and freed memory stays cached like the pool). CUDA's threshold caps the pool's WHOLE reservation, tables in use included, and is applied at every sync (libcudf syncs inside many calls): a fixed default threshold made a session holding more than it run 23-34% slower than the pool at 1e7-2.5e7 rows (round-1 review), so the threshold is opt-in via `cuplyr.release_threshold` / `CUPLYR_RELEASE_THRESHOLD` (bytes; NA/negative into `gpu_mr_install()` = none; an explicit `optional(0)` for 0, which keeps nothing and costs plain-cudaMalloc speed past the threshold). `gpu_mr_release()` (`cudaDeviceSynchronize()` + `cudaMemPoolTrimTo(pool, 0)`, no-op for pool/cuda) is called at the end of `gpu_gc()` (which catches its CUDA error and warns), so memory returns on `gpu_gc()` and in the OOM retry; `gpu_gc()` reports `released_bytes` (drop in `pool_bytes`; 0 for pool, NA for cuda). Under async `pool_bytes` is `cudaMemPoolAttrReservedMemCurrent`. `gpu_mr_release_threshold()` (internal) reads the async pool's `cudaMemPoolAttrReleaseThreshold` (NA under pool/cuda; the device total by default), so tests can pin the default. An unknown kind warns (naming option or env var) and means async, or, with the off switch set, warns that it is ignored and the resource is "cuda"; a zero-length/NA `cuplyr.memory_pool` option, and a zero-length/NA/"" `cuplyr.release_threshold` option, count as unset. If creating the DEFAULT async resource fails (`cudaMallocAsync` unsupported: RMM's constructor throws), `memory_resource_install()` installs "pool" instead and warns; an async named in the option/env var (`memory_resource_config()$explicit`) or a failing pool warns and leaves plain cudaMalloc (the warning names every error). An error before `gpu_mr_install()` was called (anything `memory_resource_config()` throws; an unreadable option is no longer one: it is invalid, warns and takes its default, #76) still calls `gpu_mr_install(FALSE, ...)`, which creates nothing but pins this copy of the library. `R/gpu-memory.R`'s decision logic is unit-tested with `gpu_mr_install()`/`gpu_mr_exists()` mocked (`tests/testthat/test-F65-round3.R`). Against plain `cudaMalloc` at 1e6 rows (F57 measurement, ms): arrange 1.52 -> 0.92, filter 1.14 -> 0.70, plain mutate 0.90 -> 0.64, window mutate 1.80 -> 1.22, summarise 1.30 -> 0.88; a 1e7-row window mutate 3.5 -> 2.7.
- Switches, read by the first load that creates the resource (a later load in the same process reuses it whatever they say, and reports it; restart R to change them). `memory_resource_install()` asks `gpu_mr_exists()` (this copy's `g_inst`, or `find_in_other_copies()`) first and, when a resource exists, calls `gpu_mr_install(FALSE, ...)` (reuse only) without reading the switches, so a reload never warns about them; the option wins over the env var: `options(cuplyr.memory_pool = FALSE)` / `CUPLYR_MEMORY_POOL` ("0"/"false"/"no"/"off" = off); `cuplyr.pool_initial` / `CUPLYR_POOL_INITIAL` (bytes; default min(1 GiB, a quarter of the free device memory); a larger request is clamped to 90% of the free memory; growth is the pool's own, doubling); `cuplyr.memory_resource` / `CUPLYR_MEMORY_RESOURCE` ("async", "pool", or "cuda"/"none" = no resource; an unknown value warns); `cuplyr.release_threshold` / `CUPLYR_RELEASE_THRESHOLD` (async only, opt-in, see above); `cuplyr.pool_initial` only primes. Off, when no earlier load created a resource, never calls `set_current_device_resource()`: plain `cudaMalloc`, `resource == "cuda"`.
- `gpu_memory_state()` adds `resource` ("pool"/"async"/"cuda"), `pool_bytes` (what the resource holds from the device) and `pool_used_bytes` (allocated from it now); both NA when "cuda". `used_bytes` stays device-level (all processes) and includes the pages the resource holds, so it does not fall when a table is freed under the pool, and falls under async only after `gpu_gc()` or an opt-in release. `gpu_allocatable_bytes()` (`R/gpu-memory.R`) = device free + (`pool_bytes` - `pool_used_bytes`): what cuplyr can allocate; callers that ask "will it fit" (`warn_if_join_too_large()`, `skip_if_insufficient_gpu_memory()`, the attach message) use it, not `free_bytes`. `gpu_gc()$freed_bytes` is the drop in `pool_used_bytes` under a resource (device-level free memory doesn't move), the rise in free device memory otherwise. `gpu_details()`/`show_gpu()` stay device-level.
- Lifetime: one resource per process, never freed (not by any load or unload, not at exit). The loader (`R/binding.R`) reuses the `cuplyr` DLL already in the session, so a `pkgload::load_all()` reload no longer loads a second copy; the multi-copy machinery below stays for copies loaded from other paths (the loader never loads a second one itself; a `dyn.load()` by hand can). Each copy has its own RMM per-device map (RMM's map statics are GLOBAL symbols in `cuplyr.so`), while libcudf stays bound to the map of the first copy loaded in the process; so a resource can be referenced from several copies' maps and from columns any copy created, and no copy can know it is unreferenced. `gpu_mr_install(enabled, kind, initial, release_threshold)` makes the process's resource current in this copy's map, creating it (`create()`) only when none exists and the switch is on. Later copies find it without any R state: each copy exports `extern "C" cuplyr_process_mr_v3()` (returns the copy's `g_inst`), and `find_in_other_copies()` walks the loaded objects with `dl_iterate_phdr()` for other `.../cuplyr.so` files, `dlsym()`s that function in each, and checks what it returns (magic, `kAbi`, `sizeof(Installed)`) before use. Nothing in the R session can forge, clobber or carry it over (round 2's `.cuplyr_mr_handle` option could be all three), and copies are never unmapped, so a pointer returned is always live. Bump `kAbi` and the `_v3` in the function name when `Installed` changes layout (#94 did, for the handle/node model). On RMM 26.10 the per-device map holds an owning `cuda::mr::any_resource` whose type-erasure vtable is code in the copy that installed it; the `RTLD_NODELETE` pinning below is what keeps it callable from every other copy and at exit. `pin_this_library()` (`dladdr()` + `dlopen(RTLD_NOLOAD | RTLD_NODELETE)`) pins every copy at its first install call: the resource's vtables, the map libcudf is bound to and the finalizers of a copy's columns live in that copy, so `pkgload::unload()`'s `dyn.unload()` must not unmap it. libcudf's own scratch goes through the first copy's map, so after a reload an F56 tracking window (which wraps the current resource of the copy that opens it) does not see libcudf-internal scratch; `pool_used_bytes` still does once the first copy had a resource. F56's `gpu_alloc_tracking()` wraps whatever is current, so it sits on top of the pool and still counts every allocation cuplyr makes.
- Resource handles and nodes (#94, `inst/binding/src/cuplyr_mr.hpp`). cuplyr supports RMM 26.02 and later, which use the `cuda::mr::resource_ref` model (RMM 26.10 has no `device_memory_resource` and no legacy `allocate(bytes, stream)` at all; 26.02 still has the class and its pointer map, which cuplyr touches in one marked block only, below), and 26.02 and 26.10 install and build resources differently (26.02: `set_current_device_resource_ref(ref)` stores a copy of what the ref refers to and `pool_memory_resource<Upstream>` is a template; 26.10: `set_current_device_resource(any_resource)` takes it by value and `pool_memory_resource`/`statistics_resource_adaptor` are refcounted non-template classes). So cuplyr writes its own resources once: a `Node` is a never-destroyed heap object (`StatsNode` counts bytes/allocations with relaxed atomics, `OomNode` in `oom_inject.cpp` throws `rmm::out_of_memory` while `g_remaining > 0`; both are `Forwarder`s), and RMM only ever sees a `Handle`, a copyable pointer-sized value satisfying `cuda::mr::resource_with<device_accessible>` that forwards to its node. A node's upstream is either a non-owning `device_async_resource_ref` (the base pool/async resource, owned by `Installed`) or an owning `any_mr` copy of whatever was current when the node was made (windows, the OOM injector; `any_resource` built from a ref copies the referent on both RMM versions), kept inside the node so the node never depends on a slot RMM may overwrite. The one `#if` on the RMM version (`CUPLYR_RMM_NEW_API`, boundary 26.06) is the two compat blocks in `cuplyr_mr.hpp`: `make_pool()`, the stream type an upstream takes, and `make_current()` / `make_current_prev()` / `is_current()`. On RMM 26.02 those go through the legacy per-device pointer map, because libcudf 26.02's `cudf::get_current_device_resource_ref()` returns `rmm::mr::get_current_device_resource()` and the `resource_ref` setters never update that map: a resource installed through the ref map alone is invisible to libcudf's default allocations (they bypass the pool, the statistics, tracking windows and the OOM injector). Only the legacy setter updates both maps, so each node gets a `callback_memory_resource` bridge (a stock RMM adaptor that forwards to the node) and the legacy setter's return value is kept to restore on pop. All of that is in `cuplyr_mr.hpp` between the `RMM 26.02 legacy-map bridge: begin` and `: end` comments (inside `#if !CUPLYR_RMM_NEW_API`, so the 26.10 build never sees it, and the one place where the legacy `rmm::mr::device_memory_resource*` is named; `test-parity-94-rapids26-build.R` exempts exactly those blocks from its "no legacy MR interface" grep). So on 26.02 cuplyr installs its resource in both RMM maps; the `resource_ref` model is the contract everywhere else. On 26.10 there is one map and none of this. libcudf API differences (`distinct_count`'s header, `filtered_join`'s constructor, the 26.10 deprecation ports) are in `inst/binding/src/cuplyr_compat.hpp`; `<variant>` is included before `cudf/ast/expressions.hpp` (libcudf 26.10's header omits it). `cuplyr_mr.hpp` includes `<rmm/cuda_stream_view.hpp>` itself, the only place that still names `rmm::cuda_stream_view` (RMM's callback signatures and `upstream_stream()`); everywhere else a stream is `cuda::stream_ref` (what libcudf 26.10 takes) or `cudf::get_default_stream()`.
- Load-time behaviour is tested in `callr` subprocesses that `pkgload::load_all(compile = FALSE)` the worktree.

### `gpu_sync()` (F57)
Exported; waits until all GPU work queued on the device has finished (`cudaDeviceSynchronize()` in `gpu_sync_device()`), returns `invisible(NULL)`. Verbs return when their work is queued, so a timing needs it (`bench/rolling-lib.R::rw_gpu_finish()` calls it). `collect()` and `print()` already wait (they copy to the host).

### Eager chains (F57)
A few eager verbs push several nodes (a window `mutate()` is window -> mutate -> select; `mutate(.keep = / .before = / .after =)` and `transmute()` are mutate -> select). `push_chain(.data, build)` (`R/execute.R`) hands `build()` a lazy view of `.data`, so its `push_op(carry = FALSE, input_schema = <previous push's $schema>)` calls only do schema work, then lowers the resulting chain with ONE `lower_and_execute()` (no optimizer) into one result table, and carries the frame metadata once. A lazy `.data` just runs `build()`. The error wrapper names the chain (`"window+mutate+select"`). A plain `mutate()` that cannot need a select (`.keep = "all"`, no `.before`/`.after`, nothing dropped or staged: `mutate_needs_select()`) is a single `push_op()`. `retry_on_sum_overflow()` wraps the whole chain. Per-call R cost matters at small sizes (about 90% of a 1e3-row eager mutate is R): `set_union()`/`set_diff()`/`set_intersect()` (`R/utils.R`) replace base/dplyr `union`/`setdiff`/`intersect` on plain vectors (base R 4.5+ probes classes with `tryCatch` on every call); `ir_type_memo_set()`/`ir_infer_type_memo()` reuse the type `ir_parse_quo()` just inferred; `.subset2(x, "field")`, not `x$field`, in per-call code (`$.tbl_gpu` walks the caller's environments).

### Per-call R cost: the fast paths (F68b)
At 1e3 rows a verb is almost all R (the kernel is 0.04-0.13 ms of a 0.4-0.5 ms eager call). `tools/r 'source(".../floor.R")'` style timing (median of `gpu_sync()`-fenced batches) is the measure; `eager_verb_floor_1e3` in `tests/testthat/test-perf-regression.R` is the gate id and `test-parity-F68b-floor.R` pins 0.5 ms per verb. Rules for a fast path: it may skip work only when it can prove the general path's answer from cheap facts (a C-level `all.names()`/`all.vars()` pass, a type, a length), it takes the general path for anything else, nothing is cached across calls, and every check still runs at the verb (eager and lazy). Where they live, and what each may skip:
- **Capture**: filter()/filter_out()/mutate()/summarise() capture `rlang::quos(...)`, not `rlang::enquos(...)`, at a seventh of the cost: the same quosures, names and unquoting for a method's own dots (`test-perf-F68b-fastpaths.R` pins it through a generic), and what dplyr's `dplyr_quosures()` does for these verbs. Two differences from `enquos()`: the call recorded on an error raised while a `!!` is evaluated, and a dot named `.ignore_null`, `.homonyms` or `.check_assign` (arguments `enquos()` has and `quos()` doesn't), which `enquos()` binds to that argument and `quos()` captures as a dot, as dplyr does for these verbs. transmute(), arrange(), group_by(), select(), rename() and relocate() keep `enquos(...)`, as dplyr does for them (transmute()'s `check_transmute_args()`; tidyselect's own dots expansion is `enquos()` too), so such a name behaves as in dplyr there.
- **select()**: `resolve_selection(plain = TRUE)` (R/select.R) answers `plain_selection_loc()` for dots that are all unnamed bare symbols (or unnamed length-1 strings with no attributes: an injected `c(a = "x")` is tidyselect's rename) naming columns of a schema with unique names, no column twice, not `.data`/`.env`: `eval_select()`'s result is then the positions named by the columns (a column wins over a variable of the same name). Named dots, calls, numbers, helpers, `-x`, a name that is no column, a duplicated schema name or an empty selection take tidyselect, so every error, warning and the grouped message are its own. relocate()/rename() always take tidyselect.
- **Plain dots** (R/ir.R, #126): `ir_parse_quo()` first asks `ir_parse_simple()` (the biggest single win of #126: 71 -> 21 us for `x * 2 + y`, 42 -> 14 us for `x > 0.5`, with `parse_mutate_dots()` 132 -> 70 us). It builds the IR and type of a tree of columns typed INT32/FLOAT64, finite number literals, `(`, and `+ - * /` and the six comparisons with two unnamed arguments, in one recursive pass, and gives up (NULL, the general path) on anything else: a pronoun, a name that is no column, NA/NaN/Inf, a namespaced head, a BOOL8 operand (a comparison inside arithmetic), a call of literals only (those fold), a root that is a bare column or literal (the memo type must keep the schema's names), a hashed schema, a POSIXct column in the schema (`ir_check_tz_rules()` visits every call then). Those are exactly the cases where `ir_parse_expr()` + `ir_infer_type()` + `ir_has_window()` + the factor/zone checks end in the plain node and the rule-5 type; `test-126-ir-simple.R` compares the two paths over random trees (IR, memo type, errors). A new op for the plain path belongs in `ir_simple_ops` only if its registry `parse` hook returns the plain call for numeric operands and `ir_call_type()` raises nothing for them. The type of the node built last is passed up in the global `.ir_simple_state` (no list per node): safe because no user code runs between a subtree setting it and its parent reading it, so nothing can re-enter `ir_parse_quo()`. The one dispatch on the way is `length(expr)` on a non-call leaf, tested before `attributes(expr)`, so an injected classed leaf (`x + !!as.POSIXlt(...)`) runs its `length()` method before the leaf gives up (NULL, the general path; the R/ir.R comment saying `ir_simple_node()` evaluates nothing overstates this). An op that evaluates a leaf would have to return its type instead.
- **IR** (R/ir.R): `ir_parse_expr()` sends a call head in `ir_pre_registry_fns` to `ir_parse_pre_registry()` (the special cases that precede registry dispatch, moved out unchanged) and every other head straight to the registry; the set must hold every name the helper compares `fn_name` with (a test reads the helper's body). `ir_infer_type()` runs `ir_check_ts_operands()` only when an argument type is a timestamp and `ir_check_type_operands()` only for an op of `ir_native_arg_op_names` or a comparison/`%in%` with a STRING argument: exactly where those return at once. `ir_factor_rule()` is "none" at once with no DICTIONARY32 column and no DICTIONARY32 literal/vector in the tree; `ir_decode_meets_non_utf8()` collects strings only when a `factor_labels` call exists; `filter_ir_not_logical()` skips the inference for a root whose registry type function is `type_bool8` (the verdict is "logical" whether the arguments type or fail); `expr_has_column_ref()` answers from `all.names()`/`all.vars()` when the expression has no `.data`/`.env` pronoun, function literal or formula/quosure (its walk is `expr_has_column_ref_walk()`); `ir_cols()`/`ir_is_const()`/`ir_has_window()`/`ir_bind()` are loops over `.subset2()` fields, not `vapply`/`lapply` closures. IR nodes are built with `class<-`, not `structure()`. `ir_lit_from_r()` types a plain scalar (no attributes) by its storage; `type_arith_op()`/`type_minus()` answer operands that are all BOOL8/INT32/INT64/FLOAT64 through `ir_numeric_arith_type()` (rule 5 of `infer_mutate_output_type()`) and leave every other mix to it (a test compares them over the type grid).
- **Dots screens** (R/across.R): `dots_are_plain()` is one `all.names()` pass for `dots_screen_fns` (the cur_group*/pick/c_across family, `cur_group_id`, `across`/`if_any`/`if_all`). When no dot mentions one, filter/mutate/summarise skip `rewrite_context_dots()`, `dots_need_fallback()` and `substitute_cur_group_id()` (each also gates itself with `dots_mention()`) and take `expand_plain_dots()`, which is `expand_across_dots()`'s result for dots with no across(). `colwise_rewrite_dots()` still runs: a function-object head is not a name. A new rewrite that looks for a name belongs in `dots_screen_fns`.
- **Frame walk** (R/utils.R): every eager step walks the stack once in `gpu_entry_frame()` to find its user-level call (F58's scope rules are unchanged). The kind of an environment that settles it alone (cuplyr's namespace, base's, the global environment, none) is one `gpu_env_kind()` call (inst/binding/src/gpu_scope.cpp), not three `identical()`s; `gpu_frame_kind()` handles the rest, and the search for the running frame that is a closure's maker is `gpu_frame_find()` (a pointer scan of the `sys.frames()` pairlist, where an R loop of `identical(frames[[j]], env)` cost 0.3 us a frame, and `[[` on a pairlist walks it again). `sys.frames()` is read at most once per walk. The function of a frame is still read with `environment(sys.function(p))`, not as the parent of the frame's environment: an `eval()` context is a frame whose function is a builtin, and its environment can be the one of any running closure, so only `sys.function()` tells the two apart (`test-126-frame-walk.R` compares the walk and the kind of every frame with the original loop over varied stacks). `sys.parents()` and `sys.frames()` are quadratic in the depth of the stack (each frame's entry is found from the top: about 1.25e-3 us a squared frame each; the two together cost 3 us at 38 frames, 19 us at 88, 48 us at 138. Under `tools/test-file` a `test_that()` body is at frame 36 and the walk of an eager `filter()`/`mutate()` runs at frame 44-45, of a grouped `summarise()` at 52), which is most of what makes a verb dearer in a deep stack. `current_schema()` puts the cheap tests first and has `has_pending_ops()` and `check_schema_cache_on()` inline (same tests, same order; a lazy pipeline calls it 15 to 20 times).
- **summarise()** (#126): a bare `n()` dot (symbol head, no argument) is part of `summarise_simple_plan()` too (`summarise_dot_is_plain_n()`: the aggregation `parse_aggregations()` makes for it), so `summarise(m = mean(z), n = n())` skips the general steps (`count()` and `tally()` don't take this `n()` shortcut: `build_count_agg_call()` returns `quote(dplyr::n())`, which `summarise_dot_is_plain_n()` rejects on purpose, and `test-126-summarise-n.R` asserts that; a computed key of `count()`/`add_count()`/`distinct()` still takes the plain-dot parse, through `parse_key_ir()` -> `ir_parse_quo()`, and `tally()` has no key, so it gains from the frame walk only); `summarise_simple_cpu()` answers a FLOAT64 column at once (every simple reducer lists it in `ir_native_arg_types`); and when every dot is `fn(<column>)` (`summarise_dots_all_simple()`, quosures only) `summarise_impl()` skips `summarise_missing_column_check()`, `impure_const_call_text()` and `colwise_rewrite_dots()`, which have nothing to find in a dot that reads a column of the table under a symbol head (a dot with `n()` still runs them).
- **summarise()**: `summarise_simple_dot()` recognises `fn(<column>)` (symbol head from `summarise_simple_fns`, one unnamed symbol argument naming a column): for such a dot the na.rm/shape extraction, the temp-column step and `parse_aggregations()` are the identity, so `summarise_core()` builds the aggregation directly (`summarise_simple_aggregations()`), and `summarise_dots_parseable()` decides it from the column's type alone (timestamp, factor, `ir_type_gate()`: `summarise_simple_cpu()`); `summarise_simple_plan()` gives the aggregations and that verdict in one pass for an all-simple call, which `summarise_impl()` uses instead of calling both. `summarise_impl()` builds those aggregations once (`simple_aggs`: they read a column, so they skip `summarise_has_constant_agg()`, and `summarise_core(simple_aggs =)` reuses them); `summarise_is_bare_n()` replaces the `quo_text()` test for `n()`; `retry_on_sum_overflow()` spells its two class names (`rlang::inject()` only for another).
- **push_op() and results**: `propagate_groups()` returns `character()` for no groups; `propagate_schema_meta()` returns after the two NULL-slot assignments when the input has no factor levels or zones and a mutate makes no POSIXct (`node_outputs_posixct()`); `push_op()` gives a table with only names/class attributes (the usual one) its bare data.frame class through `new_tbl_gpu(bare_df =)` instead of a second copy in `carry_frame_meta()`, which answers such a table without `frame_meta()` for every other caller; `set_diff()`/`set_intersect()` return an empty `x` at once; `mutate_needs_select()` and `check_droppable_groups()` return at once for one output name / no dropped column. Fields of AST nodes and tables are read with `.subset2()` on the per-call path (`$` dispatches).
- **Lazy compute** (R/optimizer.R): `settled_chain()` recognises a segment that is a chain of filters and mutates (none empty) on a source, whose filters read only their input's columns and whose requirement leaves nothing to drop: every output column required, or (a barrier's narrower requirement, F99) a requirement that, walked down the chain, keeps every source column, covers every predicate and every mutate output. `push_down_projections()` provably leaves such a chain as it is and `prune_dead_columns()` keeps every expression, so `optimize_segment()` skips the first and replaces the second by `settled_prune()`, which repeats the pass's only change: `exprs[keep]` drops the expression list's parse-time attributes (`dot_order`, `has_window`, ...), names kept. With no mutate or filter directly on a mutate or filter (`settled_chain()` gives 2L) no later pass applies either, and `optimize_with_barriers()` returns `settled_prune()` at once; a barrier node whose input comes back as the same object is not copied. Anything else runs every pass as before. `test-perf-F68b-lazy.R` compares the result with the five passes on random chains and with `optimize_ast()` with the shortcut mocked off on verb-built plans (same plan, `explain()` text and result). Recording a join does not copy a side's pending plan (the side's pointer goes on the join node), so it costs the same at any depth.

### Per-call R cost: the F110 shortcuts
F68b's per-call cost came back up by ~20% at 1e3 rows (filter 0.34 -> 0.41 ms, mutate 0.38 -> 0.45, grouped summarise 0.38 -> 0.45) as F70/F75/F77/F80/F82 each added a screen that ran on every verb. F110 applies the F68b rules to them (tests: `test-F110-shortcuts.R` compares each with the general path; `test-parity-F110-verb-cost.R` times the verbs against dplyr's own, `test-parity-F110-invalidation.R` guards the no-cache rule). No result is cached across calls: a function head is still looked up from the quosure's env on every call (F77), purity is still decided per call (F75).
- **F70's checked-integer flag is on demand.** `make_predicate()`/`make_mutate_expr()` store `checked_int` as a cell (`new_checked_int_cell()`: the IR, the schema, later the answer) and `record_checked_int()` works the flag out the first time it is asked. Only the optimizer asks (`mutate_has_checked_int()`, `pred_checked_int()`, `prune_dead_columns()`); an eager node is lowered and dropped, so an eager verb no longer walks its IR for it (10 us for `x * 2 + y`). Read the flag only through `record_checked_int()` (a test greps `R/` for other reads). The flag is worked out at the first ask, under the session state of that moment (`ir_type_gate()` reads `Sys.getlocale()` through `session_collation_is_c()`), so a lazy plan recorded under C collation and collected under another can flip it from FALSE to TRUE; that only stops a pushdown or keeps a dead double expression, and rows and warnings do not change (accepted). `ir_checked_walk()` is the old walk as a top-level function with the operand types read in line.
- **impure_const_call_text()** (F75) skips a dot when `ir_impure_none()` proves it: a call whose every call node has a column among its arguments, directly or through a call that has one, reads a column at every node, and the walk reports only a call that reads none. Heads that are not symbols, `$`/`[[`/`::`/`:::`, `~` and `function` (a lambda's formals are not columns), embedded quosures and any call argument without a column below it take the walk.
- **The top_n screens** (F75, `top_n_rank_decline()`, `rewrite_top_n_rank_dots()`) start with `top_n_rank_any()`: they act only on a dot whose root head is the symbol `top_n_rank` or a call head (`dplyr:::top_n_rank`).
- **Column tests of a dot.** `quo_reads_column_fast()` is `expr_has_column_ref()`'s second shortcut alone (no pronoun/function/formula, a non-head symbol that is a column); `filter_dot_is_column_free()` (F82) and `mutate_constant_value()` return at once on it. `ir_parse_quo()` reads a quosure's fields directly and runs `ir_decode_meets_non_utf8()` only with a DICTIONARY32 column (`factor_labels` is built only for one, `ir_parse_factor_conversion()`); `ir_parse_expr()` answers a constant that is not a call before the quosure test.
- **Shared per-call helpers.** `quo_is_null_fast()` for `.by`/`.before`/`.after` (rlang's costs a `::` lookup each, five times a filter); `colwise_dot_has_fn_head()` / `colwise_call_has_fn_head()` (no rlang call per node); `dots_mention()` and `expand_plain_dots()` read quosure fields and set the attributes in one call; `ir_cols()` and `ir_cost()` without `unique()`/`vapply()` closures; `shadow_screen_text()` does not `unique()` the heads (a repeated name is skipped by its `ok` list); `lower_summarise()`, `summarise_core()` (one loop for the three INT32 flags), `summarise_simple_*()` and `ir_type_gate()` use `match()`/`.subset2()`; `mutate.tbl_gpu()` and `inform_colwise_grouped()` look up dplyr's functions only for a caller from dplyr's namespace.
- **Not won back.** The per-call lookup of each call head (`get0()` in `shadow_screen_text()`, ~1.5 us per distinct head) is the F77 check itself. The frame walk (`gpu_entry_frame()`) is one `sys.function()` + `environment()` + `gpu_env_kind()` per frame it looks through (5 to 8 a verb, about 2 us each) plus the quadratic `sys.parents()`/`sys.frames()` above: 10 to 25 us a verb under testthat, F58's, not a regression. (#126 measured: the ratio of a verb to dplyr's does move with the stack depth of the harness, a little: between 0 and 120 frames added to a `tools/r` + `test_that()` body (frame 18) `filter()` goes 1.096 -> 1.161 and `mutate()` 1.110 -> 1.168 (+0.025 and +0.016 at 40 added); `tools/test-file` puts the body 18 frames deeper (frame 36), worth about +0.01. Compare a change by absolute microseconds against the same run's dplyr reference.)

### Grouping Behavior
- `group_by()` only sets metadata (`$groups`), no GPU work
- Groups are applied during `summarise()`
- `arrange(.by_group=TRUE)` prepends group columns to sort keys
- Preserve `$groups` when returning new tbl_gpu unless ungrouping
- On a rowwise table `$groups` holds the rowwise vars, not groups: see "Rowwise tables"

### summarise() edge contracts (F07)
- **Fixed group keys (`$fixed_keys`)**: `slice(.preserve = TRUE)` on a `group_by()`-grouped table stores the input's group-keys tibble (empty groups included) in `$fixed_keys` (`new_tbl_gpu(fixed_keys=)`, a `tbl_gpu_fields` member). Read only through `fixed_keys_of()` (R/group-by.R), which returns `NULL` unless its names equal `$groups`. It is honoured by `compute_group_data()` (group_data/keys/rows/indices/size/n_groups), `collect()` and `gpu_fallback()`'s regroup (`with_fixed_groups()`), and `summarise()` (F74) adds one row per fixed key natively (`summarise_with_empty_groups()`). `push_op()` carries it via `carry_fixed_keys()` only for select/rename/mutate/window nodes that leave the group columns untouched; `compute()` and `dplyr_reconstruct()` copy it; every other constructor omits it, which drops it. Default to dropping when adding a constructor. `filter()`/`filter_out()` (one engine, `filter_impl()` in R/filter.R) set it through the shared `row_slice_*` helpers, only when a group can have been lost (the next bullet has the rule and the callers), and drop it on every other exit. A LAZY `.drop = FALSE` result with non-factor keys captures its keys at the verb (the plan's group count is unknown); a later `summarise()`/`count()` then pays nothing extra when no group was lost (equal observed and key counts return the observed result as is, with no key download) and one observed-key download and match when one was. `filter_out()` pushes one `ast_filter` with the predicate `is.na(P) | !P` for the ANDed dots, and sends opaque/vector/matrix dots, named dots and zero-column tables to `dplyr::filter_out()` on the CPU.
- **Zero-column tables**: cudf cannot hold rows without columns, so a zero-column `tbl_gpu` carries its row count in `$nrow` (`new_tbl_gpu(nrow=)`, stored only when the schema has no columns). Every constructor that copies a `tbl_gpu` must pass `nrow = x[["nrow"]]` (`push_op()`, `compute()`, `group_by()`, `ungroup()`). `dim()` gives `NA` and `collect()` errors when a zero-column table has no recorded count, so a dropped count can't become a silent 0. `nrow` is one of `tbl_gpu_fields` (R/generics.R), so internal `x[["nrow"]]` reads the field, never a user column of that name. Supported on such a table: `tbl_gpu()`, `dim()`/`base_dim()` (`zero_column_dim()`, never runs a plan), `collect()`/`collect_frame()` (so fallbacks, `pull()`, sets see the count), `compute()`/`collapse()`, `group_by()`/`ungroup()`, `summarise()` (zero dots: 1 x 0, built fresh without reading `$ptr` after computing any pending ops; with dots: CPU fallback, so `n()` is right), ungrouped `slice()`/`slice_head()`/`slice_tail()` (`slice_zero_column()`), `bind_rows()`/`bind_cols()` of zero-column tables only, `dplyr_row_slice()`, `$<-`/`[[<-` (`gpu_assign_column()` sizes by `dim()`, uploads the new columns at that count, errors on an unknown count). F14 adds the producers: `zero_column_result()` (R/execute.R, the one builder: ungrouped, same exec_mode, rowwise with no vars for a rowwise input, pending lazy ops computed first for the count) is used by `select()` (also on a zero-column input), `transmute()` with no output columns, `mutate()`/`transmute()` that keep no column (`mutate_keep_select_node()` returns `"zero_columns"`; every column set to `NULL`, `.keep = "none"/"used"` leaving nothing, with or without `.by`; rows never change, so the input's count), `[` with an empty column subscript (rows applied first), `distinct()` of a zero-column table or with only NULL dots (`min(n, 1)` rows); `relocate()` of a zero-column table is the identity. #19 adds: `filter()`/`filter_out()` of a zero-column table with a known count run dplyr on the CPU (`filter_cpu_fallback()`, only the count survives; wrong-size masks give dplyr's error), except `filter()` with no dots, which is the identity (no fallback); `filter_eval_mask()` never sees such a table; **joins** with a zero-column side (`cross_join()`, `by = character()` mutating/semi/anti joins) go through `push_join_zero_column()`: two zero-column sides are answered from their counts (cross and inner: n x m; left and full keep x's n when y is empty, right and full keep y's m when x is empty, as `lower_cross_by_join()` does; semi/anti by whether y has rows) when no cardinality argument could change the result, with no GPU join; otherwise a zero-column side becomes a one-column all-null INT32 stand-in of its row count made on the device (`gpu_make_null_column()`; a name per side absent from both tables, so it is never suffixed; rowwise when the side is), the ordinary join runs (groups, order, lazy, semi/anti slicing unchanged), and the stand-in columns are then selected away; when none is left the result is `zero_column_result()` of the joined table. Ordinary joins never reach it (it is the first branch of `push_join()` only when a side has no columns). **Set operations** of two zero-column tables (`zero_set_op_has_rows()` in R/sets.R) answer from the counts after the compatibility check (intersect 1 row iff both have rows, setdiff iff only x, symdiff iff exactly one, setequal compares "has rows"), never via a semi/anti join (that would emit dplyr's `by = character()` deprecation warning). **vctrs**: `vec_proxy.tbl_gpu()` of a zero-column table sizes the handle frame by `$nrow` and registers no source; `vec_restore.tbl_gpu()` with an empty schema builds the n x 0 table (rowwise if `to` is) from the handle count without a GPU call (this is what lets `reframe()` recycle a zero-column data frame result); the `vec_rbind`/`vec_cbind` refusal is unchanged. Everything else errors through `check_zero_column_input()` (called by `push_op()`, the binds) when the table has rows or an unknown count; an unknown count errors in `vec_proxy()` and the joins too. The conformance harness masks `df_n_col()` (dplyr's `length(unclass(x))` would count a tbl_gpu's R fields).
- **Zero dots**: ungrouped -> 1 x 0; grouped -> zero-aggregation summarise node (sorted by its keys like any grouped summarise); `.by` -> `distinct()`.
- **Group order and empty groups (F33)**: `gpu_summarise(group_order = "keys")` sorts the assembled `[keys, aggs]` result by the keys (`cudf::sorted_order`, ascending, nulls after, then gather) *before* `summarise_output_index()` permutes it; `ast_summarise(group_order = "keys")`. `"first"` (#50, only `summarise_by_desugar()`, i.e. `.by =`) gives dplyr's first-appearance order inside the node, at every size and for every key shape (no threshold): the position of each group's first row is an INT32 `cudf::sequence` plus a `MIN` request in the one `gb.aggregate()` call (not an aggregation of the call, so no identity/NaN-propagation loop sees it), the F33 key sort is skipped, the sequence is freed as soon as the aggregate returns, and the k-row result is sorted by the MIN column (`sorted_order`), which is dropped before the `gather` of keys + aggs (so a k = n result never holds it twice). That is dplyr's own order (`vctrs::vec_group_loc()`: smallest row of each group). Peak: the group_by form's plus the sequence and the MIN intermediate: up to +12 B/row over the group_by form (0 with nearly unique string keys, where the group_by form's F33 string sort is the peak; about +4 on the issue's pipelines; about +8 on a one-aggregation summary with many groups; up to +12 with all-unique keys and logical key columns: n-row position, n-row sparse MIN intermediate, k-row dense MIN result); never above the .by peak before #50 on the measured shapes; protected: <= 1.2x group_by on the issue's pipelines, <= group_by + 12 B/row on narrow summaries. Time: the MIN is one more aggregation column in the same libcudf groupby, so a summary with one cheap aggregation pays relatively most: with `n()` alone `.by` sends COUNT_ALL plus the INT32 MIN where the group_by form sends COUNT_ALL alone. Measured .by/group_by (eager; lazy is the same), INT32 key, `n()` alone: 1.2-1.4 up to ~3e5 groups of 1e7 rows, rising to ~1.9-2.0 at 6e5-9e5 groups, then falling with more groups (1.8 at 1.25e6, 1.4 at 4.3e6); at 1e8 rows 2.4 at 1e6 groups (2.15 at 6.25e5, 1.95 at 2e6, 1.5 at 2.45e7). At 6.25e5 groups of 1e7 rows a Date key gives 1.9 and a double key 1.8, and `sum(x)` or `max(x)` alone 1.7. On the issue's pipelines (two to four aggregations) it is 1.0-1.5; two INT32 keys at 2.45e6 pairs and a double key at n/4 groups are about 1.1. It is still less GPU work than the pre-#50 desugar, which sent the same two requests plus a row-number window, an arrange and three verb calls (follows from the code). The groupby and its requests live in a block so their scratch is freed before the F33 key sort / the first-appearance reorder, which lowers the group_by form's peak with many groups. The `[keys, aggs]` layout is unchanged. `.by =` is one grouped summarise node: no row-id column, no arrange/select. An ungrouped, unordered bare `row_number()` in `gpu_window()` is a `cudf::sequence(n, 1, 1)` (no zero-key column, sort or groupby; mixed frames keep the machinery for the other specs). On a grouping with fixed keys (F74: `fixed_keys_of()`, also `.preserve = TRUE` with `.drop = TRUE`) or a `group_by(.drop = FALSE)` grouping with a factor key (`summarise_wants_empty_groups()`, metadata-only check), `summarise_with_empty_groups()` (R/summarise.R) adds the empty groups: the full key set is `fixed_keys_of()` as is (no `.rows`); for factor keys `group_keys_expanded()` (R/slice.R: the keys-only `gpu_group_keys()` groupby plus `expand_dropped_groups()`, which also gives the observed group count, no `.rows` either; F74 round 3, 5e6 rows / 1e5 levels: 0.12 s -> 0.03 s). The route is decided before any GPU summarise when it can be: `summarise_empty_value_on_cpu()` reads the dots and the schema (a STRING `min()`/`max()` argument, bare or an expression the IR types), and then only a key count that differs from `distinct_group_count(base)` (a hash-set count; or the observed count from `group_keys_expanded()`) sends the call to the CPU, run on the already computed table so a lazy plan does not run twice and the GPU raises no warning of its own. An argument whose type the schema can't give (NA) is settled by the parsed aggregations (`summarise_core(agg_info=)`) after the observed summarise. The observed groups are summarised once; when their count equals the key count the observed result is the answer. More observed groups than keys, or an observed key with no match among the full keys (a broken key-subset invariant), takes the CPU route too. Otherwise: an identity row from the same aggregations on a 0-row ungrouped slice, the observed keys downloaded and `vctrs::vec_match()`ed to the full keys, one `gpu_gather_rows(list(observed_aggs, identity_row), idx)` plus the uploaded full keys. Aggregates never round-trip through R (an upload turns NaN into NA). Factor levels/tz of aggregate columns come from the observed result. The result's `group_drop` is dplyr's `group_by_drop_default(.data)` while a group is retained. A STRING `min()`/`max()` of an empty group (NA with dplyr's "no non-missing arguments, returning NA" warning, which the identity row doesn't give) takes the whole-call CPU route when a group is empty, as does an aggregate named like a key. Timestamp aggregates stay native: `median()`/`first()`/`last()`/`nth()`/`mean()` of an empty group are the identity row's typed null (dplyr's typed NA; `mean()` is a NaN Date, which is NA after any upload; `n_distinct()` is 0L), and `min()`/`max()` of an empty Date/POSIXct is NA where dplyr has Inf/-Inf (a GPU timestamp holds neither; documented divergence, the same as before F74 on the factor path). `reframe()` and `rows_*()` on a fixed-keys table still go to the CPU. Zero dots (`summarise_group_keys()`) uploads the fixed keys (else `compute_group_data()`'s keys) directly. Lazy input is computed first on the GPU (a materialization point, no fallback notice). An aggregate named like a key goes to the CPU fallback. count()/tally() get their zero-count rows from this path. `carry_fixed_keys()` also keeps `$fixed_keys` through arrange/distinct nodes when the input's `group_drop` is FALSE (dplyr's `dplyr_row_slice()`); with `.drop = TRUE` they are dropped. Semi/anti joins carry them through `row_slice_keys()` (see the F71 bullet).
- **Who sets `$fixed_keys` (F71)**: every verb that ends in dplyr's `dplyr_row_slice()` on a `group_by()`-grouped (not rowwise, not `.by`) table, through ONE rule in R/slice.R: `row_slice_prepare(x, preserve, eligible)` before the slice (eligible = `preserve` or `.drop = FALSE`; a lazy eligible `x` is computed first, so its plan runs once and the result stays lazy) and `row_slice_finish(result, prep)` on the result. Callers: `filter()`/`filter_out()` (`filter_impl()`), `slice()` and `slice_head/tail/min/max()` (native and fallback exits alike), `semi_join()`/`anti_join()` (`push_join()`), `dplyr_row_slice()` (its `preserve =`). `slice_sample()` (`slice_sample_gather()`) and `rows_delete()` (`rows_delete_keys()`) apply the same "only when a group was lost" idea on their own. **Keys are set only when a group can have been lost** (`row_slice_keys()`), because they are a cost: a later `summarise()`/`count()`/`tally()` pays an observed-key download/match and one gather (F74; native), and `reframe()`/`rows_*()` on such a table take the whole-table CPU route. The order: keys `x` already has are carried; `.drop = FALSE` with only factor keys and no NA (`gpu_null_counts()`) gets none (`expand_dropped_groups()` rebuilds every level combination for any row subset); an eager result gets none when its observed group count (`distinct_group_count()`, `gpu_distinct_key_count()`: one hash-set count, equal to `gpu_group_count()`) equals x's (a row subset with as many groups has the same key set), else x's keys are captured; a lazy result cannot say, so x's keys are captured at the verb. The capture is `slice_group_keys()`, keys only (`gpu_group_keys()`: k rows, no row-index upload or n-row permutation, then the expansion of unused factor levels unless `.drop` is TRUE, as `compute_group_data()` does), equal to the keys of `compute_group_data()`. A lazy table with fixed keys prints its group count (`[n]`, `lazy_grouping_sum()`) and `count_groups()` answers `nrow(keys)` without running the plan. Verbs that regroup (mutating joins, set ops) must not carry them: `intersect/setdiff/symdiff` run their internal semi/anti join on ungrouped rows and put x's groups and `.drop` back (`regroup_set_op()`), like `union()`. `.drop = TRUE` and ungrouped calls never touch this path (`preserve = TRUE` with `.drop = TRUE` still can: the rule above needs the count, not the factor shortcut).
- **Key redefinition**: an aggregate named like a grouping column replaces the key in place. `summarise_output_index()` (R/ast.R) is the single permutation of `gpu_summarise()`'s `[keys, aggs]` used by both `node_schema.ast_summarise()` and `lower_summarise()`. Dots that repeat a name, or whose reducer reads an earlier dot's name (as a symbol, `.data$x` or `.data[["x"]]`), go to the CPU fallback (`summarise_dots_are_sequential()`). An earlier result read outside the reducers (`s = sum(x), m = s / n()`) is arithmetic around reducers and stays on the GPU (#22, `summarise_post_split()`, see "Summarise Aggregation Sub-Expressions").
- **min()/max() identity**: `gpu_summarise()` takes a per-aggregation `identity` flag (set by `make_aggregation()` for min/max over INT32/FLOAT64 unless internal) and returns an `identity_used` attribute; `lower_summarise()` warns with base R's text. An INT32 result column becomes FLOAT64 iff some group is empty (or the input has 0 rows), so the type is data-dependent: such a summarise runs immediately even in lazy mode (`summarise_run_now()`, which notifies via `cuplyr_fallback_notify()` when it has to materialize pending ops) and the schema is corrected from `gpu_col_types()`.

### select()/relocate()/rename() resolution (F14)
- tidyselect in `select()`/`relocate()`/`rename()`/`rename_with()` goes through ONE resolver, `resolve_selection()` (R/select.R). A static walk, `selection_is_type_only()`, decides where it runs. Names, positions, ranges, `c()`/`-`/`!`/`&`/`|` and the name/pattern helpers (`starts_with()`, `all_of()`, `everything()`, `last_col()`, `group_cols()`, ...) carry no predicate. A `where()` (or a bare/spliced predicate function) passes only if `where_predicate_is_type_only()` proves it a base class test: `is.numeric/is.double/is.integer/is.character/is.logical/is.factor/is.ordered` or `inherits(x, "<constant>")` applied to the predicate's own argument, bare, `base::`, or inside a lambda/`function(x)`/closure value combining them with `!`, `&&`, `||`, `&`, `|`, `(`, a one-expression `{` (call heads are looked up in the lambda's or closure's environment). Such selections run on `tidyselect_proxy(schema, groups)`: a one-row frame with, per column, a value of the class `collect()` gives it (`tidyselect_proxy_value()`; a factor carries the column's `schema$factor_levels` and `ordered`), built with `vctrs::new_data_frame()` so duplicated names are allowed, and grouped like the table so `group_cols()` works. Everything else (a predicate that reads values, a type test the walk can't see through such as `lubridate::is.Date`, any other call) is a notified CPU fallback: the table is computed once, collected, grouped, and the selection resolved on the real data; the computed table then becomes the input of the verb, so the plan does not run twice. On a table with duplicated names that fallback is an error.
- Grouped `select()` follows dplyr's `ensure_group_vars()`: unselected grouping columns are prepended with "Adding missing grouping variables: ..." unless a rename already uses the name. Groups follow their column by position (`set_groups_by_position()`, also used by `relocate()`), overriding `propagate_groups()`'s by-name result. Internal code must not call `select()` on grouped data expecting a plain projection (use `ast_select`).
- Name builders (F40): `selection_is_type_only()` also accepts calls to the base functions in `name_builder_fns` (`names`, `sort`, `paste0`, `setdiff`, `[`, `c`, `:`, ...) and `.data$x`/`.data[["x"]]`, only when each is the base function (looked up in the env, compared by identity) and every argument is itself safe (`name_builder_is_safe()`); then the selection resolves on the proxy with no data. `resolve_by()` (`.by`/`by`) uses the same rule (proxy, else the real data with a notice). `across()`/`if_any()`/`if_all()` `.cols` that is not type-only makes `resolve_across_cols()` return `NULL`, which hands the whole call to dplyr (`across_fallback_result()`); type-only ones resolve on `tidyselect_proxy()` of the non-group columns.
- `ast_select(positions=)` (F40): like `ast_rename(positions=)`, set only when the input has duplicated names (`push_select_rename()`, shared by select/relocate; the rename on top is positional too); such a node is an optimizer barrier. `collect()` builds the tibble with `.name_repair = "minimal"` so a relocate result may keep duplicated names.
- `ast_rename(positions=)`: set only when the input has duplicated names (`rename_positions()`); the optimizer then passes no requirement through the node, and a source with duplicated names is never pruned.
- Duplicated names fail closed (F40): `push_op()` refuses any node on an input with duplicated names unless `node_is_position_safe()` allows it (`select`/`rename` with `positions`, `distinct` with `key_positions`, a `slice` with no `order_col`, `barrier`), raising dplyr's "Can't transform a data frame with duplicate names."; `push_join()` and every join verb raise "Input columns in `x`/`y` must be unique." (`check_unique_join_inputs()`). Verbs dplyr refuses also check at their entry (`check_unique_input_names()`: filter, mutate, transmute, summarise, arrange with dots, the slice verbs) so the message comes first. Position-correct paths: select/relocate/rename, `distinct()`/`unique()` (`distinct_key_positions()`; a bare duplicated name keys on its first column, as dplyr), `[`/`$`/`[[` (`ast_select_at()`), `head()`/`tail()` (a row-only slice node, though `slice_head()` refuses), set ops (whole-call fallback) and `bind_rows()` (vctrs' "unique" repair as a positional rename). `group_by()` and `pull()` raise dplyr's own errors. A new verb that builds a by-name node gets the error, not the first column.
- `count()`/`add_count()`/`distinct()` drop NULL dots; a dot the IR can't parse sends the whole call to `gpu_fallback()` with the original dots. `dimnames.tbl_gpu()` (so `colnames()`) and `unique.tbl_gpu()` (= `distinct()`) exist.

### Rowwise tables (F49)

`rowwise(<tbl_gpu>)` is native and metadata-only (`R/rowwise.R`): it marks the
table, no GPU work, no download, a lazy table keeps its pending ops.

**Representation.** `$groups` holds the rowwise vars (possibly `character()`),
and the object carries `$rowwise = TRUE` -- a field that exists ONLY on rowwise
tables (`new_tbl_gpu(rowwise = TRUE)`; the conformance harness recognises an
uploaded fixture by its fields, so no other table may gain a field).
`is_rowwise_gpu(x)` tests it. `push_op()`/`push_join()` carry it (except through
summarise/reframe/distinct nodes), `compute()`/`as_lazy()`/`vec_restore()` keep
it, `ungrouped()` drops it and `with_surviving_groups()`/`set_groups_by_position()`
put it back. A rowwise table is never a bare data.frame. `tbl_gpu(<rowwise_df>)`
uploads one silently; `collect()` returns `dplyr::rowwise(out, all_of(vars))`
(identical to dplyr's); `as_tibble()`/`ungroup()` drop it; `group_by()` replaces
it (`.add = TRUE` appends to the vars); the `group_data()` family has one group
per row (`rowwise_group_data()`). `tbl_sum()`/`print()` show `Rowwise: <vars>`.
The conformance harness's `cf_collect()` (`tools/conformance-lib.R`) reads the
marker; that is its one rowwise-specific line.

**THE rule.** `$groups` is full of vars that are not groups, so any code that
reads it as groups would compute per rowwise-var group, silently wrong. A
`tbl_gpu` method therefore is EITHER rowwise-aware (table below) OR its first
statement routes the WHOLE call to dplyr on a CPU `rowwise_df`
(`rowwise_cpu(.data, "<verb>")`: rebuilds the call from the method's call,
evaluates it in the caller's environment, goes through `gpu_fallback()`).
`gpu_fallback()` itself builds `dplyr::rowwise(tbl, all_of(vars))` for a rowwise
input and re-uploads a `rowwise_df` result as a rowwise `tbl_gpu`. Adding a verb
that reads `$groups`? Add it to this table and guard it.

| verb | on a rowwise `tbl_gpu` |
|---|---|
| `rowwise`, `group_by`, `ungroup`, `group_vars`/`groups`/`tbl_vars`, the `group_data`/`group_keys`/`group_indices`/`group_size`/`group_rows`/`n_groups` family, `collect`/`compute`/`collapse`/`as_lazy`/`as_eager`, `as_tibble`, `print`/`tbl_sum`, `pull`, `glimpse`, `dim`/`names`, `group_trim` (returns the table: a rowwise table has no groups) | native |
| `arrange`, `rename`, `rename_with`, `select`, `relocate`, `head`/`tail`/`[`, `$<-`/`[[<-`/`[<-` (whole columns only, via `gpu_assign_column()`; a row subscript errors), `dplyr_row_slice`/`dplyr_col_modify`, the joins (`left/inner/full/right/semi/anti/cross_join`: `push_join()` keeps x's vars) | native, rowwise-ness kept (`select`/`relocate`/`[`/`head`/`tail`/`mutate`/`transmute` list the vars in column order like dplyr: `rowwise_column_order()`) |
| `mutate`, `transmute`, `filter`, `filter_out`, `summarise` | native for elementwise expressions and the rewritten row aggregates (below); the WHOLE call goes to dplyr for anything else |
| `slice*`, `sample_*`, `distinct`/`unique`, `count`/`tally`/`add_count`, `reframe`, `group_split`, the set operations, `rows_*`, `bind_rows`/`bind_cols`/`rbind`/`cbind` with a rowwise FIRST input, `group_map`/`group_modify`/`group_nest`/`nest_by`/`nest_join`/`do` | whole call on the CPU |

**Native mutate/transmute/filter/summarise.** Inside `rowwise()` every column
is one value per row, so an elementwise expression is the vectorised result: the
ordinary native path runs with `verb_groups = character()` (the vars are only
columns to keep: `mutate_run(rowwise = TRUE)`, `transmute_run(rowwise = TRUE)`,
`filter_run`). The attempt is all-or-nothing (`rowwise_attempt()`): `.by`,
unnamed rewritten dots, a window call (it would see one row), a vector literal, a
column-free call that is not pure (`runif(1)`), a CPU-fallback request inside the
native code (`gpu_fallback()` bails while an attempt runs), or ANY error, abandons
the attempt and reruns the whole call in dplyr with the user's original dots, so
dplyr gives its own result or its own error. `summarise()` is `transmute()` plus
dplyr's `.groups` rules (NULL/"keep" group by the vars, message only when
`summarise_should_inform()`; "drop"; "rowwise"; "drop_last" is dplyr's error).
`summarise(.groups = "rowwise")` on a plain table returns a rowwise `tbl_gpu`.
`cur_group_id()` is a row-number column (`rowwise_with_row_ids()`).

**Tier B: horizontal aggregates.** `rowwise_rewrite_dots()` rewrites, in the
user's expression, `sum`/`mean`/`min`/`max`/`prod` of `c_across(<tidyselect>)`
(resolved against the running schema minus the rowwise vars), of `c(<columns>)`,
of several column arguments or of one column, `n()` (1L) and
`length(c_across(..))`/`length(c(..))` (k, an IR literal whose `$reads` lists the
operand columns so `ir_cols()` and `.keep = "used"/"unused"` count them) into
`.cuplyr_rw(<IR node>, <cols>)` calls (`ir_parse_expr()` returns the node). The node is `rw_agg_i32`/`rw_agg_f64`
(`inst/binding/src/expr_eval.hpp`, a handler that folds the operand columns with `na.rm`
semantics: NA propagation, `sum`/`prod` neutral elements, `mean` over the non-NA
count with a real NaN for none, NULL_MIN/NULL_MAX for `min`/`max`; FLOAT64
operands: under `na.rm = TRUE` a NaN is missing too (`nan_null_mask()`), under
`na.rm = FALSE` `min`/`max` give NaN for a NaN operand unless an NA is present,
in either operand order). Only
logical/integer/double operands; `mean(a, b)` (trim) is not rewritten. Result
types are dplyr's: `mean`/`prod` and anything with a double operand give a
double; `sum`/`min`/`max` of logical/integer give an integer. Two are
data-dependent, and the handler flags them on the result pointer (`rw_flags`,
read by `check_rowwise_flags()` in `warn_int_overflow()`): an integer `sum()`
that leaves the integer range is a double (eager: probed on the input table
first and built as `rw_agg_f64`; lazy: the verb runs on the computed table as an
eager one, `rowwise_exact_sums()`, F80), and an integer `min()`/`max(na.rm =
TRUE)` of an all-NA row is `+-Inf` (a double, with dplyr's warning; eager probes
and retypes, lazy has no native form: whole call on the CPU). A double
`min()`/`max(na.rm = TRUE)` of an all-NA row warns "no non-missing arguments to
min; returning Inf" at lowering.

### Regular expressions (#265, #266)
`grepl()`/`sub()`/`gsub()` with `fixed = FALSE` read their pattern as R's default engine (TRE, POSIX extended syntax) does; cuDF's engine is leftmost-first with its own classes. `regex_gpu_plan(pattern, fn, replacement)` (`R/regex.R`) is the one decision: from the pattern text alone it returns `ok = TRUE` with the cuDF pattern (and the replacement with its escapes resolved) or `ok = FALSE` with a one-sentence reason, which `ir_parse_grepl()`/`ir_parse_sub_gsub()` record with `fallback_cause()` before returning NULL. A whitelist tokenizer (`regex_parse()`) emits the cuDF pattern: `$` -> `\Z` (cuDF's `$` also matches before a final newline), `\d` -> `[0-9]` (cuDF's matches 455 more code points), `\s` -> R's exact 21-code-point set (cuDF adds U+00A0 and others), `[:digit:] [:xdigit:] [:space:] [:blank:] [:cntrl:]` -> explicit sets; a backslash inside brackets is a literal (escaped for cuDF), escaped punctuation (`\&`, `\,`, `\#`, `\%`, `\'`, `\"`, `\!`, `\;`, `\:`, `\=`, `\@`, `\~`) is the character. A pattern with `.` outside brackets is compiled with `regex_flags::DOTALL` (R's `.` matches a newline; DOTALL changes nothing else in libcudf); every other pattern with `DEFAULT`, because libcudf answers a literal, `^literal` and `literal\Z` with `contains()`/`starts_with()`/`ends_with()` (`replace()` for a literal in `sub()`/`gsub()`) only under DEFAULT flags (`reprog::check_for_literal_fast_path()`), and the regex engine it falls to instead needs working memory per row. The plan's `dotall` is the node's last argument; `r_regex_flags()` in `expr_eval.hpp` maps it, and `gpu_regex_fast_path(pattern, dotall)` compiles on the host with those flags and reports libcudf's fast-path kind (a test hook; no kernel). Anything off the whitelist (other POSIX classes, `\<`, `\>`, back-references in the pattern, `\A \Z \y \v`, `(?`, collating elements) is not ok, and so is a pattern R rejects (the CPU run raises R's error at the verb). Rules for every function: a quantified group whose body can match empty is not ok (cuDF errors or overflows its stack at compile), and neither is an estimated program over `regex_max_cost` (2000) instructions: the estimate weights each emitted construct by what cuDF compiles it to (`\W` 3, `\b` 5, a capture group +2, a split per alternative and per optional repeat, a counted repetition unrolled), because the program size, not the pattern's atom count, is what makes libcudf read out of bounds. The cap rests on two measurements only: `(a{64}){64}` (4,096 instructions) ran, programs of 8,000 and more (`(a{255}){255}`, `((a{20}){20}){20}`) raised `cudaErrorIllegalAddress`. Separately, libcudf launches its regex kernel with no shared memory when the device program is exactly 2,048 bytes (about 120 instructions) while the kernel then uses shared memory (`compute_shared_memory_size()` tests `<` where `regex.inl` tests `<=`): a libcudf bug, on main too, to be reported upstream and not handled here; it is why no test sends a program of that size to the GPU. Also not ok: groups nested more than `regex_max_depth` (50) deep, and a pattern whose empty paths from one OR instruction exceed `regex_max_paths` (1000): libcudf's compile (`reprog::check_for_errors()`) walks every path from each OR through other ORs and group markers with no memo, so `(a?|b?)` repeated 40 times takes about 2^40 steps at the verb. `regex_parse()` counts per piece the paths through it that read nothing (`ep`), the paths that stop at a character inside it (`es`), and for its ORs the most paths that stop inside or leave it (`oa`, `ob`); a sequence multiplies, an alternation adds, an optional copy adds the skip path, and anchors count as passable (libcudf stops at them), so the count only overstates. An interval with an empty lower bound (`{,m}`) is not ok: TRE reads `{,1}` as exactly one and `{,m}` as `{0,m+1}`, so declining is safer than emulating. A counted repetition (`{n}`, `{n,}`, `{n,m}`) of a negated class built from a POSIX class (`\S`, `\D`, `\W`, `[^[:space:]]`, directly or through a group) is not ok: when any element of the vector is non-ASCII, TRE (wide-character mode) matches such a class as any character, so R's answer for a row depends on the other rows. When the pattern is declined, R's own verdict on it is asked first (cheap, skipped when the estimate, or on a parse decline the largest piece parsed before it, is over `regex_check_limit`), so a pattern R rejects (`a{1001}`; R's bound limit is 255) says so rather than "too large". A latin1-marked pattern is converted to UTF-8. When `l10n_info()[["UTF-8"]]` is false, no regular expression is ok (`fixed = TRUE` still is): R's classes, `\w`, `\b` and `.` follow that locale, the GPU reads UTF-8. sub()/gsub() additionally decline `|`, any group, lazy quantifiers, a pattern that can match the empty string, and for gsub() `\b`/`\B`, because TRE's leftmost-longest match then differs from cuDF's (grepl() only asks whether a match exists, which agrees). A back-reference in the replacement is not ok; any other `\c` resolves to `c`. The IR node carries both the user's text (printed by `explain()`) and the text that runs (its last argument(s)). `\w`, `\W`, `\b` and `\B` keep cuDF's Unicode word set, which differs from R's on about 99,000 code points (most above U+FFFF: CJK Extension B, mathematical letters; also superscript digits, combining marks); ASCII and common accented letters agree. `\B` in `gsub()` goes to the CPU with `\b`. `ignore.case=`, `perl=` and `useBytes=` still send the call to the CPU.

### CPU-fallback reasons (F88)
A `cuplyr_cpu_fallback` notice's `reason`/`expr` come from the decision that sent the dot to the CPU, never from a second look at the dots afterwards (rounds 1-2 of F88 tried a name walk and a global memo; both disagreed with the parser). The machinery is in `R/fallback.R`:
- A verb method opens a collector for the call (`prev <- fallback_reasons_open(); on.exit(fallback_reasons_close(prev), add = TRUE)`): mutate, transmute, filter/filter_out (`filter_impl()`), summarise, reframe, count/add_count, distinct, slice_min/max. It holds strings and integers only; nothing survives the call (no quosure, no environment).
- The parser records a cause where it gives up (`fallback_cause()`): a call head with no registry handler (`ir_parse_expr()`'s last NULL, "`qnorm()` has no GPU implementation."), a wrong arity or named-argument binding, a type signal caught in `ir_parse_quo()` (`fallback_type_text()`). `ir_parse_quo()` clears the cause at entry and on success, so a recovered sub-attempt or a folded column-free call leaves nothing.
- The judge of the dots claims the failing dot (`fallback_dot_failed(i, reason)`, the reason defaulting to the pending cause): `parse_mutate_dots()` (mapped through `provenance`), filter_run()'s decision loop, `summarise_dots_parseable()`/`summarise_simple_plan()` (summarise_impl() remaps through `provenance` with `fallback_failed_remap()`), `reframe_native_plan()`/`reframe_wide_dots_ok()`, `dots_need_fallback()`/`expand_across_dots()`, `rowwise_rewrite_dots_()`, `resolve_grouping_dots()`, distinct's and `resolve_slice_order()`'s parses. The last claim wins: a judge claims for the dot it stops at.
- The fallback reads it with `fallback_failed_reason(user_dots, default)`; with no claim it is the verb's own `default` and `expr = NA`. Read it only right after the judge said a dot fails.
- Rowwise: `rowwise_attempt()`/`rowwise_rewrite_dots()` reset the claim and note how the attempt ended (`col$attempt`); `rowwise_rerun(cpu, dots)` reports the claim against the user's dot, the bail message, or "the native rowwise attempt failed: <error>" for an error (a native bug stays visible). `gpu_fallback()` prefixes "rowwise table: ".
- arrange() never parses its keys, so `arrange_key_reason()` states arrange's rule and names a column-reading call that `fallback_has_gpu_handler()` says has no GPU handler anywhere (syntax only, nothing evaluated). It skips the arguments of `across()`, `pick()`, `if_any()`, `if_all()` and `c_across()` (column selections or `.fns`, never a sort expression: `across(x:y, desc)` must not blame `:`), and lambda/formula bodies.
- Per-dot hygiene: `fallback_dot_begin()` discards the pending cause before each dot is parsed (so one dot's cause is never claimed for the next); `fallback_probe(expr)` evaluates a parse made only to test a type or shape and restores the pending cause, so a probe never supplies a reason.
- "`f()` has no GPU implementation." is written by one function, `fallback_no_gpu_text(name, shape)`, and only when `fallback_has_gpu_handler(name)` is FALSE: not a registry op (internal ops excluded), not in `ir_pre_registry_fns`, `agg_functions` or `fallback_syntax_heads`. For a head cuplyr does handle, the dot fell back for its shape, and `shape` (or a generic "runs on the GPU, but not in this form here") says so. `fallback_syntax_heads` lists only syntax with a real native use (sort/pronoun/selection/context roles) *in expression position*; `[`, `{` and `:` are not in it (no GPU op there; `:` as a tidyselect range is handled by the selection code, which is why arrange skips selection arguments rather than relying on this list), and `test-parity-F88-finish.R` checks every listed head runs natively in some verb. `arrange_key_reason()` asks `fallback_has_gpu_handler()` the same question.
- `fallback_notice_as(verb, expr)` makes a verb built on another report as itself: count()/tally()/add_count() (for `wt`) and `mutate.tbl_gpu()` when its caller is dplyr's `add_tally()` (the `wt` quosure of that frame). Both `cuplyr_fallback_notify()` and `cuplyr_plan_break_notify()` read `fallback_reasons$as` (verb replaced, `expr` replaced when the notice names one); the caller restores the previous setting with `fallback_notice_restore()` in `on.exit()`.
- summarise() with `cur_group_id()`: `summarise_group_id_split()` returns `NULL` only for an id inside a longer expression ("only as a whole expression", from `dots_need_fallback()`); every other decline is a `summarise_group_id_decline` (`reason`, `dot`) that `summarise_impl()` reports through `gpu_fallback()` with the user's dots and that dot's text (`user_dots[[dot]]`, not the rewritten dot, so `cur_group_rows()` shows as written). A dot that reads an id name is blamed as "a later dot" only when it follows the id dot. When the reduced call (without the id dots) itself reaches the CPU, `summarise_with_group_id()` returns a `summarise_group_id_cpu` object carrying that notice's reason/expr, which `summarise_impl()` reports for the whole original call.
A new fallback path: claim at the decision with a specific reason, don't add a reason helper that re-reads the dots.

### Plan text (#10)
`show_query()` and `explain()` (`R/compute.R`) print the same text, from `R/plan-text.R`; nothing is read or run. `plan_show()` prints a header (`<cuplyr plan: optimized>` / `<cuplyr plan: as written>`; an eager table prints `<cuplyr plan>` and a line saying it has none) and `plan_node_block(plan_node_text(...))`. The format is pinned by `tests/testthat/_snaps/parity-10-explain.md`.
- A rendered plan is a **block**: parallel `text`, `level` and `role` vectors. `level` is how many CPU-fallback blocks a line sits inside (0 = none); `role = "input"` marks a CPU block's `input (computed at ...)` line. `plan_apply_cap()` shows only lines of level <= 3 (the newest three CPU steps) and turns the input of a level-3 block that holds a deeper one into `input: not shown (older CPU steps)`; it finds that input by indentation.
- `plan_node_block()` walks a plan iteratively (top-first chain to the source, then renders bottom-up); a join renders its left chain in the loop and its right plan recursively under `y:`. Joins are never wrapped (a step over 80 characters is split one argument per line, a join is not). A `select(pruned = TRUE)` directly on a non-scan source is folded into the source's `columns read:` line; on a parquet scan it stays a step (pushdown off).
- Expressions come from the IR (`plan_ir()`): its own printer with a precedence table (`plan_infix_prec`), explicit `(` only where a child binds looser than its parent (`(x + 1) * 2`, `!(a & b)`), internal ops mapped back to user syntax: `ceil` -> `ceiling`, `cast_*`/`factor_*` -> `as.*`, `second_dbl` -> `second`, the date/POSIXct shift ops -> `+`/`-`, and `plan_user_call()` for the ops whose IR has another order or form than the call (grepl/sub/gsub pattern first and `fixed = TRUE` only when set, `starts_with` -> `startsWith`, the 0-based `substr()` start, `paste_cols` -> `paste0`/`paste(sep =)`, `as_date`/`floor_date_hour` -> `as.Date(x, tz = "UTC")`/`floor_date(x, "hour")`, `as_posixct` -> `as.POSIXct(x)` (no `tz`: the GPU keeps a POSIXct's zone, and a Date becomes UTC midnight as in R), `trimws(x)` without the default `"both"`, rowwise `rw_agg_*` -> the operands as written (`meta$form`, recorded by `rowwise_operands()`: `max(a, b)`, `sum(c(a, b))`, `sum(c_across(c(a, b)))`; the `c_across()` selection prints resolved), `recode_lookup` -> `recode()` with every replacement up to `plan_recode_cap` (20), then `<k more>`, `replace_when` clauses as `cond ~ value`). A new IR op with an encoded form needs a case there: no internal op name may reach the text (test-plan-text.R checks one call of each mapped op and every `ir_internal_ops` name).
- **Markers.** A filter prints `  # rowwise` when its node has `rowwise = TRUE` or a predicate holds an `rw_agg_*` call (only a rowwise table builds one), else `  # grouped` when `grouped`; a mutate holding an `rw_agg_*` call prints `  # rowwise` (`plan_has_rw_agg()`): `max(x, i)` in it is the per-row maximum, which the same text on a plain table is not. A rowwise mutate with no such aggregate has no marker (its expressions are elementwise, the same on any table). A parquet scan's `reader filter:` prints each pushed conjunct's `code` (written as code, stored on the predicate record in `scan_atom()` next to the reader's `text`). `print.ast_node()`, `ast_to_string()` and `ir_deparse()` are unchanged (internal debugging, error text, tests).
- **CPU history.** A lazy CPU fallback computes its input at the verb and re-uploads, so the result is a fresh table. `gpu_fallback()` therefore sets `origin` on a lazy result (`fallback_record_origin()`, after the regroup, on both return paths that return a `tbl_gpu`): the `cuplyr_fallback_notify()` fields (verb/expr/reason, after the `fallback_reasons$as` remap; the function returns them invisibly), the result's column names, and the input plan rendered in both modes at fallback time. It is plain character/integer data only (no AST, external pointer, environment or quosure: a stored AST would keep a join side's GPU table alive) and cut at 3 nested CPU levels. A render error is caught and stored as one line, so a fallback never fails because of it. `input_node()` (lazy, nothing pending), `join_input_node()` and `collapse()` hand it to the `ast_source(..., origin = )` they build (field present only when non-NULL); `table_origin()` returns it only while `origin$names` equals the table's column names and `origin$ptr` (`obj_address()` of the result's GPU table) is the table's own. `group_by()` and `ungroup()` (which keep the GPU table and schema) hand it on with `carry_origin()`; `rowwise()` keeps it as a field copy; every other verb builds a new table and drops it. `compute()` of a table with pending steps starts a new plan with no history (a table with nothing pending is returned as it is, history included). `origin` is in `tbl_gpu_fields` (so `x$origin` is the raw field for package code, like `groups`).
- Not recorded: plan breaks (`plan_run_now()`, run early on the GPU), CPU steps of an eager table, row counts.

### Join Ordering & Unmatched Rows
- **cuDF join outputs are unordered**: We stable-sort join maps by left_map (then right_map) in `inst/binding/src/ops_join.cpp` to match dplyr
- **JoinNoMatch sentinel**: cuDF uses sentinel values; gather treats negatives as wraparound
- **Device-side join-map pipeline** (Phase 7 J4, `build_join_result()` in
  `inst/binding/src/ops_join.cpp`): sanitize join maps on device (replace both `< 0`
  *and* `>= nrows` sentinel values with `nrows` — the `>= nrows` half was a
  latent gap in the original CPU-side sanitize, fixed in J4) → stable sort
  → `multiple=` device filtering (Phase 7 J5, skipped entirely for the
  default `multiple = "all"`) → diagnostics (`join_map_stats()`:
  `left_multi_first`/`right_multi_first`/`left_unmatched_first`/
  `right_unmatched_first`, scalars only, on the filtered maps) → gather with `out_of_bounds_policy::NULLIFY` + coalesce. Every
  mutating join type (`left`/`inner`/`full`/`right`) shares this one
  pipeline; C++ exports return `list(ptr, diag)`, and `lower_join()`
  (`R/lower.R`) calls `check_join_cardinality()` (`R/join.R`) with the
  `diag` to raise dplyr's exact `multiple=`/`unmatched=`/`relationship=`
  conditions.
- **Right key dropping**: `keep = FALSE` drops right keys even when names differ (only legal for an all-equi spec — `keep = FALSE` on any genuinely non-equi `join_by()` condition errors with dplyr's own text; see `resolve_join_keep()`, `R/join.R`)
- **`keep = NULL`'s real resolution is per-condition, not per-join** (Phase 7
  J7 finding): a mixed `join_by(c == d, a >= b)` drops `d` (the equi pair)
  but keeps *both* `a` and `b` (the non-equi pair, suffixed) — ported
  directly from `dplyr:::join_cols()`'s own per-condition branch, see
  `build_join_output_info()`.

### Filter Parsing
- Expressions parse through `ir_parse_quo()` (`R/ir.R`) into `make_predicate()` records (`ir`, `cols`, `estimated_cost`, `is_deterministic`, `na_sensitive`); optimizer passes read `pred$cols`, never the IR tree directly
- Constant expressions (`ir_is_const()` — no column reference anywhere, e.g. `TRUE`, `FALSE`, `rep(TRUE, n)`) never reach the GPU IR path: they're evaluated in R (`eval_tidy` on the original quosure, not the constant-folded IR) so an n-row mask always has a real column to broadcast against; `TRUE` is a genuine no-op, `FALSE`/`NA` build an impossible predicate (`ir_lit_from_r(FALSE)`) that still flows through the normal lazy `push_op()`/`ast_filter` path
- Comparing a number/logical with a string (`filter(mpg > "a")`, `s == 2`) is dplyr's character comparison, not an error: `ir_check_type_operands()` (F48) sends it to the CPU (`check_filter_comparison_types()` is gone)
- `top_n()`/`top_frac()` reach `filter()` as a `top_n_rank(n, wt)` dot; `rewrite_top_n_rank_dots()` (`R/filter.R`) rewrites it to `min_rank(desc(wt)) <= n` / `min_rank(wt) <= abs(n)` for a constant `n` or `c * n()` (CPU fallbacks keep the original dots). `filter_run()` first calls `top_n_rank_decline()` (before any dot is parsed or evaluated). When `wt` (or a quosure embedded in it) calls one of `deferred_fallback_fns` (pick, c_across, cur_group, cur_group_rows, cur_data, cur_data_all), or holds a column-free call `impure_const_call_text()` reports, or reads a `.env[[s]]` whose subscript `s` contains a call (`.env[[name_fn()]]`; `top_n_env_call_subscript()`, since the purity walk does not look inside a pronoun call; `.env[s]` is not a pronoun call, so the purity walk reaches its subscript; a string or bare-name subscript is not declined), the whole filter() call goes to dplyr with the user's dots (`filter_cpu_fallback()`, eager and lazy, grouped or not), so dplyr evaluates `wt` as often as it alone would. A `wt` that names no column is covered, which filter()'s own parse would otherwise fold and evaluate again. Rank-family calls with one `desc(e)` argument parse natively (`meta$rank_desc` -> the window spec's `order_desc`)
- Column-free dots are evaluated once in R with no data mask (`rep(TRUE, n)`). A dot that reaches the mask by name (`expr_reaches_mask()`, a syntactic walk over the calls in the dot against the package constant `mask_wide_fns`, behind an `all.names()` gate; a head counts bare, `pkg::` or `pkg:::`, and a plain symbol of that name does not: `exists("x")`, `get()`, `eval()`, `do.call()`, `exec()`, `current_env()`, `caller_env()`, ...) has no value there: the whole call runs in dplyr (`mask_reaching_reason`). The exception is `get("n")`/`get0("n")`/`exists("n")` with one unnamed string literal and no other argument, when the caller knows the running schema (the parser's fold sites, `mutate_constant_value()`, `filter_dot_is_column_free()`, the filter loop pass it to `expr_reaches_mask(expr, schema)`): a name that is not a column of that schema (one an earlier dot of the call made counts as a column) and doesn't start with `.` finds the environment's value in dplyr's mask lookup, so it folds like any column-free call. Callers without a schema keep the conservative answer. The check only sees those spellings: an alias (`ex <- exists; ex("x")`), a function passed as a value, or a user function making the call is not detected and still runs with no mask. `parse()`, `str2lang()` and `str2expression()` are not on the list (they only build language; whatever evaluates it is). `match.fun()` is (`match.fun("exists")("x")` reads the mask). `with()`/`within()` are not on that list (their body sees the mask only as plain symbols, which the column tests find, or through a listed call, which the walk finds). The same call inside a dot that names a column is caught by the parser: every place `ir_parse_expr()` would evaluate a column-free piece with no mask (the generic fold, the window and date folds, `ir_eval_constant()` for a parameter, the extra arguments of `order_by()`/`with_order()`) asks `ir_fold_reaches_mask()` first and declines, without evaluating it (`top_n_const()` does the same for `top_n()`'s `n`), so `x > 1L & exists("ok")` goes to dplyr and this applies to mutate() and the other verbs that parse the same way. It does not cover what is evaluated before the parser: a column-free `mutate()`/`transmute()` dot (`z = exists("x")` gets the no-mask value) and `slice()` dots. A logical vector of length != 1 on an ungrouped `filter()` is checked against the input's row count (a lazy input with pending steps is computed first and reports a plan break; any other size: whole-call dplyr, for its error), ANDed with the other vectors, and applied by `filter_eval_mask()` when the call is only constants (on a table with no columns: a call with a vector and no window or `cur_group_id()` dot; scalars alone take the constant-predicate route, which can't run there), else as one `..filtermask..` BOOL8 column (`ast_mutate` + `ir_vec`) that the single `ast_filter` reads and the trailing select drops. All TRUE: the masks are skipped. Both routes signal the same `filter_mask_notify()` notice once (nothing collected). A rowwise table with a vector takes `rowwise_bail()`. `lower_mutate()` names the temp columns of its vector literals so they cannot collide with the input schema or the output names

### Mutate Parsing
- Expressions parse through `ir_parse_quo()` (`R/ir.R`) into `make_mutate_expr()` records (`output_col`, `ir`, `input_cols`, `output_type`), lowered to a single `gpu_mutate_expr()` call per `mutate()` node; arbitrary nesting (`(x + y) * z - 1`), scalar-on-either-side, and later dots referencing earlier dots' outputs are all handled by the IR/evaluator, not by special-cased chain lowering
- An expression shape the IR doesn't recognize is a hard error (no CPU fallback for `mutate()`, unlike `filter()`)
- **Window `na.rm = TRUE` (#74)**: `mean(x, na.rm = TRUE)` (BOOL8/INT32/FLOAT64) and `min()`/`max(x, na.rm = TRUE)` (FLOAT64 only: an integer one's type is the data's) carry `meta$na_rm` into the window spec; `gpu_window()` reads a NaN as missing for them, skips the whole-group NA propagation and gives NaN / Inf / -Inf for a group with nothing left. The all-NA-group warning of min()/max() is planned at the verb (`narm_warn_plan()`, R/minmax-warn.R: the calls of the dots in evaluation order, found by the spec's `cse_key`) and carried by the stage's `ast_window(narm_warn =)`; `lower_window_narm_warn()` finds the groups with `gpu_summarise()`'s identity report (same group order as summarise()) and signals F124's one folded condition. `filter()`, a call whose calls span several stages or meet F124's empty groups too, and every verb that can't plan the warning go to the CPU with a specific reason: `summarise()`/`reframe()`/`count()` (`summarise_dots_parseable()` via `ir_has_narm_minmax()`), `add_count(wt =)`, and computed keys of `count()`/`add_count()`/`distinct()`/`group_by()` (`expr_has_minmax_na_rm()`), since dplyr's warning names that verb. A rowwise `min()`/`max(na.rm = TRUE)` is the F49 rewrite's, not this window.
- **row_number(x) under order_by() (#74)**: `ir_order_windows()` gives the rank node `order_override$by_value`; `extract_one_window_call()` then sorts the frame by `c(x, order keys)` (x ranked, its ties broken by the order, then by row); the C++ rank scan reads the first order column and ignores the rest.

### Summarise Aggregation Sub-Expressions
- `create_temp_column()` (`R/summarise.R`) is a single IR-based implementation: any sub-expression `ir_parse_quo()` understands is valid inside an aggregation call (`sum(x > 3 & y < 2)`, `mean(sqrt(x))`, `sum(x %% 2 == 0)`, etc.), built via one `gpu_mutate_expr()` call, same as `mutate()`
- A `BOOL8`-inferred sub-expression (comparisons, `&`/`|`/`!`, `is.na()`, ...) is declared `INT32` for the temp column so `sum()` promotes to `INT64` like R's `sum(logical)`; `gpu_mutate_expr()` performs the actual GPU-side cast. Exception (`agg_keeps_bool()`): any/all/first/last/nth keep it `BOOL8` (their result has the argument's type, so `first(i > 2)` and `last(cumall(b))` are logical)
- `preprocess_agg_expressions()` decomposes the aggregation call's raw expression (not text) via `decompose_agg_call()`, so a bare column reference needs no temp column and any unparseable shape falls through to `parse_aggregations()`'s existing diagnosable error
- Dots whose argument parses to the same IR share one temp column when their `keep_bool` matches (`agg_keeps_bool()`: any/all/first/last/nth keep a BOOL8 argument BOOL8, the other reducers don't) (F22, F76). A window argument that resolves to a bare column (e.g. `lag(b)`) is shared whatever the `keep_bool`. A non-bare window argument (e.g. `cumall(b)`) used by reducers with different `keep_bool` runs its window stages once per `keep_bool` value

Arithmetic around reducers (#22, `R/summarise-post.R`):
- A dot that is not one reducer call (`mean(x) + 1`, `sum(x) / n()`, `s / n()`, a constant `k = 1` beside an aggregate) is split by `summarise_post_split()` in `summarise_impl()`, only when the simple plan is NULL and never under `reframe_state$wide`. Every maximal sub-call whose ns-stripped head is in `agg_functions` is a leaf, a temp aggregate dot `.post_agg<k>` (shared between equal leaves, except min()/max(), which warn per call); a plain reducer dot stays as it is. What remains of the dot is a post expression over the temp aggregates, earlier results and constants (`qnorm(.975)` folds as in mutate())
- The split decides from the dots' heads first (`summarise_post_split()` returns NULL as soon as every head is a reducer, which is every `m = mean(z), n = n()` call: the check is the only cost they pay, ~5 us; the name walks run only once a composite dot is found). It then declines (NULL, today's route and reasons) for: a name assigned twice or named like a group column; a leaf or plain reducer reading a name an earlier dot assigned (`x = sum(x), t = sum(x)` reduces the earlier scalar in dplyr); a column of the input outside a reducer (dplyr's "must be size 1", including a group column); **a post expression that reads the name of a LATER dot** (symbol or `.data`): the aggregated table holds every plain reducer dot, later ones included, and `ir_parse_expr()` lets a column shadow the environment, where dplyr still sees the variable (`mean(x) + k, k = sum(y)`); `count()`; no aggregate at all
- **Embedded quosures** (`{{ arg }}`, `!!quo`): `walk()` carries the environment of the code it is in. A quosure inside a dot is entered with its own env, so its leaves are evaluated there (`new_quosure(leaf, qenv)`) and leaf sharing compares that env too; a quosure that was one reducer call becomes the leaf's symbol, one with arithmetic around a leaf is rebuilt with `quo_set_expr()` and keeps its env, which `ir_parse_expr()` honours for the constants in it. Leaves are shared through an environment keyed by the reducer and its first argument when that is a name (`sum(x`; no deparse, so a large injected constant costs nothing and never meets R's 10000-byte limit on a variable name), with identity checked inside the bucket. Temp names avoid the dots' names, the input's columns and every variable a dot reads (`all.vars()`), so `mean(x) + .post_agg2` still reads the caller's variable. A NULL argument (`round(mean(x), NULL)`) is kept: only call arguments are rewritten
- `summarise_post_screen()` runs after the existing screens on the aggregate dots, still before any GPU work: it predicts the aggregated schema (`make_aggregation()`'s `output_type` from the argument type, kept in `ir_cache`) and parses every post expression against it; a parse that fails, a window call (`lag(mean(y))`, `cumsum(...)`), a vector constant or a type error (`Date - Date`) declines. So does what `summarise_post_na_rule()` finds, where the expression engine's NA/NaN rules differ from R's on a value a reducer often gives (NA, or NaN from `mean()` of an empty group): `&`, `|`, `!` unless every operand is BOOL8 or INT32 (a double's NaN is NA in R, TRUE on the GPU; a string is R's error, a raw engine failure on the GPU); `if_else()`/`case_when()` with a condition that is not a logical expression (a bare NA included). The engine bugs themselves are shared with mutate(). A power is not declined: `ir_bind()` binds `^` as R's rules ("Power" below), a power of a reducer included. The engine's "mutate() does not support arithmetic" cause is reworded for summarise(). The screen claims the user dot it stopped at (`fallback_dot_failed()` with the split's `origin`, so no remap) and a reason that is still true (the parse's cause, or the window / type text); it makes no second look at the unsplit dots. `summarise_shape_reason()` is the rule for a dot that still reaches the old judge (a head that is no reducer: unknown reducer, or no reducer at all)
- At every GPU exit (`summarise_core()`, `summarise_by_desugar()`, `summarise_with_empty_groups()`; never a CPU exit, which already is dplyr's result) `summarise_post_apply()` re-parses the post expressions on the real result schema (an INT32 sum that left the integer range is a double there) and pushes one mutate (later post dots read earlier ones, as the expressions of one mutate node do) and one select of the keys and the user's dot names, as one execution (`push_chain()`). A `.drop = FALSE` call applies it once on the combined observed + empty-group table. A parse that fails there reruns the call on the CPU (`cuplyr_summarise_rerun`), with its own reason left in the split's `why` environment (`cpu()`'s default reason reads it; else the integer sum() overflow text)
- The aggregations carry `provenance$origin` (leaf -> the user dot) so F124's min()/max() warning names `mx = max(x) + 1L` as written, and `provenance$label` (leaf -> the name of its dot) so a plan-break notice for an integer sum() names `s`, never `.post_agg1`, and `provenance$dot` (leaf -> its user dot's quosure, NULL for a plain reducer dot) so that notice's `expr` is the user's dot (`sum(x * 2) + 1L`), never the leaf. An unnamed composite dot gets no "will use expression as column name" warning, as dplyr gives none
- Rowwise (`summarise_rowwise()`) and reframe()'s wide dots are untouched

### Power (`^`, #123)
`ir_bind()` (`R/ir.R`) hands every `^` node (one `identical(op, "^")` test per call node) to `ir_pow_bind()` (`R/pow.R`), which binds an expansion into libcudf ops that follows R's power rules: `x^0` and `1^y` are 1 for any operand (NA, NaN), `x^2` is `x * x`, `x^0.5` is `sqrt(x + 0)`, `x^-1` is `1 / (x + 0) + 0`, a `-0` base is a `0` base (`x + 0`), a negative base with an infinite exponent and a `-Inf` base with a fractional one are NaN, `(-Inf)^-3` is +0, `NaN^NA` is NaN. The parsed IR keeps `^` (explain() prints `x^2`); the raw power is a `^` node with `meta$raw_pow`, mapped to POW with a FLOAT64 target in `inst/binding/src/expr_eval.hpp`. A literal exponent or base (found under unary minus, which the parser leaves a call) gets its own short form; two columns get a `case_when()` pruned by operand type when the schema has `types` (not on lower_mutate()'s many-dot path: conservative there). INT64 and non-numeric operands are left as `^`. Two constants (the parser leaves them unfolded under a unary minus or for a NaN result) are folded by `pow_fold()` with R's own `^` into one literal (an NA result a typed FLOAT64 NA, a -0 keeps its sign). A finite general power can still differ from R's last bit (R uses powl()), and so can `x^0.5` and `x^-1`: `sqrt()` and `1 /` are correctly rounded, R's powl() result not always.

### Bind Operations
- `bind_rows()` computes unified schema via `compute_unified_schema()`
- Type promotion hierarchy: BOOL8 < INT32 < INT64 < FLOAT64; STRING is widest
- Missing columns filled with nulls via `gpu_make_null_column()`
- `bind_cols()` uses `vctrs::vec_as_names()` for name repair when available
- Both operations materialize lazy tables before binding
- A data frame input with a list or data frame column (#70, `bind_list_column_reason()`, checked in `bind_rows_flat()` / `bind_cols_flat()`, so `dplyr::bind_rows()` takes the same route) sends the whole call to `bind_on_cpu(reupload = TRUE)`: dplyr binds it and the result stays a plain tibble (`has_list_column()`). `bind_on_cpu()` collects a tbl_gpu FIRST input with its groups (dplyr's result takes the first input's class and groups) and every later one as columns only. Other columns with no GPU form (a matrix, a difftime) keep the GPU route, whose upload raises `cuplyr_error_unsupported_class` naming them
- Result mode (F80): the result is lazy when any GPU-table input is lazy (a data-frame input never decides it), eager otherwise, as `push_join()` decides for joins; the code builds results from eager helper tables, so `result_mode_of_inputs()` (R/bind.R) puts the mode back on the way out. The set operations do the same through `set_op_mode()` (R/sets.R), including the ones that leave through `gpu_fallback()`, and a rowwise `x` (`rowwise_cpu()` applies the rule to the result of every two-table verb it runs on the CPU)

## Debugging Build Failures

- If a cudf header can't be found, check `$CONDA_PREFIX` (the shared pixi env; `tools/lib.sh` activates it) and `inst/binding/src/Makevars`
- Re-run `inst/binding/configure` (`tools/build` does on every call, and cleans and rebuilds when the libcudf/RMM recorded in `inst/binding/src/.cuplyr-build-env` is not the active one) after updating CUDA/cudf libs
- Use `rg --files -g '*bitmask*' $CONDA_PREFIX/include/cudf` to locate moved headers
- Join build errors: confirm `#include <cudf/join/join.hpp>` for inner/left/full/cross join; use `#include <cudf/join/filtered_join.hpp>` (`cudf::filtered_join`) for semi/anti join since the free `left_semi_join`/`left_anti_join` functions are deprecated; avoid device-side Thrust unless compiling with nvcc
- GPU not detected is common in CI or local dev; tests use `skip_if_no_gpu()`
- Rcpp exports need regeneration after moving/adding functions: run `tools/document`

## Testing

### Available Helpers (`tests/testthat/helper-*.R`)
```r
skip_if_no_gpu()           # Skip test if no GPU available
expect_valid_tbl_gpu(x)    # Check tbl_gpu structure (allows exec_mode field)
expect_data_on_gpu(x)      # Verify data is on GPU
gc_gpu()                   # Force GPU garbage collection
gpu_alloc_snapshot()       # Allocator-level state (pool_used_bytes), what memory tests should use
gpu_own_device_used_bytes() # This process's own device memory (nvidia-smi), for claims about the device
gpu_own_delta(a, b)        # b - a of two own readings; stops if one fell back to the device-wide level
gpu_child_r(func, args)    # Start a child R process; frees this process's cached GPU memory first
gpu_free_for_child()       # The freeing step alone, for children started another way (quarto, bench drivers)
run_with_pool_off(fn)      # Run fn in a subprocess with the memory pool off (device-level claims)
timing_now()               # Wall clock in seconds, sub-microsecond resolution (helper-timing.R)
timing_spin(s)             # Busy-wait s seconds on the wall clock (a steadier stand-in for Sys.sleep())
timing_medians(fns, ...)   # Median per-call seconds per closure: interleaved, fenced, ~50 ms batches
timing_retry(measure, ok, retry_if)  # Re-measure near misses a bounded number of times; far misses fail at once
```
New timing tests should use these rather than proc.time() loops, and memory tests
the allocator-level or own-process readers rather than device-wide free memory, which
other processes on the GPU move. `test-parity-78-robust-tests.R` enforces both (by call and field
names: it would not catch an alias of a timer or a renamed field), and that every
`callr` child started from tests/testthat goes through `gpu_child_r()`; children the
bench/ code starts are not scanned.

### How the suite runs (`tools/run-tests.R`, `tools/run-tests-lib.R`)
`tools/test` and the merge gate call `Rscript tools/run-tests.R suite` inside
one `tools/gpu-run` hold. `--shards 1` runs every file in this process in
byte-order name order (capital letters first; the old runner sorted in the
session's locale). With more shards (default 3, `CUPLYR_TEST_SHARDS` or
`--shards`; the default is capped at a third of the cores, an explicit count is
not) the parent never loads the package (no GPU context of its own).

Build once: every top-level run (`suite`, `file`, `perf`) calls
`build_once()`, which runs `cuplyr_ensure_optimized_dll()` and then exports
`CUPLYR_TEST_BUILT=<worktree path>`; a runner that sees it for its own worktree
(a shard, or a run a test starts, as the #176 acceptance file does) skips the
build and loads with `compile = FALSE`. `load_all(compile = TRUE)` would mean
"clean and rebuild" and delete `inst/binding/cuplyr.so` under the other processes, which
then load the R code with no binding (every native wrapper stops with "the binding is
not available"). The parent records the .so's size and mtime after the build and adds
an `error` row if it differs at the end of the parallel or the serial phase.
A runner that honours the marker first stops if `newer_sources()`
(`tools/run-tests-lib.R`: C/C++/CUDA sources and headers in `inst/binding/src/` and
`Makevars.in`, mtimes only) finds one newer than the .so, so a marker exported
by hand can't test a stale library, and otherwise prints one line saying it is
not building; it is not
`pkgbuild::needs_compile()`, which also counts the generated `inst/binding/src/Makevars`.
(`cuplyr_ensure_optimized_dll()` builds with `make -C inst/binding` ("The binding"
below). configure writes `inst/binding/src/Makevars` only when its content changes,
and the Makefile builds only when a source, header or Makevars is newer than
`cuplyr.so`, so a tool start with nothing changed compiles nothing and leaves the
.so's mtime alone (#192, first item).)

Plan and run: `suite_plan()` takes the files not in `tools/test-serial.txt`,
longest first by `tools/test-durations.tsv`, each to the least loaded shard (ties:
fewer files, lowest index; no shard is left empty), and starts one
`Rscript tools/run-tests.R shard --parallel ...` child per shard (processx, output
to a log per child; children inherit `CUPLYR_GPU_LOCK_HELD` and never take the
lock). It waits, sampling `nvidia-smi` memory.used (5 s timeout) and host
MemTotal - MemAvailable every second for the parallel phase's peaks, and prints
`[k] started <file>` / `[k] finished <file>` as the children's event files grow.
Then each serial-listed file runs in a child of its own, one after another,
sampling only `/proc/meminfo` (no `nvidia-smi` next to the timing and memory
files). The `PEAK:` line gives the memory in use before the first child, the
parallel phase's peak GPU and host figures, and the serial phase's peak host.

A child writes a tab-separated `started\t<file>` line before each file and the
file's entry (rows, seconds) after it with `finished`; the parent treats a file
without an entry as unfinished whatever the exit status was and gives it an
`error` row: "shard N stopped while running this file (<how it died>)" when it
had started, "not run: shard N died (<how>)" when it had not (the serial
phase's process is named "the serial-phase process"). Such placeholder entries
are left out of `--record-durations`. A child still alive
`CUPLYR_TEST_CHILD_TIMEOUT` seconds after it started (default 3600,
`child_timeout()`; parsed like the shard count, before the build) is killed
with its process tree (`kill_tree()`) and handled the same way, with "killed
after N s, the time limit per process (CUPLYR_TEST_CHILD_TIMEOUT)" as the how.
A failed `kill_tree()` is printed and the child is killed alone; one still alive
after three tries is reported (a log line, and "still alive after 3 attempts to
kill it, pid N, left running" in its rows) and no longer waited for. The limit
applies only to the children of a sharded run: `--shards 1`, `file` and `perf`
runs have no time limit.
Every child's log is printed after the run. The merged `--out` table is in file-name order, tests in file order, with
`seconds` (testthat's per-test `real`), `file_seconds` and `shard` after
`file test status`.

Memory: shard children load with
`options(cuplyr.pool_initial = 0, cuplyr.release_threshold = 512 MiB)` set only
around `load_all()` (the resource reads them once, when the backend loads at the first
GPU call; they reach it because `load_all()` attaches the package and `.onAttach` loads
the backend inside that window; options, not
environment variables, so the tests' own callr children keep the defaults); the
serial files run with the defaults. In a parallel shard a test that skipped with
a message starting "Insufficient GPU memory" (`skip_if_insufficient_gpu_memory()`;
`is_memory_skip()`, tied to the real helper by a test) is reported as `error` (its name unchanged; the reason is in the `RUNNER:` log
line and a `NOTE:` before `RESULT:`); in the serial phase and with `--shards 1`
it stays a skip. `perf` and `file` mode stay in one process.

### Test Pattern
```r
test_that("operation handles edge case", {
  skip_if_no_gpu()

  # Setup
  df <- data.frame(...)
  gpu_df <- tbl_gpu(df)

  # Execute
  result <- gpu_df |> some_operation() |> collect()

  # Assert
  expect_equal(result$col, expected)
})
```

### Lazy vs Eager Cross-Mode Testing
Use `tibble::as_tibble()` to avoid rownames/class mismatches when comparing:
```r
expect_equal(

  as_tibble(eager_result),
  as_tibble(lazy_result)
)
```

### Vignettes, examples and the no-GPU switch (#138)
The vignettes ship precomputed. `vignettes/<name>.Rmd.orig` is the source; `vignettes/<name>.Rmd` is the same text with every chunk run on the GPU and its output written in as plain Markdown (no chunks, no inline code), so building or reading it needs no GPU. After editing a source, or when the output it shows is out of date, run `tools/vignettes-knit [name...]` and commit the `.Rmd` files. `cuplyr_knit_vignettes()` (`tools/vignettes-lib.R`) knits each source in its own fresh `Rscript --vanilla`, which loads the checkout with `export_all = FALSE, helpers = FALSE`, so a vignette shows what a new session prints and not the state the one before it left (options, the memory pool, attached packages), and nothing from a contributor's `.Rprofile` or `.Renviron` (R's own Renviron still sets the library paths; a session needs only `CUPLYR_BINDING` and the pixi activation, which the environment carries). The session script also unsets every `CUPLYR_*` environment variable of the caller's shell (`CUPLYR_EXEC_MODE`, `CUPLYR_MEMORY_RESOURCE`, `CUPLYR_POOL_INITIAL`, ...) before it loads the package, because they change plans and the memory pool; the two kept are `CUPLYR_BINDING` and `CUPLYR_DISABLE_GPU` (a no-GPU switch, with which the knit refuses). Other variables a shell exports (`CUDA_*`, library paths) still reach the session, and some can change the text: `TZ` how a POSIXct prints, `LANG`, `LC_*` and `LANGUAGE` the characters tibble prints and the language of R's messages. `tools/vignettes-knit` runs the binding check (`cuplyr_ensure_optimized_dll()`) in a plain `Rscript` on purpose: it runs `configure`, which reads `CUDA_HOME` (on this machine from `~/.Renviron`), and without it `configure` would pick another toolkit and rebuild the binding. The session script runs inside `local()` and keeps the knit functions in a private environment, so the vignette's global environment is empty. A session writes a done marker (path passed by the parent) after `cuplyr_knit_vignette()` returned; the parent fails, naming the vignette and carrying the session log, when the status is non-zero or the marker is missing, so a chunk that calls `quit(status = 0)` fails the knit. The in-process knit writes to the session's own `tempdir()` and copies to the shipped path only on success, so a failure or a `quit()` leaves the output directory as it was. A warning that would be written into the text fails the knit (the error names the chunk and carries the warning) unless the chunk sets `cuplyr.expect_warning = TRUE`; `warning = FALSE` chunks write nothing and are fine, and so are chunks with `include = FALSE` (knitr calls the warning hook for them before it drops their output, so the hook skips them). Staleness has two halves. `cuplyr_knit_vignette()` ends each shipped file with one HTML comment line holding `cuplyr_vignette_checksum()` of the source: the md5 of its chunks (header and body) and inline R code, not its prose, front matter or static code blocks. It doesn't see code kept elsewhere: child documents, `read_chunk()`, chunks with `file =` or `code =`, data files the chunks read, or inline code split over two lines (the text check never matches such a line to its knitted form either, so that vignette is always reported stale). `cuplyr_vignettes_stale()` (no GPU, so it runs in the suite on the GPU machine and in the merge gate; the built package has no `tools/` and no `*.Rmd.orig`, so the package check on CI skips it) reports a vignette with no shipped `.Rmd`, no recorded checksum, a checksum that is not the source's, or text outside the chunks that differs between the two files. The source is cut at its chunks (knitr's chunk pattern: braces around an engine name, `{r}` or another engine such as `{bash}`, as for knitr) into segments of everything knitr passes through, static code blocks and their `#>` sample lines included, and the shipped file must read as those segments in order, line for line, with nothing but blank lines and fenced blocks (a chunk's echo and output) between two of them; whitespace-only lines count as blank, a run of blank lines as one, and a source line with inline code stands for its knitted form (each inline expression matches any text, so an edit right next to an inline value is not caught). So a prose line changed, added or deleted on one side only, or a line changed inside a static block, is caught whatever the blank lines around a chunk, a prose fix may be made by hand in both files without a re-knit, and the message gives the line in each file. Not caught: a whole fenced block that only the shipped file has (added there, or deleted from the source) with only blank lines between it and a chunk, which reads as that chunk's output (a bare fenced block looks exactly like `collapse = FALSE` output); `test-parity-138-no-gpu.R`'s comparison of the non-`#>` lines with an in-process knit (GPU) finds it, fence lines being non-`#>` lines, and so does `tools/vignettes-knit --check`. Output that is not a fenced block reads as added lines, so such a vignette is stale right after a fresh knit: figures, `results = "asis"`, `knitr::kable()` tables, and `asis`, `css` or `js` engine chunks; htmlwidgets fail the knit unless webshot is installed, and are then a screenshot, a figure (no vignette has any of these). `tools/vignettes-knit --check [name...]` (`cuplyr_check_vignettes()`, GPU) knits fresh copies in the same sessions into a temporary directory (nothing is written in `vignettes/`) and compares each with the shipped file line by line, and an error names the vignette and shows the first differing lines, so a changed `explain()` plan, a changed figure or a new warning is found when someone runs it. It is a manual step: nothing in the suite or the gate runs it, and the suite's own checks, `cuplyr_vignettes_stale()` (checksums and text, no GPU) and `test-parity-138-no-gpu.R`'s in-process comparison of every non-`#>` line, don't see a changed output. The output of a chunk marked `cuplyr.volatile = TRUE` is skipped (in check mode an `opts_hooks` entry gives the chunk's output a distinct comment prefix and the comparison skips the shipped `#>` run at that place): mark the chunks whose output depends on the machine or the moment, such as `gpu_memory_state()` figures, the bytes `gpu_gc()` releases (the pool's initial reservation, which depends on the free device memory) and timings. One limit: `load_all()` attaches cuplyr before the vignette runs, so its own `library(cuplyr)` is a no-op (no startup message) and anything meant to run before it, such as `options(cuplyr.memory_resource = )`, would not take effect. `scripts/build_pkgdown.R` (`tools/site`) knits the sources the same way, each in its own vanilla session, so the site shows live output (the site build's outer R, a plain `Rscript` that pkgdown runs in, is not vanilla: its `~/.Renviron` and `~/.Rprofile` apply to it, and the variables they set are inherited by the sessions, except the `CUPLYR_*` ones other than `CUPLYR_BINDING` and `CUPLYR_DISABLE_GPU`), and puts the committed `.Rmd` files back when it ends, also on error. Help-page examples that need the device carry `@examplesIf has_gpu()`. `CUPLYR_DISABLE_GPU=true` (or `1`) makes `has_gpu()` FALSE without loading the backend, `gpu_details()` report no GPU, `.onAttach` load nothing, and the backend set-up (`cuplyr_backend_setup()`, when something else loads the backend) skip the device query and the memory-resource set-up (`gpu_disabled()`, `R/gpu.R`, read on every call). `tools/check --no-gpu` runs R CMD check with that switch, an empty `CUDA_VISIBLE_DEVICES` and no `CUPLYR_BINDING` (so no binding is loaded, as on a CRAN machine; tests that call native code start with `skip_if_no_binding()`, `tests/testthat/helper-gpu.R`), with vignettes built, so an example or vignette that touches the GPU unguarded fails. `test-parity-138-no-gpu.R` pins the switch, the example guards, the shipped vignettes (no chunks, sources excluded from the build), the knit functions (per-session isolation included) and that each shipped `.Rmd` matches an in-process knit of its source apart from the `#>` output lines; `test-parity-195-vignette-knit.R` pins the vanilla sessions, `local()`, the done marker, the warning rule, the checksum and `cuplyr_vignettes_stale()` (also over the shipped vignettes, no GPU) and `cuplyr_check_vignettes()`, all on tiny sources in temp dirs; the site build's restore and `tools/check --no-gpu` are not covered by tests, and `tools/vignettes-knit --check` on the real vignettes is a tester's run.

## Code Review Checklist

Before merging dev to main, verify:
- [ ] **Branch references**: Update Colab links back to `main` branch:
  - `README.md`: Change `blob/dev` to `blob/main` in Colab badge URLs
- [ ] **Type alignment**: `R/utils.R` and `inst/binding/src/transfer_io.cpp` agree on type mapping
- [ ] **Head/collect parity**: If a type is supported in `gpu_collect()`, ensure `gpu_head()` uses the same conversion path
- [ ] **Arrange semantics**: Stable sort support, NA ordering, group-prepend behavior
- [ ] **Rcpp exports**: If new C++ functions exist, `tools/document` was run: `R/native.R`, `inst/native-symbols.tsv`, `inst/binding-source.sha256` and `inst/binding/src/RcppExports.cpp` are updated
- [ ] **Tests**: New features have matching `tests/testthat/test-*.R` coverage with `skip_if_no_gpu()`
- [ ] **Joins**: Left-table order preserved, right-key dropping correct, pushdown rules followed
- [ ] **Binds**: Type promotion correct, null columns for missing, lazy tables materialized

## cuDF Header Quick Reference

| Operation | Header | Key Functions |
|-----------|--------|---------------|
| Sorting | `<cudf/sorting.hpp>` | `sorted_order`, `stable_sorted_order`, `sort` |
| Gathering/Scattering | `<cudf/copying.hpp>` | `gather`, `scatter`, `empty_like` |
| Filtering | `<cudf/stream_compaction.hpp>` | `apply_retention_mask` (26.10; `apply_boolean_mask` on 26.02, through `cuplyr::apply_retention_mask()`) |
| Binary ops | `<cudf/binaryop.hpp>` | `binary_operation` |
| Aggregation | `<cudf/aggregation.hpp>`, `<cudf/groupby.hpp>` | `groupby::aggregate` |
| Null handling | `<cudf/null_mask.hpp>` | `bitmask_allocation_size_bytes` |
| Scalars | `<cudf/scalar/scalar.hpp>`, `<cudf/scalar/scalar_factories.hpp>` | `make_numeric_scalar` |
| Joins | `<cudf/join/join.hpp>` | `inner_join`, `left_join`, `full_join`, `cross_join` |
| Semi/anti joins | `<cudf/join/filtered_join.hpp>` | `filtered_join` class: `.semi_join()`, `.anti_join()` (free `left_semi_join`/`left_anti_join` in `join.hpp` are `[[deprecated]]`) |
| Conditional/mixed joins | `<cudf/join/conditional_join.hpp>`, `<cudf/join/mixed_join.hpp>` | AST-predicate and equality+condition joins |
| Concatenation | `<cudf/concatenate.hpp>` | `concatenate` (for bind_rows/bind_cols) |
| Distinct/duplicates | `<cudf/stream_compaction.hpp>` | `distinct`, `distinct_indices`, `stable_distinct`, `unique_count`, `distinct_count` |
| Rank | `<cudf/sorting.hpp>` | `rank` |
| Scan (column) | `<cudf/reduction.hpp>` | `scan` |
| Scan/shift (grouped) | `<cudf/groupby.hpp>` | `groupby::scan`, `groupby::sort_scan`, `groupby::shift` |
| Conditional copy | `<cudf/copying.hpp>` | `copy_if_else` |
| Null/value replace | `<cudf/replace.hpp>` | `replace_nulls`, `find_and_replace_all`, `clamp` |
| AST expression eval | `<cudf/transform.hpp>`, `<cudf/ast/expressions.hpp>` | `compute_column` (+ `ast::literal`, `ast::column_reference`, `ast::operation`, `ast::tree`) |
| Strings | `<cudf/strings/*.hpp>` | e.g. `case.hpp`, `find.hpp`, `replace.hpp`, `split/`, `convert/` |
| Datetime | `<cudf/datetime.hpp>` | datetime component extraction/arithmetic |
| Sampling/slicing | `<cudf/copying.hpp>` | `slice`, `split`, `sample`, `shift` |
