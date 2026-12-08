# GPU memory in cuplyr

## Introduction

Every process on a GPU shares its memory: your R session, other R
sessions, a Python notebook, the desktop. cuplyr allocates many
short-lived columns while it runs a pipeline. How it asks the driver for
that memory decides how fast each call is, how much of the card cuplyr
keeps after you drop a table, and how much is left for other processes.

This article covers the three ways cuplyr can allocate, how to switch
between them, how to read what cuplyr holds, when memory is freed, and
how to choose. It ends with numbers from one machine.

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`cuplyr`](https://github.com/bbtheo/cuplyr)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dplyr`](https://dplyr.tidyverse.org)`)`\
`#> `\
`#> Attaching package: 'dplyr'`\
`#> The following objects are masked from 'package:cuplyr':`\
`#> `\
`#>     bind_cols, bind_rows`\
`#> The following objects are masked from 'package:stats':`\
`#> `\
`#>     filter, lag`\
`#> The following objects are masked from 'package:base':`\
`#> `\
`#>     intersect, setdiff, setequal, union`

## The three resources

When it loads, cuplyr installs one RMM memory resource. Every GPU
allocation in the R process goes through it.

| Resource | What it is | Speed per allocation | Memory after you drop a table | Sharing the card |
|----|----|----|----|----|
| `"async"` (default) | CUDA’s stream-ordered allocator (`cudaMallocAsync`) | Fast. Within 1-3% of the pool on real tables; a few per cent slower on very small ones (1,000 rows), 0.01-0.1 ms per call | Cached for reuse until [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md) returns it, or returned by CUDA with the opt-in `cuplyr.release_threshold` | Good, [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md) hands back what you dropped |
| `"pool"` | RMM’s pool, one big reservation split into columns | Fast | Kept until the R session ends, the pool never shrinks | Poor, the card stays as full as your peak |
| `"cuda"` | No resource, a plain `cudaMalloc`/`cudaFree` per column | Slowest | Returned to the device when R collects the table | Good, but every allocation pays the driver |

With `async`, cuplyr reserves `cuplyr.pool_initial` bytes at the first
GPU call so the first calls need no driver allocation. The default is a
quarter of free device memory, at most 1 GiB. The async pool then grows
when a pipeline needs more and keeps what it grew to for the next call,
so on tables of real size it runs within a few per cent of the pool (the
measurements at the end give the numbers). Unlike the pool it can give
memory back.
[`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)
synchronises the device and returns everything the async pool holds
unused, so a pipeline that briefly needed 6 GB doesn’t hold 6 GB for the
rest of the session.

### Automatic release

To get memory back without calling
[`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md), set
`cuplyr.release_threshold` in bytes. At every GPU synchronisation, CUDA
then returns unused memory until the pool’s whole reservation is at or
below the threshold. The reservation includes the tables you hold and
results R hasn’t collected yet. So while your session holds more than
the threshold, nothing freed stays cached, and every allocation goes to
the driver at about the speed of plain `cudaMalloc`. A threshold of `0`
keeps nothing. libcudf synchronises inside many calls, not only in
[`collect()`](https://dplyr.tidyverse.org/reference/compute.html),
[`print()`](https://rdrr.io/r/base/print.html) and
[`gpu_sync()`](https://bbtheo.github.io/cuplyr/reference/gpu_sync.md),
so a release can happen in the middle of a pipeline. The older
measurement at the end shows the cost.

## Switching resources

cuplyr picks the resource at the first GPU call
([`library(cuplyr)`](https://github.com/bbtheo/cuplyr) is one), one per
R process. Set the option before
[`library(cuplyr)`](https://github.com/bbtheo/cuplyr), and restart R to
change it.

| What | Option | Environment variable |
|----|----|----|
| Kind of resource: `"async"` (default), `"pool"`, or `"cuda"`/`"none"` for no resource | `cuplyr.memory_resource` | `CUPLYR_MEMORY_RESOURCE` |
| Turn the resource off (`"cuda"`): `FALSE`, `"0"`, `"false"`, `"no"`, `"off"` | `cuplyr.memory_pool` | `CUPLYR_MEMORY_POOL` |
| How much the resource reserves at the first GPU call, in bytes (not a limit) | `cuplyr.pool_initial` | `CUPLYR_POOL_INITIAL` |
| Async only: release unused memory automatically while the whole reservation is above this many bytes | `cuplyr.release_threshold` | `CUPLYR_RELEASE_THRESHOLD` |

An option wins over its environment variable. Case and surrounding
spaces don’t matter.
[`cuplyr_options()`](https://bbtheo.github.io/cuplyr/reference/cuplyr-options.md)
shows the values as set now, which take effect at the next load, not the
ones this session’s resource was installed with.
[`?"cuplyr-options"`](https://bbtheo.github.io/cuplyr/reference/cuplyr-options.md)
documents them all.

cuplyr warns about invalid values and falls back:

- An unknown kind, say `"managed"`, gives `"async"`. If
  `cuplyr.memory_pool` turns the resource off, the kind is ignored and
  no resource is used.
- A `cuplyr.release_threshold` of `NA` or `""` counts as unset, so the
  environment variable decides. Any other value that isn’t a
  non-negative number means no automatic release. `"pool"` and `"cuda"`
  ignore the threshold.
- If the GPU or driver doesn’t support `cudaMallocAsync` and async was
  only the default, cuplyr installs `"pool"`. If you asked for `"async"`
  by name, it installs no resource (`"cuda"`).

\
`# In a fresh R session, before loading cuplyr:`\
[`options`](https://rdrr.io/r/base/options.html)`(``cuplyr.memory_resource ``=`` ``"pool"``)``   ``# the pool instead of async`\
`# or: options(cuplyr.memory_resource = "cuda")  # plain cudaMalloc; same as`\
`#     options(cuplyr.memory_pool = FALSE)`\
`# or: options(cuplyr.release_threshold = 0)      # async: keep nothing cached`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`cuplyr`](https://github.com/bbtheo/cuplyr)`)`

From a shell, `CUPLYR_MEMORY_RESOURCE=pool Rscript script.R` does the
same. `cuplyr.pool_initial = 0` only skips the reservation at the first
GPU call. The pool still grows and caches as it needs.

## Reading the numbers

[`gpu_memory_state()`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_state.md)
reports the device and what cuplyr’s resource holds.

\
`st`` ``<-`` `[`gpu_memory_state`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_state.md)`(``)`\
`st``$``resource`\
`#> [1] "async"`\
[`c`](https://rdrr.io/r/base/c.html)`(``free ``=`` ``st``$``free_bytes``, pool ``=`` ``st``$``pool_bytes``, in_use ``=`` ``st``$``pool_used_bytes``)`\
`#>        free        pool      in_use `\
`#> 10527637504  1073741824           0`

- `free_bytes`, `used_bytes` and `total_bytes` cover the whole device,
  every process, as `nvidia-smi` shows. `used_bytes` includes memory the
  resource keeps for reuse, so dropping a table doesn’t lower it until
  the memory goes back. Under `"pool"` that never happens. Under
  `"async"` it happens after
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md) or
  an automatic release.
- `pool_bytes` is what cuplyr’s resource holds from the device.
- `pool_used_bytes` is what cuplyr uses for live columns and scratch
  space. It rises when you create a table and falls when R collects it.
- Under `"cuda"` there is no resource, so `pool_bytes` and
  `pool_used_bytes` are `NA` and `free_bytes` tells the whole story.

To see how big your tables are, read `pool_used_bytes`. To see how much
of the card you take from others, read `pool_bytes` or `free_bytes`.

\
`gpu_df`` ``<-`` `[`tbl_gpu`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md)`(`[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(``x ``=`` `[`runif`](https://rdrr.io/r/stats/Uniform.html)`(``1e6``)``)``, lazy ``=`` ``FALSE``)`\
[`gpu_memory_usage`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_usage.md)`(``gpu_df``)``  ``# estimate from dimensions and types`\
`#> [1] 8125000`\
[`gpu_memory_state`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_state.md)`(``)``$``pool_used_bytes`\
`#> [1] 8e+06`

[`gpu_memory_usage()`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_usage.md)
estimates a table’s size from its row count and column types without
touching the device. Tables that share columns, such as a
[`select()`](https://dplyr.tidyverse.org/reference/select.html) of
another table, overlap in this estimate.

## When is memory freed?

1.  A call frees its own intermediates. A lazy table, the default, holds
    nothing for its pending steps. An eager verb,
    [`compute()`](https://dplyr.tidyverse.org/reference/compute.html),
    [`collect()`](https://dplyr.tidyverse.org/reference/compute.html) or
    [`bind_rows()`](https://bbtheo.github.io/cuplyr/reference/bind_rows.md)
    frees the temporary tables its steps built when it returns.
2.  Tables you hold live until R’s garbage collector runs. After
    `rm(gpu_df)` the memory is freed when R collects it. R doesn’t know
    about GPU memory pressure, so that can be late.
3.  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)
    forces the collection. Under `async` it then returns all unused
    memory to the device. The next calls must grow the pool again, which
    costs the first call a few percent, so keep it out of timing loops.
    In the list it returns, `freed_bytes` is the drop in
    `pool_used_bytes` and `released_bytes` the drop in `pool_bytes`.
    `released_bytes` is 0 under `"pool"` and `NA` under `"cuda"`. If the
    device is in a CUDA error state,
    [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)
    warns instead of failing.
4.  When a GPU step runs out of device memory, cuplyr runs
    [`gc()`](https://rdrr.io/r/base/gc.html) and
    `gpu_gc(aggressive = FALSE)` and retries the step once. A second
    failure raises an error of class `cuplyr_error_gpu_oom`. A sticky
    CUDA error (an illegal memory access, a kernel launch failure, or
    another error CUDA says the process must restart after, found by the
    error’s name or CUDA’s description of it in the message) is not
    retried: it raises `cuplyr_error_gpu_fatal` at once, and the GPU
    can’t be used until R restarts.

\
[`rm`](https://rdrr.io/r/base/rm.html)`(``gpu_df``)`\
`res`` ``<-`` `[`gpu_gc`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)`(``)`\
[`c`](https://rdrr.io/r/base/c.html)`(``freed ``=`` ``res``$``freed_bytes``, released ``=`` ``res``$``released_bytes``)`\
`#>      freed   released `\
`#>    8000000 1073741824`

## How to choose

- Keep the default, `async`, unless you have a reason not to. On tables
  of real size it runs within 1-3% of the pool, and
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)
  hands its memory back. What it costs is on very small tables: with
  1,000 rows a call takes 0.007 to 0.03 ms (3-6%) longer than under the
  pool, and a join 0.11 ms (8%), while a call takes 0.1 to 1.7 ms to
  begin with. A loop of many thousands of calls on small tables, on a
  card only cuplyr uses, is the one case where `"pool"` is worth trying.
- Use `"pool"` only when cuplyr is the card’s only user. It never gives
  memory back, not even after
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md).
  Released cuplyr versions up to 0.1.1 used no resource, which is
  `"cuda"`.
- Use `"cuda"` to debug memory, since device free memory is then exactly
  what you hold. Calls are slower.
- If you share the card, stay on `async` and call
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)
  after a large job. If you can’t, set `cuplyr.release_threshold` above
  what your session holds while it works, counting live tables and
  uncollected results. Below that, every call allocates from the driver
  and runs at about the speed of `"cuda"`.
- No resource lets data bigger than the card fit. They only change how
  much is held on the side.

## Measured on this machine

Both measurements are static: nothing is timed when this vignette
builds.

### async and pool (2026-11-29)

Measured on 2026-11-29 with cuplyr 0.2.0.9000 and RAPIDS 26.10, on an
RTX 5070 (12 GB). Every configuration ran in its own fresh R process,
because cuplyr picks its memory resource once per process. The two
resources alternated in order from pair to pair (async first, then pool
first, and so on), so a drift of the machine over the run doesn’t favour
either one. Timings come from 6 processes per resource, memory from 2.
Each process’s number is the median over 15 timed batches after a
warm-up, with [`gc()`](https://rdrr.io/r/base/gc.html) before and a GPU
synchronisation after each batch. The tables give the median over
processes with the range (`[min-max]`), and the async/pool ratio is
computed within each pair, then summarised the same way. The 1,000-row
verbs were timed in turns, one batch of each verb after another, so that
drift is spread over all of them.

To repeat it, start from a checkout of the cuplyr source (the `bench/`
folder isn’t part of the installed package), with cuplyr loaded by
`pkgload`. A full run takes about 15 minutes and starts one R process at
a time. The header of `bench/memory-resource.R` lists the settings, for
example `steps` to run only the small verbs, `"cuda"` among the
`configs`, or `io = "suite"` for the heavier parquet step used below.

\
`pkgload``::`[`load_all`](https://pkgload.r-lib.org/reference/load_all.html)`(``)``                      ``# the checkout, not an installed copy`\
`MR`` ``<-`` `[`list`](https://rdrr.io/r/base/list.html)`(``out_dir ``=`` ``"memory-resource-out"``)`\
[`source`](https://rdrr.io/r/base/source.html)`(``"bench/memory-resource.R"``)``        ``# runs every step, then prints the tables`

**Small tables.** Eager verbs on a 1,000-row table with three columns,
in milliseconds per call (ratio is async/pool: above 1 means the pool is
faster):

| Verb | `async` | `pool` | async / pool |
|----|----|----|----|
| [`filter()`](https://dplyr.tidyverse.org/reference/filter.html) | 0.406 \[0.403-0.408\] | 0.388 \[0.385-0.419\] | 1.05 \[0.96-1.06\] |
| [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html) | 0.444 \[0.443-0.446\] | 0.433 \[0.430-0.475\] | 1.03 \[0.93-1.04\] |
| [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html) | 0.134 \[0.133-0.135\] | 0.127 \[0.126-0.143\] | 1.05 \[0.93-1.07\] |
| grouped [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html) | 0.447 \[0.441-0.449\] | 0.420 \[0.416-0.456\] | 1.06 \[0.97-1.08\] |
| [`select()`](https://dplyr.tidyverse.org/reference/select.html) | 0.109 \[0.107-0.111\] | 0.110 \[0.108-0.114\] | 1.00 \[0.94-1.01\] |
| [`left_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html) to a 10-row table | 1.66 \[1.66-1.68\] | 1.55 \[1.54-1.69\] | 1.08 \[0.98-1.08\] |

**Real sizes.** Lazy pipelines and eager verbs on tables of 1e6 to 2.5e7
rows, in milliseconds per call:

| Workload | `async` | `pool` | async / pool |
|----|----|----|----|
| 1e6-row lazy pipeline ([`filter()`](https://dplyr.tidyverse.org/reference/filter.html), [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html), [`group_by()`](https://dplyr.tidyverse.org/reference/group_by.html), [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html), [`collect()`](https://dplyr.tidyverse.org/reference/compute.html)) | 1.78 \[1.76-2.25\] | 1.74 \[1.71-1.83\] | 1.03 \[1.00-1.23\] |
| [`inner_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html), 1e7 rows by 1e6 keys | 37.2 \[37.2-38.0\] | 37.0 \[36.9-37.0\] | 1.01 \[1.01-1.03\] |
| [`group_by()`](https://dplyr.tidyverse.org/reference/group_by.html) and [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html), 1e7 rows into 1e5 groups | 3.07 \[3.06-3.53\] | 3.03 \[3.02-3.04\] | 1.01 \[1.01-1.16\] |
| [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html), 1e7 rows | 21.6 \[21.6-21.7\] | 21.6 \[21.6-21.7\] | 1.00 \[1.00-1.00\] |
| README workflow, 25M rows by 6 columns | 12.9 \[12.8-14.0\] | 12.8 \[12.8-12.8\] | 1.01 \[1.00-1.09\] |
| [`write_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md), 1e7 rows by 3 columns | 101 \[99.6-112\] | 101 \[99.8-102\] | 1.00 \[0.99-1.11\] |
| [`read_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md), a file of the same shape, page cache warm | 24.2 \[24.1-25.3\] | 24.1 \[24.0-24.2\] | 1.01 \[1.00-1.05\] |

**Memory.** In megabytes, for one run of each workload (two processes
per resource gave the same numbers to the megabyte). “Reserved” is what
the resource holds from the device after the run, with the tables still
held. “After
[`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)” is
the reservation once the tables are dropped and
[`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md) has
run.

| Workload | Peak in use | Reserved, `async` | Reserved, `pool` | After [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md), `async` | After [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md), `pool` |
|----|----|----|----|----|----|
| 1e6-row lazy pipeline | 63 | 67 | 1,074 | 0 | 1,074 |
| [`group_by()`](https://dplyr.tidyverse.org/reference/group_by.html) and [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html), 1e7 rows | 480 | 503 | 1,074 | 0 | 1,074 |
| [`inner_join()`](https://dplyr.tidyverse.org/reference/mutate-joins.html), 1e7 by 1e6 | 792 | 839 | 1,074 | 0 | 1,074 |
| [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html), 1e7 rows | 804 | 805 | 1,074 | 0 | 1,074 |
| [`read_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md), 1e7 rows | 633 | 705 | 1,074 | 0 | 1,074 |
| [`write_parquet_gpu()`](https://bbtheo.github.io/cuplyr/reference/read_parquet_gpu.md), 1e7 rows | 633 | 705 | 1,074 | 0 | 1,074 |
| README workflow, 25M rows | 2,500 | 2,550 | 4,295 | 0 | 4,295 |

**Fragmentation.** Twelve tables of alternating size (six of 64 MB, six
of 192 MB) are allocated, then enough filler that less than the request
is left never handed out (7.5 MB under `async`, 163 MB under `pool`).
The six 64 MB tables are dropped. That leaves 384 MB free, in the pool
as six holes of 64 MB, each between live tables (where CUDA places them
under `async` can’t be seen). Then one 192 MB table is allocated. Under
`async` the reservation was 1,544 MB before the request and 1,544 MB
after: the free memory was reused. Under `pool` it was 2,147 MB before
and 4,295 MB after: no hole could take 192 MB, so the pool doubled,
although 547 MB inside it were free.

What the tables say:

- **Small tables.** `async` takes 0.007 to 0.03 ms more per call than
  the pool on
  [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html),
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html),
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html) and
  grouped
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html),
  which is 3-6% of a call of 0.13 to 0.45 ms, and 0.11 ms (8%) more on
  the join.
  [`select()`](https://dplyr.tidyverse.org/reference/select.html) copies
  no data and ties. The ratios in the table are medians over six pairs;
  a range that reaches below 1 comes from a single pair in which the
  pool’s process was slower than its other five. The same ratios hold
  with libcudf’s stream-pool switch on or off (last bullet).
- **Real sizes.** From 1e6 rows up `async` was slower than the pool in
  all six pairs on five of the seven workloads, by 0.5-3% in the median
  pair (the pipeline 3%, group-by 1.5%, the join, the README workflow
  and the parquet read under 1%);
  [`arrange()`](https://dplyr.tidyverse.org/reference/arrange.html) and
  the parquet write tied. The gap is consistent but far below the 5%
  that would have made the pool the better default. A call takes 1.8 to
  100 ms here, so 0.01 to 0.1 ms of allocation cost hardly shows.
- **Reservation.** Both resources start with a reservation of 1 GiB
  (`cuplyr.pool_initial`). The `async` numbers are after
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)
  trimmed that initial reservation, so they show what a workload needed:
  its peak plus up to about 70 MB. The pool keeps its first 1 GiB for
  the whole session and grows by doubling when a workload needs more:
  the README workflow, with a peak of 2.5 GB, took it to 4.3 GB.
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md) gave
  back everything `async` held and nothing of the pool.
- **Fragmentation.** In this one deliberate pattern the pool took 2.1 GB
  more from the device to place a 192 MB table and `async` took nothing.
  It shows that the pool can grow while memory is free, not how often
  that happens.
- **Streams.** cuplyr sets `LIBCUDF_USE_DEBUG_STREAM_POOL` when it
  loads, so that libcudf runs parquet IO on the default stream instead
  of forking streams. On RAPIDS 25.12, which cuplyr no longer supports,
  a probe without the switch had found `async` verbs 1-8% slower after
  cuplyr’s main parquet test file (`test-io-parquet.R`) than before it.
  With RAPIDS 26.10 the six verbs were timed fresh and again after
  parquet IO in each process, with the switch on (the default) and off,
  in the same pairs of processes. After one write and one read of 1e6
  rows no verb’s median moved by more than about 1%, under either
  resource, switch on or off. The heavier step was cuplyr’s parquet test
  files, run in the process (106 tests, which take it from 6 to 16
  threads whichever way the switch is set; 4 pairs). With the switch
  off, as in the older probe, `async` verbs were then 4-5% slower than
  fresh ([`select()`](https://dplyr.tidyverse.org/reference/select.html)
  2%). With it on they were 2-4% slower
  ([`select()`](https://dplyr.tidyverse.org/reference/select.html) 1%),
  and the pool’s verbs 2-3%
  ([`select()`](https://dplyr.tidyverse.org/reference/select.html) 0%),
  so most of that rise doesn’t come from forked streams. Whether it is
  new in 26.10 or comes from the heavier step (the older probe ran only
  `test-io-parquet.R`) this measurement can’t tell. What the switch
  itself is worth is the quotient of the two settings’ slowdowns within
  a pair: turning it off cost `async` a further 0.5-1.5% in the median
  pair (single pairs from 3% faster to 3% slower) and the pool 0-1%. In
  every pair the processes with the switch on ran before those with it
  off, so this small difference is also tied to run order. cuplyr keeps
  setting the switch.

### async, pool and cuda (2026-10-23)

The first measurement, taken on 2026-10-23 with cuplyr 0.1.1.9000 on the
same card and RAPIDS 25.12, which cuplyr no longer supports. It also
covers `cuda` and a release threshold of 0. Each number is the median of
3 fresh R processes per configuration.

The columns are `async` as shipped, `async` with
`cuplyr.release_threshold = 0`, `pool`, and `cuda`. Per-call time is the
median over batches of calls after warm-up, with a GPU synchronisation
at the end of each batch.

- Small eager mutate: `mutate(z = x * 2 + y)` on an eager 1000-row
  table.
- 1e6-row lazy pipeline:
  [`filter()`](https://dplyr.tidyverse.org/reference/filter.html),
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html),
  [`group_by()`](https://dplyr.tidyverse.org/reference/group_by.html),
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html)
  and [`collect()`](https://dplyr.tidyverse.org/reference/compute.html)
  on a lazy 1e6-row table.
- 25M-row workflow: the README benchmark
  ([`filter()`](https://dplyr.tidyverse.org/reference/filter.html),
  [`mutate()`](https://dplyr.tidyverse.org/reference/mutate.html),
  [`group_by()`](https://dplyr.tidyverse.org/reference/group_by.html),
  [`summarise()`](https://dplyr.tidyverse.org/reference/summarise.html),
  [`collect()`](https://dplyr.tidyverse.org/reference/compute.html)) on
  a lazy table of 25 million rows and 6 columns, about 1 GB on the GPU.

Held memory is extra device memory in use compared with a starting point
taken after
[`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md) and
before the table exists. “After gc + sync” means after dropping the
table, running [`gc()`](https://rdrr.io/r/base/gc.html) and
synchronising. The last row is `pool_bytes` after the 1 GB run’s
[`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md).

| Measurement | `async` | `async`, `release_threshold = 0` | `pool` | `cuda` |
|----|----|----|----|----|
| Small eager mutate (ms per call) | 0.85 | 0.86 | 0.84 | 0.87 |
| 1e6-row lazy pipeline (ms per call) | 3.3 | 3.5 | 3.3 | 4.1 |
| 25M-row workflow (ms per call) | 14.3 | 19.0 | 14.3 | 18.0 |
| 1 GB table dropped, extra memory held after gc + sync (GB) | 1.01 | 0.00 | 0.00 | 0.00 |
| 1 GB table, after [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md) (GB) | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 GB table dropped, extra memory held after gc + sync (GB) | 3.02 | 0.00 | 4.29 | 0.00 |
| 3 GB table, after [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md) (GB) | 0.00 | 0.00 | 4.29 | 0.00 |
| Held by the resource after [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md), 1 GB run (GB) | 0.00 | 0.00 | 4.29 | n/a (no resource) |

- Default `async` and `pool` were within 1% of each other on the small
  mutate (0.85 and 0.84 ms) and tied on the two larger workloads; three
  processes can’t resolve the 3-6% (8% on the join,
  [`select()`](https://dplyr.tidyverse.org/reference/select.html) tying)
  that the newer measurement above finds on small tables. Plain `cuda`
  is slower at 1e6 rows (4.1 ms) and about 25% slower on the 25M-row
  workflow (18.0 ms).
- `async` with `release_threshold = 0` keeps nothing after a
  synchronisation, but every call allocates from the driver again. The
  25M-row workflow takes 19.0 ms, about a third slower than the default.
- Default `async` keeps a dropped table cached (1.01 and 3.02 GB) until
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)
  returns all of it.
- `pool` ran its measurements in order in one process, and the 25M-row
  workflow had already grown the pool to 4.29 GB. The 1 GB table fit
  inside that. The 3 GB table grew the pool by another 4.29 GB, since it
  grows in large steps, and the pool kept it even after
  [`gpu_gc()`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md).
- `cuda` gets memory back as soon as R collects the table.

To repeat the measurement, run the code below once per configuration,
each in a fresh session started with `CUPLYR_MEMORY_RESOURCE=async`,
`CUPLYR_MEMORY_RESOURCE=async CUPLYR_RELEASE_THRESHOLD=0`,
`CUPLYR_MEMORY_RESOURCE=pool`, or `CUPLYR_MEMORY_POOL=0`, and take the
median of a few runs.

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`cuplyr`](https://github.com/bbtheo/cuplyr)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dplyr`](https://dplyr.tidyverse.org)`)`\
\
`` # Median seconds per call over `samples` batches of `reps` calls. ``\
`per_call`` ``<-`` ``function``(``fn``, ``reps``, ``samples`` ``=`` ``15``, ``warmup`` ``=`` ``5``)`` ``{`\
`  ``for`` ``(``i`` ``in`` `[`seq_len`](https://rdrr.io/r/base/seq.html)`(``warmup``)``)`` ``fn``(``)`\
`  `[`gpu_sync`](https://bbtheo.github.io/cuplyr/reference/gpu_sync.md)`(``)`\
`  ``t`` ``<-`` `[`vapply`](https://rdrr.io/r/base/lapply.html)`(`[`seq_len`](https://rdrr.io/r/base/seq.html)`(``samples``)``, ``function``(``i``)`` ``{`\
`    `[`gc`](https://rdrr.io/r/base/gc.html)`(``verbose ``=`` ``FALSE``)`\
`    ``t0`` ``<-`` `[`proc.time`](https://rdrr.io/r/base/proc.time.html)`(``)``[[``"elapsed"``]``]`\
`    ``for`` ``(``j`` ``in`` `[`seq_len`](https://rdrr.io/r/base/seq.html)`(``reps``)``)`` ``fn``(``)`\
`    `[`gpu_sync`](https://bbtheo.github.io/cuplyr/reference/gpu_sync.md)`(``)`\
`    ``(`[`proc.time`](https://rdrr.io/r/base/proc.time.html)`(``)``[[``"elapsed"``]``]`` ``-`` ``t0``)`` ``/`` ``reps`\
`  ``}``, `[`numeric`](https://rdrr.io/r/base/numeric.html)`(``1``)``)`\
`  `[`median`](https://rdrr.io/r/stats/median.html)`(``t``)`\
`}`\
\
`small`` ``<-`` `[`tbl_gpu`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md)`(`[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(``x ``=`` `[`runif`](https://rdrr.io/r/stats/Uniform.html)`(``1000``)``, y ``=`` `[`runif`](https://rdrr.io/r/stats/Uniform.html)`(``1000``)``)``, lazy ``=`` ``FALSE``)`\
`1e3`` ``*`` ``per_call``(``function``(``)`` `[`mutate`](https://dplyr.tidyverse.org/reference/mutate.html)`(``small``, z ``=`` ``x`` ``*`` ``2`` ``+`` ``y``)``, reps ``=`` ``200``)`\
\
`big`` ``<-`` `[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(``x ``=`` `[`runif`](https://rdrr.io/r/stats/Uniform.html)`(``1e6``)``, y ``=`` `[`runif`](https://rdrr.io/r/stats/Uniform.html)`(``1e6``)``, k ``=`` `[`sample.int`](https://rdrr.io/r/base/sample.html)`(``100L``, ``1e6``, ``TRUE``)``)`\
`lz`` ``<-`` `[`tbl_gpu`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md)`(``big``, lazy ``=`` ``TRUE``)`\
`1e3`` ``*`` ``per_call``(``function``(``)`` ``{`\
`  ``lz`` ``|>`` `[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``x`` ``>`` ``0.1``)`` ``|>`` `[`mutate`](https://dplyr.tidyverse.org/reference/mutate.html)`(``z ``=`` ``x`` ``*`` ``y``)`` ``|>`\
`    `[`group_by`](https://dplyr.tidyverse.org/reference/group_by.html)`(``k``)`` ``|>`` `[`summarise`](https://dplyr.tidyverse.org/reference/summarise.html)`(``s ``=`` `[`sum`](https://rdrr.io/r/base/sum.html)`(``z``)``)`` ``|>`` `[`collect`](https://dplyr.tidyverse.org/reference/compute.html)`(``)`\
`}``, reps ``=`` ``10``)`\
[`rm`](https://rdrr.io/r/base/rm.html)`(``small``, ``lz``, ``big``)`\
\
`# README-scale workflow: 25M rows x 6 columns (about 1 GB on the GPU).`\
`n`` ``<-`` ``25e6`\
`taxi`` ``<-`` `[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(`\
`  VendorID ``=`` `[`sample`](https://rdrr.io/r/base/sample.html)`(``1``:``4``, ``n``, replace ``=`` ``TRUE``)``,`\
`  payment_type ``=`` `[`sample`](https://rdrr.io/r/base/sample.html)`(``1``:``5``, ``n``, replace ``=`` ``TRUE``)``,`\
`  fare_amount ``=`` `[`pmax`](https://rdrr.io/r/base/Extremes.html)`(``2.5``, `[`rnorm`](https://rdrr.io/r/stats/Normal.html)`(``n``, mean ``=`` ``13``, sd ``=`` ``10``)``)``,`\
`  tip_amount ``=`` `[`pmax`](https://rdrr.io/r/base/Extremes.html)`(``0``, `[`rnorm`](https://rdrr.io/r/stats/Normal.html)`(``n``, mean ``=`` ``2.5``, sd ``=`` ``3``)``)``,`\
`  tolls_amount ``=`` `[`runif`](https://rdrr.io/r/stats/Uniform.html)`(``n``, ``0``, ``15``)``,`\
`  trip_distance ``=`` `[`pmax`](https://rdrr.io/r/base/Extremes.html)`(``0.1``, `[`rexp`](https://rdrr.io/r/stats/Exponential.html)`(``n``, rate ``=`` ``0.3``)``)``)`\
`tg`` ``<-`` `[`tbl_gpu`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md)`(``taxi``, lazy ``=`` ``TRUE``)`\
[`rm`](https://rdrr.io/r/base/rm.html)`(``taxi``)``; `[`gc`](https://rdrr.io/r/base/gc.html)`(``)`\
`1e3`` ``*`` ``per_call``(``function``(``)`` ``{`\
`  ``tg`` ``|>`` `[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``fare_amount`` ``>`` ``0``, ``trip_distance`` ``>`` ``0``)`` ``|>`\
`    `[`mutate`](https://dplyr.tidyverse.org/reference/mutate.html)`(``fare_per_mile ``=`` ``fare_amount`` ``/`` ``trip_distance``)`` ``|>`\
`    `[`group_by`](https://dplyr.tidyverse.org/reference/group_by.html)`(``VendorID``, ``payment_type``)`` ``|>`\
`    `[`summarise`](https://dplyr.tidyverse.org/reference/summarise.html)`(``avg_fare_per_mile ``=`` `[`mean`](https://rdrr.io/r/base/mean.html)`(``fare_per_mile``)``,`\
`              avg_tip ``=`` `[`mean`](https://rdrr.io/r/base/mean.html)`(``tip_amount``)``, .groups ``=`` ``"drop"``)`` ``|>`\
`    `[`collect`](https://dplyr.tidyverse.org/reference/compute.html)`(``)`\
`}``, reps ``=`` ``3``, samples ``=`` ``9``, warmup ``=`` ``2``)`\
[`rm`](https://rdrr.io/r/base/rm.html)`(``tg``)`\
\
`# Held memory for a table of n doubles (1.25e8 = 1 GB, 3.75e8 = 3 GB).`\
`held`` ``<-`` ``function``(``n``)`` ``{`\
`  ``host`` ``<-`` `[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(``a ``=`` `[`runif`](https://rdrr.io/r/stats/Uniform.html)`(``n``)``)`\
`  `[`gpu_gc`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)`(``)`\
`  ``free0`` ``<-`` `[`gpu_memory_state`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_state.md)`(``)``$``free_bytes``   ``# the starting point`\
`  ``g`` ``<-`` `[`tbl_gpu`](https://bbtheo.github.io/cuplyr/reference/tbl_gpu.md)`(``host``, lazy ``=`` ``FALSE``)`\
`  `[`gpu_sync`](https://bbtheo.github.io/cuplyr/reference/gpu_sync.md)`(``)`\
`  `[`rm`](https://rdrr.io/r/base/rm.html)`(``g``)``; `[`gc`](https://rdrr.io/r/base/gc.html)`(``)``; `[`gc`](https://rdrr.io/r/base/gc.html)`(``)`\
`  `[`gpu_sync`](https://bbtheo.github.io/cuplyr/reference/gpu_sync.md)`(``)`\
`  ``after_gc_sync`` ``<-`` ``free0`` ``-`` `[`gpu_memory_state`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_state.md)`(``)``$``free_bytes`\
`  `[`gpu_gc`](https://bbtheo.github.io/cuplyr/reference/gpu_gc.md)`(``)`\
`  ``s`` ``<-`` `[`gpu_memory_state`](https://bbtheo.github.io/cuplyr/reference/gpu_memory_state.md)`(``)`\
`  ``after_gpu_gc`` ``<-`` ``free0`` ``-`` ``s``$``free_bytes`\
`  `[`c`](https://rdrr.io/r/base/c.html)`(``after_gc_sync ``=`` ``after_gc_sync``, after_gpu_gc ``=`` ``after_gpu_gc``,`\
`    pool_bytes ``=`` ``s``$``pool_bytes``)`` ``/`` ``1e9`\
`}`\
`held``(``1.25e8``)`\
`held``(``3.75e8``)`
