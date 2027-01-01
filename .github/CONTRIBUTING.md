# Contributing to cuplyr

cuplyr runs dplyr pipelines on an NVIDIA GPU through libcudf. The aim is that
any dplyr pipeline gives the same answer on a GPU table as on a data frame.
Bug reports, feature ideas, documentation fixes and code are all welcome.

## How work moves

1. Every bug and feature starts as a [GitHub issue](https://github.com/bbtheo/cuplyr/issues).
   The issue is where the approach gets discussed and agreed. Issues are
   ordered on the [roadmap board](#the-roadmap-board).
2. Every change lands through a pull request that links its issue with
   `Fixes #123`. The maintainer and coding agents work this way too.
3. A maintainer runs [the merge gate](#the-merge-gate) on the pull request
   and posts the result as a comment.
4. A passing pull request is squash-merged, so the default branch gets one
   commit per pull request.

Typos and small documentation fixes can skip the issue. Open the pull
request directly.

## The roadmap board

The [roadmap board](https://github.com/users/bbtheo/projects/1) shows every
open issue in priority order: the top of the list is worked on first. Each
issue has a status:

| Status | Meaning |
|---|---|
| Proposed | A report or an idea. Discussion is welcome; nothing is agreed yet. |
| Approved | Agreed and ready to pick up, with the approach in the issue. |
| In progress | Someone is working on it. Its pull request, if there is one yet, is a draft. |
| In review | The pull request is ready for review. |
| Done | Merged. |
| Not planned | Decided against; the issue says why. |

New issues start as Proposed. A maintainer moves an issue to Approved once
the problem and the approach are clear, and sets the order.

The `tbd` label marks an open question: a design choice, a trade-off, or
whether a difference from dplyr is worth fixing. The question is in the
issue's comments. If you have a view or a use case, say so there; that is
one of the most useful things an outside contributor can do.

To pick up an issue, choose one that is Approved, ideally labelled
`good first issue ❤️` or `help wanted ❤️`, and comment that you are taking
it. A maintainer moves it to In progress so nobody else starts the same work.

## Scope

In scope:

- dplyr verbs, helpers and arguments, with dplyr's semantics. A result that
  differs from dplyr is a bug.
- GPU code for verbs that use the CPU fallback today. The fallback stays as
  the safety net.
- Reading and writing data on the GPU, memory management, and the lazy
  optimizer.
- Installation and packaging.
- Column classes beyond the basic types (`ts`, `difftime`, `hms`, `IDate`,
  `POSIXlt` and others). Today an upload raises
  `cuplyr_error_unsupported_class`; the aim is that they work, natively where
  a GPU type fits and through the CPU route otherwise.

Out of scope for now:

- General lubridate parity. The date parts (`year()`, `month()`, `hour()` and
  so on; those of a POSIXct in zones equivalent to UTC) and fixed-unit
  `floor_date()`, `ceiling_date()` and `round_date()` run on the GPU, the rest
  through the CPU fallback.
- Multi-GPU execution.
- A GPU version of `do()`. `do()` works on a GPU table through the CPU
  fallback and stays there: it is superseded in dplyr, and it runs arbitrary
  R code on each group's data frame.

Something outside this list can still come in. Open an issue and make the
case. Changing the scope means a pull request against this section.

### Known differences from dplyr

These differences are deliberate, not bugs:

- A `Date` with a fractional day is floored at upload, with a
  `cuplyr_warning_fractional_date` warning.
- Duplicated column names are allowed only on ungrouped tables.
- Without the bit64 package an `integer64` column collects as a double, with a
  warning when a value is past 2^53. On the GPU it is exact.

## Reporting a bug

Open an issue with the template. A good report has:

- a small example that builds its own data, ideally made with
  `reprex::reprex()`
- what you expected, which is usually what dplyr returns for a data frame
- the output of `cuplyr::diagnostics()`

If you know, say whether the problem shows on eager tables, lazy tables or
both.

## Proposing a feature

Open an issue and show the code you want to work. Wait until a maintainer
agrees on the approach before you write a large pull request.

Issues labelled `help wanted ❤️` are agreed and open to anyone. Comment on the
issue before you start so two people don't do the same work (see
[the roadmap board](#the-roadmap-board)).

## Pull requests

- Fork the repository and branch from the default branch. Name the branch
  after the issue, for example `142-slice-sample-weights`.
- Keep one topic per pull request. A feature plus an unrelated refactor is
  two pull requests.
- Put `Fixes #123` in the description.
- Open the pull request as a draft early if you like, so others can see the
  approach and comment before it is finished. Mark it ready for review when
  it is done; the merge gate doesn't run on drafts.
- Add an entry to `NEWS.md` under "development version" for anything a user
  can see. Write one to three sentences (a test allows 90 words): the function
  name first, what the user can now do, and the issue number last, as in
  `(#123)`. Limits and rare cases go on the help page. Related changes share
  an entry, so first look for one in the section that you can extend. Leave
  out the fix of a fault that no release had.
- Don't change the version in `DESCRIPTION`. Only release pull requests do.
- Give the pull request a conventional-commit title (`feat: ...`, `fix: ...`,
  `perf: ...`, `docs: ...`, `test: ...`, `refactor: ...`). The title becomes
  the squashed commit's subject.
- Fix review comments with new commits. Don't force-push once a review has
  started.

### The merge gate

Most tests need a CUDA GPU, and GitHub's free runners have none. A
maintainer runs the gate on a workstation GPU instead, against your branch
merged into the current default branch. All five parts must pass:

| Part | What it checks | Run it yourself |
|---|---|---|
| Deprecations | The C++ compiles with deprecated declarations as errors (no GPU needed) | `tools/check-deprecations` |
| RAPIDS 26.02 build | The C++ compiles against the minimum supported release, in the `rapids2602` environment (no GPU needed; it runs at the same time as the deprecation check, and only a compile error fails) | `tools/check-deprecations --env rapids2602 --compile-only` |
| Test suite | Every testthat file, no failures or errors, and no test that passed on the default branch now skipped or gone (a per-test record of the suite). It runs in parallel shards (see below) | `pixi run test` |
| Performance | No benchmark is more than 1.5x slower than the recorded baseline, and every benchmark in the baseline ran (a skipped one fails) | `pixi run perf` |
| dplyr conformance | dplyr's own test suite, run against GPU tables. A test that passes today must still pass | `pixi run conformance` |

The gate also needs the pull request's other checks (the `R-CMD-check` runs
below) to be done and green before the maintainer merges; a check that is still
running is waited for.

The performance baseline comes from the maintainer's GPU and is not in the
repository. `pixi run perf` reads it from `scratchpad/perf_baseline.json` in
your checkout and, without it, fails every benchmark. If you have none, say
so in the pull request and a maintainer runs perf for you. A benchmark you
rename or remove in `tests/testthat/test-perf-regression.R` needs nothing
more: the gate lists it as retired and its baseline entry is dropped after the
merge. If the gate fails, the maintainer posts the failing tests or benchmarks
on the pull request.

Every pull request, drafts included, also runs `R CMD check --as-cran` on
GitHub Actions: Linux with R release and R devel, and macOS, with no GPU,
nothing native installed and the network cut off. An error, a warning or a note
beyond the two the package is known to have fails the run. These runs skip the
PDF manual and the parts of CRAN's incoming check that need the network, so run
`urlchecker::url_check()` before a release.

`tools/check --no-gpu --as-cran` is the closest local equivalent. It differs in
four ways:

- the network is on;
- a warning or a new note doesn't fail it (judge the log with
  `Rscript .github/scripts/check-log.R <dir>/cuplyr.Rcheck/00check.log`);
- Suggests packages may be missing, where CI insists on them on R release;
- tests that call `skip_on_cran()` are skipped, where CI runs them.

You can contribute without a GPU. Say so in the pull request and a maintainer
runs the tests for you. This takes longer.

### How the suite runs

The full suite takes about 52 minutes in one R process, so `pixi run test`
splits it over several that run at once under the same GPU lock. It still takes
25 to 30 minutes: run it in the background.

- **Shards.** The test files are dealt out by how long they took last time
  (`tools/test-durations.tsv`), so the same commit always gets the same split.
  The default is 3 shards, or a third of the cores when that is fewer. Set it
  with `--shards N` or `CUPLYR_TEST_SHARDS=N`. `--shards 1` runs everything in
  one process: use it to see whether a failure comes from running in parallel.
- **Serial files.** Files on `tools/test-serial.txt` run afterwards, each alone
  in a fresh process. A file belongs there when its result depends on what else
  is running: it asserts a wall-clock time or an amount of GPU memory, needs
  gigabytes free, or reads the memory-resource configuration of its process.
  So does a file that gives libcudf damaged files: that can cost the process its
  GPU, and every later test with it. Add it with a comment saying why. A file that passes only in a particular
  order has a bug to fix instead.
- **Memory.** The parallel shards use a smaller memory pool than a normal
  session. Only the serial files run under the configuration users get. A test
  in a shard that skips for lack of GPU memory is reported as an error: move
  the file to the serial list or free the GPU.
- **The `sorted0` shard.** Some routes run only on large sorted tables. The
  files that compare with dplyr, and the fuzzer, therefore run a second time
  with those row thresholds at 0. Rows are named `<file>@sorted0`, and
  `tools/test-file --sorted0` runs this shard or the files you name. A test
  that fails only there has found a bug. A file that legitimately differs at 0
  goes on `tools/test-sorted0-exclude.txt` with a reason.
- **One build.** The library is compiled once, before anything starts. The run
  reports an error if `inst/binding/cuplyr.so` changes while it goes.
- **Output.** The run prints each file as it starts, then each process's
  output, the slowest files, a `PEAK:` line with GPU and host memory (about
  5 GiB of GPU memory and 8 GiB of host memory with the defaults) and a
  `RESULT:` line. If a shard crashes, or runs for more than an hour
  (`CUPLYR_TEST_CHILD_TIMEOUT`, in seconds), its unfinished files get an
  `error` row. The `--out` table has the time of every file and test.

To refresh the durations after the suite has changed a lot, run
`pixi run test --shards 1 --record-durations tools/test-durations.tsv` on a
quiet machine and commit the result.

## Developer setup

You need Linux, an NVIDIA GPU with compute capability 7.5 (Turing) or newer,
[pixi](https://pixi.prefix.dev/), and R with the packages listed in
`DESCRIPTION`, Suggests included, plus roxygen2 for `pixi run document`.

pixi installs the libraries, not R: RAPIDS libcudf, the CUDA 13 build tools
(`nvcc` and the headers) and pandoc go into the project directory, and every
task uses the `R` on your `PATH`. You don't need a system CUDA toolkit. When
`CUDA_HOME` is set, `inst/binding/configure` uses that toolkit instead (12.2 or
newer; RAPIDS 26.x is tested with CUDA 13). The default pixi environment is
RAPIDS 26.10, the series cuplyr is developed, tested and gated on.

```bash
curl -fsSL https://pixi.sh/install.sh | bash   # once
git clone https://github.com/<you>/cuplyr.git
cd cuplyr
pixi run build-dll                              # compile the C++ in place
tools/r 'check_deps()'                          # confirm the GPU and libraries are found
```

Daily commands:

| Task | Command |
|---|---|
| Compile after a C++ change | `pixi run build-dll` |
| Run one or more test files | `pixi run test-file tests/testthat/test-filter.R` |
| Run the full suite, in parallel shards | `pixi run test` (`--shards N` or `CUPLYR_TEST_SHARDS=N` sets the count) |
| Regenerate `NAMESPACE`, `man/` and the Rcpp exports | `pixi run document` |
| Start R with the RAPIDS libraries | `pixi run r`, then `pkgload::load_all()` |
| Build the pkgdown site into `docs/` | `pixi run pkgdown` |

### Checking against RAPIDS 26.02

cuplyr supports RAPIDS 26.02 and later, with 26.02 as the minimum. A second
pixi environment, `rapids2602`, pins that series. Run any task in it by name:

```bash
pixi run -e rapids2602 test-file tests/testthat/test-filter.R
pixi run -e rapids2602 conformance
```

or select it for one command with `CUPLYR_PIXI_ENV=rapids2602 tools/conformance`.
A worktree can pin it in an untracked `.cuplyr-env` file (`KEY=VALUE` lines),
which the other two ways override. The tools rebuild the C++ when the active
RAPIDS changes, so you can switch back and forth in one checkout.

The merge gate compiles the sources against 26.02 as well, so a change that only
builds on 26.10 fails it:

```bash
tools/check-deprecations --env rapids2602 --compile-only
```

It prints `build: PASS (...)` or `build: FAIL (...)` with the compiler errors
(`error:` and `fatal error:` lines), which the gate also posts. `--env` activates
that environment even from inside another one. It installs nothing: if the
environment is missing (no `.pixi/envs/rapids2602` next to the main `pixi.toml`)
it fails and says so before it compiles anything, and you run
`pixi install -e rapids2602` in the main checkout first. An environment
that is out of date with `pixi.lock` is updated by pixi when it is activated, so
the first run after a lock change can download packages. `--compile-only` leaves
out `-Werror=deprecated-declarations`: a declaration deprecated on 26.02 is
either deprecated or gone on 26.10 (the 26.10 check catches it), or its
replacement exists only on 26.10 and `cuplyr_compat.hpp` calls it on 26.02 on
purpose.

The test commands load the package from the source tree with
`pkgload::load_all()`, so you don't need to install it. They also take a file
lock so two runs never share the GPU. The memory tests need that to stay
stable.

cuplyr itself is pure R. Its C++ is the *binding*, a separate library built from
`inst/binding/` as `inst/binding/cuplyr.so`, which the package loads at the
first GPU call. The `tools/` scripts point the package at your worktree's own
build (`CUPLYR_BINDING`), and `load_all()` finds the same file without the
variable.

`pixi run install` builds the binding and installs the package, with the
library in it, for the `R` on your `PATH`. Use it to try cuplyr as a user would.

`.claude/reference/architecture.md` explains how the code works: the AST and
optimizer, joins, factors and the libcudf calls to be careful with. Read it
before a larger change.

### Deprecated libcudf and RMM calls

RAPIDS deprecates APIs a release or two before it removes them.
`tools/check-deprecations` compiles a fresh copy of the C++ with every call to a
deprecated declaration as an error, and lists all of them. It needs no GPU and
writes nothing into your checkout. The merge gate runs it first, together with
the 26.02 compile above. Run it on either series:

```bash
tools/check-deprecations
CUPLYR_PIXI_ENV=rapids2602 tools/check-deprecations
```

- Port the call. When 26.02 lacks the replacement, add a wrapper to
  `inst/binding/src/cuplyr_compat.hpp`. Never silence a deprecation: a test
  fails on a `#pragma GCC diagnostic ignored` or a `-Wno-deprecated`.
- The check covers every non-system header, so a deprecation in R, Rcpp or CUDA
  fails it too.
- A deprecated *header* is listed but doesn't fail the check. Whoever moves
  cuplyr to a new RAPIDS release should read that list.
- An ordinary build has the switch off, so a new RAPIDS release never breaks it.
  `CUPLYR_WERROR_DEPRECATED=1` turns it on when `inst/binding/configure` runs.

## Code guidelines

### Exports

Never edit `NAMESPACE` or the generated binding files by hand. Add roxygen tags
(`@export`, `@importFrom`) and run `pixi run document`. It also regenerates
`inst/binding/src/RcppExports.cpp`, `R/native.R` (the R wrappers),
`inst/native-symbols.tsv` (the routines the package expects from the binding)
`inst/binding-source.sha256` (a hash of `inst/binding/`) and
`inst/binding/src/source_hash.cpp` (that hash, compiled into the binding, so a
stale build is refused at load; the hash leaves it out). Run it after every
C++ change and commit what it regenerates: a test compares the hash with the
sources.

### Tests

- Tests use testthat, edition 3. Every GPU test starts with `skip_if_no_gpu()`.
- Compare against real dplyr with `expect_same_as_dplyr()` and
  `expect_same_as_dplyr_lazy()` from `tests/testthat/helper-oracle.R`. Cover
  eager and lazy tables.
- Pass `arrange_by =` only where dplyr itself leaves the row order undefined.
- A bug fix starts with a test that fails. If the test passes before the fix,
  the bug isn't understood yet.

```r
test_that("filter() keeps rows where the condition is TRUE", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, NA, 3), g = c("a", "b", "a"))
  expect_same_as_dplyr(df, function(d) dplyr::filter(d, x > 1))
})
```

### Style

Follow the [tidyverse style guide](https://style.tidyverse.org) for R, and
match the surrounding code for C++. Signal errors with `cli::cli_abort()` and
a class that starts with `cuplyr_error_`.

## AI-assisted contributions

Claude Code agents write most of cuplyr's code. The maintainer directs and
reviews them, and their commits carry a `Co-Authored-By` trailer. You may use
AI tools too, on these terms:

- Say so in the pull request, using the line in the template.
- Read every changed line and be able to explain and debug it. If you can't
  answer review questions, the pull request gets closed.
- Tests still come first. Generated code without oracle tests against dplyr
  won't be reviewed.
- Don't post generated text as issue comments or reviews without reading it.

`AGENTS.md` holds the rules that agents working in this repository follow.

## Releases

The default branch always carries a development version ending in `.9000`.
A release is a pull request that sets the version in `DESCRIPTION` and tidies
`NEWS.md`. After the merge, the maintainer:

- tags the commit
- publishes a GitHub release from the NEWS section
- publishes the [website](#website)
- returns the version to `.9000`

Release notes name the RAPIDS version the release was built and tested
against. Before a release, run the dplyr conformance suite on the minimum
supported RAPIDS too (`pixi run -e rapids2602 conformance`, see
[Checking against RAPIDS 26.02](#checking-against-rapids-2602)), and run
`tools/vignettes-knit --check` on the GPU to see that the shipped vignettes
match a fresh knit.

## Website

The site at <https://bbtheo.github.io/cuplyr/> is built with pkgdown and
served by GitHub Pages from the `gh-pages` branch. The vignettes and
reference examples run on the GPU, so GitHub's runners can't build it. The
maintainer builds it locally and pushes the result.

- `pixi run pkgdown` builds the site into `docs/` from the current checkout.
  Open `docs/index.html` to check it. `docs/` is not committed.
- `pixi run site-publish` builds the site from `main` and replaces the
  contents of `gh-pages` with it. It refuses to run on a dirty checkout or on
  any commit other than `origin/main`.

The maintainer publishes the site at every release, and after any merge
that changes user-facing docs such as the vignettes, the README or the
documentation of exported functions.

## Code of conduct

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).

## Project structure

```
cuplyr/
├── R/               # R code (dplyr verbs, AST, optimizer)
├── inst/binding/    # The C++ binding (Rcpp bindings to libcudf), built separately
│   ├── src/         #   its sources
│   ├── configure    #   detects CUDA and libcudf, writes src/Makevars
│   └── Makefile     #   builds cuplyr.so
├── tests/testthat/  # Test suite, including the oracle helpers
├── tools/           # Wrappers for builds, tests, the perf and conformance gates
├── vignettes/       # Long-form documentation
├── man/             # Generated docs (don't edit directly)
├── pixi.toml        # Dependencies and tasks
└── DESCRIPTION      # R package metadata
```
