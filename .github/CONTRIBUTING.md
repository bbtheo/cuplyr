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

- General lubridate parity. lubridate functions run through the CPU fallback,
  apart from fixed-unit `floor_date()`, `ceiling_date()` and `round_date()`.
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
- `integer64` columns are stored as doubles and lose precision above 2^53,
  with a warning.
- GPU math (`sqrt()`, `log()`, `log2()`, `log10()` of a negative number,
  `sin()`, `cos()`, `tan()` of an infinite one, ...) gives `NaN` without base
  R's "NaNs produced" warning: finding the values would take another pass over
  the data, which costs more than the math. To check, count them with
  `summarise(n_nan = sum(is.nan(y)))` or list the rows with
  `filter(is.nan(y))`. A constant computed in R (`x * sqrt(-1)`) does warn, like
  dplyr (in `slice_min()` and `slice_max()` with dplyr's bare warning).
- An integer overflow found on the GPU (`+`, `-`, `*`, or a `cumsum()`) gives
  base R's plain warning, once per call or executed step, without dplyr's
  "In argument:" and "In group" lines or its count per expression and group.
- The "Caused by warning in" line of a constant that is the argument of a
  function dplyr evaluates itself (`lag(n = )`, `ntile(n = )`, `nth(n = )`,
  `between()`, `%in%`) can name another call than dplyr's, or none ("Caused by
  warning:"): dplyr names where its own code forces the argument, which the
  parser can't know. The header, the argument and the message are dplyr's.
- A value cuplyr computes while it plans the call, not while it evaluates the
  expression, warns with base R's bare warning, without dplyr's "In argument:"
  lines: a variable bound to a function argument that nothing has evaluated
  yet (R forces it once, when the call is planned), and the `.fns`, `.names`
  and `...` arguments of `across()`, `if_any()` and `if_all()`. The warning of
  such an argument is raised once, when the verb call ends (the fold, probe or
  read that forced it runs again, when the call is pure, to tell the
  argument's warning from the call's own; `options(warn = 2)` makes it an
  error, as in dplyr). It is lost only when the argument is passed to a
  function that is not known to be pure (`my_f(v)`) in a call that is
  evaluated once here and then runs in dplyr: dplyr finds the argument
  already evaluated. Such a call is never evaluated twice.
- A grouped or `.by` `slice()` whose index warns (`slice(g, as.integer("a"))`)
  warns once; dplyr warns once per group. An ungrouped `slice()` warns as dplyr
  does.
- `summarise()`'s regrouping message has dplyr's words, class and line
  wrapping, but no colour, and the help link is written out ("per-operation
  grouping (`?dplyr::dplyr_by`)"), as dplyr prints it on a console without
  colours or hyperlinks. It is built once per grouping, not on every call.
- `dplyr::last_dplyr_warnings()` does not list the warnings a GPU verb raised:
  dplyr keeps them in an internal store.
- A lazy table warns when its plan runs, once per plan: printing it and then
  collecting it warns once. A table built on it (a new step) runs those steps
  again and warns again, and so does the same pipeline written again. A run
  whose warning was made an error (`options(warn = 2)`) or cut short by an
  exiting handler (`tryCatch(warning = )`) does not count: the next run warns.
- A call that runs on the CPU after a constant it folded has warned (the value
  is handed to dplyr instead of being computed again) can raise that warning
  and dplyr's own warning for another expression as two conditions, where
  dplyr raises one.
- A key or weight that cuplyr computes with an internal `mutate()` and that
  then runs in dplyr names that call in its warning (`dplyr::mutate()`), not
  the verb you called, on grouped and ungrouped tables alike: a computed
  `group_by()` key, the weight of `add_count()`, and a computed `add_count()`
  key on a grouped table. On the GPU these warnings name your verb.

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
- Add a bullet to `NEWS.md` under "development version" for anything a user
  can see. Start with the function name and write what the user can now do.
- Don't change the version in `DESCRIPTION`. Only release pull requests do.
- Give the pull request a conventional-commit title (`feat: ...`, `fix: ...`,
  `perf: ...`, `docs: ...`, `test: ...`, `refactor: ...`). The title becomes
  the squashed commit's subject.
- Fix review comments with new commits. Don't force-push once a review has
  started.

### The merge gate

Most tests need a CUDA GPU, and GitHub's free runners have none. A
maintainer runs the gate on a workstation GPU instead, against your branch
merged into the current default branch. All four parts must pass:

| Part | What it checks | Run it yourself |
|---|---|---|
| Deprecations | The C++ compiles with deprecated declarations as errors (no GPU needed) | `tools/check-deprecations` |
| Test suite | Every testthat file, no failures or errors. It runs in parallel shards (see below) | `pixi run test` |
| Performance | No benchmark is more than 1.5x slower than the recorded baseline | `pixi run perf` |
| dplyr conformance | dplyr's own test suite, run against GPU tables. A test that passes today must still pass | `pixi run conformance` |

The performance baseline comes from the maintainer's GPU, so your own
`pixi run perf` numbers are only a rough guide. If the gate fails, the
maintainer posts the failing tests or benchmarks on the pull request.

Every pull request, drafts included, also runs `R CMD check --as-cran` on
GitHub Actions: Linux with R release and R devel, and macOS. These runs have no
GPU and nothing native installed, and the package is built and checked with the
network cut off (the dependencies are installed first, with the network on).
They must finish with no errors, no warnings and no notes beyond the two the
package is known to have; a script reads the check log to enforce that.

They differ from the check CRAN runs. They skip the PDF manual (`--no-manual`),
so the Rd files are not validated as HTML, and they switch off the remote part
of CRAN's incoming check (URL validity, what CRAN already holds under this
name), because that part needs the network. Run `urlchecker::url_check()`
before a release; it finds the links that have moved.

`tools/check --no-gpu --as-cran` is the closest local equivalent, not the same
check. It differs in four ways:

- the network is on, where CI cuts it;
- no script reads the log, so a warning or a new note doesn't fail the run (to
  judge a log yourself, run
  `Rscript .github/scripts/check-log.R <dir>/cuplyr.Rcheck/00check.log`);
- Suggests packages are not forced (`_R_CHECK_FORCE_SUGGESTS_=false`), where CI
  insists on them on R release;
- `NOT_CRAN` is unset, so the tests that call `skip_on_cran()` are skipped
  locally and run in CI.

You can contribute without a GPU. Say so in the pull request and a maintainer
runs the tests for you. This takes longer.

### How the suite runs

The full suite takes about 42 minutes in one R process, so `pixi run test`
splits it over several R processes that run at once under the same GPU lock.
It still takes 25 to 30 minutes, most of it the serial phase below: run it in
the background.

- The test files are dealt out to the shards by how long they took last time
  (`tools/test-durations.tsv`, longest first, each to the least loaded shard),
  so the same commit always gets the same split.
- Files listed in `tools/test-serial.txt` run afterwards, alone, one after
  another, each in a fresh R process (so what a timing-sensitive file runs
  after does not depend on which other files are on the list). A file goes
  on that list when its result depends on what else is running: it asserts a
  wall-clock time (`timing_medians()`, a bound on elapsed time), asserts GPU
  memory amounts or needs gigabytes free (a test that skips for lack of memory
  would skip silently beside the shards), or reads the memory-resource
  configuration of its own process. Add new files of that kind to the list,
  with a comment saying why. The list is not for a file that only passes in a
  particular order; fix that file.
- The parallel shards use a smaller memory pool than a normal session (no
  initial reservation, and unused memory goes back to the driver above
  512 MiB), so several of them fit on one card. Only the serial files run
  under the default memory configuration that users get. A test in a parallel
  shard that skips for lack of GPU memory (`skip_if_insufficient_gpu_memory()`)
  is reported as an error, because the card is fuller next to other shards:
  move that file to the serial list or free the GPU.
- The library is compiled once, before anything starts; the shards and the
  runs that tests start themselves only load it. If `inst/binding/cuplyr.so` changes
  while the suite runs, the run reports an error.
- The run prints `[k] started <file>` as each shard begins a file, then each
  process's output, then the slowest files, a `PEAK:` line with the GPU and
  host memory in use before the first child starts and at the busiest moment of
  each phase (the GPU is not sampled during the serial phase), and the usual
  `RESULT:` line. A shard that crashes or stops early fails the run: the file
  it was running and the files it had not started get an `error` row, and its
  output is kept. A process still running after an hour is stopped and
  reported the same way, so a hung test can't hold the GPU indefinitely;
  `CUPLYR_TEST_CHILD_TIMEOUT=<seconds>` changes the limit.
- Measured with the default 3 shards on a 12 GB card: at the busiest moment
  of the parallel phase the GPU had about 2.2 to 2.5 GiB in use, and the
  suite added about 4.5 GiB of host memory to what the machine was already
  using. More shards would save little time, because the serial phase takes
  most of it.

Set the number of shards with `CUPLYR_TEST_SHARDS=N` or `--shards N`
(`pixi run test --shards 2`). The default is 3, or a third of the cores when
that is fewer; an explicit count is used as given. `--shards 1` runs
everything in one process in byte order of the file names, whatever the
locale (the order may differ from earlier runs, which sorted in the session's
locale): use it to check whether a failure comes from running in parallel. Every file's wall
time, and every test's, is in the `--out` table (`seconds`, `file_seconds`
and `shard` columns).

`tools/test-durations.tsv` only steers the split; a file missing from it gets
the median duration. To refresh it after the suite has changed a lot, run
`pixi run test --shards 1 --record-durations tools/test-durations.tsv` on a
quiet machine and commit the result.

## Developer setup

You need Linux, an NVIDIA GPU with compute capability 7.5 (Turing) or
newer, a system CUDA toolkit (`inst/binding/configure` accepts 12.2 or newer, but
RAPIDS 26.x is tested with CUDA 13, which pixi and the installers use; it
finds the toolkit through `CUDA_HOME` or `/usr/local/cuda`), and
[pixi](https://pixi.prefix.dev/). pixi installs R, RAPIDS libcudf and every R package
into the project directory. The default pixi environment is RAPIDS 26.10, the
series cuplyr is developed, tested and gated on. It carries no CUDA compiler:
`nvcc` and the CUDA headers come from the system toolkit.

```bash
curl -fsSL https://pixi.sh/install.sh | bash   # once
git clone https://github.com/<you>/cuplyr.git
cd cuplyr
pixi run build-dll                              # compile the C++ in place
pixi run check-deps                             # confirm the GPU and libraries are found
```

Daily commands:

| Task | Command |
|---|---|
| Compile after a C++ change | `pixi run build-dll` |
| Run one or more test files | `pixi run test-file tests/testthat/test-filter.R` |
| Run the full suite, in parallel shards | `pixi run test` (`--shards N` or `CUPLYR_TEST_SHARDS=N` sets the count) |
| Regenerate `NAMESPACE`, `man/` and the Rcpp exports | `pixi run document` |
| Start R with the package environment | `pixi run r`, then `pkgload::load_all()` |
| Build the pkgdown site into `docs/` | `pixi run pkgdown` |

### Checking against RAPIDS 26.02

cuplyr supports RAPIDS 26.02 and later, with 26.02 as the minimum. A second
pixi environment, `rapids2602`, pins that series. Run any task in it by name:

```bash
pixi run -e rapids2602 test-file tests/testthat/test-filter.R
pixi run -e rapids2602 conformance
```

or select it for one command with `CUPLYR_PIXI_ENV=rapids2602 tools/conformance`.
The `tools/` scripts pick their environment (`CUPLYR_PIXI_MANIFEST` and
`CUPLYR_PIXI_ENV`) from the first of these that sets it: the `CUPLYR_PIXI_*`
variable itself; the environment `pixi run -e <env>` or `pixi shell -e <env>`
activated; a worktree's untracked `.cuplyr-env` file (`KEY=VALUE` lines); the
main checkout's `pixi.toml` and its default environment. So `pixi run -e
rapids2602 ...` wins over a `.cuplyr-env` that pins another series.
The tools rebuild the C++ when the active RAPIDS changes (they record what
`inst/binding/src/` was built against in `inst/binding/src/.cuplyr-build-env`), so you can switch back and
forth in one checkout. The release check runs the dplyr conformance suite on
26.02 as well as 26.10; see the release checklist.

The test commands load the package from the source tree with
`pkgload::load_all()`, so you don't need to install it. They also take a file
lock so two runs never share the GPU. The memory tests need that to stay
stable.

cuplyr itself is pure R. Its C++ is the *binding*, a separate library built from
`inst/binding/` (`tools/build`, or `make -C inst/binding`) as
`inst/binding/cuplyr.so`, which the package loads with `dyn.load()`. The `tools/`
scripts point the package at your worktree's own build (`CUPLYR_BINDING`, set in
`tools/lib.sh`); to load the source tree by hand with `devtools::load_all()` the
package also finds `inst/binding/cuplyr.so` without the variable.

`pixi run install` builds the binding and installs the package into the pixi
environment; the install carries the built library as `binding/cuplyr.so`. Use
it to try cuplyr as a user would.

`.claude/reference/architecture.md` explains how the code works: the AST and
optimizer, joins, factors and the libcudf calls to be careful with. Read it
before a larger change.

### Deprecated libcudf and RMM calls

RAPIDS deprecates APIs a release or two before it removes them. Setting
`CUPLYR_WERROR_DEPRECATED=1` (also `true`, `yes`, `on`) when
`inst/binding/configure` runs adds `-Werror=deprecated-declarations` to the compile flags, so a call to
a deprecated declaration fails the build with its file and line. It is off by
default, so a new RAPIDS release never breaks an ordinary build. cuplyr's
sources never silence a deprecation (no `#pragma GCC diagnostic ignored`, no
`-Wno-deprecated`); a test fails on either. Port the call instead, with a
wrapper in `inst/binding/src/cuplyr_compat.hpp` when 26.02 lacks the replacement.

`tools/check-deprecations` compiles a fresh copy of the sources with the switch
on, with no GPU, no lock and nothing installed or written into your checkout.
It builds with `make -k`, so one run lists every call site, and it ends with a
summary of the compiler's deprecation warnings and errors. Run it on either
series:

```bash
tools/check-deprecations
CUPLYR_PIXI_ENV=rapids2602 tools/check-deprecations
```

Three things to know about what it reports:

- It fails on any deprecated declaration reached from a non-system header, not
  only libcudf and RMM ones: an R, Rcpp or CUDA header deprecating something
  cuplyr calls turns it red as well. The fix is the same, move to the
  replacement (or, if only one RAPIDS series has it, a wrapper in
  `inst/binding/src/cuplyr_compat.hpp`).
- A deprecated *header* (a `#pragma GCC warning`, such as CCCL's
  `<cuda/stream_ref>` that RMM's headers include on RAPIDS 26.02) is listed in
  the summary but never fails the check, even when cuplyr includes that header
  directly. So whoever moves cuplyr to a new RAPIDS release should read the
  list and replace any header cuplyr includes itself before it is removed.
- A pass means the check really ran: it fails if a compile command lacks
  `-Werror=deprecated-declarations`, if a later flag cancels it (`-w`,
  `-Wno-deprecated-declarations`, `-Wno-error=deprecated-declarations` and the
  like, say from `~/.R/Makevars`), or if `configure` found a libcudf other
  than the active environment's (a valid `CUDF_HOME` takes precedence over
  `CONDA_PREFIX`).

The pre-merge gate runs it first. `tools/check` compiles nothing (the tarball has
no `src/`), so it has no such switch.

## Code guidelines

### Exports

Never edit `NAMESPACE` or the generated binding files by hand. Add roxygen tags
(`@export`, `@importFrom`) and run `pixi run document`. It also regenerates
`inst/binding/src/RcppExports.cpp`, `R/native.R` (the R wrappers),
`inst/native-symbols.tsv` (the list of routines the package expects from the
binding) and `inst/binding-source.sha256` (a hash of `inst/binding/`). Run it
after every C++ change and commit the regenerated files with it: a test
compares the recorded hash with the sources, so a C++ change can't be
published without the record changing.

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
