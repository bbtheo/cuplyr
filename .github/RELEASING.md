# Releasing a cuplyr binding

cuplyr's GPU code is a separately built library, the binding (`inst/binding/`).
Users get it with `cuplyr_install()`, which looks up the binding of their R
minor version in `inst/runtime/binding.tsv`, downloads the zip the row names
and checks its size and sha256. This page is how a maintainer produces those
zips and rows. The workflow is `.github/workflows/binding.yaml`; the scripts
it runs are in `tools/binding/`.

## What the workflow does

For R 4.3, 4.4, 4.5 and 4.6 (one job each, `fail-fast` off) it runs in the
`manylinux_2_28` container, pinned by digest, and:

1. installs R from Posit's RPM (checked against the sha256 recorded in
   `tools/binding/r-rpms.sha256` before it is installed) and the package's
   imports from a dated Posit Package Manager snapshot (the sha256 of the Rcpp
   file it served must be the one `tools/binding/rcpp.sha256` pins for that R,
   and is recorded in the binding's `binding.dcf`);
2. checks that `inst/binding-source.sha256` is the hash of `inst/binding/`;
3. downloads the wheels pinned in `inst/runtime/linux-x86_64.tsv` with
   cuplyr's own code (`R/runtime.R`), checking every size and sha256, and lays
   out a prefix from them;
4. compiles `inst/binding/` against that prefix (the CUDA runtime linked
   dynamically: `libcudart.so.13`), checks from the compile's dependency lists
   that it read no `thrust/detail/complex/` and no `cudf/hashing/` header (the
   ones `inst/COPYRIGHTS` says it does not compile), strips it, sets RPATH
   `$ORIGIN` and checks it with
   `tools/binding/check-elf`: no glibc symbol version above the runtime's
   `Minimum-glibc` (and no non-numbered one such as `GLIBC_ABI_DT_RELR`), no
   executable stack, only the libraries the runtime ships or the system
   allowlist, `libcudart.so.13` among them (a binding without it has a static
   runtime in it), and RMM's per-device resource map is a
   GNU-unique symbol (`nm` type `u`), so that the binding and libcudf share one
   memory resource;
5. packs a deterministic zip (`binding.dcf` with the build's provenance,
   `cuplyr.so`, and a `THIRD-PARTY-LICENSES.txt` that `pack-binding` writes from
   `LICENSE.md`, `inst/COPYRIGHTS` and `tools/binding/licenses/`) and prints its `binding.tsv` row, which records the runtime id
   of the wheel lock the binding was built against (`runtime_id`, made by
   `tools/binding/runtime-id`; it names the runtime's directory in the user's
   cache too);
6. smoke-tests it with no GPU: installs the package with that row, runs
   `cuplyr_install()` from a `file://` mirror (exactly one warning, the
   install's own, that the machine has no NVIDIA driver, with no
   `libcuda.so.1` and with a stand-in one; that warning would hide a failed
   test-load, so the install's test-load is run again and must load the
   libraries without a driver, with the binding's routines matching the
   manifest), and loads the binding in a fresh R in both cases (`has_gpu()` is
   `FALSE`, the binding loads and is refused for the missing driver with the
   no-driver message, which the startup message shows instead of "No GPU
   detected", the versions and the installed files check out, and the stand-in
   driver was loaded, which it records in a log of its own; with no stand-in
   offered, no `libcuda.so.1` is mapped and the stand-in writes no log);
7. uploads the zip and row as the workflow artifact `binding-r<minor>`.

A pull request that touches the binding, `tools/binding/`, `inst/runtime/`, the
R code that loads the binding (`R/runtime.R`, `R/binding.R`, `R/gpu.R`,
`R/zzz.R`), `DESCRIPTION` or the workflow runs steps 1 to 7 as a check;
nothing is released. A fifth job, `publish-dry-run`, then downloads the four
artifacts and runs the publish job's row checks (`tools/binding/check-rows`)
and the lockfile merge (`tools/binding/merge-rows`) on a copy of
`inst/runtime/binding.tsv`, on a plain `ubuntu-latest` runner and with no write
permission, and prints the result.

On a dispatch on a `binding-*` tag, the `publish` job runs instead once all four
builds passed. It checks that the tag holds `main`'s binding source and `main`'s
runtime lock (the bindings were built against the tag's wheels), that the four
rows are right (`check-rows`: one per R minor, one source hash, one runtime id
(the tag's lock's), one cuplyr version, each row's name, size and sha256 those
of its zip) and that they merge
into a copy of `main`'s `inst/runtime/binding.tsv` (`merge-rows`, which also
checks every field, the URL and the members among them), attests the
provenance of the zips, creates a **draft** release (not marked "latest") with
them and opens a pull request that adds the rows to
`inst/runtime/binding.tsv`. It uses only `GITHUB_TOKEN` and never publishes.

## Cutting a binding release

1. Land everything that changes `inst/binding/` or the wheel lock on `main`
   first. A binding row is tied to the hash of `inst/binding/`
   (`inst/binding-source.sha256`) and the zips are built against the wheels
   the tagged commit locks, so the tagged commit must hold the same binding
   source and the same runtime lock as `main` does when the rows are merged;
   the publish job stops otherwise. The sources of the zip's
   `THIRD-PARTY-LICENSES.txt` (`LICENSE.md`, `inst/COPYRIGHTS`,
   `tools/binding/licenses/`) are outside `inst/binding/`: a change to them
   alone moves neither the source hash nor the rows' STALE check of step 6,
   and the published zips keep the old notices. A fix to a notice reaches the
   zips only through a binding release cut for it.
2. Tag the commit and push the tag (a plain `git tag` from a clone of the
   repository; the workflow runs on the tag's commit):

   ```sh
   git fetch origin main
   git tag binding-0.3.0 origin/main
   git push origin binding-0.3.0
   ```

   The version in the tag is yours to choose; the zips are named after the
   version in `DESCRIPTION` of the tagged commit.
3. Dispatch the workflow **on the tag**:

   ```sh
   gh workflow run binding.yaml --ref binding-0.3.0
   gh run watch
   ```

   A dispatch on a branch builds and smoke-tests but publishes nothing.
4. When the run is green, the repository has a **draft** release `binding-0.3.0`
   with four zips, and a pull request from the branch `feat/lock-binding-0.3.0`
   with the new rows. The release is a draft: its asset URLs do not work until
   it is published.
5. Do not publish the draft until the GPU release check for the
   downloaded runtime (#185) has passed on it. The workflow has no GPU: it
   shows that the zips build, install, load and register their routines
   without one, not that they compute correctly. The GPU release check installs
   the draft's binding and the runtime its lock pins into a cache of its own on
   a machine with an NVIDIA GPU, and runs against them (instead of a development
   build) the test suite, dplyr's own test suite and the perf gate, then an
   upgrade from the previous release. Run it from the maintainers' checkout, the
   one with the GPU tooling and the perf and conformance baselines (it reads
   them from there), in the background (40 to 50 minutes under the GPU lock):

   ```sh
   tools/runtime-check --release binding-0.3.0 --out <empty directory>
   ```

   From the second release on, add `--previous-ref <commit>`: the commit of
   `main` that merged the previous release's lockfile pull request, whose
   `inst/runtime/` holds that release's rows (the release tag itself does not).
   Without a previous release the upgrade step is skipped and says so.

   The check reads the tag and the branch `feat/lock-binding-0.3.0` from
   `origin`, downloads the draft's zips with `gh` (you need access to the
   draft) and, before it installs anything, verifies every zip's attestation
   with `gh attestation verify` (built by this repository's binding workflow,
   from the commit the tag points at) and that the zips are exactly the ones
   the branch's rows describe (`tools/binding/check-provenance`); it stops if
   one is not. It then downloads the wheels the lock names, verified against
   the lock's sizes and sha256, and takes the GPU lock once. It first checks
   that a fresh R session uses the managed binding from the new cache (the test
   runners refuse to run a single test against any other) and that every
   runtime library mapped in it comes from that cache, not from, say, a conda
   environment on `LD_LIBRARY_PATH`, and ends with a table of what passed,
   failed or was skipped in `summary.tsv` in the directory, next to the logs.
   It exits 0 when no step failed. What it checks:

   - the test suite, with two kinds of test skipped: those that check the
     development build itself, and those that run the maintainers' scripts in
     `tools/` that need a git checkout for the pixi environment or the GPU lock
     (the check runs on an exported copy of the tree, not a checkout);
   - dplyr's own test suite: no test that passes in the maintainers' baseline
     may fail here;
   - the perf gate, against the maintainers' baseline;
   - the upgrade: the previous release's runtime and binding, then the new
     ones, installed into one cache; the new one loads from its own
     directories; `cuplyr_cache_clean()` removes neither old directory while the
     previous installation is visible, and removes them (keeping the new ones,
     which still load) once it is not.

   It compares with the baselines and reports; it records and changes none of
   them. It checks only the binding of the R minor version of the machine it
   runs on; the other three are covered by the workflow's no-GPU smoke tests.

   Three things to know when reading a failure:

   - A timing test of the suite (one that holds cuplyr's time to a bound, such
     as a ratio to dplyr's) can miss its bound by a few percent. Before holding
     the release for it, run that one test file on a development build of the
     same tag (in a worktree at the tag), and take more than one run of it:
     timing tests vary from run to run. If it misses there by about as much
     (say, in most of a few runs), the release binding is not the cause: the
     test or its bound is a problem of `main`, to track and fix there, and it
     does not by itself hold the release. If it passes there, it is a failure
     of the release binding like any other.
   - The suite and the perf gate run on the tag's own tree, but the baselines
     are `main`'s, which can be newer than the tag: a benchmark or a dplyr test
     that `main` gained or sped up since can show as a regression that no commit
     of the release caused. Compare with a development run of the same tag
     (`tools/perf` and `tools/conformance` in a worktree at the tag), or give
     the check the baselines as they were with `--perf-baseline FILE` and
     `--conformance-baseline FILE`.
   - The upgrade step also checks that `cuplyr_cache_clean()` removes the
     previous release once nothing refers to it, which it can't tell when any
     cuplyr is installed in one of the machine's R libraries: that step fails
     with "another cuplyr installation is visible". Run the check from a
     session whose libraries hold no installed cuplyr (or remove it for the
     run).

   A tag older than this check, whose test runners have no managed mode, is
   refused before anything runs (it would otherwise build and test a
   development binding); `--steps upgrade` still works on one.

   If it fails (other than a timing test that misses by about as much on the
   development build, above), leave the release a draft, fix the cause on
   `main` and cut a new release. Once it has passed, publish the release by
   hand, and keep it from becoming the repository's "latest" release
   (`gh release edit binding-0.3.0 --draft=false --latest=false`, or the
   release page). A run on a test tag is never published; see
   [Trying it before a real release](#trying-it-before-a-real-release).
6. Check that the rows are still current, then merge the lockfile pull request
   (after publishing: the rows point at the release's URLs). The rows are tied
   to the binding source and runtime lock of the tag; if `main` moved on in the
   meantime, they describe a binding no install will select, so close the pull
   request and cut a new release instead:

   ```sh
   git fetch origin
   tag=binding-0.3.0
   # the rows are for the binding source main holds now
   [ "$(git show "origin/feat/lock-$tag:inst/runtime/binding.tsv" | tail -n +2 | cut -f4 | sort -u)" \
     = "$(git show origin/main:inst/binding-source.sha256)" ] && echo "rows current" || echo "STALE: cut a new release"
   # main's runtime lock is the one the bindings were built against
   git diff --quiet "$tag" origin/main -- :/inst/runtime/linux-x86_64.tsv :/inst/runtime/runtime.dcf \
     && echo "runtime lock unchanged" || echo "LOCK CHANGED: cut a new release"
   ```

   The rows record the runtime id (`runtime_id`) of the lock they were built
   against, and an install picks only a row of the lock it ships, so rows built
   against runtime or tool rows that have since changed on `main` would never
   be used. How the lockfile pull request is merged, with these checks run
   on the commit of the branch that the release check read, is described in
   [Gating the lockfile pull request](#gating-the-lockfile-pull-request).

### Re-running

- A failed `publish` job can be re-run. It fails at `gh release create` when
  the draft release exists already: delete the draft first
  (`gh release delete binding-0.3.0 --yes`; the tag stays).
- The branch `feat/lock-<tag>` belongs to the workflow: a re-run pushes it
  again (`--force-with-lease`), replacing the earlier commit, and does not open
  a second pull request if one is open for it.
- When the rows are on `main` already, the last step notices that
  `inst/runtime/binding.tsv` holds them and opens no pull request, instead of
  failing at the commit. The release step before it still fails while a release
  for the tag exists.

## Gating the lockfile pull request

*This is the proposed procedure; the maintainers have not decided it yet.*

The pull request that adds the rows is opened by `github-actions[bot]` from the
branch `feat/lock-binding-0.3.0` with the workflow's `GITHUB_TOKEN`. The `main`
branch requires the `gpu-gate` status that only the GPU merge gate posts, so
the merge button alone is refused; the gate does not read the GitHub Actions
checks, and the bot's pull request starts none (see the note on `GITHUB_TOKEN`
below). Proposed, so that the rows go through the gate like every other change
and the commit has a maintainer as its author: once the release check above
has passed and the draft is published, a maintainer adds the release's rows
to `main`'s current `inst/runtime/binding.tsv`, on a branch of their own cut
from `origin/main`, with `tools/binding/merge-rows` (the script the publish
job merges them with).

The rows to add are the ones the release check verified. It prints the commit
of `feat/lock-binding-0.3.0` it read them from, on the line

    [HH:MM:SS] provenance: every zip of binding-0.3.0 was attested, and matches the rows of feat/lock-binding-0.3.0 at <commit>

and records the same commit in the `provenance` row of its `summary.tsv`, as
the first of the two commits in that row's detail (the second is the tag's).
Take the rows from that commit, not from the branch's tip. Run the commands
below from the top of a clone with no uncommitted changes. First check that the
branch still points at that commit:

```sh
tag=binding-0.3.0
rows=<the commit the release check printed>
git fetch origin
# the branch still points at the commit the release check read
[ "$(git rev-parse "origin/feat/lock-$tag")" = "$(git rev-parse "$rows^{commit}")" ] \
  && echo "branch unchanged" || echo "BRANCH MOVED: stop here"
```

If it prints BRANCH MOVED, stop here. The branch moves when the publish job runs
again (it pushes the branch only after it has created the draft release, so the
draft and its zips are new too), or when someone pushes to the bot's pull
request (to start its checks, close and reopen it instead: see the note on
`GITHUB_TOKEN` below). Either way the branch's tip is not what the release check
read: run the release check again and start over with the commit it prints.
Otherwise run the checks of step 6 on that commit:

```sh
# the release's rows: those whose URL is under the release's download path,
# the rows whose zips the release check verified
release_rows="$(mktemp)"
git show "$rows:inst/runtime/binding.tsv" \
  | awk -F'\t' -v want="/releases/download/$tag/" 'NR > 1 && index($7, want)' > "$release_rows"
echo "$(wc -l < "$release_rows") row(s) of $tag"
# they are for the binding source main holds now
[ "$(cut -f4 "$release_rows" | sort -u)" = "$(git show origin/main:inst/binding-source.sha256)" ] \
  && echo "source current" || echo "STALE: cut a new release"
# main's runtime lock is the one they were built against
git diff --quiet "$tag" origin/main -- :/inst/runtime/linux-x86_64.tsv :/inst/runtime/runtime.dcf \
  && echo "runtime lock unchanged" || echo "LOCK CHANGED: cut a new release"
```

If the rows are stale or the lock changed, close the bot's pull request and cut
a new release. Otherwise add the rows to `main`'s file:

```sh
merged=
if git checkout -B feat/binding-rows-0.3.0 origin/main \
  && tools/binding/merge-rows inst/runtime/binding.tsv "$release_rows"; then
  merged=yes
  echo "rows merged"
else
  echo "MERGE FAILED: nothing was merged, do not commit"
fi
rm -f "$release_rows"
# what the commit will change on main
git diff --no-color --no-ext-diff origin/main -- :/inst/runtime/binding.tsv
# what main changed in the file since the publish job cut the bot's branch from it
git diff --no-color --no-ext-diff "$rows...origin/main" -- :/inst/runtime/binding.tsv
# main's commits to the file since the publish job, also ones that cancel out
git log --oneline "$rows..origin/main" -- :/inst/runtime/binding.tsv
# the merged file against main's: it drops no row main gained since the publish
# job, brings back no row main removed since, and drops no row of a newer
# release than this one, whenever main gained it (the last is read from main's
# current file, the others from main's changes since the publish job)
changes="$(mktemp)"; current="$(mktemp)"
if [ -z "$merged" ]; then
  echo "NOT CHECKED: the rows were not merged"
elif git diff --no-color --no-ext-diff "$rows...origin/main" -- :/inst/runtime/binding.tsv > "$changes" \
  && git show origin/main:inst/runtime/binding.tsv > "$current"; then
  awk -F'\t' -v tag="$tag" '
    # true when release t is a higher version than the release tag; a name this
    # cannot read counts as higher, so that the row is flagged
    function newer(t,    a, b, na, nb, i, x, y) {
      if (t == tag) return 0
      if (t !~ /^[A-Za-z0-9._+-]+$/) return 1
      na = split(t, a, /[.-]/); nb = split(tag, b, /[.-]/)
      for (i = 1; i <= na && i <= nb; i++) {
        x = a[i]; y = b[i]
        if (x == y) continue
        if (x ~ /^[0-9]+$/ && y ~ /^[0-9]+$/) return ((x + 0) > (y + 0))
        return ((x "") > (y ""))
      }
      return na > nb
    }
    function release(url,    t) {
      t = url
      if (!sub(/^.*\/releases\/download\//, "", t)) return ""
      sub(/\/.*$/, "", t)
      return t
    }
    function flag(what, row,    msg) {
      msg = "UNDOES MAIN: " what " " row
      if (!(msg in seen)) { seen[msg]; print msg; n++ }
    }
    # rows as merge-rows reads them: no trailing CR, no blank lines
    { sub(/\r$/, "") }
    FILENAME == ARGV[1] { if ($0 != "") merged[$0]; next }
    FILENAME == ARGV[2] {
      if ($0 ~ /^(\+\+\+|---) / || length($0) < 2) next
      row = substr($0, 2)
      if ($0 ~ /^\+/ && !(row in merged)) flag("drops", row)
      if ($0 ~ /^-/ && (row in merged)) flag("brings back", row)
      next
    }
    FNR > 1 && $0 != "" && !($0 in merged) && newer(release($7)) { flag("drops", $0) }
    END { if (!n) print "keeps what main changed" }' inst/runtime/binding.tsv "$changes" "$current"
else
  echo "NOT CHECKED: git could not read main's file"
fi
rm -f "$changes" "$current"
```

If it prints MERGE FAILED, one of two things failed, and the fix differs; the
last command prints NOT CHECKED either way. Do not close the bot's pull request
on either account. (1) The checkout failed: `git checkout -B` printed why, for
example local changes it would overwrite. Nothing was merged and the branch is
not `origin/main`, so the first diff compares whatever is checked out: ignore
it, fix the clone (commit, stash or discard what git names) and start again
from the top; `main` needs nothing (the second diff and the log compare
commits, so they still show what `main` changed after the publish job). (2)
`merge-rows` failed: it found something wrong in `main`'s file or in the rows
(it prints what) and left the file as it was, so the first diff is empty (the
second diff and the log still show what `main` changed after the publish job):
fix the file on `main` first, then start again from the top. When nothing
printed MERGE FAILED, the commands show what the merge changes and what `main`
did to the file after the publish job cut the bot's branch from it.

The first diff adds the release's rows, and removes only the rows that
`merge-rows` drops: a row of another binding source, a row of the release's
platform with another runtime id (with the checks above passed, neither
describes a binding an install of `main` would select), and a row of the
release's platform and R minor version, which the release's row replaces. The
second diff and the log show what `main` changed in the file after the
publish job cut the bot's branch from it, usually nothing: a row `main` gained
since (another platform's row for the same source, say) with a `+`, one it
removed with a `-`. The last command prints UNDOES MAIN for a row `main`
gained since that the merge would drop, for a row `main` removed since that it
would bring back, and for every row of a newer release (a higher tag than the
release's, or one whose tag it cannot read) that it would drop, wherever the
row came from, also when `main` already held it before the publish job cut
its branch; then stop. The usual cause is a `binding-0.3.1` row for the
release's platform and one of its R minor versions, which the release's row
would replace. Close the bot's pull request. Only "keeps what main changed",
printed after "rows merged", means the merge undoes nothing `main` changed and
drops nothing newer than this release; NOT CHECKED means the check did not run.
If the first diff shows nothing, `main` holds the rows already: close the bot's
pull request. Otherwise commit:

```sh
git add inst/runtime/binding.tsv
git commit -m "feat: binding rows for cuplyr 0.3.0"
git push origin feat/binding-rows-0.3.0
```

Then open a pull request from `feat/binding-rows-0.3.0` (its description names
the release and says that it replaces the bot's pull request), let it go
through the GPU merge gate, and close the bot's pull request, deleting its
branch. The rows committed are the ones the release check read (the zips they
describe are the ones whose attestations it verified), because they come from
the commit it recorded.

A second reason to commit the rows again: the bot's pull request has one
commit, by `github-actions[bot]`, and the repository's ruleset may ask for an
approval before a pull request with such a commit merges.

## When cuplyr 0.3.0 is on CRAN

The package itself is released to CRAN separately from the bindings. Until
the first CRAN release, the install instructions tell users how to install
without it, in sentences and asides that begin "Until cuplyr 0.3.0 is on
CRAN". Once 0.3.0 is on CRAN, remove them in a pull request, rewording what is
left around each one so that it reads as the plain install instructions. Find
them with

```sh
git grep -ni "until cuplyr 0.3.0"
```

which, once all are gone, finds only this page.

Until 0.3.0 is on CRAN, the README and the installation and getting-started
vignettes put building the binding from source ahead of downloading it,
because the development version from GitHub usually has no published binding.
At the release, put the download route (the section "When a binding is
published: download it") back ahead of the source build in each of them.
`tests/testthat/test-parity-306-install-docs.R` checks the current order and
the "Until cuplyr 0.3.0" sentences. In the same pull request, delete its test
of those sentences, with the comment above it, and change its three order
tests (the README, the installation vignette and getting-started) to check
the new order.

Some of these sentences are in the vignettes, which ship precomputed. Edit
`vignettes/<name>.Rmd.orig`, never the generated `vignettes/<name>.Rmd`. Then
re-knit with `tools/vignettes-knit <name>` (on a GPU machine) and commit both
files. Check that the shipped files match a fresh knit with
`tools/vignettes-knit --check`. `git grep` lists each of these sentences
twice, in the `.Rmd.orig` and in the generated `.Rmd`. The `.Rmd` copy goes
away only with the re-knit.

## One-time repository settings

The `publish` job opens its pull request with the workflow's `GITHUB_TOKEN`,
which may only do that when the setting
**Allow GitHub Actions to create and approve pull requests** is on (Settings,
Actions, General, Workflow permissions). It is off by default, and turning it
on also lets workflows approve pull requests. The setting is needed only for
the job to open the pull request: without it, the job pushes the branch and then
fails with an error that names the setting and the branch. The draft release is
already created, so you can open the pull request by hand from the pushed branch
(no setting is needed for that), or run
`tools/binding/merge-rows inst/runtime/binding.tsv <rows>` yourself (the rows
are in the `binding-r*` artifacts of the run, as `binding.tsv`).

The default workflow token stays read-only; the `publish` job asks for write
access to contents, pull requests, attestations and the OIDC token for itself.
Every action is pinned to a commit and must be allowed by the repository's
Actions policy (GitHub-owned and verified creators, plus the ones listed in
`tests/testthat/test-parity-51-actions-allowlist.R`).

**A pull request opened by `GITHUB_TOKEN` starts no workflows**, a GitHub
rule against workflow loops. The lockfile pull request therefore shows no
checks until you close and reopen it. Starting them with a new commit on its
branch would move the branch the release check read, and the gating procedure
above would then need a new release check.

## Trying it before a real release

The workflow can only be dispatched once it is on the default branch. After
it merged, a first run should use a test tag, so nothing real is released:

```sh
git fetch origin main
git tag binding-test-1 origin/main
git push origin binding-test-1
gh workflow run binding.yaml --ref binding-test-1
```

Check the four jobs, the draft release `binding-test-1` and the pull request
from `feat/lock-binding-test-1`. A test-tag run is never published: it only
checks the workflow, so the full release check and the lockfile pull
request's merge do not apply to it. The one part of the release check worth
running on it is the install and the managed-binding check, a few minutes, which
shows that the draft's files download, verify, install and compute (there is no
previous release to upgrade from, so that step is skipped):

```sh
tools/runtime-check --release binding-test-1 --steps upgrade --out <empty directory>
```

Clean up after it:

```sh
gh release delete binding-test-1 --cleanup-tag --yes
gh pr close feat/lock-binding-test-1 --delete-branch
git tag -d binding-test-1
```

The first line deletes the draft release and, with `--cleanup-tag`, the tag on
GitHub; the second closes the lockfile pull request and deletes its branch; the
third deletes the tag in your clone. If the job could not open the pull request
(the setting above is off), there is only the branch to delete:
`git push origin --delete feat/lock-binding-test-1`.

## Moving the build environment

- **manylinux image**: the digest in `binding.yaml`. A newer image is a change
  of that line; the pull request run of the workflow shows whether the
  glibc check (`check-elf`) still holds.
- **R versions**: the `r` matrix of `binding.yaml` (patch versions), the
  `MINORS` list in its top-level `env`, the lines of
  `tools/binding/r-rpms.sha256` (`sha256sum` of each RPM, in
  `sha256sum -c` format; download it once and record it) and the `Depends`
  floor of `DESCRIPTION` move together, and so do the lines of
  `tools/binding/rcpp.sha256` (one per minor of the matrix, see the next item).
- **R packages**: `P3M_DATE` in `binding.yaml` is the Package Manager snapshot
  the build installs Rcpp and the imports from. The Rcpp file it serves is
  pinned in `tools/binding/rcpp.sha256` (`sha256sum` format, the R minor as
  directory: `<sha256>  4.6/Rcpp_1.1.2.tar.gz`, one line per minor of the
  matrix), and `tools/binding/ci-build check-rcpp` stops the build when the
  file differs; `pack` checks it again. When `P3M_DATE` moves, run the
  workflow on a test tag: the check of each R minor fails and prints the line
  to put in the pin file (`<sha256>  <minor>/<file>`, ready to paste;
  `pack` does not run after a failed check, so no `binding.dcf` has the hash
  yet). Only Rcpp is pinned: the binding is
  compiled against Rcpp's headers alone, and the other imports are installed
  for the smoke test, so their bytes never reach a zip.
- **Compiled headers and `inst/COPYRIGHTS`**: the paragraph of
  `inst/COPYRIGHTS` that starts "The licences above" says the binding includes
  neither the `thrust::complex` headers nor libcudf's hashing headers. The
  build checks it: the "Compile the binding" step compiles with `-MD`, so every
  source leaves a `src/*.d` list of the headers it read, and the next step,
  "Check the headers the binding compiled" (`tools/binding/ci-build
  check-headers`), stops the build when a source has no list or a list holds a
  `thrust/detail/complex/` or `cudf/hashing/` header. Its message says which.
  When it says "not checked" (a source has no list, or a list could not be
  read), nothing was checked and the build needs fixing: the compile step
  must pass `-MD` to every compile and leave the lists in `inst/binding/src/`.
  When it names sources and headers, the claim no longer holds (the wheel lock
  or the binding sources moved): add the licences of those headers to the
  licence list of `inst/COPYRIGHTS` and change that paragraph, add their texts
  to `tools/binding/licenses/` (what `pack-binding` copies into the zip's
  `THIRD-PARTY-LICENSES.txt`) if they are not there, and run the build again.
- **RAPIDS and CUDA wheels**: `tools/binding/lock-wheels` writes
  `inst/runtime/linux-x86_64.tsv`; the bindings are compiled against the
  locked headers, so a new lock needs a new binding release. A row records the
  runtime id of the lock it was built against (`runtime_id`, the id that names
  the runtime's cache directory, from `tools/binding/runtime-id`). The id
  covers the lock's runtime and tool rows, not its build rows or
  `runtime.dcf`. An install picks only a row of the lock it ships, so a change
  to a runtime or tool row of the lock leaves every row of `binding.tsv` for
  that platform unused, a test fails while `inst/runtime/binding.tsv` holds
  such a row, and `tools/binding/merge-rows` drops the rows of an older binding
  source, and those of the platform it adds rows for that have another runtime
  id, when it adds new ones. Remove the old rows in the pull request that
  changes the lock.
- **patchelf**: its pin in `tools/binding/lock-wheels` is a tool row of the
  lock, so bumping it changes the runtime id and takes a new release of all
  four bindings, like a new RAPIDS or CUDA wheel.
