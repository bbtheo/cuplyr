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
   file it served is recorded in the binding's `binding.dcf`);
2. checks that `inst/binding-source.sha256` is the hash of `inst/binding/`;
3. downloads the wheels pinned in `inst/runtime/linux-x86_64.tsv` with
   cuplyr's own code (`R/runtime.R`), checking every size and sha256, and lays
   out a prefix from them;
4. compiles `inst/binding/` against that prefix (CUDA runtime linked
   statically), strips it, sets RPATH `$ORIGIN` and checks it with
   `tools/binding/check-elf`: no glibc symbol version above the runtime's
   `Minimum-glibc` (and no non-numbered one such as `GLIBC_ABI_DT_RELR`), no
   executable stack, only the libraries the runtime ships or the system
   allowlist, never `libcudart.so`;
5. packs a deterministic zip (`binding.dcf` with the build's provenance, and
   `cuplyr.so`) and prints its `binding.tsv` row;
6. smoke-tests it with no GPU: installs the package with that row, runs
   `cuplyr_install()` from a `file://` mirror (no warning, with no
   `libcuda.so.1` and with a stand-in one: the libraries load without a
   driver), and loads the binding in a fresh R in both cases (`has_gpu()` is
   `FALSE`, the "No GPU detected" message shows, the versions and the installed
   files check out, and the stand-in driver was loaded, which it records in a
   log of its own; with no stand-in offered, no `libcuda.so.1` is mapped and
   the stand-in writes no log);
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
rows are right (`check-rows`: one per R minor, one source hash, one cuplyr
version, each row's name, size and sha256 those of its zip) and that they merge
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
   the publish job stops otherwise.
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
5. Check the draft's zips on a machine with an NVIDIA GPU, which the workflow
   does not have, and publish the release only after they pass. Publishing
   waits for the GPU release check (#185); until it exists, check by hand. On
   the GPU machine, from a clone of the repository, install with the rows of
   the lockfile pull request from a `file://` mirror that holds the draft's
   zips and the locked wheels, then run the tests with the installed binding:

   ```sh
   git fetch origin
   git switch --detach origin/feat/lock-binding-0.3.0
   mkdir -p /tmp/cuplyr-mirror
   gh release download binding-0.3.0 --dir /tmp/cuplyr-mirror
   awk -F '\t' 'NR > 1 && $1 != "build" { print $5, $6 }' inst/runtime/linux-x86_64.tsv |
     while read -r file url; do curl -fsSL -o "/tmp/cuplyr-mirror/$file" "$url"; done
   export CUPLYR_BACKEND_MIRROR=file:///tmp/cuplyr-mirror CUPLYR_CACHE_DIR=/tmp/cuplyr-cache
   Rscript -e 'pkgload::load_all(); cuplyr_install()'
   export CUPLYR_BINDING="$(Rscript -e 'pkgload::load_all(quiet = TRUE); cat(cuplyr_backend_info()$binding_path)')/lib/cuplyr.so"
   Rscript -e 'pkgload::load_all(); stopifnot(has_gpu())'
   Rscript -e 'testthat::test_local()'
   ```

   `cuplyr_install()` checks every file's size and sha256 against the rows and
   the wheel lock, so the binding it installs is the draft's zip for the
   machine's R minor; check other R minors the same way where you can. Then
   publish the release by hand, and keep it from becoming the repository's
   "latest" release
   (`gh release edit binding-0.3.0 --draft=false --latest=false`, or the
   release page).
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
   git diff --quiet "$tag" origin/main -- inst/runtime/linux-x86_64.tsv inst/runtime/runtime.dcf \
     && echo "runtime lock unchanged" || echo "LOCK CHANGED: cut a new release"
   ```

   The lockfile pull request merges like any other pull request, through the
   maintainers' GPU merge gate, which posts the `gpu-gate` status the `main`
   branch requires; the merge button alone is refused. The GitHub Actions
   checks are informational: the gate does not read them, and the pull request
   starts none (see the note on `GITHUB_TOKEN` below). Because the branch's only
   commit is by `github-actions[bot]`, the repository may ask for an approval
   before it merges.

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
checks until you close and reopen it or push a commit to it.

## Trying it before a real release

The workflow can only be dispatched once it is on the default branch. After
it merged, a first run should use a test tag, so nothing real is released:

```sh
git fetch origin main
git tag binding-test-1 origin/main
git push origin binding-test-1
gh workflow run binding.yaml --ref binding-test-1
```

Check the four jobs, the draft release `binding-test-1` and the pull request,
then delete the lot: close the pull request, delete the branch
`feat/lock-binding-test-1`, the draft release and the tag
(`gh release delete binding-test-1 --cleanup-tag --yes`).

## Moving the build environment

- **manylinux image**: the digest in `binding.yaml`. A newer image is a change
  of that line; the pull request run of the workflow shows whether the
  glibc check (`check-elf`) still holds.
- **R versions**: the `r` matrix of `binding.yaml` (patch versions), the
  `MINORS` list in its top-level `env`, the lines of
  `tools/binding/r-rpms.sha256` (`sha256sum` of each RPM, in
  `sha256sum -c` format; download it once and record it) and the `Depends`
  floor of `DESCRIPTION` move together.
- **R packages**: `P3M_DATE` in `binding.yaml` is the Package Manager snapshot
  the build installs Rcpp and the imports from.
- **RAPIDS and CUDA wheels**: `tools/binding/lock-wheels` writes
  `inst/runtime/linux-x86_64.tsv`; the bindings are compiled against the
  locked headers, so a new lock needs a new binding release.
  `tools/binding/merge-rows` drops the rows of an older binding source when it
  adds new ones.
