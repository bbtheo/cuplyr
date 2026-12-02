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

1. installs R from Posit's RPM and the package's imports from a dated Posit
   Package Manager snapshot;
2. checks that `inst/binding-source.sha256` is the hash of `inst/binding/`;
3. downloads the wheels pinned in `inst/runtime/linux-x86_64.tsv` with
   cuplyr's own code (`R/runtime.R`), checking every size and sha256, and lays
   out a prefix from them;
4. compiles `inst/binding/` against that prefix (CUDA runtime linked
   statically), strips it, sets RPATH `$ORIGIN` and checks it with
   `tools/binding/check-elf`: no glibc symbol version above the runtime's
   `Minimum-glibc`, only the libraries the runtime ships or the system
   allowlist, never `libcudart.so`;
5. packs a deterministic zip (`binding.dcf` with the build's provenance, and
   `cuplyr.so`) and prints its `binding.tsv` row;
6. smoke-tests it with no GPU: installs the package with that row, runs
   `cuplyr_install()` from a `file://` mirror (no warning, with no
   `libcuda.so.1` and with a stand-in one: the libraries load without a
   driver), and loads the binding in a fresh R in both cases (`has_gpu()` is
   `FALSE`, the "No GPU detected" message shows, the versions and the installed
   files check out);
7. uploads the zip and row as the workflow artifact `binding-r<minor>`.

A pull request that touches the binding, `tools/binding/`, `inst/runtime/` or
the workflow runs steps 1 to 7 as a check; nothing is released.

On a dispatch on a `binding-*` tag, a `publish` job also runs once all four
builds passed. It checks that the four rows are for the source hash of the tag
and of `main`, attests the provenance of the zips, creates a **draft** release
with them and opens a pull request that adds the rows to
`inst/runtime/binding.tsv`. It uses only `GITHUB_TOKEN` and never publishes.

## Cutting a binding release

1. Land everything that changes `inst/binding/` or the wheel lock on `main`
   first. A binding row is tied to the hash of `inst/binding/`
   (`inst/binding-source.sha256`), so the tagged commit must hold the same
   binding source as `main` does when the rows are merged; the publish job
   stops otherwise.
2. Tag the commit and push the tag (a plain `git tag` from a clone of the
   repository; the workflow runs on the tag's commit):

   ```sh
   git tag binding-0.3.0 <commit>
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
   with four zips, and a pull request `feat/binding-lock-binding-0.3.0` with
   the new rows. The release is a draft: its asset URLs do not work until it is
   published.
5. Run the GPU release check (#185) against the draft's zips: it needs a GPU,
   which the workflow does not have. Publish the release by hand only after it
   passes (`gh release edit binding-0.3.0 --draft=false`, or the release page).
6. Merge the lockfile pull request. Do it after publishing: the rows point at
   the release's URLs. The checks of that pull request run as usual (see the
   note on `GITHUB_TOKEN` below).

Rerunning a failed publish job after the release was created fails at
`gh release create`: delete the draft release first (and the pushed branch
`feat/binding-lock-<tag>`, if there is one).

## One-time repository settings

The `publish` job opens its pull request with the workflow's `GITHUB_TOKEN`,
which may only do that when the setting
**Allow GitHub Actions to create and approve pull requests** is on (Settings,
Actions, General, Workflow permissions). It is off by default. With it off,
the job pushes the branch and then fails with an error that names the setting and the branch; the draft
release is already created, so you can either turn the setting on and open the
pull request from the pushed branch, or run
`tools/binding/merge-rows inst/runtime/binding.tsv <rows>` yourself (the rows
are in the `binding-r*` artifacts of the run, as `binding.tsv`).

The default workflow token stays read-only; the `publish` job asks for write
access to contents, pull requests, attestations and the OIDC token for itself.
Every action is pinned to a commit and must be allowed by the repository's
Actions policy (GitHub-owned and verified creators, plus the ones listed in
`tests/testthat/test-parity-51-actions-allowlist.R`).

**A pull request opened by `GITHUB_TOKEN` starts no workflows**, a GitHub
rule against workflow loops. The lockfile pull request therefore shows no
checks until you close and reopen it or push a commit to it; the merge gate
needs them.

## Trying it before a real release

The workflow can only be dispatched once it is on the default branch. After
it merged, a first run should use a test tag, so nothing real is released:

```sh
git tag binding-test-1 main
git push origin binding-test-1
gh workflow run binding.yaml --ref binding-test-1
```

Check the four jobs, the draft release `binding-test-1` and the pull request,
then delete the lot: close the pull request, delete the branch
`feat/binding-lock-binding-test-1`, the draft release and the tag
(`gh release delete binding-test-1 --cleanup-tag --yes`).

## Moving the build environment

- **manylinux image**: the digest in `binding.yaml`. A newer image is a change
  of that line; the pull request run of the workflow shows whether the
  glibc check (`check-elf`) still holds.
- **R versions**: the `r` matrix of `binding.yaml` (patch versions), the
  `MINORS` list of the `publish` job and the `Depends` floor of `DESCRIPTION`
  move together.
- **R packages**: `P3M_DATE` in `binding.yaml` is the Package Manager snapshot
  the build installs Rcpp and the imports from.
- **RAPIDS and CUDA wheels**: `tools/binding/lock-wheels` writes
  `inst/runtime/linux-x86_64.tsv`; the bindings are compiled against the
  locked headers, so a new lock needs a new binding release.
  `tools/binding/merge-rows` drops the rows of an older binding source when it
  adds new ones.
