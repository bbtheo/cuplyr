#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Build a package tarball from a staged copy (avoids local disk quota issues).

Usage:
  scripts/build-tarball.sh [--out-dir DIR] [--stage-dir DIR] [--keep-stage] [--build-vignettes]

Options:
  --out-dir DIR    Directory for final tarball (default: <repo>, same as R CMD build .)
  --stage-dir DIR  Staging parent directory (default: /tmp)
  --keep-stage     Do not delete staged copy after build
  --build-vignettes  Build the vignettes into the tarball (needs pandoc and
                   installs the package once more); default skips them
  -h, --help       Show this help
USAGE
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR="${REPO_ROOT}"
STAGE_PARENT="/tmp"
KEEP_STAGE="false"
BUILD_VIGNETTES="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --stage-dir)
      STAGE_PARENT="$2"
      shift 2
      ;;
    --keep-stage)
      KEEP_STAGE="true"
      shift
      ;;
    --build-vignettes)
      BUILD_VIGNETTES="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

cd "${REPO_ROOT}"

if [[ ! -f DESCRIPTION ]]; then
  echo "DESCRIPTION not found in ${REPO_ROOT}" >&2
  exit 1
fi

PKG_NAME="$(Rscript -e 'd <- read.dcf("DESCRIPTION"); cat(d[1, "Package"])')"
PKG_VERSION="$(Rscript -e 'd <- read.dcf("DESCRIPTION"); cat(d[1, "Version"])')"
REPO_BASENAME="$(basename "${REPO_ROOT}")"

STAGE_ROOT="${STAGE_PARENT%/}/${REPO_BASENAME}_build_stage"
STAGE_PKG_DIR="${STAGE_ROOT}/${REPO_BASENAME}"
TARBALL_NAME="${PKG_NAME}_${PKG_VERSION}.tar.gz"

mkdir -p "${OUT_DIR}"
rm -rf "${STAGE_ROOT}"
mkdir -p "${STAGE_PKG_DIR}"

rsync -a --delete \
  --exclude '.git' \
  --exclude '.pixi' \
  --exclude '.claude' \
  --exclude 'docs' \
  --exclude 'benchmark' \
  --exclude 'benchmark_data' \
  --exclude 'scratchpad' \
  --exclude '/inst/binding/cuplyr.so' \
  --exclude '/inst/binding/src/*.o' \
  --exclude '/inst/binding/src/*.so' \
  --exclude '/inst/binding/src/*.d' \
  --exclude '/inst/binding/src/Makevars' \
  --exclude '/inst/binding/src/.cuplyr-build-env' \
  "${REPO_ROOT}/" "${STAGE_PKG_DIR}/"

# The tarball has no src/ and nothing to compile: the C++ lives in inst/binding/
# and is built separately (inst/binding/Makefile). The excludes above keep the
# local build outputs out of the staged copy; .Rbuildignore drops them anyway.
# A root src/ left by a build from before the C++ moved there (a checkout that
# was just updated) is dropped from the staged copy when it holds only those old
# build outputs, by the rule tools/check applies to the tree
# (cuplyr_remove_leftover_src()); holding anything else, it stops the build.
if [[ -d "${STAGE_PKG_DIR}/src" ]]; then
  Rscript -e 'a <- commandArgs(TRUE); source(a[1]); cuplyr_remove_leftover_src(a[2])' \
    "${REPO_ROOT}/tools/ensure-optimized.R" "${STAGE_PKG_DIR}"
  if [[ -d "${STAGE_PKG_DIR}/src" ]]; then
    echo "build-tarball: ${REPO_ROOT}/src holds files other than old build outputs;" \
      "the C++ sources are in inst/binding/src/ now. Move or remove src/ and build again." >&2
    exit 1
  fi
fi

# A symlink into an excluded directory (AGENTS.md -> .claude/CLAUDE.md) dangles
# in the staged copy, and R CMD build's copy step fails on it before it applies
# .Rbuildignore. Drop dangling links; none of them can be part of the package.
find "${STAGE_PKG_DIR}" -xtype l -delete

(
  cd "${STAGE_ROOT}"
  if [[ "${BUILD_VIGNETTES}" == "true" ]]; then
    R CMD build --no-manual "${REPO_BASENAME}"
  else
    R CMD build --no-build-vignettes --no-manual "${REPO_BASENAME}"
  fi
)

cp -f "${STAGE_ROOT}/${TARBALL_NAME}" "${OUT_DIR}/"
echo "Built tarball: ${OUT_DIR}/${TARBALL_NAME}"

if [[ "${KEEP_STAGE}" != "true" ]]; then
  rm -rf "${STAGE_ROOT}"
fi
