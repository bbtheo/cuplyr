# Shared setup for the tools/ scripts. Source it; don't execute it.
#
# Every worktree (feature, integration, main checkout) shares one pixi env and
# one set of GPU locks, both anchored at the MAIN checkout. Worktrees never run
# `pixi` themselves: the env's metadata pins the main pixi.toml path, so a
# `pixi run` from a worktree risks re-installing into the shared env.
#
# One exception: a tree without a `.git` (file or directory) at its root is an
# export, a copy of the sources such as tools/runtime-check tests (#391). Git is
# not asked about it (a copy nested in some other repository must never borrow
# that repository's lock directory); CUPLYR_CHECKOUT is 0, the four variables
# below that name the main checkout are UNSET (an inherited value must not point
# an export at the real one), nothing is created, and there is no default pixi
# manifest. An export never takes a lock of its own: tools/gpu-run runs a
# command there only under a lock a caller already holds, and the tools whose
# state lives in the main checkout call cuplyr_require_checkout and refuse.

set -euo pipefail

# The worktree is the one this script lives in, NOT the caller's cwd: an agent
# calling /path/to/cuplr-wt/<id>/tools/test-file always tests <id>, wherever
# its shell happens to be.
CUPLYR_WT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# -L too: a dangling .git link is a broken checkout (git stops it), not an export
if [[ -e "$CUPLYR_WT_ROOT/.git" || -L "$CUPLYR_WT_ROOT/.git" ]]; then
  CUPLYR_CHECKOUT=1
  _common="$(git -C "$CUPLYR_WT_ROOT" rev-parse --path-format=absolute --git-common-dir)"
  CUPLYR_MAIN="$(dirname "$_common")"
  CUPLYR_LOCK_DIR="$_common/cuplyr-locks"
  CUPLYR_PARITY_DIR="$CUPLYR_MAIN/scratchpad/parity"
  CUPLYR_WT_PARENT="$(dirname "$CUPLYR_MAIN")/cuplr-wt"
else
  CUPLYR_CHECKOUT=0
  unset CUPLYR_MAIN CUPLYR_LOCK_DIR CUPLYR_PARITY_DIR CUPLYR_WT_PARENT
fi
# The one long-lived branch. Feature branches start from origin's copy and
# land on it through a pull request (tools/merge-queue).
CUPLYR_TRUNK="main"
[[ "$CUPLYR_CHECKOUT" == 0 ]] || mkdir -p "$CUPLYR_LOCK_DIR"

# Which pixi environment the tools run in. Default: the main checkout's
# pixi.toml, default environment (what every worktree and the merge gate use).
#   CUPLYR_PIXI_MANIFEST  path to a pixi.toml       (default: $CUPLYR_MAIN/pixi.toml)
#   CUPLYR_PIXI_ENV       environment name in it    (default: default)
# Each of the two is taken from the first of these that sets it:
#   1. the variable itself, in the caller's environment;
#   2. the environment pixi activated, when the tools run under `pixi run -e X`
#      or `pixi shell -e X` (PIXI_PROJECT_MANIFEST and PIXI_ENVIRONMENT_NAME,
#      only when BOTH are set: half a pair is not something pixi activated), so
#      `pixi run -e rapids2602 conformance` runs on 26.02;
#   3. a worktree's untracked .cuplyr-env file at its root (KEY=VALUE lines),
#      which pins a worktree to an environment when nothing above says otherwise;
#   4. the default above.
_file_manifest=""
_file_env=""
if [[ -f "$CUPLYR_WT_ROOT/.cuplyr-env" ]]; then
  while IFS='=' read -r _k _v || [[ -n "$_k" ]]; do
    case "$_k" in
      CUPLYR_PIXI_MANIFEST) _file_manifest="$_v" ;;
      CUPLYR_PIXI_ENV) _file_env="$_v" ;;
    esac
  done < "$CUPLYR_WT_ROOT/.cuplyr-env"
fi
_pixi_manifest=""
_pixi_env=""
if [[ -n "${PIXI_PROJECT_MANIFEST:-}" && -n "${PIXI_ENVIRONMENT_NAME:-}" ]]; then
  _pixi_manifest="$PIXI_PROJECT_MANIFEST"
  _pixi_env="$PIXI_ENVIRONMENT_NAME"
fi
CUPLYR_PIXI_MANIFEST="${CUPLYR_PIXI_MANIFEST:-${_pixi_manifest:-${_file_manifest:-${CUPLYR_MAIN:+$CUPLYR_MAIN/pixi.toml}}}}"
CUPLYR_PIXI_ENV="${CUPLYR_PIXI_ENV:-${_pixi_env:-${_file_env:-default}}}"
export CUPLYR_PIXI_MANIFEST CUPLYR_PIXI_ENV

# For a tool whose state lives in the main checkout or on GitHub: stop in an
# export, before anything else runs. Call it right after sourcing this file.
cuplyr_require_checkout() {
  [[ "$CUPLYR_CHECKOUT" == 1 ]] && return 0
  echo "tools/$(basename "$0"): needs a git checkout (it works on the main checkout, its locks or GitHub); $CUPLYR_WT_ROOT is not one" >&2
  exit 1
}

cuplyr_activate_env() {
  if [[ -z "${CUPLYR_ENV_ACTIVE:-}" ]]; then
    if [[ -z "$CUPLYR_PIXI_MANIFEST" ]]; then
      echo "tools/$(basename "$0"): no pixi manifest: $CUPLYR_WT_ROOT is not a git checkout, so there is no default one (set CUPLYR_PIXI_MANIFEST, or run inside an active environment with CUPLYR_ENV_ACTIVE=1)" >&2
      exit 1
    fi
    # conda activation scripts reference unset variables; relax -u for them.
    set +u
    eval "$(pixi shell-hook --manifest-path "$CUPLYR_PIXI_MANIFEST" -e "$CUPLYR_PIXI_ENV")"
    set -u
    export CUPLYR_ENV_ACTIVE=1
  fi
}

# Compiler diagnostics for a text that is posted publicly (the merge gate's
# summary): reads stdin, drops the directory in front of a header under
# .../include/ and in front of inst/binding/ (the environment's and the build
# copy's absolute paths), then the user's home directory. A line without an
# absolute path comes out unchanged.
cuplyr_scrub_paths() {
  local line
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="$(sed -E -e 's#/[^ :]*/include/#.../include/#g' -e 's#/[^ :]*/inst/binding/##g' <<< "$line")"
    if [[ -n "${HOME:-}" && "$HOME" != / ]]; then line="${line//"$HOME"/\~}"; fi
    printf '%s\n' "$line"
  done
}

# The compiler error lines of build output FILE, once each, in order: one
# pattern for tools/check-deprecations (which counts them) and tools/merge-gate
# (which posts them). `: error:` lines, and `: fatal error:` ones: a header the
# release lacks (`probe.cpp:1:10: fatal error: x.hpp: No such file or
# directory`), or a compiler killed for lack of memory (`g++: fatal error:
# Killed signal terminated program cc1plus`). Warnings, compile commands and
# make's `Error 1` lines are not errors here.
CUPLYR_COMPILER_ERROR_RE=': (fatal )?error:'
cuplyr_compiler_errors() {
  { grep -E -- "$CUPLYR_COMPILER_ERROR_RE" "$1" || true; } | awk '!seen[$0]++'
}

# Compiles are CPU-only and happen outside the GPU lock where possible
# (tools/build); parallelize them.
export MAKEFLAGS="${MAKEFLAGS:--j8}"

# pkgbuild/pkgload default to debug builds (-O0), 2.5-5x slower than the -O2
# build perf baselines are recorded with. Turn the extra debug flags off for
# every compile path that goes through a tool.
export PKG_BUILD_EXTRA_FLAGS=false

# A GPU switched off in the caller's shell (CUPLYR_DISABLE_GPU) must not turn
# a test run into skips: every tool runs with the GPU on (#315), tools/r and
# tools/site included. The one exception is `tools/check --no-gpu`, which
# exports the switch together with CUPLYR_CHECK_NO_BINDING=1 and then runs R
# CMD check through tools/gpu-run, which sources this file a second time: while
# that marker is set the switch stays.
[[ -n "${CUPLYR_CHECK_NO_BINDING:-}" ]] || unset CUPLYR_DISABLE_GPU

# The C++ binding this worktree built (tools/build). The package is pure R and
# loads the binding from CUPLYR_BINDING, so every tool and every child R process
# runs on this worktree's own build. Unconditional: a value inherited from
# another worktree's shell must never win.
export CUPLYR_BINDING="$CUPLYR_WT_ROOT/inst/binding/cuplyr.so"
