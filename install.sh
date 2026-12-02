#!/usr/bin/env bash
set -euo pipefail

# install.sh - Install cuplyr from source (deprecated, removed in cuplyr 0.4.0)
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/bbtheo/cuplyr/main/install.sh | bash
#   # or locally:
#   ./install.sh [--method=auto|pixi|conda|system] [--dry-run] [--verbose]

# The very first output, before the arguments are read, so --help shows it too.
cat >&2 <<'DEPRECATED'
install.sh is deprecated as of cuplyr 0.3.0 and will be removed in 0.4.0.
Install the package with install.packages("cuplyr"), then run cuplyr_install()
in R to download the GPU runtime (no compiler needed). To build the binding
against your own RAPIDS, run cuplyr_install(source = TRUE, prefix = ...) in R;
the prefix needs the CUDA compiler and headers (cuda-nvcc, cuda-cudart-dev).
Until cuplyr 0.3.0 is on CRAN, install the conda package r-cuplyr, or install
the package from GitHub with pak::pak("bbtheo/cuplyr") and build the binding
with cuplyr_install(source = TRUE, prefix = ...).
DEPRECATED

usage() {
  cat <<'USAGE'
Install cuplyr (GPU-accelerated dplyr backend)

Usage:
  install.sh [OPTIONS]

Options:
  --method=METHOD    Install method: auto, pixi, conda, system (default: auto)
  --conda-prefix=DIR RAPIDS install location (default: /opt/rapids or tmpdir)
  --ref=REF          Git branch/tag to install (default: main)
  --dry-run          Print what would be done without executing
  --verbose          Print detailed progress
  -h, --help         Show this help

Methods:
  auto     Try pixi, then conda, then system (default)
  pixi     Use pixi to manage environment (recommended for contributors)
  conda    Use mamba/conda to install RAPIDS, then build cuplyr
  system   Assume CUDA + cuDF already installed

Examples:
  ./install.sh                          # Auto-detect method
  ./install.sh --method=conda           # Use conda/mamba
  ./install.sh --method=system          # CUDA/cuDF already on system
  ./install.sh --dry-run --verbose      # Preview what would happen
USAGE
}

# --- Defaults ---
METHOD="auto"
CONDA_PREFIX_ARG=""
REF="main"
DRY_RUN=false
VERBOSE=false

# --- Parse arguments ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --method=*) METHOD="${1#*=}"; shift ;;
    --conda-prefix=*) CONDA_PREFIX_ARG="${1#*=}"; shift ;;
    --ref=*) REF="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=true; shift ;;
    --verbose) VERBOSE=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

# --- Helpers ---
log() { echo "==> $*"; }
vlog() { if $VERBOSE; then echo "    $*"; fi; }
run() {
  if $DRY_RUN; then
    echo "[dry-run] $*"
  else
    if $VERBOSE; then
      "$@"
    else
      # Suppress stdout but preserve stderr for errors
      "$@" > /dev/null
    fi
  fi
}

has_cmd() { command -v "$1" > /dev/null 2>&1; }

detect_distro() {
  if [ -f /etc/os-release ]; then
    . /etc/os-release
    echo "$ID"
  else
    echo "unknown"
  fi
}

# --- Method detection ---
# The places configure searches for a system CUDA toolkit.
has_system_cuda() {
  local path
  for path in ${CUDA_HOME:+"$CUDA_HOME"} /usr/local/cuda /opt/cuda /usr/lib/cuda; do
    [ -f "$path/include/cuda.h" ] && return 0
  done
  return 1
}

# Runs after ensure_source, so pixi.toml is looked for in the source tree, not
# in the directory the installer was started from.
detect_method() {
  if has_cmd pixi && [ -f "$SRC_DIR/pixi.toml" ]; then
    echo "pixi"
  elif has_cmd mamba || has_cmd conda; then
    echo "conda"
  elif has_system_cuda; then
    echo "system"
  else
    echo ""
  fi
}

# --- Clone source if needed ---
SRC_DIR=""
ensure_source() {
  # the binding's configure lives in inst/binding (#178); a tree with the old
  # top-level one counts too
  if [ -f "DESCRIPTION" ] && { [ -f "inst/binding/configure" ] || [ -f "configure" ]; }; then
    SRC_DIR="$(pwd)"
    return
  fi

  log "Cloning cuplyr (ref: $REF)..."
  SRC_DIR="$(mktemp -d)/cuplyr"
  run git clone --depth 1 -b "$REF" https://github.com/bbtheo/cuplyr.git "$SRC_DIR"
}

# Where the binding is configured and built: inst/binding, or the top level of a
# tree that still has its configure there (which has nothing to make: the
# package's own install compiles it).
binding_dir() {
  if [ ! -f "$SRC_DIR/inst/binding/configure" ] && [ -f "$SRC_DIR/configure" ]; then
    echo "$SRC_DIR"
  else
    echo "$SRC_DIR/inst/binding"
  fi
}

# Configure and make the binding, then install the package, which carries
# cuplyr.so as binding/cuplyr.so. Expects the environment configure needs.
build_and_install() {
  local bdir
  bdir="$(binding_dir)"

  log "Configuring the cuplyr binding..."
  (cd "$bdir" && run ./configure)

  if [ "$bdir" != "$SRC_DIR" ]; then
    log "Building the cuplyr binding..."
    (cd "$bdir" && run make R_BIN="$(command -v R)")
  fi

  log "Installing cuplyr..."
  (cd "$SRC_DIR" && run R CMD INSTALL .)
}

# --- Install via pixi ---
install_pixi() {
  log "Installing via pixi..."
  if $DRY_RUN; then
    echo "[dry-run] (cd \"$SRC_DIR\" && pixi run install)"
    return
  fi
  cd "$SRC_DIR"
  run pixi run install
}

# --- Detect environment ---
detect_env() {
  # Colab detection (need 2+ signals)
  local colab_signals=0
  [ -d "/content" ] && colab_signals=$((colab_signals + 1))
  [ -n "${COLAB_RELEASE_TAG:-}" ] && colab_signals=$((colab_signals + 1))
  [ -n "${COLAB_GPU:-}" ] && colab_signals=$((colab_signals + 1))
  [ -f "/usr/local/share/jupyter/kernels/ir" ] && colab_signals=$((colab_signals + 1))
  if [ "$colab_signals" -ge 2 ]; then
    echo "colab"
    return
  fi

  # Container
  if [ -f "/.dockerenv" ] || [ -n "${KUBERNETES_SERVICE_HOST:-}" ]; then
    echo "container"
    return
  fi

  # Cloud GPU (non-standard driver path)
  if has_cmd nvidia-smi; then
    if [ -f "/usr/lib64-nvidia/libcuda.so.1" ] || [ -f "/usr/lib/nvidia/libcuda.so.1" ]; then
      if [ ! -f "/usr/lib/x86_64-linux-gnu/libcuda.so.1" ]; then
        echo "cloud_gpu"
        return
      fi
    fi
  fi

  echo "local"
}

# --- Find real NVIDIA driver ---
find_real_driver() {
  for p in /usr/lib64-nvidia /usr/lib/x86_64-linux-gnu; do
    if [ -f "$p/libcuda.so.1" ]; then
      local size
      size=$(stat -c %s "$p/libcuda.so.1" 2>/dev/null || echo 0)
      # Real driver is 30MB+, stubs are <1MB
      if [ "$size" -ge 1000000 ]; then
        echo "$p"
        return
      fi
    fi
  done
  echo ""
}

# --- Disable CUDA stubs ---
disable_stubs() {
  local lib_dir="$1"
  for stub_name in libcuda.so libcuda.so.1; do
    for loc in "$lib_dir/stubs" "$lib_dir"; do
      local stub_path="$loc/$stub_name"
      if [ -f "$stub_path" ]; then
        local size
        size=$(stat -c %s "$stub_path" 2>/dev/null || echo 0)
        # Only disable if it's a stub (small file)
        if [ "$size" -lt 1000000 ]; then
          vlog "Disabling stub: $stub_path"
          mv "$stub_path" "$stub_path.disabled" 2>/dev/null || true
        fi
      fi
    done
  done
}

# --- Install via conda ---
install_conda() {
  log "Installing via conda..."

  local env
  env=$(detect_env)
  vlog "Environment: $env"

  local conda_cmd
  if has_cmd mamba; then conda_cmd="mamba"; else conda_cmd="conda"; fi

  # Use the active environment unless it is base. The default prefix must
  # outlive this script: the built package loads libcudf from it.
  local prefix="$CONDA_PREFIX_ARG"
  if [ -z "$prefix" ] && [ -n "${CONDA_PREFIX:-}" ] && [ "${CONDA_DEFAULT_ENV:-}" != "base" ]; then
    prefix="$CONDA_PREFIX"
  fi
  if [ -z "$prefix" ]; then
    if [ "$env" = "colab" ] || [ "$env" = "cloud_gpu" ]; then
      prefix="/opt/rapids"
    else
      prefix="${XDG_DATA_HOME:-$HOME/.local/share}/cuplyr/rapids"
    fi
  fi

  # `create -y` on an existing environment replaces it; add to it instead.
  local verb="create"
  if [ -d "$prefix/conda-meta" ]; then
    verb="install"
  fi

  # RAPIDS 26.10 on CUDA 13, the series cuplyr is tested on (pixi.toml's
  # default environment). configure needs cuda.h and nvcc, which libcudf alone
  # doesn't bring. Strict channel priority, which many .condarc files set, makes
  # the pinned solve fail, so it is turned off here.
  local channel_args=(--no-channel-priority -c rapidsai -c conda-forge -c nvidia)
  local rapids_pkgs=("libcudf=26.10" "librmm=26.10" "libkvikio=26.10" "cuda-version>=13,<14")
  local cuda_pkgs=(cuda-nvcc cuda-cudart-dev)

  # Dry-run path: print intended commands and exit before filesystem checks.
  if $DRY_RUN; then
    echo "[dry-run] $conda_cmd $verb -y -p \"$prefix\" ${channel_args[*]} ${rapids_pkgs[*]} ${cuda_pkgs[*]}"
    local bdir
    bdir="$(binding_dir)"
    echo "[dry-run] (cd \"$bdir\" && CONDA_PREFIX=\"$prefix\" ./configure)"
    if [ "$bdir" != "$SRC_DIR" ]; then
      echo "[dry-run] (cd \"$bdir\" && make)"
    fi
    echo "[dry-run] (cd \"$SRC_DIR\" && R CMD INSTALL .)"
    return
  fi

  # Cloud: disable stubs before anything
  if [ "$env" = "colab" ] || [ "$env" = "cloud_gpu" ]; then
    if [ -d "$prefix/lib" ]; then
      log "Disabling CUDA stubs..."
      disable_stubs "$prefix/lib"
    fi
  fi

  # Check if RAPIDS already installed
  if [ ! -f "$prefix/include/cudf/types.hpp" ]; then
    log "Installing RAPIDS packages into $prefix ..."

    # No unpinned fallback: an older RAPIDS (25.12 or before) solves but cuplyr
    # can't build against it.
    if ! run "$conda_cmd" "$verb" -y -p "$prefix" "${channel_args[@]}" \
      "${rapids_pkgs[@]}" "${cuda_pkgs[@]}"; then
      echo "ERROR: Could not install RAPIDS 26.10 for CUDA 13 into $prefix" >&2
      echo "Rerun with --verbose to see the solver output." >&2
      exit 1
    fi

    if [ ! -f "$prefix/include/cudf/types.hpp" ]; then
      echo "ERROR: RAPIDS installed into $prefix but cudf headers are missing" >&2
      exit 1
    fi

    # Disable stubs again (conda may recreate them)
    if [ "$env" = "colab" ] || [ "$env" = "cloud_gpu" ]; then
      disable_stubs "$prefix/lib"
    fi
  else
    log "RAPIDS packages found at $prefix"
    if [ ! -x "$prefix/bin/nvcc" ]; then
      log "Installing the CUDA compiler and headers into $prefix ..."
      run "$conda_cmd" install -y -p "$prefix" "${channel_args[@]}" "${cuda_pkgs[@]}"
    fi
  fi

  # Leave CUDA_HOME unset unless the user set it, so configure can take the
  # toolkit from the environment.
  export CONDA_PREFIX="$prefix"
  local cuda_libdir="${CUDA_HOME:-/usr/local/cuda}/lib64"

  # Cloud: configure library paths
  local driver_lib=""
  if [ "$env" = "colab" ] || [ "$env" = "cloud_gpu" ]; then
    driver_lib=$(find_real_driver)
    if [ -z "$driver_lib" ]; then
      echo "ERROR: Could not find real NVIDIA driver" >&2
      exit 1
    fi
    log "Real driver found at: $driver_lib"
    # CRITICAL ORDER: conda lib FIRST (newer libstdc++), then driver, then CUDA
    export LD_LIBRARY_PATH="$prefix/lib:$driver_lib:$cuda_libdir:${LD_LIBRARY_PATH:-}"
    export R_LD_LIBRARY_PATH="$prefix/lib:$driver_lib:$cuda_libdir:${LD_LIBRARY_PATH:-}"

    # Register paths via ldconfig so library() can find them after process startup
    log "Registering library paths via ldconfig..."
    printf '%s\n' "$prefix/lib" "$driver_lib" > /etc/ld.so.conf.d/cuplyr-rapids.conf 2>/dev/null || true
    ldconfig 2>/dev/null || vlog "Warning: Could not run ldconfig (may need sudo)"
  fi

  # Cloud: configure, then patch the binding's Makevars to prepend conda lib and
  # driver RUNPATH before it is built
  if [ -n "$driver_lib" ]; then
    local bdir
    bdir="$(binding_dir)"
    log "Configuring the cuplyr binding..."
    (cd "$bdir" && run ./configure)
    if [ -f "$bdir/src/Makevars" ]; then
      log "Patching Makevars for cloud library paths..."
      # Prepend conda lib (libstdc++) and driver lib (libcuda.so.1) to RUNPATH
      # (no `sed -i.bak`: a Makevars.bak would be installed with the sources and
      # break their hash)
      sed "s|^PKG_LIBS=|PKG_LIBS=-Wl,--enable-new-dtags -Wl,-rpath,$prefix/lib -Wl,-rpath,$driver_lib |" \
        "$bdir/src/Makevars" > "$bdir/src/Makevars.new" \
        && mv "$bdir/src/Makevars.new" "$bdir/src/Makevars"
      # Clean stale build artifacts to force relink
      rm -f "$bdir"/src/*.o "$bdir"/src/*.so 2>/dev/null || true
    fi
    if [ "$bdir" != "$SRC_DIR" ]; then
      log "Building the cuplyr binding..."
      (cd "$bdir" && run make R_BIN="$(command -v R)")
    fi
    log "Installing cuplyr..."
    (cd "$SRC_DIR" && run R CMD INSTALL .)
  else
    build_and_install
  fi
}

# --- Install via system ---
install_system() {
  log "Installing from system dependencies..."

  if $DRY_RUN; then
    local bdir
    bdir="$(binding_dir)"
    echo "[dry-run] (cd \"$bdir\" && ./configure)"
    if [ "$bdir" != "$SRC_DIR" ]; then
      echo "[dry-run] (cd \"$bdir\" && make)"
    fi
    echo "[dry-run] (cd \"$SRC_DIR\" && R CMD INSTALL .)"
    return
  fi

  # configure searches for CUDA and explains what is missing.
  build_and_install
}

# --- Main ---
main() {
  log "cuplyr installer"

  # Check R is available
  if ! has_cmd R; then
    echo "ERROR: R not found. Install R >= 4.3 first." >&2
    echo "  https://cran.r-project.org/" >&2
    exit 1
  fi

  # Check R packages
  log "Checking R dependencies..."
  if ! $DRY_RUN; then
    R --no-save --no-restore -e '
      needed <- c("Rcpp", "dplyr", "rlang", "vctrs", "pillar", "glue", "cli", "tidyselect", "tibble")
      missing <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]
      if (length(missing) > 0) {
        message("Installing missing R packages: ", paste(missing, collapse = ", "))
        install.packages(missing, repos = "https://cloud.r-project.org")
      }
    '
  fi

  # Detect method
  if [ "$METHOD" = "auto" ]; then
    ensure_source
    METHOD=$(detect_method)
    if [ -z "$METHOD" ]; then
      echo "ERROR: Could not auto-detect install method." >&2
      echo "" >&2
      echo "Options:" >&2
      echo "  1. Install pixi: curl -fsSL https://pixi.sh/install.sh | bash" >&2
      echo "  2. Install mamba: https://mamba.readthedocs.io/" >&2
      echo "  3. Install CUDA + cuDF, then: ./install.sh --method=system" >&2
      exit 1
    fi
    log "Auto-detected method: $METHOD"
  else
    ensure_source
  fi

  case "$METHOD" in
    pixi) install_pixi ;;
    conda) install_conda ;;
    system) install_system ;;
    *) echo "Unknown method: $METHOD" >&2; exit 1 ;;
  esac

  log "Done!"
  echo ""
  echo "Verify installation:"
  echo '  R -e "library(cuplyr); verify_installation()"'
}

main
