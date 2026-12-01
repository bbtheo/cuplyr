#!/usr/bin/env bash
# Fail if any part of the GPU stack is on this machine or in this checkout.
# The CRAN-style check must run where none of it exists, so a green run proves
# the package builds and checks without it. Prints what it looked for.
set -u

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
found=0

report() { echo "FOUND: $*"; found=1; }

echo "no-gpu-stack: checking $(uname -s)"

echo "- nvcc on PATH"
if command -v nvcc >/dev/null 2>&1; then report "nvcc at $(command -v nvcc)"; fi

echo "- CUPLYR_BINDING in the environment"
if [ -n "${CUPLYR_BINDING:-}" ]; then report "CUPLYR_BINDING=$CUPLYR_BINDING"; fi

echo "- binding/cuplyr.so in the checkout"
for f in "$root"/binding/cuplyr.so "$root"/binding/cuplyr.dylib; do
  if [ -e "$f" ]; then report "$f"; fi
done

if [ "$(uname -s)" = Linux ]; then
  echo "- linker cache: libcudart, libcuda.so, libcudf, librmm"
  hits="$(ldconfig -p 2>/dev/null | grep -E 'libcudart|libcuda\.so|libcudf|librmm' || true)"
  if [ -n "$hits" ]; then report "in the linker cache:"; echo "$hits"; fi

  echo "- toolkit directories: /usr/local/cuda*, /opt/cuda*, /opt/rapids*"
  for d in /usr/local/cuda* /opt/cuda* /opt/rapids*; do
    if [ -e "$d" ]; then report "$d"; fi
  done

  echo "- dpkg packages named cuda, nvidia-cuda or libcudf"
  if command -v dpkg-query >/dev/null 2>&1; then
    # Installed package names only, so a description never matches.
    pk="$(dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' 2>/dev/null \
          | awk '$1 ~ /^i/ {print $2}' \
          | grep -E '(^|-)cuda|^nvidia-cuda|libcudf' || true)"
    if [ -n "$pk" ]; then report "dpkg packages:"; echo "$pk"; fi
  else
    echo "  (no dpkg on this system)"
  fi
else
  echo "- libraries under /usr/local and /opt/homebrew"
  hits="$(find /usr/local /opt/homebrew \( -name 'libcudart*' -o -name 'libcuda.*' \
          -o -name 'libcudf*' -o -name 'librmm*' \) 2>/dev/null | head -20)"
  if [ -n "$hits" ]; then report "libraries:"; echo "$hits"; fi
fi

if [ "$found" -ne 0 ]; then
  echo "no-gpu-stack: FAILED, the GPU stack is present"
  exit 1
fi
echo "no-gpu-stack: ok, none of it is present"
