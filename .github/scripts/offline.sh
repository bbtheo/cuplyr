#!/usr/bin/env bash
# Run a command with the network cut, as the same user and environment.
#
#   .github/scripts/offline.sh <command> [args...]
#
# R CMD check has to run as a CRAN machine without internet would: no
# download can sneak in. The cut is proven first, inside it: a fetch of a CRAN
# URL must fail, or this script exits non-zero before running the command.
#
# Linux: a new network namespace (unshare --net) with only a loopback device.
#   Needs root, so it goes through sudo; unprivileged `unshare -rn` is blocked
#   by AppArmor on ubuntu-24.04 runners and would run R as the namespace's
#   root. sudo resets PATH (secure_path) and HOME, so those are passed
#   explicitly and the rest of the environment with -E; the command then drops
#   back to the runner's uid/gid.
# macOS: sandbox-exec with a profile that denies outbound IP traffic (loopback
#   stays allowed, and so do unix sockets).
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: offline.sh <command> [args...]" >&2
  exit 2
fi

# Runs inside the cut: prove it, then run the command.
inside() {
  if curl -sS --max-time 10 -o /dev/null https://cloud.r-project.org/ 2>/dev/null; then
    echo "offline.sh: the network is NOT cut: https://cloud.r-project.org/ answered" >&2
    exit 1
  fi
  echo "offline.sh: the network is cut (https://cloud.r-project.org/ is unreachable)"
  exec "$@"
}

if [[ "${1:-}" == "--inside" ]]; then
  shift
  inside "$@"
fi

self="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

case "$(uname -s)" in
  Linux)
    # sudo-rs (the default on Ubuntu 25.10 and later) has no `sudo -E`.
    if [[ -e /usr/bin/sudo.ws ]]; then sudo update-alternatives --set sudo /usr/bin/sudo.ws; fi
    exec sudo -E env "PATH=$PATH" "HOME=$HOME" \
      unshare --net \
      bash -c 'ip link set lo up && exec setpriv --reuid "$1" --regid "$2" --init-groups -- "${@:3}"' \
      _ "$(id -u)" "$(id -g)" bash "$self" --inside "$@"
    ;;
  Darwin)
    exec sandbox-exec \
      -p '(version 1)(allow default)(deny network-outbound (remote ip))(allow network-outbound (remote ip "localhost:*"))' \
      bash "$self" --inside "$@"
    ;;
  *)
    echo "offline.sh: unsupported system $(uname -s)" >&2
    exit 2
    ;;
esac
