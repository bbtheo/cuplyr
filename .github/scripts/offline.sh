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
#   stays allowed, and so do unix sockets) and the socket of mDNSResponder, so a
#   name lookup fails as it does in the Linux namespace.
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: offline.sh <command> [args...]" >&2
  exit 2
fi

# Runs inside the cut: prove it, then run the command.
# Two fetches must fail: a CRAN URL (a name lookup: macOS denies the resolver's
# socket, Linux has no route) and a literal IP address (no lookup: the macOS IP
# rule, the Linux namespace). Only a failure to resolve (curl exit 6), to
# connect (7) or a timeout (28) counts as cut, and the IP fetch can't fail to
# resolve: a missing curl, a TLS error or any other exit is an unexpected state,
# not proof.
inside() {
  if ! command -v curl >/dev/null 2>&1; then
    echo "offline.sh: curl is missing, so the cut can't be proven" >&2
    exit 1
  fi
  local url rc
  # The second is one of Cloudflare's anycast addresses (1.1.1.1).
  for url in https://cloud.r-project.org/ https://1.1.1.1/; do
    rc=0
    curl -sS --max-time 10 -o /dev/null "$url" 2>/dev/null || rc=$?
    case "$url:$rc" in
      *:0)
        echo "offline.sh: the network is NOT cut: $url answered" >&2
        exit 1
        ;;
      https://cloud.r-project.org/:6|*:7|*:28)
        echo "offline.sh: $url is unreachable (curl exit $rc)"
        ;;
      *)
        echo "offline.sh: unexpected curl exit $rc for $url: can't tell whether the network is cut" >&2
        exit 1
        ;;
    esac
  done
  echo "offline.sh: the network is cut"
  exec "$@"
}

if [[ "${1:-}" == "--inside" ]]; then
  shift
  inside "$@"
fi

self="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

case "$(uname -s)" in
  Linux)
    # sudo-rs (the default on Ubuntu 25.10 and later) has no `sudo -E`. Switching
    # the machine's sudo is for the CI runner only, never for someone's own box.
    if [[ -e /usr/bin/sudo.ws && "${GITHUB_ACTIONS:-}" == "true" ]]; then
      sudo update-alternatives --set sudo /usr/bin/sudo.ws
    fi
    # sudo also sets USER and LOGNAME to root: pass them like PATH and HOME.
    exec sudo -E env "PATH=$PATH" "HOME=$HOME" \
      "USER=${USER:-$(id -un)}" "LOGNAME=${LOGNAME:-$(id -un)}" \
      unshare --net \
      bash -c 'ip link set lo up && exec setpriv --reuid "$1" --regid "$2" --init-groups -- "${@:3}"' \
      _ "$(id -u)" "$(id -g)" bash "$self" --inside "$@"
    ;;
  Darwin)
    exec sandbox-exec \
      -p '(version 1)(allow default)(deny network-outbound (remote ip))(allow network-outbound (remote ip "localhost:*"))(deny network-outbound (literal "/private/var/run/mDNSResponder"))' \
      bash "$self" --inside "$@"
    ;;
  *)
    echo "offline.sh: unsupported system $(uname -s)" >&2
    exit 2
    ;;
esac
