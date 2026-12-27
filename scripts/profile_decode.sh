#!/usr/bin/env bash
# Run only from the owner's normal terminal. No sudoers, file capabilities or driver edits.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( EUID == 0 )); then echo 'Run as your regular user.' >&2; exit 1; fi
if [[ ! -r monitoring/state/decode_range.so ]]; then bash scripts/build_decode_range.sh; fi
echo 'This process runs as your account with temporary CAP_PERFMON. No services will be started.'
/usr/bin/sudo -- /usr/bin/setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups \
  --bounding-set=-all,+perfmon --inh-caps=-all,+perfmon --ambient-caps=-all,+perfmon \
  --no-new-privs --reset-env "$PWD/.venv/bin/python" -I -u "$PWD/scripts/profile_decode.py" measure
