#!/usr/bin/env bash
# Build as current account. Only the measurement process gets temporary PERFMON.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( EUID == 0 )); then echo 'Run as your regular user.' >&2; exit 1; fi
if (( $# > 1 )); then exit 2; fi
case "${1:-}" in ""|--decode|--check) ;; *) echo "Use --check, --decode or no arguments"; exit 2 ;; esac
nvidia="$PWD/.venv/lib/python3.12/site-packages/nvidia"
g++ -std=c++17 -Wall -Wextra -O2 -shared -fPIC -DDRAM_CROSSCHECK \
    -I"$nvidia/cuda_cupti/include" -I"$nvidia/cuda_runtime/include" \
    -Wl,--disable-new-dtags,-rpath,"$nvidia/cuda_cupti/lib" -L"$nvidia/cuda_cupti/lib" \
    scripts/decode_range.cpp -l:libcupti.so.12 -lcuda -o monitoring/state/dram_crosscheck.so
if [[ ${1:-} == --check ]]; then
    exec "$PWD/.venv/bin/python" -I -B scripts/check_dram_paths.py --check
fi
echo 'Using temporary CAP_PERFMON as your regular account. No services started.'
/usr/bin/sudo -- /usr/bin/setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups \
  --bounding-set=-all,+perfmon --inh-caps=-all,+perfmon --ambient-caps=-all,+perfmon \
  --no-new-privs --reset-env "$PWD/.venv/bin/python" -I -B -u "$PWD/scripts/check_dram_paths.py" "$@"
