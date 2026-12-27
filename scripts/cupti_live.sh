#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( EUID == 0 )); then echo 'Run without sudo. Only the probe needs it.' >&2; exit 1; fi
if [[ ! -x monitoring/state/cupti-live ]]; then echo 'Run bash scripts/build_cupti.sh first.' >&2; exit 1; fi
options=()
if [[ "${1:-}" == --non-interactive ]]; then options=(-n); fi
sudo "${options[@]}" -- "$PWD/monitoring/state/cupti-live" --stream | .venv/bin/python scripts/cupti_metrics.py
