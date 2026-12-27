#!/usr/bin/env bash
# Regenerate derived charts and tables only, without starting services.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
cap=experiments/04-capacity
batch=experiments/02-batching
python3 scripts/report_demo.py experiments
python3 scripts/load_report.py "$cap/slots-04"
python3 scripts/load_report.py "$cap/slots-32"
python3 scripts/compare_limits.py "$cap/slots-04" "$cap/slots-32"
python3 scripts/report_04.py "$cap/slots-64"
python3 scripts/plot_04.py "$cap/slots-64"
python3 scripts/report_decode.py "$batch/decode-validate"
python3 scripts/plot_decode.py "$batch/decode-measure"
python3 scripts/report_dram_paths.py "$batch/decode-scale"
python3 scripts/plot_decode_l2.py "$batch/decode-paths"
python3 scripts/build_presentation.py
python3 scripts/build_replay.py
