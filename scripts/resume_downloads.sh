#!/usr/bin/env bash
# Fetch project inputs only. Re-run after a network interruption or a reboot.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
mkdir -p downloads/metadata
if [[ -s downloads/SHA256SUMS && -s downloads/requirements.lock ]]; then
    if (cd downloads && sha256sum --check --quiet SHA256SUMS); then
        printf '%s\n' 'All files in the completed download manifest are verified.'
        exit 0
    fi
fi

python3 -B -u scripts/fetch_demo.py torch model monitoring dashboard
python3 -B -u scripts/fetch_runtime.py &
runtime_pid=$!
python3 -B -u scripts/fetch_wheels.py &
wheels_pid=$!
status=0
wait "$runtime_pid" || status=$?
wait "$wheels_pid" || status=$?
if (( status != 0 )); then exit "$status"; fi
python3 -B -u scripts/verify_downloads.py
