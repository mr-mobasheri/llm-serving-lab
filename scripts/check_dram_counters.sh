#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
nvidia="$PWD/.venv/lib/python3.12/site-packages/nvidia"
g++ -std=c++17 -Wall -Wextra -I"$nvidia/cuda_cupti/include" -I"$nvidia/cuda_runtime/include" \
    -Wl,--disable-new-dtags,-rpath,"$nvidia/cuda_cupti/lib" -L"$nvidia/cuda_cupti/lib" \
    scripts/check_dram_counters.cpp -l:libcupti.so.12 -o monitoring/state/check-dram-counters
monitoring/state/check-dram-counters AD107
