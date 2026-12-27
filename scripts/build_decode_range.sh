#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
nvidia="$PWD/.venv/lib/python3.12/site-packages/nvidia"
g++ -std=c++17 -Wall -Wextra -O2 -shared -fPIC -I"$nvidia/cuda_cupti/include" -I"$nvidia/cuda_runtime/include" \
    -Wl,--disable-new-dtags,-rpath,"$nvidia/cuda_cupti/lib" -L"$nvidia/cuda_cupti/lib" \
    scripts/decode_range.cpp -l:libcupti.so.12 -lcuda -o monitoring/state/decode_range.so
