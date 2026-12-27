#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")/../.."
.venv/bin/python -u scripts/demo.py 2
