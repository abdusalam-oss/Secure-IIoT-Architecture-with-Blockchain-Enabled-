#!/usr/bin/env bash
set -euo pipefail
CONFIG_PATH="${1:-configs/default.yaml}"
python -m src.main --config "${CONFIG_PATH}" blockchain-benchmark
