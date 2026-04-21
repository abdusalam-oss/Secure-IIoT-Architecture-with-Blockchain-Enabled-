#!/usr/bin/env bash
set -euo pipefail
CONFIG_PATH="${1:-configs/default.yaml}"
RUN_DIR="${2:?run directory is required}"
python -m src.main --config "${CONFIG_PATH}" evaluate --run-dir "${RUN_DIR}"
