#!/usr/bin/env bash
set -euo pipefail
CONFIG_PATH="${1:-configs/cross_dataset.yaml}"
python -m src.main --config "${CONFIG_PATH}" cross-dataset
