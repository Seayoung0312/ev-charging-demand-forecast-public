#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

./venv/bin/python scripts/training/run_baseline_matrix.py \
  --version v1 \
  --run-id baseline_matrix_v1 \
  --targets volume occupancy_mean_rate \
  --horizons 1 3 6 12 24 \
  --preprocessors as_is to_be \
  --models arx lgbm xgb
