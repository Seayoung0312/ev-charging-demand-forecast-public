#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHON_BIN="${PYTHON_BIN:-./venv/bin/python}"

"$PYTHON_BIN" scripts/training/run_experiment2_occupancy_weighted.py \
  --run-id experiment2_occupancy_weighted_v1 \
  --version occupancy_weighted_v1 \
  --output-root outputs/experiments/02_peak_weighted_lgbm/models/occupancy_mean_rate \
  --horizons 1 3 6 12 24
