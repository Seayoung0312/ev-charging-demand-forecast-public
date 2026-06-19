#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "./venv/bin/python" ]]; then
    PYTHON_BIN="./venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

VERSION="${VERSION:-occupancy_weighted_v1}"
RUN_ID="${RUN_ID:-experiment2_occupancy_weighted_v1}"
HORIZONS="${HORIZONS:-1 3 6 12 24}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/experiments/02_occupancy_weighted_lgbm/occupancy_mean_rate}"

"$PYTHON_BIN" scripts/training/run_experiment2_occupancy_weighted.py \
  --version "$VERSION" \
  --run-id "$RUN_ID" \
  --horizons $HORIZONS \
  --output-root "$OUTPUT_ROOT"
