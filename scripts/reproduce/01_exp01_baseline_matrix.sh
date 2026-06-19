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

VERSION="${VERSION:-v1}"
RUN_ID="${RUN_ID:-baseline_matrix_v1}"
TARGETS="${TARGETS:-volume occupancy_mean_rate}"
HORIZONS="${HORIZONS:-1 3 6 12 24}"
PREPROCESSORS="${PREPROCESSORS:-as_is to_be}"
MODELS="${MODELS:-arx lgbm xgb}"

"$PYTHON_BIN" scripts/training/run_baseline_matrix.py \
  --version "$VERSION" \
  --run-id "$RUN_ID" \
  --targets $TARGETS \
  --horizons $HORIZONS \
  --preprocessors $PREPROCESSORS \
  --models $MODELS
