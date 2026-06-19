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

TARGETS="${TARGETS:-volume occupancy}"
HORIZONS="${HORIZONS:-1 3 6 12 24}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/experiments/final_test/exp03_segmented_lgbm}"

EXTRA_ARGS=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--overwrite)
fi

"$PYTHON_BIN" scripts/training/run_final_segmented_test.py \
  --targets $TARGETS \
  --horizons $HORIZONS \
  --output-dir "$OUTPUT_DIR" \
  "${EXTRA_ARGS[@]}"
