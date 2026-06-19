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

VERSION="${VERSION:-peak_weighted_v1}"
RUN_ID="${RUN_ID:-experiment2_volume_tail_peak_weighted_v1}"
HORIZONS="${HORIZONS:-1 3 6 12 24}"

EXTRA_ARGS=()
if [[ "${SKIP_DIAGNOSTICS:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--skip-diagnostics)
fi
if [[ "${SKIP_FEATURE_STORE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--skip-feature-store)
fi
if [[ "${OVERWRITE_FEATURE_STORE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--overwrite-feature-store)
fi

"$PYTHON_BIN" scripts/training/run_experiment2_volume_tail.py \
  --version "$VERSION" \
  --run-id "$RUN_ID" \
  --horizons $HORIZONS \
  "${EXTRA_ARGS[@]}"
