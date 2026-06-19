#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHON_BIN="${PYTHON_BIN:-./venv/bin/python}"
SEGMENT_DATA_ROOT="${SEGMENT_DATA_ROOT:-data/experiments/feb2023_holdout/segments/demand_vol_2x2}"

TRAIN_CMD=(
  "$PYTHON_BIN" scripts/training/run_segmented_lgbm.py
  --run-id segmented_weighted_lgbm_v1 \
  --version segmented_weighted_v1 \
  --membership outputs/all_station_best_candidate_membership.csv \
  --segment-column demand_vol_2x2 \
  --base-config configs/bases/to_be.yaml \
  --model-config configs/models/lgbm_full_basic.yaml \
  --enable-target-quantile-weight \
  --horizons 1 3 6 12 24 \
  --output-root outputs/experiments/04_segmented_weighted_lgbm/volume \
  --segment-data-root "$SEGMENT_DATA_ROOT"
)
if [[ "${OVERWRITE_SEGMENT_DATA:-0}" == "1" || "${OVERWRITE_SEGMENT_DATA:-0}" == "true" ]]; then
  TRAIN_CMD+=(--overwrite-segment-data)
fi

"${TRAIN_CMD[@]}"

"$PYTHON_BIN" scripts/analysis/compute_segmented_overall_metrics.py \
  --output-root outputs/experiments/04_segmented_weighted_lgbm/volume \
  --version segmented_weighted_v1 \
  --out-dir outputs/experiments/04_segmented_weighted_lgbm/metrics \
  --comparison-csv outputs/experiments/03_segmented_lgbm/metrics/segmented_routed_overall_metrics_by_horizon.csv
