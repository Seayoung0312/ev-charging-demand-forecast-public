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

HORIZONS="${HORIZONS:-1 3 6 12 24}"
TRIAL_ARGS=()
if [[ -n "${TUNING_TRIALS:-}" ]]; then
  TRIAL_ARGS=(--tuning-trials "$TUNING_TRIALS")
fi

VOLUME_SEGMENTS=(D_high_V_high D_high_V_low D_low_V_high D_low_V_low)
OCCUPANCY_SEGMENTS=(O_high_CV_high O_high_CV_low O_low_CV_high O_low_CV_low)

"$PYTHON_BIN" scripts/training/run_segmented_lgbm.py \
  --run-id segmented_lgbm_v1 \
  --version segmented_v1 \
  --membership outputs/all_station_best_candidate_membership.csv \
  --segment-column demand_vol_2x2 \
  --base-config configs/bases/to_be.yaml \
  --model-config configs/models/lgbm_full_basic.yaml \
  --horizons $HORIZONS \
  --output-root outputs/experiments/03_segmented_lgbm/volume \
  --segment-data-root data/experiments/feb2023_holdout/segments/demand_vol_2x2 \
  "${TRIAL_ARGS[@]}"

"$PYTHON_BIN" scripts/analysis/compute_segmented_overall_metrics.py \
  --output-root outputs/experiments/03_segmented_lgbm/volume \
  --version segmented_v1 \
  --segments "${VOLUME_SEGMENTS[@]}" \
  --out-dir outputs/experiments/03_segmented_lgbm/metrics/volume

"$PYTHON_BIN" scripts/training/run_segmented_lgbm.py \
  --run-id occupancy_segmented_lgbm_v1 \
  --version occupancy_segmented_v1 \
  --membership outputs/occupancy_segmentation_membership.csv \
  --segment-column occ_cv_2x2 \
  --base-config configs/bases/to_be_occupancy.yaml \
  --model-config configs/models/lgbm_full_basic.yaml \
  --horizons $HORIZONS \
  --output-root outputs/experiments/03_segmented_lgbm/occupancy_mean_rate \
  --segment-data-root data/experiments/feb2023_holdout/segments/occ_cv_2x2_occupancy_segmented_v1 \
  "${TRIAL_ARGS[@]}"

"$PYTHON_BIN" scripts/analysis/compute_segmented_overall_metrics.py \
  --output-root outputs/experiments/03_segmented_lgbm/occupancy_mean_rate \
  --version occupancy_segmented_v1 \
  --segments "${OCCUPANCY_SEGMENTS[@]}" \
  --out-dir outputs/experiments/03_segmented_lgbm/metrics/occupancy_mean_rate
