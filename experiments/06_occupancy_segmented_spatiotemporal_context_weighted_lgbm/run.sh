#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHON_BIN="${PYTHON_BIN:-./venv/bin/python}"
SEGMENTS=(O_high_CV_high O_high_CV_low O_low_CV_high O_low_CV_low)

"$PYTHON_BIN" scripts/training/run_segmented_lgbm.py \
  --run-id occupancy_segmented_spatiotemporal_context_weighted_lgbm_v1 \
  --version occupancy_segmented_spatiotemporal_context_weighted_v1 \
  --membership outputs/occupancy_segmentation_membership.csv \
  --segment-column occ_cv_2x2 \
  --base-config configs/bases/to_be_occupancy_spatiotemporal_context.yaml \
  --model-config configs/models/lgbm_segment_peak_profile_weighted.yaml \
  --tuning-trials 10 \
  --horizons 1 3 6 12 24 \
  --output-root outputs/experiments/06_segmented_spatiotemporal_context_weighted_lgbm/occupancy_mean_rate \
  --segment-data-root data/experiments/feb2023_holdout/segments/occ_cv_2x2_occupancy_spatiotemporal_context_weighted_v1 \
  --overwrite-segment-data

"$PYTHON_BIN" scripts/analysis/compute_segmented_overall_metrics.py \
  --output-root outputs/experiments/06_segmented_spatiotemporal_context_weighted_lgbm/occupancy_mean_rate \
  --version occupancy_segmented_spatiotemporal_context_weighted_v1 \
  --segments "${SEGMENTS[@]}" \
  --out-dir outputs/experiments/06_segmented_spatiotemporal_context_weighted_lgbm/metrics/occupancy_mean_rate \
  --comparison-csv outputs/experiments/05_segmented_spatiotemporal_context_lgbm/metrics/occupancy_mean_rate/overall_metrics_by_horizon.csv
