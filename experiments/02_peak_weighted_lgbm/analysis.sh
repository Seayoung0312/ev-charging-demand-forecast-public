#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

VOLUME_ROOT="${VOLUME_ROOT:-outputs/experiments/volume}"
DIAGNOSTICS_ROOT="${DIAGNOSTICS_ROOT:-outputs/experiments/diagnostics}"

./venv/bin/python scripts/analysis/diagnose_lgbm_volume_quantiles.py \
  --volume-root "$VOLUME_ROOT" \
  --preprocessor to_be \
  --model-key lgbm \
  --model-file-key lgbm \
  --version peak_weighted_v1 \
  --horizons 1 3 6 12 24 \
  --output-dir "$DIAGNOSTICS_ROOT/volume_lgbm_peak_weighted_v1_quantile_diagnosis" \
  --save-predictions

./venv/bin/python scripts/analysis/make_lgbm_volume_error_contribution.py \
  --bucket-metrics "$DIAGNOSTICS_ROOT/volume_lgbm_peak_weighted_v1_quantile_diagnosis/lgbm_volume_quantile_bucket_metrics.csv" \
  --output-dir "$DIAGNOSTICS_ROOT/volume_lgbm_peak_weighted_v1_error_contribution"

./venv/bin/python scripts/analysis/compare_volume_experiment2_tail.py \
  --baseline-metrics "$DIAGNOSTICS_ROOT/volume_lgbm_quantile_diagnosis/lgbm_volume_quantile_metrics.csv" \
  --candidate-metrics "$DIAGNOSTICS_ROOT/volume_lgbm_peak_weighted_v1_quantile_diagnosis/lgbm_volume_quantile_metrics.csv" \
  --output-dir "$DIAGNOSTICS_ROOT/volume_experiment2_comparison"

./venv/bin/python scripts/analysis/plot_experiment_feature_importance.py \
  --model-root "$VOLUME_ROOT" \
  --experiment-name to_be_lgbm_peak_weighted_v1 \
  --horizons 1 3 6 12 24 \
  --combined-top-n 12 \
  --output-dir outputs/experiments/02_peak_weighted_lgbm/figures \
  --diagnostics-dir outputs/experiments/02_peak_weighted_lgbm/diagnostics \
  --prefix lgbm_peak_weighted

./venv/bin/python scripts/analysis/plot_validation_station_timeseries_cases.py \
  --horizon 24 \
  --window-hours 48 \
  --low-window-min-std 3.0 \
  --output-dir outputs/experiments/02_peak_weighted_lgbm/figures \
  --diagnostics-dir outputs/experiments/02_peak_weighted_lgbm/diagnostics \
  --prefix lgbm_peak_weighted_validation

./venv/bin/python scripts/analysis/summarize_segment_metrics.py \
  --predictions "$DIAGNOSTICS_ROOT/volume_lgbm_peak_weighted_v1_quantile_diagnosis/lgbm_volume_validation_predictions.parquet" \
  --membership outputs/demand_vol_2x2_kmeans_k3_membership.csv \
  --output-dir outputs/experiments/02_peak_weighted_lgbm/diagnostics \
  --prefix lgbm_peak_weighted
