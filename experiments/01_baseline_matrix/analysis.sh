#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

VOLUME_ROOT="${VOLUME_ROOT:-outputs/experiments/volume}"
RUNS_ROOT="${RUNS_ROOT:-outputs/experiments/runs}"
DIAGNOSTICS_ROOT="${DIAGNOSTICS_ROOT:-outputs/experiments/diagnostics}"

./venv/bin/python scripts/analysis/diagnose_lgbm_volume_quantiles.py \
  --volume-root "$VOLUME_ROOT" \
  --preprocessor to_be \
  --model-key lgbm \
  --version v1 \
  --output-dir "$DIAGNOSTICS_ROOT/volume_lgbm_quantile_diagnosis"

./venv/bin/python scripts/analysis/make_lgbm_volume_error_contribution.py \
  --bucket-metrics "$DIAGNOSTICS_ROOT/volume_lgbm_quantile_diagnosis/lgbm_volume_quantile_bucket_metrics.csv" \
  --output-dir "$DIAGNOSTICS_ROOT/volume_lgbm_quantile_diagnosis"

./venv/bin/python scripts/analysis/compare_arx_lgbm_volume_buckets.py \
  --volume-root "$VOLUME_ROOT" \
  --output-dir "$DIAGNOSTICS_ROOT/volume_arx_lgbm_bucket_comparison" \
  --lgbm-bucket-metrics "$DIAGNOSTICS_ROOT/volume_lgbm_quantile_diagnosis/lgbm_volume_quantile_bucket_metrics.csv"

"./venv/bin/python" scripts/analysis/make_volume_preprocessing_analysis.py \
  --status-csv "$RUNS_ROOT/baseline_matrix_v1/status.csv" \
  --volume-root "$VOLUME_ROOT" \
  --output-dir "$DIAGNOSTICS_ROOT/volume_preprocessing_effect"
