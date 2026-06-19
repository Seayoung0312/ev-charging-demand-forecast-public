#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-./venv/bin/python}"
TRIALS="${TRIALS:-10}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"
SEGMENT_DATA_ROOT="${SEGMENT_DATA_ROOT:-data/experiments/feb2023_holdout/segments/demand_vol_2x2_spatiotemporal_context_v1}"
HORIZONS=(1 3 6 12 24)
SEGMENTS=(D_high_V_high D_high_V_low D_low_V_high D_low_V_low)

EXP05_VERSION="${EXP05_VERSION:-segmented_spatiotemporal_context_v2}"
EXP06_VERSION="${EXP06_VERSION:-segmented_spatiotemporal_context_weighted_v2}"

check_reports() {
  local output_root="$1"
  local version="$2"
  shift 2

  "$PYTHON_BIN" - "$output_root" "$version" "${HORIZONS[@]}" -- "${SEGMENTS[@]}" <<'PY'
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import slugify

output_root = PROJECT_ROOT / sys.argv[1]
version = sys.argv[2]
separator = sys.argv.index("--")
horizons = [int(x) for x in sys.argv[3:separator]]
segments = sys.argv[separator + 1 :]

missing: list[str] = []
for horizon in horizons:
    for segment in segments:
        exp_dir = output_root / f"horizon{horizon}" / f"to_be_lgbm_segment_{slugify(segment)}_{version}"
        report = exp_dir / "report_tuned.json"
        if not report.exists():
            missing.append(str(report.relative_to(PROJECT_ROOT)))

if missing:
    print("Missing reports:")
    for path in missing:
        print(f"- {path}")
    raise SystemExit(1)

print(f"All reports exist for {version}.")
PY
}

run_with_retries() {
  local label="$1"
  local version="$2"
  local run_id="$3"
  local output_root="$4"
  local disable_weight_arg="$5"

  local attempt
  for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
    echo "=== ${label}: attempt ${attempt}/${MAX_ATTEMPTS}, version=${version}, trials=${TRIALS} ==="
    if [[ "$disable_weight_arg" == "disable_weight" ]]; then
      "$PYTHON_BIN" scripts/training/run_segmented_lgbm.py \
        --run-id "$run_id" \
        --version "$version" \
        --membership outputs/all_station_best_candidate_membership.csv \
        --segment-column demand_vol_2x2 \
        --base-config configs/bases/to_be_spatiotemporal_context.yaml \
        --model-config configs/models/lgbm_segment_peak_profile_weighted.yaml \
        --disable-sample-weight \
        --horizons "${HORIZONS[@]}" \
        --tuning-trials "$TRIALS" \
        --output-root "$output_root" \
        --segment-data-root "$SEGMENT_DATA_ROOT"
    else
      "$PYTHON_BIN" scripts/training/run_segmented_lgbm.py \
        --run-id "$run_id" \
        --version "$version" \
        --membership outputs/all_station_best_candidate_membership.csv \
        --segment-column demand_vol_2x2 \
        --base-config configs/bases/to_be_spatiotemporal_context.yaml \
        --model-config configs/models/lgbm_segment_peak_profile_weighted.yaml \
        --horizons "${HORIZONS[@]}" \
        --tuning-trials "$TRIALS" \
        --output-root "$output_root" \
        --segment-data-root "$SEGMENT_DATA_ROOT"
    fi

    if check_reports "$output_root" "$version"; then
      echo "=== ${label}: complete ==="
      return 0
    fi

    echo "=== ${label}: incomplete after attempt ${attempt}; retrying after 60s ==="
    sleep 60
  done

  echo "=== ${label}: failed to complete after ${MAX_ATTEMPTS} attempts ===" >&2
  return 1
}

echo "=== Running Exp05 context-only trials=${TRIALS} ==="
run_with_retries \
  "Exp05" \
  "$EXP05_VERSION" \
  "segmented_spatiotemporal_context_trials${TRIALS}_v2" \
  "outputs/experiments/05_segmented_spatiotemporal_context_lgbm/volume" \
  "disable_weight"

"$PYTHON_BIN" scripts/analysis/compute_segmented_overall_metrics.py \
  --output-root outputs/experiments/05_segmented_spatiotemporal_context_lgbm/volume \
  --version "$EXP05_VERSION" \
  --horizons "${HORIZONS[@]}" \
  --out-dir outputs/experiments/05_segmented_spatiotemporal_context_lgbm/metrics_trials10_v2 \
  --comparison-csv outputs/experiments/04_segmented_weighted_lgbm/metrics/overall_metrics_by_horizon.csv

echo "=== Running Exp06 context+weighted trials=${TRIALS} ==="
run_with_retries \
  "Exp06" \
  "$EXP06_VERSION" \
  "segmented_spatiotemporal_context_weighted_trials${TRIALS}_v2" \
  "outputs/experiments/06_segmented_spatiotemporal_context_weighted_lgbm/volume" \
  "keep_weight"

"$PYTHON_BIN" scripts/analysis/compute_segmented_overall_metrics.py \
  --output-root outputs/experiments/06_segmented_spatiotemporal_context_weighted_lgbm/volume \
  --version "$EXP06_VERSION" \
  --horizons "${HORIZONS[@]}" \
  --out-dir outputs/experiments/06_segmented_spatiotemporal_context_weighted_lgbm/metrics_trials10_v2 \
  --comparison-csv outputs/experiments/05_segmented_spatiotemporal_context_lgbm/metrics_trials10_v2/overall_metrics_by_horizon.csv

echo "=== Exp05/Exp06 trials=${TRIALS} overnight run complete ==="
