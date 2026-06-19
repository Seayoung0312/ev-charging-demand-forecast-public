#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

./venv/bin/python scripts/training/run_segmented_lgbm.py \
  --run-id segmented_lgbm_v1 \
  --version segmented_v1 \
  --membership outputs/all_station_best_candidate_membership.csv \
  --segment-column demand_vol_2x2
