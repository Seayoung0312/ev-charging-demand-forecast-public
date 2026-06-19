#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

./venv/bin/python scripts/training/run_experiment2_volume_tail.py \
  --run-id experiment2_volume_tail_peak_weighted_v1 \
  --version peak_weighted_v1
