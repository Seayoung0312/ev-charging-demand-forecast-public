#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

RUN_EXP02="${RUN_EXP02:-1}"
RUN_EXP03="${RUN_EXP03:-1}"
RUN_EXP04="${RUN_EXP04:-1}"
RUN_EXP05="${RUN_EXP05:-1}"
RUN_EXP06="${RUN_EXP06:-1}"

if [[ "$RUN_EXP02" == "1" ]]; then
  echo "=== Running Occupancy Experiment 02 ==="
  bash experiments/02_occupancy_weighted_lgbm/run.sh
fi

if [[ "$RUN_EXP03" == "1" ]]; then
  echo "=== Running Occupancy Experiment 03 ==="
  bash experiments/03_occupancy_segmented_lgbm/run.sh
fi

if [[ "$RUN_EXP04" == "1" ]]; then
  echo "=== Running Occupancy Experiment 04 ==="
  bash experiments/04_occupancy_segmented_weighted_lgbm/run.sh
fi

if [[ "$RUN_EXP05" == "1" ]]; then
  echo "=== Running Occupancy Experiment 05 ==="
  bash experiments/05_occupancy_segmented_spatiotemporal_context_lgbm/run.sh
fi

if [[ "$RUN_EXP06" == "1" ]]; then
  echo "=== Running Occupancy Experiment 06 ==="
  bash experiments/06_occupancy_segmented_spatiotemporal_context_weighted_lgbm/run.sh
fi

echo "=== Occupancy Experiments 02-06 complete ==="
