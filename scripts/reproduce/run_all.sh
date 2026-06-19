#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

bash scripts/reproduce/00_preprocess.sh
bash scripts/reproduce/01_exp01_baseline_matrix.sh
bash scripts/reproduce/02_exp02_volume_tail.sh
bash scripts/reproduce/03_exp02_occupancy_weighted.sh
bash scripts/reproduce/04_exp03_segmented_lgbm.sh
bash scripts/reproduce/05_final_test.sh
