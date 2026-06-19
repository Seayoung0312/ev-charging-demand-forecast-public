#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

python scripts/data/make_as_is_station_dataset.py \
  --raw-root "data/raw/urbanev" \
  --paper-reference-path "data/raw/reference/paper_station_info.csv" \
  --out-dir "data/experiments/feb2023_holdout/train/as_is" \
  --start "2022-09-01" \
  --end "2023-02-01"
