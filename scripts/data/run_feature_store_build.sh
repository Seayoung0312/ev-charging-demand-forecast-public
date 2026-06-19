#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

SPLIT_ID="${1:-feb2023_holdout}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-data/experiments/${SPLIT_ID}}"
WEATHER_PATH="${WEATHER_PATH:-data/raw/weather/weather_central.csv}"
WINDOWS="${WINDOWS:-1 2 3 4 5 6 12 24}"
PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" scripts/data/make_feature_store.py \
  --station-hourly-path "$EXPERIMENT_ROOT/train/as_is/station_hourly.parquet" \
  --station-list-path "$EXPERIMENT_ROOT/train/as_is/station_list.csv" \
  --weather-path "$WEATHER_PATH" \
  --out-path "$EXPERIMENT_ROOT/train/as_is/feature_store.parquet" \
  --windows $WINDOWS

mkdir -p "$EXPERIMENT_ROOT/validation/as_is" "$EXPERIMENT_ROOT/test/as_is"

"$PYTHON_BIN" scripts/data/make_feature_input_station_hourly.py \
  --station-hourly-path "$EXPERIMENT_ROOT/validation/station_hourly.parquet" \
  --out-path "$EXPERIMENT_ROOT/validation/as_is/feature_input.parquet"

"$PYTHON_BIN" scripts/data/make_feature_store.py \
  --station-hourly-path "$EXPERIMENT_ROOT/validation/as_is/feature_input.parquet" \
  --station-list-path "$EXPERIMENT_ROOT/validation/station_list.csv" \
  --weather-path "$WEATHER_PATH" \
  --out-path "$EXPERIMENT_ROOT/validation/as_is/feature_store.parquet" \
  --windows $WINDOWS

"$PYTHON_BIN" scripts/data/make_feature_input_station_hourly.py \
  --station-hourly-path "$EXPERIMENT_ROOT/test/station_hourly.parquet" \
  --out-path "$EXPERIMENT_ROOT/test/as_is/feature_input.parquet"

"$PYTHON_BIN" scripts/data/make_feature_store.py \
  --station-hourly-path "$EXPERIMENT_ROOT/test/as_is/feature_input.parquet" \
  --station-list-path "$EXPERIMENT_ROOT/test/station_list.csv" \
  --weather-path "$WEATHER_PATH" \
  --out-path "$EXPERIMENT_ROOT/test/as_is/feature_store.parquet" \
  --windows $WINDOWS

echo "Saved AS_IS feature stores under: $EXPERIMENT_ROOT"
