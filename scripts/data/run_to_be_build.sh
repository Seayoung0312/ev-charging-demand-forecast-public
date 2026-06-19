#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

SPLIT_ID="${1:-feb2023_holdout}"
RAW_ROOT="${RAW_ROOT:-data/raw/urbanev}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-data/experiments/${SPLIT_ID}}"
WEATHER_PATH="${WEATHER_PATH:-data/raw/weather/weather_central.csv}"
WINDOWS="${WINDOWS:-1 2 3 4 5 6 12 24 48 72 168}"
MAX_STALENESS_HOURS="${MAX_STALENESS_HOURS:-24}"
PYTHON_BIN="${PYTHON_BIN:-python}"

TRAIN_START="${TRAIN_START:-2022-09-01}"
TRAIN_END="${TRAIN_END:-2023-02-01}"
TEST_START="${TEST_START:-2023-02-01}"
TEST_END="${TEST_END:-2023-03-01}"

"$PYTHON_BIN" scripts/data/make_common_station_hour_dataset.py \
  --raw-root "$RAW_ROOT" \
  --out-dir "$EXPERIMENT_ROOT/train/to_be" \
  --start "$TRAIN_START" \
  --end "$TRAIN_END" \
  --dataset-id "TO_BE_COMMON_UNFILTERED_STATION_TRAIN"

if [[ ! -f "$EXPERIMENT_ROOT/validation/station_hourly.parquet" ]]; then
  "$PYTHON_BIN" scripts/data/make_common_station_hour_dataset.py \
    --raw-root "$RAW_ROOT" \
    --out-dir "$EXPERIMENT_ROOT/validation" \
    --start "$TRAIN_START" \
    --end "$TRAIN_END" \
    --dataset-id "COMMON_UNFILTERED_STATION_VALIDATION"
fi

if [[ ! -f "$EXPERIMENT_ROOT/test/station_hourly.parquet" ]]; then
  "$PYTHON_BIN" scripts/data/make_common_station_hour_dataset.py \
    --raw-root "$RAW_ROOT" \
    --out-dir "$EXPERIMENT_ROOT/test" \
    --start "$TEST_START" \
    --end "$TEST_END" \
    --dataset-id "COMMON_UNFILTERED_STATION_TEST"
fi

build_split() {
  local SOURCE_DIR="$1"
  local OUT_DIR="$2"
  local TRIM_FLAG="$3"

  mkdir -p "$OUT_DIR"

  "$PYTHON_BIN" scripts/data/make_feature_input_station_hourly.py \
    --station-hourly-path "$SOURCE_DIR/station_hourly.parquet" \
    --out-path "$OUT_DIR/feature_input.parquet" \
    --fill-policy limited_ffill_tod \
    --max-staleness-hours "$MAX_STALENESS_HOURS" \
    --clip-outliers \
    ${TRIM_FLAG:+"$TRIM_FLAG"}

  "$PYTHON_BIN" scripts/data/make_feature_store.py \
    --station-hourly-path "$OUT_DIR/feature_input.parquet" \
    --station-list-path "$SOURCE_DIR/station_list.csv" \
    --weather-path "$WEATHER_PATH" \
    --out-path "$OUT_DIR/feature_store.parquet" \
    --windows $WINDOWS
}

for SPLIT_NAME in train validation test; do
  TRIM_FLAG=""
  if [[ "$SPLIT_NAME" == "train" ]]; then
    TRIM_FLAG="--trim-leading-target-missing"
    build_split "$EXPERIMENT_ROOT/train/to_be" "$EXPERIMENT_ROOT/train/to_be" "$TRIM_FLAG"
  else
    build_split "$EXPERIMENT_ROOT/$SPLIT_NAME" "$EXPERIMENT_ROOT/$SPLIT_NAME/to_be" "$TRIM_FLAG"
  fi
done

echo "Saved TO_BE feature stores under: $EXPERIMENT_ROOT"
