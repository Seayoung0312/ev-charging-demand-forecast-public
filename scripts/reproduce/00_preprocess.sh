#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "./venv/bin/python" ]]; then
    PYTHON_BIN="./venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi
export PYTHON_BIN

SPLIT_ID="${SPLIT_ID:-feb2023_holdout}"
RAW_ROOT="${RAW_ROOT:-data/raw/urbanev}"
WEATHER_PATH="${WEATHER_PATH:-data/raw/weather/weather_central.csv}"
PAPER_REFERENCE_PATH="${PAPER_REFERENCE_PATH:-data/raw/reference/paper_station_info.csv}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-data/experiments/${SPLIT_ID}}"

TRAIN_START="${TRAIN_START:-2022-09-01}"
TRAIN_END="${TRAIN_END:-2023-02-01}"
TEST_START="${TEST_START:-2023-02-01}"
TEST_END="${TEST_END:-2023-03-01}"
WINDOWS="${WINDOWS:-1 2 3 4 5 6 12 24 48 72 168}"

LIMIT_ARGS=()
if [[ -n "${LIMIT_STATIONS:-}" ]]; then
  LIMIT_ARGS=(--limit-stations "$LIMIT_STATIONS")
fi

"$PYTHON_BIN" scripts/data/write_split_config.py \
  --out-dir "data/splits/${SPLIT_ID}" \
  --raw-root "$RAW_ROOT" \
  --train-start "$TRAIN_START" \
  --train-end "$TRAIN_END" \
  --test-start "$TEST_START" \
  --test-end "$TEST_END"

"$PYTHON_BIN" scripts/data/make_as_is_station_dataset.py \
  --raw-root "$RAW_ROOT" \
  --paper-reference-path "$PAPER_REFERENCE_PATH" \
  --out-dir "$EXPERIMENT_ROOT/train/as_is" \
  --start "$TRAIN_START" \
  --end "$TRAIN_END" \
  "${LIMIT_ARGS[@]}"

"$PYTHON_BIN" scripts/data/make_common_station_hour_dataset.py \
  --raw-root "$RAW_ROOT" \
  --out-dir "$EXPERIMENT_ROOT/validation" \
  --start "$TRAIN_START" \
  --end "$TRAIN_END" \
  --dataset-id "COMMON_UNFILTERED_STATION_VALIDATION"

"$PYTHON_BIN" scripts/data/make_common_station_hour_dataset.py \
  --raw-root "$RAW_ROOT" \
  --out-dir "$EXPERIMENT_ROOT/test" \
  --start "$TEST_START" \
  --end "$TEST_END" \
  --dataset-id "COMMON_UNFILTERED_STATION_TEST"

PYTHON_BIN="$PYTHON_BIN" \
EXPERIMENT_ROOT="$EXPERIMENT_ROOT" \
WEATHER_PATH="$WEATHER_PATH" \
WINDOWS="$WINDOWS" \
bash scripts/data/run_feature_store_build.sh "$SPLIT_ID"

PYTHON_BIN="$PYTHON_BIN" \
RAW_ROOT="$RAW_ROOT" \
EXPERIMENT_ROOT="$EXPERIMENT_ROOT" \
WEATHER_PATH="$WEATHER_PATH" \
WINDOWS="$WINDOWS" \
TRAIN_START="$TRAIN_START" \
TRAIN_END="$TRAIN_END" \
TEST_START="$TEST_START" \
TEST_END="$TEST_END" \
bash scripts/data/run_to_be_build.sh "$SPLIT_ID"

"$PYTHON_BIN" scripts/data/make_segmentation_membership.py \
  --feature-store "$EXPERIMENT_ROOT/train/to_be/feature_store.parquet" \
  --station-hourly-path "$EXPERIMENT_ROOT/train/to_be/station_hourly.parquet" \
  --output-dir outputs

echo "Preprocessing complete for split: ${SPLIT_ID}"
