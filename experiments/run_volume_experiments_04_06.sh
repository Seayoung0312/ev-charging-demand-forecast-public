#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-./venv/bin/python}"
REBUILD_BASE="${REBUILD_BASE:-auto}"
BUILD_PEAK_PROFILE="${BUILD_PEAK_PROFILE:-auto}"
BUILD_SPATIOTEMPORAL_CONTEXT="${BUILD_SPATIOTEMPORAL_CONTEXT:-auto}"
RUN_EXP04="${RUN_EXP04:-1}"
RUN_EXP05="${RUN_EXP05:-1}"
RUN_EXP06="${RUN_EXP06:-1}"
BASE_WAS_BUILT=0
PEAK_PROFILE_WAS_BUILT=0

is_force() {
  [[ "$1" == "1" || "$1" == "true" || "$1" == "force" ]]
}

is_skip() {
  [[ "$1" == "0" || "$1" == "false" || "$1" == "skip" ]]
}

validate_stage_flag() {
  local value="$1"
  local name="$2"
  if ! is_force "$value" && ! is_skip "$value" && [[ "$value" != "auto" ]]; then
    echo "Invalid $name=$value. Use auto, 1/true/force, or 0/false/skip." >&2
    exit 2
  fi
}

any_missing() {
  local path
  for path in "$@"; do
    if [[ ! -f "$path" ]]; then
      return 0
    fi
  done
  return 1
}

should_build() {
  local value="$1"
  shift
  if is_force "$value"; then
    return 0
  fi
  if is_skip "$value"; then
    return 1
  fi
  any_missing "$@"
}

build_peak_profile_store() {
  local input_path="$1"
  local output_path="$2"

  if is_skip "$BUILD_PEAK_PROFILE"; then
    echo "=== Skipping peak/profile feature store: $output_path ==="
    return
  fi

  if [[ "$BUILD_PEAK_PROFILE" == "auto" && "$BASE_WAS_BUILT" == "0" && -f "$output_path" ]]; then
    echo "=== Reusing peak/profile feature store: $output_path ==="
    return
  fi

  echo "=== Building peak/profile feature store: $output_path ==="
  if is_force "$BUILD_PEAK_PROFILE" || [[ "$BASE_WAS_BUILT" == "1" ]]; then
    "$PYTHON_BIN" scripts/data/add_peak_memory_features.py \
      --input-path "$input_path" \
      --output-path "$output_path" \
      --overwrite
  else
    "$PYTHON_BIN" scripts/data/add_peak_memory_features.py \
      --input-path "$input_path" \
      --output-path "$output_path"
  fi
  PEAK_PROFILE_WAS_BUILT=1
}

build_spatiotemporal_context_store() {
  local input_path="$1"
  local output_path="$2"

  if is_skip "$BUILD_SPATIOTEMPORAL_CONTEXT"; then
    echo "=== Skipping spatiotemporal context feature store: $output_path ==="
    return
  fi

  if [[ "$BUILD_SPATIOTEMPORAL_CONTEXT" == "auto" && "$BASE_WAS_BUILT" == "0" && "$PEAK_PROFILE_WAS_BUILT" == "0" && -f "$output_path" ]]; then
    echo "=== Reusing spatiotemporal context feature store: $output_path ==="
    return
  fi

  echo "=== Building spatiotemporal context feature store: $output_path ==="
  if is_force "$BUILD_SPATIOTEMPORAL_CONTEXT" || [[ "$BASE_WAS_BUILT" == "1" || "$PEAK_PROFILE_WAS_BUILT" == "1" ]]; then
    "$PYTHON_BIN" scripts/data/add_spatial_context_features.py \
      --input-path "$input_path" \
      --station-list-path data/experiments/feb2023_holdout/train/to_be/station_list.csv \
      --output-path "$output_path" \
      --overwrite
  else
    "$PYTHON_BIN" scripts/data/add_spatial_context_features.py \
      --input-path "$input_path" \
      --station-list-path data/experiments/feb2023_holdout/train/to_be/station_list.csv \
      --output-path "$output_path"
  fi
}

validate_stage_flag "$REBUILD_BASE" "REBUILD_BASE"
validate_stage_flag "$BUILD_PEAK_PROFILE" "BUILD_PEAK_PROFILE"
validate_stage_flag "$BUILD_SPATIOTEMPORAL_CONTEXT" "BUILD_SPATIOTEMPORAL_CONTEXT"

BASE_FEATURE_STORES=(
  data/experiments/feb2023_holdout/train/to_be/feature_store.parquet
  data/experiments/feb2023_holdout/validation/to_be/feature_store.parquet
)

if should_build "$REBUILD_BASE" "${BASE_FEATURE_STORES[@]}"; then
  echo "=== Rebuilding TO-BE base feature stores with finalized temporal windows ==="
  PYTHON_BIN="$PYTHON_BIN" bash scripts/data/run_to_be_build.sh feb2023_holdout
  BASE_WAS_BUILT=1
else
  echo "=== Reusing existing TO-BE base feature stores ==="
fi

NEEDS_CONTEXT_FEATURES=0
if [[ "$RUN_EXP05" == "1" || "$RUN_EXP06" == "1" ]]; then
  NEEDS_CONTEXT_FEATURES=1
fi

if [[ "$NEEDS_CONTEXT_FEATURES" == "1" ]] || is_force "$BUILD_PEAK_PROFILE" || is_force "$BUILD_SPATIOTEMPORAL_CONTEXT"; then
  build_peak_profile_store \
    data/experiments/feb2023_holdout/train/to_be/feature_store.parquet \
    data/experiments/feb2023_holdout/train/to_be/feature_store_peak_profile_v2.parquet

  build_peak_profile_store \
    data/experiments/feb2023_holdout/validation/to_be/feature_store.parquet \
    data/experiments/feb2023_holdout/validation/to_be/feature_store_peak_profile_v2.parquet

  build_spatiotemporal_context_store \
    data/experiments/feb2023_holdout/train/to_be/feature_store_peak_profile_v2.parquet \
    data/experiments/feb2023_holdout/train/to_be/feature_store_spatiotemporal_context.parquet

  build_spatiotemporal_context_store \
    data/experiments/feb2023_holdout/validation/to_be/feature_store_peak_profile_v2.parquet \
    data/experiments/feb2023_holdout/validation/to_be/feature_store_spatiotemporal_context.parquet
else
  echo "=== Skipping peak/profile and spatiotemporal context preparation; Exp05/Exp06 are disabled ==="
fi

if [[ "$RUN_EXP04" == "1" ]]; then
  echo "=== Running Experiment 04 ==="
  bash experiments/04_segmented_weighted_lgbm/run.sh
fi

if [[ "$RUN_EXP05" == "1" ]]; then
  echo "=== Running Experiment 05 ==="
  bash experiments/05_segmented_spatiotemporal_context_lgbm/run.sh
fi

if [[ "$RUN_EXP06" == "1" ]]; then
  echo "=== Running Experiment 06 ==="
  bash experiments/06_segmented_spatiotemporal_context_weighted_lgbm/run.sh
fi

echo "=== Volume Experiments 04-06 complete ==="
