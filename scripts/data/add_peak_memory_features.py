from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


PROFILE_HORIZONS = [1, 3, 6, 12, 24]
HOUR_PROFILE_STATS = ["mean", "q90", "max", "std", "count"]
DOW_HOUR_PROFILE_STATS = ["mean", "q90", "max", "std", "count"]
MINIMAL_INPUT_COLUMNS = ["station_id", "time", "volume", "volume_lag_1"]


def target_calendar_columns(horizon: int) -> list[str]:
    prefix = f"target_h{horizon}"
    return [
        f"{prefix}_hour",
        f"{prefix}_dayofweek",
        f"{prefix}_is_weekend",
        f"{prefix}_hour_sin",
        f"{prefix}_hour_cos",
        f"{prefix}_dayofweek_sin",
        f"{prefix}_dayofweek_cos",
    ]


def profile_columns(value_prefix: str, horizon: int, grain: str, stats: list[str]) -> list[str]:
    return [f"{value_prefix}_target_h{horizon}_{grain}_{stat}_causal" for stat in stats]


MINIMAL_PEAK_FEATURE_COLUMNS = [
    "volume_lag_168",
    "volume_lag_336",
    "volume_rollmean_168",
    "volume_rollmean_336",
    "volume_rollmax_168",
    "volume_rollmax_336",
    "volume_rollq90_168",
    "volume_rollq90_336",
    "volume_diff_168",
    "volume_diff_336",
    "volume_ratio_168",
    "volume_ratio_336",
    "volume_lag1_to_rollmax_168_ratio",
    "volume_lag1_to_rollq90_168_ratio",
    "volume_lag1_to_rollmax_336_ratio",
    "volume_lag1_to_rollq90_336_ratio",
]


PEAK_FEATURE_COLUMNS = list(MINIMAL_PEAK_FEATURE_COLUMNS)
for _horizon in PROFILE_HORIZONS:
    PEAK_FEATURE_COLUMNS.extend(target_calendar_columns(_horizon))
    PEAK_FEATURE_COLUMNS.extend(profile_columns("volume", _horizon, "station_hour", HOUR_PROFILE_STATS))
    PEAK_FEATURE_COLUMNS.extend(profile_columns("volume", _horizon, "station_dow_hour", DOW_HOUR_PROFILE_STATS))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add causal peak-memory and target-hour profile features to an existing feature store."
    )
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument(
        "--history-path",
        default="",
        help=(
            "Optional earlier feature store used only to seed causal profile features. "
            "Rows from history are not written to the output."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.replace(0, np.nan)


def as_float32(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").astype("float32")


def add_shift(out: pd.DataFrame, *, value_col: str, window: int) -> pd.Series:
    return out.groupby("station_id", sort=False)[value_col].shift(window)


def add_rolling(
    out: pd.DataFrame,
    *,
    value_col: str,
    window: int,
    stat: str,
    quantile: float = 0.90,
) -> pd.Series:
    base = out.groupby("station_id", sort=False)[value_col].shift(1)
    rolling = base.groupby(out["station_id"], sort=False).rolling(window=window, min_periods=1)
    if stat == "mean":
        values = rolling.mean()
    elif stat == "max":
        values = rolling.max()
    elif stat == "quantile":
        values = rolling.quantile(quantile)
    else:
        raise ValueError(f"Unsupported rolling stat: {stat}")
    return values.reset_index(level=0, drop=True)


def expanding_stat(
    out: pd.DataFrame,
    *,
    value_col: str,
    group_cols: list[str],
    stat: str,
    quantile: float = 0.90,
) -> pd.Series:
    grouped = out.groupby(group_cols, sort=False)[value_col]
    expanding = grouped.expanding(min_periods=1)
    if stat == "mean":
        values = expanding.mean()
    elif stat == "max":
        values = expanding.max()
    elif stat == "std":
        values = expanding.std(ddof=0)
    elif stat == "count":
        values = expanding.count()
    elif stat == "q90":
        values = expanding.quantile(quantile)
    else:
        raise ValueError(f"Unsupported expanding stat: {stat}")
    return values.reset_index(level=group_cols, drop=True).reindex(out.index)


def build_target_calendar_features(out: pd.DataFrame) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for horizon in PROFILE_HORIZONS:
        target_time = out["time"] + pd.to_timedelta(horizon - 1, unit="h")
        hour = target_time.dt.hour.astype("float32")
        dayofweek = target_time.dt.dayofweek.astype("float32")
        prefix = f"target_h{horizon}"
        columns[f"{prefix}_hour"] = hour
        columns[f"{prefix}_dayofweek"] = dayofweek
        columns[f"{prefix}_is_weekend"] = dayofweek.isin([5.0, 6.0]).astype("float32")
        columns[f"{prefix}_hour_sin"] = np.sin(2 * np.pi * hour / 24).astype("float32")
        columns[f"{prefix}_hour_cos"] = np.cos(2 * np.pi * hour / 24).astype("float32")
        columns[f"{prefix}_dayofweek_sin"] = np.sin(2 * np.pi * dayofweek / 7).astype("float32")
        columns[f"{prefix}_dayofweek_cos"] = np.cos(2 * np.pi * dayofweek / 7).astype("float32")
    return pd.DataFrame(columns, index=out.index)


def build_profile_family(
    out: pd.DataFrame,
    *,
    value_col: str,
    value_prefix: str,
    hour_stats: list[str],
    dow_hour_stats: list[str],
) -> pd.DataFrame:
    temp_columns: dict[str, pd.Series] = {}
    for grain, group_cols, stats in [
        ("station_hour", ["station_id", "__profile_hour"], hour_stats),
        ("station_dow_hour", ["station_id", "__profile_dayofweek", "__profile_hour"], dow_hour_stats),
    ]:
        for stat in stats:
            temp_col = f"__{value_prefix}_{grain}_{stat}_inclusive"
            temp_columns[temp_col] = as_float32(
                expanding_stat(out, value_col=value_col, group_cols=group_cols, stat=stat)
            )

    temp_df = pd.DataFrame(temp_columns, index=out.index)
    shift_df = pd.concat([out[["station_id"]], temp_df], axis=1)
    by_station = shift_df.groupby("station_id", sort=False)
    feature_columns: dict[str, pd.Series] = {}
    for horizon in PROFILE_HORIZONS:
        lead = horizon - 1
        hour_offset = 24 - (lead % 24)
        dow_hour_offset = 168 - (lead % 168)
        for stat in hour_stats:
            temp_col = f"__{value_prefix}_station_hour_{stat}_inclusive"
            feature_columns[f"{value_prefix}_target_h{horizon}_station_hour_{stat}_causal"] = as_float32(
                by_station[temp_col].shift(hour_offset)
            )
        for stat in dow_hour_stats:
            temp_col = f"__{value_prefix}_station_dow_hour_{stat}_inclusive"
            feature_columns[f"{value_prefix}_target_h{horizon}_station_dow_hour_{stat}_causal"] = as_float32(
                by_station[temp_col].shift(dow_hour_offset)
            )

    return pd.DataFrame(feature_columns, index=out.index)


def observed_value(out: pd.DataFrame, *, value_col: str) -> pd.Series:
    return pd.to_numeric(out[value_col], errors="coerce")


def add_peak_memory_features(df: pd.DataFrame) -> pd.DataFrame:
    required = {"station_id", "time", "volume"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError("Feature store is missing required columns: " + ", ".join(missing))

    out = df.copy()
    out["time"] = pd.to_datetime(out["time"], errors="coerce")
    out["station_id"] = out["station_id"].astype(str)
    out = out.dropna(subset=["time"]).sort_values(["station_id", "time"]).reset_index(drop=True)

    out["__observed_volume"] = as_float32(observed_value(out, value_col="volume"))

    out["volume_lag_168"] = as_float32(add_shift(out, value_col="__observed_volume", window=168))
    out["volume_lag_336"] = as_float32(add_shift(out, value_col="__observed_volume", window=336))
    out["volume_rollmean_168"] = as_float32(
        add_rolling(out, value_col="__observed_volume", window=168, stat="mean")
    )
    out["volume_rollmean_336"] = as_float32(
        add_rolling(out, value_col="__observed_volume", window=336, stat="mean")
    )
    out["volume_rollmax_168"] = as_float32(
        add_rolling(out, value_col="__observed_volume", window=168, stat="max")
    )
    out["volume_rollmax_336"] = as_float32(
        add_rolling(out, value_col="__observed_volume", window=336, stat="max")
    )
    out["volume_rollq90_168"] = as_float32(
        add_rolling(out, value_col="__observed_volume", window=168, stat="quantile")
    )
    out["volume_rollq90_336"] = as_float32(
        add_rolling(out, value_col="__observed_volume", window=336, stat="quantile")
    )
    out["volume_diff_168"] = as_float32(pd.to_numeric(out.get("volume_lag_1"), errors="coerce") - out["volume_lag_168"])
    out["volume_diff_336"] = as_float32(pd.to_numeric(out.get("volume_lag_1"), errors="coerce") - out["volume_lag_336"])
    out["volume_ratio_168"] = as_float32(safe_divide(pd.to_numeric(out.get("volume_lag_1"), errors="coerce"), out["volume_lag_168"]))
    out["volume_ratio_336"] = as_float32(safe_divide(pd.to_numeric(out.get("volume_lag_1"), errors="coerce"), out["volume_lag_336"]))
    out["volume_lag1_to_rollmax_168_ratio"] = as_float32(
        safe_divide(pd.to_numeric(out.get("volume_lag_1"), errors="coerce"), out["volume_rollmax_168"])
    )
    out["volume_lag1_to_rollq90_168_ratio"] = as_float32(
        safe_divide(pd.to_numeric(out.get("volume_lag_1"), errors="coerce"), out["volume_rollq90_168"])
    )
    out["volume_lag1_to_rollmax_336_ratio"] = as_float32(
        safe_divide(pd.to_numeric(out.get("volume_lag_1"), errors="coerce"), out["volume_rollmax_336"])
    )
    out["volume_lag1_to_rollq90_336_ratio"] = as_float32(
        safe_divide(pd.to_numeric(out.get("volume_lag_1"), errors="coerce"), out["volume_rollq90_336"])
    )

    out["__profile_hour"] = out["time"].dt.hour.astype("int16")
    out["__profile_dayofweek"] = out["time"].dt.dayofweek.astype("int16")
    calendar_features = build_target_calendar_features(out)
    volume_profiles = build_profile_family(
        out,
        value_col="__observed_volume",
        value_prefix="volume",
        hour_stats=HOUR_PROFILE_STATS,
        dow_hour_stats=DOW_HOUR_PROFILE_STATS,
    )
    out = pd.concat([out, calendar_features, volume_profiles], axis=1)

    out.drop(columns=["__observed_volume", "__profile_hour", "__profile_dayofweek"], inplace=True)
    return out


def read_minimal_feature_input(path: Path) -> pd.DataFrame:
    available = set(pq.read_schema(path).names)
    columns = [col for col in MINIMAL_INPUT_COLUMNS if col in available]
    missing = sorted({"station_id", "time", "volume"} - set(columns))
    if missing:
        raise ValueError("Feature store is missing required columns: " + ", ".join(missing))
    return pd.read_parquet(path, columns=columns)


def load_with_optional_history(input_path: Path, history_path: Path | None) -> pd.DataFrame:
    current = read_minimal_feature_input(input_path)
    current["__peak_output_row"] = True
    current["__peak_output_row_id"] = range(len(current))
    if history_path is None:
        return current

    history = read_minimal_feature_input(history_path)
    history["__peak_output_row"] = False
    history["__peak_output_row_id"] = -1
    combined = pd.concat([history, current], ignore_index=True, sort=False)
    combined["time"] = pd.to_datetime(combined["time"], errors="coerce")
    combined["station_id"] = combined["station_id"].astype(str)
    combined = combined.sort_values(["station_id", "time", "__peak_output_row"]).drop_duplicates(
        subset=["station_id", "time"],
        keep="last",
    )
    return combined.reset_index(drop=True)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    history_path = Path(args.history_path) if str(args.history_path).strip() else None
    if output_path.exists() and not args.overwrite:
        print(f"Already exists, skipped: {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_with_optional_history(input_path, history_path)
    out = add_peak_memory_features(df)
    if "__peak_output_row" in out.columns:
        out = out.loc[out["__peak_output_row"].fillna(False)].copy()
    if "__peak_output_row_id" in out.columns:
        out = out.sort_values("__peak_output_row_id").reset_index(drop=True)

    peak_columns = [col for col in PEAK_FEATURE_COLUMNS if col in out.columns]
    original = pd.read_parquet(input_path)
    original = original.drop(columns=[col for col in peak_columns if col in original.columns])
    if len(original) != len(out):
        raise RuntimeError(f"Peak feature row count mismatch: {len(out)} vs input {len(original)}")
    final = pd.concat([original.reset_index(drop=True), out[peak_columns].reset_index(drop=True)], axis=1)
    final.to_parquet(output_path, index=False)

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_path": str(input_path),
        "history_path": str(history_path) if history_path is not None else None,
        "output_path": str(output_path),
        "rows": int(len(final)),
        "columns": int(len(final.columns)),
        "added_peak_feature_columns": peak_columns,
    }
    output_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved peak-memory feature store: {output_path}")
    print(f"shape: {final.shape}")


if __name__ == "__main__":
    main()
