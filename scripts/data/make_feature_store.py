from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from station_preprocessing_utils import read_charge_file


DERIVED_WINDOWS = [3, 6, 12, 24, 48, 72]
CURRENT_OPERATIONAL_COLUMNS = [
    "duration",
    "occupancy_rate",
    "occupancy_count",
    "available_rate",
    "available_count",
    "occupancy_per_charger",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a long-format feature_store.parquet from one station_hourly.parquet."
    )
    parser.add_argument("--station-hourly-path", required=True)
    parser.add_argument("--weather-path", default="data/raw/weather/weather_central.csv")
    parser.add_argument("--station-list-path", default="")
    parser.add_argument("--out-path", required=True)
    parser.add_argument("--windows", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 12, 24, 48, 72, 168])
    parser.add_argument("--raw-root", default="data/raw/urbanev")
    parser.add_argument("--skip-occupancy-mean-label", action="store_true")
    return parser.parse_args()


def load_weather(path: Path) -> pd.DataFrame:
    weather = pd.read_csv(path)
    if "time" not in weather.columns:
        raise ValueError(f"Weather file has no time column: {path}")
    weather["time"] = pd.to_datetime(weather["time"], errors="coerce")
    weather = weather.dropna(subset=["time"]).sort_values("time")
    weather_cols = [c for c in weather.columns if c != "time"]
    weather[weather_cols] = weather[weather_cols].apply(pd.to_numeric, errors="coerce")
    return weather


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.replace(0, np.nan)


def add_group_lags(df: pd.DataFrame, *, group_col: str, value_col: str, windows: list[int]) -> pd.DataFrame:
    out = df.sort_values([group_col, "time"]).copy()
    grouped = out.groupby(group_col, sort=False)[value_col]
    for window in windows:
        out[f"{value_col}_lag_{window}"] = grouped.shift(window)
    return out


def add_group_rollmeans(df: pd.DataFrame, *, group_col: str, value_col: str, windows: list[int]) -> pd.DataFrame:
    out = df.sort_values([group_col, "time"]).copy()
    base = out.groupby(group_col, sort=False)[value_col].shift(1)
    for window in windows:
        out[f"{value_col}_rollmean_{window}"] = (
            base.groupby(out[group_col], sort=False)
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
    return out


def add_group_rolling_stats(
    df: pd.DataFrame,
    *,
    group_col: str,
    value_col: str,
    windows: list[int],
    stats: tuple[str, ...],
) -> pd.DataFrame:
    out = df.sort_values([group_col, "time"]).copy()
    base = out.groupby(group_col, sort=False)[value_col].shift(1)
    rolling = base.groupby(out[group_col], sort=False)
    for window in windows:
        windowed = rolling.rolling(window=window, min_periods=1)
        if "std" in stats:
            out[f"{value_col}_rollstd_{window}"] = windowed.std(ddof=0).reset_index(level=0, drop=True)
        if "max" in stats:
            out[f"{value_col}_rollmax_{window}"] = windowed.max().reset_index(level=0, drop=True)
        if "min" in stats:
            out[f"{value_col}_rollmin_{window}"] = windowed.min().reset_index(level=0, drop=True)
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour"] = out["time"].dt.hour
    out["dayofweek"] = out["time"].dt.dayofweek
    out["month"] = out["time"].dt.month
    out["is_weekend"] = out["dayofweek"].isin([5, 6]).astype(int)

    out["hour_sin"] = np.sin(2 * math.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * math.pi * out["hour"] / 24)
    out["dayofweek_sin"] = np.sin(2 * math.pi * out["dayofweek"] / 7)
    out["dayofweek_cos"] = np.cos(2 * math.pi * out["dayofweek"] / 7)
    out["month_sin"] = np.sin(2 * math.pi * (out["month"] - 1) / 12)
    out["month_cos"] = np.cos(2 * math.pi * (out["month"] - 1) / 12)
    return out


def add_station_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if {"fast_count", "charge_count"}.issubset(out.columns):
        out["fast_ratio"] = safe_divide(out["fast_count"], out["charge_count"])
        out["has_fast"] = (out["fast_count"] > 0).astype(int)
    if {"slow_count", "charge_count"}.issubset(out.columns):
        out["slow_ratio"] = safe_divide(out["slow_count"], out["charge_count"])
    return out


def add_demand_features(df: pd.DataFrame, *, group_col: str) -> pd.DataFrame:
    out = df.copy()
    if "volume" not in out.columns:
        return out

    grouped = out.groupby(group_col, sort=False)["volume"]
    volume_lag_1 = grouped.shift(1)
    volume_lag_2 = grouped.shift(2)
    volume_lag_24 = grouped.shift(24)
    out["volume_diff_1"] = volume_lag_1 - volume_lag_2
    out["volume_diff_24"] = volume_lag_1 - volume_lag_24
    out["volume_ratio_24"] = safe_divide(volume_lag_1, volume_lag_24)
    out = add_group_rolling_stats(
        out,
        group_col=group_col,
        value_col="volume",
        windows=DERIVED_WINDOWS,
        stats=("std",),
    )
    out = add_group_rolling_stats(
        out,
        group_col=group_col,
        value_col="volume",
        windows=[24, 48, 72],
        stats=("max", "min"),
    )
    return out


def add_occupancy_features(df: pd.DataFrame, *, group_col: str) -> pd.DataFrame:
    out = df.copy()
    if "occupancy_mean_rate" in out.columns:
        grouped = out.groupby(group_col, sort=False)["occupancy_mean_rate"]
        out["occupancy_mean_rate_diff_1"] = grouped.shift(1) - grouped.shift(2)
        out = add_group_rolling_stats(
            out,
            group_col=group_col,
            value_col="occupancy_mean_rate",
            windows=DERIVED_WINDOWS,
            stats=("std",),
        )

    if "occupancy_rate" in out.columns:
        out["available_rate"] = 1 - out["occupancy_rate"]
        grouped = out.groupby(group_col, sort=False)["occupancy_rate"]
        out["occupancy_rate_diff_1"] = grouped.shift(1) - grouped.shift(2)
        out = add_group_rolling_stats(
            out,
            group_col=group_col,
            value_col="occupancy_rate",
            windows=DERIVED_WINDOWS,
            stats=("std",),
        )

    if "occupancy_count" in out.columns:
        if "charge_count" in out.columns:
            out["available_count"] = out["charge_count"] - out["occupancy_count"]
            out["occupancy_per_charger"] = safe_divide(out["occupancy_count"], out["charge_count"])
        grouped = out.groupby(group_col, sort=False)["occupancy_count"]
        out["occupancy_count_diff_1"] = grouped.shift(1) - grouped.shift(2)
        out = add_group_rolling_stats(
            out,
            group_col=group_col,
            value_col="occupancy_count",
            windows=DERIVED_WINDOWS,
            stats=("std",),
        )
    return out


def build_occupancy_mean_labels(
    *,
    raw_root: Path,
    station_list: pd.DataFrame | None,
    station_ids: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Build hourly mean occupancy-rate labels from raw 5-minute busy counts."""
    if station_list is None:
        return pd.DataFrame(columns=["station_id", "time", "occupancy_mean_rate"])

    required = {"station_id", "charge_count"}
    if missing := sorted(required - set(station_list.columns)):
        raise ValueError("station_list is missing columns needed for occupancy labels: " + ", ".join(missing))

    charge_counts = station_list[["station_id", "charge_count"]].copy()
    charge_counts["station_id"] = charge_counts["station_id"].astype(str)
    charge_counts["charge_count"] = pd.to_numeric(charge_counts["charge_count"], errors="coerce")
    wanted_ids = set(station_ids.astype(str).dropna().unique())
    charge_counts = charge_counts[charge_counts["station_id"].isin(wanted_ids)].copy()

    rows: list[pd.DataFrame] = []
    charge_dir = raw_root / "charge_5min"
    read_end = end + pd.Timedelta(hours=1)
    for row in charge_counts.itertuples(index=False):
        if pd.isna(row.charge_count) or float(row.charge_count) <= 0:
            continue
        path = charge_dir / f"{row.station_id}.csv"
        if not path.exists():
            continue
        raw = read_charge_file(
            path,
            usecols=["time", "busy"],
            start=start,
            end=read_end,
        )
        if raw.empty:
            continue
        raw["busy"] = pd.to_numeric(raw["busy"], errors="coerce")
        raw["occupancy_rate_5min"] = raw["busy"] / float(row.charge_count)
        hourly = (
            raw.set_index("time")["occupancy_rate_5min"]
            .resample("h")
            .mean()
            .rename("occupancy_mean_rate")
            .reset_index()
        )
        hourly["station_id"] = str(row.station_id)
        rows.append(hourly[["station_id", "time", "occupancy_mean_rate"]])

    if not rows:
        return pd.DataFrame(columns=["station_id", "time", "occupancy_mean_rate"])
    out = pd.concat(rows, ignore_index=True)
    out["time"] = pd.to_datetime(out["time"], errors="coerce")
    out = out[(out["time"] >= start) & (out["time"] <= end)].copy()
    return out


def drop_current_operational_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove same-time station-state columns that are not forecast-available."""
    return df.drop(columns=[col for col in CURRENT_OPERATIONAL_COLUMNS if col in df.columns])


def add_price_features(df: pd.DataFrame, *, group_col: str) -> pd.DataFrame:
    out = df.copy()
    if {"e_price", "s_price"}.issubset(out.columns):
        out["price_gap"] = out["e_price"] - out["s_price"]

    for col in ["e_price", "s_price"]:
        if col in out.columns:
            grouped = out.groupby(group_col, sort=False)[col]
            out[f"{col}_diff_1"] = grouped.shift(1) - grouped.shift(2)

    if "price_gap" in out.columns:
        grouped = out.groupby(group_col, sort=False)["price_gap"]
        out["price_gap_lag_1"] = grouped.shift(1)
        base = grouped.shift(1)
        for window in DERIVED_WINDOWS:
            out[f"price_gap_rollmean_{window}"] = (
                base.groupby(out[group_col], sort=False)
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
    return out


def add_weather_lags(weather: pd.DataFrame, *, times: pd.Series, windows: list[int]) -> pd.DataFrame:
    time_frame = pd.DataFrame({"time": pd.to_datetime(times, errors="coerce").dropna().drop_duplicates()})
    time_frame = time_frame.sort_values("time")
    out = time_frame.merge(weather.sort_values("time"), on="time", how="left")
    raw_weather_cols = [c for c in weather.columns if c != "time" and c in out.columns]

    if "RAIN" in out.columns:
        out["is_rain"] = np.where(out["RAIN"].isna(), np.nan, (out["RAIN"] > 0).astype(int))
        previous_rain = out["RAIN"].shift(1)
        previous_is_rain = (out["RAIN"] > 0).astype(float).shift(1)
        for window in DERIVED_WINDOWS:
            out[f"rain_rollsum_{window}"] = previous_rain.rolling(window=window, min_periods=1).sum()
            out[f"rain_count_{window}"] = previous_is_rain.rolling(window=window, min_periods=1).sum()

    if {"T", "Td"}.issubset(out.columns):
        out["dewpoint_gap"] = out["T"] - out["Td"]

    if "U" in out.columns:
        previous_humidity = out["U"].shift(1)
        for window in DERIVED_WINDOWS:
            out[f"humidity_rollmean_{window}"] = previous_humidity.rolling(window=window, min_periods=1).mean()

    if "P" in out.columns:
        out["pressure_rollmean_24"] = out["P"].shift(1).rolling(window=24, min_periods=1).mean()

    for col in raw_weather_cols:
        for window in windows:
            out[f"{col}_lag_{window}"] = out[col].shift(window)
            out[f"{col}_rollmean_{window}"] = out[col].shift(1).rolling(window, min_periods=1).mean()
    return out


def build_feature_store(
    *,
    station_hourly: pd.DataFrame,
    weather: pd.DataFrame,
    station_list: pd.DataFrame | None,
    windows: list[int],
    raw_root: Path,
    add_occupancy_mean_label: bool,
) -> pd.DataFrame:
    feature_store = station_hourly.copy()
    feature_store["time"] = pd.to_datetime(feature_store["time"], errors="coerce")
    feature_store = feature_store.dropna(subset=["time"]).sort_values(["station_id", "time"]).reset_index(drop=True)
    feature_store["station_id"] = feature_store["station_id"].astype(str)

    if station_list is not None:
        station_list = station_list.copy()
        station_list["station_id"] = station_list["station_id"].astype(str)
        meta_cols = [
            c
            for c in ["station_id", "TAZID", "charge_count", "slow_count", "fast_count", "longitude", "latitude"]
            if c in station_list.columns
        ]
        feature_store = feature_store.merge(station_list[meta_cols], on="station_id", how="left")

    if add_occupancy_mean_label:
        labels = build_occupancy_mean_labels(
            raw_root=raw_root,
            station_list=station_list,
            station_ids=feature_store["station_id"],
            start=feature_store["time"].min(),
            end=feature_store["time"].max(),
        )
        if not labels.empty:
            feature_store = feature_store.merge(labels, on=["station_id", "time"], how="left", validate="many_to_one")

    feature_store = add_time_features(feature_store)
    feature_store = add_station_meta_features(feature_store)

    value_cols = [
        c
        for c in ["volume", "duration", "occupancy_rate", "occupancy_count", "occupancy_mean_rate", "e_price", "s_price"]
        if c in feature_store.columns
    ]
    for col in value_cols:
        feature_store = add_group_lags(feature_store, group_col="station_id", value_col=col, windows=windows)
        feature_store = add_group_rollmeans(feature_store, group_col="station_id", value_col=col, windows=windows)

    feature_store = add_demand_features(feature_store, group_col="station_id")
    feature_store = add_occupancy_features(feature_store, group_col="station_id")
    feature_store = add_price_features(feature_store, group_col="station_id")

    weather_features = add_weather_lags(weather, times=feature_store["time"], windows=windows)
    feature_store = feature_store.merge(weather_features, on="time", how="left")
    feature_store = drop_current_operational_columns(feature_store)
    return feature_store.sort_values(["station_id", "time"]).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    station_hourly_path = Path(args.station_hourly_path)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    station_hourly = pd.read_parquet(station_hourly_path)
    required = {"time", "station_id", "volume"}
    missing = sorted(required - set(station_hourly.columns))
    if missing:
        raise ValueError(f"{station_hourly_path} is missing columns: {missing}")

    station_list = None
    if args.station_list_path:
        station_list = pd.read_csv(args.station_list_path)

    feature_store = build_feature_store(
        station_hourly=station_hourly,
        weather=load_weather(Path(args.weather_path)),
        station_list=station_list,
        windows=args.windows,
        raw_root=Path(args.raw_root),
        add_occupancy_mean_label=not bool(args.skip_occupancy_mean_label),
    )
    feature_store.to_parquet(out_path, index=False)

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "station_hourly_path": str(station_hourly_path),
        "weather_path": args.weather_path,
        "station_list_path": args.station_list_path,
        "raw_root": args.raw_root,
        "out_path": str(out_path),
        "rows": int(len(feature_store)),
        "columns": int(len(feature_store.columns)),
        "station_count": int(feature_store["station_id"].nunique()),
        "time_start": str(feature_store["time"].min()),
        "time_end": str(feature_store["time"].max()),
        "windows": args.windows,
        "occupancy_mean_rate_label": bool("occupancy_mean_rate" in feature_store.columns),
        "dropped_current_operational_columns": CURRENT_OPERATIONAL_COLUMNS,
    }
    out_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved feature store: {out_path}")
    print(f"shape: {feature_store.shape}")


if __name__ == "__main__":
    main()
