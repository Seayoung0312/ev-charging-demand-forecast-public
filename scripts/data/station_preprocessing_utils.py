from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RAW_NUMERIC_COLUMNS = [
    "busy",
    "idle",
    "s_price",
    "e_price",
    "fast_busy",
    "fast_idle",
    "slow_busy",
    "slow_idle",
    "duration",
    "volume",
]

OUTPUT_VARIABLES = [
    "volume",
    "duration",
    "occupancy_rate",
    "occupancy_count",
    "e_price",
    "s_price",
]


def read_station_info(raw_root: Path) -> pd.DataFrame:
    station_info_path = raw_root / "station_information.csv"
    if not station_info_path.exists():
        raise FileNotFoundError(f"station_information.csv not found: {station_info_path}")

    station_info = pd.read_csv(station_info_path)
    required = {"station_id", "TAZID", "charge_count", "slow_count", "fast_count", "longitude", "latitude"}
    missing = sorted(required - set(station_info.columns))
    if missing:
        raise ValueError(f"station_information.csv is missing columns: {missing}")

    station_info["station_id"] = pd.to_numeric(station_info["station_id"], errors="coerce")
    station_info["TAZID"] = pd.to_numeric(station_info["TAZID"], errors="coerce")
    station_info = station_info.dropna(subset=["station_id", "TAZID"]).copy()
    station_info["station_id"] = station_info["station_id"].astype(int)
    station_info["TAZID"] = station_info["TAZID"].astype(int)
    return station_info.sort_values("station_id").reset_index(drop=True)


def parse_timestamp_arg(value: str | None) -> pd.Timestamp | None:
    if not value:
        return None
    return pd.Timestamp(value)


def filter_time_range(
    df: pd.DataFrame,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    out = df
    if start is not None:
        out = out[out["time"] >= start]
    if end is not None:
        out = out[out["time"] < end]
    return out


def read_charge_file(
    path: Path,
    *,
    usecols: list[str] | None = None,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["", "na", "NA", "NaN"], low_memory=False, usecols=usecols)
    if "time" not in df.columns:
        raise ValueError(f"{path} does not contain a time column")

    df["time"] = pd.to_datetime(df["time"], errors="coerce", format="%Y-%m-%d %H:%M:%S")
    df = df.dropna(subset=["time"]).sort_values("time")
    df = filter_time_range(df, start=start, end=end)

    for col in RAW_NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def aggregate_station_hourly(
    path: Path,
    *,
    station_id: int,
    charge_count: float,
    instantaneous_minute: int = 0,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    required_cols = ["time", "busy", "s_price", "e_price", "duration", "volume"]
    df = read_charge_file(path, usecols=required_cols, start=start, end=end)
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_VARIABLES).rename_axis("time")

    indexed = df.set_index("time").sort_index()
    sums = indexed[["duration", "volume"]].resample("h").sum(min_count=1)

    inst = indexed[indexed.index.minute == instantaneous_minute]
    inst = inst[["busy", "e_price", "s_price"]].resample("h").first()

    hourly = sums.join(inst, how="outer").sort_index()
    hourly["occupancy_count"] = hourly["busy"]
    hourly["occupancy_rate"] = hourly["busy"] / float(charge_count) if float(charge_count) > 0 else np.nan
    hourly = hourly[OUTPUT_VARIABLES]
    hourly.index.name = "time"
    return hourly


def make_station_hourly_frame(
    *,
    hour_index: pd.DatetimeIndex,
    variable_series: dict[str, dict[int, pd.Series]],
) -> pd.DataFrame:
    station_ids = sorted(
        {
            int(station_id)
            for station_map in variable_series.values()
            for station_id in station_map.keys()
        }
    )
    frames = []
    for station_id in station_ids:
        frame = pd.DataFrame({"time": hour_index, "station_id": station_id})
        for variable in OUTPUT_VARIABLES:
            station_map = variable_series.get(variable, {})
            series = station_map.get(station_id)
            frame[variable] = series.reindex(hour_index).to_numpy() if series is not None else np.nan
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["time", "station_id", *OUTPUT_VARIABLES])
    return pd.concat(frames, ignore_index=True)


def write_station_hourly_parquet(
    *,
    out_dir: Path,
    hour_index: pd.DatetimeIndex,
    variable_series: dict[str, dict[int, pd.Series]],
    filename: str = "station_hourly.parquet",
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    station_hourly = make_station_hourly_frame(hour_index=hour_index, variable_series=variable_series)
    station_hourly.to_parquet(out_dir / filename, index=False)
    return station_hourly


def replace_iqr_outliers(series: pd.Series, k: float) -> tuple[pd.Series, dict[str, float]]:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    mask = (series < lower) | (series > upper)

    cleaned = series.copy()
    valid = series[~mask & series.notna()]
    for idx in series.index[mask]:
        prev_values = valid[valid.index < idx]
        next_values = valid[valid.index > idx]
        prev_value = prev_values.iloc[-1] if len(prev_values) else np.nan
        next_value = next_values.iloc[0] if len(next_values) else np.nan
        if pd.notna(prev_value) and pd.notna(next_value):
            cleaned.loc[idx] = (prev_value + next_value) / 2.0
        elif pd.notna(prev_value):
            cleaned.loc[idx] = prev_value
        elif pd.notna(next_value):
            cleaned.loc[idx] = next_value

    return cleaned, {
        "q1": q1,
        "q3": q3,
        "iqr": float(iqr),
        "lower": float(lower),
        "upper": float(upper),
        "outlier_count": int(mask.sum()),
        "outlier_ratio": float(mask.mean()),
    }


def build_hour_index(
    *,
    observed_first: pd.Timestamp | None,
    observed_last: pd.Timestamp | None,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DatetimeIndex:
    first = start.floor("h") if start is not None else observed_first
    if end is not None:
        last = (end - pd.Timedelta(hours=1)).floor("h")
    else:
        last = observed_last

    if first is None or last is None or pd.isna(first) or pd.isna(last):
        raise ValueError("Cannot build hour index because no timestamps were observed")
    return pd.date_range(first, last, freq="h")
