import argparse
from pathlib import Path

import pandas as pd

from make_feature_store import build_feature_store


def parse_args():
    parser = argparse.ArgumentParser(description="Build feature_store.parquet from station_hourly.parquet")
    parser.add_argument("--config", type=str, default="./configs/base.yaml")
    parser.add_argument("--station_hourly_path", type=str, default="")
    parser.add_argument("--station_list_path", type=str, default="")
    parser.add_argument("--weather_path", type=str, default="")
    parser.add_argument("--out_path", type=str, default="")
    parser.add_argument("--windows", type=int, nargs="+", default=None)
    return parser.parse_args()


def load_yaml(path: str | Path) -> dict:
    try:
        import yaml  # type: ignore[reportMissingImports]
    except ImportError as exc:
        raise ImportError("PyYAML is required. Install with: pip install pyyaml") from exc

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def add_weather_features(weather_df: pd.DataFrame, *, times: pd.Series, windows: list[int]) -> pd.DataFrame:
    weather = weather_df.copy()
    weather["time"] = pd.to_datetime(weather["time"], errors="coerce")
    weather = weather.dropna(subset=["time"]).sort_values("time")
    time_frame = pd.DataFrame({"time": pd.to_datetime(times, errors="coerce").dropna().drop_duplicates()})
    time_frame = time_frame.sort_values("time")
    out = time_frame.merge(weather, on="time", how="left")
    weather_cols = [c for c in out.columns if c != "time"]
    out[weather_cols] = out[weather_cols].apply(pd.to_numeric, errors="coerce")

    for col in weather_cols:
        series = out[col]
        for window in windows:
            out[f"{col}_lag_{window}"] = series.shift(window)
            out[f"{col}_rollmean_{window}"] = series.shift(1).rolling(window, min_periods=1).mean()
    return out


def make_lag_features(df: pd.DataFrame, value_col: str, windows: list[int]) -> pd.DataFrame:
    out = df.copy().sort_values(["station_id", "time"])
    grouped = out.groupby("station_id", sort=False)[value_col]
    for lag in windows:
        out[f"{value_col}_lag_{lag}"] = grouped.shift(lag)
    return out


def make_rollmean_features(df: pd.DataFrame, value_col: str, windows: list[int]) -> pd.DataFrame:
    out = df.copy().sort_values(["station_id", "time"])
    base = out.groupby("station_id", sort=False)[value_col].shift(1)
    for window in windows:
        out[f"{value_col}_rollmean_{window}"] = (
            base.groupby(out["station_id"], sort=False)
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
    return out


def add_station_hourly_features(
    station_hourly: pd.DataFrame,
    *,
    weather: pd.DataFrame,
    station_list: pd.DataFrame | None,
    windows: list[int],
) -> pd.DataFrame:
    return build_feature_store(
        station_hourly=station_hourly,
        weather=weather,
        station_list=station_list,
        windows=windows,
    )


def main():
    args = parse_args()
    cfg = load_yaml(args.config)

    data_cfg = cfg.get("data_paths", {})
    store_cfg = cfg.get("feature_store", {})

    station_hourly_path = args.station_hourly_path or data_cfg.get("station_hourly_path")
    if not station_hourly_path:
        raise KeyError("Missing station_hourly_path. Set data_paths.station_hourly_path or --station_hourly_path.")

    weather_path = args.weather_path or data_cfg.get("weather_path", "./data/raw/weather/weather_central.csv")
    station_list_path = args.station_list_path or data_cfg.get("station_list_path", "")
    out_path = args.out_path or store_cfg.get(
        "out_path",
        "./data/experiments/feb2023_holdout/train/to_be/feature_store.parquet",
    )
    windows = args.windows if args.windows is not None else store_cfg.get("windows", [1, 2, 3, 4, 5, 6, 12, 24])

    station_hourly = pd.read_parquet(station_hourly_path)
    weather = pd.read_csv(weather_path)
    station_list = pd.read_csv(station_list_path) if station_list_path else None
    feature_store = add_station_hourly_features(
        station_hourly,
        weather=weather,
        station_list=station_list,
        windows=windows,
    )
    feature_store.to_parquet(out_path, index=False)

    print(f"Saved feature store: {out_path}")
    print(f"shape: {feature_store.shape}")


if __name__ == "__main__":
    main()
