from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


RADIUS_KM = [0.5, 1.0, 3.0]
TAZ_VOLUME_LAGS = [1, 3, 6, 12, 24, 48, 72, 168]
TAZ_VOLUME_ROLLING_WINDOWS = [3, 6, 12, 24, 48, 72, 168]
RADIUS_DEMAND_FEATURE_SPECS = [
    (0.5, "lag", 1),
    (0.5, "lag", 24),
    (1.0, "rollmean", 24),
    (3.0, "rollstd", 168),
    (1.0, "per_charger_lag", 24),
]
STATIC_FEATURE_COLUMNS = [
    "spatial_station_count_500m",
    "spatial_station_count_1000m",
    "spatial_station_count_3000m",
    "spatial_charger_count_500m",
    "spatial_charger_count_1000m",
    "spatial_charger_count_3000m",
    "spatial_fast_charger_count_500m",
    "spatial_fast_charger_count_1000m",
    "spatial_fast_charger_count_3000m",
    "spatial_nearest_station_km",
]
TAZ_DEMAND_FEATURE_COLUMNS = [
    *[f"taz_total_volume_lag_{window}" for window in TAZ_VOLUME_LAGS],
    *[f"taz_total_volume_rollmean_{window}" for window in TAZ_VOLUME_ROLLING_WINDOWS],
    *[f"taz_total_volume_rollstd_{window}" for window in TAZ_VOLUME_ROLLING_WINDOWS],
    *[f"taz_total_volume_rollmax_{window}" for window in TAZ_VOLUME_ROLLING_WINDOWS],
]


def radius_suffix(radius_km: float) -> str:
    return f"{int(round(radius_km * 1000))}m"


def radius_demand_feature_name(radius_km: float, kind: str, window: int) -> str:
    suffix = radius_suffix(radius_km)
    if kind == "lag":
        return f"radius_{suffix}_total_volume_lag_{int(window)}"
    if kind == "rollmean":
        return f"radius_{suffix}_total_volume_rollmean_{int(window)}"
    if kind == "rollstd":
        return f"radius_{suffix}_total_volume_rollstd_{int(window)}"
    if kind == "per_charger_lag":
        return f"radius_{suffix}_volume_per_charger_lag_{int(window)}"
    raise ValueError(f"Unsupported radius demand feature kind: {kind}")


RADIUS_DEMAND_FEATURE_COLUMNS = [
    radius_demand_feature_name(radius, kind, window)
    for radius, kind, window in RADIUS_DEMAND_FEATURE_SPECS
]
SPATIAL_CONTEXT_FEATURE_COLUMNS = STATIC_FEATURE_COLUMNS + TAZ_DEMAND_FEATURE_COLUMNS + RADIUS_DEMAND_FEATURE_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add static spatial density and causal TAZ-level demand history features."
    )
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument(
        "--history-path",
        default="",
        help="Optional feature store that precedes input chronologically, used only to seed causal TAZ lags.",
    )
    parser.add_argument(
        "--station-list-path",
        default="",
        help="Optional station_list.csv used as the static station universe for density features.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def as_float32(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("float32")


def station_id_as_str(series: pd.Series) -> pd.Series:
    return series.astype(str)


def load_station_meta(input_df: pd.DataFrame, station_list_path: Path | None) -> pd.DataFrame:
    meta_cols = ["station_id", "TAZID", "charge_count", "fast_count", "longitude", "latitude"]
    if station_list_path and station_list_path.exists():
        station_meta = pd.read_csv(station_list_path, usecols=lambda col: col in meta_cols)
    else:
        available_cols = [col for col in meta_cols if col in input_df.columns]
        station_meta = input_df[available_cols].drop_duplicates(subset=["station_id"]).copy()

    missing = sorted(set(meta_cols) - set(station_meta.columns))
    if missing:
        raise ValueError("Station metadata is missing columns: " + ", ".join(missing))

    station_meta = station_meta[meta_cols].copy()
    station_meta["station_id"] = station_id_as_str(station_meta["station_id"])
    for col in ["TAZID", "charge_count", "fast_count", "longitude", "latitude"]:
        station_meta[col] = pd.to_numeric(station_meta[col], errors="coerce")
    station_meta = station_meta.dropna(subset=["station_id", "TAZID", "longitude", "latitude"]).copy()
    station_meta = station_meta.drop_duplicates(subset=["station_id"], keep="first").reset_index(drop=True)
    return station_meta


def haversine_distance_matrix_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    earth_radius_km = 6371.0088
    lat_rad = np.radians(lat.astype(float))
    lon_rad = np.radians(lon.astype(float))
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2.0) ** 2
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_static_spatial_features(station_meta: pd.DataFrame) -> pd.DataFrame:
    meta = station_meta.sort_values("station_id").reset_index(drop=True).copy()
    distance = haversine_distance_matrix_km(meta["latitude"].to_numpy(), meta["longitude"].to_numpy())
    np.fill_diagonal(distance, np.nan)

    charge_count = meta["charge_count"].fillna(0.0).to_numpy(dtype=float)
    fast_count = meta["fast_count"].fillna(0.0).to_numpy(dtype=float)

    features = pd.DataFrame({"station_id": meta["station_id"]})
    for radius in RADIUS_KM:
        suffix = f"{int(radius * 1000)}m"
        within = distance <= radius
        features[f"spatial_station_count_{suffix}"] = np.nansum(within, axis=1).astype("float32")
        features[f"spatial_charger_count_{suffix}"] = np.nansum(within * charge_count[None, :], axis=1).astype("float32")
        features[f"spatial_fast_charger_count_{suffix}"] = np.nansum(within * fast_count[None, :], axis=1).astype("float32")

    sorted_distance = np.sort(distance, axis=1)
    features["spatial_nearest_station_km"] = sorted_distance[:, 0].astype("float32")

    for col in STATIC_FEATURE_COLUMNS:
        features[col] = as_float32(features[col])
    return features[["station_id", *STATIC_FEATURE_COLUMNS]]


def minimal_demand_frame(path: Path, *, is_current: bool) -> pd.DataFrame:
    cols = ["station_id", "time", "TAZID", "charge_count", "volume"]
    df = pd.read_parquet(path, columns=cols)
    df = df.copy()
    df["station_id"] = station_id_as_str(df["station_id"])
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["TAZID"] = pd.to_numeric(df["TAZID"], errors="coerce")
    df["charge_count"] = pd.to_numeric(df["charge_count"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["__is_current"] = bool(is_current)
    if is_current:
        df["__row_id"] = np.arange(len(df), dtype=np.int64)
    else:
        df["__row_id"] = -1
    return df


def load_combined_demand(input_path: Path, history_path: Path | None) -> pd.DataFrame:
    frames = []
    if history_path and history_path.exists():
        frames.append(minimal_demand_frame(history_path, is_current=False))
    frames.append(minimal_demand_frame(input_path, is_current=True))
    calc = pd.concat(frames, ignore_index=True)
    calc = calc.dropna(subset=["station_id", "time"]).copy()
    calc = calc.sort_values(["station_id", "time", "__is_current"]).drop_duplicates(
        subset=["station_id", "time"],
        keep="last",
    )
    return calc.reset_index(drop=True)


def build_taz_demand_features(input_path: Path, history_path: Path | None) -> pd.DataFrame:
    calc = load_combined_demand(input_path, history_path)
    calc = calc.dropna(subset=["TAZID"]).copy()

    taz_total = (
        calc.groupby(["TAZID", "time"], sort=False)["volume"]
        .sum(min_count=1)
        .rename("__taz_volume_total")
        .reset_index()
    )
    calc = calc.merge(taz_total, on=["TAZID", "time"], how="left")
    calc["__taz_total_volume"] = calc["__taz_volume_total"]

    calc = calc.sort_values(["station_id", "time", "__is_current"]).reset_index(drop=True)
    grouped = calc.groupby("station_id", sort=False)["__taz_total_volume"]
    for window in TAZ_VOLUME_LAGS:
        calc[f"taz_total_volume_lag_{window}"] = as_float32(grouped.shift(window))

    shifted_1 = grouped.shift(1)
    rolling_grouped = shifted_1.groupby(calc["station_id"], sort=False)
    for window in TAZ_VOLUME_ROLLING_WINDOWS:
        rolling = rolling_grouped.rolling(window=window, min_periods=1)
        calc[f"taz_total_volume_rollmean_{window}"] = as_float32(
            rolling.mean().reset_index(level=0, drop=True)
        )
        calc[f"taz_total_volume_rollstd_{window}"] = as_float32(
            rolling.std(ddof=0).reset_index(level=0, drop=True)
        )
        calc[f"taz_total_volume_rollmax_{window}"] = as_float32(
            rolling.max().reset_index(level=0, drop=True)
        )

    features = calc.loc[calc["__is_current"], ["__row_id", *TAZ_DEMAND_FEATURE_COLUMNS]].copy()
    features = features.sort_values("__row_id").drop(columns=["__row_id"]).reset_index(drop=True)
    return features


def build_radius_adjacency(station_meta: pd.DataFrame, *, radius_km: float) -> sparse.csr_matrix:
    meta = station_meta.sort_values("station_id").reset_index(drop=True)
    distance = haversine_distance_matrix_km(meta["latitude"].to_numpy(), meta["longitude"].to_numpy())
    np.fill_diagonal(distance, np.nan)
    rows, cols = np.where(distance <= float(radius_km))
    values = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(meta), len(meta)))


def build_radius_demand_features(
    input_path: Path,
    history_path: Path | None,
    station_meta: pd.DataFrame,
) -> pd.DataFrame:
    calc = load_combined_demand(input_path, history_path)
    current = calc.loc[calc["__is_current"], ["__row_id", "station_id", "time"]].copy()
    current = current.sort_values("__row_id").reset_index(drop=True)

    meta = station_meta.sort_values("station_id").reset_index(drop=True).copy()
    station_index = pd.Index(meta["station_id"].astype(str))
    time_index = pd.Index(pd.to_datetime(calc["time"], errors="coerce").dropna().sort_values().unique())

    pivot = (
        calc.pivot_table(index="time", columns="station_id", values="volume", aggfunc="first")
        .reindex(index=time_index, columns=station_index)
    )
    volume = pivot.to_numpy(dtype=np.float32)
    volume_filled = np.nan_to_num(volume, nan=0.0)
    observed = np.isfinite(volume).astype(np.float32)

    time_pos = time_index.get_indexer(pd.to_datetime(current["time"], errors="coerce"))
    station_pos = station_index.get_indexer(current["station_id"].astype(str))
    valid_lookup = (time_pos >= 0) & (station_pos >= 0)

    def take(matrix: np.ndarray) -> np.ndarray:
        values = np.full(len(current), np.nan, dtype=np.float32)
        values[valid_lookup] = matrix[time_pos[valid_lookup], station_pos[valid_lookup]]
        return values

    features = pd.DataFrame(index=np.arange(len(current)))
    charger_count = pd.to_numeric(meta["charge_count"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    radius_cache: dict[float, tuple[pd.DataFrame, np.ndarray]] = {}

    for radius_km, kind, window in RADIUS_DEMAND_FEATURE_SPECS:
        if radius_km not in radius_cache:
            adjacency = build_radius_adjacency(meta, radius_km=radius_km)
            summed = np.asarray(adjacency.dot(volume_filled.T).T, dtype=np.float32)
            counts = np.asarray(adjacency.dot(observed.T).T, dtype=np.float32)
            summed[counts <= 0] = np.nan
            radius_volume = pd.DataFrame(summed, index=time_index, columns=station_index)
            radius_chargers = np.asarray(adjacency.dot(charger_count), dtype=np.float32)
            radius_cache[radius_km] = (radius_volume, radius_chargers)

        radius_volume, radius_chargers = radius_cache[radius_km]
        feature_name = radius_demand_feature_name(radius_km, kind, int(window))
        if kind == "lag":
            values = take(radius_volume.shift(int(window)).to_numpy(dtype=np.float32))
        elif kind == "rollmean":
            values = take(
                radius_volume.shift(1).rolling(window=int(window), min_periods=1).mean().to_numpy(dtype=np.float32)
            )
        elif kind == "rollstd":
            values = take(
                radius_volume.shift(1).rolling(window=int(window), min_periods=1).std(ddof=0).to_numpy(dtype=np.float32)
            )
        elif kind == "per_charger_lag":
            lag_values = take(radius_volume.shift(int(window)).to_numpy(dtype=np.float32))
            denom = np.full(len(current), np.nan, dtype=np.float32)
            denom[valid_lookup] = radius_chargers[station_pos[valid_lookup]]
            values = lag_values / np.where(denom > 0, denom, np.nan)
        else:
            raise ValueError(f"Unsupported radius demand feature kind: {kind}")
        features[feature_name] = values.astype("float32")

    return features[RADIUS_DEMAND_FEATURE_COLUMNS]


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path)
    output_path = Path(args.output_path)
    history_path = Path(args.history_path) if args.history_path else None
    station_list_path = Path(args.station_list_path) if args.station_list_path else None

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Use --overwrite to replace it.")

    df = pd.read_parquet(input_path)
    df["station_id"] = station_id_as_str(df["station_id"])

    station_meta = load_station_meta(df, station_list_path)
    static_features = build_static_spatial_features(station_meta)
    taz_features = build_taz_demand_features(input_path, history_path)
    radius_features = build_radius_demand_features(input_path, history_path, station_meta)

    if len(taz_features) != len(df):
        raise RuntimeError(f"TAZ feature row count mismatch: {len(taz_features)} vs input {len(df)}")
    if len(radius_features) != len(df):
        raise RuntimeError(f"Radius feature row count mismatch: {len(radius_features)} vs input {len(df)}")

    out = df.merge(static_features, on="station_id", how="left")
    out = pd.concat([out.reset_index(drop=True), taz_features, radius_features], axis=1)
    for col in SPATIAL_CONTEXT_FEATURE_COLUMNS:
        out[col] = as_float32(out[col])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)
    metadata = {
        "input_path": str(input_path),
        "history_path": str(history_path) if history_path else "",
        "station_list_path": str(station_list_path) if station_list_path else "",
        "output_path": str(output_path),
        "row_count": int(len(out)),
        "station_count": int(out["station_id"].nunique()),
        "added_spatial_context_feature_columns": SPATIAL_CONTEXT_FEATURE_COLUMNS,
        "static_density_radius_km": RADIUS_KM,
        "taz_volume_lags": TAZ_VOLUME_LAGS,
        "taz_volume_rolling_windows": TAZ_VOLUME_ROLLING_WINDOWS,
        "radius_demand_feature_specs": [
            {
                "radius_km": radius,
                "kind": kind,
                "window": window,
                "feature": radius_demand_feature_name(radius, kind, window),
            }
            for radius, kind, window in RADIUS_DEMAND_FEATURE_SPECS
        ],
        "causality": (
            "TAZ demand features use only shifted same-TAZ total demand, including the station itself only through past rows. "
            "Radius demand features aggregate neighboring stations inside each radius, excluding the focal station, and use shifted history only. "
            "Current and future rows are excluded."
        ),
    }
    output_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
