from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


VOLUME_COLUMNS = [
    "station_id",
    "mean_volume",
    "daily_cv",
    "missing_rate",
    "obs_count",
    "demand_vol_2x2",
    "demand_vol_3x3",
    "gmm_diag_k2",
]

OCCUPANCY_COLUMNS = [
    "station_id",
    "mean_occ",
    "occ_daily_cv",
    "p90_occ_mean",
    "share_ge_80_mean",
    "high_plus_hour_rate",
    "severe_hour_rate",
    "mean_volume",
    "daily_cv",
    "demand_vol_2x2",
    "demand_vol_3x3",
    "occ_cv_2x2",
    "occ_cv_3x3",
    "occ_high066_cv_2x2",
    "kmeans_occ_k3",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create deterministic station segment membership files for exp03 segmented LGBM."
    )
    parser.add_argument(
        "--feature-store",
        default="data/experiments/feb2023_holdout/train/to_be/feature_store.parquet",
        help="Pre-test TO-BE train feature store used for station-level profiling.",
    )
    parser.add_argument(
        "--station-hourly-path",
        default="data/experiments/feb2023_holdout/train/to_be/station_hourly.parquet",
        help="Optional raw station-hour table used only for target missing-rate diagnostics.",
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--volume-output-name",
        default="all_station_best_candidate_membership.csv",
    )
    parser.add_argument(
        "--occupancy-output-name",
        default="occupancy_segmentation_membership.csv",
    )
    return parser.parse_args()


def coefficient_of_variation(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float("nan")
    mean = float(values.mean())
    if abs(mean) < 1e-12:
        return 0.0
    return float(values.std(ddof=0) / mean)


def high_low(series: pd.Series, threshold: float) -> pd.Series:
    return np.where(pd.to_numeric(series, errors="coerce") >= threshold, "high", "low")


def tertile(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    ranks = numeric.rank(method="average", pct=True)
    labels = pd.Series("mid", index=series.index, dtype="object")
    labels.loc[ranks <= 1 / 3] = "low"
    labels.loc[ranks > 2 / 3] = "high"
    labels.loc[numeric.isna()] = "low"
    return labels


def add_cluster_labels(
    frame: pd.DataFrame,
    *,
    columns: list[str],
    n_clusters: int,
    random_state: int,
) -> np.ndarray:
    values = frame[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    values = values.fillna(values.median(numeric_only=True)).fillna(0.0)
    if len(values) < n_clusters:
        return np.zeros(len(values), dtype=int)

    try:
        from sklearn.cluster import KMeans
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler

        scaled = StandardScaler().fit_transform(values)
        if n_clusters == 2:
            model = GaussianMixture(n_components=2, covariance_type="diag", random_state=random_state)
            return model.fit_predict(scaled)
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
        return model.fit_predict(scaled)
    except Exception:
        rank = values.mean(axis=1).rank(method="first", pct=True).to_numpy()
        return np.minimum((rank * n_clusters).astype(int), n_clusters - 1)


def load_missing_rate(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["station_id", "missing_rate"])
    raw = pd.read_parquet(path, columns=["station_id", "volume"])
    raw["station_id"] = raw["station_id"].astype(str)
    return (
        raw.groupby("station_id", as_index=False)
        .agg(missing_rate=("volume", lambda s: float(pd.to_numeric(s, errors="coerce").isna().mean())))
    )


def build_profiles(feature_store_path: Path, station_hourly_path: Path) -> pd.DataFrame:
    required = ["station_id", "time", "volume", "occupancy_mean_rate"]
    df = pd.read_parquet(feature_store_path, columns=required)
    df["station_id"] = df["station_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["occupancy_mean_rate"] = pd.to_numeric(df["occupancy_mean_rate"], errors="coerce")
    df = df.dropna(subset=["station_id", "time"]).copy()
    df["date"] = df["time"].dt.date

    daily_volume = (
        df.dropna(subset=["volume"])
        .groupby(["station_id", "date"], as_index=False)["volume"]
        .sum()
    )
    daily_occ = (
        df.dropna(subset=["occupancy_mean_rate"])
        .groupby(["station_id", "date"], as_index=False)["occupancy_mean_rate"]
        .mean()
    )

    profiles = (
        df.groupby("station_id", as_index=False)
        .agg(
            mean_volume=("volume", "mean"),
            obs_count=("volume", "count"),
            mean_occ=("occupancy_mean_rate", "mean"),
            p90_occ_mean=("occupancy_mean_rate", lambda s: float(s.quantile(0.90))),
            share_ge_80_mean=("occupancy_mean_rate", lambda s: float((s >= 0.80).mean())),
            high_plus_hour_rate=("occupancy_mean_rate", lambda s: float((s >= 0.66).mean())),
            severe_hour_rate=("occupancy_mean_rate", lambda s: float((s >= 0.90).mean())),
        )
        .merge(
            daily_volume.groupby("station_id", as_index=False)
            .agg(daily_cv=("volume", coefficient_of_variation)),
            on="station_id",
            how="left",
        )
        .merge(
            daily_occ.groupby("station_id", as_index=False)
            .agg(occ_daily_cv=("occupancy_mean_rate", coefficient_of_variation)),
            on="station_id",
            how="left",
        )
        .merge(load_missing_rate(station_hourly_path), on="station_id", how="left")
    )
    profiles["missing_rate"] = profiles["missing_rate"].fillna(0.0)
    return profiles.sort_values("station_id").reset_index(drop=True)


def add_segment_columns(profiles: pd.DataFrame) -> pd.DataFrame:
    out = profiles.copy()
    volume_level = high_low(out["mean_volume"], float(out["mean_volume"].median()))
    volume_cv = high_low(out["daily_cv"], float(out["daily_cv"].median()))
    out["demand_vol_2x2"] = ["D_" + d + "_V_" + v for d, v in zip(volume_level, volume_cv)]

    volume_tertile = tertile(out["mean_volume"])
    cv_tertile = tertile(out["daily_cv"])
    out["demand_vol_3x3"] = ["D_" + d + "_V_" + v for d, v in zip(volume_tertile, cv_tertile)]

    occ_level = high_low(out["mean_occ"], float(out["mean_occ"].median()))
    occ_cv = high_low(out["occ_daily_cv"], float(out["occ_daily_cv"].median()))
    out["occ_cv_2x2"] = ["O_" + o + "_CV_" + c for o, c in zip(occ_level, occ_cv)]

    occ_tertile = tertile(out["mean_occ"])
    occ_cv_tertile = tertile(out["occ_daily_cv"])
    out["occ_cv_3x3"] = ["O_" + o + "_CV_" + c for o, c in zip(occ_tertile, occ_cv_tertile)]

    occ_066 = np.where(pd.to_numeric(out["mean_occ"], errors="coerce") >= 0.66, "ge066", "lt066")
    out["occ_high066_cv_2x2"] = ["O_" + o + "_CV_" + c for o, c in zip(occ_066, occ_cv)]

    out["gmm_diag_k2"] = add_cluster_labels(
        out,
        columns=["mean_volume", "daily_cv"],
        n_clusters=2,
        random_state=42,
    )
    out["kmeans_occ_k3"] = add_cluster_labels(
        out,
        columns=["mean_occ", "occ_daily_cv", "p90_occ_mean", "share_ge_80_mean"],
        n_clusters=3,
        random_state=42,
    )
    return out


def main() -> None:
    args = parse_args()
    feature_store_path = Path(args.feature_store)
    station_hourly_path = Path(args.station_hourly_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    profiles = add_segment_columns(build_profiles(feature_store_path, station_hourly_path))
    volume = profiles[VOLUME_COLUMNS].copy()
    occupancy = profiles[OCCUPANCY_COLUMNS].copy()

    volume_path = output_dir / args.volume_output_name
    occupancy_path = output_dir / args.occupancy_output_name
    volume.to_csv(volume_path, index=False)
    occupancy.to_csv(occupancy_path, index=False)
    print(f"Saved volume membership: {volume_path}")
    print(f"Saved occupancy membership: {occupancy_path}")
    print(f"Stations: {len(profiles)}")


if __name__ == "__main__":
    main()
