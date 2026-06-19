from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import load_yaml
from forecasting.cv import filter_fold_rows
from forecasting.data import prepare_supervised

HORIZONS = [1, 3, 6, 12, 24]
TOP_QUANTILE = 0.99


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pre-Experiment-2 diagnostics for volume tail modeling."
    )
    parser.add_argument(
        "--prediction-cache-dir",
        default=(
            "outputs/experiments/diagnostics/volume_arx_lgbm_bucket_comparison/"
            "validation_predictions"
        ),
    )
    parser.add_argument("--preprocessor", default="to_be")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--volume-root", default="outputs/experiments/volume")
    parser.add_argument("--train-feature-store", default="data/experiments/feb2023_holdout/train/to_be/feature_store.parquet")
    parser.add_argument("--station-list", default="data/experiments/feb2023_holdout/validation/station_list.csv")
    parser.add_argument("--output-dir", default="outputs/experiments/diagnostics/volume_experiment2_precheck")
    return parser.parse_args()


def prediction_path(cache_dir: Path, *, preprocessor: str, horizon: int) -> Path:
    return cache_dir / f"{preprocessor}_arx_horizon{horizon}_validation_predictions.parquet"


def experiment_dir(volume_root: Path, *, horizon: int, preprocessor: str, model_key: str, version: str) -> Path:
    return volume_root / f"horizon{horizon}" / f"{preprocessor}_{model_key}_{version}"


def load_report(exp_dir: Path) -> dict[str, Any]:
    path = exp_dir / "report_tuned.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing tuned report: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_validation_predictions(path: Path, station_list: pd.DataFrame) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing validation prediction cache: {path}")
    df = pd.read_parquet(path)
    required = {"station_id", "time", "y_time", "fold", "valid_month", "y", "prediction", "horizon"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    df["station_id"] = df["station_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["y_time"] = pd.to_datetime(df["y_time"], errors="coerce")
    out = df.merge(station_list, on="station_id", how="left", validate="many_to_one")
    out["y_per_charger"] = pd.to_numeric(out["y"], errors="coerce") / pd.to_numeric(
        out["charge_count"], errors="coerce"
    ).replace(0, np.nan)
    return out


def top_tail(df: pd.DataFrame, *, q: float = TOP_QUANTILE) -> tuple[pd.DataFrame, float]:
    threshold = float(df["y"].quantile(q))
    return df.loc[df["y"] > threshold].copy(), threshold


def concentration_metrics(
    top_df: pd.DataFrame,
    *,
    horizon: int,
    threshold: float,
    total_n: int,
    total_station_count: int,
) -> dict[str, Any]:
    station_counts = top_df["station_id"].value_counts()
    station_share = station_counts / len(top_df)
    hour_counts = top_df["y_time"].dt.hour.value_counts(normalize=True)
    dow_counts = top_df["y_time"].dt.dayofweek.value_counts(normalize=True)
    hhi = float(np.square(station_share.to_numpy(dtype=float)).sum())
    return {
        "horizon": horizon,
        "top1_threshold": threshold,
        "total_rows": int(total_n),
        "top1_rows": int(len(top_df)),
        "top1_sample_share": float(len(top_df) / total_n),
        "top1_station_count": int(top_df["station_id"].nunique()),
        "top1_station_share": float(top_df["station_id"].nunique() / total_station_count)
        if total_station_count
        else float("nan"),
        "top1_station_hhi": hhi,
        "top1_top1_station_share": float(station_share.iloc[0]) if len(station_share) else float("nan"),
        "top1_top5_station_share": float(station_share.head(5).sum()),
        "top1_top10_station_share": float(station_share.head(10).sum()),
        "top1_peak_hour": int(hour_counts.index[0]) if len(hour_counts) else None,
        "top1_peak_hour_share": float(hour_counts.iloc[0]) if len(hour_counts) else float("nan"),
        "top1_peak_dow": int(dow_counts.index[0]) if len(dow_counts) else None,
        "top1_peak_dow_share": float(dow_counts.iloc[0]) if len(dow_counts) else float("nan"),
        "top1_weekend_share": float(top_df["y_time"].dt.dayofweek.isin([5, 6]).mean()),
        "top1_mean_y": float(top_df["y"].mean()),
        "top1_p95_y": float(top_df["y"].quantile(0.95)),
        "top1_max_y": float(top_df["y"].max()),
        "top1_mean_charge_count": float(pd.to_numeric(top_df["charge_count"], errors="coerce").mean()),
        "top1_mean_y_per_charger": float(top_df["y_per_charger"].mean()),
        "top1_p95_y_per_charger": float(top_df["y_per_charger"].quantile(0.95)),
        "top1_max_y_per_charger": float(top_df["y_per_charger"].max()),
    }


def top_station_rows(top_df: pd.DataFrame, *, horizon: int, top_n: int = 25) -> pd.DataFrame:
    rows = (
        top_df.groupby(["station_id"], as_index=False)
        .agg(
            top1_rows=("y", "size"),
            mean_y=("y", "mean"),
            max_y=("y", "max"),
            mean_y_per_charger=("y_per_charger", "mean"),
            charge_count=("charge_count", "first"),
            fast_count=("fast_count", "first"),
            slow_count=("slow_count", "first"),
            TAZID=("TAZID", "first"),
        )
        .sort_values("top1_rows", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    rows.insert(0, "horizon", horizon)
    rows["top1_row_share"] = rows["top1_rows"] / len(top_df)
    return rows


def top_hour_rows(top_df: pd.DataFrame, *, horizon: int) -> pd.DataFrame:
    rows = (
        top_df.assign(hour=top_df["y_time"].dt.hour, dayofweek=top_df["y_time"].dt.dayofweek)
        .groupby(["hour", "dayofweek"], as_index=False)
        .agg(top1_rows=("y", "size"), mean_y=("y", "mean"))
        .sort_values("top1_rows", ascending=False)
        .reset_index(drop=True)
    )
    rows.insert(0, "horizon", horizon)
    rows["top1_row_share"] = rows["top1_rows"] / len(top_df)
    return rows


def train_supervised_for_horizon(train_feature_store: Path, *, horizon: int) -> pd.DataFrame:
    train = pd.read_parquet(train_feature_store, columns=["station_id", "time", "volume"])
    train["station_id"] = train["station_id"].astype(str)
    train_df, _ = prepare_supervised(
        train,
        target_col="volume",
        zone_col="station_id",
        time_col="time",
        horizon=horizon,
        include_current_target=False,
    )
    return train_df.dropna(subset=["y", "y_time"]).copy()


def fold_train_stats(
    train_df: pd.DataFrame,
    *,
    train_months: list[pd.Period],
    valid_month: pd.Period,
) -> pd.DataFrame:
    fold_train_df, _ = filter_fold_rows(
        train_df,
        time_col="time",
        y_time_col="y_time",
        train_months=train_months,
        valid_month=valid_month,
    )
    stats = (
        fold_train_df.groupby("station_id", as_index=False)["y"]
        .agg(
            train_y_count="count",
            train_y_mean="mean",
            train_y_p95=lambda x: float(x.quantile(0.95)),
            train_y_p99=lambda x: float(x.quantile(0.99)),
            train_y_max="max",
        )
    )
    return stats


def train_exceedance_metrics(
    top_df: pd.DataFrame,
    *,
    train_df: pd.DataFrame,
    report: dict[str, Any],
    horizon: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    fold_reports = report.get("best_fold_reports", [])
    enriched: list[pd.DataFrame] = []
    for fold_report in fold_reports:
        fold = int(fold_report["fold"])
        train_months = [pd.Period(month, freq="M") for month in fold_report["train_months"]]
        valid_month = pd.Period(str(fold_report["valid_month"]), freq="M")
        stats = fold_train_stats(train_df, train_months=train_months, valid_month=valid_month)
        fold_top = top_df.loc[top_df["fold"] == fold].copy()
        fold_top = fold_top.merge(stats, on="station_id", how="left", validate="many_to_one")
        enriched.append(fold_top)

    out = pd.concat(enriched, ignore_index=True) if enriched else top_df.iloc[0:0].copy()
    out["no_station_train_history"] = out["train_y_count"].isna()
    out["exceeds_train_station_p95"] = out["y"] > out["train_y_p95"]
    out["exceeds_train_station_p99"] = out["y"] > out["train_y_p99"]
    out["exceeds_train_station_max"] = out["y"] > out["train_y_max"]
    out["y_to_train_station_max"] = out["y"] / out["train_y_max"].replace(0, np.nan)

    metrics = {
        "horizon": horizon,
        "top1_rows": int(len(out)),
        "no_station_train_history_share": float(out["no_station_train_history"].mean()),
        "exceeds_train_station_p95_share": float(out["exceeds_train_station_p95"].fillna(False).mean()),
        "exceeds_train_station_p99_share": float(out["exceeds_train_station_p99"].fillna(False).mean()),
        "exceeds_train_station_max_share": float(out["exceeds_train_station_max"].fillna(False).mean()),
        "median_y_to_train_station_max": float(out["y_to_train_station_max"].median()),
        "p95_y_to_train_station_max": float(out["y_to_train_station_max"].quantile(0.95)),
        "max_y_to_train_station_max": float(out["y_to_train_station_max"].max()),
    }
    detail_cols = [
        "horizon",
        "fold",
        "valid_month",
        "station_id",
        "time",
        "y_time",
        "y",
        "train_y_p95",
        "train_y_p99",
        "train_y_max",
        "no_station_train_history",
        "exceeds_train_station_p95",
        "exceeds_train_station_p99",
        "exceeds_train_station_max",
        "y_to_train_station_max",
        "charge_count",
        "y_per_charger",
    ]
    return metrics, out[[col for col in detail_cols if col in out.columns]]


def feature_group(feature: str) -> str:
    if feature in {"hour", "dayofweek", "month", "is_weekend"} or feature.endswith(("_sin", "_cos")):
        return "calendar"
    if feature in {"charge_count", "slow_count", "fast_count", "longitude", "latitude", "fast_ratio", "slow_ratio", "has_fast"}:
        return "station_meta"
    if feature.startswith("volume_"):
        if "is_missing" in feature or "staleness" in feature or "outlier" in feature:
            return "volume_reliability"
        if "lag" in feature:
            return "volume_lag"
        if "roll" in feature:
            return "volume_rolling"
        return "volume_derived"
    if feature.startswith("duration_"):
        return "duration"
    if feature.startswith("occupancy_"):
        return "occupancy"
    if feature.startswith(("e_price", "s_price", "price_gap")):
        return "price"
    if feature in {"T", "P", "P0", "U", "RAIN", "Td", "is_rain", "dewpoint_gap", "pressure_rollmean_24"}:
        return "weather"
    if feature.startswith(("T_", "P_", "P0_", "U_", "RAIN_", "Td_", "rain_", "humidity_")):
        return "weather"
    return "other"


def feature_window(feature: str) -> int | None:
    match = re.search(r"_(?:lag|rollmean|rollstd|rollmax|rollmin|rollsum|count)_(\d+)$", feature)
    return int(match.group(1)) if match else None


def feature_audit(volume_root: Path, *, preprocessor: str, version: str, horizons: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    report_rows: list[dict[str, Any]] = []
    group_rows: list[pd.DataFrame] = []
    window_rows: list[pd.DataFrame] = []
    for horizon in horizons:
        exp_dir = experiment_dir(
            volume_root,
            horizon=horizon,
            preprocessor=preprocessor,
            model_key="lgbm",
            version=version,
        )
        report = load_report(exp_dir)
        features = list(report.get("used_feature_columns") or [])
        windows = [feature_window(feature) for feature in features]
        report_rows.append(
            {
                "horizon": horizon,
                "n_features": len(features),
                "n_volume_features": sum(feature_group(feature).startswith("volume") for feature in features),
                "max_configured_window": max([w for w in windows if w is not None], default=0),
                "has_weekly_window_168": any(w == 168 for w in windows if w is not None),
            }
        )

        importance_path = exp_dir / "feature_importance_top30.csv"
        if not importance_path.exists():
            continue
        imp = pd.read_csv(importance_path)
        imp["horizon"] = horizon
        imp["feature_group"] = imp["feature"].map(feature_group)
        imp["window"] = imp["feature"].map(feature_window)
        grouped = (
            imp.groupby(["horizon", "feature_group"], as_index=False)["importance"]
            .sum()
            .sort_values(["horizon", "importance"], ascending=[True, False])
        )
        grouped["importance_share_top30"] = grouped["importance"] / grouped.groupby("horizon")["importance"].transform("sum")
        group_rows.append(grouped)

        win = (
            imp.dropna(subset=["window"])
            .assign(window=lambda x: x["window"].astype(int))
            .groupby(["horizon", "window"], as_index=False)["importance"]
            .sum()
            .sort_values(["horizon", "importance"], ascending=[True, False])
        )
        if not win.empty:
            win["importance_share_windowed_top30"] = win["importance"] / win.groupby("horizon")["importance"].transform("sum")
            window_rows.append(win)

    feature_summary = pd.DataFrame(report_rows)
    group_summary = pd.concat(group_rows, ignore_index=True) if group_rows else pd.DataFrame()
    window_summary = pd.concat(window_rows, ignore_index=True) if window_rows else pd.DataFrame()
    return feature_summary, group_summary, window_summary


def write_summary(
    *,
    output_dir: Path,
    concentration: pd.DataFrame,
    exceedance: pd.DataFrame,
    feature_summary: pd.DataFrame,
    group_summary: pd.DataFrame,
    artifacts: list[Path],
) -> Path:
    lines = [
        "# Experiment 2 Precheck: Volume Tail Audit",
        "",
        "Top tail is defined as validation rows with `y > p99(y)` within each horizon.",
        "",
        "## Top 1% Concentration",
        "",
        concentration[
            [
                "horizon",
                "top1_rows",
                "top1_station_count",
                "top1_top10_station_share",
                "top1_peak_hour",
                "top1_peak_hour_share",
                "top1_mean_y",
                "top1_mean_y_per_charger",
                "top1_p95_y_per_charger",
            ]
        ].to_csv(index=False, float_format="%.4f"),
        "## Train Exceedance",
        "",
        exceedance.to_csv(index=False, float_format="%.4f"),
        "## Feature Audit",
        "",
        feature_summary.to_csv(index=False),
    ]
    if not group_summary.empty:
        top_groups = group_summary.sort_values(["horizon", "importance"], ascending=[True, False])
        lines += [
            "## LGBM Top-30 Importance By Group",
            "",
            top_groups.to_csv(index=False, float_format="%.4f"),
        ]
    lines += [
        "## Artifacts",
        "",
        *[f"- `{path}`" for path in artifacts],
        "",
    ]
    path = output_dir / "experiment2_precheck_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.prediction_cache_dir)
    volume_root = Path(args.volume_root)
    station_list = pd.read_csv(args.station_list)
    station_list["station_id"] = station_list["station_id"].astype(str)

    concentration_rows: list[dict[str, Any]] = []
    top_station_frames: list[pd.DataFrame] = []
    top_hour_frames: list[pd.DataFrame] = []
    exceedance_rows: list[dict[str, Any]] = []
    exceedance_detail_frames: list[pd.DataFrame] = []

    for horizon in args.horizons:
        pred = load_validation_predictions(
            prediction_path(cache_dir, preprocessor=args.preprocessor, horizon=horizon),
            station_list,
        )
        top_df, threshold = top_tail(pred)
        concentration_rows.append(
            concentration_metrics(
                top_df,
                horizon=horizon,
                threshold=threshold,
                total_n=len(pred),
                total_station_count=pred["station_id"].nunique(),
            )
        )
        top_station_frames.append(top_station_rows(top_df, horizon=horizon))
        top_hour_frames.append(top_hour_rows(top_df, horizon=horizon))

        print(f"Building fold-specific train stats for horizon={horizon}")
        train_df = train_supervised_for_horizon(Path(args.train_feature_store), horizon=horizon)
        report = load_report(
            experiment_dir(
                volume_root,
                horizon=horizon,
                preprocessor=args.preprocessor,
                model_key="arx",
                version=args.version,
            )
        )
        metrics, detail = train_exceedance_metrics(
            top_df,
            train_df=train_df,
            report=report,
            horizon=horizon,
        )
        exceedance_rows.append(metrics)
        exceedance_detail_frames.append(detail)

    concentration = pd.DataFrame(concentration_rows)
    top_stations = pd.concat(top_station_frames, ignore_index=True)
    top_hours = pd.concat(top_hour_frames, ignore_index=True)
    exceedance = pd.DataFrame(exceedance_rows)
    exceedance_detail = pd.concat(exceedance_detail_frames, ignore_index=True)
    feature_summary, group_summary, window_summary = feature_audit(
        volume_root,
        preprocessor=args.preprocessor,
        version=args.version,
        horizons=args.horizons,
    )

    paths = [
        output_dir / "top1_concentration_by_horizon.csv",
        output_dir / "top1_station_concentration_top25.csv",
        output_dir / "top1_hour_dayofweek_concentration.csv",
        output_dir / "top1_train_exceedance_by_horizon.csv",
        output_dir / "top1_train_exceedance_detail.parquet",
        output_dir / "lgbm_feature_count_by_horizon.csv",
        output_dir / "lgbm_top30_importance_by_group.csv",
        output_dir / "lgbm_top30_importance_by_window.csv",
    ]
    concentration.to_csv(paths[0], index=False)
    top_stations.to_csv(paths[1], index=False)
    top_hours.to_csv(paths[2], index=False)
    exceedance.to_csv(paths[3], index=False)
    exceedance_detail.to_parquet(paths[4], index=False)
    feature_summary.to_csv(paths[5], index=False)
    group_summary.to_csv(paths[6], index=False)
    window_summary.to_csv(paths[7], index=False)
    summary_path = write_summary(
        output_dir=output_dir,
        concentration=concentration,
        exceedance=exceedance,
        feature_summary=feature_summary,
        group_summary=group_summary,
        artifacts=paths,
    )

    print("Saved artifacts:")
    for path in [*paths, summary_path]:
        print(path)


if __name__ == "__main__":
    main()
