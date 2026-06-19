from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import load_yaml
from forecasting.data import align_forecast_weather_features
from forecasting.fixed_index import finite_prediction_mask
from forecasting.predictions import apply_prediction_bounds

HORIZONS = [1, 3, 6, 12, 24]
MODEL_ORDER = ["arx", "lgbm", "xgb"]
MODEL_LABELS = {"arx": "ARX", "lgbm": "LGBM", "xgb": "XGB"}
MODEL_FILE_KEYS = {"arx": "ridge", "lgbm": "lgbm", "xgb": "xgb"}
BUCKET_ORDER = [
    "q000_q500",
    "q500_q750",
    "q750_q900",
    "q900_q950",
    "q950_q990",
    "q990_q1000",
]
BUCKET_LABELS = {
    "q000_q500": "0-50%",
    "q500_q750": "50-75%",
    "q750_q900": "75-90%",
    "q900_q950": "90-95%",
    "q950_q990": "95-99%",
    "q990_q1000": "99-100%",
}
QUANTILES = [0.5, 0.75, 0.9, 0.95, 0.99]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create Exp01 occupancy baseline diagnostics.")
    parser.add_argument(
        "--status-csv",
        default="outputs/experiments/01_baseline_matrix/metrics/baseline_matrix_status.csv",
    )
    parser.add_argument(
        "--occupancy-root",
        default="outputs/experiments/01_baseline_matrix/models/occupancy_mean_rate",
    )
    parser.add_argument(
        "--target-volume-path",
        default="data/experiments/feb2023_holdout/validation/station_hourly.parquet",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/experiments/01_baseline_matrix/diagnostics/occupancy_baseline_analysis",
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--force-refresh-predictions", action="store_true")
    return parser.parse_args()


def ordered_unique(values: list[str]) -> list[str]:
    seen = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def model_label(model_key: str) -> str:
    return MODEL_LABELS.get(model_key, model_key.upper())


def load_status(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"target", "status", "horizon", "preprocessor", "model_key", "rmse_mean", "mae_mean"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Status CSV is missing columns: {missing}")
    out = df[(df["target"] == "occupancy_mean_rate") & (df["status"] == "completed")].copy()
    if out.empty:
        raise ValueError("No completed occupancy_mean_rate rows found.")
    out["horizon"] = out["horizon"].astype(int)
    return out


def build_preprocessing_effect(status: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (horizon, model_key), group in status.groupby(["horizon", "model_key"]):
        if set(group["preprocessor"]) < {"as_is", "to_be"}:
            continue
        as_is = group[group["preprocessor"] == "as_is"].iloc[0]
        to_be = group[group["preprocessor"] == "to_be"].iloc[0]
        as_is_rmse = float(as_is["rmse_mean"])
        to_be_rmse = float(to_be["rmse_mean"])
        as_is_mae = float(as_is["mae_mean"])
        to_be_mae = float(to_be["mae_mean"])
        rows.append(
            {
                "horizon": int(horizon),
                "model_key": model_key,
                "model": model_label(str(model_key)),
                "as_is_rmse": as_is_rmse,
                "to_be_rmse": to_be_rmse,
                "rmse_delta_abs": to_be_rmse - as_is_rmse,
                "rmse_delta_pct": (to_be_rmse - as_is_rmse) / as_is_rmse * 100.0,
                "as_is_mae": as_is_mae,
                "to_be_mae": to_be_mae,
                "mae_delta_abs": to_be_mae - as_is_mae,
                "mae_delta_pct": (to_be_mae - as_is_mae) / as_is_mae * 100.0,
                "as_is_n_features": int(as_is.get("n_features", 0)),
                "to_be_n_features": int(to_be.get("n_features", 0)),
            }
        )
    out = pd.DataFrame(rows)
    out["model_order"] = out["model_key"].map({model: idx for idx, model in enumerate(MODEL_ORDER)})
    return out.sort_values(["horizon", "model_order"]).drop(columns=["model_order"]).reset_index(drop=True)


def build_to_be_performance(status: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "horizon",
        "model_key",
        "experiment_name",
        "rmse_mean",
        "rmse_std",
        "mae_mean",
        "mae_std",
        "target_coverage_mean",
        "prediction_coverage_mean",
        "n_features",
    ]
    out = status[status["preprocessor"] == "to_be"][cols].copy()
    out["model"] = out["model_key"].map(model_label)
    out["model_order"] = out["model_key"].map({model: idx for idx, model in enumerate(MODEL_ORDER)})
    return out.sort_values(["horizon", "model_order"]).drop(columns=["model_order"]).reset_index(drop=True)


def exp_dir(occupancy_root: Path, horizon: int, model_key: str) -> Path:
    return occupancy_root / f"horizon{horizon}" / f"to_be_{model_key}_v1"


def load_report(path: Path) -> dict[str, Any]:
    report_path = path / "report_tuned.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing tuned report: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def load_model(path: Path, *, model_key: str, fold: int) -> Any:
    model_file_key = MODEL_FILE_KEYS[model_key]
    model_path = path / "models_tuned" / f"{model_file_key}_fold{fold}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing fold model: {model_path}")
    with model_path.open("rb") as f:
        payload = pickle.load(f)
    return payload["model"]


def completed_to_be_models(status: pd.DataFrame, horizon: int) -> list[str]:
    rows = status[(status["preprocessor"] == "to_be") & (status["horizon"] == horizon)].copy()
    rows["model_order"] = rows["model_key"].map({model: idx for idx, model in enumerate(MODEL_ORDER)})
    return list(rows.sort_values("model_order")["model_key"])


def load_target_volume(path: Path) -> pd.DataFrame:
    target_volume = pd.read_parquet(path, columns=["station_id", "time", "volume"])
    target_volume["station_id"] = target_volume["station_id"].astype(str)
    target_volume["time"] = pd.to_datetime(target_volume["time"], errors="coerce")
    return target_volume.rename(columns={"time": "y_time", "volume": "target_volume"})


def fixed_feature_store_path(cfg: dict[str, Any]) -> Path:
    fixed_cfg = cfg.get("validation", {}).get("fixed_index", {})
    path = str(fixed_cfg.get("feature_store_path", "")).strip()
    if not path:
        raise KeyError("validation.fixed_index.feature_store_path is required.")
    return Path(path)


def build_eval_dataframe(cfg: dict[str, Any], feature_cols: list[str]) -> pd.DataFrame:
    feature_path = fixed_feature_store_path(cfg)
    read_cols = ordered_unique([cfg["zone_col"], cfg["time_col"], cfg["target_col"], *feature_cols])
    df = pd.read_parquet(feature_path, columns=read_cols)
    df[cfg["zone_col"]] = df[cfg["zone_col"]].astype(str)
    df[cfg["time_col"]] = pd.to_datetime(df[cfg["time_col"]], errors="coerce")
    df = df.dropna(subset=[cfg["time_col"]]).sort_values([cfg["zone_col"], cfg["time_col"]]).reset_index(drop=True)
    grouped = df.groupby(cfg["zone_col"], sort=False)
    shift_steps = -int(cfg["horizon"]) + 1
    df["y"] = grouped[cfg["target_col"]].shift(shift_steps)
    df["y_time"] = grouped[cfg["time_col"]].shift(shift_steps)
    df = align_forecast_weather_features(df, cfg)
    keep_cols = ordered_unique([cfg["zone_col"], cfg["time_col"], "y", "y_time", *feature_cols])
    return df[keep_cols].copy()


def valid_months(report: dict[str, Any]) -> dict[int, str]:
    return {int(row["fold"]): str(row["valid_month"]) for row in report.get("best_fold_reports", [])}


def filter_valid_month(df: pd.DataFrame, *, time_col: str, valid_month: str) -> pd.DataFrame:
    period = pd.Period(valid_month, freq="M")
    x_month = df[time_col].dt.to_period("M")
    y_month = df["y_time"].dt.to_period("M")
    return df.loc[(x_month == period) & (y_month == period)].copy()


def predict_model_horizon(
    *,
    model_dir: Path,
    model_key: str,
    cfg: dict[str, Any],
    report: dict[str, Any],
    eval_df: pd.DataFrame,
    target_volume: pd.DataFrame,
    prediction_path: Path,
    force_refresh: bool,
) -> pd.DataFrame:
    if prediction_path.exists() and not force_refresh:
        print(f"Loading cached predictions: {prediction_path}")
        return pd.read_parquet(prediction_path)

    feature_cols = list(report["used_feature_columns"])
    drop_feature_na = bool(cfg.get("validation", {}).get("fixed_index", {}).get("drop_feature_na", False))
    frames: list[pd.DataFrame] = []
    id_cols = [cfg["zone_col"], cfg["time_col"], "y_time"]

    for fold, valid_month in sorted(valid_months(report).items()):
        fold_df = filter_valid_month(eval_df, time_col=cfg["time_col"], valid_month=valid_month)
        if fold_df.empty:
            continue
        target_ok = fold_df[["y", "y_time"]].notna().all(axis=1)
        if drop_feature_na:
            feature_ok = fold_df[feature_cols].notna().all(axis=1)
        else:
            feature_ok = pd.Series(True, index=fold_df.index)
        fold_df = fold_df.loc[target_ok & feature_ok].copy()
        if fold_df.empty:
            continue

        model = load_model(model_dir, model_key=model_key, fold=fold)
        prediction = apply_prediction_bounds(model.predict(fold_df, feature_cols), cfg)
        pred_ok = finite_prediction_mask(fold_df["y"], np.asarray(prediction))
        if not pred_ok.any():
            continue

        pred_df = fold_df.loc[pred_ok, id_cols + ["y"]].copy()
        pred_df["prediction"] = np.asarray(prediction)[pred_ok]
        pred_df["residual"] = pred_df["y"] - pred_df["prediction"]
        pred_df["horizon"] = int(cfg["horizon"])
        pred_df["fold"] = fold
        pred_df["valid_month"] = valid_month
        pred_df["model_key"] = model_key
        pred_df["model"] = model_label(model_key)
        frames.append(pred_df.rename(columns={cfg["zone_col"]: "station_id", cfg["time_col"]: "time"}))

    if not frames:
        raise ValueError(f"No predictions collected for {model_dir}")

    out = pd.concat(frames, ignore_index=True)
    out["station_id"] = out["station_id"].astype(str)
    out = out.merge(target_volume, on=["station_id", "y_time"], how="left", validate="many_to_one")
    out = out.dropna(subset=["target_volume"]).copy()
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(prediction_path, index=False)
    print(f"Saved predictions: {prediction_path}")
    return out


def add_target_volume_buckets(predictions: pd.DataFrame) -> pd.DataFrame:
    values = pd.to_numeric(predictions["target_volume"], errors="coerce").to_numpy(dtype=float)
    q_values = {q: float(np.quantile(values, q)) for q in QUANTILES}
    edges = [0.0, *QUANTILES, 1.0]
    edge_values = [float(np.min(values)), *[q_values[q] for q in QUANTILES], float(np.max(values))]
    out = predictions.copy()
    out["target_volume_bucket"] = ""
    out["target_volume_bucket_label"] = ""
    out["target_volume_bucket_order"] = -1
    out["target_volume_q_low"] = np.nan
    out["target_volume_q_high"] = np.nan
    out["target_volume_y_low"] = np.nan
    out["target_volume_y_high"] = np.nan

    for idx, bucket in enumerate(BUCKET_ORDER):
        y_low = edge_values[idx]
        y_high = edge_values[idx + 1]
        if idx == 0:
            mask = values <= y_high
        elif idx == len(BUCKET_ORDER) - 1:
            mask = values > y_low
        else:
            mask = (values > y_low) & (values <= y_high)
        out.loc[mask, "target_volume_bucket"] = bucket
        out.loc[mask, "target_volume_bucket_label"] = BUCKET_LABELS[bucket]
        out.loc[mask, "target_volume_bucket_order"] = idx + 1
        out.loc[mask, "target_volume_q_low"] = edges[idx]
        out.loc[mask, "target_volume_q_high"] = edges[idx + 1]
        out.loc[mask, "target_volume_y_low"] = y_low
        out.loc[mask, "target_volume_y_high"] = y_high
    return out


def error_metrics(group: pd.DataFrame) -> dict[str, float | int]:
    y = pd.to_numeric(group["y"], errors="coerce").to_numpy(dtype=float)
    prediction = pd.to_numeric(group["prediction"], errors="coerce").to_numpy(dtype=float)
    error = prediction - y
    mse = float(np.mean(np.square(error)))
    return {
        "n": int(len(group)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "underprediction_rate": float(np.mean(prediction < y)),
        "mean_y": float(np.mean(y)),
        "mean_prediction": float(np.mean(prediction)),
        "mean_target_volume": float(group["target_volume"].mean()),
    }


def bucket_metrics_for_horizon(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    bucketed = add_target_volume_buckets(predictions)
    totals = bucketed.groupby(["horizon", "model_key"], observed=True).size().rename("total_n")
    for keys, group in bucketed.groupby(
        [
            "horizon",
            "model_key",
            "model",
            "target_volume_bucket",
            "target_volume_bucket_label",
            "target_volume_bucket_order",
            "target_volume_q_low",
            "target_volume_q_high",
            "target_volume_y_low",
            "target_volume_y_high",
        ],
        observed=True,
    ):
        (
            horizon,
            model_key,
            model,
            bucket,
            bucket_label,
            bucket_order,
            q_low,
            q_high,
            y_low,
            y_high,
        ) = keys
        row = {
            "horizon": int(horizon),
            "model_key": model_key,
            "model": model,
            "bucket": bucket,
            "bucket_label": bucket_label,
            "bucket_order": int(bucket_order),
            "q_low": float(q_low),
            "q_high": float(q_high),
            "target_volume_low": float(y_low),
            "target_volume_high": float(y_high),
        }
        row.update(error_metrics(group))
        row["sample_share"] = row["n"] / int(totals.loc[(horizon, model_key)])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["horizon", "bucket_order", "model_key"]).reset_index(drop=True)


def average_bucket_metrics(detail: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "sample_share",
        "rmse",
        "mae",
        "bias",
        "underprediction_rate",
        "mean_y",
        "mean_prediction",
        "mean_target_volume",
    ]
    out = (
        detail.groupby(["model_key", "model", "bucket", "bucket_label", "bucket_order"], observed=True)[metric_cols]
        .mean()
        .reset_index()
    )
    counts = detail.groupby(["model_key", "bucket"], observed=True)["horizon"].nunique().rename("n_horizons")
    out = out.merge(counts, on=["model_key", "bucket"], how="left")
    out["model_order"] = out["model_key"].map({model: idx for idx, model in enumerate(MODEL_ORDER)})
    return out.sort_values(["bucket_order", "model_order"]).drop(columns=["model_order"]).reset_index(drop=True)


def write_summary(
    *,
    preprocessing: pd.DataFrame,
    to_be: pd.DataFrame,
    bucket_avg: pd.DataFrame,
    output_dir: Path,
    artifacts: list[Path],
) -> Path:
    lines = [
        "# Exp01 Occupancy Baseline Diagnostics",
        "",
        "Target: occupancy_mean_rate. Bias is mean(prediction - actual).",
        "",
        "## AS-IS to TO-BE Preprocessing Effect",
        "",
        preprocessing[
            [
                "horizon",
                "model",
                "as_is_rmse",
                "to_be_rmse",
                "rmse_delta_pct",
                "as_is_mae",
                "to_be_mae",
                "mae_delta_pct",
            ]
        ].to_csv(index=False, float_format="%.6f"),
        "## TO-BE Model Performance",
        "",
        to_be[["horizon", "model", "rmse_mean", "mae_mean", "n_features"]].to_csv(
            index=False,
            float_format="%.6f",
        ),
        "## Average Target-Volume Bucket Performance",
        "",
        bucket_avg[
            [
                "model",
                "bucket_label",
                "sample_share",
                "mean_target_volume",
                "rmse",
                "mae",
                "bias",
                "underprediction_rate",
                "n_horizons",
            ]
        ].to_csv(index=False, float_format="%.6f"),
        "## Artifacts",
        "",
        *[f"- `{path}`" for path in artifacts],
        "",
    ]
    path = output_dir / "occupancy_baseline_analysis_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    status = load_status(Path(args.status_csv))
    preprocessing = build_preprocessing_effect(status)
    to_be = build_to_be_performance(status)

    preprocessing_path = output_dir / "occupancy_preprocessing_effect.csv"
    to_be_path = output_dir / "occupancy_to_be_model_performance.csv"
    preprocessing.to_csv(preprocessing_path, index=False)
    to_be.to_csv(to_be_path, index=False)

    occupancy_root = Path(args.occupancy_root)
    target_volume = load_target_volume(Path(args.target_volume_path))
    prediction_dir = output_dir / "validation_predictions"
    bucket_frames: list[pd.DataFrame] = []

    for horizon in args.horizons:
        model_keys = completed_to_be_models(status, horizon)
        if not model_keys:
            continue

        reports: dict[str, dict[str, Any]] = {}
        cfgs: dict[str, dict[str, Any]] = {}
        union_features: list[str] = []
        for model_key in model_keys:
            model_dir = exp_dir(occupancy_root, horizon, model_key)
            report = load_report(model_dir)
            cfg = load_yaml(model_dir / "experiment.yaml")
            reports[model_key] = report
            cfgs[model_key] = cfg
            union_features.extend(list(report["used_feature_columns"]))

        base_cfg = cfgs[model_keys[0]]
        base_cfg = dict(base_cfg)
        base_cfg["horizon"] = horizon
        union_features = ordered_unique(union_features)
        print(f"Loading evaluation dataframe for h{horizon}: {len(union_features)} features")
        eval_df = build_eval_dataframe(base_cfg, union_features)

        horizon_predictions = []
        for model_key in model_keys:
            model_dir = exp_dir(occupancy_root, horizon, model_key)
            prediction_path = prediction_dir / f"to_be_{model_key}_horizon{horizon}_validation_predictions.parquet"
            pred = predict_model_horizon(
                model_dir=model_dir,
                model_key=model_key,
                cfg=cfgs[model_key],
                report=reports[model_key],
                eval_df=eval_df,
                target_volume=target_volume,
                prediction_path=prediction_path,
                force_refresh=bool(args.force_refresh_predictions),
            )
            horizon_predictions.append(pred)

        horizon_all = pd.concat(horizon_predictions, ignore_index=True)
        bucket_frames.append(bucket_metrics_for_horizon(horizon_all))

    bucket_detail = pd.concat(bucket_frames, ignore_index=True)
    bucket_avg = average_bucket_metrics(bucket_detail)
    bucket_detail_path = output_dir / "occupancy_target_volume_bucket_metrics_by_horizon.csv"
    bucket_avg_path = output_dir / "occupancy_target_volume_bucket_metrics_avg.csv"
    bucket_detail.to_csv(bucket_detail_path, index=False)
    bucket_avg.to_csv(bucket_avg_path, index=False)

    artifacts = [preprocessing_path, to_be_path, bucket_avg_path, bucket_detail_path, prediction_dir]
    summary_path = write_summary(
        preprocessing=preprocessing,
        to_be=to_be,
        bucket_avg=bucket_avg,
        output_dir=output_dir,
        artifacts=artifacts,
    )

    print("Saved artifacts:")
    for path in [*artifacts, summary_path]:
        print(path)


if __name__ == "__main__":
    main()
