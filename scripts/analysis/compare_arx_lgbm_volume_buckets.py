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
from forecasting.fixed_index import (
    finite_prediction_mask,
    fixed_eval_masks,
    fixed_index_drop_feature_na,
    load_fixed_eval_dataframe,
)
from forecasting.metrics import volume_tail_diagnostics
from forecasting.predictions import apply_prediction_bounds

HORIZONS = [1, 3, 6, 12, 24]
QUANTILES = [0.5, 0.75, 0.9, 0.95, 0.99]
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare TO-BE ARX and LGBM volume errors by target-volume bucket."
    )
    parser.add_argument("--volume-root", default="outputs/experiments/volume")
    parser.add_argument("--preprocessor", default="to_be", choices=["as_is", "to_be"])
    parser.add_argument("--version", default="v1")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument(
        "--output-dir",
        default="outputs/experiments/diagnostics/volume_arx_lgbm_bucket_comparison",
    )
    parser.add_argument(
        "--prediction-cache-dir",
        default="",
        help="Directory for cached validation prediction parquet files. Defaults to <output-dir>/validation_predictions.",
    )
    parser.add_argument(
        "--force-refresh-predictions",
        action="store_true",
        help="Recompute cached prediction parquet files even when they already exist.",
    )
    parser.add_argument(
        "--lgbm-bucket-metrics",
        default=(
            "outputs/experiments/diagnostics/volume_lgbm_quantile_diagnosis/"
            "lgbm_volume_quantile_bucket_metrics.csv"
        ),
        help="Existing LGBM bucket metrics to reuse instead of regenerating LGBM predictions.",
    )
    return parser.parse_args()


def experiment_dir(
    volume_root: Path,
    *,
    horizon: int,
    preprocessor: str,
    model_key: str,
    version: str,
) -> Path:
    return volume_root / f"horizon{horizon}" / f"{preprocessor}_{model_key}_{version}"


def load_fold_model(exp_dir: Path, *, model_file_key: str, fold: int) -> Any:
    path = exp_dir / "models_tuned" / f"{model_file_key}_fold{fold}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Missing fold model: {path}")
    with path.open("rb") as f:
        payload = pickle.load(f)
    return payload["model"]


def load_report(exp_dir: Path) -> dict[str, Any]:
    path = exp_dir / "report_tuned.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing tuned report: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def valid_month_from_report(exp_dir: Path) -> dict[int, str]:
    report = load_report(exp_dir)
    return {int(row["fold"]): str(row["valid_month"]) for row in report.get("best_fold_reports", [])}


def filter_valid_month(eval_df: pd.DataFrame, *, time_col: str, y_time_col: str, valid_month: str) -> pd.DataFrame:
    period = pd.Period(valid_month, freq="M")
    x_month = eval_df[time_col].dt.to_period("M")
    y_month = eval_df[y_time_col].dt.to_period("M")
    return eval_df.loc[(x_month == period) & (y_month == period)].copy()


def collect_experiment_predictions(
    exp_dir: Path,
    *,
    horizon: int,
    model_file_key: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cfg_path = exp_dir / "experiment.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing experiment config: {cfg_path}")
    cfg = load_yaml(cfg_path)
    report = load_report(exp_dir)
    feature_cols = list(report["used_feature_columns"])
    eval_df = load_fixed_eval_dataframe(cfg, feature_cols=feature_cols)
    drop_feature_na = fixed_index_drop_feature_na(cfg)
    fold_months = valid_month_from_report(exp_dir)
    frames: list[pd.DataFrame] = []
    id_cols = [cfg["zone_col"], cfg["time_col"], "y_time"]

    for fold, valid_month in sorted(fold_months.items()):
        fold_df = filter_valid_month(
            eval_df,
            time_col=cfg["time_col"],
            y_time_col="y_time",
            valid_month=valid_month,
        )
        if fold_df.empty:
            continue
        _, _, eval_ok = fixed_eval_masks(
            fold_df,
            feature_cols=feature_cols,
            drop_feature_na=drop_feature_na,
        )
        fold_df = fold_df.loc[eval_ok].copy()
        if fold_df.empty:
            continue

        model = load_fold_model(exp_dir, model_file_key=model_file_key, fold=fold)
        pred = apply_prediction_bounds(model.predict(fold_df, feature_cols), cfg)
        pred_ok = finite_prediction_mask(fold_df["y"], np.asarray(pred))
        if not pred_ok.any():
            continue

        pred_df = fold_df.loc[pred_ok, id_cols + ["y"]].copy()
        pred_df["prediction"] = np.asarray(pred)[pred_ok]
        pred_df["residual"] = pred_df["y"] - pred_df["prediction"]
        pred_df["horizon"] = horizon
        pred_df["fold"] = fold
        pred_df["valid_month"] = valid_month
        frames.append(pred_df)

    if not frames:
        raise ValueError(f"No predictions collected for {exp_dir}")
    return pd.concat(frames, ignore_index=True), cfg


def bucket_masks(y: pd.Series) -> list[tuple[str, str, float, float, np.ndarray]]:
    y_arr = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    thresholds = {q: float(np.quantile(y_arr, q)) for q in QUANTILES}
    edges = [0.0, *QUANTILES, 1.0]
    values = [float(np.min(y_arr)), *[thresholds[q] for q in QUANTILES], float(np.max(y_arr))]
    out: list[tuple[str, str, float, float, np.ndarray]] = []

    for idx, bucket in enumerate(BUCKET_ORDER):
        q_low = edges[idx]
        q_high = edges[idx + 1]
        y_low = values[idx]
        y_high = values[idx + 1]
        if idx == 0:
            mask = y_arr <= y_high
        elif idx == len(BUCKET_ORDER) - 1:
            mask = y_arr > y_low
        else:
            mask = (y_arr > y_low) & (y_arr <= y_high)
        out.append((bucket, BUCKET_LABELS[bucket], q_low, q_high, mask))
    return out


def error_metrics(y_true: pd.Series, prediction: pd.Series) -> dict[str, float]:
    y_arr = pd.to_numeric(y_true, errors="coerce").to_numpy(dtype=float)
    pred_arr = pd.to_numeric(prediction, errors="coerce").to_numpy(dtype=float)
    error = pred_arr - y_arr
    mse = float(np.mean(np.square(error)))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
    }


def arx_metrics_for_horizon(
    *,
    volume_root: Path,
    preprocessor: str,
    version: str,
    horizon: int,
    cache_dir: Path,
    force_refresh: bool,
) -> pd.DataFrame:
    arx_dir = experiment_dir(
        volume_root,
        horizon=horizon,
        preprocessor=preprocessor,
        model_key="arx",
        version=version,
    )
    cache_path = cache_dir / f"{preprocessor}_arx_horizon{horizon}_validation_predictions.parquet"
    if cache_path.exists() and not force_refresh:
        print(f"Loading cached ARX predictions: {cache_path}")
        arx_pred = pd.read_parquet(cache_path)
    else:
        print(f"Collecting ARX predictions: {arx_dir}")
        arx_pred, _ = collect_experiment_predictions(arx_dir, horizon=horizon, model_file_key="ridge")
        arx_pred["preprocessor"] = preprocessor
        arx_pred["model"] = "arx"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        arx_pred.to_parquet(cache_path, index=False)
        print(f"Saved cached ARX predictions: {cache_path}")
    rows = volume_tail_diagnostics(
        arx_pred["y"].to_numpy(dtype=float),
        arx_pred["prediction"].to_numpy(dtype=float),
        quantiles=QUANTILES,
        include_all=False,
        include_quantile_buckets=True,
        include_upper_tails=False,
    )
    out = pd.DataFrame(rows)
    out["horizon"] = horizon
    out["preprocessor"] = preprocessor
    out["bucket_label"] = out["bucket"].map(BUCKET_LABELS).fillna(out["bucket"])
    return out


def load_lgbm_bucket_metrics(path: Path, *, horizons: list[int]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing LGBM bucket metrics: {path}")
    data = pd.read_csv(path)
    data = data[(data["horizon"].isin(horizons)) & (data["bucket"].isin(BUCKET_ORDER))].copy()
    data["bucket_label"] = data["bucket"].map(BUCKET_LABELS).fillna(data.get("bucket_label", data["bucket"]))
    return data


def combine_model_metrics(arx: pd.DataFrame, lgbm: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["n", "rmse", "mae", "bias", "mean_y"]
    arx_use = arx[["horizon", "bucket", "bucket_label", *metric_cols]].rename(
        columns={col: f"arx_{col}" for col in metric_cols}
    )
    lgbm_use = lgbm[["horizon", "bucket", "bucket_label", *metric_cols]].rename(
        columns={col: f"lgbm_{col}" for col in metric_cols}
    )
    out = arx_use.merge(lgbm_use, on=["horizon", "bucket", "bucket_label"], how="inner", validate="one_to_one")
    out["n"] = out["lgbm_n"]
    out["sample_share"] = out["n"] / out.groupby("horizon")["n"].transform("sum")
    out["mean_y"] = out["lgbm_mean_y"]
    out["bucket_order"] = out["bucket"].map({bucket: idx for idx, bucket in enumerate(BUCKET_ORDER)})
    return out.sort_values(["horizon", "bucket_order"]).reset_index(drop=True)


def build_average_summary(detail: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "sample_share",
        "mean_y",
        "arx_rmse",
        "lgbm_rmse",
        "arx_mae",
        "lgbm_mae",
        "arx_bias",
        "lgbm_bias",
    ]
    out = detail.groupby(["bucket", "bucket_label"], observed=True)[metric_cols].mean().reset_index()
    out["bucket_order"] = out["bucket"].map({bucket: idx for idx, bucket in enumerate(BUCKET_ORDER)})
    return out.sort_values("bucket_order").reset_index(drop=True)


def write_summary(avg: pd.DataFrame, detail: pd.DataFrame, output_dir: Path, artifacts: list[Path]) -> Path:
    display_cols = [
        "bucket_label",
        "sample_share",
        "arx_rmse",
        "lgbm_rmse",
        "arx_mae",
        "lgbm_mae",
        "arx_bias",
        "lgbm_bias",
    ]
    lines = [
        "# ARX vs LGBM Volume Bucket Comparison",
        "",
        "Target: TO-BE volume validation predictions from fixed monthly CV folds.",
        "",
        "`bias = mean(prediction - actual)`. Negative bias indicates underprediction.",
        "",
        "## Average Across Horizons",
        "",
        avg[display_cols].to_csv(index=False, float_format="%.4f"),
        "## Horizon-Level Detail",
        "",
        detail[
            [
                "horizon",
                "bucket_label",
                "sample_share",
                "arx_rmse",
                "lgbm_rmse",
                "arx_mae",
                "lgbm_mae",
                "arx_bias",
                "lgbm_bias",
            ]
        ].to_csv(index=False, float_format="%.4f"),
        "## Artifacts",
        "",
        *[f"- `{path}`" for path in artifacts],
        "",
    ]
    path = output_dir / "arx_lgbm_volume_bucket_comparison_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.prediction_cache_dir) if args.prediction_cache_dir else output_dir / "validation_predictions"
    volume_root = Path(args.volume_root)

    detail_frames = [
        arx_metrics_for_horizon(
            volume_root=volume_root,
            preprocessor=args.preprocessor,
            version=args.version,
            horizon=horizon,
            cache_dir=cache_dir,
            force_refresh=bool(args.force_refresh_predictions),
        )
        for horizon in args.horizons
    ]
    arx = pd.concat(detail_frames, ignore_index=True)
    lgbm = load_lgbm_bucket_metrics(Path(args.lgbm_bucket_metrics), horizons=args.horizons)
    detail = combine_model_metrics(arx, lgbm)
    avg = build_average_summary(detail)

    detail_path = output_dir / "arx_lgbm_volume_bucket_comparison_by_horizon.csv"
    avg_path = output_dir / "arx_lgbm_volume_bucket_comparison_avg.csv"
    detail.to_csv(detail_path, index=False)
    avg.to_csv(avg_path, index=False)
    summary_path = write_summary(avg, detail, output_dir, [avg_path, detail_path])

    print("Saved artifacts:")
    for path in [avg_path, detail_path, summary_path]:
        print(path)


if __name__ == "__main__":
    main()
