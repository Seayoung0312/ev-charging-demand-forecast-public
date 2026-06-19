from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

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
from forecasting.metrics import DEFAULT_TAIL_QUANTILES, volume_tail_diagnostics
from forecasting.predictions import apply_prediction_bounds

HORIZONS = [1, 3, 6, 12, 24]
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
    parser = argparse.ArgumentParser(description="Diagnose TO-BE LGBM volume errors by target quantile.")
    parser.add_argument("--volume-root", default="outputs/experiments/volume")
    parser.add_argument("--preprocessor", default="to_be", choices=["as_is", "to_be"])
    parser.add_argument("--model-key", default="lgbm")
    parser.add_argument(
        "--model-file-key",
        default=None,
        help="Model key used in models_tuned filenames. Defaults to --model-key.",
    )
    parser.add_argument("--version", default="v1")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument(
        "--quantiles",
        default=",".join(str(q) for q in DEFAULT_TAIL_QUANTILES),
        help="Comma-separated target quantiles used for bucket and upper-tail diagnostics.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/experiments/diagnostics/volume_lgbm_quantile_diagnosis",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Also save fold validation predictions. This can create a large parquet file.",
    )
    return parser.parse_args()


def parse_quantiles(raw: str) -> list[float]:
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    return values or list(DEFAULT_TAIL_QUANTILES)


def experiment_dir(volume_root: Path, *, horizon: int, preprocessor: str, model_key: str, version: str) -> Path:
    return volume_root / f"horizon{horizon}" / f"{preprocessor}_{model_key}_{version}"


def load_fold_model(exp_dir: Path, *, model_key: str, fold: int) -> Any:
    path = exp_dir / "models_tuned" / f"{model_key}_fold{fold}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Missing fold model: {path}")
    with path.open("rb") as f:
        payload = pickle.load(f)
    return payload["model"]


def valid_month_from_report(exp_dir: Path) -> dict[int, str]:
    path = exp_dir / "report_tuned.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing tuned report: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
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
    model_key: str,
    model_file_key: str,
) -> pd.DataFrame:
    cfg_path = exp_dir / "experiment.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing experiment config: {cfg_path}")
    cfg = load_yaml(cfg_path)
    feature_cols = list(json.loads((exp_dir / "report_tuned.json").read_text(encoding="utf-8"))["used_feature_columns"])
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
        model = load_fold_model(exp_dir, model_key=model_file_key, fold=fold)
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
    return pd.concat(frames, ignore_index=True)


def build_quantile_metrics(predictions: pd.DataFrame, *, quantiles: list[float]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for horizon, group in predictions.groupby("horizon"):
        metric_rows = volume_tail_diagnostics(
            group["y"].to_numpy(dtype=float),
            group["prediction"].to_numpy(dtype=float),
            quantiles=quantiles,
        )
        for row in metric_rows:
            mean_y = float(row["mean_y"])
            mean_prediction = float(row["mean_prediction"])
            rows.append(
                {
                    "horizon": int(horizon),
                    **row,
                    "prediction_to_actual_ratio": mean_prediction / mean_y if mean_y else float("nan"),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["bucket_label"] = out["bucket"].map(BUCKET_LABELS).fillna(out["bucket"])
    bucket_order = {bucket: idx for idx, bucket in enumerate(["all", *BUCKET_ORDER, "ge_q500", "ge_q750", "ge_q900", "ge_q950", "ge_q990"])}
    out["bucket_order"] = out["bucket"].map(bucket_order).fillna(999).astype(int)
    return out.sort_values(["horizon", "bucket_type", "bucket_order"]).reset_index(drop=True)


def save_bucket_error_plot(metrics: pd.DataFrame, output_dir: Path) -> Path:
    data = metrics[metrics["bucket_type"] == "quantile_bucket"].copy()
    data = data[data["bucket"].isin(BUCKET_ORDER)]
    data["bucket_label"] = pd.Categorical(data["bucket_label"], [BUCKET_LABELS[b] for b in BUCKET_ORDER], ordered=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), constrained_layout=True)
    for ax, metric, title in [
        (axes[0], "mae", "MAE by target-volume quantile"),
        (axes[1], "rmse", "RMSE by target-volume quantile"),
    ]:
        sns.lineplot(data=data, x="bucket_label", y=metric, hue="horizon", marker="o", palette="viridis", ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Target volume quantile bucket")
        ax.set_ylabel(metric.upper())
        ax.tick_params(axis="x", rotation=35)
        ax.legend(title="Horizon")
    path = output_dir / "lgbm_volume_error_by_quantile_bucket.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_bias_plot(metrics: pd.DataFrame, output_dir: Path) -> Path:
    data = metrics[metrics["bucket_type"] == "quantile_bucket"].copy()
    data = data[data["bucket"].isin(BUCKET_ORDER)]
    data["bucket_label"] = pd.Categorical(data["bucket_label"], [BUCKET_LABELS[b] for b in BUCKET_ORDER], ordered=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), constrained_layout=True)
    sns.lineplot(data=data, x="bucket_label", y="bias", hue="horizon", marker="o", palette="viridis", ax=axes[0])
    axes[0].axhline(0, color="black", linewidth=0.9)
    axes[0].set_title("Bias by target-volume quantile")
    axes[0].set_xlabel("Target volume quantile bucket")
    axes[0].set_ylabel("mean(prediction - actual)")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].legend(title="Horizon")

    sns.lineplot(
        data=data,
        x="bucket_label",
        y="underprediction_rate",
        hue="horizon",
        marker="o",
        palette="viridis",
        ax=axes[1],
    )
    axes[1].axhline(0.5, color="black", linewidth=0.9, linestyle="--")
    axes[1].set_title("Underprediction rate by target-volume quantile")
    axes[1].set_xlabel("Target volume quantile bucket")
    axes[1].set_ylabel("P(prediction < actual)")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend(title="Horizon")

    path = output_dir / "lgbm_volume_bias_underprediction_by_quantile.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_upper_tail_plot(metrics: pd.DataFrame, output_dir: Path) -> Path:
    data = metrics[metrics["bucket_type"] == "upper_tail"].copy()
    data = data[data["bucket"].isin(["ge_q900", "ge_q950", "ge_q990"])]
    labels = {"ge_q900": "Top 10%", "ge_q950": "Top 5%", "ge_q990": "Top 1%"}
    data["tail"] = pd.Categorical(data["bucket"].map(labels), ["Top 10%", "Top 5%", "Top 1%"], ordered=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), constrained_layout=True)
    for ax, metric, title in [
        (axes[0], "rmse", "Upper-tail RMSE"),
        (axes[1], "bias", "Upper-tail bias"),
        (axes[2], "underprediction_rate", "Upper-tail underprediction"),
    ]:
        sns.barplot(data=data, x="horizon", y=metric, hue="tail", ax=ax)
        if metric == "bias":
            ax.axhline(0, color="black", linewidth=0.9)
        if metric == "underprediction_rate":
            ax.axhline(0.5, color="black", linewidth=0.9, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Horizon")
        ax.set_ylabel(metric)
        ax.legend(title="")
    path = output_dir / "lgbm_volume_upper_tail_diagnosis.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_prediction_ratio_plot(metrics: pd.DataFrame, output_dir: Path) -> Path:
    data = metrics[metrics["bucket_type"] == "quantile_bucket"].copy()
    data = data[data["bucket"].isin(BUCKET_ORDER)]
    data["bucket_label"] = pd.Categorical(data["bucket_label"], [BUCKET_LABELS[b] for b in BUCKET_ORDER], ordered=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    sns.lineplot(
        data=data,
        x="bucket_label",
        y="prediction_to_actual_ratio",
        hue="horizon",
        marker="o",
        palette="viridis",
        ax=ax,
    )
    ax.axhline(1.0, color="black", linewidth=0.9, linestyle="--")
    ax.set_title("Mean prediction / mean actual by target-volume quantile")
    ax.set_xlabel("Target volume quantile bucket")
    ax.set_ylabel("Prediction-to-actual ratio")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(title="Horizon")
    path = output_dir / "lgbm_volume_prediction_ratio_by_quantile.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def write_summary(metrics: pd.DataFrame, output_dir: Path, artifact_paths: list[Path]) -> Path:
    upper = metrics[(metrics["bucket_type"] == "upper_tail") & (metrics["bucket"] == "ge_q990")].copy()
    upper = upper[["horizon", "n", "rmse", "mae", "bias", "underprediction_rate", "mean_y", "mean_prediction", "prediction_to_actual_ratio"]]
    upper = upper.sort_values("horizon")

    all_rows = metrics[metrics["bucket"] == "all"][
        ["horizon", "n", "rmse", "mae", "bias", "underprediction_rate", "mean_y", "mean_prediction"]
    ].sort_values("horizon")
    lines = [
        "# LGBM Volume Quantile Diagnosis",
        "",
        "Target: TO-BE LGBM validation predictions from fixed monthly CV folds.",
        "",
        "## Overall Metrics",
        "",
        all_rows.to_csv(index=False, float_format="%.4f"),
        "## Top 1% Target-Volume Tail",
        "",
        upper.to_csv(index=False, float_format="%.4f"),
        "## Interpretation",
        "",
        "- Quantile buckets test whether LGBM errors concentrate in high-volume station-hours.",
        "- Negative bias means systematic underprediction: `bias = mean(prediction - actual)`.",
        "- A low prediction-to-actual ratio in the top quantile indicates regression-to-the-mean behavior in peak demand cases.",
        "",
        "## Artifacts",
        "",
        *[f"- `{path.resolve().relative_to(PROJECT_ROOT)}`" for path in artifact_paths],
        "",
    ]
    path = output_dir / "lgbm_volume_quantile_diagnosis_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_file_key = args.model_file_key or args.model_key

    all_predictions: list[pd.DataFrame] = []
    for horizon in args.horizons:
        exp_dir = experiment_dir(
            Path(args.volume_root),
            horizon=horizon,
            preprocessor=args.preprocessor,
            model_key=args.model_key,
            version=args.version,
        )
        print(f"Collecting predictions: {exp_dir}")
        all_predictions.append(
            collect_experiment_predictions(
                exp_dir,
                horizon=horizon,
                model_key=args.model_key,
                model_file_key=model_file_key,
            )
        )

    predictions = pd.concat(all_predictions, ignore_index=True)
    prediction_path = output_dir / "lgbm_volume_validation_predictions.parquet"
    if args.save_predictions:
        predictions.to_parquet(prediction_path, index=False)

    metrics = build_quantile_metrics(predictions, quantiles=parse_quantiles(args.quantiles))
    metrics_path = output_dir / "lgbm_volume_quantile_metrics.csv"
    bucket_path = output_dir / "lgbm_volume_quantile_bucket_metrics.csv"
    upper_tail_path = output_dir / "lgbm_volume_upper_tail_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    metrics[metrics["bucket_type"] == "quantile_bucket"].to_csv(bucket_path, index=False)
    metrics[metrics["bucket_type"] == "upper_tail"].to_csv(upper_tail_path, index=False)

    artifact_paths = [
        metrics_path,
        bucket_path,
        upper_tail_path,
        save_bucket_error_plot(metrics, output_dir),
        save_bias_plot(metrics, output_dir),
        save_upper_tail_plot(metrics, output_dir),
        save_prediction_ratio_plot(metrics, output_dir),
    ]
    if args.save_predictions:
        artifact_paths.insert(0, prediction_path)
    summary_path = write_summary(metrics, output_dir, artifact_paths)
    artifact_paths.append(summary_path)

    print("Saved artifacts:")
    for path in artifact_paths:
        print(path)


if __name__ == "__main__":
    main()
