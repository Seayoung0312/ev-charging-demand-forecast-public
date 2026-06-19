from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


KEY_BUCKETS = ["all", "ge_q950", "ge_q990", "q000_q500", "q900_q950", "q950_q990", "q990_q1000"]
METRICS = ["rmse", "mae", "bias", "underprediction_rate", "prediction_to_actual_ratio"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare baseline and Experiment 2 volume tail diagnostics.")
    parser.add_argument(
        "--baseline-metrics",
        default="outputs/experiments/diagnostics/volume_lgbm_quantile_diagnosis/lgbm_volume_quantile_metrics.csv",
    )
    parser.add_argument(
        "--candidate-metrics",
        default=(
            "outputs/experiments/diagnostics/volume_lgbm_peak_weighted_v1_quantile_diagnosis/"
            "lgbm_volume_quantile_metrics.csv"
        ),
    )
    parser.add_argument("--output-dir", default="outputs/experiments/diagnostics/volume_experiment2_comparison")
    return parser.parse_args()


def load_metrics(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")
    df = pd.read_csv(path)
    keep = ["horizon", "bucket", "bucket_type", "bucket_label", "n", *METRICS]
    out = df[[col for col in keep if col in df.columns]].copy()
    out["model_label"] = label
    return out


def compare_metrics(baseline: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame:
    keys = ["horizon", "bucket", "bucket_type"]
    merged = baseline.merge(
        candidate,
        on=keys,
        how="inner",
        suffixes=("_baseline", "_experiment2"),
        validate="one_to_one",
    )
    for metric in METRICS:
        if f"{metric}_baseline" in merged.columns and f"{metric}_experiment2" in merged.columns:
            merged[f"{metric}_delta_experiment2_minus_baseline"] = (
                merged[f"{metric}_experiment2"] - merged[f"{metric}_baseline"]
            )
    return merged.sort_values(["horizon", "bucket_type", "bucket"]).reset_index(drop=True)


def average_comparison(detail: pd.DataFrame) -> pd.DataFrame:
    value_cols = [
        col
        for col in detail.columns
        if col.endswith("_baseline") or col.endswith("_experiment2") or col.endswith("_delta_experiment2_minus_baseline")
    ]
    avg = detail.groupby(["bucket", "bucket_type"], as_index=False)[value_cols].mean(numeric_only=True)
    return avg.sort_values(["bucket_type", "bucket"]).reset_index(drop=True)


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No rows._"
    view = df[[col for col in columns if col in df.columns]].copy()
    lines = ["| " + " | ".join(view.columns) + " |", "| " + " | ".join(["---"] * len(view.columns)) + " |"]
    for _, row in view.iterrows():
        values = []
        for col in view.columns:
            value = row[col]
            if isinstance(value, float):
                value = f"{value:.4f}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_summary(detail: pd.DataFrame, avg: pd.DataFrame, output_dir: Path) -> Path:
    key_avg = avg[avg["bucket"].isin(KEY_BUCKETS)].copy()
    top1 = detail[detail["bucket"].isin(["ge_q990", "q990_q1000"])].copy()
    lines = [
        "# Experiment 2 Volume Tail Comparison",
        "",
        "Baseline: `to_be_lgbm_v1`.",
        "Experiment 2: `to_be_lgbm_peak_weighted_v1`.",
        "",
        "Negative RMSE/MAE deltas mean Experiment 2 improved. Positive bias deltas in the top tail mean underprediction was reduced.",
        "",
        "## Average Key Buckets",
        "",
        markdown_table(
            key_avg,
            [
                "bucket",
                "bucket_type",
                "rmse_baseline",
                "rmse_experiment2",
                "rmse_delta_experiment2_minus_baseline",
                "mae_baseline",
                "mae_experiment2",
                "mae_delta_experiment2_minus_baseline",
                "bias_baseline",
                "bias_experiment2",
                "bias_delta_experiment2_minus_baseline",
            ],
        ),
        "",
        "## Top Tail By Horizon",
        "",
        markdown_table(
            top1,
            [
                "horizon",
                "bucket",
                "rmse_baseline",
                "rmse_experiment2",
                "rmse_delta_experiment2_minus_baseline",
                "mae_baseline",
                "mae_experiment2",
                "mae_delta_experiment2_minus_baseline",
                "bias_baseline",
                "bias_experiment2",
                "bias_delta_experiment2_minus_baseline",
            ],
        ),
        "",
        "## Artifacts",
        "",
        f"- `{(output_dir / 'experiment2_tail_comparison_by_horizon.csv')}`",
        f"- `{(output_dir / 'experiment2_tail_comparison_avg.csv')}`",
        "",
    ]
    path = output_dir / "experiment2_tail_comparison_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline = load_metrics(Path(args.baseline_metrics), "baseline")
    candidate = load_metrics(Path(args.candidate_metrics), "experiment2")
    detail = compare_metrics(baseline, candidate)
    avg = average_comparison(detail)

    detail_path = output_dir / "experiment2_tail_comparison_by_horizon.csv"
    avg_path = output_dir / "experiment2_tail_comparison_avg.csv"
    detail.to_csv(detail_path, index=False)
    avg.to_csv(avg_path, index=False)
    summary_path = write_summary(detail, avg, output_dir)
    print(f"Saved detail: {detail_path}")
    print(f"Saved average: {avg_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
