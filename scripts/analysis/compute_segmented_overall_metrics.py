from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import slugify


DEFAULT_HORIZONS = [1, 3, 6, 12, 24]
DEFAULT_SEGMENTS = ["D_high_V_high", "D_high_V_low", "D_low_V_high", "D_low_V_low"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute weighted overall metrics from all segmented LGBM reports.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--segments", nargs="+", default=DEFAULT_SEGMENTS)
    parser.add_argument("--horizons", type=int, nargs="+", default=DEFAULT_HORIZONS)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--comparison-csv", default="")
    return parser.parse_args()


def experiment_dir(output_root: Path, *, horizon: int, segment: str, version: str) -> Path:
    segment_slug = slugify(segment)
    return output_root / f"horizon{int(horizon)}" / f"to_be_lgbm_segment_{segment_slug}_{version}"


def load_report(exp_dir: Path) -> dict[str, Any]:
    report_path = exp_dir / "report_tuned.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing report: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def aggregate_fold_reports(fold_reports: list[dict[str, Any]]) -> dict[str, float | int]:
    n_total = 0
    squared_error_sum = 0.0
    absolute_error_sum = 0.0
    bias_sum = 0.0
    for fold in fold_reports:
        n = int(fold.get("n_valid_pred", 0) or 0)
        metrics = fold.get("metrics", {}) or {}
        if n <= 0:
            continue
        n_total += n
        squared_error_sum += float(metrics["mse"]) * n
        absolute_error_sum += float(metrics["mae"]) * n
        bias_sum += float(metrics["bias"]) * n
    if n_total <= 0:
        return {
            "n_valid_pred": 0,
            "squared_error_sum": math.nan,
            "absolute_error_sum": math.nan,
            "bias_sum": math.nan,
            "rmse": math.nan,
            "mae": math.nan,
            "bias": math.nan,
        }
    return {
        "n_valid_pred": n_total,
        "squared_error_sum": squared_error_sum,
        "absolute_error_sum": absolute_error_sum,
        "bias_sum": bias_sum,
        "rmse": math.sqrt(squared_error_sum / n_total),
        "mae": absolute_error_sum / n_total,
        "bias": bias_sum / n_total,
    }


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No rows._"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in df[columns].iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                value = f"{value:.4f}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    output_root = PROJECT_ROOT / args.output_root
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    segment_rows: list[dict[str, Any]] = []
    for horizon in args.horizons:
        for segment in args.segments:
            exp_dir = experiment_dir(output_root, horizon=int(horizon), segment=segment, version=args.version)
            report = load_report(exp_dir)
            fold_reports = list(report.get("fold_reports") or report.get("best_fold_reports") or [])
            metrics = aggregate_fold_reports(fold_reports)
            segment_rows.append(
                {
                    "horizon": int(horizon),
                    "segment": segment,
                    "segment_slug": slugify(segment),
                    "version": args.version,
                    "experiment_dir": str(exp_dir.relative_to(PROJECT_ROOT)),
                    **metrics,
                }
            )

    segment_df = pd.DataFrame(segment_rows)
    overall_rows: list[dict[str, Any]] = []
    for horizon, group in segment_df.groupby("horizon", sort=True):
        n_total = int(group["n_valid_pred"].sum())
        se_sum = float(group["squared_error_sum"].sum())
        ae_sum = float(group["absolute_error_sum"].sum())
        bias_sum = float(group["bias_sum"].sum())
        overall_rows.append(
            {
                "horizon": int(horizon),
                "n_valid_pred": n_total,
                "segmented_rmse": math.sqrt(se_sum / n_total),
                "segmented_mae": ae_sum / n_total,
                "segmented_bias": bias_sum / n_total,
            }
        )
    overall_df = pd.DataFrame(overall_rows)

    segment_df.to_csv(out_dir / "segment_metrics_by_horizon.csv", index=False)
    overall_df.to_csv(out_dir / "overall_metrics_by_horizon.csv", index=False)

    comparison_df = overall_df.copy()
    if args.comparison_csv:
        prior = pd.read_csv(PROJECT_ROOT / args.comparison_csv)
        prior_cols = ["horizon", "segmented_rmse", "segmented_mae", "segmented_bias"]
        prior = prior[prior_cols].rename(
            columns={
                "segmented_rmse": "baseline_segmented_rmse",
                "segmented_mae": "baseline_segmented_mae",
                "segmented_bias": "baseline_segmented_bias",
            }
        )
        comparison_df = comparison_df.merge(prior, on="horizon", how="left")
        comparison_df["delta_rmse_vs_baseline"] = (
            comparison_df["segmented_rmse"] - comparison_df["baseline_segmented_rmse"]
        )
        comparison_df["delta_mae_vs_baseline"] = comparison_df["segmented_mae"] - comparison_df["baseline_segmented_mae"]
        comparison_df["pct_rmse_vs_baseline"] = (
            comparison_df["delta_rmse_vs_baseline"] / comparison_df["baseline_segmented_rmse"] * 100.0
        )
        comparison_df.to_csv(out_dir / "overall_comparison_vs_baseline.csv", index=False)

    report_lines = [
        "# Segmented Overall Metrics",
        "",
        "Metrics are weighted by the number of valid predictions across all segment models.",
        "",
        "## Overall",
        "",
        markdown_table(
            comparison_df,
            [
                "horizon",
                "n_valid_pred",
                "segmented_rmse",
                "segmented_mae",
                "segmented_bias",
                *(
                    [
                        "baseline_segmented_rmse",
                        "baseline_segmented_mae",
                        "delta_rmse_vs_baseline",
                        "pct_rmse_vs_baseline",
                    ]
                    if "baseline_segmented_rmse" in comparison_df.columns
                    else []
                ),
            ],
        ),
        "",
        "## Segment Metrics",
        "",
        markdown_table(segment_df, ["horizon", "segment", "n_valid_pred", "rmse", "mae", "bias"]),
        "",
    ]
    (out_dir / "SEGMENTED_OVERALL_METRICS_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved segmented metrics under {out_dir.relative_to(PROJECT_ROOT)}")
    print(comparison_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
