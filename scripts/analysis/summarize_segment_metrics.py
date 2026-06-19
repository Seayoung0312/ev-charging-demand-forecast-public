from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.diagnostics.reports import dataframe_to_markdown

SEGMENT_ORDER = [
    "low_demand__low_volatility",
    "low_demand__high_volatility",
    "high_demand__low_volatility",
    "high_demand__high_volatility",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize prediction metrics by station segment and horizon.")
    parser.add_argument(
        "--predictions",
        default="outputs/experiments/02_peak_weighted_lgbm/predictions/lgbm_volume_validation_predictions.parquet",
    )
    parser.add_argument(
        "--membership",
        default="outputs/demand_vol_2x2_kmeans_k3_membership.csv",
    )
    parser.add_argument("--station-col", default="station_id")
    parser.add_argument("--segment-col", default="demand_vol_2x2_segment")
    parser.add_argument(
        "--output-dir",
        default="outputs/experiments/02_peak_weighted_lgbm/diagnostics",
    )
    parser.add_argument("--prefix", default="lgbm_peak_weighted")
    return parser.parse_args()


def regression_summary(group: pd.DataFrame) -> pd.Series:
    residual = group["y"].to_numpy(dtype=float) - group["prediction"].to_numpy(dtype=float)
    return pd.Series(
        {
            "station_count": int(group["station_id"].nunique()),
            "n": int(len(group)),
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "mae": float(np.mean(np.abs(residual))),
        }
    )


def sort_segment_metrics(df: pd.DataFrame) -> pd.DataFrame:
    segment_rank = {segment: idx for idx, segment in enumerate(SEGMENT_ORDER)}
    out = df.copy()
    out["_segment_rank"] = out["segment"].map(segment_rank).fillna(len(segment_rank)).astype(int)
    out = out.sort_values(["horizon", "_segment_rank", "segment"]).drop(columns=["_segment_rank"])
    return out.reset_index(drop=True)


def write_markdown(summary: pd.DataFrame, coverage: pd.DataFrame, path: Path) -> None:
    display = summary.copy()
    display["rmse"] = display["rmse"].map(lambda value: f"{value:,.2f}")
    display["mae"] = display["mae"].map(lambda value: f"{value:,.2f}")
    display["n"] = display["n"].map(lambda value: f"{int(value):,}")
    display["station_count"] = display["station_count"].map(lambda value: f"{int(value):,}")
    display = display.rename(
        columns={
            "horizon": "Horizon",
            "segment": "Segment",
            "station_count": "Stations",
            "n": "Rows",
            "rmse": "RMSE",
            "mae": "MAE",
        }
    )

    coverage_display = coverage.copy()
    for col in ["pred_station_count", "matched_station_count", "unmatched_station_count"]:
        coverage_display[col] = coverage_display[col].map(lambda value: f"{int(value):,}")
    coverage_display["matched_station_share"] = coverage_display["matched_station_share"].map(lambda value: f"{value:.1%}")
    coverage_display = coverage_display.rename(
        columns={
            "horizon": "Horizon",
            "pred_station_count": "Prediction stations",
            "matched_station_count": "Matched stations",
            "unmatched_station_count": "Unmatched stations",
            "matched_station_share": "Matched share",
        }
    )

    lines = [
        "# Experiment 2 Segment Metrics",
        "",
        "Validation predictions are joined to `outputs/demand_vol_2x2_kmeans_k3_membership.csv` by `station_id`.",
        "Rows from stations without segment membership are excluded from the segment metric table.",
        "",
        "## Segment x Horizon Metrics",
        "",
        dataframe_to_markdown(display),
        "",
        "## Station Coverage",
        "",
        dataframe_to_markdown(coverage_display),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_parquet(args.predictions, columns=["station_id", "horizon", "y", "prediction"])
    predictions["station_id"] = predictions["station_id"].astype(str)
    predictions = predictions.dropna(subset=["station_id", "horizon", "y", "prediction"]).copy()

    membership = pd.read_csv(args.membership, usecols=[args.station_col, args.segment_col])
    membership = membership.rename(columns={args.station_col: "station_id", args.segment_col: "segment"})
    membership["station_id"] = membership["station_id"].astype(str)
    membership = membership.dropna(subset=["station_id", "segment"]).drop_duplicates(subset=["station_id"])

    joined = predictions.merge(membership, on="station_id", how="left")
    matched = joined.dropna(subset=["segment"]).copy()

    summary = (
        matched.groupby(["horizon", "segment"], sort=False, observed=True)
        .apply(regression_summary, include_groups=False)
        .reset_index()
    )
    summary["horizon"] = summary["horizon"].astype(int)
    summary["station_count"] = summary["station_count"].astype(int)
    summary["n"] = summary["n"].astype(int)
    summary = sort_segment_metrics(summary)

    coverage_rows = []
    for horizon, group in joined.groupby("horizon", sort=True):
        pred_stations = set(group["station_id"].unique())
        matched_stations = set(group.loc[group["segment"].notna(), "station_id"].unique())
        coverage_rows.append(
            {
                "horizon": int(horizon),
                "pred_station_count": len(pred_stations),
                "matched_station_count": len(matched_stations),
                "unmatched_station_count": len(pred_stations - matched_stations),
                "matched_station_share": len(matched_stations) / len(pred_stations) if pred_stations else float("nan"),
            }
        )
    coverage = pd.DataFrame(coverage_rows)

    metrics_path = output_dir / f"{args.prefix}_segment_metrics_by_horizon.csv"
    coverage_path = output_dir / f"{args.prefix}_segment_station_coverage_by_horizon.csv"
    markdown_path = output_dir / f"{args.prefix}_segment_metrics_by_horizon.md"
    summary.to_csv(metrics_path, index=False)
    coverage.to_csv(coverage_path, index=False)
    write_markdown(summary, coverage, markdown_path)

    print("Saved artifacts:")
    print(metrics_path)
    print(coverage_path)
    print(markdown_path)
    print("\nSegment x horizon metrics:")
    print(summary.to_string(index=False))
    print("\nStation coverage:")
    print(coverage.to_string(index=False))


if __name__ == "__main__":
    main()
