from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import slugify
from scripts.analysis.make_report_figures import (
    metric_dict,
    plot_occupancy_timeseries,
    read_exp3_occupancy_predictions,
    read_prediction,
    rel,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select high-mean O_high_CV_high windows with the lowest Exp03 RMSE."
    )
    parser.add_argument("--segment", default="O_high_CV_high")
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--window-hours", type=int, default=48)
    parser.add_argument("--min-actual-mean", type=float, default=0.6)
    parser.add_argument("--max-actual-mean", type=float, default=None)
    parser.add_argument("--target-actual-mean", type=float, default=None)
    parser.add_argument("--min-actual-spread", type=float, default=0.0)
    parser.add_argument("--min-actual-std", type=float, default=0.0)
    parser.add_argument("--per-segment", type=int, default=2)
    parser.add_argument("--require-exp3-better", action="store_true", default=True)
    parser.add_argument("--output-suffix", default="low_exp3_rmse_high_mean")
    return parser.parse_args()


def windows_overlap(a: pd.Series, b: pd.Series) -> bool:
    if str(a["station_id"]) != str(b["station_id"]):
        return False
    return pd.Timestamp(a["start_time"]) <= pd.Timestamp(b["end_time"]) and pd.Timestamp(a["end_time"]) >= pd.Timestamp(
        b["start_time"]
    )


def compute_windows(
    joined: pd.DataFrame,
    *,
    segment: str,
    horizon: int,
    window_hours: int,
    min_actual_mean: float,
    max_actual_mean: float | None,
    min_actual_spread: float,
    min_actual_std: float,
    require_exp3_better: bool,
) -> pd.DataFrame:
    rows = []
    data = joined.loc[joined["segment"].eq(segment)].copy()
    for station_id, group in data.groupby("station_id", sort=False):
        station_df = group.sort_values("y_time").drop_duplicates(subset=["y_time"], keep="first").copy()
        if len(station_df) < window_hours:
            continue

        actual = pd.to_numeric(station_df["actual_occupancy"], errors="coerce")
        exp1 = pd.to_numeric(station_df["predicted_occupancy_exp1"], errors="coerce")
        exp3 = pd.to_numeric(station_df["predicted_occupancy_exp3"], errors="coerce")
        exp1_err = exp1 - actual
        exp3_err = exp3 - actual
        window = int(window_hours)
        start_time = station_df["y_time"].shift(window - 1)
        span_hours = (station_df["y_time"] - start_time).dt.total_seconds() / 3600.0 + 1.0

        metrics = pd.DataFrame(
            {
                "station_id": str(station_id),
                "start_time": start_time,
                "end_time": station_df["y_time"],
                "n": actual.rolling(window, min_periods=window).count(),
                "actual_mean": actual.rolling(window, min_periods=window).mean(),
                "actual_std": actual.rolling(window, min_periods=window).std(),
                "actual_min": actual.rolling(window, min_periods=window).min(),
                "actual_max": actual.rolling(window, min_periods=window).max(),
                "exp1_rmse": np.sqrt((exp1_err**2).rolling(window, min_periods=window).mean()),
                "exp1_mae": exp1_err.abs().rolling(window, min_periods=window).mean(),
                "exp1_bias": exp1_err.rolling(window, min_periods=window).mean(),
                "exp3_rmse": np.sqrt((exp3_err**2).rolling(window, min_periods=window).mean()),
                "exp3_mae": exp3_err.abs().rolling(window, min_periods=window).mean(),
                "exp3_bias": exp3_err.rolling(window, min_periods=window).mean(),
            }
        )
        metrics["actual_spread"] = metrics["actual_max"] - metrics["actual_min"]
        metrics["rmse_improvement"] = metrics["exp1_rmse"] - metrics["exp3_rmse"]
        metrics["mae_improvement"] = metrics["exp1_mae"] - metrics["exp3_mae"]
        metrics["rmse_improvement_pct"] = metrics["rmse_improvement"] / metrics["exp1_rmse"] * 100.0
        valid = (
            metrics["n"].eq(window)
            & span_hours.le(window_hours)
            & metrics["actual_mean"].ge(min_actual_mean)
            & metrics["actual_spread"].ge(min_actual_spread)
            & metrics["actual_std"].ge(min_actual_std)
            & np.isfinite(metrics["exp3_rmse"])
        )
        if max_actual_mean is not None:
            valid &= metrics["actual_mean"].le(max_actual_mean)
        if require_exp3_better:
            valid &= metrics["rmse_improvement"].gt(0)
        metrics = metrics.loc[valid].copy()
        if not metrics.empty:
            rows.append(metrics)

    if not rows:
        return pd.DataFrame()
    windows = pd.concat(rows, ignore_index=True)
    windows["segment"] = segment
    windows["segment_slug"] = slugify(segment)
    windows["horizon"] = int(horizon)
    windows["window_hours"] = int(window_hours)
    return windows


def select_non_overlapping(windows: pd.DataFrame, *, n: int, target_actual_mean: float | None = None) -> pd.DataFrame:
    selected: list[pd.Series] = []
    candidates = windows.copy()
    if target_actual_mean is not None:
        candidates["actual_mean_distance"] = (candidates["actual_mean"] - float(target_actual_mean)).abs()
        candidates = candidates.sort_values(
            ["actual_mean_distance", "actual_std", "rmse_improvement", "exp3_rmse"],
            ascending=[True, False, False, True],
        )
    else:
        candidates = candidates.sort_values(["exp3_rmse", "actual_mean", "rmse_improvement"], ascending=[True, False, False])
    for _, candidate in candidates.iterrows():
        if any(windows_overlap(candidate, chosen) for chosen in selected):
            continue
        selected.append(candidate)
        if len(selected) >= n:
            break
    if len(selected) < n:
        for _, candidate in candidates.iterrows():
            if any(
                str(candidate["station_id"]) == str(chosen["station_id"])
                and pd.Timestamp(candidate["start_time"]) == pd.Timestamp(chosen["start_time"])
                for chosen in selected
            ):
                continue
            selected.append(candidate)
            if len(selected) >= n:
                break
    return pd.DataFrame(selected).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    horizon = int(args.horizon)
    window_hours = int(args.window_hours)
    diagnostics_dir = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/diagnostics"
    figure_dir = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/figures"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    exp1_path = PROJECT_ROOT / (
        "outputs/experiments/01_baseline_matrix/diagnostics/occupancy_baseline_analysis/"
        f"validation_predictions/to_be_lgbm_horizon{horizon}_validation_predictions.parquet"
    )
    exp3_path = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/predictions/occupancy_segmented_v1_validation_predictions.parquet"
    exp1 = read_prediction(exp1_path, horizon=horizon, prediction_name="predicted_occupancy_exp1", actual_name="actual_occupancy")
    exp3 = read_exp3_occupancy_predictions(exp3_path, horizon=horizon)
    joined = exp1.merge(
        exp3[["station_id", "time", "y_time", "horizon", "predicted_occupancy_exp3", "segment", "segment_slug"]],
        on=["station_id", "time", "y_time", "horizon"],
        how="inner",
        validate="one_to_one",
    )

    windows = compute_windows(
        joined,
        segment=str(args.segment),
        horizon=horizon,
        window_hours=window_hours,
        min_actual_mean=float(args.min_actual_mean),
        max_actual_mean=float(args.max_actual_mean) if args.max_actual_mean is not None else None,
        min_actual_spread=float(args.min_actual_spread),
        min_actual_std=float(args.min_actual_std),
        require_exp3_better=bool(args.require_exp3_better),
    )
    if windows.empty:
        raise ValueError(
            f"No windows found for segment={args.segment}, actual_mean>={args.min_actual_mean}, "
            f"require_exp3_better={args.require_exp3_better}"
        )
    selected = select_non_overlapping(windows, n=int(args.per_segment), target_actual_mean=args.target_actual_mean)
    selected["case_id"] = range(1, len(selected) + 1)

    windows_path = diagnostics_dir / (
        f"report_occupancy_exp03_vs_exp01_{args.output_suffix}_{slugify(str(args.segment))}_windows_h{horizon}_{window_hours}h.csv"
    )
    selected_path = diagnostics_dir / (
        f"report_occupancy_exp03_vs_exp01_{args.output_suffix}_{slugify(str(args.segment))}_selected_h{horizon}_{window_hours}h.csv"
    )
    windows.sort_values(["exp3_rmse", "actual_mean"], ascending=[True, False]).head(200).to_csv(windows_path, index=False)

    prediction_frames = []
    figures = []
    rows = []
    for _, case in selected.iterrows():
        subset = joined[
            joined["segment"].eq(args.segment)
            & joined["station_id"].eq(str(case["station_id"]))
            & joined["y_time"].between(pd.Timestamp(case["start_time"]), pd.Timestamp(case["end_time"]))
        ].sort_values("y_time")
        subset = subset.copy()
        subset["case_id"] = int(case["case_id"])
        prediction_frames.append(subset)
        m1 = metric_dict(subset["actual_occupancy"], subset["predicted_occupancy_exp1"])
        m3 = metric_dict(subset["actual_occupancy"], subset["predicted_occupancy_exp3"])
        figure = plot_occupancy_timeseries(
            subset,
            title=(
                f"O_high_CV_high low Exp03 RMSE, high actual mean | case {int(case['case_id'])}, "
                f"station {case['station_id']}, h={horizon}, window={window_hours}h\n"
                f"{pd.Timestamp(case['start_time']):%Y-%m-%d %H:%M} to {pd.Timestamp(case['end_time']):%Y-%m-%d %H:%M} | "
                f"mean(actual)={case['actual_mean']:.3f} | "
                f"Exp01 RMSE={m1['rmse']:.4f}, MAE={m1['mae']:.4f}, bias={m1['bias']:.4f} | "
                f"Exp03 RMSE={m3['rmse']:.4f}, MAE={m3['mae']:.4f}, bias={m3['bias']:.4f}"
            ),
            output_path=figure_dir
            / (
                f"report_occupancy_exp03_vs_exp01_{args.output_suffix}_{slugify(str(args.segment))}_case{int(case['case_id'])}_"
                f"h{horizon}_{window_hours}h_station_{case['station_id']}_timeseries.png"
            ),
            series=[
                ("actual_occupancy", "actual_occupancy", "#1f2937", "-"),
                ("predicted_occupancy_exp1", "predicted_occupancy_exp1 (Exp01 TO-BE LGBM)", "#0072B2", "--"),
                ("predicted_occupancy_exp3", "predicted_occupancy_exp3 (Exp03 segmented LGBM)", "#D55E00", "-"),
            ],
        )
        row = case.to_dict()
        row.update({"figure": rel(figure)})
        rows.append(row)
        figures.append(figure)

    predictions_path = diagnostics_dir / (
        f"report_occupancy_exp03_vs_exp01_{args.output_suffix}_{slugify(str(args.segment))}_predictions_h{horizon}_{window_hours}h.csv"
    )
    pd.DataFrame(rows).to_csv(selected_path, index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(predictions_path, index=False)

    print("Saved low-RMSE high-mean artifacts:")
    print(rel(windows_path))
    print(rel(selected_path))
    print(rel(predictions_path))
    for figure in figures:
        print(rel(figure))


if __name__ == "__main__":
    main()
