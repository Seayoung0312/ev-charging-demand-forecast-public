from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
        description="Plot additional occupancy Exp03 vs Exp01 time-series cases per segment."
    )
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--window-hours", type=int, default=48)
    parser.add_argument("--per-segment", type=int, default=2)
    parser.add_argument("--segments", nargs="+", default=None)
    parser.add_argument("--output-suffix", default="additional")
    parser.add_argument(
        "--top-windows",
        default="outputs/experiments/03_segmented_lgbm/diagnostics/"
        "report_occupancy_exp03_vs_exp01_top_windows_h24_48h.csv",
    )
    parser.add_argument(
        "--existing-cases",
        default="outputs/experiments/03_segmented_lgbm/diagnostics/"
        "report_occupancy_exp03_vs_exp01_selected_cases_h24_48h.csv",
    )
    parser.add_argument("--extra-existing-cases", nargs="*", default=[])
    return parser.parse_args()


def windows_overlap(a: pd.Series, b: pd.Series) -> bool:
    if str(a["station_id"]) != str(b["station_id"]):
        return False
    return pd.Timestamp(a["start_time"]) <= pd.Timestamp(b["end_time"]) and pd.Timestamp(a["end_time"]) >= pd.Timestamp(
        b["start_time"]
    )


def same_window(a: pd.Series, b: pd.Series) -> bool:
    return (
        str(a["segment"]) == str(b["segment"])
        and str(a["station_id"]) == str(b["station_id"])
        and pd.Timestamp(a["start_time"]) == pd.Timestamp(b["start_time"])
        and pd.Timestamp(a["end_time"]) == pd.Timestamp(b["end_time"])
    )


def select_additional_cases(top_windows: pd.DataFrame, existing_cases: pd.DataFrame, *, per_segment: int) -> pd.DataFrame:
    top = top_windows.copy()
    for col in ["start_time", "end_time"]:
        top[col] = pd.to_datetime(top[col], errors="coerce")
        existing_cases[col] = pd.to_datetime(existing_cases[col], errors="coerce")
    top = top.sort_values(["segment", "rmse_improvement", "rmse_improvement_pct"], ascending=[True, False, False])

    rows = []
    for segment, candidates in top.groupby("segment", sort=True):
        blocked = [row for _, row in existing_cases.loc[existing_cases["segment"].eq(segment)].iterrows()]
        accepted: list[pd.Series] = []

        for _, candidate in candidates.iterrows():
            if any(same_window(candidate, existing) for existing in blocked):
                continue
            if any(windows_overlap(candidate, window) for window in [*blocked, *accepted]):
                continue
            accepted.append(candidate)
            if len(accepted) >= per_segment:
                break

        if len(accepted) < per_segment:
            for _, candidate in candidates.iterrows():
                if any(same_window(candidate, existing) for existing in [*blocked, *accepted]):
                    continue
                if any(windows_overlap(candidate, window) for window in accepted):
                    continue
                accepted.append(candidate)
                if len(accepted) >= per_segment:
                    break

        rows.extend(accepted[:per_segment])

    if not rows:
        raise ValueError("No additional cases selected.")
    selected = pd.DataFrame(rows).reset_index(drop=True)
    selected["additional_case_id"] = selected.groupby("segment").cumcount() + 1
    selected["segment_slug"] = selected["segment"].map(lambda value: slugify(str(value)))
    return selected


def main() -> None:
    args = parse_args()
    horizon = int(args.horizon)
    window_hours = int(args.window_hours)
    diagnostics_dir = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/diagnostics"
    figure_dir = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/figures"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    top_windows = pd.read_csv(PROJECT_ROOT / args.top_windows)
    existing_cases = pd.read_csv(PROJECT_ROOT / args.existing_cases)
    for extra_path in args.extra_existing_cases:
        extra = pd.read_csv(PROJECT_ROOT / extra_path)
        existing_cases = pd.concat([existing_cases, extra], ignore_index=True, sort=False)
    if args.segments:
        requested = set(args.segments)
        top_windows = top_windows.loc[top_windows["segment"].isin(requested)].copy()
        existing_cases = existing_cases.loc[existing_cases["segment"].isin(requested)].copy()
    selected = select_additional_cases(top_windows, existing_cases, per_segment=int(args.per_segment))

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

    prediction_frames = []
    case_rows = []
    figures: list[Path] = []
    for _, case in selected.iterrows():
        subset = joined[
            joined["segment"].eq(case["segment"])
            & joined["station_id"].eq(str(case["station_id"]))
            & joined["y_time"].between(pd.Timestamp(case["start_time"]), pd.Timestamp(case["end_time"]))
        ].sort_values("y_time")
        if subset.empty:
            continue
        subset = subset.copy()
        subset["additional_case_id"] = int(case["additional_case_id"])
        prediction_frames.append(subset)
        m1 = metric_dict(subset["actual_occupancy"], subset["predicted_occupancy_exp1"])
        m3 = metric_dict(subset["actual_occupancy"], subset["predicted_occupancy_exp3"])
        figure = plot_occupancy_timeseries(
            subset,
            title=(
                f"Additional occupancy Exp03 vs Exp01: {case['segment']} case {int(case['additional_case_id'])}, "
                f"station {case['station_id']}, h={horizon}, window={window_hours}h\n"
                f"{pd.Timestamp(case['start_time']):%Y-%m-%d %H:%M} to {pd.Timestamp(case['end_time']):%Y-%m-%d %H:%M} | "
                f"Exp01 RMSE={m1['rmse']:.4f}, MAE={m1['mae']:.4f}, bias={m1['bias']:.4f} | "
                f"Exp03 RMSE={m3['rmse']:.4f}, MAE={m3['mae']:.4f}, bias={m3['bias']:.4f}"
            ),
            output_path=figure_dir
            / (
                f"report_occupancy_exp03_vs_exp01_{args.output_suffix}_{case['segment_slug']}_case{int(case['additional_case_id'])}_"
                f"h{horizon}_{window_hours}h_station_{case['station_id']}_timeseries.png"
            ),
            series=[
                ("actual_occupancy", "actual_occupancy", "#1f2937", "-"),
                ("predicted_occupancy_exp1", "predicted_occupancy_exp1 (Exp01 TO-BE LGBM)", "#0072B2", "--"),
                ("predicted_occupancy_exp3", "predicted_occupancy_exp3 (Exp03 segmented LGBM)", "#D55E00", "-"),
            ],
        )
        row = case.to_dict()
        row.update(
            {
                "exp1_rmse": m1["rmse"],
                "exp1_mae": m1["mae"],
                "exp1_bias": m1["bias"],
                "exp3_rmse": m3["rmse"],
                "exp3_mae": m3["mae"],
                "exp3_bias": m3["bias"],
                "figure": rel(figure),
            }
        )
        case_rows.append(row)
        figures.append(figure)

    cases_path = diagnostics_dir / f"report_occupancy_exp03_vs_exp01_{args.output_suffix}_cases_h{horizon}_{window_hours}h.csv"
    predictions_path = diagnostics_dir / f"report_occupancy_exp03_vs_exp01_{args.output_suffix}_predictions_h{horizon}_{window_hours}h.csv"
    pd.DataFrame(case_rows).to_csv(cases_path, index=False)
    if prediction_frames:
        pd.concat(prediction_frames, ignore_index=True).to_csv(predictions_path, index=False)

    print("Saved additional artifacts:")
    print(rel(cases_path))
    print(rel(predictions_path))
    for figure in figures:
        print(rel(figure))


if __name__ == "__main__":
    main()
