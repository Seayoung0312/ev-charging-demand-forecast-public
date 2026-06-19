from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import dates as mdates
from matplotlib import pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import slugify
from forecasting.diagnostics.feature_importance import (
    FEATURE_GROUP_ORDER,
    extract_tree_feature_importance,
    group_feature,
)


VOLUME_SEGMENTS = ["D_high_V_high", "D_high_V_low", "D_low_V_high", "D_low_V_low"]
OCCUPANCY_SEGMENTS = ["O_high_CV_high", "O_high_CV_low", "O_low_CV_high", "O_low_CV_low"]
FEATURE_HORIZONS = [1, 3, 6, 12]
BASELINE_HORIZONS = [1, 3, 6, 12, 24]

FEATURE_GROUP_LABELS = {
    "target_history": "Target history",
    "weekly_history": "Weekly history",
    "peak_memory": "Peak memory",
    "target_time_profile": "Target-time profile",
    "spatial_context": "Spatial context",
    "occupancy_history": "Occupancy history",
    "time": "Time",
    "weather": "Weather",
    "station": "Station",
    "other": "Other",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create report-ready figures for volume/occupancy experiments.")
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--window-hours", type=int, default=48)
    parser.add_argument("--min-occupancy-spread", type=float, default=0.05)
    return parser.parse_args()


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def feature_group_palette() -> dict[str, tuple[float, float, float]]:
    colors = sns.color_palette("tab10", n_colors=len(FEATURE_GROUP_ORDER))
    return dict(zip(FEATURE_GROUP_ORDER, colors))


def legend_handles(groups: list[str], palette: dict[str, tuple[float, float, float]]) -> list[plt.Line2D]:
    return [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            label=FEATURE_GROUP_LABELS.get(group, group),
            markerfacecolor=palette[group],
            markersize=9,
        )
        for group in groups
        if group in palette
    ]


def read_or_extract_importance(exp_dir: Path) -> pd.DataFrame:
    path = exp_dir / "feature_importance_top30.csv"
    if path.exists():
        return pd.read_csv(path)
    importance = extract_tree_feature_importance(exp_dir, top_n=30)
    if importance is None or importance.empty:
        raise FileNotFoundError(f"Could not load or extract feature importance for {exp_dir}")
    importance.to_csv(path, index=False)
    return importance


def decorate_importance(df: pd.DataFrame, *, horizon: int, segment: str | None = None, segment_slug: str | None = None) -> pd.DataFrame:
    out = df[["feature", "importance"]].copy()
    out["horizon"] = int(horizon)
    out["rank"] = range(1, len(out) + 1)
    out["feature_group"] = out["feature"].map(group_feature)
    if segment is not None:
        out["segment"] = segment
        out["segment_slug"] = segment_slug or slugify(segment)
    return out


def plot_importance_panel(
    data: pd.DataFrame,
    *,
    horizons: list[int],
    title: str,
    output_path: Path,
    top_n: int,
    ncols: int,
) -> Path:
    nrows = math.ceil(len(horizons) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.1 * ncols, 4.8 * nrows), constrained_layout=True)
    flat_axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    palette = feature_group_palette()
    used_groups: set[str] = set()

    for ax, horizon in zip(flat_axes, horizons):
        plot_data = (
            data.loc[data["horizon"].eq(horizon)]
            .sort_values("importance", ascending=False)
            .head(top_n)
            .iloc[::-1]
            .copy()
        )
        used_groups.update(plot_data["feature_group"].tolist())
        colors = [palette.get(group, (0.4, 0.4, 0.4)) for group in plot_data["feature_group"]]
        ax.barh(plot_data["feature"], plot_data["importance"], color=colors)
        ax.set_title(f"h={horizon}")
        ax.set_xlabel("Mean split count")
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", alpha=0.25)

    for ax in flat_axes[len(horizons) :]:
        ax.set_axis_off()

    groups = [group for group in FEATURE_GROUP_ORDER if group in used_groups]
    handles = legend_handles(groups, palette)
    if handles:
        fig.legend(handles=handles, title="Feature group", loc="lower center", ncols=min(5, len(handles)))
    fig.suptitle(title, fontsize=15)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def make_volume_exp03_feature_importance(top_n: int) -> list[Path]:
    output_root = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/volume"
    figure_dir = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/figures"
    diagnostics_dir = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    artifacts: list[Path] = []
    for segment in VOLUME_SEGMENTS:
        segment_slug = slugify(segment)
        frames = []
        for horizon in FEATURE_HORIZONS:
            exp_dir = output_root / f"horizon{horizon}" / f"to_be_lgbm_segment_{segment_slug}_segmented_v1"
            df = decorate_importance(
                read_or_extract_importance(exp_dir),
                horizon=horizon,
                segment=segment,
                segment_slug=segment_slug,
            )
            frames.append(df)
            rows.append(df.assign(experiment_dir=rel(exp_dir)))
        segment_data = pd.concat(frames, ignore_index=True)
        artifacts.append(
            plot_importance_panel(
                segment_data,
                horizons=FEATURE_HORIZONS,
                title=f"Volume Exp03 segmented LGBM feature importance: {segment}",
                output_path=figure_dir / f"report_volume_exp03_feature_importance_{segment_slug}_h1_3_6_12.png",
                top_n=top_n,
                ncols=2,
            )
        )

    long_path = diagnostics_dir / "report_volume_exp03_feature_importance_h1_3_6_12.csv"
    pd.concat(rows, ignore_index=True).to_csv(long_path, index=False)
    return [long_path, *artifacts]


def occupancy_exp01_dir(horizon: int) -> Path:
    if int(horizon) == 24:
        return PROJECT_ROOT / "outputs/experiments/occupancy_mean_rate/horizon24/to_be_lgbm_v1"
    return PROJECT_ROOT / f"outputs/experiments/01_baseline_matrix/models/occupancy_mean_rate/horizon{horizon}/to_be_lgbm_v1"


def make_occupancy_exp01_feature_importance(top_n: int) -> list[Path]:
    figure_dir = PROJECT_ROOT / "outputs/experiments/01_baseline_matrix/figures"
    diagnostics_dir = PROJECT_ROOT / "outputs/experiments/01_baseline_matrix/diagnostics/occupancy_baseline_analysis"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for horizon in BASELINE_HORIZONS:
        exp_dir = occupancy_exp01_dir(horizon)
        rows.append(decorate_importance(read_or_extract_importance(exp_dir), horizon=horizon).assign(experiment_dir=rel(exp_dir)))
    data = pd.concat(rows, ignore_index=True)

    csv_path = diagnostics_dir / "report_occupancy_exp01_feature_importance_h1_3_6_12_24.csv"
    data.to_csv(csv_path, index=False)
    figure = plot_importance_panel(
        data,
        horizons=BASELINE_HORIZONS,
        title="Occupancy Exp01 TO-BE LGBM feature importance",
        output_path=figure_dir / "report_occupancy_exp01_feature_importance_h1_3_6_12_24.png",
        top_n=top_n,
        ncols=3,
    )
    return [csv_path, figure]


def make_occupancy_exp03_feature_importance(top_n: int) -> list[Path]:
    source = PROJECT_ROOT / "outputs/experiments/runs/occupancy_segmented_lgbm_v1/feature_importance/feature_importance_top30_by_segment_horizon.csv"
    figure_dir = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/figures"
    diagnostics_dir = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(source)
    data = data.loc[data["horizon"].isin(FEATURE_HORIZONS)].copy()
    data["feature_group"] = data["feature"].map(group_feature)
    csv_path = diagnostics_dir / "report_occupancy_exp03_feature_importance_h1_3_6_12.csv"
    data.to_csv(csv_path, index=False)

    artifacts = [csv_path]
    for segment in OCCUPANCY_SEGMENTS:
        segment_slug = slugify(segment)
        segment_data = data.loc[data["segment"].eq(segment)].copy()
        artifacts.append(
            plot_importance_panel(
                segment_data,
                horizons=FEATURE_HORIZONS,
                title=f"Occupancy Exp03 segmented LGBM feature importance: {segment}",
                output_path=figure_dir / f"report_occupancy_exp03_feature_importance_{segment_slug}_h1_3_6_12.png",
                top_n=top_n,
                ncols=2,
            )
        )
    return artifacts


def read_prediction(path: Path, *, horizon: int, prediction_name: str, actual_name: str = "actual") -> pd.DataFrame:
    columns = ["station_id", "time", "y_time", "y", "prediction", "horizon", "fold", "valid_month"]
    df = pd.read_parquet(path, columns=columns)
    df = df.loc[df["horizon"].eq(int(horizon))].copy()
    df["station_id"] = df["station_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["y_time"] = pd.to_datetime(df["y_time"], errors="coerce")
    return df.rename(columns={"y": actual_name, "prediction": prediction_name})


def read_exp3_occupancy_predictions(path: Path, *, horizon: int) -> pd.DataFrame:
    columns = [
        "station_id",
        "time",
        "y_time",
        "y",
        "prediction",
        "horizon",
        "fold",
        "valid_month",
        "segment",
        "segment_slug",
    ]
    df = pd.read_parquet(path, columns=columns, filters=[("horizon", "=", int(horizon))])
    df["station_id"] = df["station_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["y_time"] = pd.to_datetime(df["y_time"], errors="coerce")
    return df.rename(columns={"y": "actual_exp3", "prediction": "predicted_occupancy_exp3"})


def rolling_metric_windows(
    joined: pd.DataFrame,
    *,
    group_cols: list[str],
    actual_col: str,
    baseline_col: str,
    candidate_col: str,
    baseline_label: str,
    candidate_label: str,
    horizon: int,
    window_hours: int,
    min_actual_spread: float,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for keys, group in joined.groupby(group_cols, sort=False):
        station_df = group.sort_values("y_time").drop_duplicates(subset=["y_time"], keep="first").copy()
        if len(station_df) < window_hours:
            continue
        actual = pd.to_numeric(station_df[actual_col], errors="coerce")
        base = pd.to_numeric(station_df[baseline_col], errors="coerce")
        cand = pd.to_numeric(station_df[candidate_col], errors="coerce")
        base_err = base - actual
        cand_err = cand - actual

        window = int(window_hours)
        start_time = station_df["y_time"].shift(window - 1)
        span_hours = (station_df["y_time"] - start_time).dt.total_seconds() / 3600.0 + 1.0
        count = actual.rolling(window, min_periods=window).count()
        actual_min = actual.rolling(window, min_periods=window).min()
        actual_max = actual.rolling(window, min_periods=window).max()
        actual_spread = actual_max - actual_min

        metrics = pd.DataFrame(
            {
                "start_time": start_time,
                "end_time": station_df["y_time"],
                "n": count,
                "actual_mean": actual.rolling(window, min_periods=window).mean(),
                "actual_std": actual.rolling(window, min_periods=window).std(),
                "actual_min": actual_min,
                "actual_max": actual_max,
                "actual_spread": actual_spread,
                f"{baseline_label}_rmse": np.sqrt((base_err**2).rolling(window, min_periods=window).mean()),
                f"{baseline_label}_mae": base_err.abs().rolling(window, min_periods=window).mean(),
                f"{baseline_label}_bias": base_err.rolling(window, min_periods=window).mean(),
                f"{candidate_label}_rmse": np.sqrt((cand_err**2).rolling(window, min_periods=window).mean()),
                f"{candidate_label}_mae": cand_err.abs().rolling(window, min_periods=window).mean(),
                f"{candidate_label}_bias": cand_err.rolling(window, min_periods=window).mean(),
            }
        )
        valid = (
            metrics["n"].eq(window)
            & span_hours.le(window_hours)
            & metrics["actual_spread"].ge(min_actual_spread)
            & np.isfinite(metrics[f"{baseline_label}_rmse"])
            & np.isfinite(metrics[f"{candidate_label}_rmse"])
        )
        metrics = metrics.loc[valid].copy()
        if metrics.empty:
            continue

        if not isinstance(keys, tuple):
            keys = (keys,)
        for col, value in zip(group_cols, keys):
            metrics[col] = value
        metrics["station_id"] = station_df.loc[metrics.index, "station_id"].astype(str).to_numpy()
        metrics["horizon"] = int(horizon)
        metrics["window_hours"] = int(window_hours)
        metrics["rmse_improvement"] = metrics[f"{baseline_label}_rmse"] - metrics[f"{candidate_label}_rmse"]
        metrics["mae_improvement"] = metrics[f"{baseline_label}_mae"] - metrics[f"{candidate_label}_mae"]
        metrics["rmse_improvement_pct"] = metrics["rmse_improvement"] / metrics[f"{baseline_label}_rmse"] * 100.0
        rows.append(metrics)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def metric_dict(actual: pd.Series, pred: pd.Series) -> dict[str, float]:
    actual_arr = pd.to_numeric(actual, errors="coerce").to_numpy(dtype=float)
    pred_arr = pd.to_numeric(pred, errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(actual_arr) & np.isfinite(pred_arr)
    error = pred_arr[ok] - actual_arr[ok]
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
    }


def plot_occupancy_timeseries(
    subset: pd.DataFrame,
    *,
    title: str,
    output_path: Path,
    series: list[tuple[str, str, str, str]],
) -> Path:
    fig, ax = plt.subplots(figsize=(12.8, 4.8), constrained_layout=True)
    for col, label, color, linestyle in series:
        sns.lineplot(data=subset, x="y_time", y=col, ax=ax, label=label, linewidth=2.0, color=color, linestyle=linestyle)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Occupancy mean rate")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def select_top_windows(windows: pd.DataFrame, *, by_segment: bool) -> pd.DataFrame:
    improved = windows.loc[windows["rmse_improvement"].gt(0)].copy()
    if improved.empty:
        return improved
    sort_cols = ["rmse_improvement", "rmse_improvement_pct", "actual_std"]
    if by_segment:
        return (
            improved.sort_values(sort_cols, ascending=[False, False, False])
            .groupby("segment", as_index=False, sort=False)
            .head(1)
            .reset_index(drop=True)
        )
    return improved.sort_values(sort_cols, ascending=[False, False, False]).head(1).reset_index(drop=True)


def make_occupancy_exp02_exp1_better_timeseries(horizon: int, window_hours: int, min_spread: float) -> list[Path]:
    exp1_path = PROJECT_ROOT / (
        "outputs/experiments/01_baseline_matrix/diagnostics/occupancy_baseline_analysis/"
        f"validation_predictions/to_be_lgbm_horizon{horizon}_validation_predictions.parquet"
    )
    exp2_path = PROJECT_ROOT / (
        "outputs/experiments/02_peak_weighted_lgbm/diagnostics/occupancy_weighted_analysis/"
        f"validation_predictions/to_be_lgbm_occupancy_weighted_horizon{horizon}_validation_predictions.parquet"
    )
    figure_dir = PROJECT_ROOT / "outputs/experiments/02_peak_weighted_lgbm/figures"
    diagnostics_dir = PROJECT_ROOT / "outputs/experiments/02_peak_weighted_lgbm/diagnostics/occupancy_weighted_analysis"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    exp1 = read_prediction(exp1_path, horizon=horizon, prediction_name="predicted_occupancy_exp1", actual_name="actual_occupancy")
    exp2 = read_prediction(exp2_path, horizon=horizon, prediction_name="predicted_occupancy_exp2", actual_name="actual_exp2")
    joined = exp1.merge(
        exp2[["station_id", "time", "y_time", "horizon", "predicted_occupancy_exp2"]],
        on=["station_id", "time", "y_time", "horizon"],
        how="inner",
        validate="one_to_one",
    )

    windows = rolling_metric_windows(
        joined,
        group_cols=["station_id"],
        actual_col="actual_occupancy",
        baseline_col="predicted_occupancy_exp2",
        candidate_col="predicted_occupancy_exp1",
        baseline_label="exp2",
        candidate_label="exp1",
        horizon=horizon,
        window_hours=window_hours,
        min_actual_spread=min_spread,
    )
    if windows.empty:
        windows = rolling_metric_windows(
            joined,
            group_cols=["station_id"],
            actual_col="actual_occupancy",
            baseline_col="predicted_occupancy_exp2",
            candidate_col="predicted_occupancy_exp1",
            baseline_label="exp2",
            candidate_label="exp1",
            horizon=horizon,
            window_hours=window_hours,
            min_actual_spread=0.0,
        )
    selected_best = select_top_windows(windows, by_segment=False)
    if selected_best.empty:
        raise ValueError("No occupancy Exp02 windows found where Exp01 RMSE is lower than Exp02.")
    selected_high_variability = (
        windows.loc[windows["rmse_improvement"].gt(0)]
        .sort_values(["actual_std", "rmse_improvement"], ascending=[False, False])
        .head(1)
        .copy()
    )
    selected_best["case_type"] = "best_rmse_improvement"
    selected_high_variability["case_type"] = "high_variability_exp1_better"
    selected = (
        pd.concat([selected_best, selected_high_variability], ignore_index=True)
        .drop_duplicates(subset=["station_id", "start_time", "end_time"], keep="first")
        .reset_index(drop=True)
    )

    windows_path = diagnostics_dir / f"report_occupancy_exp02_exp1_better_top_windows_h{horizon}_{window_hours}h.csv"
    selected_path = diagnostics_dir / f"report_occupancy_exp02_exp1_better_selected_case_h{horizon}_{window_hours}h.csv"
    windows.sort_values(["rmse_improvement", "rmse_improvement_pct"], ascending=[False, False]).head(200).to_csv(
        windows_path, index=False
    )
    figures: list[Path] = []
    prediction_frames = []
    selected_rows = []
    for _, case in selected.iterrows():
        subset = joined[
            joined["station_id"].eq(str(case["station_id"]))
            & joined["y_time"].between(pd.Timestamp(case["start_time"]), pd.Timestamp(case["end_time"]))
        ].sort_values("y_time")
        subset = subset.copy()
        subset["case_type"] = case["case_type"]
        prediction_frames.append(subset)
        m1 = metric_dict(subset["actual_occupancy"], subset["predicted_occupancy_exp1"])
        m2 = metric_dict(subset["actual_occupancy"], subset["predicted_occupancy_exp2"])
        figure = plot_occupancy_timeseries(
            subset,
            title=(
                f"Occupancy Exp02 comparison, Exp01 better ({case['case_type']}) | "
                f"station {case['station_id']}, h={horizon}, window={window_hours}h\n"
                f"{pd.Timestamp(case['start_time']):%Y-%m-%d %H:%M} to {pd.Timestamp(case['end_time']):%Y-%m-%d %H:%M} | "
                f"Exp01 RMSE={m1['rmse']:.4f}, MAE={m1['mae']:.4f}, bias={m1['bias']:.4f} | "
                f"Exp02 RMSE={m2['rmse']:.4f}, MAE={m2['mae']:.4f}, bias={m2['bias']:.4f}"
            ),
            output_path=figure_dir
            / f"report_occupancy_exp02_exp1_better_{case['case_type']}_h{horizon}_{window_hours}h_station_{case['station_id']}_timeseries.png",
            series=[
                ("actual_occupancy", "actual_occupancy", "#1f2937", "-"),
                ("predicted_occupancy_exp1", "predicted_occupancy_exp1 (Exp01 TO-BE LGBM)", "#0072B2", "--"),
                ("predicted_occupancy_exp2", "predicted_occupancy_exp2 (Exp02 weighted LGBM)", "#D55E00", "-"),
            ],
        )
        case_out = case.to_dict()
        case_out["figure"] = rel(figure)
        selected_rows.append(case_out)
        figures.append(figure)

    pd.DataFrame(selected_rows).to_csv(selected_path, index=False)
    prediction_path = diagnostics_dir / f"report_occupancy_exp02_exp1_better_predictions_h{horizon}_{window_hours}h.csv"
    pd.concat(prediction_frames, ignore_index=True).to_csv(prediction_path, index=False)
    return [windows_path, selected_path, prediction_path, *figures]


def make_occupancy_exp03_vs_exp01_timeseries(horizon: int, window_hours: int, min_spread: float) -> list[Path]:
    exp1_path = PROJECT_ROOT / (
        "outputs/experiments/01_baseline_matrix/diagnostics/occupancy_baseline_analysis/"
        f"validation_predictions/to_be_lgbm_horizon{horizon}_validation_predictions.parquet"
    )
    exp3_path = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/predictions/occupancy_segmented_v1_validation_predictions.parquet"
    figure_dir = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/figures"
    diagnostics_dir = PROJECT_ROOT / "outputs/experiments/03_segmented_lgbm/diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    exp1 = read_prediction(exp1_path, horizon=horizon, prediction_name="predicted_occupancy_exp1", actual_name="actual_occupancy")
    exp3 = read_exp3_occupancy_predictions(exp3_path, horizon=horizon)
    joined = exp1.merge(
        exp3[
            [
                "station_id",
                "time",
                "y_time",
                "horizon",
                "predicted_occupancy_exp3",
                "segment",
                "segment_slug",
            ]
        ],
        on=["station_id", "time", "y_time", "horizon"],
        how="inner",
        validate="one_to_one",
    )

    windows = rolling_metric_windows(
        joined,
        group_cols=["segment", "station_id"],
        actual_col="actual_occupancy",
        baseline_col="predicted_occupancy_exp1",
        candidate_col="predicted_occupancy_exp3",
        baseline_label="exp1",
        candidate_label="exp3",
        horizon=horizon,
        window_hours=window_hours,
        min_actual_spread=min_spread,
    )
    if windows.empty or windows["segment"].nunique() < len(OCCUPANCY_SEGMENTS):
        windows = rolling_metric_windows(
            joined,
            group_cols=["segment", "station_id"],
            actual_col="actual_occupancy",
            baseline_col="predicted_occupancy_exp1",
            candidate_col="predicted_occupancy_exp3",
            baseline_label="exp1",
            candidate_label="exp3",
            horizon=horizon,
            window_hours=window_hours,
            min_actual_spread=0.0,
        )
    selected = select_top_windows(windows, by_segment=True)
    if selected.empty:
        raise ValueError("No occupancy Exp03 windows found where Exp03 RMSE is lower than Exp01.")

    windows_path = diagnostics_dir / f"report_occupancy_exp03_vs_exp01_top_windows_h{horizon}_{window_hours}h.csv"
    selected_path = diagnostics_dir / f"report_occupancy_exp03_vs_exp01_selected_cases_h{horizon}_{window_hours}h.csv"
    windows.sort_values(["segment", "rmse_improvement"], ascending=[True, False]).groupby("segment").head(100).to_csv(
        windows_path, index=False
    )

    artifacts: list[Path] = [windows_path, selected_path]
    prediction_frames = []
    figures = []
    selected_rows = []
    for _, case in selected.iterrows():
        subset = joined[
            joined["segment"].eq(case["segment"])
            & joined["station_id"].eq(str(case["station_id"]))
            & joined["y_time"].between(pd.Timestamp(case["start_time"]), pd.Timestamp(case["end_time"]))
        ].sort_values("y_time")
        prediction_frames.append(subset)
        m1 = metric_dict(subset["actual_occupancy"], subset["predicted_occupancy_exp1"])
        m3 = metric_dict(subset["actual_occupancy"], subset["predicted_occupancy_exp3"])
        figure = plot_occupancy_timeseries(
            subset,
            title=(
                f"Occupancy Exp03 vs Exp01: {case['segment']} station {case['station_id']}, h={horizon}, window={window_hours}h\n"
                f"{pd.Timestamp(case['start_time']):%Y-%m-%d %H:%M} to {pd.Timestamp(case['end_time']):%Y-%m-%d %H:%M} | "
                f"Exp01 RMSE={m1['rmse']:.4f}, MAE={m1['mae']:.4f}, bias={m1['bias']:.4f} | "
                f"Exp03 RMSE={m3['rmse']:.4f}, MAE={m3['mae']:.4f}, bias={m3['bias']:.4f}"
            ),
            output_path=figure_dir
            / f"report_occupancy_exp03_vs_exp01_{slugify(str(case['segment']))}_h{horizon}_{window_hours}h_station_{case['station_id']}_timeseries.png",
            series=[
                ("actual_occupancy", "actual_occupancy", "#1f2937", "-"),
                ("predicted_occupancy_exp1", "predicted_occupancy_exp1 (Exp01 TO-BE LGBM)", "#0072B2", "--"),
                ("predicted_occupancy_exp3", "predicted_occupancy_exp3 (Exp03 segmented LGBM)", "#D55E00", "-"),
            ],
        )
        case_out = case.to_dict()
        case_out["figure"] = rel(figure)
        selected_rows.append(case_out)
        figures.append(figure)

    pd.DataFrame(selected_rows).to_csv(selected_path, index=False)
    predictions_path = diagnostics_dir / f"report_occupancy_exp03_vs_exp01_predictions_h{horizon}_{window_hours}h.csv"
    pd.concat(prediction_frames, ignore_index=True).to_csv(predictions_path, index=False)
    artifacts.extend([predictions_path, *figures])
    return artifacts


def main() -> None:
    args = parse_args()
    sns.set_theme(style="whitegrid")

    artifacts: list[tuple[str, list[Path]]] = []
    artifacts.append(("volume_exp03_feature_importance", make_volume_exp03_feature_importance(args.top_n)))
    artifacts.append(("occupancy_exp01_feature_importance", make_occupancy_exp01_feature_importance(args.top_n)))
    artifacts.append(
        (
            "occupancy_exp02_exp1_better_timeseries",
            make_occupancy_exp02_exp1_better_timeseries(
                horizon=args.horizon,
                window_hours=args.window_hours,
                min_spread=args.min_occupancy_spread,
            ),
        )
    )
    artifacts.append(("occupancy_exp03_feature_importance", make_occupancy_exp03_feature_importance(args.top_n)))
    artifacts.append(
        (
            "occupancy_exp03_vs_exp01_timeseries",
            make_occupancy_exp03_vs_exp01_timeseries(
                horizon=args.horizon,
                window_hours=args.window_hours,
                min_spread=args.min_occupancy_spread,
            ),
        )
    )

    print("Saved report artifacts:")
    for group, paths in artifacts:
        print(f"[{group}]")
        for path in paths:
            print(rel(path))


if __name__ == "__main__":
    main()
