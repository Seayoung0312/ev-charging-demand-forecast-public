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
from matplotlib import dates as mdates
from matplotlib import pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import load_yaml, slugify
from forecasting.data import align_forecast_weather_features, prepare_supervised
from forecasting.fixed_index import finite_prediction_mask, fixed_eval_masks, fixed_index_drop_feature_na
from forecasting.predictions import apply_prediction_bounds


DEFAULT_SEGMENTS = ["D_high_V_high", "D_high_V_low", "D_low_V_high", "D_low_V_low"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find one window per segment where Exp03 segmented LGBM clearly "
            "improves RMSE over Exp02 peak-weighted LGBM, then plot both."
        )
    )
    parser.add_argument(
        "--exp2-predictions",
        default="outputs/experiments/02_peak_weighted_lgbm/predictions/lgbm_volume_validation_predictions.parquet",
    )
    parser.add_argument("--exp3-root", default="outputs/experiments/03_segmented_lgbm/volume")
    parser.add_argument("--membership", default="outputs/all_station_best_candidate_membership.csv")
    parser.add_argument("--segment-column", default="demand_vol_2x2")
    parser.add_argument("--segments", nargs="+", default=DEFAULT_SEGMENTS)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--window-hours", type=int, default=48)
    parser.add_argument("--version", default="segmented_v1")
    parser.add_argument("--candidate-stations-per-segment", type=int, default=80)
    parser.add_argument("--top-windows-out", type=int, default=100)
    parser.add_argument(
        "--min-actual-spread",
        type=float,
        default=0.0,
        help="Drop windows whose max(actual)-min(actual) is smaller than this value.",
    )
    parser.add_argument("--output-dir", default="outputs/experiments/03_segmented_lgbm/figures")
    parser.add_argument("--diagnostics-dir", default="outputs/experiments/03_segmented_lgbm/diagnostics")
    parser.add_argument("--prefix", default="lgbm_exp2_exp3_segment_improved")
    return parser.parse_args()


def load_exp2_predictions(path: Path, *, horizon: int) -> pd.DataFrame:
    columns = ["station_id", "time", "y_time", "y", "prediction", "horizon", "fold", "valid_month"]
    df = pd.read_parquet(path, columns=columns, filters=[("horizon", "=", int(horizon))])
    df = df.dropna(subset=["station_id", "time", "y_time", "y", "prediction"]).copy()
    df["station_id"] = df["station_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["y_time"] = pd.to_datetime(df["y_time"], errors="coerce")
    df["horizon"] = pd.to_numeric(df["horizon"], errors="coerce").astype("Int64")
    return df.rename(columns={"y": "actual_volume", "prediction": "predicted_volume_exp2"})


def attach_segments(predictions: pd.DataFrame, membership_path: Path, *, segment_column: str) -> pd.DataFrame:
    membership = pd.read_csv(membership_path)
    mapping = membership[["station_id", segment_column]].copy()
    mapping["station_id"] = mapping["station_id"].astype(str)
    out = predictions.merge(mapping, on="station_id", how="left", validate="many_to_one")
    return out.rename(columns={segment_column: "segment"})


def station_candidate_table(predictions: pd.DataFrame, *, segments: list[str], limit: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for segment in segments:
        seg_df = predictions.loc[predictions["segment"].eq(segment)].copy()
        if seg_df.empty:
            continue
        for station_id, group in seg_df.groupby("station_id", sort=False):
            actual = group["actual_volume"].to_numpy(dtype=float)
            pred = group["predicted_volume_exp2"].to_numpy(dtype=float)
            ok = np.isfinite(actual) & np.isfinite(pred)
            if ok.sum() < 48:
                continue
            error = pred[ok] - actual[ok]
            rows.append(
                {
                    "segment": segment,
                    "segment_slug": slugify(segment),
                    "station_id": str(station_id),
                    "n": int(ok.sum()),
                    "exp2_rmse": float(np.sqrt(np.mean(error**2))),
                    "exp2_mae": float(np.mean(np.abs(error))),
                    "actual_mean": float(np.mean(actual[ok])),
                    "actual_std": float(np.std(actual[ok], ddof=1)),
                    "actual_max": float(np.max(actual[ok])),
                }
            )
    candidates = pd.DataFrame(rows)
    if candidates.empty:
        return candidates
    selected = []
    for _, group in candidates.groupby("segment", sort=False):
        # High Exp02 RMSE gives the segmented model room to show a clear
        # improvement, while actual_std breaks ties toward visually useful cases.
        selected.append(
            group.sort_values(["exp2_rmse", "actual_std"], ascending=[False, False]).head(limit)
        )
    return pd.concat(selected, ignore_index=True)


def read_parquet_station_subset(path: Path, *, columns: list[str], station_ids: set[str]) -> pd.DataFrame:
    read_columns = list(dict.fromkeys(columns))
    try:
        df = pd.read_parquet(path, columns=read_columns, filters=[("station_id", "in", sorted(station_ids))])
    except Exception:
        df = pd.read_parquet(path, columns=read_columns)
    df["station_id"] = df["station_id"].astype(str)
    return df.loc[df["station_id"].isin(station_ids)].copy()


def filter_valid_month(eval_df: pd.DataFrame, *, time_col: str, y_time_col: str, valid_month: str) -> pd.DataFrame:
    period = pd.Period(valid_month, freq="M")
    x_month = eval_df[time_col].dt.to_period("M")
    y_month = eval_df[y_time_col].dt.to_period("M")
    return eval_df.loc[(x_month == period) & (y_month == period)].copy()


def load_fold_model(exp_dir: Path, *, fold: int) -> Any:
    model_path = exp_dir / "models_tuned" / f"lgbm_fold{fold}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing Exp03 fold model: {model_path}")
    with model_path.open("rb") as f:
        payload = pickle.load(f)
    return payload["model"]


def reconstruct_exp3_for_candidate_stations(
    exp3_root: Path,
    candidate_stations: pd.DataFrame,
    *,
    horizon: int,
    version: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for segment, group in candidate_stations.groupby("segment", sort=False):
        segment_slug = slugify(str(segment))
        station_ids = set(group["station_id"].astype(str))
        exp_dir = exp3_root / f"horizon{int(horizon)}" / f"to_be_lgbm_segment_{segment_slug}_{version}"

        report = json.loads((exp_dir / "report_tuned.json").read_text(encoding="utf-8"))
        cfg = load_yaml(exp_dir / "experiment.yaml")
        feature_cols = list(report["used_feature_columns"])
        needed_columns = [cfg["zone_col"], cfg["time_col"], cfg["target_col"], *feature_cols]

        fixed_cfg = cfg.get("validation", {}).get("fixed_index", {})
        feature_store = read_parquet_station_subset(
            Path(fixed_cfg["feature_store_path"]),
            columns=needed_columns,
            station_ids=station_ids,
        )
        eval_df, available_cols = prepare_supervised(
            feature_store,
            target_col=cfg["target_col"],
            zone_col=cfg["zone_col"],
            time_col=cfg["time_col"],
            horizon=int(horizon),
            include_current_target=bool(cfg["include_current_target"]),
        )
        missing = [col for col in feature_cols if col not in available_cols]
        if missing:
            raise ValueError(f"{exp_dir} fixed validation feature store is missing: {', '.join(missing)}")

        label_path = str(fixed_cfg.get("label_station_hourly_path", "")).strip()
        if label_path:
            label_df = read_parquet_station_subset(
                PROJECT_ROOT / label_path,
                columns=[cfg["zone_col"], cfg["time_col"], cfg["target_col"]],
                station_ids=station_ids,
            )
            raw_labels, _ = prepare_supervised(
                label_df,
                target_col=cfg["target_col"],
                zone_col=cfg["zone_col"],
                time_col=cfg["time_col"],
                horizon=int(horizon),
                include_current_target=False,
            )
            raw_labels = raw_labels[[cfg["zone_col"], cfg["time_col"], "y", "y_time"]].rename(
                columns={"y": "raw_y", "y_time": "raw_y_time"}
            )
            eval_df = eval_df.drop(columns=["y", "y_time"]).merge(
                raw_labels,
                on=[cfg["zone_col"], cfg["time_col"]],
                how="left",
                validate="one_to_one",
            )
            eval_df = eval_df.rename(columns={"raw_y": "y", "raw_y_time": "y_time"})

        eval_df = align_forecast_weather_features(eval_df, cfg)
        drop_feature_na = fixed_index_drop_feature_na(cfg)
        segment_frames: list[pd.DataFrame] = []
        for fold_row in report.get("best_fold_reports", []):
            fold = int(fold_row["fold"])
            valid_month = str(fold_row["valid_month"])
            fold_df = filter_valid_month(
                eval_df,
                time_col=cfg["time_col"],
                y_time_col="y_time",
                valid_month=valid_month,
            )
            if fold_df.empty:
                continue
            _, _, eval_ok = fixed_eval_masks(fold_df, feature_cols=feature_cols, drop_feature_na=drop_feature_na)
            fold_df = fold_df.loc[eval_ok].copy()
            if fold_df.empty:
                continue
            model = load_fold_model(exp_dir, fold=fold)
            pred = apply_prediction_bounds(model.predict(fold_df, feature_cols), cfg)
            pred_ok = finite_prediction_mask(fold_df["y"], np.asarray(pred))
            if not pred_ok.any():
                continue
            out = fold_df.loc[pred_ok, [cfg["zone_col"], cfg["time_col"], "y_time", "y"]].copy()
            out["predicted_volume_exp3"] = np.asarray(pred)[pred_ok]
            out["fold_exp3"] = fold
            out["valid_month_exp3"] = valid_month
            out["segment"] = str(segment)
            out["segment_slug"] = segment_slug
            out["horizon"] = int(horizon)
            segment_frames.append(out.rename(columns={cfg["zone_col"]: "station_id", cfg["time_col"]: "time"}))
        if not segment_frames:
            raise ValueError(f"No Exp03 predictions reconstructed for segment={segment}")
        frames.append(pd.concat(segment_frames, ignore_index=True))

    pred_df = pd.concat(frames, ignore_index=True)
    pred_df["station_id"] = pred_df["station_id"].astype(str)
    pred_df["time"] = pd.to_datetime(pred_df["time"], errors="coerce")
    pred_df["y_time"] = pd.to_datetime(pred_df["y_time"], errors="coerce")
    return pred_df


def metric_values(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(actual) & np.isfinite(pred)
    if not ok.any():
        return {"rmse": float("nan"), "mae": float("nan"), "bias": float("nan")}
    error = pred[ok] - actual[ok]
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
    }


def evaluate_windows(
    joined: pd.DataFrame,
    *,
    window_hours: int,
    top_n: int,
    min_actual_spread: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (segment, station_id), group in joined.groupby(["segment", "station_id"], sort=False):
        station_df = group.sort_values("y_time").drop_duplicates(subset=["y_time"], keep="first").reset_index(drop=True)
        if len(station_df) < window_hours:
            continue
        for end_pos in range(window_hours - 1, len(station_df)):
            start_pos = end_pos - window_hours + 1
            window = station_df.iloc[start_pos : end_pos + 1]
            span_hours = (window["y_time"].iloc[-1] - window["y_time"].iloc[0]).total_seconds() / 3600.0 + 1.0
            if span_hours > window_hours:
                continue
            actual = window["actual_volume"].to_numpy(dtype=float)
            actual_spread = float(np.max(actual) - np.min(actual))
            if actual_spread < min_actual_spread:
                continue
            exp2 = window["predicted_volume_exp2"].to_numpy(dtype=float)
            exp3 = window["predicted_volume_exp3"].to_numpy(dtype=float)
            m2 = metric_values(actual, exp2)
            m3 = metric_values(actual, exp3)
            if not np.isfinite(m2["rmse"]) or not np.isfinite(m3["rmse"]):
                continue
            rmse_improvement = m2["rmse"] - m3["rmse"]
            if rmse_improvement <= 0:
                continue
            rows.append(
                {
                    "segment": str(segment),
                    "segment_slug": slugify(str(segment)),
                    "station_id": str(station_id),
                    "horizon": int(window["horizon"].iloc[0]),
                    "window_hours": int(window_hours),
                    "start_time": window["y_time"].iloc[0],
                    "end_time": window["y_time"].iloc[-1],
                    "n": int(len(window)),
                    "actual_mean": float(np.mean(actual)),
                    "actual_std": float(np.std(actual, ddof=1)),
                    "actual_min": float(np.min(actual)),
                    "actual_max": float(np.max(actual)),
                    "actual_spread": actual_spread,
                    "exp2_rmse": m2["rmse"],
                    "exp2_mae": m2["mae"],
                    "exp2_bias": m2["bias"],
                    "exp3_rmse": m3["rmse"],
                    "exp3_mae": m3["mae"],
                    "exp3_bias": m3["bias"],
                    "rmse_improvement_exp2_minus_exp3": rmse_improvement,
                    "rmse_improvement_pct": rmse_improvement / m2["rmse"] * 100.0 if m2["rmse"] else np.nan,
                    "mae_improvement_exp2_minus_exp3": m2["mae"] - m3["mae"],
                    "mae_improvement_pct": (m2["mae"] - m3["mae"]) / m2["mae"] * 100.0 if m2["mae"] else np.nan,
                }
            )
    windows = pd.DataFrame(rows)
    if windows.empty:
        return windows
    out = []
    for _, group in windows.groupby("segment", sort=False):
        out.append(
            group.sort_values(
                ["rmse_improvement_exp2_minus_exp3", "rmse_improvement_pct", "actual_std"],
                ascending=[False, False, False],
            ).head(top_n)
        )
    return pd.concat(out, ignore_index=True)


def select_cases(windows: pd.DataFrame) -> pd.DataFrame:
    selected = []
    for _, group in windows.groupby("segment", sort=False):
        selected.append(group.iloc[[0]])
    return pd.concat(selected, ignore_index=True)


def plot_case(case: pd.Series, joined: pd.DataFrame, *, output_dir: Path, prefix: str) -> Path:
    subset = joined[
        joined["segment"].eq(case["segment"])
        & joined["station_id"].eq(str(case["station_id"]))
        & joined["y_time"].between(pd.Timestamp(case["start_time"]), pd.Timestamp(case["end_time"]))
    ].sort_values("y_time")

    fig, ax = plt.subplots(figsize=(12.8, 4.8), constrained_layout=True)
    sns.lineplot(data=subset, x="y_time", y="actual_volume", ax=ax, label="actual_volume", linewidth=2.2, color="#1f2937")
    sns.lineplot(
        data=subset,
        x="y_time",
        y="predicted_volume_exp2",
        ax=ax,
        label="predicted_volume_exp2 (Exp02 peak-weighted LGBM)",
        linewidth=1.9,
        linestyle="--",
        color="#0072B2",
    )
    sns.lineplot(
        data=subset,
        x="y_time",
        y="predicted_volume_exp3",
        ax=ax,
        label="predicted_volume_exp3 (Exp03 segmented LGBM)",
        linewidth=1.9,
        color="#D55E00",
    )
    ax.set_title(
        f"{case['segment']} station {case['station_id']}, h={int(case['horizon'])}, window={int(case['window_hours'])}h\n"
        f"{pd.Timestamp(case['start_time']):%Y-%m-%d %H:%M} to {pd.Timestamp(case['end_time']):%Y-%m-%d %H:%M} | "
        f"Exp02 RMSE={case['exp2_rmse']:.2f}, MAE={case['exp2_mae']:.2f}, bias={case['exp2_bias']:.2f} | "
        f"Exp03 RMSE={case['exp3_rmse']:.2f}, MAE={case['exp3_mae']:.2f}, bias={case['exp3_bias']:.2f}"
    )
    ax.set_xlabel("")
    ax.set_ylabel("Volume")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    path = output_dir / (
        f"{prefix}_{case['segment_slug']}_h{int(case['horizon'])}_{int(case['window_hours'])}h_"
        f"station_{case['station_id']}_timeseries.png"
    )
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    output_dir = PROJECT_ROOT / args.output_dir
    diagnostics_dir = PROJECT_ROOT / args.diagnostics_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    exp2 = load_exp2_predictions(PROJECT_ROOT / args.exp2_predictions, horizon=int(args.horizon))
    exp2 = attach_segments(exp2, PROJECT_ROOT / args.membership, segment_column=args.segment_column)
    candidates = station_candidate_table(
        exp2,
        segments=list(args.segments),
        limit=int(args.candidate_stations_per_segment),
    )
    candidate_path = diagnostics_dir / f"{args.prefix}_candidate_stations_h{args.horizon}.csv"
    candidates.to_csv(candidate_path, index=False)

    exp3 = reconstruct_exp3_for_candidate_stations(
        PROJECT_ROOT / args.exp3_root,
        candidates,
        horizon=int(args.horizon),
        version=str(args.version),
    )
    joined = exp2.merge(
        exp3[["station_id", "time", "y_time", "segment", "horizon", "predicted_volume_exp3", "fold_exp3", "valid_month_exp3"]],
        on=["station_id", "time", "y_time", "segment", "horizon"],
        how="inner",
        validate="one_to_one",
    )

    windows = evaluate_windows(
        joined,
        window_hours=int(args.window_hours),
        top_n=int(args.top_windows_out),
        min_actual_spread=float(args.min_actual_spread),
    )
    if windows.empty:
        raise ValueError("No windows found where Exp03 RMSE improves over Exp02.")
    windows_path = diagnostics_dir / f"{args.prefix}_top_windows_h{args.horizon}_{args.window_hours}h.csv"
    windows.to_csv(windows_path, index=False)

    cases = select_cases(windows)
    figures = []
    for _, case in cases.iterrows():
        figures.append(plot_case(case, joined, output_dir=output_dir, prefix=args.prefix))
    cases = cases.copy()
    cases["figure"] = [str(path) for path in figures]
    cases_path = diagnostics_dir / f"{args.prefix}_selected_cases_h{args.horizon}_{args.window_hours}h.csv"
    cases.to_csv(cases_path, index=False)

    prediction_rows = []
    for _, case in cases.iterrows():
        subset = joined[
            joined["segment"].eq(case["segment"])
            & joined["station_id"].eq(str(case["station_id"]))
            & joined["y_time"].between(pd.Timestamp(case["start_time"]), pd.Timestamp(case["end_time"]))
        ].copy()
        prediction_rows.append(subset)
    prediction_path = diagnostics_dir / f"{args.prefix}_predictions_h{args.horizon}_{args.window_hours}h.csv"
    pd.concat(prediction_rows, ignore_index=True).to_csv(prediction_path, index=False)

    print("Saved artifacts:")
    print(candidate_path.relative_to(PROJECT_ROOT))
    print(windows_path.relative_to(PROJECT_ROOT))
    print(cases_path.relative_to(PROJECT_ROOT))
    print(prediction_path.relative_to(PROJECT_ROOT))
    for figure in figures:
        print(figure.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
