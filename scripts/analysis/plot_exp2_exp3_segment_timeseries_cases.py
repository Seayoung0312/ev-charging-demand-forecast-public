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
            "Select one validation time-series window per volume segment and plot "
            "Exp02 peak-weighted LGBM vs Exp03 segmented LGBM."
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
    parser.add_argument("--output-dir", default="outputs/experiments/03_segmented_lgbm/figures")
    parser.add_argument("--diagnostics-dir", default="outputs/experiments/03_segmented_lgbm/diagnostics")
    parser.add_argument("--prefix", default="lgbm_exp2_exp3_segment_validation")
    return parser.parse_args()


def load_exp2_predictions(path: Path, *, horizon: int) -> pd.DataFrame:
    columns = ["station_id", "time", "y_time", "y", "prediction", "horizon", "fold", "valid_month"]
    df = pd.read_parquet(path, columns=columns, filters=[("horizon", "=", int(horizon))])
    df = df.dropna(subset=["station_id", "time", "y_time", "y", "prediction"]).copy()
    df["station_id"] = df["station_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["y_time"] = pd.to_datetime(df["y_time"], errors="coerce")
    df["horizon"] = pd.to_numeric(df["horizon"], errors="coerce").astype("Int64")
    df = df.rename(columns={"y": "actual_volume", "prediction": "predicted_volume_exp2"})
    return df


def attach_segments(predictions: pd.DataFrame, membership_path: Path, *, segment_column: str) -> pd.DataFrame:
    membership = pd.read_csv(membership_path)
    required = {"station_id", segment_column}
    missing = required - set(membership.columns)
    if missing:
        raise ValueError(f"Membership file is missing columns: {', '.join(sorted(missing))}")
    mapping = membership[["station_id", segment_column]].copy()
    mapping["station_id"] = mapping["station_id"].astype(str)
    out = predictions.merge(mapping, on="station_id", how="left", validate="many_to_one")
    return out.rename(columns={segment_column: "segment"})


def select_high_volatility_windows(
    predictions: pd.DataFrame,
    *,
    segments: list[str],
    window_hours: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for segment in segments:
        seg_df = predictions.loc[predictions["segment"].eq(segment)].copy()
        if seg_df.empty:
            raise ValueError(f"No Exp02 predictions found for segment={segment}")

        best: dict[str, Any] | None = None
        for station_id, group in seg_df.groupby("station_id", sort=False):
            station_df = group.sort_values("y_time").copy()
            station_df = station_df.drop_duplicates(subset=["y_time"], keep="first")
            if len(station_df) < window_hours:
                continue
            rolling_std = station_df["actual_volume"].rolling(window_hours, min_periods=window_hours).std()
            if rolling_std.notna().sum() == 0:
                continue
            end_idx = int(rolling_std.idxmax())
            end_pos = station_df.index.get_loc(end_idx)
            start_pos = end_pos - window_hours + 1
            if start_pos < 0:
                continue
            window = station_df.iloc[start_pos : end_pos + 1].copy()
            if len(window) != window_hours:
                continue
            y_time = window["y_time"].sort_values()
            span_hours = (y_time.iloc[-1] - y_time.iloc[0]).total_seconds() / 3600.0 + 1.0
            if span_hours > window_hours:
                continue
            score = float(window["actual_volume"].std())
            candidate = {
                "segment": segment,
                "segment_slug": slugify(segment),
                "station_id": str(station_id),
                "horizon": int(window["horizon"].iloc[0]),
                "window_hours": int(window_hours),
                "start_time": y_time.iloc[0],
                "end_time": y_time.iloc[-1],
                "n": int(len(window)),
                "actual_mean": float(window["actual_volume"].mean()),
                "actual_std": score,
                "actual_min": float(window["actual_volume"].min()),
                "actual_max": float(window["actual_volume"].max()),
                "actual_spread": float(window["actual_volume"].max() - window["actual_volume"].min()),
            }
            if best is None or candidate["actual_std"] > best["actual_std"]:
                best = candidate
        if best is None:
            raise ValueError(f"No continuous {window_hours}h window found for segment={segment}")
        rows.append(best)
    return pd.DataFrame(rows)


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


def read_station_subset(path: Path, *, columns: list[str], station_ids: set[str]) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=[col for col in columns if col])
    df["station_id"] = df["station_id"].astype(str)
    return df.loc[df["station_id"].isin(station_ids)].copy()


def reconstruct_exp3_predictions_for_cases(exp3_root: Path, cases: pd.DataFrame, *, version: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for _, case in cases.iterrows():
        segment = str(case["segment"])
        segment_slug = str(case["segment_slug"])
        horizon = int(case["horizon"])
        station_ids = {str(case["station_id"])}
        start_time = pd.Timestamp(case["start_time"])
        end_time = pd.Timestamp(case["end_time"])
        exp_dir = exp3_root / f"horizon{horizon}" / f"to_be_lgbm_segment_{segment_slug}_{version}"

        report = json.loads((exp_dir / "report_tuned.json").read_text(encoding="utf-8"))
        cfg = load_yaml(exp_dir / "experiment.yaml")
        feature_cols = list(report["used_feature_columns"])
        needed_columns = []
        for col in [cfg["zone_col"], cfg["time_col"], cfg["target_col"], *feature_cols]:
            if col not in needed_columns:
                needed_columns.append(col)

        fixed_cfg = cfg.get("validation", {}).get("fixed_index", {})
        feature_store = read_station_subset(
            Path(fixed_cfg["feature_store_path"]),
            columns=needed_columns,
            station_ids=station_ids,
        )
        eval_df, available_cols = prepare_supervised(
            feature_store,
            target_col=cfg["target_col"],
            zone_col=cfg["zone_col"],
            time_col=cfg["time_col"],
            horizon=horizon,
            include_current_target=bool(cfg["include_current_target"]),
        )
        missing = [col for col in feature_cols if col not in available_cols]
        if missing:
            raise ValueError(f"{exp_dir} fixed validation feature store is missing: {', '.join(missing)}")

        label_path = str(fixed_cfg.get("label_station_hourly_path", "")).strip()
        if label_path:
            label_df = read_station_subset(
                PROJECT_ROOT / label_path,
                columns=[cfg["zone_col"], cfg["time_col"], cfg["target_col"]],
                station_ids=station_ids,
            )
            raw_labels, _ = prepare_supervised(
                label_df,
                target_col=cfg["target_col"],
                zone_col=cfg["zone_col"],
                time_col=cfg["time_col"],
                horizon=horizon,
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
        eval_df = eval_df.loc[
            eval_df[cfg["zone_col"]].astype(str).isin(station_ids)
            & pd.to_datetime(eval_df["y_time"]).between(start_time, end_time)
        ].copy()
        drop_feature_na = fixed_index_drop_feature_na(cfg)

        case_frames: list[pd.DataFrame] = []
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
            out["segment"] = segment
            out["segment_slug"] = segment_slug
            out["horizon"] = horizon
            case_frames.append(out.rename(columns={cfg["zone_col"]: "station_id", cfg["time_col"]: "time"}))
        if not case_frames:
            raise ValueError(f"No Exp03 predictions reconstructed for {segment} case at {exp_dir}")
        frames.append(pd.concat(case_frames, ignore_index=True))

    pred_df = pd.concat(frames, ignore_index=True)
    pred_df["station_id"] = pred_df["station_id"].astype(str)
    pred_df["time"] = pd.to_datetime(pred_df["time"], errors="coerce")
    pred_df["y_time"] = pd.to_datetime(pred_df["y_time"], errors="coerce")
    return pred_df


def metrics(actual: pd.Series, pred: pd.Series) -> dict[str, float]:
    actual_arr = pd.to_numeric(actual, errors="coerce").to_numpy(dtype=float)
    pred_arr = pd.to_numeric(pred, errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(actual_arr) & np.isfinite(pred_arr)
    if not ok.any():
        return {"rmse": float("nan"), "mae": float("nan"), "bias": float("nan")}
    error = pred_arr[ok] - actual_arr[ok]
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
    }


def plot_case(case: pd.Series, joined: pd.DataFrame, *, output_dir: Path, prefix: str) -> tuple[Path, dict[str, Any]]:
    segment = str(case["segment"])
    segment_slug = str(case["segment_slug"])
    station_id = str(case["station_id"])
    horizon = int(case["horizon"])
    window_hours = int(case["window_hours"])
    start_time = pd.Timestamp(case["start_time"])
    end_time = pd.Timestamp(case["end_time"])
    subset = joined[
        joined["segment"].eq(segment)
        & joined["station_id"].eq(station_id)
        & joined["horizon"].eq(horizon)
        & joined["y_time"].between(start_time, end_time)
    ].sort_values("y_time")
    if subset.empty:
        raise ValueError(f"No joined rows for segment={segment}, station={station_id}")

    m2 = metrics(subset["actual_volume"], subset["predicted_volume_exp2"])
    m3 = metrics(subset["actual_volume"], subset["predicted_volume_exp3"])

    fig, ax = plt.subplots(figsize=(12.8, 4.8), constrained_layout=True)
    sns.lineplot(
        data=subset,
        x="y_time",
        y="actual_volume",
        ax=ax,
        label="actual_volume",
        linewidth=2.2,
        color="#1f2937",
    )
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
        f"{segment} station {station_id}, h={horizon}, window={window_hours}h\n"
        f"{start_time:%Y-%m-%d %H:%M} to {end_time:%Y-%m-%d %H:%M} | "
        f"Exp02 RMSE={m2['rmse']:.2f}, MAE={m2['mae']:.2f}, bias={m2['bias']:.2f} | "
        f"Exp03 RMSE={m3['rmse']:.2f}, MAE={m3['mae']:.2f}, bias={m3['bias']:.2f}"
    )
    ax.set_xlabel("")
    ax.set_ylabel("Volume")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    path = output_dir / f"{prefix}_{segment_slug}_h{horizon}_{window_hours}h_station_{station_id}_timeseries.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "segment": segment,
        "segment_slug": segment_slug,
        "station_id": station_id,
        "horizon": horizon,
        "window_hours": window_hours,
        "start_time": start_time,
        "end_time": end_time,
        "n": int(len(subset)),
        "actual_mean": float(subset["actual_volume"].mean()),
        "actual_std": float(subset["actual_volume"].std()),
        "actual_min": float(subset["actual_volume"].min()),
        "actual_max": float(subset["actual_volume"].max()),
        "actual_spread": float(subset["actual_volume"].max() - subset["actual_volume"].min()),
        "exp2_rmse": m2["rmse"],
        "exp2_mae": m2["mae"],
        "exp2_bias": m2["bias"],
        "exp3_rmse": m3["rmse"],
        "exp3_mae": m3["mae"],
        "exp3_bias": m3["bias"],
        "delta_rmse_exp3_minus_exp2": m3["rmse"] - m2["rmse"],
        "delta_mae_exp3_minus_exp2": m3["mae"] - m2["mae"],
        "figure": str(path),
    }
    return path, summary


def main() -> None:
    args = parse_args()
    output_dir = PROJECT_ROOT / args.output_dir
    diagnostics_dir = PROJECT_ROOT / args.diagnostics_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    exp2 = load_exp2_predictions(PROJECT_ROOT / args.exp2_predictions, horizon=int(args.horizon))
    exp2 = attach_segments(exp2, PROJECT_ROOT / args.membership, segment_column=args.segment_column)
    cases = select_high_volatility_windows(exp2, segments=list(args.segments), window_hours=int(args.window_hours))
    cases_path = diagnostics_dir / f"{args.prefix}_cases_h{args.horizon}_{args.window_hours}h.csv"
    cases.to_csv(cases_path, index=False)

    exp3 = reconstruct_exp3_predictions_for_cases(PROJECT_ROOT / args.exp3_root, cases, version=str(args.version))
    joined = exp2.merge(
        exp3[["station_id", "time", "y_time", "segment", "horizon", "predicted_volume_exp3", "fold_exp3", "valid_month_exp3"]],
        on=["station_id", "time", "y_time", "segment", "horizon"],
        how="inner",
        validate="one_to_one",
    )

    rows: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    figures: list[Path] = []
    for _, case in cases.iterrows():
        subset = joined[
            joined["segment"].eq(case["segment"])
            & joined["station_id"].eq(str(case["station_id"]))
            & joined["y_time"].between(pd.Timestamp(case["start_time"]), pd.Timestamp(case["end_time"]))
        ].copy()
        rows.append(subset)
        figure, summary = plot_case(case, joined, output_dir=output_dir, prefix=args.prefix)
        figures.append(figure)
        summaries.append(summary)

    prediction_path = diagnostics_dir / f"{args.prefix}_predictions_h{args.horizon}_{args.window_hours}h.csv"
    summary_path = diagnostics_dir / f"{args.prefix}_summary_h{args.horizon}_{args.window_hours}h.csv"
    pd.concat(rows, ignore_index=True).to_csv(prediction_path, index=False)
    pd.DataFrame(summaries).to_csv(summary_path, index=False)

    print("Saved artifacts:")
    print(cases_path.relative_to(PROJECT_ROOT))
    print(prediction_path.relative_to(PROJECT_ROOT))
    print(summary_path.relative_to(PROJECT_ROOT))
    for figure in figures:
        print(figure.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
