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
import pyarrow.parquet as pq
import seaborn as sns
from matplotlib import dates as mdates
from matplotlib import pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import load_yaml
from forecasting.data import align_forecast_weather_features, prepare_supervised
from forecasting.fixed_index import finite_prediction_mask, fixed_eval_masks, fixed_index_drop_feature_na
from forecasting.predictions import apply_prediction_bounds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Overlay Exp01 TO-BE LGBM and Exp02 peak-weighted LGBM validation predictions "
            "for selected station time-series cases."
        )
    )
    parser.add_argument(
        "--cases-csv",
        default="outputs/experiments/02_peak_weighted_lgbm/diagnostics/"
        "lgbm_peak_weighted_validation_station_timeseries_cases_h24_48h.csv",
    )
    parser.add_argument(
        "--exp2-predictions",
        default="outputs/experiments/02_peak_weighted_lgbm/predictions/"
        "lgbm_volume_validation_predictions.parquet",
    )
    parser.add_argument(
        "--exp1-exp-dir",
        default="outputs/experiments/01_baseline_matrix/models/volume/horizon24/to_be_lgbm_v1",
    )
    parser.add_argument("--output-dir", default="outputs/experiments/02_peak_weighted_lgbm/figures")
    parser.add_argument("--diagnostics-dir", default="outputs/experiments/02_peak_weighted_lgbm/diagnostics")
    parser.add_argument("--prefix", default="lgbm_exp1_exp2_validation")
    return parser.parse_args()


def read_parquet_station_subset(path: Path, *, columns: list[str], station_ids: set[str]) -> pd.DataFrame:
    available = set(pq.read_schema(path).names)
    read_columns = [col for col in columns if col in available]
    missing_columns = [col for col in columns if col not in available]
    try:
        df = pd.read_parquet(path, columns=read_columns, filters=[("station_id", "in", sorted(station_ids))])
    except Exception:
        df = pd.read_parquet(path, columns=read_columns)
        df["station_id"] = df["station_id"].astype(str)
        df = df.loc[df["station_id"].isin(station_ids)].copy()
    for col in missing_columns:
        # Older Exp01 LGBM artifacts include TO-BE missingness features that are
        # absent from the current regenerated validation feature store.
        if col in {"volume_is_missing", "volume_staleness_hours"}:
            df[col] = 0.0
        else:
            df[col] = np.nan
    return df[columns].copy()


def filter_valid_month(eval_df: pd.DataFrame, *, time_col: str, y_time_col: str, valid_month: str) -> pd.DataFrame:
    period = pd.Period(valid_month, freq="M")
    x_month = eval_df[time_col].dt.to_period("M")
    y_month = eval_df[y_time_col].dt.to_period("M")
    return eval_df.loc[(x_month == period) & (y_month == period)].copy()


def load_fold_model(exp_dir: Path, *, fold: int) -> Any:
    model_path = exp_dir / "models_tuned" / f"lgbm_fold{fold}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing fold model: {model_path}")
    with model_path.open("rb") as f:
        payload = pickle.load(f)
    return payload["model"]


def load_exp1_predictions_for_cases(exp_dir: Path, cases: pd.DataFrame) -> pd.DataFrame:
    report = json.loads((exp_dir / "report_tuned.json").read_text(encoding="utf-8"))
    cfg = load_yaml(exp_dir / "experiment.yaml")
    feature_cols = list(report["used_feature_columns"])
    station_ids = set(cases["station_id"].astype(str))

    needed_columns = []
    for col in [cfg["zone_col"], cfg["time_col"], cfg["target_col"], *feature_cols]:
        if col not in needed_columns:
            needed_columns.append(col)

    fixed_cfg = cfg.get("validation", {}).get("fixed_index", {})
    feature_store_path = PROJECT_ROOT / str(fixed_cfg["feature_store_path"])
    feature_store = read_parquet_station_subset(feature_store_path, columns=needed_columns, station_ids=station_ids)
    feature_store[cfg["zone_col"]] = feature_store[cfg["zone_col"]].astype(str)

    eval_df, available_cols = prepare_supervised(
        feature_store,
        target_col=cfg["target_col"],
        zone_col=cfg["zone_col"],
        time_col=cfg["time_col"],
        horizon=int(cfg["horizon"]),
        include_current_target=bool(cfg["include_current_target"]),
    )
    missing = [col for col in feature_cols if col not in available_cols]
    if missing:
        raise ValueError("Fixed validation feature store is missing selected features: " + ", ".join(missing))

    label_path = str(fixed_cfg.get("label_station_hourly_path", "")).strip()
    if label_path:
        label_columns = [cfg["zone_col"], cfg["time_col"], cfg["target_col"]]
        label_df = read_parquet_station_subset(PROJECT_ROOT / label_path, columns=label_columns, station_ids=station_ids)
        label_df[cfg["zone_col"]] = label_df[cfg["zone_col"]].astype(str)
        raw_labels, _ = prepare_supervised(
            label_df,
            target_col=cfg["target_col"],
            zone_col=cfg["zone_col"],
            time_col=cfg["time_col"],
            horizon=int(cfg["horizon"]),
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

    min_time = pd.to_datetime(cases["start_time"]).min()
    max_time = pd.to_datetime(cases["end_time"]).max()
    eval_df = eval_df.loc[
        eval_df[cfg["zone_col"]].astype(str).isin(station_ids)
        & pd.to_datetime(eval_df["y_time"]).between(min_time, max_time)
    ].copy()

    drop_feature_na = fixed_index_drop_feature_na(cfg)
    frames: list[pd.DataFrame] = []
    for row in report.get("best_fold_reports", []):
        fold = int(row["fold"])
        valid_month = str(row["valid_month"])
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
        out["predicted_volume_exp1"] = np.asarray(pred)[pred_ok]
        out["fold"] = fold
        out["valid_month"] = valid_month
        frames.append(out.rename(columns={cfg["zone_col"]: "station_id", cfg["time_col"]: "time"}))

    if not frames:
        raise ValueError(f"No Exp01 predictions reconstructed from {exp_dir}")
    pred_df = pd.concat(frames, ignore_index=True)
    pred_df["station_id"] = pred_df["station_id"].astype(str)
    pred_df["time"] = pd.to_datetime(pred_df["time"], errors="coerce")
    pred_df["y_time"] = pd.to_datetime(pred_df["y_time"], errors="coerce")
    return pred_df


def load_exp2_predictions(path: Path, cases: pd.DataFrame) -> pd.DataFrame:
    station_ids = set(cases["station_id"].astype(str))
    horizons = sorted(pd.to_numeric(cases["horizon"], errors="coerce").dropna().astype(int).unique())
    columns = ["station_id", "time", "y_time", "y", "prediction", "horizon", "fold", "valid_month"]
    try:
        df = pd.read_parquet(path, columns=columns, filters=[("horizon", "in", horizons)])
    except Exception:
        df = pd.read_parquet(path, columns=columns)
        df = df.loc[df["horizon"].isin(horizons)].copy()
    df["station_id"] = df["station_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["y_time"] = pd.to_datetime(df["y_time"], errors="coerce")
    df = df.loc[df["station_id"].isin(station_ids)].copy()
    return df.rename(columns={"prediction": "predicted_volume_exp2", "y": "actual_volume"})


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


def plot_case(case: pd.Series, data: pd.DataFrame, *, output_dir: Path, prefix: str) -> tuple[Path, dict[str, Any]]:
    station_id = str(case["station_id"])
    start_time = pd.Timestamp(case["start_time"])
    end_time = pd.Timestamp(case["end_time"])
    horizon = int(case["horizon"])
    window_hours = int(case["window_hours"])
    subset = data[
        data["station_id"].eq(station_id)
        & data["y_time"].between(start_time, end_time)
        & data["horizon"].eq(horizon)
    ].sort_values("y_time")
    if subset.empty:
        raise ValueError(f"No joined rows for station={station_id}, {start_time} to {end_time}")

    m1 = metrics(subset["actual_volume"], subset["predicted_volume_exp1"])
    m2 = metrics(subset["actual_volume"], subset["predicted_volume_exp2"])
    case_label = "Low steady" if str(case["case"]) == "low_steady" else "High volatile"

    fig, ax = plt.subplots(figsize=(12.8, 4.8), constrained_layout=True)
    sns.lineplot(data=subset, x="y_time", y="actual_volume", ax=ax, label="actual_volume", linewidth=2.2, color="#1f2937")
    sns.lineplot(
        data=subset,
        x="y_time",
        y="predicted_volume_exp1",
        ax=ax,
        label="predicted_volume_exp1 (Exp01 TO-BE LGBM)",
        linewidth=1.8,
        linestyle="--",
        color="#0072B2",
    )
    sns.lineplot(
        data=subset,
        x="y_time",
        y="predicted_volume_exp2",
        ax=ax,
        label="predicted_volume_exp2 (Exp02 peak-weighted LGBM)",
        linewidth=1.9,
        color="#D55E00",
    )
    ax.set_title(
        f"{case_label} station {station_id}, h={horizon}, window={window_hours}h\n"
        f"{start_time:%Y-%m-%d %H:%M} to {end_time:%Y-%m-%d %H:%M} | "
        f"Exp01 RMSE={m1['rmse']:.2f}, MAE={m1['mae']:.2f}, bias={m1['bias']:.2f} | "
        f"Exp02 RMSE={m2['rmse']:.2f}, MAE={m2['mae']:.2f}, bias={m2['bias']:.2f}"
    )
    ax.set_xlabel("")
    ax.set_ylabel("Volume")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    path = output_dir / f"{prefix}_{case['case']}_h{horizon}_{window_hours}h_station_{station_id}_timeseries.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "case": case["case"],
        "station_id": station_id,
        "horizon": horizon,
        "window_hours": window_hours,
        "start_time": start_time,
        "end_time": end_time,
        "n": int(len(subset)),
        "exp1_rmse": m1["rmse"],
        "exp1_mae": m1["mae"],
        "exp1_bias": m1["bias"],
        "exp2_rmse": m2["rmse"],
        "exp2_mae": m2["mae"],
        "exp2_bias": m2["bias"],
        "figure": str(path),
    }
    return path, summary


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    diagnostics_dir = Path(args.diagnostics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    cases = pd.read_csv(args.cases_csv)
    cases["station_id"] = cases["station_id"].astype(str)
    cases["start_time"] = pd.to_datetime(cases["start_time"], errors="coerce")
    cases["end_time"] = pd.to_datetime(cases["end_time"], errors="coerce")

    exp1 = load_exp1_predictions_for_cases(Path(args.exp1_exp_dir), cases)
    exp2 = load_exp2_predictions(Path(args.exp2_predictions), cases)
    joined = exp2.merge(
        exp1[["station_id", "time", "y_time", "predicted_volume_exp1"]],
        on=["station_id", "time", "y_time"],
        how="left",
        validate="one_to_one",
    )
    joined = joined.sort_values(["station_id", "y_time"]).reset_index(drop=True)

    summaries = []
    artifacts = []
    case_rows = []
    for _, case in cases.iterrows():
        station_id = str(case["station_id"])
        start_time = pd.Timestamp(case["start_time"])
        end_time = pd.Timestamp(case["end_time"])
        horizon = int(case["horizon"])
        subset = joined[
            joined["station_id"].eq(station_id)
            & joined["y_time"].between(start_time, end_time)
            & joined["horizon"].eq(horizon)
        ].copy()
        subset.insert(0, "case", case["case"])
        case_rows.append(subset)
        artifact, summary = plot_case(case, joined, output_dir=output_dir, prefix=args.prefix)
        artifacts.append(artifact)
        summaries.append(summary)

    prediction_path = diagnostics_dir / f"{args.prefix}_station_timeseries_predictions.csv"
    summary_path = diagnostics_dir / f"{args.prefix}_station_timeseries_summary.csv"
    pd.concat(case_rows, ignore_index=True).to_csv(prediction_path, index=False)
    pd.DataFrame(summaries).to_csv(summary_path, index=False)

    print("Saved artifacts:")
    print(prediction_path)
    print(summary_path)
    for artifact in artifacts:
        print(artifact)


if __name__ == "__main__":
    main()
