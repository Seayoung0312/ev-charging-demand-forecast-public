from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import load_table, load_yaml
from forecasting.data import align_forecast_weather_features, prepare_supervised
from forecasting.metrics import regression_metrics
from forecasting.modeling import create_model_from_cfg, get_model_name
from forecasting.predictions import apply_prediction_bounds


DEFAULT_HORIZONS = [1, 3, 6, 12, 24]


@dataclass(frozen=True)
class TargetSpec:
    target: str
    target_key: str
    exp_root: Path
    version: str
    membership_path: Path
    segment_column: str
    label_station_hourly_path: Path | None
    history_path: Path


TARGET_SPECS = {
    "volume": TargetSpec(
        target="volume",
        target_key="volume",
        exp_root=Path("outputs/experiments/03_segmented_lgbm/volume"),
        version="segmented_v1",
        membership_path=Path("outputs/all_station_best_candidate_membership.csv"),
        segment_column="demand_vol_2x2",
        label_station_hourly_path=Path("data/experiments/feb2023_holdout/test/station_hourly.parquet"),
        history_path=Path("data/experiments/feb2023_holdout/train/to_be/station_hourly.parquet"),
    ),
    "occupancy": TargetSpec(
        target="occupancy_mean_rate",
        target_key="occupancy_mean_rate",
        exp_root=Path("outputs/experiments/03_segmented_lgbm/occupancy_mean_rate"),
        version="occupancy_segmented_v1",
        membership_path=Path("outputs/occupancy_segmentation_membership.csv"),
        segment_column="occ_cv_2x2",
        label_station_hourly_path=None,
        history_path=Path("data/experiments/feb2023_holdout/train/to_be/feature_store.parquet"),
    ),
    "occupancy_mean_rate": TargetSpec(
        target="occupancy_mean_rate",
        target_key="occupancy_mean_rate",
        exp_root=Path("outputs/experiments/03_segmented_lgbm/occupancy_mean_rate"),
        version="occupancy_segmented_v1",
        membership_path=Path("outputs/occupancy_segmentation_membership.csv"),
        segment_column="occ_cv_2x2",
        label_station_hourly_path=None,
        history_path=Path("data/experiments/feb2023_holdout/train/to_be/feature_store.parquet"),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Retrain exp3 segmented LGBM models on all pre-test data and evaluate on the "
            "Feb 2023 test set."
        )
    )
    parser.add_argument("--targets", nargs="+", default=["volume", "occupancy"])
    parser.add_argument("--horizons", type=int, nargs="+", default=DEFAULT_HORIZONS)
    parser.add_argument(
        "--test-feature-store",
        default="data/experiments/feb2023_holdout/test/to_be/feature_store.parquet",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/experiments/final_test/exp03_segmented_lgbm",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def segment_slug(value: str) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def ordered_unique(values: list[str]) -> list[str]:
    seen = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def read_membership(spec: TargetSpec) -> pd.DataFrame:
    path = PROJECT_ROOT / spec.membership_path
    membership = pd.read_csv(path)
    required = {"station_id", spec.segment_column}
    missing = sorted(required - set(membership.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    membership = membership[["station_id", spec.segment_column]].copy()
    membership["station_id"] = pd.to_numeric(membership["station_id"], errors="coerce").astype("Int64")
    membership = membership.dropna(subset=["station_id", spec.segment_column]).copy()
    membership["station_id"] = membership["station_id"].astype(int).astype(str)
    membership["segment"] = membership[spec.segment_column].astype(str)
    membership["segment_slug"] = membership["segment"].map(segment_slug)
    if membership["station_id"].duplicated().any():
        duplicated = membership.loc[membership["station_id"].duplicated(), "station_id"].head(10).tolist()
        raise ValueError(f"Duplicated station_id values in membership: {duplicated}")
    return membership


def experiment_dir(spec: TargetSpec, *, horizon: int, segment_slug_value: str) -> Path:
    return (
        PROJECT_ROOT
        / spec.exp_root
        / f"horizon{int(horizon)}"
        / f"to_be_lgbm_segment_{segment_slug_value}_{spec.version}"
    )


def load_best_params(exp_dir: Path) -> dict[str, Any]:
    path = exp_dir / "best_params.json"
    if not path.exists():
        raise FileNotFoundError(f"best_params.json not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_used_feature_columns(exp_dir: Path, cfg: dict) -> list[str]:
    report_path = exp_dir / "report_tuned.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        cols = report.get("used_feature_columns") or []
        if cols:
            return [str(col) for col in cols]
    cols = cfg.get("selected_feature_columns") or []
    if not cols:
        raise ValueError(f"No selected feature columns found for {exp_dir}")
    return [str(col) for col in cols]


def read_feature_store_subset(path: str | Path, *, cfg: dict, feature_cols: list[str]) -> pd.DataFrame:
    required = ordered_unique([cfg["zone_col"], cfg["time_col"], cfg["target_col"], *feature_cols])
    return load_table_columns(path, columns=required)


def load_table_columns(path: str | Path, *, columns: list[str]) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        try:
            return pd.read_parquet(p, columns=columns)
        except Exception as exc:
            import pyarrow.parquet as pq

            available = set(pq.read_schema(p).names)
            missing = [col for col in columns if col not in available]
            if not missing:
                raise
            unsupported = [col for col in missing if not is_optional_missing_indicator(col)]
            if unsupported:
                raise ValueError(f"{p} is missing required columns: {unsupported}") from exc
            df = pd.read_parquet(p, columns=[col for col in columns if col in available])
            for col in missing:
                df[col] = 0
            return df[columns]
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        missing = [col for col in columns if col not in df.columns]
        unsupported = [col for col in missing if not is_optional_missing_indicator(col)]
        if unsupported:
            raise ValueError(f"{p} is missing required columns: {unsupported}")
        for col in missing:
            df[col] = 0
        return df[columns]
    raise ValueError(f"Unsupported file extension: {p.suffix}")


def is_optional_missing_indicator(column: str) -> bool:
    return (
        column.endswith("_is_missing")
        or column.endswith("_staleness_hours")
        or column.endswith("_impute_method_code")
    )


def build_model_frame_from_feature_store(
    feature_store: pd.DataFrame,
    *,
    cfg: dict,
    feature_cols: list[str],
    label_station_hourly_path: Path | None,
) -> pd.DataFrame:
    df = feature_store.copy()
    df[cfg["zone_col"]] = df[cfg["zone_col"]].astype(str)
    model_df, available_cols = prepare_supervised(
        df,
        target_col=cfg["target_col"],
        zone_col=cfg["zone_col"],
        time_col=cfg["time_col"],
        horizon=int(cfg["horizon"]),
        include_current_target=bool(cfg["include_current_target"]),
    )
    missing = [col for col in feature_cols if col not in available_cols]
    if missing:
        raise ValueError("Feature store is missing selected features: " + ", ".join(missing))

    if label_station_hourly_path is not None:
        raw_labels = load_raw_label_dataframe(cfg, label_station_hourly_path=label_station_hourly_path)
        model_df = model_df.drop(columns=["y", "y_time"]).merge(
            raw_labels,
            on=[cfg["zone_col"], cfg["time_col"]],
            how="left",
            validate="one_to_one",
        )
        model_df = model_df.rename(columns={"raw_y": "y", "raw_y_time": "y_time"})

    model_df = align_forecast_weather_features(model_df, cfg)
    keep_cols = ordered_unique([cfg["zone_col"], cfg["time_col"], "y", "y_time", *feature_cols])
    model_df = model_df[keep_cols].copy()
    drop_feature_na = bool(cfg.get("drop_feature_na", False))
    required = ["y", "y_time"] + (feature_cols if drop_feature_na else [])
    return model_df.dropna(subset=required).copy()


def load_raw_label_dataframe(cfg: dict, *, label_station_hourly_path: Path) -> pd.DataFrame:
    label_df = load_table_columns(
        label_station_hourly_path,
        columns=[cfg["zone_col"], cfg["time_col"], cfg["target_col"]],
    )
    label_df[cfg["zone_col"]] = label_df[cfg["zone_col"]].astype(str)
    label_df, _ = prepare_supervised(
        label_df,
        target_col=cfg["target_col"],
        zone_col=cfg["zone_col"],
        time_col=cfg["time_col"],
        horizon=int(cfg["horizon"]),
        include_current_target=False,
    )
    return label_df[[cfg["zone_col"], cfg["time_col"], "y", "y_time"]].rename(
        columns={"y": "raw_y", "y_time": "raw_y_time"}
    )


def load_history_baselines(spec: TargetSpec) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    history = load_table_columns(PROJECT_ROOT / spec.history_path, columns=["station_id", "time", spec.target])
    history = history.rename(columns={spec.target: "target"}).copy()
    history["station_id"] = history["station_id"].astype(str)
    history["time"] = pd.to_datetime(history["time"], errors="coerce")
    history["target"] = pd.to_numeric(history["target"], errors="coerce")
    history = history.dropna(subset=["station_id", "time", "target"]).copy()
    history["hour"] = history["time"].dt.hour.astype(int)

    station_hour = (
        history.groupby(["station_id", "hour"], as_index=False)["target"]
        .mean()
        .rename(columns={"target": "station_hour_mean_prediction"})
    )
    global_hour = (
        history.groupby("hour", as_index=False)["target"]
        .mean()
        .rename(columns={"target": "global_hour_mean_prediction"})
    )
    global_mean = float(history["target"].mean())
    return station_hour, global_hour, global_mean


def add_hourly_baselines(
    pred_df: pd.DataFrame,
    *,
    station_hour: pd.DataFrame,
    global_hour: pd.DataFrame,
    global_mean: float,
) -> pd.DataFrame:
    out = pred_df.copy()
    out["y_hour"] = pd.to_datetime(out["y_time"], errors="coerce").dt.hour.astype("Int64")
    out = out.merge(
        station_hour,
        left_on=["station_id", "y_hour"],
        right_on=["station_id", "hour"],
        how="left",
    ).drop(columns=["hour"])
    out = out.merge(
        global_hour,
        left_on="y_hour",
        right_on="hour",
        how="left",
    ).drop(columns=["hour"])
    out["global_hour_mean_prediction"] = out["global_hour_mean_prediction"].fillna(global_mean)
    out["station_hour_mean_prediction"] = out["station_hour_mean_prediction"].fillna(
        out["global_hour_mean_prediction"]
    )
    return out


def metrics_row(
    df: pd.DataFrame,
    *,
    target: str,
    horizon: int,
    model: str,
    prediction_col: str,
    segment: str | None = None,
) -> dict[str, Any]:
    mask = np.isfinite(pd.to_numeric(df["y"], errors="coerce").to_numpy(dtype=float)) & np.isfinite(
        pd.to_numeric(df[prediction_col], errors="coerce").to_numpy(dtype=float)
    )
    row: dict[str, Any] = {
        "target": target,
        "horizon": int(horizon),
        "model": model,
        "n": int(mask.sum()),
    }
    if segment is not None:
        row["segment"] = segment
    if not bool(mask.any()):
        row.update(
            {
                "mse": float("nan"),
                "rmse": float("nan"),
                "mae": float("nan"),
                "bias": float("nan"),
                "underprediction_rate": float("nan"),
                "mean_y": float("nan"),
                "mean_prediction": float("nan"),
            }
        )
        return row
    y = df.loc[mask, "y"].to_numpy(dtype=float)
    pred = df.loc[mask, prediction_col].to_numpy(dtype=float)
    metrics = regression_metrics(y, pred)
    row.update(metrics)
    row["mean_y"] = float(np.mean(y))
    row["mean_prediction"] = float(np.mean(pred))
    return row


def write_markdown_summary(overall: pd.DataFrame, segment_metrics: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "# Final Test Results - Exp03 Segmented LGBM",
        "",
        "Test split: `data/experiments/feb2023_holdout/test`",
        "",
        "Training data for final models: all available pre-test TO-BE data (`2022-09-01` to `2023-01-31`).",
        "",
        "Baselines:",
        "",
        "- `station_hour_mean`: historical pre-test mean by `station_id` and target hour-of-day, with global-hour fallback.",
        "- `global_hour_mean`: historical pre-test mean by target hour-of-day across all stations.",
        "",
        "## Overall Metrics",
        "",
        dataframe_to_markdown(overall),
        "",
        "## Segment Metrics",
        "",
        dataframe_to_markdown(segment_metrics),
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    columns = [str(col) for col in df.columns]

    def format_value(value: Any) -> str:
        if pd.isna(value):
            return "-"
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.6f}"
        return str(value)

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(format_value(row[col]) for col in df.columns) + " |")
    return "\n".join(lines)


def run_target(
    *,
    spec: TargetSpec,
    horizons: list[int],
    test_feature_store: Path,
    output_dir: Path,
    overwrite: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[Path]]:
    membership = read_membership(spec)
    station_hour, global_hour, global_mean = load_history_baselines(spec)

    overall_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    prediction_paths: list[Path] = []

    for horizon in horizons:
        horizon_predictions: list[pd.DataFrame] = []
        for _, segment_info in membership[["segment", "segment_slug"]].drop_duplicates().sort_values("segment_slug").iterrows():
            segment = str(segment_info["segment"])
            seg_slug = str(segment_info["segment_slug"])
            station_ids = set(membership.loc[membership["segment"] == segment, "station_id"].astype(str))
            exp_dir = experiment_dir(spec, horizon=horizon, segment_slug_value=seg_slug)
            cfg_path = exp_dir / "experiment.yaml"
            if not cfg_path.exists():
                raise FileNotFoundError(f"experiment.yaml not found: {cfg_path}")

            cfg = load_yaml(cfg_path)
            cfg["horizon"] = int(horizon)
            best_params = load_best_params(exp_dir)
            feature_cols = load_used_feature_columns(exp_dir, cfg)

            model_out_dir = output_dir / spec.target_key / f"horizon{horizon}" / seg_slug
            model_out_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_out_dir / "lgbm_final.pkl"
            pred_path = model_out_dir / "test_predictions.parquet"
            report_path = model_out_dir / "test_report.json"
            if pred_path.exists() and report_path.exists() and model_path.exists() and not overwrite:
                pred_df = pd.read_parquet(pred_path)
                horizon_predictions.append(pred_df)
                existing_report = json.loads(report_path.read_text(encoding="utf-8"))
                status_rows.append(
                    {
                        "target": spec.target,
                        "horizon": horizon,
                        "segment": segment,
                        "segment_slug": seg_slug,
                        "status": "skipped_existing",
                        "train_rows": existing_report.get("train_rows"),
                        "test_rows": existing_report.get("test_rows"),
                        "n_features": existing_report.get("n_features"),
                        "prediction_path": str(pred_path.relative_to(PROJECT_ROOT)),
                        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
                    }
                )
                continue

            train_store = read_feature_store_subset(cfg["feature_store"]["out_path"], cfg=cfg, feature_cols=feature_cols)
            train_df = build_model_frame_from_feature_store(
                train_store,
                cfg=cfg,
                feature_cols=feature_cols,
                label_station_hourly_path=None,
            )

            test_store = read_feature_store_subset(test_feature_store, cfg=cfg, feature_cols=feature_cols)
            test_store[cfg["zone_col"]] = test_store[cfg["zone_col"]].astype(str)
            test_store = test_store.loc[test_store[cfg["zone_col"]].isin(station_ids)].copy()
            test_df = build_model_frame_from_feature_store(
                test_store,
                cfg=cfg,
                feature_cols=feature_cols,
                label_station_hourly_path=spec.label_station_hourly_path,
            )

            model = create_model_from_cfg(cfg, params=best_params)
            model.fit(train_df, feature_cols, target_col="y")
            pred = apply_prediction_bounds(model.predict(test_df, feature_cols), cfg)

            id_cols = [cfg["zone_col"], cfg["time_col"], "y_time"]
            pred_df = test_df[id_cols + ["y"]].copy()
            pred_df = pred_df.rename(columns={cfg["zone_col"]: "station_id", cfg["time_col"]: "time"})
            pred_df["target"] = spec.target
            pred_df["horizon"] = int(horizon)
            pred_df["segment"] = segment
            pred_df["segment_slug"] = seg_slug
            pred_df["segmented_lgbm_prediction"] = pred
            pred_df = add_hourly_baselines(
                pred_df,
                station_hour=station_hour,
                global_hour=global_hour,
                global_mean=global_mean,
            )
            pred_df["segmented_lgbm_residual"] = pred_df["y"] - pred_df["segmented_lgbm_prediction"]
            pred_df["station_hour_mean_residual"] = pred_df["y"] - pred_df["station_hour_mean_prediction"]
            pred_df["global_hour_mean_residual"] = pred_df["y"] - pred_df["global_hour_mean_prediction"]

            pred_df.to_parquet(pred_path, index=False)
            with model_path.open("wb") as f:
                pickle.dump(
                    {
                        "model": model,
                        "feature_cols": feature_cols,
                        "best_params": best_params,
                        "config": cfg,
                        "target": spec.target,
                        "horizon": int(horizon),
                        "segment": segment,
                        "segment_slug": seg_slug,
                        "train_rows": int(len(train_df)),
                        "test_rows": int(len(test_df)),
                    },
                    f,
                )

            report = {
                "target": spec.target,
                "horizon": int(horizon),
                "segment": segment,
                "segment_slug": seg_slug,
                "source_exp3_dir": str(exp_dir.relative_to(PROJECT_ROOT)),
                "train_feature_store": str(cfg["feature_store"]["out_path"]),
                "test_feature_store": str(test_feature_store.relative_to(PROJECT_ROOT)),
                "test_label_station_hourly": (
                    str(spec.label_station_hourly_path) if spec.label_station_hourly_path is not None else None
                ),
                "best_params": best_params,
                "n_features": int(len(feature_cols)),
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "model_name": get_model_name(cfg).lower(),
                "prediction_clip": cfg.get("prediction_clip") or cfg.get("target_bounds") or None,
                "metrics": {
                    "segmented_lgbm": metrics_row(
                        pred_df,
                        target=spec.target,
                        horizon=horizon,
                        model="segmented_lgbm",
                        prediction_col="segmented_lgbm_prediction",
                    ),
                    "station_hour_mean": metrics_row(
                        pred_df,
                        target=spec.target,
                        horizon=horizon,
                        model="station_hour_mean",
                        prediction_col="station_hour_mean_prediction",
                    ),
                    "global_hour_mean": metrics_row(
                        pred_df,
                        target=spec.target,
                        horizon=horizon,
                        model="global_hour_mean",
                        prediction_col="global_hour_mean_prediction",
                    ),
                },
                "paths": {
                    "model": str(model_path.relative_to(PROJECT_ROOT)),
                    "predictions": str(pred_path.relative_to(PROJECT_ROOT)),
                },
            }
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

            horizon_predictions.append(pred_df)
            status_rows.append(
                {
                    "target": spec.target,
                    "horizon": horizon,
                    "segment": segment,
                    "segment_slug": seg_slug,
                    "status": "completed",
                    "train_rows": int(len(train_df)),
                    "test_rows": int(len(test_df)),
                    "n_features": int(len(feature_cols)),
                    "prediction_path": str(pred_path.relative_to(PROJECT_ROOT)),
                    "model_path": str(model_path.relative_to(PROJECT_ROOT)),
                }
            )
            print(
                f"completed target={spec.target} h={horizon} segment={segment} "
                f"train_rows={len(train_df)} test_rows={len(test_df)}",
                flush=True,
            )

        if not horizon_predictions:
            continue

        horizon_pred = pd.concat(horizon_predictions, ignore_index=True)
        canonical_pred_path = output_dir / "predictions" / f"{spec.target_key}_h{horizon}_test_predictions.parquet"
        canonical_pred_path.parent.mkdir(parents=True, exist_ok=True)
        horizon_pred.to_parquet(canonical_pred_path, index=False)
        prediction_paths.append(canonical_pred_path)

        for model, prediction_col in [
            ("segmented_lgbm", "segmented_lgbm_prediction"),
            ("station_hour_mean", "station_hour_mean_prediction"),
            ("global_hour_mean", "global_hour_mean_prediction"),
        ]:
            overall_rows.append(
                metrics_row(
                    horizon_pred,
                    target=spec.target,
                    horizon=horizon,
                    model=model,
                    prediction_col=prediction_col,
                )
            )
            for segment, segment_df in horizon_pred.groupby("segment", sort=True):
                segment_rows.append(
                    metrics_row(
                        segment_df,
                        target=spec.target,
                        horizon=horizon,
                        model=model,
                        prediction_col=prediction_col,
                        segment=str(segment),
                    )
                )

    return overall_rows, segment_rows, status_rows, prediction_paths


def main() -> int:
    args = parse_args()
    targets = []
    for target in args.targets:
        key = str(target).strip()
        if key not in TARGET_SPECS:
            raise ValueError(f"Unknown target '{target}'. Available: {sorted(TARGET_SPECS)}")
        spec = TARGET_SPECS[key]
        if spec.target_key not in {existing.target_key for existing in targets}:
            targets.append(spec)

    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    test_feature_store = PROJECT_ROOT / args.test_feature_store

    all_overall: list[dict[str, Any]] = []
    all_segment: list[dict[str, Any]] = []
    all_status: list[dict[str, Any]] = []
    all_prediction_paths: list[Path] = []

    for spec in targets:
        print(f"\n=== Final test target={spec.target} ===", flush=True)
        overall, segment, status, prediction_paths = run_target(
            spec=spec,
            horizons=[int(h) for h in args.horizons],
            test_feature_store=test_feature_store,
            output_dir=output_dir,
            overwrite=bool(args.overwrite),
        )
        all_overall.extend(overall)
        all_segment.extend(segment)
        all_status.extend(status)
        all_prediction_paths.extend(prediction_paths)

    overall_df = pd.DataFrame(all_overall)
    segment_df = pd.DataFrame(all_segment)
    status_df = pd.DataFrame(all_status)

    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    overall_path = metrics_dir / "overall_metrics.csv"
    segment_path = metrics_dir / "segment_metrics.csv"
    status_path = output_dir / "status.csv"
    overall_df.to_csv(overall_path, index=False)
    segment_df.to_csv(segment_path, index=False)
    status_df.to_csv(status_path, index=False)

    summary_path = output_dir / "FINAL_TEST_EXP03_SEGMENTED_RESULTS.md"
    try:
        write_markdown_summary(overall_df, segment_df, summary_path)
    except ImportError:
        lines = [
            "# Final Test Results - Exp03 Segmented LGBM",
            "",
            f"- Overall metrics: `{overall_path.relative_to(PROJECT_ROOT)}`",
            f"- Segment metrics: `{segment_path.relative_to(PROJECT_ROOT)}`",
            f"- Status: `{status_path.relative_to(PROJECT_ROOT)}`",
        ]
        summary_path.write_text("\n".join(lines), encoding="utf-8")

    manifest = {
        "test_feature_store": str(test_feature_store.relative_to(PROJECT_ROOT)),
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "targets": [spec.target for spec in targets],
        "horizons": [int(h) for h in args.horizons],
        "overall_metrics": str(overall_path.relative_to(PROJECT_ROOT)),
        "segment_metrics": str(segment_path.relative_to(PROJECT_ROOT)),
        "status": str(status_path.relative_to(PROJECT_ROOT)),
        "summary": str(summary_path.relative_to(PROJECT_ROOT)),
        "prediction_files": [str(path.relative_to(PROJECT_ROOT)) for path in all_prediction_paths],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Saved overall metrics: {overall_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved segment metrics: {segment_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved status: {status_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved summary: {summary_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
