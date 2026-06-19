from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import load_table, load_yaml
from forecasting.data import align_forecast_weather_features, prepare_supervised, resolve_feature_columns
from forecasting.metrics import regression_metrics
from forecasting.modeling import create_model_from_cfg, get_model_family, get_model_name
from forecasting.predictions import apply_prediction_bounds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train final tuned model and evaluate it on a holdout feature store.")
    parser.add_argument("--experiment-dir", required=True, help="Tuned experiment directory under outputs/experiments.")
    parser.add_argument(
        "--test-feature-store",
        default="",
        help=(
            "Holdout feature_store.parquet used for test evaluation. "
            "Defaults to test/as_is or test/to_be based on the train feature-store path."
        ),
    )
    parser.add_argument(
        "--test-label-station-hourly",
        default="data/experiments/feb2023_holdout/test/station_hourly.parquet",
        help=(
            "Raw holdout station_hourly.parquet used to build evaluation labels. "
            "Pass an empty string to use labels from --test-feature-store."
        ),
    )
    parser.add_argument("--prediction-name", default="test_predictions.parquet")
    parser.add_argument("--report-name", default="test_report.json")
    parser.add_argument("--model-name", default="", help="Optional final model pickle filename.")
    return parser.parse_args()


def default_test_feature_store(cfg: dict) -> str:
    train_path = str(cfg.get("feature_store", {}).get("out_path", ""))
    if "/train/to_be/" in train_path:
        return "data/experiments/feb2023_holdout/test/to_be/feature_store.parquet"
    return "data/experiments/feb2023_holdout/test/as_is/feature_store.parquet"


def load_best_params(exp_dir: Path) -> dict:
    path = exp_dir / "best_params.json"
    if not path.exists():
        raise FileNotFoundError(f"best_params.json not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_train_dataframe(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    feature_store = load_table(cfg["feature_store"]["out_path"])
    model_df, feature_cols = prepare_supervised(
        feature_store,
        target_col=cfg["target_col"],
        zone_col=cfg["zone_col"],
        time_col=cfg["time_col"],
        horizon=int(cfg["horizon"]),
        include_current_target=bool(cfg["include_current_target"]),
    )
    model_df = align_forecast_weather_features(model_df, cfg)
    feature_cols = resolve_feature_columns(cfg, feature_cols)
    drop_feature_na = bool(cfg.get("drop_feature_na", False))
    required_cols = ["y", "y_time"] + (feature_cols if drop_feature_na else [])
    model_df = model_df.dropna(subset=required_cols).copy()
    return model_df, feature_cols


def load_raw_label_dataframe(cfg: dict, *, label_station_hourly: str) -> pd.DataFrame:
    label_df = load_table(label_station_hourly)
    required = {cfg["zone_col"], cfg["time_col"], cfg["target_col"]}
    missing = sorted(required - set(label_df.columns))
    if missing:
        raise ValueError(f"Test label station_hourly is missing columns: {missing}")

    label_df = label_df[[cfg["zone_col"], cfg["time_col"], cfg["target_col"]]].copy()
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


def load_test_dataframe(
    cfg: dict,
    *,
    test_feature_store: str,
    test_label_station_hourly: str,
    feature_cols: list[str],
) -> pd.DataFrame:
    feature_store = load_table(test_feature_store)
    feature_store[cfg["zone_col"]] = feature_store[cfg["zone_col"]].astype(str)
    test_df, available_cols = prepare_supervised(
        feature_store,
        target_col=cfg["target_col"],
        zone_col=cfg["zone_col"],
        time_col=cfg["time_col"],
        horizon=int(cfg["horizon"]),
        include_current_target=bool(cfg["include_current_target"]),
    )
    missing = [c for c in feature_cols if c not in available_cols]
    if missing:
        raise ValueError("Test feature store is missing selected features: " + ", ".join(missing))

    if test_label_station_hourly:
        raw_labels = load_raw_label_dataframe(cfg, label_station_hourly=test_label_station_hourly)
        test_df = test_df.drop(columns=["y", "y_time"]).merge(
            raw_labels,
            on=[cfg["zone_col"], cfg["time_col"]],
            how="left",
            validate="one_to_one",
        )
        test_df = test_df.rename(columns={"raw_y": "y", "raw_y_time": "y_time"})

    test_df = align_forecast_weather_features(test_df, cfg)
    drop_feature_na = bool(cfg.get("drop_feature_na", False))
    required_cols = ["y", "y_time"] + (feature_cols if drop_feature_na else [])
    return test_df.dropna(subset=required_cols).copy()


def main() -> None:
    args = parse_args()
    exp_dir = Path(args.experiment_dir)
    cfg_path = exp_dir / "experiment.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"experiment.yaml not found: {cfg_path}")

    cfg = load_yaml(cfg_path)
    if get_model_family(cfg) != "tabular":
        raise ValueError("This evaluator currently supports tabular tuned models only.")

    best_params = load_best_params(exp_dir)
    train_df, feature_cols = load_train_dataframe(cfg)
    test_feature_store = args.test_feature_store or default_test_feature_store(cfg)
    test_df = load_test_dataframe(
        cfg,
        test_feature_store=test_feature_store,
        test_label_station_hourly=args.test_label_station_hourly,
        feature_cols=feature_cols,
    )

    model = create_model_from_cfg(cfg, params=best_params)
    model.fit(train_df, feature_cols, target_col="y")
    pred = apply_prediction_bounds(model.predict(test_df, feature_cols), cfg)
    metrics = regression_metrics(test_df["y"].values, pred)

    model_key = get_model_name(cfg).lower()
    model_path = exp_dir / (args.model_name or f"{model_key}_final.pkl")
    with model_path.open("wb") as f:
        pickle.dump(
            {
                "model": model,
                "feature_cols": feature_cols,
                "best_params": best_params,
                "config": cfg,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
            },
            f,
        )

    id_cols = [cfg["zone_col"], cfg["time_col"], "y_time"]
    pred_df = test_df[id_cols + ["y"]].copy()
    pred_df["prediction"] = pred
    pred_df["residual"] = pred_df["y"] - pred_df["prediction"]
    pred_path = exp_dir / args.prediction_name
    pred_df.to_parquet(pred_path, index=False)

    report = {
        "experiment_name": cfg["experiment_name"],
        "model_name": model_key,
        "train_feature_store": cfg["feature_store"]["out_path"],
        "test_feature_store": test_feature_store,
        "test_label_station_hourly": args.test_label_station_hourly or None,
        "best_params": best_params,
        "drop_feature_na": bool(cfg.get("drop_feature_na", False)),
        "prediction_clip": cfg.get("prediction_clip") or cfg.get("target_bounds") or None,
        "n_features": int(len(feature_cols)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_time_start": str(test_df[cfg["time_col"]].min()),
        "test_time_end": str(test_df[cfg["time_col"]].max()),
        "metrics": metrics,
        "paths": {
            "final_model": str(model_path),
            "predictions": str(pred_path),
        },
    }
    report_path = exp_dir / args.report_name
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved final model: {model_path}")
    print(f"Saved test predictions: {pred_path}")
    print(f"Saved test report: {report_path}")
    print(f"test metrics: {metrics}")


if __name__ == "__main__":
    main()
