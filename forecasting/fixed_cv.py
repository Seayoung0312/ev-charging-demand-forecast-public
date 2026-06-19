from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.cv import filter_fold_rows, make_month_folds
from forecasting.fixed_index import (
    finite_prediction_mask,
    fixed_eval_masks,
    fixed_index_drop_feature_na,
    fixed_index_paths,
    load_fixed_eval_dataframe,
)
from forecasting.metrics import regression_metrics, summarize_fold_metrics, tail_guarded_metrics
from forecasting.modeling import create_model_from_cfg
from forecasting.predictions import apply_prediction_bounds
from forecasting.sample_weights import build_sample_weight


def _filter_fixed_valid_month(
    eval_df: pd.DataFrame,
    *,
    time_col: str,
    y_time_col: str,
    valid_month: pd.Period,
) -> pd.DataFrame:
    x_month = eval_df[time_col].dt.to_period("M")
    y_month = eval_df[y_time_col].dt.to_period("M")
    return eval_df.loc[(x_month == valid_month) & (y_month == valid_month)].copy()


def run_tabular_fixed_index_cv(
    *,
    model_df: pd.DataFrame,
    feature_cols: list[str],
    cfg: dict,
    params: dict,
    collect_predictions: bool = False,
) -> tuple[dict, list[dict], list[dict], pd.DataFrame | None]:
    """Run monthly CV with preprocessing-specific train rows and a fixed raw validation index."""
    fixed_eval_df = load_fixed_eval_dataframe(cfg, feature_cols=feature_cols)
    drop_feature_na = fixed_index_drop_feature_na(cfg)
    fixed_feature_store_path, fixed_label_station_hourly_path = fixed_index_paths(cfg)

    folds = make_month_folds(
        fixed_eval_df,
        time_col=cfg["time_col"],
        min_train_months=int(cfg["validation"]["min_train_months"]),
        n_folds=int(cfg["validation"]["n_folds"]),
    )
    if not folds:
        raise ValueError("No fixed-index folds generated. Check fixed validation month coverage.")

    fold_reports: list[dict] = []
    trained_payloads: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    id_cols = [cfg["zone_col"], cfg["time_col"], "y_time"]

    for idx, (train_months, valid_month) in enumerate(folds, start=1):
        fold_train_df, _ = filter_fold_rows(
            model_df,
            time_col=cfg["time_col"],
            y_time_col="y_time",
            train_months=train_months,
            valid_month=valid_month,
        )
        fold_valid_all = _filter_fixed_valid_month(
            fixed_eval_df,
            time_col=cfg["time_col"],
            y_time_col="y_time",
            valid_month=valid_month,
        )
        if fold_train_df.empty or fold_valid_all.empty:
            continue

        target_ok, feature_ok, eval_ok = fixed_eval_masks(
            fold_valid_all,
            feature_cols=feature_cols,
            drop_feature_na=drop_feature_na,
        )
        fold_valid_df = fold_valid_all.loc[eval_ok].copy()
        if fold_valid_df.empty:
            continue

        model = create_model_from_cfg(cfg, params=params)
        sample_weight, sample_weight_report = build_sample_weight(fold_train_df["y"], cfg)
        model.fit(fold_train_df, feature_cols, target_col="y", sample_weight=sample_weight)
        valid_pred = apply_prediction_bounds(model.predict(fold_valid_df, feature_cols), cfg)
        pred_ok = finite_prediction_mask(fold_valid_df["y"], np.asarray(valid_pred))
        if not pred_ok.any():
            continue

        metrics = regression_metrics(
            fold_valid_df.loc[pred_ok, "y"].to_numpy(dtype=float),
            np.asarray(valid_pred)[pred_ok],
        )
        tail_cfg = cfg.get("evaluation", {}).get("tail_guarded_metrics", {})
        if bool(tail_cfg.get("enabled", False)):
            metrics.update(
                tail_guarded_metrics(
                    fold_valid_df.loc[pred_ok, "y"].to_numpy(dtype=float),
                    np.asarray(valid_pred)[pred_ok],
                    top5_weight=float(tail_cfg.get("top5_weight", 0.05)),
                    top1_under_bias_weight=float(tail_cfg.get("top1_under_bias_weight", 0.10)),
                )
            )

        n_index = int(len(fold_valid_all))
        n_target = int(target_ok.sum())
        n_feature = int((target_ok & feature_ok).sum())
        n_pred = int(pred_ok.sum())
        fold_reports.append(
            {
                "fold": idx,
                "train_months": [str(month) for month in train_months],
                "valid_month": str(valid_month),
                "fixed_validation_index": True,
                "n_train": int(len(fold_train_df)),
                "n_valid_index": n_index,
                "n_valid_target": n_target,
                "n_valid_feature_ready": n_feature,
                "n_valid_pred": n_pred,
                "target_coverage": float(n_target / n_index) if n_index else 0.0,
                "feature_coverage": float(n_feature / n_target) if n_target else 0.0,
                "prediction_coverage": float(n_pred / n_target) if n_target else 0.0,
                "drop_feature_na": bool(drop_feature_na),
                "metrics": metrics,
                "sample_weight": sample_weight_report or None,
            }
        )
        trained_payloads.append({"fold": idx, "model": model})

        if collect_predictions:
            pred_df = fold_valid_df.loc[pred_ok, id_cols + ["y"]].copy()
            pred_df["prediction"] = np.asarray(valid_pred)[pred_ok]
            pred_df["residual"] = pred_df["y"] - pred_df["prediction"]
            pred_df["split"] = "valid"
            pred_df["fold"] = idx
            pred_df["valid_month"] = str(valid_month)
            prediction_frames.append(pred_df)

    if not fold_reports:
        raise ValueError("All fixed-index folds were empty after filtering. Check feature coverage and labels.")

    summary = summarize_fold_metrics(fold_reports)
    summary["target_coverage_mean"] = float(np.mean([row["target_coverage"] for row in fold_reports]))
    summary["feature_coverage_mean"] = float(np.mean([row["feature_coverage"] for row in fold_reports]))
    summary["prediction_coverage_mean"] = float(np.mean([row["prediction_coverage"] for row in fold_reports]))

    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else None
    for row in fold_reports:
        row["fixed_feature_store_path"] = fixed_feature_store_path
        row["fixed_label_station_hourly_path"] = fixed_label_station_hourly_path or None
    return summary, fold_reports, trained_payloads, predictions
