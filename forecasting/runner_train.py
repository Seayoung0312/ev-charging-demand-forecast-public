from __future__ import annotations

import json
import pickle

import pandas as pd

from forecasting.config import ensure_new_experiment_dir
from forecasting.cv import filter_fold_rows, make_month_folds
from forecasting.data import load_model_dataframe
from forecasting.fixed_cv import run_tabular_fixed_index_cv
from forecasting.fixed_index import fixed_index_enabled
from forecasting.metrics import regression_metrics, summarize_fold_metrics, tail_guarded_metrics
from forecasting.modeling import create_model_from_cfg, get_model_family, get_model_name, get_model_params
from forecasting.predictions import apply_prediction_bounds
from forecasting.sample_weights import build_sample_weight


def _run_fold_tabular(
    *,
    cfg: dict,
    feature_cols: list[str],
    fold_train_df: pd.DataFrame,
    fold_valid_df: pd.DataFrame,
    params: dict,
):
    """Train/predict one fold for tabular models."""
    model = create_model_from_cfg(cfg, params=params)
    sample_weight, sample_weight_report = build_sample_weight(fold_train_df["y"], cfg)
    model.fit(fold_train_df, feature_cols, target_col="y", sample_weight=sample_weight)
    train_pred = apply_prediction_bounds(model.predict(fold_train_df, feature_cols), cfg)
    valid_pred = apply_prediction_bounds(model.predict(fold_valid_df, feature_cols), cfg)
    metrics = regression_metrics(fold_valid_df["y"].values, valid_pred)
    tail_cfg = cfg.get("evaluation", {}).get("tail_guarded_metrics", {})
    if bool(tail_cfg.get("enabled", False)):
        metrics.update(
            tail_guarded_metrics(
                fold_valid_df["y"].values,
                valid_pred,
                top5_weight=float(tail_cfg.get("top5_weight", 0.05)),
                top1_under_bias_weight=float(tail_cfg.get("top1_under_bias_weight", 0.10)),
            )
        )
    return model, train_pred, valid_pred, metrics, sample_weight_report


def _run_fold_sequence(
    *,
    cfg: dict,
    fold_train_df: pd.DataFrame,
    fold_valid_df: pd.DataFrame,
    params: dict,
):
    """Train/predict one fold for sequence models."""
    from models.dl.registry import create_sequence_model

    model = create_sequence_model(model_name=get_model_name(cfg), model_params=params)
    model.fit_fold(fold_train_df, fold_valid_df, cfg=cfg, params=params)
    train_pred = model.predict_fold(fold_train_df, cfg=cfg)
    valid_pred = model.predict_fold(fold_valid_df, cfg=cfg)
    train_pred = apply_prediction_bounds(train_pred, cfg)
    valid_pred = apply_prediction_bounds(valid_pred, cfg)
    metrics = regression_metrics(fold_valid_df["y"].values, valid_pred)
    return model, train_pred, valid_pred, metrics


def run_train(*, cfg: dict) -> dict:
    """Run one training experiment and save models, report, and predictions."""
    family = get_model_family(cfg)

    exp_dir = ensure_new_experiment_dir(cfg)
    model_df, feature_cols = load_model_dataframe(cfg)
    models_dir = exp_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_name = get_model_name(cfg)
    model_params = get_model_params(cfg)

    if family == "tabular" and fixed_index_enabled(cfg):
        summary, fold_reports, payloads, predictions = run_tabular_fixed_index_cv(
            model_df=model_df,
            feature_cols=feature_cols,
            cfg=cfg,
            params=model_params,
            collect_predictions=True,
        )
        for payload in payloads:
            model_path = models_dir / f"{model_name}_fold{payload['fold']}.pkl"
            with model_path.open("wb") as f:
                pickle.dump(
                    {
                        "model": payload["model"],
                        "fold": payload["fold"],
                        "config": cfg,
                        "feature_cols": feature_cols,
                    },
                    f,
                )
            for report in fold_reports:
                if report["fold"] == payload["fold"]:
                    report["model_path"] = str(model_path)

        if predictions is not None:
            pred_path = exp_dir / "predictions_fixed_validation.parquet"
            predictions.to_parquet(pred_path, index=False)
            print(f"Saved fixed-validation predictions: {pred_path}")

        report_path = exp_dir / "report.json"
        report_path.write_text(
            json.dumps(
                {
                    "experiment_name": cfg["experiment_name"],
                    "model_name": model_name,
                    "model_family": family,
                    "model_params": model_params,
                    "fixed_validation_index": True,
                    "summary": summary,
                    "used_feature_columns": feature_cols,
                    "folds": fold_reports,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        print(f"Saved experiment config: {exp_dir / 'experiment.yaml'}")
        print(f"Saved fold models: {models_dir}")
        print(f"Saved report: {report_path}")
        print(f"summary: {summary}")
        return summary

    folds = make_month_folds(
        model_df,
        time_col=cfg["time_col"],
        min_train_months=int(cfg["validation"]["min_train_months"]),
        n_folds=int(cfg["validation"]["n_folds"]),
    )
    if not folds:
        raise ValueError("No folds generated. Check month coverage or validation settings.")

    fold_reports: list[dict] = []
    last_train_pred = None
    last_valid_pred = None
    id_cols = [cfg["zone_col"], cfg["time_col"]]

    for idx, (train_months, valid_month) in enumerate(folds, start=1):
        fold_train_df, fold_valid_df = filter_fold_rows(
            model_df,
            time_col=cfg["time_col"],
            y_time_col="y_time",
            train_months=train_months,
            valid_month=valid_month,
        )
        if fold_train_df.empty or fold_valid_df.empty:
            continue

        if family == "tabular":
            model, train_pred, valid_pred, metrics, sample_weight_report = _run_fold_tabular(
                cfg=cfg,
                feature_cols=feature_cols,
                fold_train_df=fold_train_df,
                fold_valid_df=fold_valid_df,
                params=model_params,
            )
        elif family == "sequence":
            model, train_pred, valid_pred, metrics = _run_fold_sequence(
                cfg=cfg,
                fold_train_df=fold_train_df,
                fold_valid_df=fold_valid_df,
                params=model_params,
            )
            sample_weight_report = {}
        else:
            raise ValueError(f"Unsupported model.family: {family}")

        last_train_pred = fold_train_df[id_cols + ["y"]].assign(
            prediction=train_pred,
            split="train",
            fold=idx,
        )
        last_train_pred["residual"] = last_train_pred["y"] - last_train_pred["prediction"]

        last_valid_pred = fold_valid_df[id_cols + ["y"]].assign(
            prediction=valid_pred,
            split="valid",
            fold=idx,
        )
        last_valid_pred["residual"] = last_valid_pred["y"] - last_valid_pred["prediction"]

        model_path = models_dir / f"{model_name}_fold{idx}.pkl"
        payload = {"model": model, "fold": idx, "config": cfg}
        if family == "tabular":
            payload["feature_cols"] = feature_cols

        with model_path.open("wb") as f:
            pickle.dump(payload, f)

        fold_reports.append(
            {
                "fold": idx,
                "train_months": [str(m) for m in train_months],
                "valid_month": str(valid_month),
                "n_train": int(len(fold_train_df)),
                "n_valid": int(len(fold_valid_df)),
                "n_features": int(len(feature_cols)),
                "metrics": metrics,
                "sample_weight": sample_weight_report or None,
                "model_path": str(model_path),
            }
        )

    if not fold_reports:
        raise ValueError("All folds were empty after filtering. Check target horizon and month setup.")

    summary = summarize_fold_metrics(fold_reports)
    report_path = exp_dir / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "experiment_name": cfg["experiment_name"],
                "model_name": model_name,
                "model_family": family,
                "model_params": model_params,
                "summary": summary,
                "used_feature_columns": feature_cols,
                "folds": fold_reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if last_train_pred is not None and last_valid_pred is not None:
        pred_path = exp_dir / "predictions_last_fold.parquet"
        pd.concat([last_train_pred, last_valid_pred], ignore_index=True).to_parquet(pred_path, index=False)
        print(f"Saved last-fold predictions: {pred_path}")

    print(f"Saved experiment config: {exp_dir / 'experiment.yaml'}")
    print(f"Saved fold models: {models_dir}")
    print(f"Saved report: {report_path}")
    print(f"summary: {summary}")
    return summary
