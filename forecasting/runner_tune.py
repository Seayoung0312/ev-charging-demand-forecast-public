from __future__ import annotations

import json
import pickle
import gc
from datetime import datetime

import pandas as pd

from forecasting.config import ensure_new_experiment_dir
from forecasting.data import load_model_dataframe
from forecasting.modeling import get_model_family, get_model_name, get_model_params
from forecasting.tuning import run_experiment_cv, run_optuna_tune, sample_param_sets


def _tuning_backend(tuning_cfg: dict) -> str:
    """Resolve tuning backend."""
    return str(tuning_cfg.get("backend", tuning_cfg.get("method", "random"))).lower()


def run_tune(*, cfg: dict) -> dict:
    """Run hyperparameter tuning experiment and save best artifacts."""
    tuning_cfg = cfg.get("tuning", {})
    if not tuning_cfg or not bool(tuning_cfg.get("enabled", False)):
        raise ValueError("Tuning is disabled. Set tuning.enabled: true in the model config.")

    family = get_model_family(cfg)
    backend = _tuning_backend(tuning_cfg)
    if family == "sequence" and backend == "optuna":
        return run_optuna_tune(cfg=cfg)

    exp_dir = ensure_new_experiment_dir(cfg)
    tune_dir = exp_dir / "tuning"
    tune_dir.mkdir(parents=True, exist_ok=True)

    model_df, feature_cols = load_model_dataframe(cfg)
    model_name = get_model_name(cfg)
    base_params = get_model_params(cfg)
    candidates = sample_param_sets(base_params=base_params, tuning_cfg=tuning_cfg)
    if not candidates:
        raise ValueError("No candidate parameter sets generated.")

    metric_name = str(tuning_cfg.get("metric", "rmse_mean"))
    direction = str(tuning_cfg.get("direction", "minimize")).lower()

    trial_rows = []
    best_score = None
    best_trial = None
    best_payloads = None
    best_reports = None
    best_summary = None
    best_predictions = None

    for trial_idx, params in enumerate(candidates, start=1):
        summary, fold_reports, payloads, predictions = run_experiment_cv(
            model_df=model_df,
            feature_cols=feature_cols,
            cfg=cfg,
            params=params,
        )
        score = summary[metric_name]
        trial_rows.append(
            {
                "trial": trial_idx,
                "score": score,
                "metric_name": metric_name,
                "params_json": json.dumps(params, ensure_ascii=False),
                "mse_mean": summary["mse_mean"],
                "rmse_mean": summary["rmse_mean"],
                "mae_mean": summary["mae_mean"],
                "timestamp": datetime.utcnow().isoformat(),
            }
        )
        is_better = best_score is None or (
            score > best_score if direction == "maximize" else score < best_score
        )
        if is_better:
            best_score = score
            best_trial = trial_idx
            best_payloads = payloads
            best_reports = fold_reports
            best_summary = summary
            best_predictions = predictions
        else:
            del payloads, predictions
        gc.collect()

    trials_df = pd.DataFrame(trial_rows)
    trials_df.to_csv(tune_dir / "trials.csv", index=False)

    if best_trial is None or best_payloads is None or best_summary is None:
        raise RuntimeError("Failed to determine best trial.")

    best_params = json.loads(trials_df.loc[trials_df["trial"] == best_trial, "params_json"].iloc[0])
    model_key = model_name.lower()
    models_dir = exp_dir / "models_tuned"
    models_dir.mkdir(parents=True, exist_ok=True)
    for payload in best_payloads:
        path = models_dir / f"{model_key}_fold{payload['fold']}.pkl"
        with path.open("wb") as f:
            pickle.dump(
                {
                    "model": payload["model"],
                    "feature_cols": feature_cols,
                    "fold": payload["fold"],
                    "best_trial": best_trial,
                    "best_params": best_params,
                    "config": cfg,
                },
                f,
            )

    prediction_path = None
    if best_predictions is not None and not best_predictions.empty:
        prediction_path = exp_dir / "predictions_fixed_validation.parquet"
        best_predictions = best_predictions.copy()
        best_predictions["horizon"] = int(cfg.get("horizon", 0))
        best_predictions["target"] = str(cfg.get("target_col", ""))
        best_predictions["experiment_name"] = str(cfg.get("experiment_name", ""))
        best_predictions.to_parquet(prediction_path, index=False)

    (exp_dir / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    (exp_dir / "report_tuned.json").write_text(
        json.dumps(
            {
                "experiment_name": cfg["experiment_name"],
                "model_name": model_key,
                "model_family": get_model_family(cfg),
                "tuning": {
                    "best_trial": int(best_trial),
                    "best_score": float(best_score),
                    "metric_name": metric_name,
                    "direction": direction,
                    "n_trials": int(len(candidates)),
                },
                "summary": best_summary,
                "used_feature_columns": feature_cols,
                "best_fold_reports": best_reports,
                "paths": {
                    "trials_csv": str(tune_dir / "trials.csv"),
                    "best_params_json": str(exp_dir / "best_params.json"),
                    "models_dir": str(models_dir),
                    "fixed_validation_predictions": str(prediction_path) if prediction_path is not None else None,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved experiment config: {exp_dir / 'experiment.yaml'}")
    print(f"Saved trials: {tune_dir / 'trials.csv'}")
    print(f"Saved best params: {exp_dir / 'best_params.json'}")
    print(f"Saved tuned fold models: {models_dir}")
    if prediction_path is not None:
        print(f"Saved fixed-validation predictions: {prediction_path}")
    print(f"Saved tuned report: {exp_dir / 'report_tuned.json'}")
    print(f"Best trial={best_trial}, score={best_score:.6f}, metric={metric_name}")
    return {"best_trial": best_trial, "best_score": best_score, "summary": best_summary}
