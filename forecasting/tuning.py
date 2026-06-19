from __future__ import annotations

import itertools
import json
import random
from datetime import datetime
from typing import Any

import optuna
import pandas as pd
from optuna.pruners import MedianPruner, NopPruner
from optuna.samplers import TPESampler

from forecasting.config import ensure_new_experiment_dir
from forecasting.cv import filter_fold_rows, make_month_folds
from forecasting.data import load_model_dataframe
from forecasting.fixed_cv import run_tabular_fixed_index_cv
from forecasting.fixed_index import fixed_index_enabled
from forecasting.metrics import regression_metrics, summarize_fold_metrics, tail_guarded_metrics
from forecasting.modeling import create_model_from_cfg, get_model_family, get_model_name, get_model_params
from forecasting.predictions import apply_prediction_bounds
from forecasting.sample_weights import build_sample_weight


def sample_param_sets(*, base_params: dict, tuning_cfg: dict) -> list[dict]:
    """Generate trial parameter candidates from tuning config."""
    method = tuning_cfg.get("method", "random").lower()
    n_trials = int(tuning_cfg.get("n_trials", 20))
    seed = int(tuning_cfg.get("random_seed", 42))
    include_base = bool(tuning_cfg.get("include_base_trial", True))
    search_space = tuning_cfg.get("search_space", {})

    candidates: list[dict] = []
    if include_base:
        candidates.append(dict(base_params))
    if not search_space:
        return candidates

    if method == "grid":
        keys = list(search_space.keys())
        combos = list(itertools.product(*[search_space[k] for k in keys]))
        if n_trials > 0:
            combos = combos[:n_trials]
        for combo in combos:
            trial = dict(base_params)
            for k, v in zip(keys, combo):
                trial[k] = v
            candidates.append(trial)
        return candidates

    rng = random.Random(seed)
    for _ in range(n_trials):
        trial = dict(base_params)
        for k, values in search_space.items():
            if values:
                trial[k] = rng.choice(values)
        candidates.append(trial)
    return candidates


def run_tabular_cv(
    *,
    model_df: pd.DataFrame,
    feature_cols: list[str],
    cfg: dict,
    params: dict,
) -> tuple[dict, list[dict], list[dict], pd.DataFrame | None]:
    """Run monthly CV for tabular models and return summary, folds, and payloads."""
    if fixed_index_enabled(cfg):
        artifacts_cfg = cfg.get("artifacts", {})
        collect_predictions = bool(artifacts_cfg.get("collect_validation_predictions", False))
        summary, fold_reports, trained_payloads, predictions = run_tabular_fixed_index_cv(
            model_df=model_df,
            feature_cols=feature_cols,
            cfg=cfg,
            params=params,
            collect_predictions=collect_predictions,
        )
        return summary, fold_reports, trained_payloads, predictions

    folds = make_month_folds(
        model_df,
        time_col=cfg["time_col"],
        min_train_months=int(cfg["validation"]["min_train_months"]),
        n_folds=int(cfg["validation"]["n_folds"]),
    )
    if not folds:
        raise ValueError("No folds generated. Check month coverage or validation settings.")

    fold_reports: list[dict] = []
    trained_payloads: list[dict] = []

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

        model = create_model_from_cfg(cfg, params=params)
        sample_weight, sample_weight_report = build_sample_weight(fold_train_df["y"], cfg)
        model.fit(fold_train_df, feature_cols, target_col="y", sample_weight=sample_weight)
        valid_pred = apply_prediction_bounds(model.predict(fold_valid_df, feature_cols), cfg)
        metrics = regression_metrics(
            fold_valid_df["y"].values,
            valid_pred,
        )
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

        fold_reports.append(
            {
                "fold": idx,
                "train_months": [str(m) for m in train_months],
                "valid_month": str(valid_month),
                "n_train": int(len(fold_train_df)),
                "n_valid": int(len(fold_valid_df)),
                "metrics": metrics,
                "sample_weight": sample_weight_report or None,
            }
        )
        trained_payloads.append({"fold": idx, "model": model})

    if not fold_reports:
        raise ValueError("All folds were empty during CV.")

    return summarize_fold_metrics(fold_reports), fold_reports, trained_payloads, None


def run_sequence_cv(
    *,
    model_df: pd.DataFrame,
    feature_cols: list[str],
    cfg: dict,
    params: dict,
    trial: Any | None = None,
    n_folds: int | None = None,
    verbose: bool = True,
) -> tuple[dict, list[dict], list[dict], None]:
    from forecasting.modeling import get_model_name
    from models.dl.registry import create_sequence_model

    folds = make_month_folds(
        model_df,
        time_col=cfg["time_col"],
        min_train_months=int(cfg["validation"]["min_train_months"]),
        n_folds=int(n_folds if n_folds is not None else cfg["validation"]["n_folds"]),
    )
    if not folds:
        raise ValueError("No folds generated. Check month coverage or validation settings")

    fold_reports: list[dict] = []
    trained_payloads: list[dict] = []
    model_name = get_model_name(cfg)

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

        model = create_sequence_model(model_name=model_name, model_params=params)
        # Pruning callbacks only on the first fold (one step series per trial)
        fold_trial = trial if (trial is not None and idx == 1) else None
        model.fit_fold(
            fold_train_df,
            fold_valid_df,
            cfg=cfg,
            params=params,
            trial=fold_trial,
            verbose=verbose,
        )
        valid_pred = model.predict_fold(fold_valid_df, cfg=cfg)
        valid_pred = apply_prediction_bounds(valid_pred, cfg)
        metrics = regression_metrics(fold_valid_df["y"].values, valid_pred)

        fold_reports.append(
            {
                "fold": idx,
                "train_months": [str(m) for m in train_months],
                "valid_month": str(valid_month),
                "n_train": int(len(fold_train_df)),
                "n_valid": int(len(fold_valid_df)),
                "metrics": metrics,
            }
        )
        trained_payloads.append({"fold": idx, "model": model})

    if not fold_reports:
        raise ValueError("All folds were empty during sequence CV.")

    return summarize_fold_metrics(fold_reports), fold_reports, trained_payloads, None

def run_experiment_cv(
    *,
    model_df: pd.DataFrame,
    feature_cols: list[str],
    cfg: dict,
    params: dict,
) -> tuple[dict, list[dict], list[dict], pd.DataFrame | None]:
    """Dispatch to family-specific CV runner based on model.family."""
    family = get_model_family(cfg)
    if family == "tabular":
        return run_tabular_cv(
            model_df=model_df,
            feature_cols=feature_cols,
            cfg=cfg,
            params=params,
        )
    if family == "sequence":
        return run_sequence_cv(
            model_df=model_df,
            feature_cols=feature_cols,
            cfg=cfg,
            params=params,
        )
    raise ValueError(f"Unsupported model.family: {family}")


def _resolve_metric_key(metric_name: str) -> str:
    if metric_name in ("rmse", "rmse_mean"):
        return "rmse_mean"
    if metric_name in ("mae", "mae_mean"):
        return "mae_mean"
    if metric_name in ("mse", "mse_mean"):
        return "mse_mean"
    return metric_name


def suggest_params(trial: optuna.Trial, base_params: dict, search_space: dict) -> dict:
    """Build trial params from YAML search_space."""
    params = dict(base_params)
    for key, spec in search_space.items():
        if isinstance(spec, list):
            params[key] = trial.suggest_categorical(key, spec)
            continue
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid search_space entry for '{key}': {spec!r}")

        kind = str(spec.get("type", "categorical")).lower()
        if kind == "categorical":
            params[key] = trial.suggest_categorical(key, list(spec["choices"]))
        elif kind == "int":
            params[key] = trial.suggest_int(
                key,
                int(spec["low"]),
                int(spec["high"]),
                step=int(spec["step"]) if "step" in spec else 1,
                log=bool(spec.get("log", False)),
            )
        elif kind == "float":
            params[key] = trial.suggest_float(
                key,
                float(spec["low"]),
                float(spec["high"]),
                log=bool(spec.get("log", False)),
            )
        else:
            raise ValueError(f"Unsupported search_space type '{kind}' for '{key}'")
    return params


def _build_pruner(pruner_cfg: dict) -> optuna.pruners.BasePruner:
    ptype = str(pruner_cfg.get("type", "median")).lower()
    if ptype in ("none", "nop"):
        return NopPruner()
    if ptype == "median":
        return MedianPruner(
            n_startup_trials=int(pruner_cfg.get("n_startup_trials", 5)),
            n_warmup_steps=int(pruner_cfg.get("n_warmup_steps", 2)),
        )
    raise ValueError(f"Unsupported pruner type: {ptype}")


def run_optuna_tune(*, cfg: dict) -> dict:
    """Run Optuna study for sequence models and save tuning artifacts."""
    tuning_cfg = cfg.get("tuning", {})
    if not tuning_cfg or not bool(tuning_cfg.get("enabled", False)):
        raise ValueError("Tuning is disabled. Set tuning.enabled: true in the model config.")

    exp_dir = ensure_new_experiment_dir(cfg)
    tune_dir = exp_dir / "tuning"
    tune_dir.mkdir(parents=True, exist_ok=True)

    model_df, feature_cols = load_model_dataframe(cfg)
    model_name = get_model_name(cfg)
    base_params = get_model_params(cfg)
    search_space = tuning_cfg.get("search_space", {})
    if not search_space:
        raise ValueError("Optuna tuning requires tuning.search_space in the model config.")

    n_trials = int(tuning_cfg.get("n_trials", 20))
    seed = int(tuning_cfg.get("random_seed", 42))
    metric_key = _resolve_metric_key(str(tuning_cfg.get("metric", "rmse_mean")))
    direction = str(tuning_cfg.get("direction", "minimize")).lower()
    n_folds = tuning_cfg.get("n_folds")
    n_folds_int = int(n_folds) if n_folds is not None else None
    verbose = bool(tuning_cfg.get("verbose", False))

    sampler = TPESampler(seed=seed)
    pruner = _build_pruner(tuning_cfg.get("pruner", {}))
    study = optuna.create_study(
        study_name=str(cfg.get("experiment_name", "optuna_study")),
        direction=direction,
        sampler=sampler,
        pruner=pruner,
    )

    trial_rows: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, base_params, search_space)
        if "n_heads" in params and "d_model" in params:
            if int(params["d_model"]) % int(params["n_heads"]) != 0:
                raise optuna.TrialPruned("d_model not divisible by n_heads")

        summary, _, _, _ = run_sequence_cv(
            model_df=model_df,
            feature_cols=feature_cols,
            cfg=cfg,
            params=params,
            trial=trial,
            n_folds=n_folds_int,
            verbose=verbose,
        )
        score = float(summary[metric_key])
        trial_rows.append(
            {
                "trial": trial.number + 1,
                "optuna_trial": trial.number,
                "score": score,
                "metric_name": metric_key,
                "params_json": json.dumps(params, ensure_ascii=False),
                "mse_mean": summary["mse_mean"],
                "rmse_mean": summary["rmse_mean"],
                "mae_mean": summary["mae_mean"],
                "timestamp": datetime.utcnow().isoformat(),
            }
        )
        return score

    study.optimize(objective, n_trials=n_trials, show_progress_bar=verbose)
    pd.DataFrame(trial_rows).to_csv(tune_dir / "trials.csv", index=False)
    study.trials_dataframe().to_csv(tune_dir / "optuna_trials_full.csv", index=False)

    if study.best_trial is None:
        raise RuntimeError("Optuna study finished without a successful trial.")

    best_trial_number = study.best_trial.number
    full_best_params = dict(base_params)
    full_best_params.update(dict(study.best_params))

    print(f"Re-training best trial ({best_trial_number + 1}) on full CV folds...")
    best_summary, best_reports, best_payloads, _ = run_sequence_cv(
        model_df=model_df,
        feature_cols=feature_cols,
        cfg=cfg,
        params=full_best_params,
        trial=None,
        n_folds=None,
        verbose=True,
    )
    best_score = float(best_summary[metric_key])

    model_key = model_name.lower()
    models_dir = exp_dir / "models_tuned"
    models_dir.mkdir(parents=True, exist_ok=True)
    import pickle
    for payload in best_payloads:
        path = models_dir / f"{model_key}_fold{payload['fold']}.pkl"
        with path.open("wb") as f:
            pickle.dump(
                {
                    "model": payload["model"],
                    "fold": payload["fold"],
                    "best_trial": best_trial_number + 1,
                    "best_params": full_best_params,
                    "config": cfg,
                },
                f,
            )

    (exp_dir / "best_params.json").write_text(json.dumps(full_best_params, indent=2), encoding="utf-8")
    (exp_dir / "report_tuned.json").write_text(
        json.dumps(
            {
                "experiment_name": cfg["experiment_name"],
                "model_name": model_key,
                "model_family": "sequence",
                "tuning": {
                    "backend": "optuna",
                    "best_trial": int(best_trial_number + 1),
                    "best_score": float(best_score),
                    "metric_name": metric_key,
                    "direction": direction,
                    "n_trials": int(n_trials),
                    "n_folds_during_search": n_folds_int,
                },
                "summary": best_summary,
                "used_feature_columns": feature_cols,
                "best_fold_reports": best_reports,
                "paths": {
                    "trials_csv": str(tune_dir / "trials.csv"),
                    "optuna_trials_full_csv": str(tune_dir / "optuna_trials_full.csv"),
                    "best_params_json": str(exp_dir / "best_params.json"),
                    "models_dir": str(models_dir),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved experiment config: {exp_dir / 'experiment.yaml'}")
    print(f"Saved trials: {tune_dir / 'trials.csv'}")
    print(f"Saved Optuna trials: {tune_dir / 'optuna_trials_full.csv'}")
    print(f"Saved best params: {exp_dir / 'best_params.json'}")
    print(f"Saved tuned fold models: {models_dir}")
    print(f"Best trial={best_trial_number + 1}, score={best_score:.6f}, metric={metric_key}")
    return {"best_trial": best_trial_number + 1, "best_score": best_score, "summary": best_summary}
