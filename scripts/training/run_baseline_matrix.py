from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import dump_yaml, load_yaml

EXPERIMENTS_ROOT = PROJECT_ROOT / "outputs" / "experiments"
RUNS_ROOT = EXPERIMENTS_ROOT / "runs"
HORIZONS = [1, 3, 6, 12, 24]

TARGETS = {
    "volume": {
        "outputs_root": EXPERIMENTS_ROOT / "volume",
        "preprocessors": {
            "as_is": PROJECT_ROOT / "configs" / "bases" / "as_is_fixed_validation.yaml",
            "to_be": PROJECT_ROOT / "configs" / "bases" / "to_be.yaml",
        },
        "models": {
            "arx": PROJECT_ROOT / "configs" / "models" / "ridge_arx.yaml",
            "lgbm": PROJECT_ROOT / "configs" / "models" / "lgbm_full_basic.yaml",
            "xgb": PROJECT_ROOT / "configs" / "models" / "xgboost_full_basic.yaml",
        },
    },
    "occupancy_mean_rate": {
        "outputs_root": EXPERIMENTS_ROOT / "occupancy_mean_rate",
        "preprocessors": {
            "as_is": PROJECT_ROOT / "configs" / "bases" / "as_is_occupancy.yaml",
            "to_be": PROJECT_ROOT / "configs" / "bases" / "to_be_occupancy.yaml",
        },
        "models": {
            "arx": PROJECT_ROOT / "configs" / "models" / "ridge_occ_mean_arx.yaml",
            "lgbm": PROJECT_ROOT / "configs" / "models" / "lgbm_full_basic.yaml",
            "xgb": PROJECT_ROOT / "configs" / "models" / "xgboost_full_basic.yaml",
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run target x horizon x preprocessor x model baseline matrix.")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--targets", nargs="+", choices=sorted(TARGETS), default=list(TARGETS))
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--preprocessors", nargs="+", choices=["as_is", "to_be"], default=["as_is", "to_be"])
    parser.add_argument("--models", nargs="+", choices=["arx", "lgbm", "xgb"], default=["arx", "lgbm", "xgb"])
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    parser.add_argument("--dry-run", action="store_true", help="Write the planned matrix without running experiments.")
    return parser.parse_args()


def experiment_dir(target: str, horizon: int, experiment_name: str) -> Path:
    return TARGETS[target]["outputs_root"] / f"horizon{horizon}" / experiment_name


def archive_incomplete(exp_dir: Path) -> Path | None:
    if not exp_dir.exists() or (exp_dir / "report_tuned.json").exists():
        return None
    archived = exp_dir.with_name(f"{exp_dir.name}_incomplete_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    shutil.move(str(exp_dir), str(archived))
    return archived


def materialize_model_config(*, target: str, model_key: str, model_config: Path, run_dir: Path) -> Path:
    """Return a model config path, applying target-specific metric/objective overrides."""
    if target != "occupancy_mean_rate":
        return model_config

    cfg = load_yaml(model_config)
    tuning = dict(cfg.get("tuning", {}))
    tuning["metric"] = "mae_mean"
    tuning["direction"] = "minimize"
    xgb_n_trials = os.environ.get("BASELINE_XGB_N_TRIALS")
    if model_key == "xgb" and xgb_n_trials:
        tuning["n_trials"] = int(xgb_n_trials)
    cfg["tuning"] = tuning

    params = dict(cfg.get("model", {}).get("params", {}))
    if model_key == "lgbm":
        params["objective"] = "regression_l1"
    elif model_key == "xgb":
        params["objective"] = "reg:absoluteerror"
        xgb_n_jobs = os.environ.get("BASELINE_XGB_N_JOBS")
        if xgb_n_jobs:
            params["n_jobs"] = int(xgb_n_jobs)
    if params:
        cfg.setdefault("model", {})["params"] = params

    out_path = run_dir / "model_configs" / target / f"{model_key}_mae.yaml"
    dump_yaml(out_path, cfg)
    return out_path


def load_report(exp_dir: Path) -> dict[str, Any] | None:
    report_path = exp_dir / "report_tuned.json"
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def row_from_report(
    *,
    target: str,
    horizon: int,
    preprocessor: str,
    model_key: str,
    exp_dir: Path,
    status: str,
    elapsed_sec: float,
    log_path: Path | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "target": target,
        "horizon": horizon,
        "preprocessor": preprocessor,
        "model_key": model_key,
        "experiment_name": exp_dir.name,
        "experiment_dir": str(exp_dir.relative_to(PROJECT_ROOT)),
        "status": status,
        "elapsed_sec": round(float(elapsed_sec), 3),
    }
    if log_path is not None:
        row["log_path"] = str(log_path.relative_to(PROJECT_ROOT))

    report = load_report(exp_dir)
    if report is None:
        return row

    summary = report.get("summary", {})
    tuning = report.get("tuning", {})
    row.update(
        {
            "model_name": report.get("model_name"),
            "best_trial": tuning.get("best_trial"),
            "n_trials": tuning.get("n_trials"),
            "rmse_mean": summary.get("rmse_mean"),
            "rmse_std": summary.get("rmse_std"),
            "mae_mean": summary.get("mae_mean"),
            "mae_std": summary.get("mae_std"),
            "target_coverage_mean": summary.get("target_coverage_mean"),
            "feature_coverage_mean": summary.get("feature_coverage_mean"),
            "prediction_coverage_mean": summary.get("prediction_coverage_mean"),
            "n_features": len(report.get("used_feature_columns") or []),
        }
    )
    return row


def write_status_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run_command(command: list[str], *, log_path: Path) -> int:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("$ " + " ".join(command) + "\n\n")
        log_file.flush()
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log_file.write(line)
            log_file.flush()
            print(line, end="", flush=True)
        return int(process.wait())


def extract_importance(exp_dir: Path, *, top_n: int = 30) -> pd.DataFrame | None:
    report = load_report(exp_dir)
    if report is None:
        return None
    model_name = str(report.get("model_name", "")).lower()
    if model_name not in {"lgbm", "xgb"}:
        return None

    feature_cols = list(report.get("used_feature_columns") or [])
    if not feature_cols:
        return None

    rows = []
    models_dir = exp_dir / "models_tuned"
    try:
        for model_path in sorted(models_dir.glob(f"{model_name}_fold*.pkl")):
            with model_path.open("rb") as f:
                payload = pickle.load(f)
            wrapper = payload.get("model")
            estimator = getattr(wrapper, "model", None)
            importances = getattr(estimator, "feature_importances_", None)
            if importances is None:
                continue
            fold = int(payload.get("fold", len(rows) + 1))
            for feature, importance in zip(feature_cols, importances):
                rows.append({"fold": fold, "feature": feature, "importance": float(importance)})
    except Exception as exc:  # noqa: BLE001 - optional artifact.
        (exp_dir / "feature_importance_error.txt").write_text(str(exc), encoding="utf-8")
        return None

    if not rows:
        return None
    df = pd.DataFrame(rows)
    agg = (
        df.groupby("feature", as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    agg.to_csv(exp_dir / "feature_importance_top30.csv", index=False)
    return agg


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "_No rows._"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        values = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                value = f"{value:.4f}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(rows: list[dict[str, Any]], *, run_dir: Path, started_at: str, ended_at: str) -> Path:
    completed = [row for row in rows if row.get("status") in {"completed", "skipped_existing"}]
    failed = [row for row in rows if row.get("status") not in {"completed", "skipped_existing", "planned"}]
    planned = [row for row in rows if row.get("status") == "planned"]

    lines = [
        "# Baseline Matrix",
        "",
        f"- Started: `{started_at}`",
        f"- Ended: `{ended_at}`",
        "- Targets: `volume`, `occupancy_mean_rate`",
        "- Horizons: `1, 3, 6, 12, 24` by default",
        "- Preprocessors: `as_is`, `to_be`",
        "- Models: `arx`, `lgbm`, `xgb`",
        "- Evaluation: fixed validation only; test is intentionally not run here",
        "",
    ]

    if planned:
        lines += [
            "## Planned Runs",
            "",
            markdown_table(planned, ["target", "horizon", "preprocessor", "model_key", "experiment_name", "status"]),
            "",
        ]

    if failed:
        lines += [
            "## Failed Runs",
            "",
            markdown_table(failed, ["target", "horizon", "preprocessor", "model_key", "experiment_name", "status", "log_path"]),
            "",
        ]

    if completed:
        lines += [
            "## Validation Summary",
            "",
            markdown_table(
                sorted(completed, key=lambda r: (str(r["target"]), int(r["horizon"]), str(r["model_key"]), str(r["preprocessor"]))),
                [
                    "target",
                    "horizon",
                    "preprocessor",
                    "model_key",
                    "rmse_mean",
                    "mae_mean",
                    "target_coverage_mean",
                    "feature_coverage_mean",
                    "n_features",
                ],
            ),
            "",
        ]

    lines += [
        "## Artifacts",
        "",
        f"- Status CSV: `{(run_dir / 'status.csv').relative_to(PROJECT_ROOT)}`",
        f"- Logs: `{(run_dir / 'logs').relative_to(PROJECT_ROOT)}`",
        "- Per-target summaries are written under `outputs/experiments/{target}/summary_all_horizons.csv`.",
        "",
    ]

    report_path = run_dir / "BASELINE_MATRIX_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> int:
    args = parse_args()
    started_at = datetime.now().isoformat(timespec="seconds")
    run_id = args.run_id or f"baseline_matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = RUNS_ROOT / run_id
    logs_dir = run_dir / "logs"
    status_path = run_dir / "status.csv"
    run_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for target in args.targets:
        target_cfg = TARGETS[target]
        for horizon in args.horizons:
            for model_key in args.models:
                model_config = target_cfg["models"][model_key]
                resolved_model_config = materialize_model_config(
                    target=target,
                    model_key=model_key,
                    model_config=model_config,
                    run_dir=run_dir,
                )
                for preprocessor in args.preprocessors:
                    base_config = target_cfg["preprocessors"][preprocessor]
                    experiment_name = f"{preprocessor}_{model_key}_{args.version}"
                    exp_dir = experiment_dir(target, horizon, experiment_name)
                    command = [
                        sys.executable,
                        "scripts/training/tune_forecasting.py",
                        "--experiment-name",
                        experiment_name,
                        "--base-config",
                        str(base_config.relative_to(PROJECT_ROOT)),
                        "--model-config",
                        str(resolved_model_config.relative_to(PROJECT_ROOT)),
                        "--horizon",
                        str(horizon),
                    ]
                    log_path = logs_dir / target / f"h{horizon}_{experiment_name}.log"

                    if args.dry_run:
                        row = row_from_report(
                            target=target,
                            horizon=horizon,
                            preprocessor=preprocessor,
                            model_key=model_key,
                            exp_dir=exp_dir,
                            status="planned",
                            elapsed_sec=0.0,
                            log_path=log_path,
                        )
                        row["command"] = " ".join(command)
                        rows.append(row)
                        write_status_csv(rows, status_path)
                        continue

                    archived = archive_incomplete(exp_dir)
                    if archived is not None:
                        print(f"Archived incomplete output: {archived.relative_to(PROJECT_ROOT)}", flush=True)

                    started = datetime.now()
                    if (exp_dir / "report_tuned.json").exists():
                        row = row_from_report(
                            target=target,
                            horizon=horizon,
                            preprocessor=preprocessor,
                            model_key=model_key,
                            exp_dir=exp_dir,
                            status="skipped_existing",
                            elapsed_sec=0.0,
                        )
                        rows.append(row)
                        write_status_csv(rows, status_path)
                        continue

                    print(f"\n=== Running target={target} horizon={horizon} experiment={experiment_name} ===", flush=True)
                    return_code = run_command(command, log_path=log_path)
                    elapsed = (datetime.now() - started).total_seconds()
                    status = "completed" if return_code == 0 and (exp_dir / "report_tuned.json").exists() else f"failed_rc_{return_code}"
                    if status == "completed":
                        extract_importance(exp_dir)
                    row = row_from_report(
                        target=target,
                        horizon=horizon,
                        preprocessor=preprocessor,
                        model_key=model_key,
                        exp_dir=exp_dir,
                        status=status,
                        elapsed_sec=elapsed,
                        log_path=log_path,
                    )
                    rows.append(row)
                    write_status_csv(rows, status_path)
                    if status != "completed" and not args.continue_on_error:
                        report_path = write_report(
                            rows,
                            run_dir=run_dir,
                            started_at=started_at,
                            ended_at=datetime.now().isoformat(timespec="seconds"),
                        )
                        print(f"Saved report: {report_path.relative_to(PROJECT_ROOT)}", flush=True)
                        return 1

    if not args.dry_run:
        for target in args.targets:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/training/summarize_horizon_results.py",
                    "--outputs-root",
                    str(TARGETS[target]["outputs_root"].relative_to(PROJECT_ROOT)),
                ],
                cwd=PROJECT_ROOT,
                check=False,
            )

    ended_at = datetime.now().isoformat(timespec="seconds")
    report_path = write_report(rows, run_dir=run_dir, started_at=started_at, ended_at=ended_at)
    print(f"Saved status: {status_path.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Saved report: {report_path.relative_to(PROJECT_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
