from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPERIMENTS_ROOT = PROJECT_ROOT / "outputs" / "experiments"
VOLUME_ROOT = EXPERIMENTS_ROOT / "volume"
RUNS_ROOT = EXPERIMENTS_ROOT / "runs"
HORIZONS = [1, 3, 6, 12, 24]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 2 volume tail robustness experiments.")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--version", default="peak_weighted_v1")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    parser.add_argument("--overwrite-feature-store", action="store_true")
    parser.add_argument("--skip-feature-store", action="store_true")
    parser.add_argument("--skip-diagnostics", action="store_true")
    return parser.parse_args()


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


def experiment_dir(horizon: int, version: str) -> Path:
    return VOLUME_ROOT / f"horizon{horizon}" / f"to_be_lgbm_{version}"


def load_report(exp_dir: Path) -> dict[str, Any] | None:
    path = exp_dir / "report_tuned.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def row_from_report(*, horizon: int, exp_dir: Path, status: str, elapsed_sec: float, log_path: Path | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "target": "volume",
        "horizon": horizon,
        "preprocessor": "to_be",
        "model_key": "lgbm",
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
            "best_trial": tuning.get("best_trial"),
            "n_trials": tuning.get("n_trials"),
            "selection_metric": tuning.get("metric_name"),
            "selection_score": tuning.get("best_score"),
            "rmse_mean": summary.get("rmse_mean"),
            "mae_mean": summary.get("mae_mean"),
            "bias_mean": summary.get("bias_mean"),
            "top5_rmse_mean": summary.get("top5_rmse_mean"),
            "top1_rmse_mean": summary.get("top1_rmse_mean"),
            "top1_bias_mean": summary.get("top1_bias_mean"),
            "normal_q90_mae_mean": summary.get("normal_q90_mae_mean"),
            "tail_guarded_score_mean": summary.get("tail_guarded_score_mean"),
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


def extract_importance(exp_dir: Path, *, top_n: int = 30) -> pd.DataFrame | None:
    report = load_report(exp_dir)
    if report is None:
        return None
    feature_cols = list(report.get("used_feature_columns") or [])
    rows = []
    try:
        for model_path in sorted((exp_dir / "models_tuned").glob("lgbm_fold*.pkl")):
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
    out = (
        pd.DataFrame(rows)
        .groupby("feature", as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    out.to_csv(exp_dir / "feature_importance_top30.csv", index=False)
    return out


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
    report_path = run_dir / "EXPERIMENT2_VOLUME_TAIL_REPORT.md"
    lines = [
        "# Experiment 2 Volume Tail Run",
        "",
        f"- Started: `{started_at}`",
        f"- Ended: `{ended_at}`",
        "- Scope: TO-BE LGBM, peak-memory features, fold-local target sample weighting",
        "- Selection metric: `rmse_mean`",
        "- Evaluation: fixed validation only; test was not run",
        "",
        "## Validation Summary",
        "",
        markdown_table(
            rows,
            [
                "horizon",
                "status",
                "rmse_mean",
                "mae_mean",
                "top5_rmse_mean",
                "top1_rmse_mean",
                "top1_bias_mean",
                "normal_q90_mae_mean",
                "tail_guarded_score_mean",
                "n_features",
            ],
        ),
        "",
        "## Artifacts",
        "",
        f"- Status CSV: `{(run_dir / 'status.csv').relative_to(PROJECT_ROOT)}`",
        f"- Logs: `{(run_dir / 'logs').relative_to(PROJECT_ROOT)}`",
        "- Per-horizon outputs: `outputs/experiments/volume/horizon*/to_be_lgbm_peak_weighted_v1/`",
        "- Diagnostics: `outputs/experiments/diagnostics/volume_lgbm_peak_weighted_v1_quantile_diagnosis/`",
        "- Comparison: `outputs/experiments/diagnostics/volume_experiment2_comparison/`",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def build_peak_feature_stores(*, run_dir: Path, overwrite: bool) -> None:
    commands = [
        [
            sys.executable,
            "scripts/data/add_peak_memory_features.py",
            "--input-path",
            "data/experiments/feb2023_holdout/train/to_be/feature_store.parquet",
            "--output-path",
            "data/experiments/feb2023_holdout/train/to_be/feature_store_peak_memory.parquet",
        ],
        [
            sys.executable,
            "scripts/data/add_peak_memory_features.py",
            "--input-path",
            "data/experiments/feb2023_holdout/validation/to_be/feature_store.parquet",
            "--output-path",
            "data/experiments/feb2023_holdout/validation/to_be/feature_store_peak_memory.parquet",
        ],
    ]
    if overwrite:
        for command in commands:
            command.append("--overwrite")
    for idx, command in enumerate(commands, start=1):
        rc = run_command(command, log_path=run_dir / "logs" / "feature_store" / f"peak_memory_{idx}.log")
        if rc != 0:
            raise RuntimeError(f"Peak-memory feature-store command failed with rc={rc}: {' '.join(command)}")


def run_diagnostics(*, run_dir: Path, version: str, horizons: list[int]) -> None:
    horizon_args = [str(h) for h in horizons]
    commands = [
        [
            sys.executable,
            "scripts/analysis/diagnose_lgbm_volume_quantiles.py",
            "--preprocessor",
            "to_be",
            "--model-key",
            "lgbm",
            "--model-file-key",
            "lgbm",
            "--version",
            version,
            "--horizons",
            *horizon_args,
            "--output-dir",
            f"outputs/experiments/diagnostics/volume_lgbm_{version}_quantile_diagnosis",
            "--save-predictions",
        ],
        [
            sys.executable,
            "scripts/analysis/compare_volume_experiment2_tail.py",
            "--candidate-metrics",
            f"outputs/experiments/diagnostics/volume_lgbm_{version}_quantile_diagnosis/lgbm_volume_quantile_metrics.csv",
            "--output-dir",
            "outputs/experiments/diagnostics/volume_experiment2_comparison",
        ],
    ]
    for idx, command in enumerate(commands, start=1):
        rc = run_command(command, log_path=run_dir / "logs" / "diagnostics" / f"diagnostic_{idx}.log")
        if rc != 0:
            raise RuntimeError(f"Diagnostic command failed with rc={rc}: {' '.join(command)}")


def main() -> int:
    args = parse_args()
    started_at = datetime.now().isoformat(timespec="seconds")
    run_id = args.run_id or f"experiment2_volume_tail_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.csv"

    if not args.skip_feature_store:
        build_peak_feature_stores(run_dir=run_dir, overwrite=bool(args.overwrite_feature_store))

    rows: list[dict[str, Any]] = []
    for horizon in args.horizons:
        exp_dir = experiment_dir(horizon, args.version)
        started = datetime.now()
        if (exp_dir / "report_tuned.json").exists():
            row = row_from_report(
                horizon=horizon,
                exp_dir=exp_dir,
                status="skipped_existing",
                elapsed_sec=0.0,
            )
            rows.append(row)
            write_status_csv(rows, status_path)
            continue

        command = [
            sys.executable,
            "scripts/training/tune_forecasting.py",
            "--experiment-name",
            f"to_be_lgbm_{args.version}",
            "--base-config",
            "configs/bases/to_be_peak_memory.yaml",
            "--model-config",
            "configs/models/lgbm_peak_weighted.yaml",
            "--horizon",
            str(horizon),
        ]
        log_path = run_dir / "logs" / "training" / f"h{horizon}_to_be_lgbm_{args.version}.log"
        print(f"\n=== Running Experiment 2 horizon={horizon} ===", flush=True)
        rc = run_command(command, log_path=log_path)
        elapsed = (datetime.now() - started).total_seconds()
        status = "completed" if rc == 0 and (exp_dir / "report_tuned.json").exists() else f"failed_rc_{rc}"
        if status == "completed":
            extract_importance(exp_dir)
        row = row_from_report(
            horizon=horizon,
            exp_dir=exp_dir,
            status=status,
            elapsed_sec=elapsed,
            log_path=log_path,
        )
        rows.append(row)
        write_status_csv(rows, status_path)
        if status != "completed" and not args.continue_on_error:
            break

    subprocess.run(
        [sys.executable, "scripts/training/summarize_horizon_results.py", "--outputs-root", "outputs/experiments/volume"],
        cwd=PROJECT_ROOT,
        check=False,
    )

    if not args.skip_diagnostics:
        completed_horizons = [int(row["horizon"]) for row in rows if row.get("status") in {"completed", "skipped_existing"}]
        if completed_horizons:
            run_diagnostics(run_dir=run_dir, version=args.version, horizons=completed_horizons)

    ended_at = datetime.now().isoformat(timespec="seconds")
    report_path = write_report(rows, run_dir=run_dir, started_at=started_at, ended_at=ended_at)
    print(f"Saved status: {status_path.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"Saved report: {report_path.relative_to(PROJECT_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
