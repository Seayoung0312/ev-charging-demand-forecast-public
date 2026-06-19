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
from forecasting.diagnostics.feature_importance import extract_tree_feature_importance


HORIZONS = [1, 3, 6, 12, 24]
RUNS_ROOT = PROJECT_ROOT / "outputs" / "experiments" / "runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 2 occupancy weighted LGBM.")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--version", default="occupancy_weighted_v1")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--output-root", default="outputs/experiments/02_occupancy_weighted_lgbm/occupancy_mean_rate")
    parser.add_argument("--continue-on-error", action="store_true", default=True)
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


def materialize_base_config(*, output_root: Path, out_path: Path) -> Path:
    cfg = load_yaml(PROJECT_ROOT / "configs" / "bases" / "to_be_occupancy.yaml")
    cfg["outputs_root"] = str(output_root)
    cfg.setdefault("artifacts", {})["collect_validation_predictions"] = False
    dump_yaml(out_path, cfg)
    return out_path


def materialize_model_config(out_path: Path) -> Path:
    cfg = load_yaml(PROJECT_ROOT / "configs" / "models" / "lgbm_full_basic.yaml")
    tuning = dict(cfg.get("tuning", {}))
    tuning["metric"] = "mae_mean"
    tuning["direction"] = "minimize"
    cfg["tuning"] = tuning
    params = dict(cfg.get("model", {}).get("params", {}))
    params["objective"] = "regression_l1"
    cfg.setdefault("model", {})["params"] = params
    cfg["sample_weight"] = {
        "enabled": True,
        "strategy": "target_quantile",
        "quantiles": [0.90, 0.95, 0.99],
        "weights": [1.0, 2.0, 4.0, 8.0],
        "normalize": "mean",
    }
    dump_yaml(out_path, cfg)
    return out_path


def experiment_dir(output_root: Path, *, horizon: int, version: str) -> Path:
    return output_root / f"horizon{int(horizon)}" / f"to_be_lgbm_{version}"


def archive_incomplete(exp_dir: Path) -> Path | None:
    if not exp_dir.exists() or (exp_dir / "report_tuned.json").exists():
        return None
    archived = exp_dir.with_name(f"{exp_dir.name}_incomplete_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    shutil.move(str(exp_dir), str(archived))
    return archived


def load_report(exp_dir: Path) -> dict[str, Any] | None:
    report_path = exp_dir / "report_tuned.json"
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def save_feature_importance(exp_dir: Path) -> pd.DataFrame | None:
    importance = extract_tree_feature_importance(exp_dir, top_n=30)
    if importance is None or importance.empty:
        return None
    importance.to_csv(exp_dir / "feature_importance_top30.csv", index=False)
    return importance


def row_from_report(
    *,
    horizon: int,
    exp_dir: Path,
    status: str,
    elapsed_sec: float,
    log_path: Path | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "target": "occupancy_mean_rate",
        "horizon": int(horizon),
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
    report_path = run_dir / "EXPERIMENT2_OCCUPANCY_WEIGHTED_REPORT.md"
    lines = [
        "# Experiment 2 Occupancy Weighted LGBM",
        "",
        f"- Started: `{started_at}`",
        f"- Ended: `{ended_at}`",
        "- Scope: TO-BE LGBM, fold-local occupancy target-quantile sample weighting",
        "- Selection metric: `mae_mean`",
        "- Evaluation: fixed validation only",
        "",
        "## Validation Summary",
        "",
        markdown_table(rows, ["horizon", "status", "rmse_mean", "mae_mean", "bias_mean", "n_features"]),
        "",
        "## Artifacts",
        "",
        f"- Status CSV: `{(run_dir / 'status.csv').relative_to(PROJECT_ROOT)}`",
        f"- Logs: `{(run_dir / 'logs').relative_to(PROJECT_ROOT)}`",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> int:
    args = parse_args()
    started_at = datetime.now().isoformat(timespec="seconds")
    run_id = args.run_id or f"experiment2_occupancy_weighted_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    output_root = PROJECT_ROOT / args.output_root
    base_path = materialize_base_config(output_root=output_root, out_path=run_dir / "resolved_configs" / "to_be_occupancy.yaml")
    model_path = materialize_model_config(run_dir / "resolved_configs" / "lgbm_occupancy_weighted.yaml")
    status_path = run_dir / "status.csv"

    rows: list[dict[str, Any]] = []
    for horizon in args.horizons:
        exp_dir = experiment_dir(output_root, horizon=int(horizon), version=args.version)
        started = datetime.now()
        archived = archive_incomplete(exp_dir)
        if archived is not None:
            print(f"Archived incomplete output: {archived.relative_to(PROJECT_ROOT)}", flush=True)
        if (exp_dir / "report_tuned.json").exists():
            row = row_from_report(horizon=horizon, exp_dir=exp_dir, status="skipped_existing", elapsed_sec=0.0)
            rows.append(row)
            write_status_csv(rows, status_path)
            continue
        command = [
            sys.executable,
            "scripts/training/tune_forecasting.py",
            "--experiment-name",
            f"to_be_lgbm_{args.version}",
            "--base-config",
            str(base_path.relative_to(PROJECT_ROOT)),
            "--model-config",
            str(model_path.relative_to(PROJECT_ROOT)),
            "--horizon",
            str(horizon),
        ]
        log_path = run_dir / "logs" / "training" / f"h{horizon}_to_be_lgbm_{args.version}.log"
        print(f"\n=== Running Experiment 2 occupancy horizon={horizon} ===", flush=True)
        rc = run_command(command, log_path=log_path)
        elapsed = (datetime.now() - started).total_seconds()
        status = "completed" if rc == 0 and (exp_dir / "report_tuned.json").exists() else f"failed_rc_{rc}"
        if status == "completed":
            save_feature_importance(exp_dir)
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
        [sys.executable, "scripts/training/summarize_horizon_results.py", "--outputs-root", args.output_root],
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
