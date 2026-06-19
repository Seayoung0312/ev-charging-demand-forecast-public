from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "experiments" / "occupancy_mean_rate"
HORIZONS = [1, 3, 6, 12, 24]
PREPROCESSORS = {
    "as_is": PROJECT_ROOT / "configs" / "bases" / "as_is_occupancy.yaml",
    "to_be": PROJECT_ROOT / "configs" / "bases" / "to_be_occupancy.yaml",
}
MODELS = {
    "arx": PROJECT_ROOT / "configs" / "models" / "ridge_occ_mean_arx.yaml",
    "lgbm": PROJECT_ROOT / "configs" / "models" / "lgbm_full_basic.yaml",
    "xgb": PROJECT_ROOT / "configs" / "models" / "xgboost_full_basic.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run occupancy_mean_rate baseline experiments.")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), default=list(MODELS))
    parser.add_argument("--preprocessors", nargs="+", choices=sorted(PREPROCESSORS), default=list(PREPROCESSORS))
    parser.add_argument("--run-id", default="")
    return parser.parse_args()


def experiment_dir(horizon: int, experiment_name: str) -> Path:
    return OUTPUTS_ROOT / f"horizon{horizon}" / experiment_name


def load_report(exp_dir: Path) -> dict[str, Any] | None:
    path = exp_dir / "report_tuned.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def row_from_report(*, horizon: int, preprocessor: str, model_key: str, exp_dir: Path, status: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "horizon": horizon,
        "preprocessor": preprocessor,
        "model_key": model_key,
        "experiment_name": exp_dir.name,
        "experiment_dir": str(exp_dir.relative_to(PROJECT_ROOT)),
        "status": status,
    }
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
            "mae_mean": summary.get("mae_mean"),
            "target_coverage_mean": summary.get("target_coverage_mean"),
            "feature_coverage_mean": summary.get("feature_coverage_mean"),
            "prediction_coverage_mean": summary.get("prediction_coverage_mean"),
            "n_features": len(report.get("used_feature_columns") or []),
        }
    )
    return row


def write_status(rows: list[dict[str, Any]], path: Path) -> None:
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


def main() -> int:
    args = parse_args()
    run_id = args.run_id or f"occupancy_mean_baselines_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = OUTPUTS_ROOT / run_id
    logs_dir = run_dir / "logs"
    status_path = run_dir / "status.csv"
    logs_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for horizon in args.horizons:
        for model_key in args.models:
            for preprocessor in args.preprocessors:
                experiment_name = f"{preprocessor}_{model_key}_occ_mean_{args.version}"
                exp_dir = experiment_dir(horizon, experiment_name)
                if (exp_dir / "report_tuned.json").exists():
                    rows.append(
                        row_from_report(
                            horizon=horizon,
                            preprocessor=preprocessor,
                            model_key=model_key,
                            exp_dir=exp_dir,
                            status="skipped_existing",
                        )
                    )
                    write_status(rows, status_path)
                    continue

                command = [
                    sys.executable,
                    "scripts/training/tune_forecasting.py",
                    "--experiment-name",
                    experiment_name,
                    "--base-config",
                    str(PREPROCESSORS[preprocessor].relative_to(PROJECT_ROOT)),
                    "--model-config",
                    str(MODELS[model_key].relative_to(PROJECT_ROOT)),
                    "--horizon",
                    str(horizon),
                ]
                log_path = logs_dir / f"h{horizon}_{experiment_name}.log"
                print(f"\n=== Running horizon={horizon} experiment={experiment_name} ===", flush=True)
                with log_path.open("w", encoding="utf-8") as log:
                    log.write("$ " + " ".join(command) + "\n\n")
                    log.flush()
                    result = subprocess.run(
                        command,
                        cwd=PROJECT_ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                status = "completed" if result.returncode == 0 and (exp_dir / "report_tuned.json").exists() else f"failed_rc_{result.returncode}"
                row = row_from_report(
                    horizon=horizon,
                    preprocessor=preprocessor,
                    model_key=model_key,
                    exp_dir=exp_dir,
                    status=status,
                )
                row["log_path"] = str(log_path.relative_to(PROJECT_ROOT))
                rows.append(row)
                write_status(rows, status_path)

    subprocess.run(
        [sys.executable, "scripts/training/summarize_horizon_results.py", "--outputs-root", "outputs/experiments/occupancy_mean_rate"],
        cwd=PROJECT_ROOT,
        check=False,
    )
    print(f"Saved status: {status_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
