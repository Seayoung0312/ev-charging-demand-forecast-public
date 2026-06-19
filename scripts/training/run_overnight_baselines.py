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
OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "experiments" / "volume"
RUNS_ROOT = PROJECT_ROOT / "outputs" / "experiments" / "runs"
HORIZONS = [1, 3, 6, 12, 24]
PREPROCESSORS = {
    "as_is": PROJECT_ROOT / "configs" / "bases" / "as_is_fixed_validation.yaml",
    "to_be": PROJECT_ROOT / "configs" / "bases" / "to_be.yaml",
}
MODELS = {
    "arx": PROJECT_ROOT / "configs" / "models" / "ridge_arx.yaml",
    "lgbm": PROJECT_ROOT / "configs" / "models" / "lgbm_full_basic.yaml",
    "xgb": PROJECT_ROOT / "configs" / "models" / "xgboost_full_basic.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run overnight horizon baseline experiments.")
    parser.add_argument("--run-id", default="", help="Optional run id for report/log directory.")
    parser.add_argument("--version", default="v2", help="Experiment name suffix.")
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    return parser.parse_args()


def experiment_dir(horizon: int, experiment_name: str) -> Path:
    return OUTPUTS_ROOT / f"horizon{horizon}" / experiment_name


def archive_incomplete(exp_dir: Path) -> Path | None:
    if not exp_dir.exists() or (exp_dir / "report_tuned.json").exists():
        return None
    archived = exp_dir.with_name(f"{exp_dir.name}_incomplete_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    shutil.move(str(exp_dir), str(archived))
    return archived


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


def load_report(exp_dir: Path) -> dict[str, Any] | None:
    report_path = exp_dir / "report_tuned.json"
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def row_from_report(*, horizon: int, preprocessor: str, model_key: str, exp_dir: Path, status: str, elapsed_sec: float) -> dict[str, Any]:
    report = load_report(exp_dir)
    row: dict[str, Any] = {
        "horizon": horizon,
        "preprocessor": preprocessor,
        "model_key": model_key,
        "experiment_name": exp_dir.name,
        "experiment_dir": str(exp_dir.relative_to(PROJECT_ROOT)),
        "status": status,
        "elapsed_sec": round(float(elapsed_sec), 3),
    }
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
    except Exception as exc:  # noqa: BLE001 - importance extraction should not fail the overnight run.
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
    out_path = exp_dir / "feature_importance_top30.csv"
    agg.to_csv(out_path, index=False)
    return agg


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No rows._"
    view = df[columns].copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in columns) + " |")
    return "\n".join(lines)


def write_report(rows: list[dict[str, Any]], *, run_dir: Path, started_at: str, ended_at: str) -> Path:
    df = pd.DataFrame(rows)
    report_path = run_dir / "OVERNIGHT_BASELINE_REPORT.md"
    completed = df[df["status"].isin(["completed", "skipped_existing"])].copy()
    failed = df[~df["status"].isin(["completed", "skipped_existing"])].copy()

    lines = [
        "# Overnight Baseline Experiments",
        "",
        f"- Started: `{started_at}`",
        f"- Ended: `{ended_at}`",
        "- Scope: AS_IS vs TO_BE, ARX/Ridge, LightGBM, XGBoost",
        "- Horizons: `1, 3, 6, 12, 24`",
        "- Evaluation: fixed validation only; test was not run",
        "- TO_BE preprocessing: final `to_be` with leading trim, outlier clipping, 24h limited ffill, causal TOD fallback, and volume-only reliability features",
        "",
    ]

    if failed.empty:
        lines += ["## Run Status", "", "All requested experiments completed or already existed.", ""]
    else:
        lines += ["## Run Status", "", markdown_table(failed, ["horizon", "preprocessor", "model_key", "experiment_name", "status"]), ""]

    if not completed.empty:
        completed = completed.sort_values(["horizon", "model_key", "preprocessor"])
        lines += [
            "## Validation Summary",
            "",
            markdown_table(
                completed,
                [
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

        pivot_rows = []
        for (horizon, model_key), group in completed.groupby(["horizon", "model_key"], sort=True):
            values = {row["preprocessor"]: row for _, row in group.iterrows()}
            if "as_is" in values and "to_be" in values:
                as_is = values["as_is"]
                to_be = values["to_be"]
                pivot_rows.append(
                    {
                        "horizon": horizon,
                        "model_key": model_key,
                        "as_is_rmse": as_is.get("rmse_mean"),
                        "to_be_rmse": to_be.get("rmse_mean"),
                        "rmse_delta_to_be_minus_as_is": to_be.get("rmse_mean") - as_is.get("rmse_mean"),
                        "as_is_mae": as_is.get("mae_mean"),
                        "to_be_mae": to_be.get("mae_mean"),
                        "mae_delta_to_be_minus_as_is": to_be.get("mae_mean") - as_is.get("mae_mean"),
                    }
                )
        compare = pd.DataFrame(pivot_rows)
        if not compare.empty:
            compare.to_csv(run_dir / "as_is_to_be_comparison.csv", index=False)
            lines += [
                "## AS_IS vs TO_BE Delta",
                "",
                "Negative delta means TO_BE is better.",
                "",
                markdown_table(
                    compare,
                    [
                        "horizon",
                        "model_key",
                        "as_is_rmse",
                        "to_be_rmse",
                        "rmse_delta_to_be_minus_as_is",
                        "as_is_mae",
                        "to_be_mae",
                        "mae_delta_to_be_minus_as_is",
                    ],
                ),
                "",
            ]

    lines += [
        "## Feature Engineering Notes",
        "",
        "- ARX is intentionally kept as a simple demand-lag + calendar sanity baseline. It should not receive TO_BE reliability features.",
        "- The current TO_BE feature exposure excludes same-row target reliability flags to avoid h1 target-time metadata leakage.",
        "- If LGBM/XGB improve over ARX mainly in MAE but not RMSE, the next feature-engineering target should be causal tail robustness rather than adding same-row missingness flags.",
        "- Candidate next experiments after reviewing this report: log/Huber-style target objective, high-demand bucket diagnostics, and lag-window pruning by horizon.",
        "",
        "## Generated Artifacts",
        "",
        f"- Status CSV: `{(run_dir / 'status.csv').relative_to(PROJECT_ROOT)}`",
        f"- Logs: `{(run_dir / 'logs').relative_to(PROJECT_ROOT)}`",
        "- Per-experiment `feature_importance_top30.csv` files were written for completed LGBM/XGB runs.",
        "",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    latest = RUNS_ROOT / "OVERNIGHT_BASELINE_REPORT.md"
    latest.write_text(report_path.read_text(encoding="utf-8"), encoding="utf-8")
    return report_path


def main() -> int:
    args = parse_args()
    started_at = datetime.now().isoformat(timespec="seconds")
    run_id = args.run_id or f"overnight_baselines_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = RUNS_ROOT / run_id
    logs_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    status_path = run_dir / "status.csv"

    for horizon in HORIZONS:
        for model_key, model_config in MODELS.items():
            for preprocessor, base_config in PREPROCESSORS.items():
                experiment_name = f"{preprocessor}_{model_key}_{args.version}"
                exp_dir = experiment_dir(horizon, experiment_name)
                archived = archive_incomplete(exp_dir)
                if archived is not None:
                    print(f"Archived incomplete output: {archived.relative_to(PROJECT_ROOT)}", flush=True)

                started = datetime.now()
                if (exp_dir / "report_tuned.json").exists():
                    row = row_from_report(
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

                command = [
                    sys.executable,
                    "scripts/training/tune_forecasting.py",
                    "--experiment-name",
                    experiment_name,
                    "--base-config",
                    str(base_config.relative_to(PROJECT_ROOT)),
                    "--model-config",
                    str(model_config.relative_to(PROJECT_ROOT)),
                    "--horizon",
                    str(horizon),
                ]
                log_path = logs_dir / f"h{horizon}_{experiment_name}.log"
                print(f"\n=== Running horizon={horizon} experiment={experiment_name} ===", flush=True)
                return_code = run_command(command, log_path=log_path)
                elapsed = (datetime.now() - started).total_seconds()
                status = "completed" if return_code == 0 and (exp_dir / "report_tuned.json").exists() else f"failed_rc_{return_code}"
                if status == "completed":
                    extract_importance(exp_dir)
                row = row_from_report(
                    horizon=horizon,
                    preprocessor=preprocessor,
                    model_key=model_key,
                    exp_dir=exp_dir,
                    status=status,
                    elapsed_sec=elapsed,
                )
                row["log_path"] = str(log_path.relative_to(PROJECT_ROOT))
                rows.append(row)
                write_status_csv(rows, status_path)
                if status != "completed" and not args.continue_on_error:
                    break

    subprocess.run(
        [sys.executable, "scripts/training/summarize_horizon_results.py", "--outputs-root", "outputs/experiments/volume"],
        cwd=PROJECT_ROOT,
        check=False,
    )

    for row in rows:
        if row.get("status") in {"completed", "skipped_existing"}:
            extract_importance(PROJECT_ROOT / row["experiment_dir"])

    ended_at = datetime.now().isoformat(timespec="seconds")
    report_path = write_report(rows, run_dir=run_dir, started_at=started_at, ended_at=ended_at)
    print(f"Saved report: {report_path.relative_to(PROJECT_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
