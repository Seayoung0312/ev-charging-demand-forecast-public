from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize horizon-first experiment results.")
    parser.add_argument("--outputs-root", default="outputs/experiments")
    return parser.parse_args()


def horizon_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)$", path.name)
    return (int(match.group(1)) if match else 10**9, path.name)


def summarize_experiment(exp_dir: Path) -> dict | None:
    report_path = exp_dir / "report_tuned.json"
    if not report_path.exists():
        return None

    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = report.get("summary", {})
    tuning = report.get("tuning", {})

    row = {
        "experiment_dir": str(exp_dir),
        "experiment_name": report.get("experiment_name", exp_dir.name),
        "model_name": report.get("model_name"),
        "model_family": report.get("model_family"),
        "best_trial": tuning.get("best_trial"),
        "fixed_val_rmse_mean": summary.get("rmse_mean"),
        "fixed_val_rmse_std": summary.get("rmse_std"),
        "fixed_val_mae_mean": summary.get("mae_mean"),
        "fixed_val_mae_std": summary.get("mae_std"),
        "target_coverage_mean": summary.get("target_coverage_mean"),
        "feature_coverage_mean": summary.get("feature_coverage_mean"),
        "prediction_coverage_mean": summary.get("prediction_coverage_mean"),
        "n_features": len(report.get("used_feature_columns") or []),
    }

    test_path = exp_dir / "test_report.json"
    if test_path.exists():
        test = json.loads(test_path.read_text(encoding="utf-8"))
        metrics = test.get("metrics", {})
        row.update(
            {
                "test_rmse": metrics.get("rmse"),
                "test_mae": metrics.get("mae"),
                "test_mse": metrics.get("mse"),
                "test_rows": test.get("test_rows"),
                "train_rows_final": test.get("train_rows"),
                "test_feature_store": test.get("test_feature_store"),
            }
        )
    return row


def main() -> None:
    outputs_root = Path(parse_args().outputs_root)
    all_rows: list[dict] = []

    for horizon_dir in sorted(outputs_root.glob("horizon*"), key=horizon_sort_key):
        if not horizon_dir.is_dir():
            continue
        rows = []
        for exp_dir in sorted(p for p in horizon_dir.iterdir() if p.is_dir()):
            row = summarize_experiment(exp_dir)
            if row is not None:
                row = {"horizon_dir": horizon_dir.name, **row}
                rows.append(row)
                all_rows.append(row)

        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(horizon_dir / "summary.csv", index=False)
            (horizon_dir / "summary.json").write_text(
                json.dumps(rows, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"Saved {horizon_dir / 'summary.csv'}")

    if all_rows:
        df = pd.DataFrame(all_rows)
        df.to_csv(outputs_root / "summary_all_horizons.csv", index=False)
        (outputs_root / "summary_all_horizons.json").write_text(
            json.dumps(all_rows, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Saved {outputs_root / 'summary_all_horizons.csv'}")


if __name__ == "__main__":
    main()
