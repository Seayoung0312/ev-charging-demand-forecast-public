from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import load_yaml
from forecasting.metrics import DEFAULT_TAIL_QUANTILES, volume_tail_diagnostics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize volume prediction errors by target-volume quantile."
    )
    parser.add_argument(
        "--experiments-root",
        default="outputs/experiments/volume",
        help="Root to scan recursively when --experiment-dir is not provided.",
    )
    parser.add_argument(
        "--experiment-dir",
        action="append",
        default=[],
        help="Experiment directory or prediction parquet path. Can be passed multiple times.",
    )
    parser.add_argument("--prediction-name", default="test_predictions.parquet")
    parser.add_argument("--output-dir", default="outputs/experiments/diagnostics")
    parser.add_argument("--output-prefix", default="volume_tail_diagnosis")
    parser.add_argument(
        "--quantiles",
        default=",".join(str(q) for q in DEFAULT_TAIL_QUANTILES),
        help="Comma-separated target quantiles used for buckets and upper-tail diagnostics.",
    )
    return parser.parse_args()


def parse_quantiles(raw: str) -> list[float]:
    values = [float(x.strip()) for x in raw.split(",") if x.strip()]
    return values or list(DEFAULT_TAIL_QUANTILES)


def discover_prediction_paths(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    for item in args.experiment_dir:
        path = Path(item)
        paths.append(path if path.suffix == ".parquet" else path / args.prediction_name)

    if not paths:
        root = Path(args.experiments_root)
        paths = sorted(root.glob(f"**/{args.prediction_name}")) if root.exists() else []

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def load_experiment_config(exp_dir: Path) -> dict[str, Any]:
    cfg_path = exp_dir / "experiment.yaml"
    if not cfg_path.exists():
        return {}
    try:
        return load_yaml(cfg_path)
    except Exception as exc:  # noqa: BLE001 - keep diagnosis best-effort.
        print(f"warning: failed to read {cfg_path}: {exc}", file=sys.stderr)
        return {}


def infer_horizon(exp_dir: Path, cfg: dict[str, Any]) -> int | None:
    if cfg.get("horizon") is not None:
        return int(cfg["horizon"])
    for part in exp_dir.parts:
        match = re.fullmatch(r"horizon(\d+)", part)
        if match:
            return int(match.group(1))
    return None


def infer_model(exp_dir: Path, cfg: dict[str, Any]) -> str:
    model_cfg = cfg.get("model", {})
    if isinstance(model_cfg, dict) and model_cfg.get("name"):
        return str(model_cfg["name"]).lower()
    name = str(cfg.get("experiment_name", exp_dir.name)).lower()
    for candidate in ("xgb", "lgbm", "arx", "ridge"):
        if candidate in name:
            return candidate
    return ""


def infer_preprocessing(exp_dir: Path, cfg: dict[str, Any]) -> str:
    name = str(cfg.get("experiment_name", exp_dir.name)).lower()
    feature_store = str(cfg.get("feature_store", {}).get("out_path", "")).lower()
    combined = f"{name} {feature_store}"
    if "as_is" in combined:
        return "as_is"
    if "to_be" in combined or "tobe" in combined:
        return "to_be"
    return ""


def rows_for_prediction_path(pred_path: Path, quantiles: list[float]) -> list[dict[str, Any]]:
    if not pred_path.exists():
        print(f"warning: prediction file not found, skipped: {pred_path}", file=sys.stderr)
        return []

    exp_dir = pred_path.parent
    cfg = load_experiment_config(exp_dir)
    df = pd.read_parquet(pred_path)
    required = {"y", "prediction"}
    missing = sorted(required - set(df.columns))
    if missing:
        print(f"warning: {pred_path} missing columns {missing}, skipped", file=sys.stderr)
        return []

    metric_rows = volume_tail_diagnostics(
        df["y"].to_numpy(),
        df["prediction"].to_numpy(),
        quantiles=quantiles,
    )
    experiment_name = str(cfg.get("experiment_name", exp_dir.name))
    metadata = {
        "target": str(cfg.get("target_col", "volume")),
        "horizon": infer_horizon(exp_dir, cfg),
        "experiment_name": experiment_name,
        "preprocessing": infer_preprocessing(exp_dir, cfg),
        "model": infer_model(exp_dir, cfg),
        "prediction_path": str(pred_path),
    }
    return [{**metadata, **row} for row in metric_rows]


def format_markdown_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def dataframe_to_markdown(df: pd.DataFrame, columns: list[str]) -> str:
    display = df.loc[:, [col for col in columns if col in df.columns]].copy()
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    lines = [header, separator]
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(format_markdown_value(row[col]) for col in display.columns) + " |")
    return "\n".join(lines)


def write_outputs(rows: list[dict[str, Any]], *, output_dir: Path, output_prefix: str) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{output_prefix}.csv"
    md_path = output_dir / f"{output_prefix}.md"

    df = pd.DataFrame(rows)
    if not df.empty:
        sort_cols = [
            col
            for col in ["target", "horizon", "preprocessing", "model", "experiment_name", "bucket_type", "q_low"]
            if col in df.columns
        ]
        df = df.sort_values(sort_cols).reset_index(drop=True)
    df.to_csv(csv_path, index=False)

    lines = [
        "# Volume Tail Diagnosis",
        "",
        "Bias is `mean(prediction - actual)`. Negative bias indicates underprediction.",
        "These metrics are post-hoc diagnostics and are not tuning objectives.",
        "",
    ]
    if df.empty:
        lines.append("No prediction files were found or no valid rows were available.")
    else:
        columns = [
            "target",
            "horizon",
            "preprocessing",
            "model",
            "experiment_name",
            "bucket",
            "bucket_type",
            "q_low",
            "q_high",
            "n",
            "rmse",
            "mae",
            "bias",
            "underprediction_rate",
            "mean_y",
            "mean_prediction",
        ]
        lines.append(dataframe_to_markdown(df, columns))
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main() -> None:
    args = parse_args()
    quantiles = parse_quantiles(args.quantiles)
    rows: list[dict[str, Any]] = []
    for pred_path in discover_prediction_paths(args):
        rows.extend(rows_for_prediction_path(pred_path, quantiles))

    csv_path, md_path = write_outputs(
        rows,
        output_dir=Path(args.output_dir),
        output_prefix=args.output_prefix,
    )
    print(f"Saved CSV: {csv_path}")
    print(f"Saved Markdown: {md_path}")
    print(f"Rows: {len(rows)}")


if __name__ == "__main__":
    main()
