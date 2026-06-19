from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import dump_yaml, load_yaml, slugify
from forecasting.diagnostics.feature_importance import extract_tree_feature_importance


DEFAULT_HORIZONS = [1, 3, 6, 12, 24]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TO-BE LGBM models separately by station segment.")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--version", default="segmented_v1")
    parser.add_argument("--membership", default="outputs/all_station_best_candidate_membership.csv")
    parser.add_argument("--segment-column", default="demand_vol_2x2")
    parser.add_argument("--base-config", default="configs/bases/to_be.yaml")
    parser.add_argument("--model-config", default="configs/models/lgbm_full_basic.yaml")
    parser.add_argument("--horizons", type=int, nargs="+", default=DEFAULT_HORIZONS)
    parser.add_argument(
        "--disable-sample-weight",
        action="store_true",
        help="Disable sample_weight.enabled in the resolved model config while keeping all other model settings.",
    )
    parser.add_argument(
        "--enable-target-quantile-weight",
        action="store_true",
        help="Enable the standard target-quantile sample weighting scheme in the resolved model config.",
    )
    parser.add_argument(
        "--segments",
        nargs="+",
        default=None,
        help="Optional segment labels to run. If omitted, all segments are trained.",
    )
    parser.add_argument("--output-root", default="outputs/experiments/03_segmented_lgbm/volume")
    parser.add_argument(
        "--segment-data-root",
        default="data/experiments/feb2023_holdout/segments/demand_vol_2x2",
    )
    parser.add_argument(
        "--tuning-trials",
        type=int,
        default=0,
        help="Optional override for model_config tuning.n_trials.",
    )
    parser.add_argument("--overwrite-segment-data", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def segment_slug(value: str) -> str:
    return re.sub(r"_+", "_", slugify(value)).strip("_")


def read_station_set(path: Path) -> set[int]:
    df = pd.read_parquet(path, columns=["station_id"])
    return set(pd.to_numeric(df["station_id"], errors="coerce").dropna().astype(int).unique())


def validate_membership(membership_path: Path, *, segment_column: str) -> pd.DataFrame:
    membership = pd.read_csv(membership_path)
    required = {"station_id", segment_column}
    missing = sorted(required - set(membership.columns))
    if missing:
        raise ValueError(f"Membership file is missing columns: {missing}")

    membership = membership.copy()
    membership["station_id"] = pd.to_numeric(membership["station_id"], errors="coerce")
    if membership["station_id"].isna().any():
        raise ValueError("Membership file has non-numeric station_id values.")
    membership["station_id"] = membership["station_id"].astype(int)
    if membership["station_id"].duplicated().any():
        duplicated = membership.loc[membership["station_id"].duplicated(), "station_id"].head(10).tolist()
        raise ValueError(f"Membership file has duplicated station_id values: {duplicated}")
    if membership[segment_column].isna().any():
        raise ValueError(f"Membership file has missing segment labels in {segment_column}.")
    membership[segment_column] = membership[segment_column].astype(str)
    return membership


def write_filtered_feature_store(
    *,
    source_path: Path,
    out_path: Path,
    station_ids: set[int],
    overwrite: bool,
) -> tuple[int, int]:
    if out_path.exists() and not overwrite:
        existing = pd.read_parquet(out_path, columns=["station_id"])
        station_count = existing["station_id"].nunique()
        return int(len(existing)), int(station_count)

    df = pd.read_parquet(source_path)
    station_id_int = pd.to_numeric(df["station_id"], errors="coerce").astype("Int64")
    filtered = df.loc[station_id_int.isin(station_ids)].copy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_parquet(out_path, index=False)
    return int(len(filtered)), int(filtered["station_id"].nunique())


def prepare_segment_feature_stores(
    *,
    membership: pd.DataFrame,
    segment_column: str,
    base_cfg: dict,
    segment_data_root: Path,
    overwrite: bool,
) -> pd.DataFrame:
    train_source = Path(base_cfg["feature_store"]["out_path"])
    valid_source = Path(base_cfg["validation"]["fixed_index"]["feature_store_path"])
    rows: list[dict[str, Any]] = []

    train_station_set = read_station_set(train_source)
    valid_station_set = read_station_set(valid_source)

    for segment_value, group in membership.groupby(segment_column, sort=True):
        seg_slug = segment_slug(str(segment_value))
        station_ids = set(group["station_id"].astype(int).tolist())
        train_out = segment_data_root / seg_slug / "train" / "feature_store.parquet"
        valid_out = segment_data_root / seg_slug / "validation" / "feature_store.parquet"
        train_rows, train_stations = write_filtered_feature_store(
            source_path=train_source,
            out_path=train_out,
            station_ids=station_ids,
            overwrite=overwrite,
        )
        valid_rows, valid_stations = write_filtered_feature_store(
            source_path=valid_source,
            out_path=valid_out,
            station_ids=station_ids,
            overwrite=overwrite,
        )
        rows.append(
            {
                "segment": str(segment_value),
                "segment_slug": seg_slug,
                "membership_station_count": int(len(station_ids)),
                "train_feature_station_count": int(len(station_ids & train_station_set)),
                "validation_feature_station_count": int(len(station_ids & valid_station_set)),
                "train_rows": train_rows,
                "validation_rows": valid_rows,
                "train_feature_store": str(train_out),
                "validation_feature_store": str(valid_out),
                "train_written_station_count": train_stations,
                "validation_written_station_count": valid_stations,
            }
        )
    return pd.DataFrame(rows).sort_values("segment_slug").reset_index(drop=True)


def materialize_segment_base_config(
    *,
    base_cfg: dict,
    segment_row: pd.Series,
    output_root: Path,
    out_path: Path,
) -> Path:
    cfg = json.loads(json.dumps(base_cfg))
    cfg["feature_store"]["out_path"] = str(segment_row["train_feature_store"])
    cfg["validation"]["fixed_index"]["feature_store_path"] = str(segment_row["validation_feature_store"])
    cfg["outputs_root"] = str(output_root)
    cfg.setdefault("artifacts", {})["collect_validation_predictions"] = True
    dump_yaml(out_path, cfg)
    return out_path


def materialize_horizon_model_config(
    *,
    model_cfg: dict,
    horizon: int,
    fallback_model_config_path: Path,
    out_path: Path,
) -> Path:
    templates = model_cfg.get("horizon_feature_column_templates") or []
    if not templates:
        return fallback_model_config_path

    cfg = json.loads(json.dumps(model_cfg))
    templates = list(cfg.pop("horizon_feature_column_templates") or [])
    selected = list(cfg.get("selected_feature_columns") or [])
    for template in templates:
        column = str(template).format(horizon=int(horizon))
        if column not in selected:
            selected.append(column)
    cfg["selected_feature_columns"] = selected
    dump_yaml(out_path, cfg)
    return out_path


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


def experiment_dir(output_root: Path, *, horizon: int, experiment_name: str) -> Path:
    return output_root / f"horizon{int(horizon)}" / slugify(experiment_name)


def load_report(exp_dir: Path) -> dict[str, Any] | None:
    report_path = exp_dir / "report_tuned.json"
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def enable_target_quantile_weight(model_cfg: dict) -> None:
    model_cfg["sample_weight"] = {
        "enabled": True,
        "strategy": "target_quantile",
        "quantiles": [0.90, 0.95, 0.99],
        "weights": [1.0, 2.0, 4.0, 8.0],
        "normalize": "mean",
    }


def apply_target_specific_model_overrides(model_cfg: dict, *, target_col: str) -> None:
    if target_col != "occupancy_mean_rate":
        return
    tuning = model_cfg.get("tuning")
    if not isinstance(tuning, dict):
        tuning = {}
    tuning["metric"] = "mae_mean"
    tuning["direction"] = "minimize"
    model_cfg["tuning"] = tuning

    params = model_cfg.get("model", {}).get("params", {})
    if not isinstance(params, dict):
        params = {}
    params["objective"] = "regression_l1"
    model_cfg.setdefault("model", {})["params"] = params


def save_feature_importance(exp_dir: Path) -> pd.DataFrame | None:
    importance = extract_tree_feature_importance(exp_dir, top_n=30)
    if importance is None or importance.empty:
        return None
    out_path = exp_dir / "feature_importance_top30.csv"
    importance.to_csv(out_path, index=False)
    return importance


def load_prediction_artifact(
    *,
    exp_dir: Path,
    segment: str,
    segment_slug_value: str,
    horizon: int,
) -> pd.DataFrame | None:
    path = exp_dir / "predictions_fixed_validation.parquet"
    if not path.exists():
        return None
    pred = pd.read_parquet(path)
    if pred.empty:
        return None
    pred = pred.copy()
    pred["segment"] = segment
    pred["segment_slug"] = segment_slug_value
    pred["horizon"] = int(horizon)
    pred["experiment_dir"] = str(exp_dir.relative_to(PROJECT_ROOT))
    return pred


def row_from_report(
    *,
    segment: str,
    segment_slug_value: str,
    horizon: int,
    exp_dir: Path,
    target: str,
    status: str,
    elapsed_sec: float,
    log_path: Path | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "segment": segment,
        "segment_slug": segment_slug_value,
        "target": target,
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
            "rmse_std": summary.get("rmse_std"),
            "mae_mean": summary.get("mae_mean"),
            "mae_std": summary.get("mae_std"),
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


def main() -> int:
    args = parse_args()
    run_id = args.run_id or f"segmented_lgbm_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = PROJECT_ROOT / "outputs" / "experiments" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    membership_path = PROJECT_ROOT / args.membership
    base_config_path = PROJECT_ROOT / args.base_config
    model_config_path = PROJECT_ROOT / args.model_config
    output_root = PROJECT_ROOT / args.output_root
    segment_data_root = PROJECT_ROOT / args.segment_data_root

    membership = validate_membership(membership_path, segment_column=args.segment_column)
    if args.segments:
        requested = [str(segment) for segment in args.segments]
        available = set(membership[args.segment_column].astype(str))
        missing = [segment for segment in requested if segment not in available]
        if missing:
            raise ValueError(
                "Requested segments are not present in membership: "
                + ", ".join(missing)
                + f". Available: {', '.join(sorted(available))}"
            )
        membership = membership.loc[membership[args.segment_column].astype(str).isin(requested)].copy()

    base_cfg = load_yaml(base_config_path)
    model_cfg = load_yaml(model_config_path)
    if int(args.tuning_trials or 0) > 0:
        tuning_cfg = model_cfg.get("tuning")
        if not isinstance(tuning_cfg, dict):
            tuning_cfg = {}
        tuning_cfg["n_trials"] = int(args.tuning_trials)
        model_cfg["tuning"] = tuning_cfg
    target_col = str(base_cfg.get("target_col", "volume"))
    apply_target_specific_model_overrides(model_cfg, target_col=target_col)
    if args.enable_target_quantile_weight:
        enable_target_quantile_weight(model_cfg)
    if args.disable_sample_weight:
        sample_weight_cfg = model_cfg.get("sample_weight")
        if not isinstance(sample_weight_cfg, dict):
            sample_weight_cfg = {}
        sample_weight_cfg["enabled"] = False
        model_cfg["sample_weight"] = sample_weight_cfg
    segment_summary = prepare_segment_feature_stores(
        membership=membership,
        segment_column=args.segment_column,
        base_cfg=base_cfg,
        segment_data_root=segment_data_root,
        overwrite=bool(args.overwrite_segment_data),
    )
    segment_summary_path = run_dir / "segment_feature_store_summary.csv"
    segment_summary.to_csv(segment_summary_path, index=False)

    coverage = {
        "membership_path": str(membership_path.relative_to(PROJECT_ROOT)),
        "segment_column": args.segment_column,
        "membership_station_count": int(membership["station_id"].nunique()),
        "segments": segment_summary.to_dict(orient="records"),
        "base_config": args.base_config,
        "model_config": args.model_config,
        "target_col": target_col,
        "output_root": args.output_root,
        "version": args.version,
        "horizons": args.horizons,
        "segments_filter": args.segments,
        "disable_sample_weight": bool(args.disable_sample_weight),
        "enable_target_quantile_weight": bool(args.enable_target_quantile_weight),
    }
    (run_dir / "run_config.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    print("Segment feature-store summary:")
    print(segment_summary.to_string(index=False))
    if args.dry_run:
        print(f"Dry run complete. Saved summary: {segment_summary_path.relative_to(PROJECT_ROOT)}")
        return 0

    rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    importance_frames: list[pd.DataFrame] = []
    status_path = run_dir / "status.csv"
    for _, segment_row in segment_summary.iterrows():
        seg = str(segment_row["segment"])
        seg_slug = str(segment_row["segment_slug"])
        base_path = materialize_segment_base_config(
            base_cfg=base_cfg,
            segment_row=segment_row,
            output_root=output_root,
            out_path=run_dir / "resolved_configs" / f"base_{seg_slug}.yaml",
        )
        for horizon in args.horizons:
            experiment_name = f"to_be_lgbm_segment_{seg_slug}_{args.version}"
            exp_dir = experiment_dir(output_root, horizon=horizon, experiment_name=experiment_name)
            started = datetime.now()
            if (exp_dir / "report_tuned.json").exists():
                row = row_from_report(
                    segment=seg,
                    segment_slug_value=seg_slug,
                    horizon=int(horizon),
                    exp_dir=exp_dir,
                    target=str(base_cfg.get("target_col", "volume")),
                    status="skipped_existing",
                    elapsed_sec=0.0,
                )
                rows.append(row)
                pred = load_prediction_artifact(
                    exp_dir=exp_dir,
                    segment=seg,
                    segment_slug_value=seg_slug,
                    horizon=int(horizon),
                )
                if pred is not None:
                    prediction_frames.append(pred)
                importance = save_feature_importance(exp_dir)
                if importance is not None:
                    importance = importance.copy()
                    importance["segment"] = seg
                    importance["segment_slug"] = seg_slug
                    importance["horizon"] = int(horizon)
                    importance["experiment_dir"] = str(exp_dir.relative_to(PROJECT_ROOT))
                    importance_frames.append(importance)
                write_status_csv(rows, status_path)
                continue

            log_path = run_dir / "logs" / "training" / seg_slug / f"h{horizon}_{experiment_name}.log"
            horizon_model_config_path = materialize_horizon_model_config(
                model_cfg=model_cfg,
                horizon=int(horizon),
                fallback_model_config_path=model_config_path,
                out_path=run_dir / "resolved_configs" / f"model_h{horizon}.yaml",
            )
            command = [
                sys.executable,
                "scripts/training/tune_forecasting.py",
                "--experiment-name",
                experiment_name,
                "--base-config",
                str(base_path.relative_to(PROJECT_ROOT)),
                "--model-config",
                str(horizon_model_config_path.relative_to(PROJECT_ROOT)),
                "--horizon",
                str(horizon),
            ]
            print(f"\n=== Running segment={seg} horizon={horizon} ===", flush=True)
            rc = run_command(command, log_path=log_path)
            elapsed = (datetime.now() - started).total_seconds()
            status = "completed" if rc == 0 and (exp_dir / "report_tuned.json").exists() else f"failed_rc_{rc}"
            if status == "completed":
                importance = save_feature_importance(exp_dir)
                if importance is not None:
                    importance = importance.copy()
                    importance["segment"] = seg
                    importance["segment_slug"] = seg_slug
                    importance["horizon"] = int(horizon)
                    importance["experiment_dir"] = str(exp_dir.relative_to(PROJECT_ROOT))
                    importance_frames.append(importance)
                pred = load_prediction_artifact(
                    exp_dir=exp_dir,
                    segment=seg,
                    segment_slug_value=seg_slug,
                    horizon=int(horizon),
                )
                if pred is not None:
                    prediction_frames.append(pred)
            row = row_from_report(
                segment=seg,
                segment_slug_value=seg_slug,
                horizon=int(horizon),
                exp_dir=exp_dir,
                target=str(base_cfg.get("target_col", "volume")),
                status=status,
                elapsed_sec=elapsed,
                log_path=log_path,
            )
            rows.append(row)
            write_status_csv(rows, status_path)
            if status != "completed" and not args.continue_on_error:
                return 1

    report_lines = [
        "# Segmented LGBM Run",
        "",
        f"- Run ID: `{run_id}`",
        f"- Version: `{args.version}`",
        f"- Membership: `{args.membership}`",
        f"- Segment column: `{args.segment_column}`",
        f"- Base config: `{args.base_config}`",
        f"- Model config: `{args.model_config}`",
        f"- Disable sample weight: `{bool(args.disable_sample_weight)}`",
        f"- Enable target-quantile weight: `{bool(args.enable_target_quantile_weight)}`",
        f"- Output root: `{args.output_root}`",
        f"- Status CSV: `{status_path.relative_to(PROJECT_ROOT)}`",
        "",
        "## Segment Feature Stores",
        "",
        segment_summary.to_csv(index=False),
        "## Status",
        "",
        pd.DataFrame(rows).to_csv(index=False) if rows else "_No training rows._",
        "",
    ]
    canonical_root = output_root.parent
    if prediction_frames:
        predictions = pd.concat(prediction_frames, ignore_index=True)
        run_prediction_path = run_dir / "predictions" / "segmented_validation_predictions.parquet"
        canonical_prediction_path = canonical_root / "predictions" / f"{args.version}_validation_predictions.parquet"
        run_prediction_path.parent.mkdir(parents=True, exist_ok=True)
        canonical_prediction_path.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_parquet(run_prediction_path, index=False)
        predictions.to_parquet(canonical_prediction_path, index=False)
        report_lines.extend(
            [
                "## Consolidated Predictions",
                "",
                f"- Run artifact: `{run_prediction_path.relative_to(PROJECT_ROOT)}`",
                f"- Canonical artifact: `{canonical_prediction_path.relative_to(PROJECT_ROOT)}`",
                "",
            ]
        )
    if importance_frames:
        importance_all = pd.concat(importance_frames, ignore_index=True)
        run_importance_path = run_dir / "feature_importance" / "feature_importance_top30_by_segment_horizon.csv"
        canonical_importance_path = canonical_root / "diagnostics" / f"{args.version}_feature_importance_top30_by_segment_horizon.csv"
        run_importance_path.parent.mkdir(parents=True, exist_ok=True)
        canonical_importance_path.parent.mkdir(parents=True, exist_ok=True)
        importance_all.to_csv(run_importance_path, index=False)
        importance_all.to_csv(canonical_importance_path, index=False)
        report_lines.extend(
            [
                "## Consolidated Feature Importance",
                "",
                f"- Run artifact: `{run_importance_path.relative_to(PROJECT_ROOT)}`",
                f"- Canonical artifact: `{canonical_importance_path.relative_to(PROJECT_ROOT)}`",
                "",
            ]
        )
    (run_dir / "SEGMENTED_LGBM_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved status: {status_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
