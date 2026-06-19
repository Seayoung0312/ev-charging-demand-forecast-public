from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd

FEATURE_GROUP_ORDER = [
    "target_history",
    "weekly_history",
    "peak_memory",
    "target_time_profile",
    "spatial_context",
    "occupancy_history",
    "time",
    "weather",
    "station",
    "other",
]

PEAK_MEMORY_FEATURES = {
    "volume_rollmax_168",
    "volume_rollmax_336",
    "volume_rollq90_168",
    "volume_rollq90_336",
    "volume_lag1_to_rollmax_168_ratio",
    "volume_lag1_to_rollq90_168_ratio",
    "volume_lag1_to_rollmax_336_ratio",
    "volume_lag1_to_rollq90_336_ratio",
}

WEEKLY_HISTORY_FEATURES = {
    "volume_lag_168",
    "volume_lag_336",
    "volume_rollmean_168",
    "volume_rollmean_336",
    "volume_diff_168",
    "volume_diff_336",
    "volume_ratio_168",
    "volume_ratio_336",
}


def load_report(exp_dir: Path) -> dict | None:
    report_path = exp_dir / "report_tuned.json"
    if not report_path.exists():
        report_path = exp_dir / "report.json"
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def extract_tree_feature_importance(exp_dir: Path, *, model_name: str | None = None, top_n: int = 30) -> pd.DataFrame | None:
    """Aggregate fold feature importance for LGBM/XGB tuned models."""
    report = load_report(exp_dir)
    if report is None:
        return None
    resolved_model = str(model_name or report.get("model_name", "")).lower()
    if resolved_model not in {"lgbm", "xgb"}:
        return None

    feature_cols = list(report.get("used_feature_columns") or [])
    if not feature_cols:
        return None

    rows = []
    models_dir = exp_dir / "models_tuned"
    for model_path in sorted(models_dir.glob(f"{resolved_model}_fold*.pkl")):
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

    if not rows:
        return None
    return (
        pd.DataFrame(rows)
        .groupby("feature", as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def group_feature(feature: str) -> str:
    name = feature.lower()
    if name in PEAK_MEMORY_FEATURES or any(
        token in name
        for token in [
            "peak",
            "top1",
            "exceed",
            "tail",
            "rollq90",
            "lag1_to_rollmax",
            "lag1_to_rollq90",
        ]
    ):
        return "peak_memory"
    if name in WEEKLY_HISTORY_FEATURES:
        return "weekly_history"
    if "target_h" in name:
        return "target_time_profile"
    if name.startswith("spatial_") or name.startswith("taz_total_") or name.startswith("radius_"):
        return "spatial_context"
    if name.startswith("volume_") or name in {"volume", "target"}:
        return "target_history"
    if name.startswith("occupancy_") or "occupancy" in name:
        return "occupancy_history"
    if name in {
        "hour",
        "dayofweek",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dayofweek_sin",
        "dayofweek_cos",
        "month_sin",
        "month_cos",
    }:
        return "time"
    if any(
        token in name
        for token in [
            "temperature",
            "humidity",
            "pressure",
            "wind",
            "precip",
            "rain",
            "snow",
            "cloud",
            "weather",
        ]
    ):
        return "weather"
    if any(
        token in name
        for token in [
            "station",
            "latitude",
            "longitude",
            "charger",
            "connector",
            "facility",
            "region",
        ]
    ):
        return "station"
    return "other"
