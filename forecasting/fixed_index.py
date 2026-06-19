from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.config import load_table
from forecasting.data import align_forecast_weather_features, prepare_supervised


def get_fixed_index_cfg(cfg: dict) -> dict:
    """Return validation.fixed_index config, if present."""
    fixed_cfg = cfg.get("validation", {}).get("fixed_index", {})
    return fixed_cfg if isinstance(fixed_cfg, dict) else {}


def fixed_index_enabled(cfg: dict) -> bool:
    """Whether fixed-index validation is enabled for this experiment."""
    return bool(get_fixed_index_cfg(cfg).get("enabled", False))


def fixed_index_drop_feature_na(cfg: dict) -> bool:
    """Whether fixed-index validation should drop rows with selected feature NaNs."""
    return bool(get_fixed_index_cfg(cfg).get("drop_feature_na", False))


def fixed_index_paths(cfg: dict) -> tuple[str, str]:
    """Resolve fixed validation feature store and raw label station-hourly paths."""
    fixed_cfg = get_fixed_index_cfg(cfg)
    feature_store_path = str(fixed_cfg.get("feature_store_path", "")).strip()
    label_station_hourly_path = str(fixed_cfg.get("label_station_hourly_path", "")).strip()
    if not feature_store_path:
        raise KeyError("validation.fixed_index.feature_store_path is required when fixed_index.enabled=true")
    return feature_store_path, label_station_hourly_path


def load_raw_label_dataframe(cfg: dict, *, label_station_hourly_path: str) -> pd.DataFrame:
    """Build y/y_time from a raw station_hourly table without using imputed feature labels."""
    label_df = load_table(label_station_hourly_path)
    required = {cfg["zone_col"], cfg["time_col"], cfg["target_col"]}
    missing = sorted(required - set(label_df.columns))
    if missing:
        raise ValueError(f"Raw label station_hourly is missing columns: {missing}")

    label_df = label_df[[cfg["zone_col"], cfg["time_col"], cfg["target_col"]]].copy()
    label_df[cfg["zone_col"]] = label_df[cfg["zone_col"]].astype(str)
    label_df, _ = prepare_supervised(
        label_df,
        target_col=cfg["target_col"],
        zone_col=cfg["zone_col"],
        time_col=cfg["time_col"],
        horizon=int(cfg["horizon"]),
        include_current_target=False,
    )
    return label_df[[cfg["zone_col"], cfg["time_col"], "y", "y_time"]].rename(
        columns={"y": "raw_y", "y_time": "raw_y_time"}
    )


def load_fixed_eval_dataframe(cfg: dict, *, feature_cols: list[str]) -> pd.DataFrame:
    """Load a fixed validation feature store and merge fixed raw labels when configured."""
    feature_store_path, label_station_hourly_path = fixed_index_paths(cfg)
    feature_store = load_table(feature_store_path)
    feature_store[cfg["zone_col"]] = feature_store[cfg["zone_col"]].astype(str)
    eval_df, available_cols = prepare_supervised(
        feature_store,
        target_col=cfg["target_col"],
        zone_col=cfg["zone_col"],
        time_col=cfg["time_col"],
        horizon=int(cfg["horizon"]),
        include_current_target=bool(cfg["include_current_target"]),
    )

    missing = [col for col in feature_cols if col not in available_cols]
    if missing:
        raise ValueError("Fixed validation feature store is missing selected features: " + ", ".join(missing))

    if label_station_hourly_path:
        raw_labels = load_raw_label_dataframe(cfg, label_station_hourly_path=label_station_hourly_path)
        eval_df = eval_df.drop(columns=["y", "y_time"]).merge(
            raw_labels,
            on=[cfg["zone_col"], cfg["time_col"]],
            how="left",
            validate="one_to_one",
        )
        eval_df = eval_df.rename(columns={"raw_y": "y", "raw_y_time": "y_time"})

    eval_df = align_forecast_weather_features(eval_df, cfg)
    keep_cols = []
    for col in [cfg["zone_col"], cfg["time_col"], "y", "y_time", *feature_cols]:
        if col not in keep_cols:
            keep_cols.append(col)
    eval_df = eval_df[keep_cols].copy()
    return eval_df


def fixed_eval_masks(
    eval_df: pd.DataFrame,
    *,
    feature_cols: list[str],
    drop_feature_na: bool,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return target, feature, and evaluation masks for a fixed-index dataframe."""
    target_ok = eval_df[["y", "y_time"]].notna().all(axis=1)
    if drop_feature_na:
        feature_ok = eval_df[feature_cols].notna().all(axis=1)
    else:
        feature_ok = pd.Series(True, index=eval_df.index)
    return target_ok, feature_ok, target_ok & feature_ok


def finite_prediction_mask(y_true: pd.Series, y_pred: np.ndarray) -> np.ndarray:
    """Return rows with finite observed labels and finite predictions."""
    return np.isfinite(pd.to_numeric(y_true, errors="coerce").to_numpy(dtype=float)) & np.isfinite(y_pred)
