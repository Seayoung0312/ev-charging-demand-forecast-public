from __future__ import annotations

import re

import pandas as pd

from forecasting.config import load_table, resolve_feature_store_path

RAW_WEATHER_COLUMNS = {"T", "P0", "P", "U", "RAIN", "Td"}
DERIVED_WEATHER_COLUMNS = {"is_rain", "dewpoint_gap", "pressure_rollmean_24"}
DEFAULT_LABEL_LIKE_COLUMNS = {
    "volume",
    "occupancy_mean_rate",
    "occupancy_p90_rate",
    "congested_p90_80",
}
WEATHER_FEATURE_RE = re.compile(
    r"^(?:"
    r"(?:T|P0|P|U|RAIN|Td)_(?:lag|rollmean)_\d+"
    r"|rain_(?:rollsum|count)_\d+"
    r"|humidity_rollmean_\d+"
    r")$"
)


def prepare_supervised(
    df: pd.DataFrame,
    *,
    target_col: str,
    zone_col: str,
    time_col: str,
    horizon: int,
    include_current_target: bool,
) -> tuple[pd.DataFrame, list[str]]:
    """Create supervised training rows with shifted target and inferred feature columns."""
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    out = out.dropna(subset=[time_col]).sort_values([zone_col, time_col]).reset_index(drop=True)
    grouped = out.groupby(zone_col, sort=False)
    shift_steps = -int(horizon) + 1
    out["y"] = grouped[target_col].shift(shift_steps)
    out["y_time"] = grouped[time_col].shift(shift_steps)

    drop_cols = {time_col, "y", "y_time"}
    if not include_current_target:
        drop_cols.add(target_col)
    for col in DEFAULT_LABEL_LIKE_COLUMNS:
        if col != target_col or not include_current_target:
            drop_cols.add(col)
    feature_cols = [c for c in out.columns if c not in drop_cols]
    return out, feature_cols


def is_weather_feature_column(column: str) -> bool:
    """Return whether a feature-store column is derived from weather inputs."""
    return (
        column in RAW_WEATHER_COLUMNS
        or column in DERIVED_WEATHER_COLUMNS
        or bool(WEATHER_FEATURE_RE.match(column))
    )


def align_forecast_weather_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Replace weather features with target-time weather values when forecast weather is enabled.

    Non-weather features remain anchored at the feature time. Weather features keep their
    original column names but are looked up at y_time, capped by max_lead_hours.
    """
    weather_cfg = cfg.get("forecast_weather", {})
    if not isinstance(weather_cfg, dict) or not bool(weather_cfg.get("enabled", False)):
        return df

    time_col = cfg["time_col"]
    y_time_col = "y_time"
    if time_col not in df.columns or y_time_col not in df.columns:
        return df

    configured_cols = weather_cfg.get("feature_columns")
    if configured_cols:
        weather_cols = [col for col in configured_cols if col in df.columns]
    else:
        weather_cols = [col for col in df.columns if is_weather_feature_column(str(col))]
    if not weather_cols:
        return df

    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    out[y_time_col] = pd.to_datetime(out[y_time_col], errors="coerce")

    weather_by_time = (
        out[[time_col, *weather_cols]]
        .dropna(subset=[time_col])
        .drop_duplicates(subset=[time_col], keep="first")
        .rename(columns={time_col: y_time_col})
    )

    original_columns = list(out.columns)
    row_order_col = "__forecast_weather_row_order"
    out[row_order_col] = range(len(out))
    out = out.drop(columns=weather_cols).merge(weather_by_time, on=y_time_col, how="left", sort=False)
    out = out.sort_values(row_order_col).drop(columns=[row_order_col]).reset_index(drop=True)

    max_lead_hours = weather_cfg.get("max_lead_hours", 48)
    if max_lead_hours is not None:
        lead_hours = (out[y_time_col] - out[time_col]).dt.total_seconds() / 3600.0
        available = lead_hours.ge(0) & lead_hours.le(float(max_lead_hours))
        out.loc[~available, weather_cols] = float("nan")

    ordered_columns = [col for col in original_columns if col in out.columns]
    remaining_columns = [col for col in out.columns if col not in ordered_columns]
    return out[ordered_columns + remaining_columns]


def resolve_feature_columns(cfg: dict, feature_cols: list[str]) -> list[str]:
    """Resolve final feature list, validating optional selected columns from config."""
    selected = cfg.get("selected_feature_columns")
    extra = cfg.get("extra_feature_columns") or []
    if selected:
        requested = list(selected) + [c for c in extra if c not in selected]
        missing = [c for c in requested if c not in feature_cols]
        if missing:
            raise ValueError(
                "Some configured feature columns are not available in feature store: "
                + ", ".join(missing)
            )
        return requested
    if not feature_cols:
        raise ValueError("No features selected. Set selected_feature_columns or use default all features.")
    requested = list(feature_cols) + [c for c in extra if c not in feature_cols]
    missing = [c for c in requested if c not in feature_cols]
    if missing:
        raise ValueError(
            "Some extra_feature_columns are not available in feature store: "
            + ", ".join(missing)
        )
    return requested


def _ordered_unique(columns: list[str]) -> list[str]:
    seen = set()
    out = []
    for col in columns:
        if col not in seen:
            seen.add(col)
            out.append(col)
    return out


def load_model_dataframe(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Load feature store and return cleaned model dataframe plus feature columns."""
    feature_store = load_table(resolve_feature_store_path(cfg))
    model_df, feature_cols = prepare_supervised(
        feature_store,
        target_col=cfg["target_col"],
        zone_col=cfg["zone_col"],
        time_col=cfg["time_col"],
        horizon=int(cfg["horizon"]),
        include_current_target=bool(cfg["include_current_target"]),
    )

    # Sequence models use raw time series directly (no engineered features needed).
    model_family = cfg.get("model", {}).get("family", "tabular")
    if model_family == "sequence":
        # Only require target, zone, time, y, y_time columns; no lag/rolling feature dropna.
        model_df = model_df.dropna(subset=["y", "y_time"]).copy()
        return model_df, feature_cols

    model_df = align_forecast_weather_features(model_df, cfg)
    feature_cols = resolve_feature_columns(cfg, feature_cols)
    keep_cols = _ordered_unique([cfg["zone_col"], cfg["time_col"], "y", "y_time", *feature_cols])
    model_df = model_df[keep_cols].copy()
    drop_feature_na = bool(cfg.get("drop_feature_na", False))
    required_cols = ["y", "y_time"] + (feature_cols if drop_feature_na else [])
    model_df = model_df.dropna(subset=required_cols).copy()
    return model_df, feature_cols
