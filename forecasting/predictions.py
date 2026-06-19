from __future__ import annotations

import numpy as np


def prediction_bounds(cfg: dict) -> tuple[float | None, float | None] | None:
    """Return optional prediction clipping bounds from config."""
    clip_cfg = cfg.get("prediction_clip") or cfg.get("target_bounds")
    if not isinstance(clip_cfg, dict) or not bool(clip_cfg.get("enabled", False)):
        return None
    lower = clip_cfg.get("lower")
    upper = clip_cfg.get("upper")
    return (
        float(lower) if lower is not None else None,
        float(upper) if upper is not None else None,
    )


def apply_prediction_bounds(y_pred, cfg: dict) -> np.ndarray:
    """Clip predictions to configured target bounds, if any."""
    pred = np.asarray(y_pred, dtype=float)
    bounds = prediction_bounds(cfg)
    if bounds is None:
        return pred
    lower, upper = bounds
    if lower is None and upper is None:
        return pred
    return np.clip(pred, lower, upper)
