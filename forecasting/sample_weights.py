from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def sample_weight_enabled(cfg: dict) -> bool:
    """Return whether fold-local sample weights are enabled."""
    return bool(cfg.get("sample_weight", {}).get("enabled", False))


def build_sample_weight(y: pd.Series | np.ndarray, cfg: dict) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Build sample weights from the current fold's training target.

    The thresholds are intentionally computed only from the training fold passed
    to this function. Validation labels are never used for weighting.
    """
    weight_cfg = cfg.get("sample_weight", {})
    if not bool(weight_cfg.get("enabled", False)):
        return None, {}

    strategy = str(weight_cfg.get("strategy", "target_quantile")).lower()
    if strategy != "target_quantile":
        raise ValueError(f"Unsupported sample_weight.strategy: {strategy}")

    y_arr = np.asarray(y, dtype=float)
    finite = np.isfinite(y_arr)
    if not finite.any():
        raise ValueError("Cannot build sample weights because the training target has no finite values.")

    quantiles = [float(q) for q in weight_cfg.get("quantiles", [0.9, 0.95, 0.99])]
    weights = [float(w) for w in weight_cfg.get("weights", [1.0, 2.0, 4.0, 8.0])]
    if len(weights) != len(quantiles) + 1:
        raise ValueError("sample_weight.weights must have len(sample_weight.quantiles) + 1 values.")
    if sorted(quantiles) != quantiles or any(q <= 0.0 or q >= 1.0 for q in quantiles):
        raise ValueError("sample_weight.quantiles must be sorted values strictly between 0 and 1.")

    thresholds = np.quantile(y_arr[finite], quantiles)
    out = np.full(len(y_arr), weights[0], dtype=float)
    previous = -np.inf
    for idx, threshold in enumerate(thresholds):
        mask = (y_arr > previous) & (y_arr <= threshold)
        out[mask] = weights[idx]
        previous = float(threshold)
    out[y_arr > thresholds[-1]] = weights[-1]

    missing_weight = float(weight_cfg.get("missing_weight", weights[0]))
    out[~finite] = missing_weight

    normalize = str(weight_cfg.get("normalize", "mean")).lower()
    if normalize == "mean":
        mean_weight = float(np.mean(out[finite]))
        if mean_weight > 0:
            out = out / mean_weight
    elif normalize in {"none", "false"}:
        pass
    else:
        raise ValueError(f"Unsupported sample_weight.normalize: {normalize}")

    metadata = {
        "strategy": strategy,
        "quantiles": quantiles,
        "thresholds": [float(x) for x in thresholds],
        "raw_weights": weights,
        "normalize": normalize,
        "mean_weight": float(np.mean(out[finite])),
        "min_weight": float(np.min(out[finite])),
        "max_weight": float(np.max(out[finite])),
    }
    return out, metadata
