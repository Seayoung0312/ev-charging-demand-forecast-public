from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

DEFAULT_TAIL_QUANTILES: tuple[float, ...] = (0.5, 0.75, 0.9, 0.95, 0.99)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MSE, RMSE, and MAE for predictions."""
    mse = mean_squared_error(y_true, y_pred)
    error = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "bias": float(np.mean(error)),
        "underprediction_rate": float(np.mean(error < 0)),
    }


def summarize_fold_metrics(fold_reports: list[dict]) -> dict[str, float]:
    """Aggregate fold-level numeric metrics into mean and standard deviation summary."""
    metric_keys: list[str] = []
    for report in fold_reports:
        for key, value in report.get("metrics", {}).items():
            if isinstance(value, (int, float, np.integer, np.floating)) and key not in metric_keys:
                metric_keys.append(key)

    summary: dict[str, float] = {}
    for key in metric_keys:
        values = np.asarray(
            [
                float(report["metrics"][key])
                for report in fold_reports
                if key in report.get("metrics", {}) and np.isfinite(float(report["metrics"][key]))
            ],
            dtype=float,
        )
        if len(values) == 0:
            summary[f"{key}_mean"] = float("nan")
            summary[f"{key}_std"] = float("nan")
        else:
            summary[f"{key}_mean"] = float(np.mean(values))
            summary[f"{key}_std"] = float(np.std(values))
    return summary


def tail_guarded_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    top5_weight: float = 0.05,
    top1_under_bias_weight: float = 0.10,
) -> dict[str, float]:
    """Compute peak-demand diagnostics used by Experiment 2 model selection."""
    y_true_arr, y_pred_arr = _finite_arrays(y_true, y_pred)
    if len(y_true_arr) == 0:
        return {
            "top5_rmse": float("nan"),
            "top5_mae": float("nan"),
            "top5_bias": float("nan"),
            "top1_rmse": float("nan"),
            "top1_mae": float("nan"),
            "top1_bias": float("nan"),
            "normal_q90_mae": float("nan"),
            "tail_guarded_score": float("nan"),
        }

    base = regression_metrics(y_true_arr, y_pred_arr)
    q90 = float(np.quantile(y_true_arr, 0.90))
    q95 = float(np.quantile(y_true_arr, 0.95))
    q99 = float(np.quantile(y_true_arr, 0.99))

    def _masked(mask: np.ndarray) -> dict[str, float]:
        if not bool(mask.any()):
            return {"rmse": float("nan"), "mae": float("nan"), "bias": float("nan")}
        return regression_metrics(y_true_arr[mask], y_pred_arr[mask])

    top5 = _masked(y_true_arr >= q95)
    top1 = _masked(y_true_arr >= q99)
    normal = _masked(y_true_arr <= q90)
    score = float(base["rmse"] + top5_weight * top5["rmse"] + top1_under_bias_weight * max(0.0, -top1["bias"]))
    return {
        "top5_rmse": float(top5["rmse"]),
        "top5_mae": float(top5["mae"]),
        "top5_bias": float(top5["bias"]),
        "top1_rmse": float(top1["rmse"]),
        "top1_mae": float(top1["mae"]),
        "top1_bias": float(top1["bias"]),
        "normal_q90_mae": float(normal["mae"]),
        "tail_guarded_score": score,
    }


def _finite_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return paired finite prediction arrays for diagnostic metrics."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true_arr.shape}, y_pred={y_pred_arr.shape}")
    mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    return y_true_arr[mask], y_pred_arr[mask]


def error_diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Compute prediction diagnostics. Bias is mean(prediction - actual)."""
    y_true_arr, y_pred_arr = _finite_arrays(y_true, y_pred)
    n = int(len(y_true_arr))
    if n == 0:
        return {
            "n": 0,
            "mse": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "bias": float("nan"),
            "underprediction_rate": float("nan"),
            "mean_y": float("nan"),
            "mean_prediction": float("nan"),
        }

    error = y_pred_arr - y_true_arr
    mse = float(np.mean(np.square(error)))
    return {
        "n": n,
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "underprediction_rate": float(np.mean(y_pred_arr < y_true_arr)),
        "mean_y": float(np.mean(y_true_arr)),
        "mean_prediction": float(np.mean(y_pred_arr)),
    }


def _clean_quantiles(quantiles: Sequence[float]) -> list[float]:
    cleaned = sorted({float(q) for q in quantiles})
    invalid = [q for q in cleaned if q <= 0.0 or q >= 1.0]
    if invalid:
        raise ValueError(f"Quantiles must be strictly between 0 and 1: {invalid}")
    return cleaned


def _quantile_label(q: float) -> str:
    return f"q{int(round(q * 1000)):03d}"


def _add_tail_row(
    rows: list[dict[str, float | int | str]],
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    bucket: str,
    bucket_type: str,
    q_low: float,
    q_high: float,
) -> None:
    if not bool(mask.any()):
        return
    row: dict[str, float | int | str] = {
        "bucket": bucket,
        "bucket_type": bucket_type,
        "q_low": float(q_low),
        "q_high": float(q_high),
        "y_low": float(np.min(y_true[mask])),
        "y_high": float(np.max(y_true[mask])),
    }
    row.update(error_diagnostics(y_true[mask], y_pred[mask]))
    rows.append(row)


def volume_tail_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    quantiles: Sequence[float] = DEFAULT_TAIL_QUANTILES,
    include_all: bool = True,
    include_quantile_buckets: bool = True,
    include_upper_tails: bool = True,
) -> list[dict[str, float | int | str]]:
    """Compute volume diagnostics by target-volume quantile.

    These metrics are intended for post-hoc diagnosis, not as default tuning
    objectives. Bias is mean(prediction - actual), so negative bias indicates
    systematic underprediction.
    """
    y_true_arr, y_pred_arr = _finite_arrays(y_true, y_pred)
    if len(y_true_arr) == 0:
        return []

    qs = _clean_quantiles(quantiles)
    q_values = {q: float(np.quantile(y_true_arr, q)) for q in qs}
    rows: list[dict[str, float | int | str]] = []

    if include_all:
        all_mask = np.ones(len(y_true_arr), dtype=bool)
        _add_tail_row(
            rows,
            y_true=y_true_arr,
            y_pred=y_pred_arr,
            mask=all_mask,
            bucket="all",
            bucket_type="all",
            q_low=0.0,
            q_high=1.0,
        )

    if include_quantile_buckets:
        edges = [0.0] + qs + [1.0]
        edge_values = [float(np.min(y_true_arr))] + [q_values[q] for q in qs] + [float(np.max(y_true_arr))]
        for idx in range(len(edges) - 1):
            q_low = edges[idx]
            q_high = edges[idx + 1]
            y_low = edge_values[idx]
            y_high = edge_values[idx + 1]
            if idx == 0:
                mask = y_true_arr <= y_high
            elif idx == len(edges) - 2:
                mask = y_true_arr > y_low
            else:
                mask = (y_true_arr > y_low) & (y_true_arr <= y_high)
            _add_tail_row(
                rows,
                y_true=y_true_arr,
                y_pred=y_pred_arr,
                mask=mask,
                bucket=f"{_quantile_label(q_low)}_{_quantile_label(q_high)}",
                bucket_type="quantile_bucket",
                q_low=q_low,
                q_high=q_high,
            )

    if include_upper_tails:
        for q in qs:
            threshold = q_values[q]
            mask = y_true_arr >= threshold
            _add_tail_row(
                rows,
                y_true=y_true_arr,
                y_pred=y_pred_arr,
                mask=mask,
                bucket=f"ge_{_quantile_label(q)}",
                bucket_type="upper_tail",
                q_low=q,
                q_high=1.0,
            )

    return rows
