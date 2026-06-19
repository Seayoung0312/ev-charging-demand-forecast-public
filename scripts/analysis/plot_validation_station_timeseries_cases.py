from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import dates as mdates
from matplotlib import pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass(frozen=True)
class WindowCase:
    case: str
    station_id: str
    start_time: pd.Timestamp
    end_time: pd.Timestamp
    mean_y: float
    std_y: float
    max_y: float
    min_y: float
    p95_y: float
    rmse: float
    mae: float
    bias: float
    x_imputed_rows: int
    target_imputed_rows: int
    n: int
    score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select low-steady and high-volatile validation windows and plot actual vs prediction."
    )
    parser.add_argument(
        "--predictions",
        default="outputs/experiments/02_peak_weighted_lgbm/predictions/lgbm_volume_validation_predictions.parquet",
    )
    parser.add_argument(
        "--horizon", type=int, default=24)
    parser.add_argument("--window-days", type=int, default=7)
    parser.add_argument(
        "--window-hours",
        type=int,
        default=None,
        help="Window length in hours. Overrides --window-days when provided.",
    )
    parser.add_argument("--low-mean-min", type=float, default=3.0)
    parser.add_argument("--low-mean-max", type=float, default=30.0)
    parser.add_argument("--low-p95-max", type=float, default=80.0)
    parser.add_argument("--low-window-min-std", type=float, default=0.5)
    parser.add_argument("--low-window-max-std", type=float, default=12.0)
    parser.add_argument("--candidate-stations", type=int, default=80)
    parser.add_argument(
        "--output-dir",
        default="outputs/experiments/02_peak_weighted_lgbm/figures",
    )
    parser.add_argument(
        "--diagnostics-dir",
        default="outputs/experiments/02_peak_weighted_lgbm/diagnostics",
    )
    parser.add_argument("--prefix", default="lgbm_peak_weighted_validation")
    return parser.parse_args()


def load_predictions(path: Path, *, horizon: int) -> pd.DataFrame:
    columns = ["station_id", "time", "y_time", "y", "prediction", "horizon", "fold", "valid_month"]
    df = pd.read_parquet(path, columns=columns)
    df = df.loc[df["horizon"].eq(horizon)].copy()
    if df.empty:
        raise ValueError(f"No predictions found for horizon={horizon}: {path}")
    df["station_id"] = df["station_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["y_time"] = pd.to_datetime(df["y_time"], errors="coerce")
    df = df.dropna(subset=["station_id", "time", "y_time", "y", "prediction"])
    return df.sort_values(["station_id", "y_time"]).reset_index(drop=True)


def station_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby("station_id")["y"]
        .agg(
            n="count",
            mean_y="mean",
            std_y="std",
            p50_y="median",
            p95_y=lambda s: s.quantile(0.95),
            p99_y=lambda s: s.quantile(0.99),
            max_y="max",
        )
        .reset_index()
    )
    out["std_y"] = out["std_y"].fillna(0.0)
    return out


def select_station_candidates(
    stats: pd.DataFrame,
    *,
    case: str,
    limit: int,
    low_mean_min: float,
    low_mean_max: float,
    low_p95_max: float,
    min_rows: int,
) -> list[str]:
    stats = stats.loc[stats["n"].ge(min_rows)].copy()
    if case == "low_steady":
        candidates = stats[
            stats["mean_y"].between(low_mean_min, low_mean_max)
            & stats["p95_y"].le(low_p95_max)
            & stats["std_y"].gt(0)
        ].copy()
        if candidates.empty:
            candidates = stats[
                stats["mean_y"].le(stats["mean_y"].quantile(0.35))
                & stats["std_y"].le(stats["std_y"].quantile(0.35))
            ].copy()
        candidates["station_score"] = (
            candidates["mean_y"].rank(pct=True)
            + candidates["std_y"].rank(pct=True)
            + candidates["p95_y"].rank(pct=True)
        )
        return candidates.sort_values("station_score").head(limit)["station_id"].tolist()

    if case == "high_volatile":
        candidates = stats.copy()
        candidates["station_score"] = (
            candidates["std_y"].rank(pct=True)
            + candidates["p99_y"].rank(pct=True)
            + candidates["max_y"].rank(pct=True)
        )
        return candidates.sort_values("station_score", ascending=False).head(limit)["station_id"].tolist()

    raise ValueError(f"Unsupported case: {case}")


def contiguous_window_metrics(
    group: pd.DataFrame,
    *,
    window_hours: int,
    case: str,
    low_mean_min: float,
    low_mean_max: float,
    low_p95_max: float,
    low_window_min_std: float,
    low_window_max_std: float,
) -> WindowCase | None:
    group = group.sort_values("y_time").reset_index(drop=True)
    if len(group) < window_hours:
        return None

    times = group["y_time"].to_numpy()
    actual = group["y"].to_numpy(dtype=float)
    pred = group["prediction"].to_numpy(dtype=float)
    expected_delta = np.timedelta64(window_hours - 1, "h")
    best: WindowCase | None = None

    for start in range(0, len(group) - window_hours + 1):
        end = start + window_hours
        if times[end - 1] - times[start] != expected_delta:
            continue

        window_df = group.iloc[start:end]
        y = actual[start:end]
        yhat = pred[start:end]
        mean_y = float(np.mean(y))
        std_y = float(np.std(y, ddof=0))
        max_y = float(np.max(y))
        min_y = float(np.min(y))
        p95_y = float(np.quantile(y, 0.95))
        residual = y - yhat
        rmse = float(np.sqrt(np.mean(residual**2)))
        mae = float(np.mean(np.abs(residual)))
        bias = float(np.mean(yhat - y))

        if case == "low_steady":
            if not (low_mean_min <= mean_y <= low_mean_max):
                continue
            if p95_y > low_p95_max or std_y > low_window_max_std:
                continue
            if std_y < low_window_min_std:
                continue
            score = std_y + 0.05 * mean_y + 0.01 * max_y
            better = best is None or score < best.score
        elif case == "high_volatile":
            spread = max_y - min_y
            score = std_y + 0.20 * spread + 0.05 * p95_y
            better = best is None or score > best.score
        else:
            raise ValueError(f"Unsupported case: {case}")

        if better:
            best = WindowCase(
                case=case,
                station_id=str(group.loc[start, "station_id"]),
                start_time=pd.Timestamp(times[start]),
                end_time=pd.Timestamp(times[end - 1]),
                mean_y=mean_y,
                std_y=std_y,
                max_y=max_y,
                min_y=min_y,
                p95_y=p95_y,
                rmse=rmse,
                mae=mae,
                bias=bias,
                x_imputed_rows=0,
                target_imputed_rows=0,
                n=window_hours,
                score=float(score),
            )

    return best


def select_window_case(
    df: pd.DataFrame,
    stats: pd.DataFrame,
    *,
    case: str,
    candidate_limit: int,
    window_hours: int,
    low_mean_min: float,
    low_mean_max: float,
    low_p95_max: float,
    low_window_min_std: float,
    low_window_max_std: float,
) -> WindowCase:
    station_ids = select_station_candidates(
        stats,
        case=case,
        limit=candidate_limit,
        low_mean_min=low_mean_min,
        low_mean_max=low_mean_max,
        low_p95_max=low_p95_max,
        min_rows=window_hours,
    )
    candidates = []
    for station_id in station_ids:
        group = df.loc[df["station_id"].eq(station_id)]
        window = contiguous_window_metrics(
            group,
            window_hours=window_hours,
            case=case,
            low_mean_min=low_mean_min,
            low_mean_max=low_mean_max,
            low_p95_max=low_p95_max,
            low_window_min_std=low_window_min_std,
            low_window_max_std=low_window_max_std,
        )
        if window is not None:
            candidates.append(window)

    if not candidates:
        raise RuntimeError(f"No valid {case} window found.")
    if case == "low_steady":
        return sorted(candidates, key=lambda item: item.score)[0]
    return sorted(candidates, key=lambda item: item.score, reverse=True)[0]


def plot_case(
    df: pd.DataFrame,
    case: WindowCase,
    *,
    horizon: int,
    window_hours: int,
    output_dir: Path,
    prefix: str,
) -> Path:
    subset = df[
        df["station_id"].eq(case.station_id)
        & df["y_time"].between(case.start_time, case.end_time)
    ].sort_values("y_time")

    case_label = "Low steady" if case.case == "low_steady" else "High volatile"
    fig, ax = plt.subplots(figsize=(12.2, 4.6), constrained_layout=True)
    sns.lineplot(data=subset, x="y_time", y="y", ax=ax, label="Actual volume", linewidth=2.0, color="#1f77b4")
    sns.lineplot(
        data=subset,
        x="y_time",
        y="prediction",
        ax=ax,
        label="Predicted volume",
        linewidth=1.8,
        color="#d62728",
    )
    ax.set_title(
        f"{case_label} station {case.station_id}, h={horizon}, window={window_hours}h\n"
        f"{case.start_time:%Y-%m-%d %H:%M} to {case.end_time:%Y-%m-%d %H:%M} | "
        f"RMSE={case.rmse:.2f}, MAE={case.mae:.2f}, bias={case.bias:.2f}"
    )
    ax.set_xlabel("")
    ax.set_ylabel("Volume")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    path = output_dir / f"{prefix}_{case.case}_h{horizon}_{window_hours}h_station_{case.station_id}_timeseries.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    diagnostics_dir = Path(args.diagnostics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    df = load_predictions(Path(args.predictions), horizon=args.horizon)
    stats = station_summary(df)
    window_hours = int(args.window_hours if args.window_hours is not None else args.window_days * 24)

    cases = [
        select_window_case(
            df,
            stats,
            case="low_steady",
            candidate_limit=args.candidate_stations,
            window_hours=window_hours,
            low_mean_min=args.low_mean_min,
            low_mean_max=args.low_mean_max,
            low_p95_max=args.low_p95_max,
            low_window_min_std=args.low_window_min_std,
            low_window_max_std=args.low_window_max_std,
        ),
        select_window_case(
            df,
            stats,
            case="high_volatile",
            candidate_limit=args.candidate_stations,
            window_hours=window_hours,
            low_mean_min=args.low_mean_min,
            low_mean_max=args.low_mean_max,
            low_p95_max=args.low_p95_max,
            low_window_min_std=args.low_window_min_std,
            low_window_max_std=args.low_window_max_std,
        ),
    ]

    artifacts = [
        plot_case(
            df,
            case,
            horizon=args.horizon,
            window_hours=window_hours,
            output_dir=output_dir,
            prefix=args.prefix,
        )
        for case in cases
    ]
    summary = pd.DataFrame([case.__dict__ for case in cases])
    summary.insert(1, "horizon", args.horizon)
    summary.insert(2, "window_hours", window_hours)
    summary_path = diagnostics_dir / f"{args.prefix}_station_timeseries_cases_h{args.horizon}_{window_hours}h.csv"
    summary.to_csv(summary_path, index=False)

    print("Saved artifacts:")
    print(summary_path)
    for artifact in artifacts:
        print(artifact)
    print("\nSelected cases:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
