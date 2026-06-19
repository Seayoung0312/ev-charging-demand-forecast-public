from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.diagnostics.feature_importance import FEATURE_GROUP_ORDER, group_feature

DEFAULT_HORIZONS = [1, 3, 6, 12, 24]
FEATURE_GROUP_LABELS = {
    "target_history": "Target history",
    "weekly_history": "Weekly history",
    "peak_memory": "Peak memory",
    "occupancy_history": "Occupancy history",
    "time": "Time",
    "weather": "Weather",
    "station": "Station",
    "other": "Other",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot per-horizon tree feature importance.")
    parser.add_argument(
        "--model-root",
        default="outputs/experiments/02_peak_weighted_lgbm/models/volume",
        help="Root containing horizon*/<experiment-name>/feature_importance_top30.csv.",
    )
    parser.add_argument("--experiment-name", default="to_be_lgbm_peak_weighted_v1")
    parser.add_argument("--horizons", type=int, nargs="+", default=DEFAULT_HORIZONS)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument(
        "--combined-top-n",
        type=int,
        default=12,
        help="Top-N features per horizon for the combined subplot figure.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/experiments/02_peak_weighted_lgbm/figures",
        help="Directory for feature importance PNG files.",
    )
    parser.add_argument(
        "--diagnostics-dir",
        default="outputs/experiments/02_peak_weighted_lgbm/diagnostics",
        help="Directory for combined feature importance CSV.",
    )
    parser.add_argument("--prefix", default="lgbm_peak_weighted")
    return parser.parse_args()


def feature_group_palette(groups: list[str] | None = None) -> dict[str, tuple[float, float, float]]:
    selected = groups or FEATURE_GROUP_ORDER
    colors = sns.color_palette("tab10", n_colors=len(FEATURE_GROUP_ORDER))
    full_palette = dict(zip(FEATURE_GROUP_ORDER, colors))
    return {group: full_palette[group] for group in selected if group in full_palette}


def legend_handles(groups: list[str], palette: dict[str, tuple[float, float, float]]) -> list[plt.Line2D]:
    return [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            label=FEATURE_GROUP_LABELS.get(group, group),
            markerfacecolor=palette[group],
            markersize=9,
        )
        for group in groups
        if group in palette
    ]


def load_horizon_importance(model_root: Path, *, experiment_name: str, horizons: list[int]) -> pd.DataFrame:
    rows = []
    for horizon in horizons:
        path = model_root / f"horizon{horizon}" / experiment_name / "feature_importance_top30.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing feature importance CSV: {path}")
        df = pd.read_csv(path)
        required = {"feature", "importance"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        df = df.loc[:, ["feature", "importance"]].copy()
        df["horizon"] = horizon
        df["rank"] = range(1, len(df) + 1)
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out["feature_group"] = out["feature"].map(group_feature)
    out["importance_share_top30"] = out["importance"] / out.groupby("horizon")["importance"].transform("sum")
    return out


def save_horizon_plot(data: pd.DataFrame, *, horizon: int, top_n: int, output_dir: Path, prefix: str) -> Path:
    plot_data = data.loc[data["horizon"] == horizon].sort_values("importance", ascending=False).head(top_n)
    plot_data = plot_data.iloc[::-1].copy()
    groups = [group for group in FEATURE_GROUP_ORDER if group in set(plot_data["feature_group"])]
    palette = feature_group_palette(groups)
    colors = [palette[group] for group in plot_data["feature_group"]]

    height = max(5.2, 0.34 * len(plot_data) + 1.5)
    fig, ax = plt.subplots(figsize=(10.2, height), constrained_layout=True)
    ax.barh(plot_data["feature"], plot_data["importance"], color=colors)
    ax.set_title(f"Experiment 2 LGBM feature importance, horizon {horizon}")
    ax.set_xlabel("Mean split count across folds")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    handles = legend_handles(groups, palette)
    if handles:
        ax.legend(handles=handles, title="Feature group", loc="lower right")
    path = output_dir / f"{prefix}_horizon{horizon}_feature_importance_top{top_n}.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_combined_horizon_plot(
    data: pd.DataFrame,
    *,
    horizons: list[int],
    top_n: int,
    output_dir: Path,
    prefix: str,
) -> Path:
    ncols = 2
    nrows = math.ceil(len(horizons) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 4.4 * nrows), constrained_layout=True)
    flat_axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    used_groups: set[str] = set()
    palette = feature_group_palette()
    for ax, horizon in zip(flat_axes, horizons):
        plot_data = data.loc[data["horizon"] == horizon].sort_values("importance", ascending=False).head(top_n)
        plot_data = plot_data.iloc[::-1].copy()
        used_groups.update(plot_data["feature_group"].tolist())
        colors = [palette[group] for group in plot_data["feature_group"]]
        ax.barh(plot_data["feature"], plot_data["importance"], color=colors)
        ax.set_title(f"h={horizon}")
        ax.set_xlabel("Mean split count")
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", alpha=0.25)

    groups = [group for group in FEATURE_GROUP_ORDER if group in used_groups]
    handles = legend_handles(groups, palette)
    spare_axes = flat_axes[len(horizons) :]
    for ax in spare_axes:
        ax.set_axis_off()
    if handles and spare_axes:
        spare_axes[0].legend(handles=handles, title="Feature group", loc="center", frameon=True)
    elif handles:
        fig.legend(handles=handles, title="Feature group", loc="lower center", ncols=min(4, len(handles)))
    fig.suptitle("Experiment 2 LGBM feature importance by horizon", fontsize=15)
    path = output_dir / f"{prefix}_combined_feature_importance_top{top_n}.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    model_root = Path(args.model_root)
    output_dir = Path(args.output_dir)
    diagnostics_dir = Path(args.diagnostics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    importance = load_horizon_importance(model_root, experiment_name=args.experiment_name, horizons=args.horizons)
    csv_path = diagnostics_dir / f"{args.prefix}_feature_importance_by_horizon.csv"
    importance.to_csv(csv_path, index=False)

    artifacts = [
        save_horizon_plot(importance, horizon=horizon, top_n=args.top_n, output_dir=output_dir, prefix=args.prefix)
        for horizon in args.horizons
    ]
    artifacts.append(
        save_combined_horizon_plot(
            importance,
            horizons=args.horizons,
            top_n=args.combined_top_n,
            output_dir=output_dir,
            prefix=args.prefix,
        )
    )
    print("Saved artifacts:")
    print(csv_path)
    for artifact in artifacts:
        print(artifact)


if __name__ == "__main__":
    main()
