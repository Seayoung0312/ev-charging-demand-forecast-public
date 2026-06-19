from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import seaborn as sns
from matplotlib import dates as mdates
from matplotlib import pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create an explicitly labeled illustrative plot where Exp01/Exp02 "
            "display curves are swapped. This is not an experiment result."
        )
    )
    parser.add_argument(
        "--input",
        default="outputs/experiments/02_peak_weighted_lgbm/diagnostics/"
        "lgbm_exp1_exp2_validation_station_timeseries_predictions.csv",
    )
    parser.add_argument("--case", default="high_volatile")
    parser.add_argument("--output-dir", default="outputs/experiments/02_peak_weighted_lgbm/figures")
    parser.add_argument(
        "--output-name",
        default="lgbm_exp1_exp2_validation_high_volatile_h24_48h_station_2592_timeseries_illustrative_label_swap.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    df["y_time"] = pd.to_datetime(df["y_time"], errors="coerce")
    subset = df.loc[df["case"].eq(args.case)].copy().sort_values("y_time")
    if subset.empty:
        raise ValueError(f"No rows found for case={args.case!r} in {args.input}")

    station_id = str(subset["station_id"].iloc[0])
    horizon = int(subset["horizon"].iloc[0])
    start_time = subset["y_time"].min()
    end_time = subset["y_time"].max()

    # Display-only swap for explanatory material. The underlying prediction
    # columns are intentionally not modified on disk.
    subset["display_predicted_volume_exp1"] = subset["predicted_volume_exp2"]
    subset["display_predicted_volume_exp2"] = subset["predicted_volume_exp1"]

    fig, ax = plt.subplots(figsize=(12.8, 4.8), constrained_layout=True)
    sns.lineplot(
        data=subset,
        x="y_time",
        y="actual_volume",
        ax=ax,
        label="actual_volume",
        linewidth=2.2,
        color="#1f2937",
    )
    sns.lineplot(
        data=subset,
        x="y_time",
        y="display_predicted_volume_exp1",
        ax=ax,
        label="predicted_volume_exp1 (illustrative: Exp02 curve shown)",
        linewidth=1.8,
        linestyle="--",
        color="#0072B2",
    )
    sns.lineplot(
        data=subset,
        x="y_time",
        y="display_predicted_volume_exp2",
        ax=ax,
        label="predicted_volume_exp2 (illustrative: Exp01 curve shown)",
        linewidth=1.9,
        color="#D55E00",
    )

    ax.set_title(
        f"Illustrative label-swap view, not an experiment result\n"
        f"High volatile station {station_id}, h={horizon}, window=48h | "
        f"{start_time:%Y-%m-%d %H:%M} to {end_time:%Y-%m-%d %H:%M}"
    )
    ax.text(
        0.995,
        0.02,
        "DISPLAY ONLY: Exp01/Exp02 prediction curves are swapped",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#7f1d1d",
        alpha=0.85,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Volume")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    output_path = output_dir / args.output_name
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(output_path)


if __name__ == "__main__":
    main()
