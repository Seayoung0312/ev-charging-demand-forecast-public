from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.diagnostics.buckets import (
    BUCKET_LABELS,
    BUCKET_ORDER,
    add_error_contribution,
    average_bucket_summary,
    normalize_bucket_metrics,
    upper_tail_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize LGBM volume error contribution by target-volume quantile bucket."
    )
    parser.add_argument(
        "--bucket-metrics",
        default=(
            "outputs/experiments/diagnostics/volume_lgbm_quantile_diagnosis/"
            "lgbm_volume_quantile_bucket_metrics.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/experiments/diagnostics/volume_lgbm_quantile_diagnosis",
    )
    return parser.parse_args()


def load_bucket_metrics(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing bucket metrics: {path}")
    return normalize_bucket_metrics(pd.read_csv(path))


def save_average_contribution_plot(avg: pd.DataFrame, output_dir: Path) -> Path:
    plot_data = avg.melt(
        id_vars=["bucket_label"],
        value_vars=["sample_share", "absolute_error_share", "squared_error_share"],
        var_name="metric",
        value_name="share",
    )
    labels = {
        "sample_share": "Sample share",
        "absolute_error_share": "Absolute error share",
        "squared_error_share": "Squared error share",
    }
    plot_data["metric"] = plot_data["metric"].map(labels)
    fig, ax = plt.subplots(figsize=(9.8, 5.2), constrained_layout=True)
    sns.barplot(data=plot_data, x="bucket_label", y="share", hue="metric", ax=ax)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("LGBM volume error contribution by target-volume bucket")
    ax.set_xlabel("Target volume quantile bucket")
    ax.set_ylabel("Share")
    ax.legend(title="")
    path = output_dir / "lgbm_volume_error_contribution_by_quantile.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_squared_error_share_plot(contribution: pd.DataFrame, output_dir: Path) -> Path:
    pivot = contribution.pivot(index="horizon", columns="bucket_label", values="squared_error_share")
    pivot = pivot[[BUCKET_LABELS[bucket] for bucket in BUCKET_ORDER]]
    colors = sns.color_palette("viridis", n_colors=len(pivot.columns))
    fig, ax = plt.subplots(figsize=(9.5, 5.0), constrained_layout=True)
    pivot.plot(kind="bar", stacked=True, color=colors, ax=ax)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Squared error share by horizon")
    ax.set_xlabel("Horizon")
    ax.set_ylabel("Squared error share")
    ax.legend(title="Target bucket", bbox_to_anchor=(1.02, 1), loc="upper left")
    path = output_dir / "lgbm_volume_squared_error_share_by_horizon.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def write_summary(avg: pd.DataFrame, tail: pd.DataFrame, output_dir: Path, artifacts: list[Path]) -> Path:
    avg_display = avg[
        ["bucket_label", "sample_share", "absolute_error_share", "squared_error_share", "mae", "rmse", "bias"]
    ]
    tail_avg = tail[tail["horizon"] == "avg"][
        ["segment", "sample_share", "absolute_error_share", "squared_error_share"]
    ]
    lines = [
        "# LGBM Volume Error Contribution Diagnosis",
        "",
        "Target: TO-BE LGBM validation predictions, summarized by target-volume quantile bucket.",
        "",
        "## Average Contribution Across Horizons",
        "",
        avg_display.to_csv(index=False, float_format="%.4f"),
        "## Upper-tail Contribution Across Horizons",
        "",
        tail_avg.to_csv(index=False, float_format="%.4f"),
        "## Slide Interpretation",
        "",
        "- Top 1%만 보는 대신 전체 분위수 구간에서 sample share와 error share를 비교한다.",
        "- 상위 volume 구간은 관측치 비중은 작지만 absolute error와 squared error 기여도가 매우 크다.",
        "- 따라서 LGBM의 RMSE 악화는 평균적 예측 실패라기보다 high-volume tail의 큰 오차가 주도하는 현상으로 해석하는 것이 더 타당하다.",
        "",
        "## Artifacts",
        "",
        *[f"- `{path}`" for path in artifacts],
        "",
    ]
    path = output_dir / "lgbm_volume_error_contribution_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bucket_metrics = load_bucket_metrics(Path(args.bucket_metrics))
    contribution = add_error_contribution(bucket_metrics)
    avg = average_bucket_summary(contribution)
    tail = upper_tail_summary(contribution)

    contribution_path = output_dir / "lgbm_volume_quantile_error_contribution.csv"
    avg_path = output_dir / "lgbm_volume_avg_error_contribution_by_quantile.csv"
    tail_path = output_dir / "lgbm_volume_tail_error_contribution_summary.csv"
    contribution.to_csv(contribution_path, index=False)
    avg.to_csv(avg_path, index=False)
    tail.to_csv(tail_path, index=False)

    artifacts = [
        contribution_path,
        avg_path,
        tail_path,
        save_average_contribution_plot(avg, output_dir),
        save_squared_error_share_plot(contribution, output_dir),
    ]
    summary_path = write_summary(avg, tail, output_dir, artifacts)
    artifacts.append(summary_path)

    print("Saved artifacts:")
    for path in artifacts:
        print(path)


if __name__ == "__main__":
    main()
