from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_ORDER = ["arx", "lgbm", "xgb"]
MODEL_LABELS = {"arx": "ARX", "lgbm": "LGBM", "xgb": "XGB"}
PREPROCESSOR_LABELS = {"as_is": "AS-IS", "to_be": "TO-BE"}
FEATURE_GROUP_ORDER = [
    "volume history",
    "calendar",
    "station/location",
    "occupancy/availability",
    "duration",
    "price",
    "weather",
    "data quality",
    "other",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create volume preprocessing-effect slide artifacts.")
    parser.add_argument(
        "--status-csv",
        default="outputs/experiments/runs/baseline_matrix_v1/status.csv",
        help="Baseline matrix status CSV.",
    )
    parser.add_argument(
        "--volume-root",
        default="outputs/experiments/volume",
        help="Volume experiment output root.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/experiments/diagnostics/volume_preprocessing_effect",
        help="Directory for CSV, Markdown, and plot outputs.",
    )
    return parser.parse_args()


def model_label(model_key: str) -> str:
    return MODEL_LABELS.get(model_key, model_key.upper())


def group_feature(feature: str) -> str:
    f = feature.lower()
    if f in {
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
        return "calendar"
    if f in {
        "charge_count",
        "slow_count",
        "fast_count",
        "longitude",
        "latitude",
        "fast_ratio",
        "slow_ratio",
        "has_fast",
    }:
        return "station/location"
    if f.startswith("volume_"):
        return "volume history"
    if f.startswith("duration"):
        return "duration"
    if f.startswith("occupancy") or f.startswith("available"):
        return "occupancy/availability"
    if "price" in f or f.startswith("s_price") or f.startswith("e_price"):
        return "price"
    if (
        f in {"t", "p", "u", "rain", "td", "is_rain", "dewpoint_gap"}
        or "rain" in f
        or "humidity" in f
        or "pressure" in f
        or f.startswith("t_")
        or f.startswith("u_")
    ):
        return "weather"
    if "missing" in f or "staleness" in f or "outlier" in f:
        return "data quality"
    return "other"


def load_volume_status(status_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(status_csv)
    required = {"target", "status", "horizon", "preprocessor", "model_key", "rmse_mean", "mae_mean"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Status CSV is missing columns: {missing}")
    volume = df[(df["target"] == "volume") & (df["status"].isin(["completed", "skipped_existing"]))].copy()
    if volume.empty:
        raise ValueError("No completed volume rows found in status CSV.")
    return volume


def build_preprocessing_effect(volume: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (horizon, model_key), group in volume.groupby(["horizon", "model_key"]):
        if set(group["preprocessor"]) < {"as_is", "to_be"}:
            continue
        as_is = group[group["preprocessor"] == "as_is"].iloc[0]
        to_be = group[group["preprocessor"] == "to_be"].iloc[0]
        rows.append(
            {
                "horizon": int(horizon),
                "model_key": model_key,
                "model": model_label(str(model_key)),
                "as_is_rmse": float(as_is["rmse_mean"]),
                "to_be_rmse": float(to_be["rmse_mean"]),
                "rmse_delta_abs": float(to_be["rmse_mean"] - as_is["rmse_mean"]),
                "rmse_delta_pct": float((to_be["rmse_mean"] - as_is["rmse_mean"]) / as_is["rmse_mean"] * 100.0),
                "as_is_mae": float(as_is["mae_mean"]),
                "to_be_mae": float(to_be["mae_mean"]),
                "mae_delta_abs": float(to_be["mae_mean"] - as_is["mae_mean"]),
                "mae_delta_pct": float((to_be["mae_mean"] - as_is["mae_mean"]) / as_is["mae_mean"] * 100.0),
                "as_is_n_features": int(as_is.get("n_features", 0)),
                "to_be_n_features": int(to_be.get("n_features", 0)),
            }
        )
    out = pd.DataFrame(rows)
    out["model_order"] = out["model_key"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    return out.sort_values(["horizon", "model_order"]).drop(columns=["model_order"]).reset_index(drop=True)


def report_path(volume_root: Path, horizon: int, preprocessor: str, model_key: str) -> Path:
    return volume_root / f"horizon{horizon}" / f"{preprocessor}_{model_key}_v1" / "report_tuned.json"


def build_fold_effect(effect: pd.DataFrame, volume_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in effect.iterrows():
        horizon = int(row["horizon"])
        model_key = str(row["model_key"])
        paths = {
            preprocessor: report_path(volume_root, horizon, preprocessor, model_key)
            for preprocessor in ["as_is", "to_be"]
        }
        if not all(path.exists() for path in paths.values()):
            continue
        reports = {key: json.loads(path.read_text(encoding="utf-8")) for key, path in paths.items()}
        fold_reports = {}
        for preprocessor, report in reports.items():
            fold_reports[preprocessor] = {int(item["fold"]): item for item in report.get("best_fold_reports", [])}
        fold_ids = sorted(set(fold_reports["as_is"]) & set(fold_reports["to_be"]))
        for fold_id in fold_ids:
            as_is = fold_reports["as_is"][fold_id]
            to_be = fold_reports["to_be"][fold_id]
            as_is_metrics = as_is["metrics"]
            to_be_metrics = to_be["metrics"]
            rows.append(
                {
                    "horizon": horizon,
                    "model_key": model_key,
                    "model": model_label(model_key),
                    "fold": fold_id,
                    "valid_month": str(to_be.get("valid_month", "")),
                    "as_is_rmse": float(as_is_metrics["rmse"]),
                    "to_be_rmse": float(to_be_metrics["rmse"]),
                    "rmse_delta_pct": float(
                        (to_be_metrics["rmse"] - as_is_metrics["rmse"]) / as_is_metrics["rmse"] * 100.0
                    ),
                    "as_is_mae": float(as_is_metrics["mae"]),
                    "to_be_mae": float(to_be_metrics["mae"]),
                    "mae_delta_pct": float(
                        (to_be_metrics["mae"] - as_is_metrics["mae"]) / as_is_metrics["mae"] * 100.0
                    ),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["model_order"] = out["model_key"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    return out.sort_values(["horizon", "model_order", "fold"]).drop(columns=["model_order"]).reset_index(drop=True)


def load_feature_importance(volume_root: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for path in volume_root.glob("horizon*/**/feature_importance_top30.csv"):
        horizon = int(next(part for part in path.parts if part.startswith("horizon")).replace("horizon", ""))
        experiment_name = path.parent.name
        preprocessor = "as_is" if experiment_name.startswith("as_is") else "to_be"
        model_key = "lgbm" if "lgbm" in experiment_name else "xgb"
        df = pd.read_csv(path)
        df["horizon"] = horizon
        df["experiment_name"] = experiment_name
        df["preprocessor"] = preprocessor
        df["model_key"] = model_key
        df["model"] = model_label(model_key)
        df["rank"] = range(1, len(df) + 1)
        df["feature_group"] = df["feature"].map(group_feature)
        df["importance_share_top30"] = df["importance"] / df["importance"].sum()
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["feature_group"] = pd.Categorical(out["feature_group"], categories=FEATURE_GROUP_ORDER, ordered=True)
    return out.sort_values(["horizon", "model_key", "preprocessor", "rank"]).reset_index(drop=True)


def feature_group_summary(feature_importance: pd.DataFrame) -> pd.DataFrame:
    if feature_importance.empty:
        return feature_importance
    per_experiment = (
        feature_importance.groupby(
            ["horizon", "model_key", "model", "preprocessor", "feature_group"],
            observed=True,
        )
        .agg(
            importance_share=("importance_share_top30", "sum"),
            appearances=("feature", "size"),
            avg_rank=("rank", "mean"),
        )
        .reset_index()
    )
    group_cols = ["model_key", "model", "preprocessor", "feature_group"]
    share_pivot = per_experiment.pivot_table(
        index=["horizon", "model_key", "model", "preprocessor"],
        columns="feature_group",
        values="importance_share",
        aggfunc="sum",
        fill_value=0.0,
        observed=True,
    )
    for group in FEATURE_GROUP_ORDER:
        if group not in share_pivot.columns:
            share_pivot[group] = 0.0
    share_pivot = share_pivot[FEATURE_GROUP_ORDER].reset_index()
    share_summary = (
        share_pivot.groupby(["model_key", "model", "preprocessor"], as_index=False)[FEATURE_GROUP_ORDER]
        .mean()
        .melt(
            id_vars=["model_key", "model", "preprocessor"],
            var_name="feature_group",
            value_name="top30_importance_share",
        )
    )
    appearance_summary = (
        per_experiment.groupby(group_cols, observed=True)
        .agg(appearances=("appearances", "sum"), avg_rank=("avg_rank", "mean"))
        .reset_index()
    )
    out = share_summary.merge(appearance_summary, on=group_cols, how="left")
    out["appearances"] = out["appearances"].fillna(0).astype(int)
    out["feature_group"] = pd.Categorical(out["feature_group"], categories=FEATURE_GROUP_ORDER, ordered=True)
    return out.sort_values(["model_key", "preprocessor", "feature_group"]).reset_index(drop=True)


def save_heatmaps(effect: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    for ax, metric, title in [
        (axes[0], "rmse_delta_pct", "RMSE change: TO-BE vs AS-IS (%)"),
        (axes[1], "mae_delta_pct", "MAE change: TO-BE vs AS-IS (%)"),
    ]:
        pivot = effect.pivot(index="horizon", columns="model", values=metric)
        pivot = pivot[[MODEL_LABELS[m] for m in MODEL_ORDER if MODEL_LABELS[m] in pivot.columns]]
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".1f",
            cmap="RdBu_r",
            center=0,
            linewidths=0.7,
            linecolor="white",
            cbar_kws={"label": "Delta %"},
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Model")
        ax.set_ylabel("Horizon")
    path = output_dir / "volume_delta_heatmaps.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_avg_delta_plot(effect: pd.DataFrame, output_dir: Path) -> Path:
    avg = (
        effect.groupby(["model_key", "model"], as_index=False)
        .agg(rmse_delta_pct=("rmse_delta_pct", "mean"), mae_delta_pct=("mae_delta_pct", "mean"))
        .sort_values("model_key", key=lambda s: s.map({m: i for i, m in enumerate(MODEL_ORDER)}))
    )
    plot_df = avg.melt(
        id_vars=["model_key", "model"],
        value_vars=["rmse_delta_pct", "mae_delta_pct"],
        var_name="metric",
        value_name="delta_pct",
    )
    plot_df["metric"] = plot_df["metric"].map({"rmse_delta_pct": "RMSE", "mae_delta_pct": "MAE"})
    fig, ax = plt.subplots(figsize=(7.6, 4.2), constrained_layout=True)
    sns.barplot(data=plot_df, x="model", y="delta_pct", hue="metric", palette=["#2B6CB0", "#38A169"], ax=ax)
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_title("Average preprocessing effect across horizons")
    ax.set_xlabel("Model")
    ax.set_ylabel("Delta % (TO-BE vs AS-IS)")
    ax.legend(title="")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3, fontsize=9)
    path = output_dir / "volume_avg_delta_by_model.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_feature_count_plot(effect: pd.DataFrame, output_dir: Path) -> Path:
    counts = (
        effect.groupby(["model_key", "model"], as_index=False)
        .agg(as_is_n_features=("as_is_n_features", "first"), to_be_n_features=("to_be_n_features", "first"))
        .sort_values("model_key", key=lambda s: s.map({m: i for i, m in enumerate(MODEL_ORDER)}))
    )
    plot_df = counts.melt(
        id_vars=["model_key", "model"],
        value_vars=["as_is_n_features", "to_be_n_features"],
        var_name="preprocessor",
        value_name="n_features",
    )
    plot_df["preprocessor"] = plot_df["preprocessor"].map(
        {"as_is_n_features": "AS-IS", "to_be_n_features": "TO-BE"}
    )
    fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    sns.barplot(data=plot_df, x="model", y="n_features", hue="preprocessor", palette=["#A0AEC0", "#2B6CB0"], ax=ax)
    ax.set_title("Feature set size used by each model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Number of selected features")
    ax.legend(title="")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=3, fontsize=9)
    path = output_dir / "volume_feature_count.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_fold_consistency_plot(fold_effect: pd.DataFrame, output_dir: Path) -> Path | None:
    if fold_effect.empty:
        return None
    data = fold_effect.copy()
    data["fold_label"] = "h" + data["horizon"].astype(str) + " f" + data["fold"].astype(str)
    data["model"] = pd.Categorical(data["model"], [MODEL_LABELS[m] for m in MODEL_ORDER], ordered=True)
    pivot = data.pivot(index="fold_label", columns="model", values="rmse_delta_pct")
    fig, ax = plt.subplots(figsize=(6.6, 7.0), constrained_layout=True)
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "RMSE Delta %"},
        ax=ax,
    )
    ax.set_title("Fold-level RMSE change")
    ax.set_xlabel("Model")
    ax.set_ylabel("Horizon / fold")
    path = output_dir / "volume_fold_consistency_rmse_delta.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_feature_group_plot(group_summary: pd.DataFrame, output_dir: Path) -> Path | None:
    if group_summary.empty:
        return None
    data = group_summary.copy()
    data = data[data["feature_group"].isin(FEATURE_GROUP_ORDER)]
    data["model_preprocessor"] = data["model"] + " " + data["preprocessor"].map(PREPROCESSOR_LABELS)
    data["feature_group"] = pd.Categorical(data["feature_group"], FEATURE_GROUP_ORDER, ordered=True)
    pivot = (
        data.pivot_table(
            index="model_preprocessor",
            columns="feature_group",
            values="top30_importance_share",
            aggfunc="sum",
            observed=True,
            fill_value=0,
        )
        .reindex(["LGBM AS-IS", "LGBM TO-BE", "XGB AS-IS", "XGB TO-BE"])
        .fillna(0)
    )
    fig, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    bottom = pd.Series(0.0, index=pivot.index)
    colors = sns.color_palette("tab10", n_colors=len(FEATURE_GROUP_ORDER))
    for group, color in zip(FEATURE_GROUP_ORDER, colors):
        values = pivot[group] if group in pivot.columns else 0
        ax.bar(pivot.index, values, bottom=bottom, label=group, color=color)
        bottom = bottom + values
    ax.set_title("Top-30 feature importance share by feature group")
    ax.set_xlabel("")
    ax.set_ylabel("Share within top-30 importance")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=0)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), title="Feature group")
    path = output_dir / "volume_feature_group_importance.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_top_feature_plot(feature_importance: pd.DataFrame, output_dir: Path, *, horizon: int = 3) -> Path | None:
    if feature_importance.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    palette = dict(zip(FEATURE_GROUP_ORDER, sns.color_palette("tab10", n_colors=len(FEATURE_GROUP_ORDER))))
    for ax, model_key in zip(axes, ["lgbm", "xgb"]):
        data = feature_importance[
            (feature_importance["horizon"] == horizon)
            & (feature_importance["preprocessor"] == "to_be")
            & (feature_importance["model_key"] == model_key)
        ].head(10)
        if data.empty:
            ax.set_axis_off()
            continue
        data = data.iloc[::-1]
        colors = [palette[str(group)] for group in data["feature_group"]]
        ax.barh(data["feature"], data["importance"], color=colors)
        ax.set_title(f"TO-BE {model_label(model_key)} h={horizon} top features")
        ax.set_xlabel("Importance")
        ax.set_ylabel("")
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", label=group, markerfacecolor=palette[group], markersize=9)
        for group in FEATURE_GROUP_ORDER
    ]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), title="Feature group")
    path = output_dir / f"volume_tobe_h{horizon}_top_features.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def save_as_is_to_be_top_feature_plot(
    feature_importance: pd.DataFrame,
    output_dir: Path,
    *,
    horizon: int = 3,
) -> Path | None:
    if feature_importance.empty:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), constrained_layout=True)
    palette = dict(zip(FEATURE_GROUP_ORDER, sns.color_palette("tab10", n_colors=len(FEATURE_GROUP_ORDER))))
    for row_idx, model_key in enumerate(["lgbm", "xgb"]):
        for col_idx, preprocessor in enumerate(["as_is", "to_be"]):
            ax = axes[row_idx, col_idx]
            data = feature_importance[
                (feature_importance["horizon"] == horizon)
                & (feature_importance["preprocessor"] == preprocessor)
                & (feature_importance["model_key"] == model_key)
            ].head(10)
            if data.empty:
                ax.set_axis_off()
                continue
            data = data.iloc[::-1]
            colors = [palette[str(group)] for group in data["feature_group"]]
            ax.barh(data["feature"], data["importance"], color=colors)
            ax.set_title(f"{model_label(model_key)} {PREPROCESSOR_LABELS[preprocessor]} h={horizon}")
            ax.set_xlabel("Importance")
            ax.set_ylabel("")
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", label=group, markerfacecolor=palette[group], markersize=9)
        for group in FEATURE_GROUP_ORDER
    ]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), title="Feature group")
    path = output_dir / f"volume_as_is_to_be_h{horizon}_top_features.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def write_markdown(
    *,
    output_dir: Path,
    effect: pd.DataFrame,
    fold_effect: pd.DataFrame,
    group_summary: pd.DataFrame,
    paths: list[Path | None],
) -> Path:
    avg = (
        effect.groupby("model", as_index=False)
        .agg(avg_rmse_delta_pct=("rmse_delta_pct", "mean"), avg_mae_delta_pct=("mae_delta_pct", "mean"))
        .round(1)
    )
    fold_summary = pd.DataFrame()
    if not fold_effect.empty:
        fold_summary = (
            fold_effect.groupby("model", as_index=False)
            .agg(
                rmse_improved_folds=("rmse_delta_pct", lambda s: int((s < 0).sum())),
                total_folds=("rmse_delta_pct", "size"),
                mae_improved_folds=("mae_delta_pct", lambda s: int((s < 0).sum())),
            )
            .sort_values("model")
        )

    def display_path(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(PROJECT_ROOT))
        except ValueError:
            return str(path)

    artifact_lines = [f"- `{display_path(path)}`" for path in paths if path is not None]
    lines = [
        "# Volume Preprocessing Effect Analysis",
        "",
        "Negative delta means TO-BE improved the metric relative to AS-IS.",
        "",
        "## Main Messages",
        "",
        "1. TO-BE preprocessing has little practical effect on ARX, but strongly improves LGBM/XGB.",
        "2. LGBM/XGB improvements are consistent across horizons and validation folds.",
        "3. ARX uses a narrow 19-feature autoregressive set; tree models use 101-104 richer operational features.",
        "4. Feature importance shows tree models use volume history plus calendar, station, occupancy, duration, price, and weather signals.",
        "5. RMSE improves more than MAE for tree models, motivating tail-error diagnosis as a next step.",
        "",
        "## Average Delta by Model",
        "",
        avg.to_csv(index=False, float_format="%.1f"),
        "## Fold Consistency",
        "",
        fold_summary.to_csv(index=False) if not fold_summary.empty else "No fold-level data available.",
        "## Artifacts",
        "",
        *artifact_lines,
        "",
    ]
    path = output_dir / "volume_preprocessing_effect_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    volume = load_volume_status(Path(args.status_csv))
    effect = build_preprocessing_effect(volume)
    fold_effect = build_fold_effect(effect, Path(args.volume_root))
    feature_importance = load_feature_importance(Path(args.volume_root))
    group_summary = feature_group_summary(feature_importance)

    effect_path = output_dir / "volume_preprocessing_effect.csv"
    fold_path = output_dir / "volume_fold_preprocessing_effect.csv"
    feature_path = output_dir / "volume_feature_importance_top30_long.csv"
    group_path = output_dir / "volume_feature_group_importance.csv"
    effect.to_csv(effect_path, index=False)
    fold_effect.to_csv(fold_path, index=False)
    feature_importance.to_csv(feature_path, index=False)
    group_summary.to_csv(group_path, index=False)

    paths: list[Path | None] = [
        effect_path,
        fold_path,
        feature_path,
        group_path,
        save_heatmaps(effect, output_dir),
        save_avg_delta_plot(effect, output_dir),
        save_feature_count_plot(effect, output_dir),
        save_fold_consistency_plot(fold_effect, output_dir),
        save_feature_group_plot(group_summary, output_dir),
        save_top_feature_plot(feature_importance, output_dir, horizon=3),
        save_as_is_to_be_top_feature_plot(feature_importance, output_dir, horizon=3),
    ]
    summary_path = write_markdown(
        output_dir=output_dir,
        effect=effect,
        fold_effect=fold_effect,
        group_summary=group_summary,
        paths=paths,
    )
    paths.append(summary_path)
    print("Saved artifacts:")
    for path in paths:
        if path is not None:
            print(path)


if __name__ == "__main__":
    main()
