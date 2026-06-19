from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


DEFAULT_FILL_COLUMNS = ["volume", "duration", "occupancy_rate", "occupancy_count", "e_price", "s_price"]
IMPUTE_OBSERVED = 0
IMPUTE_FFILL = 1
IMPUTE_TOD_MEAN = 2
IMPUTE_MISSING = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a feature-input station-hourly table for feature store generation."
    )
    parser.add_argument("--station-hourly-path", required=True, help="Raw/common station_hourly.parquet.")
    parser.add_argument("--out-path", required=True, help="Output feature_input_station_hourly.parquet.")
    parser.add_argument(
        "--fill-policy",
        choices=["none", "ffill", "limited_ffill", "limited_ffill_tod"],
        default="ffill",
        help="Feature fill policy. Default preserves the original unlimited station-level ffill behavior.",
    )
    parser.add_argument(
        "--max-staleness-hours",
        type=float,
        default=24.0,
        help="Maximum feature age retained by limited_ffill.",
    )
    parser.add_argument(
        "--add-missing-features",
        action="store_true",
        help="Add raw missing indicators and staleness-hours features.",
    )
    parser.add_argument(
        "--add-impute-method-features",
        action="store_true",
        help="Add integer imputation-method features: 0 observed, 1 ffill, 2 TOD mean, 3 still missing.",
    )
    parser.add_argument(
        "--trim-leading-target-missing",
        action="store_true",
        help="Drop each station's rows before the first observed target value.",
    )
    parser.add_argument(
        "--target-column",
        default="volume",
        help="Target column used for leading-missing trim.",
    )
    parser.add_argument(
        "--clip-outliers",
        action="store_true",
        help="Clip numeric fill columns by station-level quantiles and add *_outlier_flag features.",
    )
    parser.add_argument(
        "--clip-columns",
        nargs="+",
        default=DEFAULT_FILL_COLUMNS,
        help="Columns to clip when --clip-outliers is set. Missing columns are ignored.",
    )
    parser.add_argument("--clip-lower-quantile", type=float, default=0.001)
    parser.add_argument("--clip-upper-quantile", type=float, default=0.999)
    parser.add_argument(
        "--clip-min-observations",
        type=int,
        default=24,
        help="Minimum station observations required for station-specific clipping thresholds.",
    )
    parser.add_argument(
        "--fill-columns",
        nargs="+",
        default=DEFAULT_FILL_COLUMNS,
        help="Columns to forward fill within each station. Missing columns are ignored.",
    )
    parser.add_argument(
        "--missing-feature-columns",
        nargs="+",
        default=DEFAULT_FILL_COLUMNS,
        help="Columns for *_is_missing and *_staleness_hours features.",
    )
    parser.add_argument(
        "--outlier-flag-columns",
        nargs="+",
        default=DEFAULT_FILL_COLUMNS,
        help="Columns for *_outlier_flag features when --clip-outliers is set.",
    )
    return parser.parse_args()


def trim_leading_target_missing(
    df: pd.DataFrame,
    *,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop each station's pre-observation prefix based on the raw target."""
    if target_col not in df.columns:
        raise ValueError(f"target column not found for leading trim: {target_col}")

    frames = []
    rows = []
    for station_id, group in df.groupby("station_id", sort=False):
        observed = group[target_col].notna().to_numpy()
        if not observed.any():
            rows.append(
                {
                    "station_id": station_id,
                    "rows_before": int(len(group)),
                    "rows_after": 0,
                    "removed_leading_rows": int(len(group)),
                    "first_observed_time": None,
                }
            )
            continue
        first_idx = int(observed.argmax())
        trimmed = group.iloc[first_idx:].copy()
        frames.append(trimmed)
        rows.append(
            {
                "station_id": station_id,
                "rows_before": int(len(group)),
                "rows_after": int(len(trimmed)),
                "removed_leading_rows": int(first_idx),
                "first_observed_time": str(trimmed["time"].iloc[0]),
            }
        )

    if frames:
        out = pd.concat(frames, ignore_index=True)
    else:
        out = df.iloc[0:0].copy()
    return out, pd.DataFrame(rows)


def add_missing_features(out: pd.DataFrame, *, columns: list[str]) -> pd.DataFrame:
    enriched = out.copy()
    for col in columns:
        raw_missing = enriched[col].isna()
        last_observed_time = (
            enriched["time"]
            .where(~raw_missing)
            .groupby(enriched["station_id"], sort=False)
            .ffill()
        )
        staleness_hours = (enriched["time"] - last_observed_time).dt.total_seconds() / 3600.0
        enriched[f"{col}_is_missing"] = raw_missing.astype("int8")
        enriched[f"{col}_staleness_hours"] = staleness_hours
    return enriched


def add_outlier_flags_and_clip(
    out: pd.DataFrame,
    *,
    columns: list[str],
    lower_quantile: float,
    upper_quantile: float,
    min_observations: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clip observed values by station quantiles and expose clipping flags."""
    clipped = out.copy()
    counts: dict[str, int] = {}
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("clip quantiles must satisfy 0 <= lower < upper <= 1")

    for col in columns:
        if col not in clipped.columns:
            continue
        values = pd.to_numeric(clipped[col], errors="coerce")
        observed = pd.DataFrame({"station_id": clipped["station_id"], "value": values}).dropna(subset=["value"])
        if observed.empty:
            clipped[f"{col}_outlier_flag"] = 0
            counts[col] = 0
            continue

        station_counts = observed.groupby("station_id", sort=False)["value"].count()
        station_quantiles = (
            observed.groupby("station_id", sort=False)["value"]
            .quantile([lower_quantile, upper_quantile])
            .unstack()
            .rename(columns={lower_quantile: "lower", upper_quantile: "upper"})
        )
        station_quantiles.loc[station_counts < int(min_observations), ["lower", "upper"]] = float("nan")
        global_lower = float(observed["value"].quantile(lower_quantile))
        global_upper = float(observed["value"].quantile(upper_quantile))
        lower = clipped["station_id"].map(station_quantiles["lower"]).fillna(global_lower)
        upper = clipped["station_id"].map(station_quantiles["upper"]).fillna(global_upper)

        flag = values.notna() & ((values < lower) | (values > upper))
        clipped[f"{col}_outlier_flag"] = flag.astype("int8")
        clipped[col] = values.mask(values < lower, lower).mask(values > upper, upper)
        counts[col] = int(flag.sum())
    return clipped, counts


def causal_group_mean(values: pd.Series, df: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Return the mean of prior observed values within each key group."""
    observed = values.notna().astype("int64")
    numeric = pd.to_numeric(values, errors="coerce").fillna(0.0)
    group_keys = [df[key] for key in keys]
    cumulative_sum = numeric.groupby(group_keys, sort=False).cumsum()
    cumulative_count = observed.groupby(group_keys, sort=False).cumsum()
    prior_sum = cumulative_sum - numeric
    prior_count = cumulative_count - observed
    return prior_sum / prior_count.replace(0, float("nan"))


def apply_fill_policy(
    out: pd.DataFrame,
    *,
    columns: list[str],
    fill_policy: str,
    max_staleness_hours: float,
    add_impute_method_cols: bool,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Apply station-level fill and optional causal TOD fallback."""
    filled_out = out.copy()
    method_counts: dict[str, dict[str, int]] = {}
    if not columns or fill_policy == "none":
        for col in columns:
            if add_impute_method_cols:
                method = pd.Series(IMPUTE_OBSERVED, index=filled_out.index, dtype="int8")
                method.loc[filled_out[col].isna()] = IMPUTE_MISSING
                filled_out[f"{col}_impute_method"] = method
            method_counts[col] = {
                "observed": int(filled_out[col].notna().sum()),
                "ffill": 0,
                "tod_mean": 0,
                "still_missing": int(filled_out[col].isna().sum()),
            }
        return filled_out, method_counts

    if fill_policy not in {"ffill", "limited_ffill", "limited_ffill_tod"}:
        raise ValueError(f"Unsupported fill_policy: {fill_policy}")

    filled_out["_hour"] = filled_out["time"].dt.hour
    filled_out["_dayofweek"] = filled_out["time"].dt.dayofweek
    tod_hierarchy = [
        ["station_id", "_dayofweek", "_hour"],
        ["station_id", "_hour"],
        ["_dayofweek", "_hour"],
        ["_hour"],
    ]

    for col in columns:
        raw_values = pd.to_numeric(filled_out[col], errors="coerce")
        raw_missing = raw_values.isna()
        method = pd.Series(IMPUTE_OBSERVED, index=filled_out.index, dtype="int8")
        method.loc[raw_missing] = IMPUTE_MISSING

        ffilled = raw_values.groupby(filled_out["station_id"], sort=False).ffill()
        if fill_policy == "ffill":
            use_ffill = raw_missing & ffilled.notna()
        else:
            last_observed_time = (
                filled_out["time"]
                .where(raw_values.notna())
                .groupby(filled_out["station_id"], sort=False)
                .ffill()
            )
            staleness_hours = (filled_out["time"] - last_observed_time).dt.total_seconds() / 3600.0
            use_ffill = raw_missing & ffilled.notna() & staleness_hours.le(float(max_staleness_hours))

        values = raw_values.copy()
        values.loc[use_ffill] = ffilled.loc[use_ffill]
        method.loc[use_ffill] = IMPUTE_FFILL

        if fill_policy == "limited_ffill_tod":
            remaining = values.isna()
            for keys in tod_hierarchy:
                if not remaining.any():
                    break
                tod_mean = causal_group_mean(raw_values, filled_out, keys)
                use_tod = remaining & tod_mean.notna()
                values.loc[use_tod] = tod_mean.loc[use_tod]
                method.loc[use_tod] = IMPUTE_TOD_MEAN
                remaining = values.isna()

        method.loc[values.isna()] = IMPUTE_MISSING
        filled_out[col] = values
        if add_impute_method_cols:
            filled_out[f"{col}_impute_method"] = method

        method_counts[col] = {
            "observed": int((method == IMPUTE_OBSERVED).sum()),
            "ffill": int((method == IMPUTE_FFILL).sum()),
            "tod_mean": int((method == IMPUTE_TOD_MEAN).sum()),
            "still_missing": int((method == IMPUTE_MISSING).sum()),
        }

    return filled_out.drop(columns=["_hour", "_dayofweek"]), method_counts


def build_feature_input(
    station_hourly: pd.DataFrame,
    *,
    fill_columns: list[str],
    fill_policy: str = "ffill",
    max_staleness_hours: float = 24.0,
    add_missing_feature_cols: bool = False,
    add_impute_method_cols: bool = False,
    trim_leading_missing: bool = False,
    target_col: str = "volume",
    clip_outliers: bool = False,
    clip_columns: list[str] | None = None,
    missing_feature_columns: list[str] | None = None,
    outlier_flag_columns: list[str] | None = None,
    clip_lower_quantile: float = 0.001,
    clip_upper_quantile: float = 0.999,
    clip_min_observations: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"station_id", "time"}
    missing = sorted(required - set(station_hourly.columns))
    if missing:
        raise ValueError(f"station_hourly is missing columns: {missing}")
    if fill_policy not in {"none", "ffill", "limited_ffill", "limited_ffill_tod"}:
        raise ValueError(f"Unsupported fill_policy: {fill_policy}")

    out = station_hourly.copy()
    out["station_id"] = out["station_id"].astype(str)
    out["time"] = pd.to_datetime(out["time"], errors="coerce")
    out = out.dropna(subset=["time"]).sort_values(["station_id", "time"]).reset_index(drop=True)

    trim_summary = pd.DataFrame()
    if trim_leading_missing:
        out, trim_summary = trim_leading_target_missing(out, target_col=target_col)
        out = out.sort_values(["station_id", "time"]).reset_index(drop=True)

    existing_fill_columns = [col for col in fill_columns if col in out.columns]
    before = out[existing_fill_columns].isna().sum() if existing_fill_columns else pd.Series(dtype="int64")

    if add_missing_feature_cols and existing_fill_columns:
        missing_feature_set = set(missing_feature_columns or existing_fill_columns)
        out = add_missing_features(
            out,
            columns=[col for col in existing_fill_columns if col in missing_feature_set],
        )

    outlier_counts = {col: 0 for col in existing_fill_columns}
    if clip_outliers:
        out, clipped_counts = add_outlier_flags_and_clip(
            out,
            columns=[col for col in (clip_columns or existing_fill_columns) if col in existing_fill_columns],
            lower_quantile=float(clip_lower_quantile),
            upper_quantile=float(clip_upper_quantile),
            min_observations=int(clip_min_observations),
        )
        outlier_counts.update(clipped_counts)
        outlier_flag_set = set(outlier_flag_columns or [])
        drop_flag_cols = [
            f"{col}_outlier_flag"
            for col in existing_fill_columns
            if col not in outlier_flag_set and f"{col}_outlier_flag" in out.columns
        ]
        if drop_flag_cols:
            out = out.drop(columns=drop_flag_cols)

    out, method_counts = apply_fill_policy(
        out,
        columns=existing_fill_columns,
        fill_policy=fill_policy,
        max_staleness_hours=max_staleness_hours,
        add_impute_method_cols=add_impute_method_cols,
    )

    after = out[existing_fill_columns].isna().sum() if existing_fill_columns else pd.Series(dtype="int64")
    summary = pd.DataFrame(
        {
            "column": existing_fill_columns,
            "missing_before": [int(before[col]) for col in existing_fill_columns],
            "missing_after": [int(after[col]) for col in existing_fill_columns],
            "filled_by_ffill": [
                int(method_counts.get(col, {}).get("ffill", 0))
                for col in existing_fill_columns
            ],
            "filled_by_tod_mean": [
                int(method_counts.get(col, {}).get("tod_mean", 0))
                for col in existing_fill_columns
            ],
            "filled_by_policy": [int(before[col] - after[col]) for col in existing_fill_columns],
            "still_missing": [int(method_counts.get(col, {}).get("still_missing", after[col])) for col in existing_fill_columns],
            "outlier_clipped": [int(outlier_counts.get(col, 0)) for col in existing_fill_columns],
            "fill_policy": [fill_policy for _ in existing_fill_columns],
            "max_staleness_hours": [
                float(max_staleness_hours) if fill_policy in {"limited_ffill", "limited_ffill_tod"} else None
                for _ in existing_fill_columns
            ],
            "trimmed_leading_rows_total": [
                int(trim_summary["removed_leading_rows"].sum()) if not trim_summary.empty else 0
                for _ in existing_fill_columns
            ],
        }
    )
    return out, summary


def main() -> None:
    args = parse_args()
    station_hourly_path = Path(args.station_hourly_path)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    station_hourly = pd.read_parquet(station_hourly_path)
    feature_input, summary = build_feature_input(
        station_hourly,
        fill_columns=args.fill_columns,
        fill_policy=args.fill_policy,
        max_staleness_hours=float(args.max_staleness_hours),
        add_missing_feature_cols=bool(args.add_missing_features),
        add_impute_method_cols=bool(args.add_impute_method_features),
        trim_leading_missing=bool(args.trim_leading_target_missing),
        target_col=str(args.target_column),
        clip_outliers=bool(args.clip_outliers),
        clip_columns=args.clip_columns,
        missing_feature_columns=args.missing_feature_columns,
        outlier_flag_columns=args.outlier_flag_columns,
        clip_lower_quantile=float(args.clip_lower_quantile),
        clip_upper_quantile=float(args.clip_upper_quantile),
        clip_min_observations=int(args.clip_min_observations),
    )

    feature_input.to_parquet(out_path, index=False)
    summary_path = (
        out_path.with_name("feature_input_missing_summary.csv")
        if out_path.name == "feature_input_station_hourly.parquet"
        else out_path.with_name(f"{out_path.stem}_missing_summary.csv")
    )
    summary.to_csv(summary_path, index=False)

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "station_hourly_path": str(station_hourly_path),
        "out_path": str(out_path),
        "rows": int(len(feature_input)),
        "station_count": int(feature_input["station_id"].nunique()),
        "time_start": str(feature_input["time"].min()),
        "time_end": str(feature_input["time"].max()),
        "fill_policy": args.fill_policy,
        "fill_rule": (
            "raw missing preserved"
            if args.fill_policy == "none"
            else (
                f"station-level forward fill limited to {args.max_staleness_hours:g} hours; no backward fill"
                if args.fill_policy == "limited_ffill"
                else (
                    f"station-level forward fill limited to {args.max_staleness_hours:g} hours, then causal TOD mean fallback; no backward fill"
                    if args.fill_policy == "limited_ffill_tod"
                    else "station-level forward fill only; no backward fill"
                )
            )
        ),
        "max_staleness_hours": float(args.max_staleness_hours) if args.fill_policy in {"limited_ffill", "limited_ffill_tod"} else None,
        "missing_features_added": bool(args.add_missing_features),
        "impute_method_features_added": bool(args.add_impute_method_features),
        "impute_method_codes": {
            "observed": IMPUTE_OBSERVED,
            "ffill": IMPUTE_FFILL,
            "tod_mean": IMPUTE_TOD_MEAN,
            "still_missing": IMPUTE_MISSING,
        },
        "trim_leading_target_missing": bool(args.trim_leading_target_missing),
        "target_column": str(args.target_column),
        "clip_outliers": bool(args.clip_outliers),
        "clip_columns_requested": args.clip_columns,
        "missing_feature_columns": args.missing_feature_columns,
        "outlier_flag_columns": args.outlier_flag_columns,
        "clip_lower_quantile": float(args.clip_lower_quantile),
        "clip_upper_quantile": float(args.clip_upper_quantile),
        "clip_min_observations": int(args.clip_min_observations),
        "fill_columns_requested": args.fill_columns,
        "fill_columns_applied": summary["column"].tolist(),
        "missing_summary_path": str(summary_path),
    }
    out_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved feature input: {out_path}")
    print(f"Saved missing summary: {summary_path}")


if __name__ == "__main__":
    main()
