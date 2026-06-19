from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from station_preprocessing_utils import (
    OUTPUT_VARIABLES,
    aggregate_station_hourly,
    build_hour_index,
    parse_timestamp_arg,
    read_charge_file,
    read_station_info,
    replace_iqr_outliers,
    write_station_hourly_parquet,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build to-be station-hour train data from UrbanEV station files.")
    parser.add_argument("--raw-root", default="data/raw/urbanev")
    parser.add_argument("--out-dir", default="data/experiments/feb2023_holdout/train/to_be_initial")
    parser.add_argument("--start", default="2022-09-01", help="Optional inclusive timestamp for filtering/output.")
    parser.add_argument("--end", default="2023-02-01", help="Optional exclusive timestamp for filtering/output.")
    parser.add_argument("--pre-trim-missing-threshold", type=float, default=0.60)
    parser.add_argument("--missing-ex-short-threshold", type=float, default=0.15)
    parser.add_argument("--long-gap-ratio-threshold", type=float, default=0.08)
    parser.add_argument("--max-missing-run-minutes", type=float, default=8500.0)
    parser.add_argument("--freq-minutes", type=int, default=5)
    parser.add_argument("--short-gap-minutes", type=int, default=60)
    parser.add_argument("--long-gap-minutes", type=int, default=240)
    parser.add_argument("--instantaneous-minute", type=int, default=0)
    parser.add_argument("--iqr-k", type=float, default=4.0)
    parser.add_argument("--limit-stations", type=int, default=0, help="Optional smoke-test candidate station limit.")
    return parser.parse_args()


def summarize_missing_runs(
    df: pd.DataFrame,
    *,
    freq_minutes: int,
    short_gap_minutes: int,
    long_gap_minutes: int,
) -> dict[str, object]:
    if df.empty:
        return {
            "n_rows": 0,
            "t_start": "",
            "t_end": "",
            "target_missing_rows": 0,
            "short_gap_rows": 0,
            "missing_excluding_short_gap_rows": 0,
            "long_gap_rows": 0,
            "max_missing_run_minutes": 0.0,
            "raw_missing_ratio": np.nan,
            "short_gap_ratio": np.nan,
            "missing_ratio_excluding_short_gap": np.nan,
            "long_gap_missing_ratio": np.nan,
        }

    work = df[["time", "volume"]].sort_values("time").copy()
    is_missing = work["volume"].isna()
    run_id = is_missing.ne(is_missing.shift()).cumsum()
    run_rows = is_missing.groupby(run_id, sort=False).transform("size")
    missing_run_minutes = run_rows * int(freq_minutes)

    is_short_gap = is_missing & (missing_run_minutes < int(short_gap_minutes))
    is_long_gap = is_missing & (missing_run_minutes >= int(long_gap_minutes))
    is_missing_excluding_short_gap = is_missing & ~is_short_gap

    n_rows = int(len(work))
    target_missing_rows = int(is_missing.sum())
    short_gap_rows = int(is_short_gap.sum())
    missing_excluding_short_gap_rows = int(is_missing_excluding_short_gap.sum())
    long_gap_rows = int(is_long_gap.sum())
    max_missing_run_minutes = float(missing_run_minutes[is_missing].max()) if target_missing_rows else 0.0

    return {
        "n_rows": n_rows,
        "t_start": str(work["time"].min()),
        "t_end": str(work["time"].max()),
        "target_missing_rows": target_missing_rows,
        "short_gap_rows": short_gap_rows,
        "missing_excluding_short_gap_rows": missing_excluding_short_gap_rows,
        "long_gap_rows": long_gap_rows,
        "max_missing_run_minutes": max_missing_run_minutes,
        "raw_missing_ratio": target_missing_rows / n_rows,
        "short_gap_ratio": short_gap_rows / n_rows,
        "missing_ratio_excluding_short_gap": missing_excluding_short_gap_rows / n_rows,
        "long_gap_missing_ratio": long_gap_rows / n_rows,
    }


def trim_leading_trailing_target_missing(df: pd.DataFrame) -> pd.DataFrame:
    work = df.sort_values("time")
    has_value = work["volume"].notna().to_numpy()
    if not has_value.any():
        return work.iloc[0:0].copy()
    first = int(np.argmax(has_value))
    last = len(has_value) - 1 - int(np.argmax(has_value[::-1]))
    return work.iloc[first : last + 1].copy()


def evaluate_station_filter(
    *,
    path: Path,
    station_id: int,
    tazid: int,
    args: argparse.Namespace,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
) -> dict[str, object]:
    if not path.exists():
        return {"station_id": station_id, "TAZID": tazid, "keep": False, "drop_reason": "missing_charge_file"}

    df = read_charge_file(path, usecols=["time", "volume"], start=start, end=end)
    if df.empty:
        return {"station_id": station_id, "TAZID": tazid, "keep": False, "drop_reason": "empty_after_time_filter"}

    pre_trim_missing_ratio = float(df["volume"].isna().mean())
    base = {
        "station_id": station_id,
        "TAZID": tazid,
        "pre_trim_missing_ratio": pre_trim_missing_ratio,
    }
    if pre_trim_missing_ratio >= float(args.pre_trim_missing_threshold):
        return {**base, "keep": False, "drop_reason": "pre_trim_missing_ratio_ge_threshold"}

    trimmed = trim_leading_trailing_target_missing(df)
    if trimmed.empty:
        return {**base, "keep": False, "drop_reason": "no_non_missing_target_after_trim"}

    summary = summarize_missing_runs(
        trimmed,
        freq_minutes=int(args.freq_minutes),
        short_gap_minutes=int(args.short_gap_minutes),
        long_gap_minutes=int(args.long_gap_minutes),
    )
    row = {**base, **summary}

    if float(row["missing_ratio_excluding_short_gap"]) > float(args.missing_ex_short_threshold):
        return {**row, "keep": False, "drop_reason": "missing_ratio_excluding_short_gap_gt_threshold"}
    if float(row["long_gap_missing_ratio"]) > float(args.long_gap_ratio_threshold):
        return {**row, "keep": False, "drop_reason": "long_gap_missing_ratio_gt_threshold"}
    if float(row["max_missing_run_minutes"]) > float(args.max_missing_run_minutes):
        return {**row, "keep": False, "drop_reason": "max_missing_run_duration_gt_threshold"}
    return {**row, "keep": True, "drop_reason": ""}


def fill_short_hourly_gaps(series: pd.Series, *, max_gap_rows: int) -> pd.Series:
    out = series.astype(float).copy()
    is_missing = out.isna()
    if not is_missing.any() or max_gap_rows <= 0:
        return out

    run_id = is_missing.ne(is_missing.shift()).cumsum()
    run_rows = is_missing.groupby(run_id, sort=False).transform("size")
    short_mask = is_missing & (run_rows <= max_gap_rows)
    interpolated = out.interpolate(method="linear", limit_area="inside")
    out.loc[short_mask] = interpolated.loc[short_mask]
    return out


def impute_variable_long(long_df: pd.DataFrame, *, variable: str, short_gap_hours: int) -> pd.DataFrame:
    out = long_df.copy()
    out["_tod"] = out["time"].dt.hour
    out["_value_short"] = (
        out.sort_values(["station_id", "time"])
        .groupby("station_id", group_keys=False)[variable]
        .apply(lambda s: fill_short_hourly_gaps(s, max_gap_rows=short_gap_hours))
    )

    out["_filled"] = out["_value_short"]
    station_tod = out.groupby(["station_id", "_tod"])["_value_short"].transform("median")
    out["_filled"] = out["_filled"].fillna(station_tod)

    taz_tod = out.groupby(["TAZID", "_tod"])["_value_short"].transform("median")
    out["_filled"] = out["_filled"].fillna(taz_tod)

    global_tod = out.groupby("_tod")["_value_short"].transform("median")
    out["_filled"] = out["_filled"].fillna(global_tod)

    ordered = out.sort_values(["station_id", "time"]).copy()
    ordered["_filled"] = ordered.groupby("station_id")["_filled"].ffill()
    ordered["_filled"] = ordered.groupby("station_id")["_filled"].bfill()
    out["_filled"] = ordered["_filled"].sort_index()

    out[variable] = out["_filled"]
    return out.drop(columns=["_tod", "_value_short", "_filled"])


def make_long_variable_frame(
    *,
    hourly_by_station: dict[int, pd.DataFrame],
    station_tazid: dict[int, int],
    hour_index: pd.DatetimeIndex,
    variable: str,
) -> pd.DataFrame:
    frames = []
    for station_id, hourly in sorted(hourly_by_station.items()):
        s = hourly[variable].reindex(hour_index)
        frames.append(
            pd.DataFrame(
                {
                    "time": hour_index,
                    "station_id": station_id,
                    "TAZID": station_tazid[station_id],
                    variable: s.to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def long_to_series_map(long_df: pd.DataFrame, *, variable: str) -> dict[int, pd.Series]:
    station_series: dict[int, pd.Series] = {}
    for station_id, g in long_df.sort_values(["station_id", "time"]).groupby("station_id", sort=True):
        station_series[int(station_id)] = pd.Series(g[variable].to_numpy(), index=pd.DatetimeIndex(g["time"]))
    return station_series


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root)
    charge_dir = raw_root / "charge_5min"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start = parse_timestamp_arg(args.start)
    end = parse_timestamp_arg(args.end)
    station_info = read_station_info(raw_root)

    station_info = station_info.sort_values("station_id").reset_index(drop=True)
    if args.limit_stations > 0:
        station_info = station_info.head(args.limit_stations).copy()

    filter_rows: list[dict[str, object]] = []
    for station in station_info.itertuples(index=False):
        station_id = int(station.station_id)
        filter_rows.append(
            evaluate_station_filter(
                path=charge_dir / f"{station_id}.csv",
                station_id=station_id,
                tazid=int(station.TAZID),
                args=args,
                start=start,
                end=end,
            )
        )

    filter_report = pd.DataFrame(filter_rows).sort_values("station_id")
    kept_ids = filter_report.loc[filter_report["keep"] == True, "station_id"].astype(int).tolist()
    if not kept_ids:
        filter_report.to_csv(out_dir / "station_filter_report.csv", index=False)
        raise RuntimeError("No stations passed to-be filtering. Check thresholds and input paths.")

    selected_info = station_info[station_info["station_id"].isin(kept_ids)].copy()
    selected_tazid = dict(zip(selected_info["station_id"].astype(int), selected_info["TAZID"].astype(int)))

    hourly_by_station: dict[int, pd.DataFrame] = {}
    observed_first = None
    observed_last = None
    for station in selected_info.itertuples(index=False):
        station_id = int(station.station_id)
        hourly = aggregate_station_hourly(
            charge_dir / f"{station_id}.csv",
            station_id=station_id,
            charge_count=float(station.charge_count),
            instantaneous_minute=int(args.instantaneous_minute),
            start=start,
            end=end,
        )
        if hourly.empty:
            continue
        hourly_by_station[station_id] = hourly
        observed_first = hourly.index.min() if observed_first is None else min(observed_first, hourly.index.min())
        observed_last = hourly.index.max() if observed_last is None else max(observed_last, hourly.index.max())

    hour_index = build_hour_index(observed_first=observed_first, observed_last=observed_last, start=start, end=end)

    short_gap_hours = max(1, int(args.short_gap_minutes // 60))
    variable_series: dict[str, dict[int, pd.Series]] = {v: {} for v in OUTPUT_VARIABLES}
    imputation_summary = pd.DataFrame({"station_id": kept_ids}).set_index("station_id")
    outlier_rows: list[dict[str, object]] = []

    for variable in OUTPUT_VARIABLES:
        long_df = make_long_variable_frame(
            hourly_by_station=hourly_by_station,
            station_tazid=selected_tazid,
            hour_index=hour_index,
            variable=variable,
        )
        before_missing = long_df.groupby("station_id")[variable].apply(lambda s: int(s.isna().sum()))
        imputed = impute_variable_long(long_df, variable=variable, short_gap_hours=short_gap_hours)

        if variable in {"volume", "duration", "occupancy_rate"}:
            corrected_series: dict[int, pd.Series] = {}
            for station_id, series in long_to_series_map(imputed, variable=variable).items():
                cleaned, summary = replace_iqr_outliers(series, float(args.iqr_k))
                corrected_series[station_id] = cleaned
                outlier_rows.append({"station_id": station_id, "variable": variable, **summary})
            variable_series[variable] = corrected_series
            after_missing = pd.Series({sid: int(s.isna().sum()) for sid, s in corrected_series.items()})
        else:
            variable_series[variable] = long_to_series_map(imputed, variable=variable)
            after_missing = pd.Series({sid: int(s.isna().sum()) for sid, s in variable_series[variable].items()})

        imputation_summary[f"{variable}_before_missing"] = before_missing
        imputation_summary[f"{variable}_after_missing"] = after_missing

    station_hourly = write_station_hourly_parquet(
        out_dir=out_dir,
        hour_index=hour_index,
        variable_series=variable_series,
    )

    station_list = selected_info[
        ["station_id", "TAZID", "charge_count", "slow_count", "fast_count", "longitude", "latitude"]
    ].copy()
    station_list.sort_values("station_id").to_csv(out_dir / "station_list.csv", index=False)

    filter_report.to_csv(out_dir / "station_filter_report.csv", index=False)
    filter_report[filter_report["keep"] == True].to_csv(out_dir / "station_missing_summary.csv", index=False)
    pd.DataFrame({"station_id": sorted(kept_ids)}).to_csv(out_dir / "selected_station_ids.csv", index=False)
    imputation_summary.reset_index().sort_values("station_id").to_csv(
        out_dir / "imputation_summary_by_station.csv", index=False
    )
    pd.DataFrame(outlier_rows).sort_values(["station_id", "variable"]).to_csv(
        out_dir / "outlier_summary_by_station.csv", index=False
    )

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_id": "TO_BE_PREPROCESSED_STATION_TRAIN",
        "raw_root": str(raw_root),
        "output_dir": str(out_dir),
        "candidate_station_count": int(len(station_info)),
        "retained_station_count": int(len(station_list)),
        "hourly_rows": int(len(hour_index)),
        "station_hourly_rows": int(len(station_hourly)),
        "time_start": str(hour_index.min()),
        "time_end": str(hour_index.max()),
        "processing_start": args.start,
        "processing_end_exclusive": args.end,
        "primary_output": "station_hourly.parquet",
        "station_filtering_rule": {
            "target_col": "volume",
            "pre_trim_missing_ratio": f"< {args.pre_trim_missing_threshold}",
            "short_gap_minutes": int(args.short_gap_minutes),
            "missing_ratio_excluding_short_gap": f"<= {args.missing_ex_short_threshold}",
            "long_gap_minutes": int(args.long_gap_minutes),
            "long_gap_missing_ratio": f"<= {args.long_gap_ratio_threshold}",
            "max_missing_run_minutes": f"<= {args.max_missing_run_minutes}",
        },
        "temporal_rule": "T0 HH00 for occupancy/e_price/s_price; hourly sum for duration/volume",
        "missing_rule": "<=60min hourly gap linear interpolation; remaining station TOD median -> same TAZID TOD median -> global TOD median -> final ffill/bfill",
        "outlier_rule": f"IQR k={args.iqr_k} adjacent valid mean replacement on station-level 1-hour occupancy_rate, duration, volume",
        "variables": OUTPUT_VARIABLES,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved to-be station-hour train dataset: {out_dir}")
    print(f"candidate stations: {len(station_info):,}")
    print(f"retained stations: {len(station_list):,}")
    print(f"hourly rows: {len(hour_index):,}")


if __name__ == "__main__":
    main()
