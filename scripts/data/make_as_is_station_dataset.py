from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from station_preprocessing_utils import parse_timestamp_arg, write_station_hourly_parquet


CORE_COLUMNS = ["busy", "idle", "s_price", "e_price", "duration", "volume"]
CHECK_COLUMNS = [
    "busy",
    "idle",
    "s_price",
    "e_price",
    "fast_busy",
    "fast_idle",
    "slow_busy",
    "slow_idle",
    "duration",
    "volume",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build paper-style as-is station-hour data from UrbanEV raw station files."
    )
    parser.add_argument(
        "--raw-root",
        default="data/raw/urbanev",
        help="UrbanEVDataset raw directory containing station_information.csv and charge_5min/",
    )
    parser.add_argument(
        "--paper-reference-path",
        default="",
        help="Optional paper reference station metadata used only for diagnostics, not for candidate filtering.",
    )
    parser.add_argument(
        "--out-dir",
        default="data/experiments/feb2023_holdout/train/as_is",
        help="Output directory for station-hour as-is files.",
    )
    parser.add_argument("--start", default="", help="Optional inclusive timestamp for processing/output.")
    parser.add_argument("--end", default="", help="Optional exclusive timestamp for processing/output.")
    parser.add_argument(
        "--missing-row-threshold",
        type=float,
        default=0.30,
        help="Maximum allowed station-level missing-row ratio before imputation.",
    )
    parser.add_argument(
        "--iqr-k",
        type=float,
        default=4.0,
        help="IQR coefficient for outlier detection.",
    )
    parser.add_argument(
        "--occupancy-variance-threshold",
        type=float,
        default=0.001,
        help="Minimum TAZ-level hourly occupancy-rate variance retained by the paper-style region filter.",
    )
    parser.add_argument(
        "--zero-ratio-threshold",
        type=float,
        default=0.30,
        help="Maximum TAZ-level hourly zero-value ratio retained by the paper-style region filter.",
    )
    parser.add_argument(
        "--zero-ratio-variable",
        choices=["volume", "duration", "occupancy_count", "occupancy_rate"],
        default="volume",
        help="TAZ-level variable used for the paper-style zero-value ratio filter.",
    )
    parser.add_argument(
        "--disable-taz-filter",
        action="store_true",
        help="Skip TAZ-level paper-style region filtering. Intended only for debugging.",
    )
    parser.add_argument(
        "--instantaneous-minute",
        type=int,
        default=0,
        help="Minute in each hour used for instantaneous variables.",
    )
    parser.add_argument(
        "--limit-stations",
        type=int,
        default=0,
        help="Optional smoke-test limit after station filtering. 0 means all stations.",
    )
    return parser.parse_args()


def load_reference_taz_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()
    header = pd.read_csv(path, nrows=0)
    if "TAZID" not in header.columns:
        raise ValueError(f"Reference metadata must contain a TAZID column: {path}")
    values = pd.read_csv(path, usecols=["TAZID"])["TAZID"]
    return set(pd.to_numeric(values, errors="coerce").dropna().astype(int).tolist())


def validate_columns(df: pd.DataFrame, station_id: int) -> None:
    missing = [c for c in CHECK_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Station {station_id} is missing columns: {missing}")


def mark_invalid_rows(df: pd.DataFrame, charge_count: float) -> tuple[pd.DataFrame, dict[str, int]]:
    out = df.copy()
    neg_fee = (out[["s_price", "e_price"]] < 0).any(axis=1)
    neg_usage = (out[["busy", "idle", "duration", "volume"]] < 0).any(axis=1)

    has_busy_idle = out[["busy", "idle"]].notna().all(axis=1)
    inconsistent_total = has_busy_idle & ((out["busy"] + out["idle"] - charge_count).abs() > 1e-6)

    has_detail = out[["fast_busy", "slow_busy", "fast_idle", "slow_idle"]].notna().all(axis=1)
    inconsistent_detail = has_detail & (
        ((out["fast_busy"] + out["slow_busy"] - out["busy"]).abs() > 1e-6)
        | ((out["fast_idle"] + out["slow_idle"] - out["idle"]).abs() > 1e-6)
    )

    invalid = neg_fee | neg_usage | inconsistent_total | inconsistent_detail
    if invalid.any():
        out.loc[invalid, CHECK_COLUMNS] = np.nan

    return out, {
        "negative_fee_rows": int(neg_fee.sum()),
        "negative_usage_rows": int(neg_usage.sum()),
        "inconsistent_total_rows": int(inconsistent_total.sum()),
        "inconsistent_detail_rows": int(inconsistent_detail.sum()),
        "invalid_rows": int(invalid.sum()),
    }


def replace_iqr_outliers(series: pd.Series, k: float) -> tuple[pd.Series, dict[str, float]]:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    mask = (series < lower) | (series > upper)

    cleaned = series.copy()
    valid = series[~mask & series.notna()]
    for idx in series.index[mask]:
        loc = series.index.get_loc(idx)
        prev_values = valid.iloc[: valid.index.searchsorted(idx)]
        next_values = valid.iloc[valid.index.searchsorted(idx) :]
        prev_value = prev_values.iloc[-1] if len(prev_values) else np.nan
        next_value = next_values.iloc[0] if len(next_values) else np.nan
        if pd.notna(prev_value) and pd.notna(next_value):
            cleaned.loc[idx] = (prev_value + next_value) / 2.0
        elif pd.notna(prev_value):
            cleaned.loc[idx] = prev_value
        elif pd.notna(next_value):
            cleaned.loc[idx] = next_value

    return cleaned, {
        "q1": q1,
        "q3": q3,
        "iqr": float(iqr),
        "lower": float(lower),
        "upper": float(upper),
        "outlier_count": int(mask.sum()),
        "outlier_ratio": float(mask.mean()),
    }


def process_station(
    *,
    station_id: int,
    charge_count: float,
    path: Path,
    instantaneous_minute: int,
    iqr_k: float,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
) -> tuple[dict[str, pd.Series], list[dict[str, float]], dict[str, int | float]]:
    df = pd.read_csv(path)
    validate_columns(df, station_id)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time")
    if start is not None:
        df = df[df["time"] >= start]
    if end is not None:
        df = df[df["time"] < end]
    if df.empty:
        empty_series = {variable: pd.Series(dtype=float) for variable in [
            "volume",
            "duration",
            "occupancy_rate",
            "occupancy_count",
            "e_price",
            "s_price",
        ]}
        return empty_series, [], {
            "negative_fee_rows": 0,
            "negative_usage_rows": 0,
            "inconsistent_total_rows": 0,
            "inconsistent_detail_rows": 0,
            "invalid_rows": 0,
            "missing_row_ratio": 1.0,
            "before_missing_values": 0,
            "after_missing_values": 0,
            "n_5min_rows": 0,
            "n_hourly_rows": 0,
        }

    df, invalid_counts = mark_invalid_rows(df, charge_count)
    missing_row_ratio = float(df[CORE_COLUMNS].isna().any(axis=1).mean())
    missing_value_count = int(df[CORE_COLUMNS].isna().sum().sum())

    df[CHECK_COLUMNS] = df[CHECK_COLUMNS].ffill().bfill()
    after_missing_value_count = int(df[CORE_COLUMNS].isna().sum().sum())

    indexed = df.set_index("time").sort_index()
    sums = indexed[["duration", "volume"]].resample("h").sum(min_count=1)

    inst = indexed[indexed.index.minute == instantaneous_minute]
    inst = inst[["busy", "e_price", "s_price"]].resample("h").first()
    hourly = sums.join(inst, how="outer").sort_index()
    hourly["occupancy_count"] = hourly["busy"]
    hourly["occupancy_rate"] = hourly["busy"] / float(charge_count)

    outlier_rows: list[dict[str, float]] = []
    for variable in ["volume", "duration", "occupancy_rate"]:
        cleaned, summary = replace_iqr_outliers(hourly[variable], iqr_k)
        hourly[variable] = cleaned
        outlier_rows.append(
            {
                "station_id": station_id,
                "variable": variable,
                **summary,
            }
        )

    series = {
        "volume": hourly["volume"],
        "duration": hourly["duration"],
        "occupancy_rate": hourly["occupancy_rate"],
        "occupancy_count": hourly["occupancy_count"],
        "e_price": hourly["e_price"],
        "s_price": hourly["s_price"],
    }
    diagnostics = {
        **invalid_counts,
        "missing_row_ratio": missing_row_ratio,
        "before_missing_values": missing_value_count,
        "after_missing_values": after_missing_value_count,
        "n_5min_rows": int(len(df)),
        "n_hourly_rows": int(len(hourly)),
    }
    return series, outlier_rows, diagnostics


def filter_station_series_by_ids(
    variable_series: dict[str, dict[int, pd.Series]],
    station_ids: set[int],
) -> dict[str, dict[int, pd.Series]]:
    return {
        variable: {
            station_id: series
            for station_id, series in station_map.items()
            if int(station_id) in station_ids
        }
        for variable, station_map in variable_series.items()
    }


def build_taz_filter_report(
    *,
    hour_index: pd.DatetimeIndex,
    station_rows: list[dict],
    variable_series: dict[str, dict[int, pd.Series]],
    zero_ratio_variable: str,
    occupancy_variance_threshold: float,
    zero_ratio_threshold: float,
) -> pd.DataFrame:
    station_frame = pd.DataFrame(station_rows)
    rows: list[dict[str, object]] = []
    if station_frame.empty:
        return pd.DataFrame(
            columns=[
                "TAZID",
                "station_count",
                "charge_count",
                "occupancy_variance",
                "zero_ratio_variable",
                "zero_ratio",
                "keep",
                "drop_reason",
            ]
        )

    for tazid, group in station_frame.groupby("TAZID", sort=True):
        station_ids = [int(v) for v in group["station_id"].tolist()]
        charge_count = float(group["charge_count"].sum())

        occupancy_count = pd.Series(0.0, index=hour_index)
        for station_id in station_ids:
            series = variable_series["occupancy_count"].get(station_id)
            if series is not None:
                occupancy_count = occupancy_count.add(series.reindex(hour_index).fillna(0.0), fill_value=0.0)
        occupancy_rate = occupancy_count / charge_count if charge_count > 0 else pd.Series(np.nan, index=hour_index)
        occupancy_variance = float(occupancy_rate.var()) if occupancy_rate.notna().any() else np.nan

        if zero_ratio_variable == "occupancy_rate":
            zero_series = occupancy_rate
        else:
            zero_series = pd.Series(0.0, index=hour_index)
            for station_id in station_ids:
                series = variable_series[zero_ratio_variable].get(station_id)
                if series is not None:
                    zero_series = zero_series.add(series.reindex(hour_index).fillna(0.0), fill_value=0.0)

        zero_ratio = float((zero_series.fillna(0.0) == 0).mean())

        reasons = []
        if pd.isna(occupancy_variance) or occupancy_variance < occupancy_variance_threshold:
            reasons.append("occupancy_variance_lt_threshold")
        if zero_ratio > zero_ratio_threshold:
            reasons.append(f"{zero_ratio_variable}_zero_ratio_gt_threshold")

        rows.append(
            {
                "TAZID": int(tazid),
                "station_count": int(len(station_ids)),
                "charge_count": int(charge_count),
                "occupancy_variance": occupancy_variance,
                "zero_ratio_variable": zero_ratio_variable,
                "zero_ratio": zero_ratio,
                "keep": not reasons,
                "drop_reason": ";".join(reasons),
            }
        )

    return pd.DataFrame(rows).sort_values("TAZID")


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root)
    charge_dir = raw_root / "charge_5min"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    station_info = pd.read_csv(raw_root / "station_information.csv")
    station_info["station_id"] = station_info["station_id"].astype(int)
    station_info["TAZID"] = station_info["TAZID"].astype(int)
    paper_reference_path = Path(args.paper_reference_path or "data/raw/reference/paper_station_info.csv")
    paper_reference_taz_ids = load_reference_taz_ids(paper_reference_path) if str(paper_reference_path) else set()
    start = parse_timestamp_arg(args.start)
    end = parse_timestamp_arg(args.end)

    candidates = station_info.sort_values("station_id").copy()
    if args.limit_stations > 0:
        candidates = candidates.head(args.limit_stations).copy()

    if args.limit_stations > 0:
        print(f"Applying smoke-test limit: {args.limit_stations} candidate stations")

    station_missing_kept_rows: list[dict] = []
    filter_rows: list[dict] = []
    outlier_rows: list[dict] = []
    variable_series: dict[str, dict[int, pd.Series]] = {
        "volume": {},
        "duration": {},
        "occupancy_rate": {},
        "occupancy_count": {},
        "e_price": {},
        "s_price": {},
    }

    first_hour = None
    last_hour = None

    for row in candidates.itertuples(index=False):
        station_id = int(row.station_id)
        path = charge_dir / f"{station_id}.csv"
        if not path.exists():
            filter_rows.append(
                {
                    "station_id": station_id,
                    "TAZID": int(row.TAZID),
                    "keep": False,
                    "drop_reason": "missing_charge_file",
                }
            )
            continue

        series, station_outliers, diagnostics = process_station(
            station_id=station_id,
            charge_count=float(row.charge_count),
            path=path,
            instantaneous_minute=int(args.instantaneous_minute),
            iqr_k=float(args.iqr_k),
            start=start,
            end=end,
        )

        station_missing_keep = diagnostics["missing_row_ratio"] <= float(args.missing_row_threshold)
        drop_reason = "" if station_missing_keep else "missing_row_ratio_gt_threshold"
        filter_rows.append(
            {
                "station_id": station_id,
                "TAZID": int(row.TAZID),
                "station_missing_keep": bool(station_missing_keep),
                "taz_keep": False,
                "keep": False,
                "drop_reason": drop_reason,
                **diagnostics,
            }
        )
        if not station_missing_keep:
            continue

        for variable, s in series.items():
            variable_series[variable][station_id] = s
            first_hour = s.index.min() if first_hour is None else min(first_hour, s.index.min())
            last_hour = s.index.max() if last_hour is None else max(last_hour, s.index.max())

        station_missing_kept_rows.append(
            {
                "station_id": station_id,
                "TAZID": int(row.TAZID),
                "charge_count": int(row.charge_count),
                "slow_count": int(row.slow_count),
                "fast_count": int(row.fast_count),
                "longitude": float(row.longitude),
                "latitude": float(row.latitude),
                "missing_row_ratio": diagnostics["missing_row_ratio"],
                "before_missing_values": diagnostics["before_missing_values"],
                "after_missing_values": diagnostics["after_missing_values"],
            }
        )
        outlier_rows.extend(station_outliers)

    if not station_missing_kept_rows:
        raise RuntimeError("No stations passed station-level missing filtering. Check filters and input paths.")

    hour_index = pd.date_range(first_hour, last_hour, freq="h")
    if args.disable_taz_filter:
        taz_filter_report = pd.DataFrame(
            [
                {
                    "TAZID": int(tazid),
                    "station_count": int(group["station_id"].nunique()),
                    "charge_count": int(group["charge_count"].sum()),
                    "occupancy_variance": np.nan,
                    "zero_ratio_variable": args.zero_ratio_variable,
                    "zero_ratio": np.nan,
                    "keep": True,
                    "drop_reason": "",
                }
                for tazid, group in pd.DataFrame(station_missing_kept_rows).groupby("TAZID", sort=True)
            ]
        )
    else:
        taz_filter_report = build_taz_filter_report(
            hour_index=hour_index,
            station_rows=station_missing_kept_rows,
            variable_series=variable_series,
            zero_ratio_variable=args.zero_ratio_variable,
            occupancy_variance_threshold=float(args.occupancy_variance_threshold),
            zero_ratio_threshold=float(args.zero_ratio_threshold),
        )

    retained_taz_ids = set(taz_filter_report.loc[taz_filter_report["keep"] == True, "TAZID"].astype(int).tolist())
    final_station_rows = [
        row for row in station_missing_kept_rows if int(row["TAZID"]) in retained_taz_ids
    ]
    final_station_ids = {int(row["station_id"]) for row in final_station_rows}
    if not final_station_rows:
        taz_filter_report.to_csv(out_dir / "taz_filter_report.csv", index=False)
        raise RuntimeError("No stations were retained after TAZ-level filtering. Check TAZ thresholds.")

    variable_series = filter_station_series_by_ids(variable_series, final_station_ids)
    outlier_rows = [row for row in outlier_rows if int(row["station_id"]) in final_station_ids]

    filter_report = pd.DataFrame(filter_rows).sort_values("station_id")
    final_taz_keep_map = taz_filter_report.set_index("TAZID")["keep"].to_dict()
    filter_report["taz_keep"] = filter_report["TAZID"].map(final_taz_keep_map).fillna(False).astype(bool)
    filter_report["keep"] = filter_report["station_missing_keep"] & filter_report["taz_keep"]
    taz_failed = filter_report["station_missing_keep"] & ~filter_report["taz_keep"]
    filter_report.loc[taz_failed, "drop_reason"] = "taz_filter_failed"

    station_hourly = write_station_hourly_parquet(
        out_dir=out_dir,
        hour_index=hour_index,
        variable_series=variable_series,
    )

    station_list = pd.DataFrame(final_station_rows).sort_values("station_id")
    station_list.to_csv(out_dir / "station_list.csv", index=False)
    filter_report.to_csv(out_dir / "station_filter_report.csv", index=False)
    taz_filter_report.to_csv(out_dir / "taz_filter_report.csv", index=False)
    pd.DataFrame(outlier_rows).sort_values(["station_id", "variable"]).to_csv(
        out_dir / "outlier_summary_by_station.csv", index=False
    )

    retained_taz_count = int(len(retained_taz_ids))
    reference_overlap = {
        "paper_reference_path": str(paper_reference_path) if str(paper_reference_path) else "",
        "paper_reference_taz_count": int(len(paper_reference_taz_ids)),
        "retained_taz_in_reference_count": int(len(retained_taz_ids & paper_reference_taz_ids)),
        "retained_taz_not_in_reference_count": int(len(retained_taz_ids - paper_reference_taz_ids)),
        "reference_taz_not_retained_count": int(len(paper_reference_taz_ids - retained_taz_ids)),
    }

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_id": "AS_IS_PREPROCESSED_STATION",
        "raw_root": str(raw_root),
        "paper_reference_path": str(paper_reference_path) if str(paper_reference_path) else "",
        "output_dir": str(out_dir),
        "paper_style_rules": {
            "candidate_station_rule": "all raw stations are candidates; no final paper TAZID reference is used for filtering",
            "station_filter_rule": f"core-variable missing-row ratio <= {args.missing_row_threshold}",
            "taz_filter_rule": (
                "after station cleaning/filtering and hourly TAZ aggregation, retain TAZIDs with "
                f"occupancy variance >= {args.occupancy_variance_threshold} and "
                f"{args.zero_ratio_variable} zero ratio <= {args.zero_ratio_threshold}"
            ),
            "temporal_rule": "hourly sum for duration/volume; instantaneous HH:00 value for occupancy/e_price/s_price",
            "error_rule": "negative fees/usages and pile-count inconsistencies are treated as missing",
            "missing_rule": "forward fill followed by backward fill",
            "outlier_rule": f"IQR with k={args.iqr_k}; outliers replaced by adjacent valid mean",
        },
        "candidate_station_count": int(len(candidates)),
        "station_missing_retained_count": int(len(station_missing_kept_rows)),
        "retained_taz_count": retained_taz_count,
        "retained_station_count": int(len(station_list)),
        "hourly_rows": int(len(hour_index)),
        "station_hourly_rows": int(len(station_hourly)),
        "time_start": str(hour_index.min()),
        "time_end": str(hour_index.max()),
        "processing_start": args.start,
        "processing_end_exclusive": args.end,
        "primary_output": "station_hourly.parquet",
        "taz_filter_disabled": bool(args.disable_taz_filter),
        "reference_overlap": reference_overlap,
        "variables": sorted(variable_series.keys()),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved as-is station-hour dataset: {out_dir}")
    print(f"candidate stations: {len(candidates)}")
    print(f"station-missing retained stations: {len(station_missing_kept_rows)}")
    print(f"retained TAZIDs: {retained_taz_count}")
    print(f"retained stations: {len(station_list)}")
    print(f"hourly rows: {len(hour_index)}")


if __name__ == "__main__":
    main()
