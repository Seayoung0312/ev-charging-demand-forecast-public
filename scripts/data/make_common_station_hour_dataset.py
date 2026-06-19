from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from station_preprocessing_utils import (
    OUTPUT_VARIABLES,
    aggregate_station_hourly,
    build_hour_index,
    parse_timestamp_arg,
    read_station_info,
    write_station_hourly_parquet,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an unfiltered station-hour dataset for common evaluation, typically from raw test data."
    )
    parser.add_argument("--raw-root", default="data/raw/urbanev")
    parser.add_argument("--out-dir", default="data/experiments/feb2023_holdout/test")
    parser.add_argument("--start", default="2023-02-01", help="Optional inclusive timestamp for hourly output.")
    parser.add_argument("--end", default="2023-03-01", help="Optional exclusive timestamp for hourly output.")
    parser.add_argument("--dataset-id", default="COMMON_UNFILTERED_STATION", help="Dataset id written to metadata.")
    parser.add_argument("--instantaneous-minute", type=int, default=0)
    parser.add_argument("--limit-stations", type=int, default=0, help="Optional smoke-test station limit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root)
    charge_dir = raw_root / "charge_5min"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start = parse_timestamp_arg(args.start)
    end = parse_timestamp_arg(args.end)
    station_info = read_station_info(raw_root)
    if args.limit_stations > 0:
        station_info = station_info.head(args.limit_stations).copy()

    variable_series: dict[str, dict[int, pd.Series]] = {v: {} for v in OUTPUT_VARIABLES}
    station_rows: list[dict[str, object]] = []
    missing_rows: list[dict[str, object]] = []
    observed_first = None
    observed_last = None

    for station in station_info.itertuples(index=False):
        station_id = int(station.station_id)
        path = charge_dir / f"{station_id}.csv"
        if not path.exists():
            missing_rows.append({"station_id": station_id, "missing_file": True})
            continue

        hourly = aggregate_station_hourly(
            path,
            station_id=station_id,
            charge_count=float(station.charge_count),
            instantaneous_minute=int(args.instantaneous_minute),
            start=start,
            end=end,
        )
        if hourly.empty:
            missing_rows.append({"station_id": station_id, "missing_file": False, "empty_after_time_filter": True})
            continue

        observed_first = hourly.index.min() if observed_first is None else min(observed_first, hourly.index.min())
        observed_last = hourly.index.max() if observed_last is None else max(observed_last, hourly.index.max())

        for variable in OUTPUT_VARIABLES:
            variable_series[variable][station_id] = hourly[variable]

        station_rows.append(
            {
                "station_id": station_id,
                "TAZID": int(station.TAZID),
                "charge_count": int(station.charge_count),
                "slow_count": int(station.slow_count),
                "fast_count": int(station.fast_count),
                "longitude": float(station.longitude),
                "latitude": float(station.latitude),
            }
        )
        missing_summary = {
            "station_id": station_id,
            "TAZID": int(station.TAZID),
            "hourly_rows": int(len(hourly)),
        }
        for variable in OUTPUT_VARIABLES:
            missing_summary[f"{variable}_missing_values"] = int(hourly[variable].isna().sum())
        missing_rows.append(missing_summary)

    if not station_rows:
        raise RuntimeError("No station-hour data was built. Check raw-root and time filters.")

    hour_index = build_hour_index(observed_first=observed_first, observed_last=observed_last, start=start, end=end)
    station_hourly = write_station_hourly_parquet(
        out_dir=out_dir,
        hour_index=hour_index,
        variable_series=variable_series,
    )

    pd.DataFrame(station_rows).sort_values("station_id").to_csv(out_dir / "station_list.csv", index=False)
    pd.DataFrame(missing_rows).sort_values("station_id").to_csv(out_dir / "missing_summary_by_station.csv", index=False)

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_id": args.dataset_id,
        "raw_root": str(raw_root),
        "output_dir": str(out_dir),
        "station_filtering_rule": "none",
        "missing_rule": "none; raw hourly aggregation is preserved",
        "outlier_rule": "none",
        "temporal_rule": "T0 HH00 for occupancy/e_price/s_price; hourly sum for duration/volume",
        "station_count": int(len(station_rows)),
        "hourly_rows": int(len(hour_index)),
        "station_hourly_rows": int(len(station_hourly)),
        "time_start": str(hour_index.min()),
        "time_end": str(hour_index.max()),
        "processing_start": args.start,
        "processing_end_exclusive": args.end,
        "primary_output": "station_hourly.parquet",
        "variables": OUTPUT_VARIABLES,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved common station-hour dataset: {out_dir}")
    print(f"stations: {len(station_rows):,}")
    print(f"hourly rows: {len(hour_index):,}")


if __name__ == "__main__":
    main()
