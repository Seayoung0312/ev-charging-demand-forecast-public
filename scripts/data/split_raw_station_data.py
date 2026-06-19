from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from station_preprocessing_utils import filter_time_range, parse_timestamp_arg, read_station_info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split UrbanEV station 5-minute files into train and test roots.")
    parser.add_argument(
        "--raw-root",
        default="data/raw/urbanev",
        help="Raw UrbanEVDataset root containing station_information.csv and charge_5min/",
    )
    parser.add_argument(
        "--out-root",
        default="data/splits/feb2023_holdout/copied_raw",
        help="Output root. train/ and test/ subdirectories will be created.",
    )
    parser.add_argument("--train-start", default="2022-09-01", help="Inclusive train start timestamp.")
    parser.add_argument("--train-end", default="2023-02-01", help="Exclusive train end timestamp.")
    parser.add_argument("--test-start", default="2023-02-01", help="Inclusive test start timestamp.")
    parser.add_argument("--test-end", default="2023-03-01", help="Exclusive test end timestamp.")
    parser.add_argument("--limit-stations", type=int, default=0, help="Optional smoke-test station limit.")
    return parser.parse_args()


def copy_station_information(raw_root: Path, split_root: Path) -> None:
    source = raw_root / "station_information.csv"
    if not source.exists():
        raise FileNotFoundError(f"station_information.csv not found: {source}")
    shutil.copy2(source, split_root / "station_information.csv")


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root)
    charge_dir = raw_root / "charge_5min"
    out_root = Path(args.out_root)
    train_root = out_root / "train"
    test_root = out_root / "test"
    train_charge_dir = train_root / "charge_5min"
    test_charge_dir = test_root / "charge_5min"
    train_charge_dir.mkdir(parents=True, exist_ok=True)
    test_charge_dir.mkdir(parents=True, exist_ok=True)

    station_info = read_station_info(raw_root)
    if args.limit_stations > 0:
        station_info = station_info.head(args.limit_stations).copy()

    train_start = parse_timestamp_arg(args.train_start)
    train_end = parse_timestamp_arg(args.train_end)
    test_start = parse_timestamp_arg(args.test_start)
    test_end = parse_timestamp_arg(args.test_end)

    rows: list[dict[str, object]] = []
    for station in station_info.itertuples(index=False):
        station_id = int(station.station_id)
        source_path = charge_dir / f"{station_id}.csv"
        if not source_path.exists():
            rows.append(
                {
                    "station_id": station_id,
                    "source_exists": False,
                    "train_rows": 0,
                    "test_rows": 0,
                }
            )
            continue

        df = pd.read_csv(source_path, na_values=["", "na", "NA", "NaN"], low_memory=False)
        df["time"] = pd.to_datetime(df["time"], errors="coerce", format="%Y-%m-%d %H:%M:%S")
        df = df.dropna(subset=["time"]).sort_values("time")

        train_df = filter_time_range(df, start=train_start, end=train_end)
        test_df = filter_time_range(df, start=test_start, end=test_end)

        train_df.to_csv(train_charge_dir / f"{station_id}.csv", index=False)
        test_df.to_csv(test_charge_dir / f"{station_id}.csv", index=False)

        rows.append(
            {
                "station_id": station_id,
                "source_exists": True,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "train_start": str(train_df["time"].min()) if not train_df.empty else "",
                "train_end": str(train_df["time"].max()) if not train_df.empty else "",
                "test_start": str(test_df["time"].min()) if not test_df.empty else "",
                "test_end": str(test_df["time"].max()) if not test_df.empty else "",
            }
        )

    copy_station_information(raw_root, train_root)
    copy_station_information(raw_root, test_root)
    report = pd.DataFrame(rows).sort_values("station_id")
    report.to_csv(out_root / "split_report.csv", index=False)

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "raw_root": str(raw_root),
        "out_root": str(out_root),
        "train_root": str(train_root),
        "test_root": str(test_root),
        "train_start": args.train_start,
        "train_end_exclusive": args.train_end,
        "test_start": args.test_start,
        "test_end_exclusive": args.test_end,
        "station_count": int(len(station_info)),
        "train_rows": int(report["train_rows"].sum()) if not report.empty else 0,
        "test_rows": int(report["test_rows"].sum()) if not report.empty else 0,
        "limit_stations": int(args.limit_stations),
    }
    (out_root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved split root: {out_root}")
    print(f"stations: {len(station_info):,}")
    print(f"train rows: {metadata['train_rows']:,}")
    print(f"test rows: {metadata['test_rows']:,}")


if __name__ == "__main__":
    main()
