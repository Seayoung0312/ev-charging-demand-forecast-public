from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a split_config.json without copying raw files.")
    parser.add_argument("--out-dir", default="data/splits/feb2023_holdout")
    parser.add_argument("--raw-root", default="data/raw/urbanev")
    parser.add_argument("--train-start", default="2022-09-01")
    parser.add_argument("--train-end", default="2023-02-01")
    parser.add_argument("--test-start", default="2023-02-01")
    parser.add_argument("--test-end", default="2023-03-01")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "raw_root": args.raw_root,
        "train": {
            "start": args.train_start,
            "end_exclusive": args.train_end,
        },
        "test": {
            "start": args.test_start,
            "end_exclusive": args.test_end,
        },
        "note": "Raw files are not copied. Preprocessing scripts read raw_root and apply these time filters.",
    }
    path = out_dir / "split_config.json"
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved split config: {path}")


if __name__ == "__main__":
    main()
