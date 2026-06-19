import argparse
import os
import sys
from pathlib import Path

# Prevent OpenMP segfault on macOS when LightGBM and PyTorch coexist.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.config import build_config
from forecasting.runner_train import run_train


def parse_args():
    parser = argparse.ArgumentParser(description="Train with monthly window-shift CV")
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="",
        help="Experiment id (saved under outputs/experiments/<name>/)",
    )
    parser.add_argument(
        "--base-config",
        type=str,
        default="./configs/base.yaml",
        help="Shared data/validation config",
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default="",
        help="Model + tuning template, e.g. ./configs/models/lgbm.yaml",
    )
    parser.add_argument("--horizon", type=int, default=0, help="Optional horizon override.")
    return parser.parse_args()


def resolve_config(args) -> dict:
    if not args.experiment_name or not args.model_config:
        print(
            "Provide both --experiment-name and --model-config",
            file=sys.stderr,
        )
        sys.exit(2)
    cfg = build_config(
        base_path=args.base_config,
        model_path=args.model_config,
        experiment_name=args.experiment_name,
    )
    if args.horizon:
        cfg["horizon"] = int(args.horizon)
    return cfg


def main():
    args = parse_args()
    run_train(cfg=resolve_config(args))


if __name__ == "__main__":
    main()
