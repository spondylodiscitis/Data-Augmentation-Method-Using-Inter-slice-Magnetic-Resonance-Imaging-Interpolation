#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from msi.config import load_config
from msi.downstream import run_yolo_experiment


def main():
    parser = argparse.ArgumentParser(description="Run one downstream YOLO experiment")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config/default.yaml"))
    parser.add_argument("--train-images", required=True)
    parser.add_argument("--validation-images", required=True)
    parser.add_argument("--test-images", required=True)
    parser.add_argument("--dataset", choices=["spine1", "brain"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()

    config = load_config(args.config)
    class_names = list(config.data[args.dataset].class_names)
    metrics = run_yolo_experiment(
        Path(args.train_images),
        Path(args.validation_images),
        Path(args.test_images),
        class_names,
        Path(args.output),
        config,
        args.seed,
    )
    print(metrics)


if __name__ == "__main__":
    main()
