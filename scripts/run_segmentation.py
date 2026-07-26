#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from msi.config import load_config
from msi.data import SegmentationDataset
from msi.downstream import train_segmentation_model
from msi.utils import resolve_device


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate downstream spinal anatomy segmentation"
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config/default.yaml"))
    parser.add_argument("--train-root", required=True)
    parser.add_argument("--validation-root", required=True)
    parser.add_argument("--test-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    configuration = load_config(args.config)
    class_names = list(configuration.data.spine2.class_names)
    image_size = int(configuration.data.image_size)
    batch_size = int(configuration.downstream.segmentation.batch_size)
    workers = int(configuration.runtime.num_workers)

    loaders = []
    for root, shuffle in (
        (args.train_root, True),
        (args.validation_root, False),
        (args.test_root, False),
    ):
        loaders.append(
            DataLoader(
                SegmentationDataset(root, class_names, image_size),
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=workers,
            )
        )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    metrics = train_segmentation_model(
        loaders[0],
        loaders[1],
        loaders[2],
        output,
        configuration,
        resolve_device(configuration.runtime.device),
    )
    print(metrics)


if __name__ == "__main__":
    main()
