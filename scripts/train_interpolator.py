#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from msi.config import load_config
from msi.data import (
    InterpolationTripletDataset,
    build_triplets,
    discover_sequences,
    split_sequences,
)
from msi.data.triplet_dataset import collate_triplets
from msi.interpolation import train_interpolator
from msi.utils import resolve_device, set_seed


def main():
    parser = argparse.ArgumentParser(description="Train one MSI interpolator")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config/default.yaml"))
    parser.add_argument("--dataset", choices=["spine1", "spine2", "brain"], required=True)
    parser.add_argument(
        "--model",
        choices=["average", "ae", "vae", "unet", "resunet", "pggan"],
        required=True,
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_config = config.data[args.dataset]
    if args.data_root:
        dataset_config.root = args.data_root

    set_seed(config.project.seed, config.runtime.deterministic)
    device = resolve_device(config.runtime.device)

    train_root = Path(dataset_config.root) / dataset_config.train_dir
    sequences = discover_sequences(
        train_root,
        dataset_config.filename_mode,
        dataset_config.sequence_file,
    )
    train_sequences, validation_sequences = split_sequences(
        sequences,
        config.data.interpolation_validation_ratio,
        config.project.seed,
    )
    train_dataset = InterpolationTripletDataset(
        build_triplets(train_sequences),
        config.data.image_size,
    )
    validation_dataset = InterpolationTripletDataset(
        build_triplets(validation_sequences),
        config.data.image_size,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.interpolation.batch_size,
        shuffle=True,
        num_workers=config.runtime.num_workers,
        collate_fn=collate_triplets,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.interpolation.batch_size,
        shuffle=False,
        num_workers=config.runtime.num_workers,
        collate_fn=collate_triplets,
    )

    output = (
        Path(args.output)
        if args.output
        else Path(config.project.output_dir)
        / "interpolation"
        / args.dataset
        / args.model
    )
    model, metrics = train_interpolator(
        args.model,
        train_loader,
        validation_loader,
        device,
        output,
        config,
    )
    print(metrics)


if __name__ == "__main__":
    main()
