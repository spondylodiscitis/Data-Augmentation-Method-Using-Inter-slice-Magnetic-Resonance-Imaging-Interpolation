#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from msi.config import load_config
from msi.data import discover_sequences
from msi.interpolation.dataset_generator import generate_augmented_sequences
from msi.models import build_interpolator
from msi.utils import resolve_device
from msi.utils.checkpoint import load_state_dict


def main():
    parser = argparse.ArgumentParser(
        description="Generate MSI-augmented training images and labels"
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config/default.yaml"))
    parser.add_argument("--dataset", choices=["spine1", "spine2", "brain"], required=True)
    parser.add_argument(
        "--model",
        choices=["average", "ae", "vae", "unet", "resunet", "pggan"],
        required=True,
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--r-depth", type=int, default=None)
    args = parser.parse_args()

    configuration = load_config(args.config)
    dataset = configuration.data[args.dataset]
    if args.data_root:
        dataset.root = args.data_root

    device = resolve_device(configuration.runtime.device)
    model = build_interpolator(args.model)

    if args.model != "average":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for learned interpolators.")
        if args.model == "pggan":
            checkpoint = torch.load(args.checkpoint, map_location="cpu")
            model.load_state_dict(checkpoint["generator"])
            model.to(device).eval()
        else:
            load_state_dict(model, args.checkpoint, device)
            model.eval()

    sequences = discover_sequences(
        Path(dataset.root) / dataset.train_dir,
        dataset.filename_mode,
        dataset.sequence_file,
    )
    result = generate_augmented_sequences(
        sequences=sequences,
        output_root=args.output,
        task=dataset.task,
        model_name=args.model,
        model=model,
        device=device,
        configuration=configuration,
        class_names=list(dataset.class_names),
        r_depth=(
            args.r_depth
            if args.r_depth is not None
            else int(configuration.experiments.default_r)
        ),
    )
    print(result)


if __name__ == "__main__":
    main()
