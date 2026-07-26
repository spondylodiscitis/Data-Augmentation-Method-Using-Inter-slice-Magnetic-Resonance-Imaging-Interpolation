#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from msi.config import load_config
from msi.data import build_triplets, discover_sequences


def main():
    parser = argparse.ArgumentParser(description="Profile MSI sequence datasets")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config/default.yaml"))
    parser.add_argument("--dataset", choices=["spine1", "spine2", "brain"], required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output", default="outputs/dataset_profile.csv")
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = config.data[args.dataset]
    if args.data_root:
        dataset.root = args.data_root

    rows = []
    for split_name, split_dir in (
        ("train", dataset.train_dir),
        ("validation", dataset.validation_dir),
        ("test", dataset.test_dir),
    ):
        sequences = discover_sequences(
            Path(dataset.root) / split_dir,
            dataset.filename_mode,
            dataset.sequence_file,
        )
        triplets = build_triplets(sequences)
        rows.append(
            {
                "dataset": args.dataset,
                "split": split_name,
                "patients": len({sequence.patient_id for sequence in sequences}),
                "sequences": len(sequences),
                "images": sum(len(sequence.slices) for sequence in sequences),
                "triplets": len(triplets),
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()
