#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from msi.config import load_config
from msi.experiments import build_primary_protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config/default.yaml"))
    parser.add_argument("--output", default="outputs/protocol.csv")
    args = parser.parse_args()

    configuration = load_config(args.config)
    conditions = build_primary_protocol(configuration)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(conditions[0].__dict__),
        )
        writer.writeheader()
        for condition in conditions:
            writer.writerow(condition.__dict__)

    print(f"Saved {len(conditions)} conditions to {output}")


if __name__ == "__main__":
    main()
