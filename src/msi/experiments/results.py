from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd


def append_result(path: str | Path, result: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(result))
        if write_header:
            writer.writeheader()
        writer.writerow(result)


def summarize_repeats(
    raw_results_path: str | Path,
    group_columns: Iterable[str],
    metric_columns: Iterable[str],
    output_path: str | Path,
) -> pd.DataFrame:
    data = pd.read_csv(raw_results_path)
    grouped = data.groupby(list(group_columns), dropna=False)
    records = []

    for keys, frame in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = dict(zip(group_columns, keys))
        for metric in metric_columns:
            values = frame[metric].dropna().astype(float)
            record[f"{metric}_mean"] = float(values.mean())
            record[f"{metric}_sd"] = float(values.std(ddof=1))
        records.append(record)

    summary = pd.DataFrame(records)
    summary.to_csv(output_path, index=False)
    return summary
