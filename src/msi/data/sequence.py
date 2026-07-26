from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from msi.utils import is_image_file, natural_key


@dataclass(frozen=True)
class SliceRecord:
    patient_id: str
    sequence_id: str
    order: float
    image_path: Path
    label_path: Optional[Path]


@dataclass(frozen=True)
class SequenceRecord:
    patient_id: str
    sequence_id: str
    slices: Tuple[SliceRecord, ...]


@dataclass(frozen=True)
class TripletRecord:
    left: SliceRecord
    middle: SliceRecord
    right: SliceRecord


def _last_integer(stem: str) -> Optional[int]:
    values = re.findall(r"\d+", stem)
    return int(values[-1]) if values else None


def _parse_patient_slice_name(path: Path) -> Tuple[Optional[str], Optional[int]]:
    match = re.match(r"^(?P<pid>[^_-]+)[_-](?P<slice>\d+)", path.stem)
    if not match:
        return None, None
    return match.group("pid"), int(match.group("slice"))


def _parse_sequence_ranges(path: Path) -> List[range]:
    if not path.exists():
        return []
    output = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        for first, last in re.findall(r"(\d+)\s*[-~]\s*(\d+)", line):
            first_i, last_i = sorted((int(first), int(last)))
            output.append(range(first_i, last_i + 1))
    return output


def _label_for_image(image_path: Path) -> Optional[Path]:
    direct = image_path.with_suffix(".txt")
    if direct.exists():
        return direct

    replacements = (
        ("images_interp", "labels_interp"),
        ("images", "labels"),
    )
    text = image_path.as_posix()
    for source, target in replacements:
        if f"/{source}/" in text:
            candidate = Path(text.replace(f"/{source}/", f"/{target}/")).with_suffix(
                ".txt"
            )
            if candidate.exists():
                return candidate
    return None


def discover_sequences(
    root: str | Path,
    filename_mode: str,
    sequence_filename: Optional[str] = None,
) -> List[SequenceRecord]:
    """Discover patient-level ordered MRI slice sequences.

    Modes:
      - integer_stem: patient folder / 1.jpg, 2.jpg, ...
      - patient_slice: PID_001.jpg
      - prescription_date_slice: arbitrary prefix with final integer slice index
    """
    root = Path(root)
    images = sorted(
        (path for path in root.rglob("*") if path.is_file() and is_image_file(path)),
        key=natural_key,
    )
    grouped = {}

    for image_path in images:
        if filename_mode == "patient_slice":
            patient_id, index = _parse_patient_slice_name(image_path)
            if patient_id is None or index is None:
                continue
            sequence_id = patient_id
        else:
            patient_id = image_path.parent.name
            index = _last_integer(image_path.stem)
            if index is None:
                continue
            sequence_id = image_path.parent.as_posix()

        grouped.setdefault((patient_id, sequence_id), []).append(
            SliceRecord(
                patient_id=patient_id,
                sequence_id=sequence_id,
                order=float(index),
                image_path=image_path,
                label_path=_label_for_image(image_path),
            )
        )

    sequences = []
    for (patient_id, sequence_id), slices in grouped.items():
        slices = sorted(slices, key=lambda item: item.order)

        if sequence_filename:
            sequence_file = slices[0].image_path.parent / sequence_filename
            ranges = _parse_sequence_ranges(sequence_file)
            if ranges:
                allowed_groups = []
                by_index = {int(item.order): item for item in slices}
                for group_index, valid_range in enumerate(ranges):
                    group_slices = tuple(
                        by_index[index] for index in valid_range if index in by_index
                    )
                    if group_slices:
                        allowed_groups.append(
                            SequenceRecord(
                                patient_id=patient_id,
                                sequence_id=f"{sequence_id}:segment-{group_index}",
                                slices=group_slices,
                            )
                        )
                sequences.extend(allowed_groups)
                continue

        sequences.append(
            SequenceRecord(
                patient_id=patient_id,
                sequence_id=sequence_id,
                slices=tuple(slices),
            )
        )

    return sequences


def build_triplets(
    sequences: Iterable[SequenceRecord],
) -> List[TripletRecord]:
    """Build index-ordered (i, i+2) -> i+1 triplets."""
    triplets = []
    for sequence in sequences:
        if len(sequence.slices) < 3:
            continue
        for index in range(len(sequence.slices) - 2):
            triplets.append(
                TripletRecord(
                    left=sequence.slices[index],
                    middle=sequence.slices[index + 1],
                    right=sequence.slices[index + 2],
                )
            )
    return triplets


def split_sequences(
    sequences: Sequence[SequenceRecord],
    validation_ratio: float,
    seed: int,
):
    """Split by patient, never by individual slice."""
    import random

    patients = sorted({sequence.patient_id for sequence in sequences})
    random.Random(seed).shuffle(patients)
    validation_count = max(1, round(len(patients) * validation_ratio))
    validation_patients = set(patients[:validation_count])

    train = [
        sequence
        for sequence in sequences
        if sequence.patient_id not in validation_patients
    ]
    validation = [
        sequence
        for sequence in sequences
        if sequence.patient_id in validation_patients
    ]
    return train, validation
