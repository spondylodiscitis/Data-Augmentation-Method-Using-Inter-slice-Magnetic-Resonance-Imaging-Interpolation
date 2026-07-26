from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from PIL import Image

from msi.data.sequence import SequenceRecord
from msi.interpolation.generate import generate_dyadic_sequence, predict_midpoint
from msi.labels.detection import interpolate_detection_labels
from msi.labels.io import (
    read_segmentation_mask,
    read_yolo_boxes,
    write_segmentation_mask,
    write_yolo_boxes,
)
from msi.labels.segmentation import interpolate_segmentation_masks


def _fraction_tag(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "p" + text.removeprefix("0.")


def generate_augmented_sequences(
    sequences,
    output_root: str | Path,
    task: str,
    model_name: str,
    model,
    device: torch.device,
    configuration,
    class_names,
    r_depth: int,
) -> Dict[str, int]:
    """Generate images and labels while preserving patient/sequence folders."""
    output_root = Path(output_root)
    image_count = label_count = 0
    class_to_id = {name: index for index, name in enumerate(class_names)}

    priority_by_name = dict(
        configuration.label_interpolation.detection_class_priority
    )
    class_priority = {
        class_to_id[name]: int(priority)
        for name, priority in priority_by_name.items()
        if name in class_to_id
    }

    for sequence in sequences:
        relative_dir = Path(sequence.patient_id) / (
            sequence.sequence_id.replace("/", "_").replace(":", "_")
        )
        sequence_output = output_root / relative_dir
        sequence_output.mkdir(parents=True, exist_ok=True)

        # Preserve original training slices in the augmented tree.
        for slice_record in sequence.slices:
            destination = sequence_output / slice_record.image_path.name
            if not destination.exists():
                shutil.copy2(slice_record.image_path, destination)
            if slice_record.label_path and slice_record.label_path.exists():
                label_destination = destination.with_suffix(
                    slice_record.label_path.suffix
                )
                if not label_destination.exists():
                    shutil.copy2(slice_record.label_path, label_destination)

        for pair_index in range(len(sequence.slices) - 1):
            left_record = sequence.slices[pair_index]
            right_record = sequence.slices[pair_index + 1]
            left = np.asarray(Image.open(left_record.image_path).convert("L"), dtype=np.uint8)
            right = np.asarray(Image.open(right_record.image_path).convert("L"), dtype=np.uint8)

            predictor = lambda first, second: predict_midpoint(
                model_name,
                model,
                first,
                second,
                device,
                int(configuration.data.image_size),
                float(configuration.interpolation.residual_scale),
            )
            generated = generate_dyadic_sequence(
                left,
                right,
                r_depth,
                predictor,
            )

            if task == "detection":
                left_labels = (
                    read_yolo_boxes(left_record.label_path)
                    if left_record.label_path
                    else []
                )
                right_labels = (
                    read_yolo_boxes(right_record.label_path)
                    if right_record.label_path
                    else []
                )
            elif task == "segmentation":
                left_labels = read_segmentation_mask(
                    left_record.image_path,
                    class_to_id,
                )
                right_labels = read_segmentation_mask(
                    right_record.image_path,
                    class_to_id,
                )
            else:
                raise ValueError(f"Unsupported task: {task}")

            for position, generated_image in generated.items():
                stem = (
                    f"{left_record.image_path.stem}_"
                    f"{_fraction_tag(position)}_r{r_depth}"
                )
                image_path = sequence_output / f"{stem}.jpg"
                Image.fromarray(generated_image).save(image_path, quality=95)
                image_count += 1

                if task == "detection":
                    labels = interpolate_detection_labels(
                        left_labels,
                        right_labels,
                        alpha=position,
                        iou_threshold=float(
                            configuration.label_interpolation.box_iou_threshold
                        ),
                        center_threshold=float(
                            configuration.label_interpolation.center_distance_threshold
                        ),
                        size_threshold=float(
                            configuration.label_interpolation.size_distance_threshold
                        ),
                        keep_unmatched=bool(
                            configuration.label_interpolation.keep_unmatched
                        ),
                        class_priority=class_priority,
                    )
                    write_yolo_boxes(image_path.with_suffix(".txt"), labels)
                else:
                    mask = interpolate_segmentation_masks(
                        left_labels,
                        right_labels,
                        len(class_names),
                        alpha=position,
                    )
                    write_segmentation_mask(
                        image_path.with_suffix(".png"),
                        mask,
                    )
                label_count += 1

    return {"generated_images": image_count, "generated_labels": label_count}
