from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, List

from msi.utils import ensure_dir


def _write_yolo_dataset_yaml(
    output_path: Path,
    train_images: Path,
    validation_images: Path,
    test_images: Path,
    class_names: List[str],
) -> None:
    import yaml

    output_path.write_text(
        yaml.safe_dump(
            {
                "path": str(output_path.parent.resolve()),
                "train": str(train_images.resolve()),
                "val": str(validation_images.resolve()),
                "test": str(test_images.resolve()),
                "names": {
                    index: name for index, name in enumerate(class_names)
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def run_yolo_experiment(
    train_images: Path,
    validation_images: Path,
    test_images: Path,
    class_names: List[str],
    output_dir: Path,
    configuration,
    seed: int,
) -> Dict[str, float]:
    """Train and evaluate one Ultralytics YOLO experiment."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Install ultralytics before running detection experiments."
        ) from exc

    output_dir = ensure_dir(output_dir)
    dataset_yaml = output_dir / "dataset.yaml"
    _write_yolo_dataset_yaml(
        dataset_yaml,
        train_images,
        validation_images,
        test_images,
        class_names,
    )

    config = configuration.downstream.detection
    augmentation = config.augmentation
    model = YOLO(config.model)
    model.train(
        data=str(dataset_yaml),
        epochs=int(config.epochs),
        patience=int(config.patience),
        batch=int(config.batch_size),
        imgsz=int(config.image_size),
        device=configuration.runtime.device,
        seed=seed,
        optimizer=config.optimizer,
        lr0=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
        project=str(output_dir),
        name="train",
        exist_ok=True,
        degrees=float(augmentation.degrees),
        translate=float(augmentation.translate),
        scale=float(augmentation.scale),
        shear=float(augmentation.shear),
        hsv_v=float(augmentation.hsv_v),
        fliplr=float(augmentation.fliplr),
        flipud=float(augmentation.flipud),
        mosaic=float(augmentation.mosaic),
        mixup=float(augmentation.mixup),
    )

    best = output_dir / "train" / "weights" / "best.pt"
    validation = YOLO(str(best)).val(
        data=str(dataset_yaml),
        split="val",
        imgsz=int(config.image_size),
        device=configuration.runtime.device,
    )
    test = YOLO(str(best)).val(
        data=str(dataset_yaml),
        split="test",
        imgsz=int(config.image_size),
        device=configuration.runtime.device,
    )

    result = {
        "validation_map50": float(validation.box.map50),
        "validation_map50_95": float(validation.box.map),
        "test_map50": float(test.box.map50),
        "test_map50_95": float(test.box.map),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result
