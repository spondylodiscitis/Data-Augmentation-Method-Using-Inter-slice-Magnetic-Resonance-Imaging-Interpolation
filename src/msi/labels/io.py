from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageDraw

from msi.labels.detection import Box


def read_yolo_boxes(path: str | Path) -> List[Box]:
    path = Path(path)
    if not path.exists():
        return []

    boxes = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(),
        start=1,
    ):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"Malformed YOLO label: {path}:{line_number}")
        class_id = int(parts[0])
        cx, cy, width, height = map(float, parts[1:])
        boxes.append((class_id, cx, cy, width, height))
    return boxes


def write_yolo_boxes(path: str | Path, boxes: List[Box]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{class_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}"
        for class_id, cx, cy, width, height in boxes
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def labelme_json_to_mask(
    path: str | Path,
    class_to_id: dict,
    fallback_size=None,
) -> np.ndarray:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    width = data.get("imageWidth")
    height = data.get("imageHeight")
    if width is None or height is None:
        if fallback_size is None:
            raise ValueError(f"Missing imageWidth/imageHeight: {path}")
        width, height = fallback_size

    mask = Image.new("L", (int(width), int(height)), color=0)
    draw = ImageDraw.Draw(mask)

    for shape in data.get("shapes", []):
        label = shape.get("label")
        if label not in class_to_id:
            continue
        class_id = int(class_to_id[label])
        points = shape.get("points", [])
        shape_type = shape.get("shape_type", "polygon")

        if shape_type == "polygon" and len(points) >= 3:
            draw.polygon(
                [(float(x), float(y)) for x, y in points],
                fill=class_id,
                outline=class_id,
            )
        elif shape_type == "rectangle" and len(points) >= 2:
            draw.rectangle(
                [
                    float(points[0][0]),
                    float(points[0][1]),
                    float(points[1][0]),
                    float(points[1][1]),
                ],
                fill=class_id,
                outline=class_id,
            )

    return np.asarray(mask, dtype=np.uint8)


def read_segmentation_mask(
    image_path: str | Path,
    class_to_id: dict,
) -> np.ndarray:
    image_path = Path(image_path)
    json_path = image_path.with_suffix(".json")
    png_path = image_path.with_suffix(".png")

    if json_path.exists():
        with Image.open(image_path) as image:
            size = image.size
        return labelme_json_to_mask(json_path, class_to_id, fallback_size=size)

    if png_path.exists() and png_path != image_path:
        return np.asarray(Image.open(png_path).convert("L"), dtype=np.uint8)

    raise FileNotFoundError(f"No JSON or PNG mask for: {image_path}")


def write_segmentation_mask(path: str | Path, mask: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(path)
