from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from msi.interpolation.predict import predict_interpolated
from msi.labels import (
    interpolate_detection_labels,
    interpolate_segmentation_masks,
)
from msi.utils import ensure_dir


@dataclass
class GeneratedSlice:
    position: float
    image_path: Path
    label_path: Path | None
    r_depth: int


def _image_to_tensor(image: np.ndarray, image_size: int) -> torch.Tensor:
    resized = Image.fromarray(image).resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def predict_midpoint(
    name,
    model,
    left: np.ndarray,
    right: np.ndarray,
    device,
    image_size: int,
    residual_scale: float,
) -> np.ndarray:
    original_size = (left.shape[1], left.shape[0])
    inputs = torch.cat(
        [
            _image_to_tensor(left, image_size),
            _image_to_tensor(right, image_size),
        ],
        dim=0,
    ).unsqueeze(0).to(device)

    with torch.inference_mode():
        prediction = predict_interpolated(
            name,
            model,
            inputs,
            residual_scale,
        )[0, 0]
    output = (prediction.cpu().numpy() * 255.0).round().astype(np.uint8)
    return np.asarray(
        Image.fromarray(output).resize(
            original_size,
            Image.Resampling.BILINEAR,
        ),
        dtype=np.uint8,
    )


def dyadic_positions(r_depth: int) -> List[float]:
    return [
        index / (2**r_depth)
        for index in range(1, 2**r_depth)
    ]


def generate_dyadic_sequence(
    left_image: np.ndarray,
    right_image: np.ndarray,
    r_depth: int,
    midpoint_predictor: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> Dict[float, np.ndarray]:
    """Autoregressively fill all dyadic positions between two real slices."""
    endpoints: Dict[float, np.ndarray] = {
        0.0: left_image,
        1.0: right_image,
    }

    for current_depth in range(1, r_depth + 1):
        denominator = 2**current_depth
        for numerator in range(1, denominator, 2):
            position = numerator / denominator
            left_position = (numerator - 1) / denominator
            right_position = (numerator + 1) / denominator
            endpoints[position] = midpoint_predictor(
                endpoints[left_position],
                endpoints[right_position],
            )

    return {
        position: endpoints[position]
        for position in sorted(endpoints)
        if position not in {0.0, 1.0}
    }
