from __future__ import annotations

import numpy as np


def interpolate_segmentation_masks(
    left: np.ndarray,
    right: np.ndarray,
    num_classes: int,
    alpha: float = 0.5,
) -> np.ndarray:
    """One-hot probability interpolation followed by channel argmax."""
    if left.shape != right.shape:
        raise ValueError("Segmentation masks must have identical shapes.")

    left_one_hot = np.eye(num_classes, dtype=np.float32)[left]
    right_one_hot = np.eye(num_classes, dtype=np.float32)[right]
    probabilities = (1.0 - alpha) * left_one_hot + alpha * right_one_hot
    return probabilities.argmax(axis=-1).astype(np.uint8)
