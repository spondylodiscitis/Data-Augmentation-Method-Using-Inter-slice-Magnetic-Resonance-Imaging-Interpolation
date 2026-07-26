from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


def psnr_ssim(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    prediction = np.asarray(prediction)
    target = np.asarray(target)

    if mask is not None and np.any(mask):
        ys, xs = np.where(mask)
        prediction = prediction[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        target = target[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    return (
        float(peak_signal_noise_ratio(target, prediction, data_range=1.0)),
        float(structural_similarity(target, prediction, data_range=1.0)),
    )


def batch_psnr_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> Tuple[float, float]:
    prediction_np = prediction.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    values = [
        psnr_ssim(prediction_np[index, 0], target_np[index, 0])
        for index in range(len(prediction_np))
    ]
    return (
        float(np.mean([value[0] for value in values])),
        float(np.mean([value[1] for value in values])),
    )
