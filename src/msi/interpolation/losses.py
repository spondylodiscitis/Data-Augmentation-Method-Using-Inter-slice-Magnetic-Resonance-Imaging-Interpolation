from __future__ import annotations

import torch
import torch.nn.functional as F


def kl_divergence(mean: torch.Tensor, log_variance: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.mean(
        1.0 + log_variance - mean.square() - log_variance.exp()
    )


def differentiable_ssim_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 7,
) -> torch.Tensor:
    """Small differentiable SSIM approximation for interpolation training."""
    padding = window_size // 2
    mean_p = F.avg_pool2d(prediction, window_size, 1, padding)
    mean_t = F.avg_pool2d(target, window_size, 1, padding)
    variance_p = F.avg_pool2d(prediction.square(), window_size, 1, padding) - mean_p.square()
    variance_t = F.avg_pool2d(target.square(), window_size, 1, padding) - mean_t.square()
    covariance = (
        F.avg_pool2d(prediction * target, window_size, 1, padding)
        - mean_p * mean_t
    )

    c1, c2 = 0.01**2, 0.03**2
    ssim = (
        (2 * mean_p * mean_t + c1)
        * (2 * covariance + c2)
        / (
            (mean_p.square() + mean_t.square() + c1)
            * (variance_p + variance_t + c2)
        )
    )
    return 1.0 - ssim.mean()
