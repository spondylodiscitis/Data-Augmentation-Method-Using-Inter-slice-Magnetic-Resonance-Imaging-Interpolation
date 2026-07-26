from __future__ import annotations

import torch


def residual_prediction(
    inputs: torch.Tensor,
    residual_logits: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    baseline = 0.5 * (inputs[:, 0:1] + inputs[:, 1:2])
    return (baseline + scale * torch.tanh(residual_logits)).clamp(0.0, 1.0)


def predict_interpolated(
    name: str,
    model,
    inputs: torch.Tensor,
    residual_scale: float,
) -> torch.Tensor:
    name = name.lower()
    if name == "average":
        return 0.5 * (inputs[:, 0:1] + inputs[:, 1:2])

    output = model(inputs)
    if name == "vae":
        output = output[0]

    if name in {"ae", "vae", "pggan"}:
        return residual_prediction(inputs, output, residual_scale)

    return torch.sigmoid(output)
