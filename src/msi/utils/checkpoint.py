from __future__ import annotations

import os
from pathlib import Path

import torch


def atomic_torch_save(state: dict, destination: str | Path) -> None:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, destination)


def load_state_dict(
    model,
    checkpoint_path: str | Path,
    device: torch.device,
    key: str = "state_dict",
):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get(key, checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state, strict=True)
    model.to(device)
    return checkpoint
