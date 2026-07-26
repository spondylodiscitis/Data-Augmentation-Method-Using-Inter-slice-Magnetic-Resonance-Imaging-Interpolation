from __future__ import annotations

from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from msi.data.sequence import TripletRecord


def _load_gray(path, image_size: int):
    with Image.open(path) as image:
        image.load()
        image = image.convert("L").resize(
            (image_size, image_size),
            Image.Resampling.BILINEAR,
        )
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


class InterpolationTripletDataset(Dataset):
    """Input: left/right slices. Target: actual middle slice."""

    def __init__(self, triplets: List[TripletRecord], image_size: int) -> None:
        self.triplets = triplets
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, index: int):
        triplet = self.triplets[index]
        left = _load_gray(triplet.left.image_path, self.image_size)
        middle = _load_gray(triplet.middle.image_path, self.image_size)
        right = _load_gray(triplet.right.image_path, self.image_size)
        inputs = torch.cat([left, right], dim=0)

        metadata = {
            "patient_id": triplet.middle.patient_id,
            "middle_image": str(triplet.middle.image_path),
            "middle_label": (
                str(triplet.middle.label_path)
                if triplet.middle.label_path is not None
                else ""
            ),
        }
        return inputs, middle, metadata


def collate_triplets(batch):
    inputs, targets, metadata = zip(*batch)
    return torch.stack(inputs), torch.stack(targets), list(metadata)
