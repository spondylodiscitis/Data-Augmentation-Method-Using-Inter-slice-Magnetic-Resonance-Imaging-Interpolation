from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from msi.labels.io import read_segmentation_mask
from msi.utils import is_image_file, natural_key


class SegmentationDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        class_names: List[str],
        image_size: int = 512,
    ) -> None:
        self.root = Path(root)
        self.image_size = int(image_size)
        self.class_to_id = {
            name: index for index, name in enumerate(class_names)
        }

        candidates = sorted(
            (
                path
                for path in self.root.rglob("*")
                if path.is_file()
                and is_image_file(path)
                and path.suffix.lower() != ".png"
            ),
            key=natural_key,
        )
        self.samples: List[Tuple[Path, Path]] = []
        for image_path in candidates:
            json_path = image_path.with_suffix(".json")
            png_path = image_path.with_suffix(".png")
            if json_path.exists() or png_path.exists():
                self.samples.append((image_path, json_path if json_path.exists() else png_path))

        if not self.samples:
            raise RuntimeError(f"No image-mask pairs found under: {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, _ = self.samples[index]
        with Image.open(image_path) as image:
            image.load()
            image = image.convert("L")
            original_size = image.size
            image = image.resize(
                (self.image_size, self.image_size),
                Image.Resampling.BILINEAR,
            )
            image_array = np.asarray(image, dtype=np.float32) / 255.0

        mask = read_segmentation_mask(image_path, self.class_to_id)
        mask = np.asarray(
            Image.fromarray(mask).resize(
                (self.image_size, self.image_size),
                Image.Resampling.NEAREST,
            ),
            dtype=np.int64,
        )

        return (
            torch.from_numpy(image_array).unsqueeze(0).float(),
            torch.from_numpy(mask).long(),
        )
