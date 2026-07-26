from __future__ import annotations

import csv
from pathlib import Path

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from msi.models.unet import UNetInterpolator
from msi.utils.checkpoint import atomic_torch_save


class SegmentationUNet(UNetInterpolator):
    def __init__(self, num_classes: int) -> None:
        super().__init__(input_channels=1)
        self.output = nn.Conv2d(64, num_classes, 1)


def dice_and_miou(logits: torch.Tensor, target: torch.Tensor, num_classes: int):
    prediction = logits.argmax(dim=1)
    dice_values, iou_values = [], []

    for class_id in range(1, num_classes):
        predicted = prediction == class_id
        actual = target == class_id
        intersection = (predicted & actual).sum().float()
        union = (predicted | actual).sum().float()
        denominator = predicted.sum().float() + actual.sum().float()

        if denominator > 0:
            dice_values.append((2 * intersection / denominator).item())
        if union > 0:
            iou_values.append((intersection / union).item())

    dice = sum(dice_values) / max(len(dice_values), 1)
    miou = sum(iou_values) / max(len(iou_values), 1)
    return dice, miou


def train_segmentation_model(
    train_loader,
    validation_loader,
    test_loader,
    output_dir: Path,
    configuration,
    device: torch.device,
):
    config = configuration.downstream.segmentation
    model = SegmentationUNet(int(config.num_classes)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )
    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")
    stale = 0
    for epoch in range(1, int(config.epochs) + 1):
        model.train()
        for images, masks in tqdm(train_loader, desc=f"Segmentation {epoch}"):
            images, masks = images.to(device), masks.to(device)
            loss = criterion(model(images), masks)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        model.eval()
        validation_loss = 0.0
        with torch.inference_mode():
            for images, masks in validation_loader:
                images, masks = images.to(device), masks.to(device)
                validation_loss += float(criterion(model(images), masks))
        validation_loss /= max(len(validation_loader), 1)

        if validation_loss < best_loss:
            best_loss = validation_loss
            stale = 0
            atomic_torch_save(
                {"state_dict": model.state_dict(), "epoch": epoch},
                output_dir / "best.pth",
            )
        else:
            stale += 1
            if stale >= int(config.patience):
                break

    checkpoint = torch.load(output_dir / "best.pth", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    dice_total = miou_total = 0.0
    with torch.inference_mode():
        for images, masks in test_loader:
            images, masks = images.to(device), masks.to(device)
            dice, miou = dice_and_miou(
                model(images),
                masks,
                int(config.num_classes),
            )
            dice_total += dice
            miou_total += miou

    return {
        "test_dice": dice_total / max(len(test_loader), 1),
        "test_miou": miou_total / max(len(test_loader), 1),
    }
