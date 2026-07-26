from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from msi.interpolation.losses import (
    differentiable_ssim_loss,
    kl_divergence,
)
from msi.interpolation.predict import predict_interpolated
from msi.metrics import batch_psnr_ssim
from msi.models.registry import build_interpolator, build_pggan_pair
from msi.utils.checkpoint import atomic_torch_save


def _append_history(path: Path, row: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _evaluate(name, model, loader, device, config):
    model.eval()
    total_loss = total_psnr = total_ssim = 0.0
    batches = 0
    with torch.inference_mode():
        for inputs, targets, _ in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            predictions = predict_interpolated(
                name,
                model,
                inputs,
                float(config.interpolation.residual_scale),
            )
            l1 = F.l1_loss(predictions, targets)
            ssim_loss = differentiable_ssim_loss(predictions, targets)
            loss = (
                float(config.interpolation.reconstruction_l1_weight) * l1
                + float(config.interpolation.reconstruction_ssim_weight) * ssim_loss
            )
            psnr, ssim = batch_psnr_ssim(predictions, targets)
            total_loss += float(loss)
            total_psnr += psnr
            total_ssim += ssim
            batches += 1
    return {
        "validation_loss": total_loss / max(batches, 1),
        "psnr": total_psnr / max(batches, 1),
        "ssim": total_ssim / max(batches, 1),
    }


def _train_pggan(train_loader, validation_loader, device, output_dir, config):
    generator, discriminator = build_pggan_pair()
    generator, discriminator = generator.to(device), discriminator.to(device)
    opt_g = torch.optim.Adam(
        generator.parameters(),
        lr=float(config.interpolation.pggan_generator_learning_rate),
        betas=(0.0, 0.9),
    )
    opt_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=float(config.interpolation.pggan_discriminator_learning_rate),
        betas=(0.0, 0.9),
    )

    best = float("inf")
    stale = 0
    for epoch in range(1, int(config.interpolation.epochs) + 1):
        generator.train()
        discriminator.train()

        for inputs, targets, _ in tqdm(
            train_loader,
            desc=f"PGGAN {epoch}",
            dynamic_ncols=True,
        ):
            inputs, targets = inputs.to(device), targets.to(device)

            with torch.no_grad():
                fake = predict_interpolated(
                    "pggan",
                    generator,
                    inputs,
                    float(config.interpolation.residual_scale),
                )
            loss_d = (
                F.relu(1.0 - discriminator(inputs, targets)).mean()
                + F.relu(1.0 + discriminator(inputs, fake)).mean()
            )
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            fake = predict_interpolated(
                "pggan",
                generator,
                inputs,
                float(config.interpolation.residual_scale),
            )
            loss_g = (
                -discriminator(inputs, fake).mean()
                + float(config.interpolation.pggan_l1_weight)
                * F.l1_loss(fake, targets)
            )
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()

        metrics = _evaluate(
            "pggan",
            generator,
            validation_loader,
            device,
            config,
        )
        _append_history(
            output_dir / "history.csv",
            {"epoch": epoch, **metrics},
        )

        if metrics["validation_loss"] < best:
            best = metrics["validation_loss"]
            stale = 0
            atomic_torch_save(
                {
                    "generator": generator.state_dict(),
                    "discriminator": discriminator.state_dict(),
                    "epoch": epoch,
                    **metrics,
                },
                output_dir / "best.pth",
            )
        else:
            stale += 1
            if stale >= int(config.interpolation.early_stopping_patience):
                break

    checkpoint = torch.load(output_dir / "best.pth", map_location="cpu")
    generator.load_state_dict(checkpoint["generator"])
    generator.to(device).eval()
    return generator, checkpoint


def train_interpolator(
    name,
    train_loader,
    validation_loader,
    device,
    output_dir,
    config,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if name == "average":
        return None, _evaluate(name, None, validation_loader, device, config)

    if name == "pggan":
        return _train_pggan(
            train_loader,
            validation_loader,
            device,
            output_dir,
            config,
        )

    model = build_interpolator(name).to(device)
    learning_rate = (
        float(config.interpolation.vae_learning_rate)
        if name == "vae"
        else float(config.interpolation.learning_rate)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(config.interpolation.epochs),
    )

    best = float("inf")
    stale = 0
    for epoch in range(1, int(config.interpolation.epochs) + 1):
        model.train()
        for inputs, targets, _ in tqdm(
            train_loader,
            desc=f"{name} {epoch}",
            dynamic_ncols=True,
        ):
            inputs, targets = inputs.to(device), targets.to(device)
            raw = model(inputs)

            kl = inputs.new_tensor(0.0)
            if name == "vae":
                logits, mean, log_variance = raw
                # VAE returns logits and latent-distribution parameters.
                baseline = 0.5 * (inputs[:, 0:1] + inputs[:, 1:2])
                predictions = (
                    baseline
                    + float(config.interpolation.residual_scale)
                    * torch.tanh(logits)
                ).clamp(0, 1)
                kl = kl_divergence(mean, log_variance)
            else:
                predictions = predict_interpolated(
                    name,
                    model,
                    inputs,
                    float(config.interpolation.residual_scale),
                )

            l1 = F.l1_loss(predictions, targets)
            ssim_loss = differentiable_ssim_loss(predictions, targets)
            loss = (
                float(config.interpolation.reconstruction_l1_weight) * l1
                + float(config.interpolation.reconstruction_ssim_weight) * ssim_loss
                + (0.1 * min(1.0, epoch / 50.0) * kl if name == "vae" else 0.0)
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        metrics = _evaluate(name, model, validation_loader, device, config)
        _append_history(output_dir / "history.csv", {"epoch": epoch, **metrics})

        if metrics["validation_loss"] < best:
            best = metrics["validation_loss"]
            stale = 0
            atomic_torch_save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    **metrics,
                },
                output_dir / "best.pth",
            )
        else:
            stale += 1
            if stale >= int(config.interpolation.early_stopping_patience):
                break

    checkpoint = torch.load(output_dir / "best.pth", map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint
