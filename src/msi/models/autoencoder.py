from __future__ import annotations

import torch
import torch.nn as nn


class AutoencoderInterpolator(nn.Module):
    def __init__(self, input_channels: int = 2, channels: int = 64) -> None:
        super().__init__()
        c = channels
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, c, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c * 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 4, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 4, c * 8, 4, 2, 1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c * 8, c * 4, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 4, c * 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 2, c, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c, 1, 4, 2, 1),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(tensor))


class VariationalAutoencoderInterpolator(nn.Module):
    """Spatial VAE that preserves a convolutional latent map."""

    def __init__(self, input_channels: int = 2, channels: int = 64) -> None:
        super().__init__()
        c = channels
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, c, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c * 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 4, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 4, c * 8, 4, 2, 1),
            nn.ReLU(inplace=True),
        )
        self.mean = nn.Conv2d(c * 8, c * 8, 1)
        self.log_variance = nn.Conv2d(c * 8, c * 8, 1)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c * 8, c * 4, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 4, c * 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 2, c, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c, 1, 4, 2, 1),
        )

    def forward(self, tensor: torch.Tensor):
        features = self.features(tensor)
        mean = self.mean(features)
        log_variance = self.log_variance(features)
        if self.training:
            noise = torch.randn_like(mean)
            latent = mean + noise * torch.exp(0.5 * log_variance)
        else:
            latent = mean
        return self.decoder(latent), mean, log_variance
