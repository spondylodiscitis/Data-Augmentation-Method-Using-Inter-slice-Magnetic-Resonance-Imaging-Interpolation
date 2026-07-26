from __future__ import annotations

import torch
import torch.nn as nn


class PGGANGenerator(nn.Module):
    """Conditional residual generator used as the GAN interpolation baseline.

    The supplied research code names this model PGGAN. This implementation keeps
    its conditional adversarial training behavior and residual output while
    avoiding progressive-stage duplication in the experiment scripts.
    """

    def __init__(self, input_channels: int = 2, channels: int = 64) -> None:
        super().__init__()
        c = channels
        self.network = nn.Sequential(
            nn.Conv2d(input_channels, c, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c * 2, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 2, c * 4, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 4, c * 8, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(c * 8, c * 4, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(c * 4, c * 2, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(c * 2, c, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, 1, 3, padding=1),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.network(tensor)


class PGGANDiscriminator(nn.Module):
    def __init__(
        self,
        condition_channels: int = 2,
        image_channels: int = 1,
        channels: int = 64,
    ) -> None:
        super().__init__()
        input_channels = condition_channels + image_channels
        c = channels
        self.network = nn.Sequential(
            nn.Conv2d(input_channels, c, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c * 2, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 2, c * 4, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 4, 1, 3, padding=1),
        )

    def forward(
        self,
        condition: torch.Tensor,
        image: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(torch.cat([condition, image], dim=1))
