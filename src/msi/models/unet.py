from __future__ import annotations

import torch
import torch.nn as nn

from msi.models.blocks import DoubleConv, ResidualBlock


class UNetInterpolator(nn.Module):
    def __init__(self, input_channels: int = 2, base_channels: int = 64) -> None:
        super().__init__()
        c = base_channels
        self.pool = nn.MaxPool2d(2)
        self.encoder1 = DoubleConv(input_channels, c)
        self.encoder2 = DoubleConv(c, c * 2)
        self.encoder3 = DoubleConv(c * 2, c * 4)
        self.encoder4 = DoubleConv(c * 4, c * 8)
        self.bottleneck = DoubleConv(c * 8, c * 16)

        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, 2, 2)
        self.decoder4 = DoubleConv(c * 16, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, 2)
        self.decoder3 = DoubleConv(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, 2)
        self.decoder2 = DoubleConv(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, 2)
        self.decoder1 = DoubleConv(c * 2, c)
        self.output = nn.Conv2d(c, 1, 1)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        e1 = self.encoder1(tensor)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        e4 = self.encoder4(self.pool(e3))
        bottleneck = self.bottleneck(self.pool(e4))

        d4 = self.decoder4(torch.cat([self.up4(bottleneck), e4], dim=1))
        d3 = self.decoder3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.decoder2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.decoder1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)


class ResUNetInterpolator(nn.Module):
    def __init__(self, input_channels: int = 2, base_channels: int = 64) -> None:
        super().__init__()
        c = base_channels
        self.encoder1 = ResidualBlock(input_channels, c)
        self.encoder2 = ResidualBlock(c, c * 2, stride=2)
        self.encoder3 = ResidualBlock(c * 2, c * 4, stride=2)
        self.encoder4 = ResidualBlock(c * 4, c * 8, stride=2)
        self.bottleneck = ResidualBlock(c * 8, c * 16, stride=2)

        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, 2, 2)
        self.decoder4 = DoubleConv(c * 16, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, 2)
        self.decoder3 = DoubleConv(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, 2)
        self.decoder2 = DoubleConv(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, 2)
        self.decoder1 = DoubleConv(c * 2, c)
        self.output = nn.Conv2d(c, 1, 1)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        e1 = self.encoder1(tensor)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        bottleneck = self.bottleneck(e4)

        d4 = self.decoder4(torch.cat([self.up4(bottleneck), e4], dim=1))
        d3 = self.decoder3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.decoder2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.decoder1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)
