from __future__ import annotations

from msi.models.autoencoder import (
    AutoencoderInterpolator,
    VariationalAutoencoderInterpolator,
)
from msi.models.pggan import PGGANDiscriminator, PGGANGenerator
from msi.models.unet import ResUNetInterpolator, UNetInterpolator


def build_interpolator(name: str):
    name = name.lower()
    if name == "average":
        return None
    if name == "ae":
        return AutoencoderInterpolator()
    if name == "vae":
        return VariationalAutoencoderInterpolator()
    if name == "unet":
        return UNetInterpolator()
    if name == "resunet":
        return ResUNetInterpolator()
    if name == "pggan":
        return PGGANGenerator()
    raise ValueError(f"Unknown interpolator: {name}")


def build_pggan_pair():
    return PGGANGenerator(), PGGANDiscriminator()
