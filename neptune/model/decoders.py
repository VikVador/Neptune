r"""Deterministic decoders, mapping the latent states of a group of variables back to its physical states."""

__all__ = [
    "Decoder",
]

import torch
import torch.nn as nn

from shaggy.models.cae import ConvDecoder
from torch import Tensor
from typing import Any

from neptune.model.encoders import GROUPS


class Decoder(nn.Module):
    r"""Creates the deterministic decoder of a group of variables, from its latent grid to its standardized states.

    Arguments:
        group        : Group of variables, 'surface', 'ocean' or 'era5' (the forcing, decoded only to train its encoder).
        lat_channels : Number of latent channels C_z.
        config       : Keyword arguments of the ConvDecoder (hid_channels, stride, ...).
    """

    def __init__(
        self,
        group: str,
        lat_channels: int,
        **config: Any,
    ) -> None:
        super().__init__()

        # Security
        assert group in GROUPS, f"ERROR - group must be 'surface', 'ocean' or 'era5', got {group}."

        self.group = group
        self.lat_channels = lat_channels
        variables, shape = GROUPS[group]

        self.decoder = ConvDecoder(
            lat_channels,
            len(variables),
            spatial=len(shape),
            mod_features=None,
            **config,
        )

        # Each spatial dimension of the latent grid is multiplied by the scale of the decoder
        self.shape = [n // s for n, s in zip(shape, self.decoder.scale, strict=True)]

    def forward(self, z: Tensor) -> Tensor:
        r"""Decode latent grids into states, the last convolution in float32 whatever the autocast.

        Arguments:
            z : Latent grids (B, C_z, [Z',] Y', X').

        Returns:
            x : Standardized states (B, C, [Z,] Y, X).
        """

        h = self.decoder.ascent(self.decoder.in_proj(z))

        # The daily changes of the deep levels are below the precision of bfloat16, so the outputs are written in float32
        with torch.autocast(device_type=z.device.type, enabled=False):
            x = self.decoder.out_proj(self.decoder.out_norm(h.float()))

        return self.decoder.unpatch(x)
