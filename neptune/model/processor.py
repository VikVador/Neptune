r"""Latent processor, a stochastic transformer forecasting the next latent states."""

__all__ = [
    "GroupedDiTBlock",
    "GroupedSelfAttention",
    "Processor",
    "ProcessorRollout",
]

import torch
import torch.nn as nn
import torch.nn.functional as F

from azula.nn.attention import MultiheadSelfAttention
from azula.nn.dit import DiTBlock
from azula.nn.utils import checkpoint
from collections.abc import Sequence
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import Tensor
from typing import Any

from neptune.data.weights import get_weights_cells
from neptune.model.fgn import _positions


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    r"""Rotate the pairs of channels of the queries or keys by their RoPE angles.

    Arguments:
        x   : Queries or keys (*, H, L, C).
        cos : Cosines of the angles, broadcasting with (*, H, L, C / 2).
        sin : Sines of the angles, broadcasting with (*, H, L, C / 2).

    Returns:
        x : Rotated queries or keys (*, H, L, C).
    """

    real, imag = x.unflatten(-1, (-1, 2)).unbind(-1)

    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2)


class GroupedSelfAttention(MultiheadSelfAttention):
    r"""Creates a multi-head self-attention layer whose tokens share their positions across the batch.

    Arguments:
        channels : Number of channels C.
        kwargs   : Keyword arguments of MultiheadSelfAttention (pos_channels, attention_heads, rope, ...).
    """

    def __init__(self, channels: int, **kwargs: Any) -> None:
        super().__init__(channels, **kwargs)

        # One fused kernel brings RoPE from 28 % to 7 % of a training step at width 2048, compiled here
        # rather than at import, as a compiled function cannot be pickled with the module by dawgz
        self.rotate = torch.compile(_rotate)

    def forward(
        self,
        x: Tensor,
        pos: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        r"""Attend between the tokens of each sample.

        Arguments:
            x    : Tokens (B, L, C).
            pos  : Positions of the tokens, the same for every sample (L, P).
            mask : Attention mask, broadcasting with (B, H, L, L).

        Returns:
            y : Output tokens (B, L, C).
        """

        q, k, v = rearrange(self.qkv_proj(x), "... L (n H C) -> n ... H L C", n=3, H=self.heads)
        q, k = self.qk_norm(q), self.qk_norm(k)

        # The angles are computed once and broadcast over the samples, without float32 copies of q and k
        if self.theta_proj is not None:
            theta = rearrange(self.theta_proj(pos.float()), "L (H C) -> H L C", H=self.heads)
            cos, sin = torch.cos(theta).to(q.dtype), torch.sin(theta).to(q.dtype)
            q, k = self.rotate(q, cos, sin), self.rotate(k, cos, sin)

        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )

        return self.y_proj(rearrange(y, "... H L C -> ... L (H C)"))


class GroupedDiTBlock(DiTBlock):
    r"""Creates a modulated DiT block whose self-attention shares the positions of its tokens across the batch.

    Arguments:
        channels     : Number of channels C.
        mod_features : Dimension D of the modulation vector.
        kwargs       : Keyword arguments of the DiTBlock (ffn_factor, checkpointing, rope, ...).
    """

    def __init__(self, channels: int, mod_features: int = 0, **kwargs: Any) -> None:
        super().__init__(channels, mod_features, **kwargs)

        # Same layers and parameter names as the self-attention of azula, only its forward differs
        block_kwargs = ("ffn_factor", "ffn_activation", "dropout", "checkpointing")
        self.msa = GroupedSelfAttention(
            channels, **{key: v for key, v in kwargs.items() if key not in block_kwargs}
        )
        if self.ada_zero is None:
            self.msa.y_proj.weight.data.mul_(1e-2)


class Processor(nn.Module):
    r"""Creates the latent processor, an FGN transformer with one token per latent cell, all its channels together.

    Arguments:
        input_states         : Number of previous latent states N given as input.
        lat_channels_surface : Number of latent channels C_s of the surface.
        lat_channels_ocean   : Number of latent channels C_o of the ocean.
        lat_channels_era5    : Number of latent channels C_f of the ERA5 forcing.
        shape_ocean          : Latent grid of the ocean (Z', Y', X'), surface and ERA5 on (Y', X').
        mod_features         : Dimension D of the modulation noise vector.
        date_features        : Dimension D_d of the encoded date appended to the noise vector, 0 without the date.
        date_projection      : Dimension the encoded date is projected to by a linear layer, 0 to append it as it is.
        increments           : Whether to predict the increment from the last input state.
        hid_channels         : Number of hidden channels C_h of the tokens.
        hid_blocks           : Number of transformer blocks.
        attention_heads      : Number of attention heads H.
        kwargs               : Keyword arguments of the blocks (ffn_factor, dropout, rope, ...).
    """

    def __init__(
        self,
        input_states: int = 2,
        lat_channels_surface: int = 32,
        lat_channels_ocean: int = 256,
        lat_channels_era5: int = 32,
        shape_ocean: Sequence[int] = (6, 32, 72),
        mod_features: int = 32,
        date_features: int = 2,
        date_projection: int = 0,
        increments: bool = True,
        hid_channels: int = 1024,
        hid_blocks: int = 16,
        attention_heads: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        # The checkpoints saved before the other variants were removed still name their options in their configuration
        legacy = {
            "variant": "cells",
            "attention": "global",
            "absolute_positions": False,
            "increments_scale": False,
        }
        for key, value in legacy.items():
            assert kwargs.pop(key, value) == value, (
                f"ERROR - {key} must be {value}, the other variants were removed."
            )
        kwargs.pop("window_size", None)

        self.mod_features = mod_features
        self.date_features = date_features
        self.increments = increments
        self.shape_ocean = list(shape_ocean)
        self.shape_surface = self.shape_ocean[1:]
        modulation = mod_features + (date_projection or date_features)

        # The encoded date is projected to a few features before joining the noise
        self.date_proj = nn.Linear(date_features, date_projection) if date_projection else None

        # A token holds a whole latent cell, its surface, its ocean column, its forcing and its static fields
        self.register_buffer("static", get_weights_cells(), persistent=False)
        channels_in = input_states * (
            lat_channels_surface + lat_channels_ocean * self.shape_ocean[0]
        )
        channels_in += lat_channels_era5 + len(self.static)
        self.lat_channels = [lat_channels_surface, lat_channels_ocean * self.shape_ocean[0]]
        self.in_cells = nn.Linear(channels_in, hid_channels)
        self.out_cells = nn.Linear(hid_channels, sum(self.lat_channels))
        nn.init.zeros_(self.out_cells.weight)
        nn.init.zeros_(self.out_cells.bias)

        # The noise and the date modulate every normalization layer, the positions entering through RoPE only
        config = {
            "mod_features": modulation,
            "pos_channels": 2,
            "attention_heads": attention_heads,
        }
        self.blocks = nn.ModuleList([
            GroupedDiTBlock(hid_channels, **config, **kwargs) for _ in range(hid_blocks)
        ])

        self.out_norm = nn.RMSNorm(hid_channels, elementwise_affine=False, eps=1e-5)
        self.out_ada_zero = nn.Sequential(
            nn.Linear(modulation, 2 * hid_channels),
            Rearrange("... (n C) -> n ... 1 C", n=2),
        )
        self.out_ada_zero[0].weight.data.mul_(1e-2)
        self.out_ada_zero[0].bias.data.zero_()

        # Positions (latitude, longitude) of the cells
        self.register_buffer("positions", _positions(self.shape_surface), persistent=False)

    def trunk(self, fields: list[Tensor], mod: Tensor) -> Tensor:
        r"""Run the transformer on the cells, from their input channels to their output channels.

        Arguments:
            fields : Input fields of the cells, joined with the static fields along the channels [(B, C_i, Y', X')].
            mod    : Modulation vector of every block (B, D + D_d).

        Returns:
            y : Output channels of the cells, the surface then the ocean (B, C_s + C_o * Z', Y', X').
        """

        # The channels of a cell: the input fields and the static fields (B, C_in, Y', X')
        x = torch.cat(
            [*fields, self.static.expand(len(mod), *self.static.shape).to(fields[0].dtype)], dim=1
        )
        h = self.in_cells(x.flatten(2).transpose(1, 2))

        for block in self.blocks:
            h = block(h, mod, pos=self.positions)

        a, b = self.out_ada_zero(mod)

        return (
            self.out_cells((a + 1) * self.out_norm(h) + b)
            .transpose(1, 2)
            .unflatten(2, self.shape_surface)
        )

    def forward(
        self,
        z_inp_s: Tensor,
        z_inp_o: Tensor,
        z_f: Tensor,
        date: Tensor,
        members: int = 1,
    ) -> tuple[Tensor, Tensor]:
        r"""Forecast the next latent surface and ocean states, for each member of an ensemble.

        Arguments:
            z_inp_s : Previous latent surface states, oldest first (B, N, C_s, Y', X').
            z_inp_o : Previous latent ocean states, oldest first (B, N, C_o, Z', Y', X').
            z_f     : Latent ERA5 forcing of the forecasted day (B, C_f, Y', X').
            date    : Encoded date of the forecasted day, e.g. (sin, cos) of its year progress (B, D_d).
            members : Number of ensemble members E, each with its own noise vector.

        Returns:
            z_out_s : Next latent surface states (B, E, C_s, Y', X').
            z_out_o : Next latent ocean states (B, E, C_o, Z', Y', X').
        """

        batch = len(z_inp_s)

        # Repeating the inputs for each member, (B, ...) → (B * E, ...)
        z_inp_s, z_inp_o, z_f, date = (
            t.repeat_interleave(members, dim=0) for t in (z_inp_s, z_inp_o, z_f, date)
        )

        # One noise vector per member, joined to the date to modulate every block
        noise = torch.randn(len(z_inp_s), self.mod_features, device=z_inp_s.device)
        date = date[:, : self.date_features]
        mod = torch.cat([noise, date if self.date_proj is None else self.date_proj(date)], dim=-1)

        y = self.trunk([z_inp_s.flatten(1, 2), z_inp_o.flatten(1, 3), z_f], mod)
        z_out_s, z_out_o = y.split(self.lat_channels, dim=1)
        z_out_o = z_out_o.unflatten(1, (-1, self.shape_ocean[0]))

        # The increment is added to the last input state
        if self.increments:
            z_out_s = z_inp_s[:, -1] + z_out_s
            z_out_o = z_inp_o[:, -1] + z_out_o

        return z_out_s.unflatten(0, (batch, members)), z_out_o.unflatten(0, (batch, members))


class ProcessorRollout(nn.Module):
    r"""Creates the rollout of a processor over K days, each member of the ensemble following its own trajectory.

    Arguments:
        processor     : Latent processor.
        checkpointing : Whether each day is recomputed during the backward pass, instead of keeping its activations.
    """

    def __init__(self, processor: Processor, checkpointing: bool = True) -> None:
        super().__init__()

        self.processor = processor
        self.checkpointing = checkpointing

    def _step(self, z_s: Tensor, z_o: Tensor, z_f: Tensor, date: Tensor) -> tuple[Tensor, Tensor]:
        r"""Forecast the next day of every trajectory, a single member each.

        Arguments:
            z_s  : Previous surface latents of each trajectory (B * E, N, C_s, Y', X').
            z_o  : Previous ocean latents of each trajectory (B * E, N, C_o, Z', Y', X').
            z_f  : ERA5 latents of the forecasted day (B * E, C_f, Y', X').
            date : Encoded date of the forecasted day (B * E, D_d).

        Returns:
            y_s : Next surface latents (B * E, C_s, Y', X').
            y_o : Next ocean latents (B * E, C_o, Z', Y', X').
        """

        y_s, y_o = self.processor(z_s, z_o, z_f, date)

        return y_s[:, 0], y_o[:, 0]

    def forward(
        self,
        z_inp_s: Tensor,
        z_inp_o: Tensor,
        z_f: Tensor,
        date: Tensor,
        members: int = 1,
    ) -> tuple[Tensor, Tensor]:
        r"""Forecast K days autoregressively, each forecast becoming the last input state of the next day.

        Arguments:
            z_inp_s : Previous latent surface states, oldest first (B, N, C_s, Y', X').
            z_inp_o : Previous latent ocean states, oldest first (B, N, C_o, Z', Y', X').
            z_f     : Latent ERA5 forcing of each forecasted day (B, K, C_f, Y', X').
            date    : Encoded date of each forecasted day (B, K, D_d).
            members : Number of ensemble members E, each with its own noise at every day.

        Returns:
            z_out_s : Forecasted latent surface states (B, E, K, C_s, Y', X').
            z_out_o : Forecasted latent ocean states (B, E, K, C_o, Z', Y', X').
        """

        # The members join the batch, so that each of them draws its own noise and follows its own trajectory
        z_s, z_o, z_f, date = (
            t.repeat_interleave(members, dim=0) for t in (z_inp_s, z_inp_o, z_f, date)
        )

        # The noise and the dropout are drawn again identically when a day is recomputed
        step = checkpoint(self._step) if self.checkpointing and self.training else self._step

        outputs_s, outputs_o = [], []
        for k in range(z_f.shape[1]):
            y_s, y_o = step(z_s, z_o, z_f[:, k], date[:, k])
            outputs_s.append(y_s)
            outputs_o.append(y_o)
            z_s = torch.cat([z_s[:, 1:], y_s[:, None]], dim=1)
            z_o = torch.cat([z_o[:, 1:], y_o[:, None]], dim=1)

        return (
            torch.stack(outputs_s, dim=1).unflatten(0, (-1, members)),
            torch.stack(outputs_o, dim=1).unflatten(0, (-1, members)),
        )
