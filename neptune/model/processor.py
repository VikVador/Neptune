r"""Latent processor, a stochastic transformer forecasting the next latent states."""

__all__ = [
    "DiTCrossBlock",
    "GroupedDiTBlock",
    "GroupedSelfAttention",
    "MultiheadCrossAttention",
    "Processor",
    "ProcessorRollout",
]

import torch
import torch.nn as nn
import torch.nn.functional as F

from azula.nn.attention import MultiheadSelfAttention, RoPEProjection, apply_rope
from azula.nn.dit import DiTBlock
from azula.nn.layers import SineEncoding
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
    r"""Creates a multi-head self-attention layer whose groups of tokens share their positions across the batch.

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
        r"""Attend between the tokens of each group.

        Arguments:
            x    : Tokens, the samples of the batch then the groups (B * G, L, C), or (B, L, C) for a single group.
            pos  : Positions of the tokens of each group (G, L, P), or (L, P) for a single group.
            mask : Attention mask, broadcasting with (B * G, H, L, L).

        Returns:
            y : Output tokens (B * G, L, C).
        """

        q, k, v = rearrange(self.qkv_proj(x), "... L (n H C) -> n ... H L C", n=3, H=self.heads)
        q, k = self.qk_norm(q), self.qk_norm(k)

        # The angles are computed once per group and broadcast over the samples, without float32 copies of q and k
        if self.theta_proj is not None:
            theta = rearrange(
                self.theta_proj(pos.float()), "... L (H C) -> ... H L C", H=self.heads
            )
            cos, sin = torch.cos(theta).to(q.dtype), torch.sin(theta).to(q.dtype)
            groups = pos.shape[:-2]
            q = self.rotate(q.unflatten(0, (-1, *groups)), cos, sin).flatten(0, len(groups))
            k = self.rotate(k.unflatten(0, (-1, *groups)), cos, sin).flatten(0, len(groups))

        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )

        return self.y_proj(rearrange(y, "... H L C -> ... L (H C)"))


class GroupedDiTBlock(DiTBlock):
    r"""Creates a modulated DiT block whose self-attention shares the positions of its groups across the batch.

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


def _attend(
    block: nn.Module,
    h: Tensor,
    mod: Tensor,
    positions: Tensor,
    levels: int,
    grid: Sequence[int],
    kind: str,
    window: int | Sequence[int] = 8,
    shift: bool = False,
) -> Tensor:
    r"""Apply a block whose attention only links the tokens of a level, of a column or of a window.

    Arguments:
        block     : Modulated DiT block, whose groups share their positions across the batch (GroupedDiTBlock).
        h         : Tokens of every level on the same grid, level after level (B, Lv * Y' * X', C).
        mod       : Modulation vector (B, D).
        positions : Positions (level, latitude, longitude) of the tokens (Lv * Y' * X', 3).
        levels    : Number of levels Lv.
        grid      : Horizontal grid (Y', X').
        kind      : 'level' (a whole level), 'column' (the Lv tokens of a column) or 'window' (a window of a level).
        window    : Sides (W_y, W_x) of the windows, in tokens, or W for square windows.
        shift     : Whether the windows are shifted by half a side, so that information crosses their edges.

    Returns:
        h : Updated tokens (B, Lv * Y' * X', C).
    """

    y, x = grid
    batch = len(h)
    h = h.unflatten(1, (levels, y, x))
    pos = positions.unflatten(0, (levels, y, x))

    def apply(tokens: Tensor, pos: Tensor, mask: Tensor | None = None) -> Tensor:
        r"""Apply the block to groups of tokens, each group attending to itself only.

        Arguments:
            tokens : Groups of tokens (B, G, L, C).
            pos    : Positions of the tokens of each group (G, L, 3).
            mask   : Attention mask of each group (G, 1, L, L).

        Returns:
            tokens : Updated groups of tokens (B, G, L, C).
        """

        # The groups join the batch, as the fused attention kernels only take one batch axis
        groups = tokens.shape[1]
        mask = None if mask is None else mask.repeat(batch, 1, 1, 1)
        tokens = block(
            tokens.flatten(0, 1),
            mod.repeat_interleave(groups, dim=0),
            pos=pos,
            mask=mask,
        )

        return tokens.unflatten(0, (batch, groups))

    if kind == "level":
        h = apply(h.flatten(2, 3), pos.flatten(1, 2))
        return h.flatten(1, 2)

    if kind == "column":
        h = apply(h.permute(0, 2, 3, 1, 4).flatten(1, 2), pos.permute(1, 2, 0, 3).flatten(0, 1))
        return h.unflatten(1, (y, x)).permute(0, 3, 1, 2, 4).flatten(1, 3)

    # Shifted windows wrap around the grid, the tokens brought from the other edge being masked out
    wy, wx = (window, window) if isinstance(window, int) else window
    sy, sx = (wy // 2, wx // 2) if shift else (0, 0)
    h, pos = h.roll((-sy, -sx), dims=(2, 3)), pos.roll((-sy, -sx), dims=(1, 2))
    h = rearrange(h, "B L (m W) (n V) C -> B (L m n) (W V) C", W=wy, V=wx)
    pos = rearrange(pos, "L (m W) (n V) P -> (L m n) (W V) P", W=wy, V=wx)

    # Only the shifted windows hold tokens from both edges, the others keep the fastest kernel without a mask
    mask = None
    if shift:
        distance = (pos[:, None, :, 1:] - pos[:, :, None, 1:]).abs()
        mask = (distance < torch.tensor([wy, wx], device=distance.device)).all(dim=-1)[:, None]

    h = apply(h, pos, mask)
    h = rearrange(h, "B (L m n) (W V) C -> B L (m W) (n V) C", L=levels, m=y // wy, W=wy, V=wx)

    return h.roll((sy, sx), dims=(2, 3)).flatten(1, 3)


class MultiheadCrossAttention(nn.Module):
    r"""Creates a multi-head cross-attention layer, the tokens attending to context tokens.

    Arguments:
        channels        : Number of channels C of the tokens and of the context.
        pos_channels    : Number of positional channels P, used by RoPE only.
        attention_heads : Number of attention heads H.
        rope            : Whether to use rotary positional embedding (RoPE).
    """

    def __init__(
        self,
        channels: int,
        pos_channels: int = 3,
        attention_heads: int = 1,
        rope: bool = False,
    ) -> None:
        super().__init__()

        # Security
        assert channels % attention_heads == 0, "ERROR - channels % attention_heads must be 0."

        self.heads = attention_heads
        self.q_proj = nn.Linear(channels, channels)
        self.kv_proj = nn.Linear(channels, 2 * channels)
        self.y_proj = nn.Linear(channels, channels, bias=False)
        self.qk_norm = nn.RMSNorm(channels // attention_heads, elementwise_affine=False, eps=1e-5)
        self.theta_proj = RoPEProjection(pos_channels, channels // 2) if rope else None

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        pos: Tensor | None = None,
        pos_context: Tensor | None = None,
    ) -> Tensor:
        r"""Attend from the tokens to the context tokens.

        Arguments:
            x           : Tokens (*, L, C).
            context     : Context tokens (*, L_c, C).
            pos         : Positions of the tokens (*, L, P), used by RoPE only.
            pos_context : Positions of the context tokens (*, L_c, P), used by RoPE only.

        Returns:
            y : Output tokens (*, L, C).
        """

        q = rearrange(self.q_proj(x), "... L (H C) -> ... H L C", H=self.heads)
        k, v = rearrange(self.kv_proj(context), "... L (n H C) -> n ... H L C", n=2, H=self.heads)
        q, k = self.qk_norm(q), self.qk_norm(k)

        # The queries and the keys are rotated by the angles of their own positions
        if self.theta_proj is not None:
            theta_q = rearrange(self.theta_proj(pos), "... L (H C) -> ... H L C", H=self.heads)
            theta_k = rearrange(
                self.theta_proj(pos_context), "... L (H C) -> ... H L C", H=self.heads
            )
            q, _ = apply_rope(q, q, theta_q)
            k, _ = apply_rope(k, k, theta_k)

        y = F.scaled_dot_product_attention(q, k, v)

        return self.y_proj(rearrange(y, "... H L C -> ... L (H C)"))


class DiTCrossBlock(DiTBlock):
    r"""Creates a modulated DiT block, with a cross-attention between its self-attention and FFN.

    Arguments:
        channels        : Number of channels C of the tokens and of the context.
        mod_features    : Dimension D of the modulation vector.
        pos_channels    : Number of positional channels P.
        attention_heads : Number of attention heads H.
        rope            : Whether to use rotary positional embedding (RoPE).
        kwargs          : Keyword arguments of the DiTBlock (ffn_factor, checkpointing, ...).
    """

    def __init__(
        self,
        channels: int,
        mod_features: int,
        pos_channels: int = 3,
        attention_heads: int = 1,
        rope: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            channels,
            mod_features,
            pos_channels=pos_channels,
            attention_heads=attention_heads,
            rope=rope,
            **kwargs,
        )

        self.mca = MultiheadCrossAttention(channels, pos_channels, attention_heads, rope)

        # Ada-Norm Zero of the cross-attention, initialized as the one of the DiTBlock
        self.ada_cross = nn.Sequential(
            nn.Linear(mod_features, 3 * channels),
            Rearrange("... (n C) -> n ... 1 C", n=3),
        )
        self.ada_cross[0].weight.data.mul_(1e-2)
        self.ada_cross[0].bias.data.zero_()

    def _forward(
        self,
        x: Tensor,
        context: Tensor,
        mod: Tensor,
        pos: Tensor | None = None,
        pos_context: Tensor | None = None,
    ) -> Tensor:
        r"""Update the tokens by self-attention, cross-attention to the context, then FFN.

        Arguments:
            x           : Tokens (*, L, C).
            context     : Context tokens (*, L_c, C).
            mod         : Modulation vector (*, D).
            pos         : Positions of the tokens (*, L, P).
            pos_context : Positions of the context tokens (*, L_c, P).

        Returns:
            y : Output tokens (*, L, C).
        """

        a1, b1, c1, a2, b2, c2 = self.ada_zero(mod)
        a3, b3, c3 = self.ada_cross(mod)

        x = x + c1 * self.msa((a1 + 1) * self.norm(x) + b1, pos)
        x = x + c3 * self.mca((a3 + 1) * self.norm(x) + b3, self.norm(context), pos, pos_context)
        x = x + c2 * self.ffn((a2 + 1) * self.norm(x) + b2)

        return x

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        mod: Tensor,
        pos: Tensor | None = None,
        pos_context: Tensor | None = None,
    ) -> Tensor:
        r"""Update the tokens, with activation checkpointing if enabled.

        Arguments:
            x           : Tokens (*, L, C).
            context     : Context tokens (*, L_c, C).
            mod         : Modulation vector (*, D).
            pos         : Positions of the tokens (*, L, P).
            pos_context : Positions of the context tokens (*, L_c, P).

        Returns:
            y : Output tokens (*, L, C).
        """

        if self.checkpointing:
            return checkpoint(self._forward, reentrant=not self.training)(
                x, context, mod, pos, pos_context
            )

        return self._forward(x, context, mod, pos, pos_context)


class Processor(nn.Module):
    r"""Creates the latent processor, an FGN transformer forecasting the next latent states.

    Arguments:
        variant              : Architecture, 'joint' (one sequence), 'cross' (two transformers), 'triple' (three), or
                               'cells' (one token per latent cell, all its channels and its static fields together).
        input_states         : Number of previous latent states N given as input.
        lat_channels_surface : Number of latent channels C_s of the surface.
        lat_channels_ocean   : Number of latent channels C_o of the ocean.
        lat_channels_era5    : Number of latent channels C_f of the ERA5 forcing.
        shape_ocean          : Latent grid of the ocean (Z', Y', X'), surface and ERA5 on (Y', X').
        ocean_columns        : Whether an ocean token holds a whole column (Z' levels) instead of one level.
        mod_features         : Dimension D of the modulation noise vector.
        date_features        : Dimension D_d of the encoded date appended to the noise vector, 0 without the date.
        date_projection      : Dimension the encoded date is projected to by a linear layer, 0 to append it as it is.
        increments           : Whether to predict the increment from the last input state.
        increments_scale     : Whether the predicted increment is scaled by the std of the daily increments.
        hid_channels        : Number of hidden channels C_h of the tokens.
        hid_blocks           : Number of transformer blocks (in each transformer for 'cross' and 'triple').
        attention_heads      : Number of attention heads H.
        attention            : Tokens linked by the attention of 'joint': 'global' (all), 'axial' (a level, then a
                               column, alternately) or 'window' (a square window of a level, then a column).
        window_size          : Sides (W_y, W_x) of the windows of 'window', in tokens, or W for square windows.
        absolute_positions   : Whether a sine embedding of the absolute position is added to each token.
        kwargs               : Keyword arguments of the blocks (ffn_factor, dropout, rope, ...).
    """

    def __init__(
        self,
        variant: str = "cross",
        input_states: int = 2,
        lat_channels_surface: int = 32,
        lat_channels_ocean: int = 256,
        lat_channels_era5: int = 32,
        shape_ocean: Sequence[int] = (6, 32, 72),
        ocean_columns: bool = False,
        mod_features: int = 32,
        date_features: int = 2,
        date_projection: int = 0,
        increments: bool = True,
        increments_scale: bool = False,
        hid_channels: int = 1024,
        hid_blocks: int = 16,
        attention_heads: int = 8,
        attention: str = "global",
        window_size: int | Sequence[int] = 8,
        absolute_positions: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        # Security
        if variant not in ("joint", "cross", "triple", "cells"):
            raise ValueError(
                f"ERROR - variant must be 'joint', 'cross', 'triple' or 'cells', got {variant}."
            )
        assert variant != "cells" or attention == "global", (
            f"ERROR - The 'cells' variant attends globally over its cells, got {attention}."
        )
        assert variant != "cells" or not absolute_positions, (
            "ERROR - The 'cells' variant gets its positions from RoPE and its static fields, not absolute_positions."
        )
        assert increments or not increments_scale, "ERROR - increments_scale needs increments."
        if attention not in ("global", "axial", "window"):
            raise ValueError(
                f"ERROR - attention must be 'global', 'axial' or 'window', got {attention}."
            )
        factorized = attention != "global"
        assert not factorized or (variant == "joint" and not ocean_columns), (
            "ERROR - A factorized attention needs the 'joint' variant with one token per ocean level."
        )
        sides = [window_size] * 2 if isinstance(window_size, int) else list(window_size)
        assert attention != "window" or all(
            n % w == 0 for n, w in zip(shape_ocean[1:], sides, strict=True)
        ), (
            f"ERROR - The grid {shape_ocean[1:]} must be divisible by window_size, got {window_size}."
        )

        self.variant = variant
        self.mod_features = mod_features
        self.date_features = date_features
        self.increments = increments
        self.increments_scale = increments_scale
        self.attention = attention
        self.window_size = window_size if isinstance(window_size, int) else tuple(window_size)
        self.shape_ocean = list(shape_ocean)
        self.shape_surface = self.shape_ocean[1:]
        self.ocean_columns = ocean_columns
        levels = self.shape_ocean[0] if ocean_columns else 1
        modulation = mod_features + (date_projection or date_features)

        # The encoded date is projected to a few features before joining the noise
        self.date_proj = nn.Linear(date_features, date_projection) if date_projection else None

        # 'cells': a token holds a whole latent cell, its surface, its ocean column, its forcing and its static fields
        if variant == "cells":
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

        # Each type of token has its own projection, its bias telling the types apart
        else:
            self.in_surface = nn.Linear(input_states * lat_channels_surface, hid_channels)
            self.in_ocean = nn.Linear(input_states * lat_channels_ocean * levels, hid_channels)
            self.in_era5 = nn.Linear(lat_channels_era5, hid_channels)
            self.out_surface = nn.Linear(hid_channels, lat_channels_surface)
            self.out_ocean = nn.Linear(hid_channels, lat_channels_ocean * levels)

            # Zero outputs at initialization: with increments, the processor starts as persistence
            for layer in (self.out_surface, self.out_ocean):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

        # Std of the daily increments of each channel (and level), set before training and saved with the weights
        if increments_scale:
            self.register_buffer("scale_surface", torch.ones(lat_channels_surface, 1, 1))
            self.register_buffer(
                "scale_ocean", torch.ones(lat_channels_ocean, shape_ocean[0], 1, 1)
            )

        # Absolute positional embedding, as in the DiT of azula
        self.pos_embedding = None
        if absolute_positions:
            self.pos_embedding = nn.Sequential(
                SineEncoding(hid_channels, omega=1e2),
                Rearrange("... P C -> ... (P C)"),
                nn.Linear(3 * hid_channels, hid_channels, bias=False),
            )
            self.pos_embedding[-1].weight.data.mul_(1e-2)

        # 'cross': ERA5 tokens in their own transformer, read by the state blocks (cross-attention)
        # 'joint': all the tokens in a single sequence, with full self-attention in every block
        # 'triple': ERA5, surface and ocean in three transformers, the surface and the ocean reading ERA5 and each other
        # In both, the noise and the date modulate every normalization layer
        block = GroupedDiTBlock if variant in ("joint", "cells") else DiTCrossBlock
        config = {
            "mod_features": modulation,
            "pos_channels": 2 if variant == "cells" else 3,
            "attention_heads": attention_heads,
            **kwargs,
        }

        self.blocks = nn.ModuleList([block(hid_channels, **config) for _ in range(hid_blocks)])
        if variant == "triple":
            self.blocks_ocean = nn.ModuleList([
                block(hid_channels, **config) for _ in range(hid_blocks)
            ])
        if variant in ("cross", "triple"):
            self.blocks_era5 = nn.ModuleList([
                DiTBlock(hid_channels, **config) for _ in range(hid_blocks)
            ])

        self.out_norm = nn.RMSNorm(hid_channels, elementwise_affine=False, eps=1e-5)
        self.out_ada_zero = nn.Sequential(
            nn.Linear(modulation, 2 * hid_channels),
            Rearrange("... (n C) -> n ... 1 C", n=2),
        )
        self.out_ada_zero[0].weight.data.mul_(1e-2)
        self.out_ada_zero[0].bias.data.zero_()

        # Token positions (level, latitude, longitude), surface at level -1, ERA5 above at level -2
        positions_surface = _positions((1, *self.shape_surface))
        positions_surface[:, 0] = -1
        positions_ocean = _positions(
            (1, *self.shape_surface) if ocean_columns else self.shape_ocean
        )
        positions_era5 = _positions((1, *self.shape_surface))
        positions_era5[:, 0] = -2

        self.tokens = [len(positions_surface), len(positions_ocean)]
        self.register_buffer(
            "positions",
            torch.cat([positions_surface, positions_ocean]),
            persistent=False,
        )
        self.register_buffer("positions_era5", positions_era5, persistent=False)
        if variant == "cells":
            self.register_buffer(
                "positions_cells", _positions(self.shape_surface), persistent=False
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

        if self.variant == "cells":
            z_out_s, z_out_o = self._forward_cells(z_inp_s, z_inp_o, z_f, mod)
            return z_out_s.unflatten(0, (batch, members)), z_out_o.unflatten(0, (batch, members))

        # The previous states of a token are stacked along its channels, (B * E, T, N * C)
        h = torch.cat(
            [
                self.in_surface(z_inp_s.flatten(1, 2).flatten(2).transpose(1, 2)),
                self.in_ocean(
                    z_inp_o.flatten(1, 3 if self.ocean_columns else 2).flatten(2).transpose(1, 2)
                ),
            ],
            dim=1,
        )
        f = self.in_era5(z_f.flatten(2).transpose(1, 2))
        if self.pos_embedding is not None:
            h = h + self.pos_embedding(self.positions)
            f = f + self.pos_embedding(self.positions_era5)

        # Each state block reads the ERA5 tokens output by the ERA5 block of the same depth
        if self.variant == "cross":
            for block_era5, block in zip(self.blocks_era5, self.blocks, strict=True):
                f = block_era5(f, mod, pos=self.positions_era5)
                h = block(h, f, mod, pos=self.positions, pos_context=self.positions_era5)

        # The surface and ocean tokens read ERA5 and each other as they were after the previous block
        elif self.variant == "triple":
            h_s, h_o = h.split(self.tokens, dim=1)
            pos_s, pos_o = self.positions.split(self.tokens)
            for block_era5, block_s, block_o in zip(
                self.blocks_era5, self.blocks, self.blocks_ocean, strict=True
            ):
                f = block_era5(f, mod, pos=self.positions_era5)
                h_s, h_o = (
                    block_s(
                        h_s,
                        torch.cat([f, h_o], dim=1),
                        mod,
                        pos=pos_s,
                        pos_context=torch.cat([self.positions_era5, pos_o]),
                    ),
                    block_o(
                        h_o,
                        torch.cat([f, h_s], dim=1),
                        mod,
                        pos=pos_o,
                        pos_context=torch.cat([self.positions_era5, pos_s]),
                    ),
                )
            h = torch.cat([h_s, h_o], dim=1)

        # All the tokens attend to each other, the ERA5 tokens being dropped at the end
        else:
            h = torch.cat([h, f], dim=1)
            positions = torch.cat([self.positions, self.positions_era5])
            levels = self.shape_ocean[0] + 2
            for i, block in enumerate(self.blocks):
                if self.attention == "global":
                    h = block(h, mod, pos=positions)
                    continue

                # Horizontal blocks alternate with column blocks, the windows being shifted every other time
                kind = "column" if i % 2 else "level" if self.attention == "axial" else "window"
                h = _attend(
                    block,
                    h,
                    mod,
                    positions,
                    levels,
                    self.shape_surface,
                    kind,
                    self.window_size,
                    shift=(i // 2) % 2 == 1,
                )
            h = h[:, : sum(self.tokens)]

        a, b = self.out_ada_zero(mod)
        h_s, h_o = ((a + 1) * self.out_norm(h) + b).split(self.tokens, dim=1)
        z_out_s = self.out_surface(h_s).transpose(1, 2).unflatten(2, self.shape_surface)
        if self.ocean_columns:
            z_out_o = self.out_ocean(h_o).transpose(1, 2).unflatten(2, self.shape_surface)
            z_out_o = z_out_o.unflatten(1, (-1, self.shape_ocean[0]))
        else:
            z_out_o = self.out_ocean(h_o).transpose(1, 2).unflatten(2, self.shape_ocean)

        # The network outputs increments of unit variance, rescaled to the daily increments of each channel
        if self.increments_scale:
            z_out_s = self.scale_surface * z_out_s
            z_out_o = self.scale_ocean * z_out_o

        # The increment is added to the last input state
        if self.increments:
            z_out_s = z_inp_s[:, -1] + z_out_s
            z_out_o = z_inp_o[:, -1] + z_out_o

        return z_out_s.unflatten(0, (batch, members)), z_out_o.unflatten(0, (batch, members))

    def _forward_cells(
        self, z_inp_s: Tensor, z_inp_o: Tensor, z_f: Tensor, mod: Tensor
    ) -> tuple[Tensor, Tensor]:
        r"""Forecast with one token per latent cell, all the channels of the cell concatenated.

        Arguments:
            z_inp_s : Previous latent surface states, repeated for the members (B * E, N, C_s, Y', X').
            z_inp_o : Previous latent ocean states, repeated for the members (B * E, N, C_o, Z', Y', X').
            z_f     : Latent ERA5 forcing of the forecasted day (B * E, C_f, Y', X').
            mod     : Modulation vector, noise and date (B * E, D).

        Returns:
            z_out_s : Next latent surface states (B * E, C_s, Y', X').
            z_out_o : Next latent ocean states (B * E, C_o, Z', Y', X').
        """

        # The channels of a cell: surface and ocean of the previous days, forcing, static fields (B * E, C_in, Y', X')
        x = torch.cat(
            [
                z_inp_s.flatten(1, 2),
                z_inp_o.flatten(1, 3),
                z_f,
                self.static.expand(len(z_f), *self.static.shape).to(z_f.dtype),
            ],
            dim=1,
        )
        h = self.in_cells(x.flatten(2).transpose(1, 2))

        for block in self.blocks:
            h = block(h, mod, pos=self.positions_cells)

        a, b = self.out_ada_zero(mod)
        y = (
            self.out_cells((a + 1) * self.out_norm(h) + b)
            .transpose(1, 2)
            .unflatten(2, self.shape_surface)
        )
        z_out_s, z_out_o = y.split(self.lat_channels, dim=1)
        z_out_o = z_out_o.unflatten(1, (-1, self.shape_ocean[0]))

        # The increment is added to the last input state
        if self.increments:
            z_out_s = z_inp_s[:, -1] + z_out_s
            z_out_o = z_inp_o[:, -1] + z_out_o

        return z_out_s, z_out_o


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
