r"""Tests for neptune.model.processor."""

import pytest
import torch

from azula.nn.attention import MultiheadSelfAttention
from collections.abc import Callable

from neptune.model.fgn import _positions
from neptune.model.processor import (
    GroupedDiTBlock,
    GroupedSelfAttention,
    MultiheadCrossAttention,
    Processor,
    ProcessorRollout,
    _attend,
)

N, C_S, C_O, C_F, D_D = 2, 4, 8, 3, 2
Z, Y, X = 2, 3, 4

CONFIG = {
    "input_states": N,
    "lat_channels_surface": C_S,
    "lat_channels_ocean": C_O,
    "lat_channels_era5": C_F,
    "shape_ocean": (Z, Y, X),
    "mod_features": 4,
    "date_features": D_D,
    "hid_channels": 16,
    "hid_blocks": 2,
    "attention_heads": 2,
    "rope": True,
}


def _inputs(batch: int) -> tuple[torch.Tensor, ...]:
    r"""Draw random latent states, ERA5 forcing and date for a tiny grid.

    Arguments:
        batch : Number of samples B.

    Returns:
        inputs : Previous surface and ocean latents, ERA5 latent and encoded date.
    """

    return (
        torch.randn(batch, N, C_S, Y, X),
        torch.randn(batch, N, C_O, Z, Y, X),
        torch.randn(batch, C_F, Y, X),
        torch.randn(batch, D_D),
    )


@pytest.fixture(scope="module", params=["joint", "cross", "triple"])
def processor(request: pytest.FixtureRequest) -> Processor:
    r"""Tiny processor of each variant, in evaluation mode."""

    torch.manual_seed(0)
    processor = Processor(variant=request.param, **CONFIG).eval()

    # The outputs start at zero, random ones stand for a trained processor
    for layer in (processor.out_surface, processor.out_ocean):
        torch.nn.init.normal_(layer.weight, std=0.1)

    return processor


def test_cross_attention_typical() -> None:
    r"""Determines if the cross-attention keeps the shape of the tokens for a longer context."""

    mca = MultiheadCrossAttention(16, attention_heads=4)
    y = mca(torch.randn(2, 5, 16), torch.randn(2, 7, 16))

    assert y.shape == (2, 5, 16)


def test_processor_tokens(processor: Processor) -> None:
    r"""Determines if the surface and ERA5 tokens lie above the ocean levels."""

    assert processor.tokens == [Y * X, Z * Y * X]
    assert (processor.positions[: Y * X, 0] == -1).all()
    assert (processor.positions[Y * X :, 0] >= 0).all()
    assert (processor.positions_era5[:, 0] == -2).all()


def test_processor_forward(processor: Processor) -> None:
    r"""Determines if the forecast has one latent state per member, differing between members."""

    with torch.no_grad():
        z_out_s, z_out_o = processor(*_inputs(2), members=3)

    assert z_out_s.shape == (2, 3, C_S, Y, X)
    assert z_out_o.shape == (2, 3, C_O, Z, Y, X)
    assert not torch.allclose(z_out_o[:, 0], z_out_o[:, 1])
    assert not torch.allclose(z_out_s[:, 0], z_out_s[:, 1])


def test_processor_single_member(processor: Processor) -> None:
    r"""Determines if a single member with the same noise is reproducible."""

    inputs = _inputs(1)
    with torch.no_grad():
        torch.manual_seed(1)
        z_out_s, z_out_o = processor(*inputs)
        torch.manual_seed(1)
        z_out_s_bis, z_out_o_bis = processor(*inputs)

    assert z_out_s.shape == (1, 1, C_S, Y, X)
    assert z_out_o.shape == (1, 1, C_O, Z, Y, X)
    assert torch.equal(z_out_s, z_out_s_bis)
    assert torch.equal(z_out_o, z_out_o_bis)


def test_processor_era5(processor: Processor) -> None:
    r"""Determines if the forecast changes with the ERA5 forcing, the noise being the same."""

    z_inp_s, z_inp_o, z_f, date = _inputs(1)
    with torch.no_grad():
        torch.manual_seed(1)
        _, z_out_o = processor(z_inp_s, z_inp_o, z_f, date)
        torch.manual_seed(1)
        _, z_out_o_bis = processor(z_inp_s, z_inp_o, z_f + 1, date)

    assert not torch.allclose(z_out_o, z_out_o_bis)


def test_processor_increments(processor: Processor) -> None:
    r"""Determines if the forecast is the last input state when the output projections are zero."""

    processor_zero = Processor(variant=processor.variant, **CONFIG)
    for layer in (processor_zero.out_surface, processor_zero.out_ocean):
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)

    z_inp_s, z_inp_o, z_f, date = _inputs(1)
    with torch.no_grad():
        z_out_s, z_out_o = processor_zero(z_inp_s, z_inp_o, z_f, date, members=2)

    assert torch.equal(z_out_s[:, 1], z_inp_s[:, -1])
    assert torch.equal(z_out_o[:, 1], z_inp_o[:, -1])


def test_processor_backward(processor: Processor) -> None:
    r"""Determines if every parameter of the processor receives a gradient."""

    processor.zero_grad()
    z_out_s, z_out_o = processor(*_inputs(1), members=2)
    (z_out_s.mean() + z_out_o.mean()).backward()

    assert all(p.grad is not None for p in processor.parameters())


def test_processor_without_date() -> None:
    r"""Determines if a processor without the date gives the same forecast whatever the date."""

    torch.manual_seed(0)
    processor = Processor(variant="joint", **{**CONFIG, "date_features": 0}).eval()
    z_inp_s, z_inp_o, z_f, date = _inputs(1)

    with torch.no_grad():
        torch.manual_seed(1)
        z_s_a, z_o_a = processor(z_inp_s, z_inp_o, z_f, date)
        torch.manual_seed(1)
        z_s_b, z_o_b = processor(z_inp_s, z_inp_o, z_f, -date)

    assert torch.equal(z_s_a, z_s_b) and torch.equal(z_o_a, z_o_b)


def test_processor_persistence_at_initialization() -> None:
    r"""Determines if a new processor forecasting increments starts as persistence."""

    processor = Processor(variant="cross", **CONFIG).eval()
    z_inp_s, z_inp_o, z_f, date = _inputs(2)

    with torch.no_grad():
        z_out_s, z_out_o = processor(z_inp_s, z_inp_o, z_f, date, members=3)

    assert torch.equal(z_out_s, z_inp_s[:, -1:].expand_as(z_out_s))
    assert torch.equal(z_out_o, z_inp_o[:, -1:].expand_as(z_out_o))


@pytest.mark.parametrize("variant", ["joint", "cross", "triple"])
def test_processor_ocean_columns(variant: str) -> None:
    r"""Determines if one token per ocean column gives fewer tokens and forecasts of the right shapes."""

    torch.manual_seed(0)
    processor = Processor(variant=variant, ocean_columns=True, **CONFIG).eval()
    z_inp_s, z_inp_o, z_f, date = _inputs(2)

    with torch.no_grad():
        z_out_s, z_out_o = processor(z_inp_s, z_inp_o, z_f, date, members=3)

    assert processor.tokens == [Y * X, Y * X]
    assert z_out_s.shape == (2, 3, C_S, Y, X) and z_out_o.shape == (2, 3, C_O, Z, Y, X)
    assert torch.equal(z_out_o, z_inp_o[:, -1:].expand_as(z_out_o))


def test_processor_increments_scale() -> None:
    r"""Determines if the increments are scaled channel by channel, and the scales saved with the weights."""

    torch.manual_seed(0)
    processor = Processor(variant="joint", **{**CONFIG, "increments_scale": True}).eval()
    for p in (*processor.out_surface.parameters(), *processor.out_ocean.parameters()):
        torch.nn.init.normal_(p)

    z_inp_s, z_inp_o, z_f, date = _inputs(1)
    with torch.no_grad():
        torch.manual_seed(1)
        z_s, z_o = processor(z_inp_s, z_inp_o, z_f, date)
        processor.scale_surface.fill_(2.0)
        processor.scale_ocean.fill_(3.0)
        torch.manual_seed(1)
        z_s_scaled, z_o_scaled = processor(z_inp_s, z_inp_o, z_f, date)

    assert torch.allclose(z_s_scaled - z_inp_s[:, -1:], 2 * (z_s - z_inp_s[:, -1:]), atol=1e-5)
    assert torch.allclose(z_o_scaled - z_inp_o[:, -1:], 3 * (z_o - z_inp_o[:, -1:]), atol=1e-5)
    assert {"scale_surface", "scale_ocean"} <= set(processor.state_dict())


def test_processor_increments_scale_without_increments() -> None:
    r"""Determines if scaling the increments of a processor forecasting the states is refused."""

    with pytest.raises(AssertionError):
        Processor(variant="joint", **{**CONFIG, "increments": False, "increments_scale": True})


@pytest.mark.parametrize(
    "kind, shift, linked",
    [
        ("level", False, lambda lv, y, x: lv == 1),
        ("column", False, lambda lv, y, x: (y == 1) & (x == 2)),
        ("window", False, lambda lv, y, x: (lv == 1) & (y < 2) & (x >= 2)),
        ("window", True, lambda lv, y, x: (lv == 1) & (y >= 1) & (y < 3) & (x >= 1) & (x < 3)),
    ],
)
def test_attend_locality(kind: str, shift: bool, linked: Callable) -> None:
    r"""Determines if a token only changes the tokens of its level, of its column or of its window."""

    torch.manual_seed(0)
    levels, grid = 3, (4, 4)
    block = GroupedDiTBlock(
        16, mod_features=4, pos_channels=3, attention_heads=2, rope=True
    ).eval()
    positions = _positions((levels, *grid)).float()
    h, mod = torch.randn(1, levels * 16, 16), torch.randn(1, 4)

    # Perturbing the token of level 1 at (y, x) = (1, 2)
    h_bis = h.clone()
    h_bis[0, 16 + 4 * 1 + 2] += 1.0
    with torch.no_grad():
        y = _attend(block, h, mod, positions, levels, grid, kind, window=2, shift=shift)
        y_bis = _attend(block, h_bis, mod, positions, levels, grid, kind, window=2, shift=shift)

    changed = (y - y_bis).abs().amax(dim=-1)[0].view(levels, *grid) > 1e-6
    lv, yy, xx = torch.meshgrid(*(torch.arange(n) for n in (levels, *grid)), indexing="ij")
    assert torch.equal(changed, linked(lv, yy, xx))


@pytest.mark.parametrize("attention", ["axial", "window"])
def test_processor_factorized_attention(attention: str) -> None:
    r"""Determines if a joint processor with a factorized attention gives forecasts of the right shapes and gradients."""

    torch.manual_seed(0)
    config = {**CONFIG, "shape_ocean": (Z, 4, 4), "attention": attention, "window_size": 2}
    processor = Processor(variant="joint", **config)
    inputs = (
        torch.randn(2, N, C_S, 4, 4),
        torch.randn(2, N, C_O, Z, 4, 4),
        torch.randn(2, C_F, 4, 4),
        torch.randn(2, D_D),
    )

    z_out_s, z_out_o = processor(*inputs, members=3)
    (z_out_s.mean() + z_out_o.mean()).backward()

    assert z_out_s.shape == (2, 3, C_S, 4, 4) and z_out_o.shape == (2, 3, C_O, Z, 4, 4)
    assert all(p.grad is not None for p in processor.parameters())


def test_processor_factorized_attention_refused() -> None:
    r"""Determines if a factorized attention is refused with ocean columns or a grid not divisible by the windows."""

    with pytest.raises(AssertionError):
        Processor(variant="joint", **{**CONFIG, "attention": "axial", "ocean_columns": True})
    with pytest.raises(AssertionError):
        Processor(variant="joint", **{**CONFIG, "attention": "window", "window_size": 2})


def test_attend_rectangular_window() -> None:
    r"""Determines if a token only changes the tokens of its rectangular window."""

    torch.manual_seed(0)
    levels, grid = 2, (4, 6)
    block = GroupedDiTBlock(
        16, mod_features=4, pos_channels=3, attention_heads=2, rope=True
    ).eval()
    positions = _positions((levels, *grid)).float()
    h, mod = torch.randn(1, levels * 24, 16), torch.randn(1, 4)

    # Perturbing the token of level 0 at (y, x) = (1, 4), in the window y < 2 and x >= 3
    h_bis = h.clone()
    h_bis[0, 6 * 1 + 4] += 1.0
    with torch.no_grad():
        y = _attend(block, h, mod, positions, levels, grid, "window", window=(2, 3))
        y_bis = _attend(block, h_bis, mod, positions, levels, grid, "window", window=(2, 3))

    changed = (y - y_bis).abs().amax(dim=-1)[0].view(levels, *grid) > 1e-6
    lv, yy, xx = torch.meshgrid(*(torch.arange(n) for n in (levels, *grid)), indexing="ij")
    assert torch.equal(changed, (lv == 0) & (yy < 2) & (xx >= 3))


def test_processor_without_absolute_positions() -> None:
    r"""Determines if a processor without absolute positions has no embedding and still gives forecasts and gradients."""

    torch.manual_seed(0)
    processor = Processor(variant="joint", **{**CONFIG, "absolute_positions": False})
    z_out_s, z_out_o = processor(*_inputs(2), members=2)
    (z_out_s.mean() + z_out_o.mean()).backward()

    assert processor.pos_embedding is None
    assert z_out_s.shape == (2, 2, C_S, Y, X) and z_out_o.shape == (2, 2, C_O, Z, Y, X)
    assert all(p.grad is not None for p in processor.parameters())


@pytest.mark.parametrize("groups", [(), (3,)])
def test_grouped_self_attention_typical(groups: tuple[int, ...]) -> None:
    r"""Determines if the grouped self-attention gives the outputs of azula's with the positions of every sample."""

    torch.manual_seed(0)
    reference = MultiheadSelfAttention(16, pos_channels=3, attention_heads=2, rope=True)
    grouped = GroupedSelfAttention(16, pos_channels=3, attention_heads=2, rope=True)
    grouped.load_state_dict(reference.state_dict())

    # Two samples, each made of the groups of tokens, the groups sharing their positions across the samples
    batch, tokens = 2, 5
    x = torch.randn(batch * (groups[0] if groups else 1), tokens, 16)
    pos = 10 * torch.randn(*groups, tokens, 3)
    pos_samples = pos.repeat(batch, 1, 1) if groups else pos

    with torch.no_grad():
        assert torch.allclose(grouped(x, pos), reference(x, pos_samples), atol=1e-5)


def test_processor_rollout_typical() -> None:
    r"""Determines if a rollout gives K days per member, the recomputed days giving the same gradients."""

    torch.manual_seed(0)
    processor = Processor(variant="joint", **{**CONFIG, "dropout": 0.1})
    for layer in (processor.out_surface, processor.out_ocean):
        torch.nn.init.normal_(layer.weight, std=0.1)

    days, members = 3, 2
    z_inp_s, z_inp_o, _, _ = _inputs(2)
    z_f, date = torch.randn(2, days, C_F, Y, X), torch.randn(2, days, D_D)

    gradients = []
    for checkpointing in (False, True):
        processor.zero_grad()
        torch.manual_seed(1)
        z_out_s, z_out_o = ProcessorRollout(processor, checkpointing)(
            z_inp_s, z_inp_o, z_f, date, members=members
        )
        (z_out_s.square().mean() + z_out_o.square().mean()).backward()
        gradients.append(torch.cat([p.grad.flatten() for p in processor.parameters()]))

    assert z_out_s.shape == (2, members, days, C_S, Y, X)
    assert z_out_o.shape == (2, members, days, C_O, Z, Y, X)
    assert torch.allclose(gradients[0], gradients[1], atol=1e-6)


def test_processor_rollout_single_day() -> None:
    r"""Determines if a rollout of one day is a forecast of the processor with the same noise."""

    torch.manual_seed(0)
    processor = Processor(variant="joint", **CONFIG).eval()
    z_inp_s, z_inp_o, z_f, date = _inputs(2)

    torch.manual_seed(1)
    z_out_s, z_out_o = ProcessorRollout(processor)(
        z_inp_s, z_inp_o, z_f[:, None], date[:, None], members=3
    )
    torch.manual_seed(1)
    z_ref_s, z_ref_o = processor(z_inp_s, z_inp_o, z_f, date, members=3)

    assert torch.allclose(z_out_s[:, :, 0], z_ref_s) and torch.allclose(z_out_o[:, :, 0], z_ref_o)


def _cells(monkeypatch: pytest.MonkeyPatch) -> Processor:
    r"""Tiny processor with one token per latent cell, random static fields and random outputs, in evaluation mode."""

    import neptune.model.processor as module

    monkeypatch.setattr(module, "get_weights_cells", lambda: torch.randn(6, Y, X))
    torch.manual_seed(0)
    processor = Processor(
        variant="cells", absolute_positions=False, date_projection=4, **CONFIG
    ).eval()
    torch.nn.init.normal_(processor.out_cells.weight, std=0.1)

    return processor


def test_processor_cells_typical(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if one token per latent cell gives forecasts of the right shapes, a cell seeing its whole column."""

    processor = _cells(monkeypatch)
    z_inp_s, z_inp_o, z_f, date = _inputs(2)

    with torch.no_grad():
        torch.manual_seed(1)
        z_out_s, z_out_o = processor(z_inp_s, z_inp_o, z_f, date, members=3)

        # Changing the deepest ocean level of one cell changes the forecast of the surface of that cell
        z_inp_o[:, :, :, -1, 0, 0] += 1.0
        torch.manual_seed(1)
        z_new_s, _ = processor(z_inp_s, z_inp_o, z_f, date, members=3)

    assert processor.in_cells.in_features == N * (C_S + C_O * Z) + C_F + 6
    assert z_out_s.shape == (2, 3, C_S, Y, X) and z_out_o.shape == (2, 3, C_O, Z, Y, X)
    assert not torch.allclose(z_new_s[..., 0, 0], z_out_s[..., 0, 0])


def test_processor_cells_date(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if the projected date changes the forecast, and if the cells refuse a factorized attention."""

    processor = _cells(monkeypatch)
    z_inp_s, z_inp_o, z_f, date = _inputs(1)

    with torch.no_grad():
        torch.manual_seed(1)
        z_s_a, _ = processor(z_inp_s, z_inp_o, z_f, date)
        torch.manual_seed(1)
        z_s_b, _ = processor(z_inp_s, z_inp_o, z_f, -date)

    assert processor.date_proj.out_features == 4 and not torch.allclose(z_s_a, z_s_b)
    with pytest.raises(AssertionError):
        Processor(variant="cells", attention="window", absolute_positions=False, **CONFIG)
