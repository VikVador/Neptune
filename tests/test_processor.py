r"""Tests for neptune.model.processor."""

import pytest
import torch

from azula.nn.attention import MultiheadSelfAttention
from typing import Any

import neptune.model.processor

from neptune.model.processor import GroupedSelfAttention, Processor, ProcessorRollout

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
    "date_projection": 4,
    "hid_channels": 16,
    "hid_blocks": 2,
    "attention_heads": 2,
    "rope": True,
}


def _processor(monkeypatch: pytest.MonkeyPatch, trained: bool = True, **kwargs: Any) -> Processor:
    r"""Build a tiny processor with random static fields, in evaluation mode.

    Arguments:
        monkeypatch : Replaces the static fields of the Black Sea by random ones on the tiny grid.
        trained     : Whether the output projection is random, standing for a trained processor, instead of zero.
        kwargs      : Keyword arguments replacing those of CONFIG.

    Returns:
        processor : Tiny processor in evaluation mode.
    """

    monkeypatch.setattr(neptune.model.processor, "get_weights_cells", lambda: torch.randn(6, Y, X))
    torch.manual_seed(0)
    processor = Processor(**{**CONFIG, **kwargs}).eval()
    if trained:
        torch.nn.init.normal_(processor.out_cells.weight, std=0.1)

    return processor


@pytest.fixture
def processor(monkeypatch: pytest.MonkeyPatch) -> Processor:
    r"""Tiny processor with a random output projection, in evaluation mode."""

    return _processor(monkeypatch)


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


def test_processor_backward(processor: Processor) -> None:
    r"""Determines if every parameter of the processor receives a gradient."""

    processor.zero_grad()
    z_out_s, z_out_o = processor(*_inputs(1), members=2)
    (z_out_s.mean() + z_out_o.mean()).backward()

    assert all(p.grad is not None for p in processor.parameters())


def test_processor_cells(processor: Processor) -> None:
    r"""Determines if a token holds every channel of its latent cell, a cell seeing its whole column."""

    z_inp_s, z_inp_o, z_f, date = _inputs(2)

    with torch.no_grad():
        torch.manual_seed(1)
        z_out_s, _ = processor(z_inp_s, z_inp_o, z_f, date, members=3)

        # Changing the deepest ocean level of one cell changes the forecast of the surface of that cell
        z_inp_o[:, :, :, -1, 0, 0] += 1.0
        torch.manual_seed(1)
        z_new_s, _ = processor(z_inp_s, z_inp_o, z_f, date, members=3)

    assert processor.in_cells.in_features == N * (C_S + C_O * Z) + C_F + 6
    assert len(processor.positions) == Y * X
    assert not torch.allclose(z_new_s[..., 0, 0], z_out_s[..., 0, 0])


def test_processor_rollout_typical(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if a rollout gives K days per member, the recomputed days giving the same gradients."""

    processor = _processor(monkeypatch, dropout=0.1).train()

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


def test_processor_rollout_single_day(processor: Processor) -> None:
    r"""Determines if a rollout of one day is a forecast of the processor with the same noise."""

    z_inp_s, z_inp_o, z_f, date = _inputs(2)

    torch.manual_seed(1)
    z_out_s, z_out_o = ProcessorRollout(processor)(
        z_inp_s, z_inp_o, z_f[:, None], date[:, None], members=3
    )
    torch.manual_seed(1)
    z_ref_s, z_ref_o = processor(z_inp_s, z_inp_o, z_f, date, members=3)

    assert torch.allclose(z_out_s[:, :, 0], z_ref_s) and torch.allclose(z_out_o[:, :, 0], z_ref_o)


def test_processor_increments(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if a new processor forecasting increments starts as persistence, and one forecasting states not."""

    z_inp_s, z_inp_o, z_f, date = _inputs(2)
    with torch.no_grad():
        z_out_s, z_out_o = _processor(monkeypatch, trained=False)(
            z_inp_s, z_inp_o, z_f, date, members=3
        )
        z_states_s, _ = _processor(monkeypatch, trained=False, increments=False)(
            z_inp_s, z_inp_o, z_f, date
        )

    assert torch.equal(z_out_s, z_inp_s[:, -1:].expand_as(z_out_s))
    assert torch.equal(z_out_o, z_inp_o[:, -1:].expand_as(z_out_o))
    assert torch.equal(z_states_s, torch.zeros_like(z_states_s))


def test_processor_date(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if the projected date changes the forecast, unlike the date of a processor without it."""

    z_inp_s, z_inp_o, z_f, date = _inputs(1)
    forecasts = []
    for date_features in (D_D, 0):
        processor = _processor(monkeypatch, date_features=date_features)
        with torch.no_grad():
            for sign in (1, -1):
                torch.manual_seed(1)
                forecasts.append(processor(z_inp_s, z_inp_o, z_f, sign * date)[0])

    assert processor.date_proj.out_features == 4
    assert not torch.allclose(forecasts[0], forecasts[1])
    assert torch.equal(forecasts[2], forecasts[3])


def test_processor_legacy_options(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if the options of the removed variants saved with the checkpoints are accepted, if unchanged."""

    legacy = {
        "variant": "cells",
        "attention": "global",
        "window_size": 8,
        "absolute_positions": False,
    }
    _processor(monkeypatch, increments_scale=False, **legacy)

    with pytest.raises(AssertionError):
        _processor(monkeypatch, variant="joint")
    with pytest.raises(AssertionError):
        _processor(monkeypatch, attention="window")


def test_grouped_self_attention_typical() -> None:
    r"""Determines if the grouped self-attention gives the outputs of azula's, the positions shared by the samples."""

    torch.manual_seed(0)
    reference = MultiheadSelfAttention(16, pos_channels=2, attention_heads=2, rope=True)
    grouped = GroupedSelfAttention(16, pos_channels=2, attention_heads=2, rope=True)
    grouped.load_state_dict(reference.state_dict())

    x, pos = torch.randn(3, 5, 16), 10 * torch.randn(5, 2)
    with torch.no_grad():
        assert torch.allclose(grouped(x, pos), reference(x, pos), atol=1e-5)
