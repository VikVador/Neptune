r"""Tests for neptune.model.flow."""

import pytest
import torch

from typing import Any

import neptune.model.processor

from neptune.model.flow import FlowProcessor
from tests.test_processor import C_O, C_S, CONFIG, X, Y, Z, _inputs


def _flow(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> FlowProcessor:
    r"""Build a tiny flow processor with random static fields and a random output projection.

    Arguments:
        monkeypatch : Replaces the static fields of the Black Sea by random ones on the tiny grid.
        kwargs      : Keyword arguments of the flow processor (meanflow, improved, steps, solver).

    Returns:
        processor : Tiny flow processor in evaluation mode.
    """

    monkeypatch.setattr(neptune.model.processor, "get_weights_cells", lambda: torch.randn(6, Y, X))
    torch.manual_seed(0)
    processor = FlowProcessor(**CONFIG, increments=False, **kwargs).eval()
    torch.nn.init.normal_(processor.out_cells.weight, std=0.1)

    return processor


def _targets(batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Draw random next surface and ocean latent states for a tiny grid.

    Arguments:
        batch : Number of samples B.

    Returns:
        targets : Next surface and ocean latents.
    """

    return torch.randn(batch, C_S, Y, X), torch.randn(batch, C_O, Z, Y, X)


@pytest.mark.parametrize(
    "meanflow, solver", [(False, "euler"), (False, "midpoint"), (True, "euler")]
)
def test_flow_sample(monkeypatch: pytest.MonkeyPatch, meanflow: bool, solver: str) -> None:
    r"""Determines if the sampling gives one finite state per member, differing between members."""

    processor = _flow(monkeypatch, meanflow=meanflow, steps=3, solver=solver)

    with torch.no_grad():
        z_s, z_o = processor(*_inputs(2), members=3)

    assert z_s.shape == (2, 3, C_S, Y, X) and z_o.shape == (2, 3, C_O, Z, Y, X)
    assert z_s.isfinite().all() and z_o.isfinite().all()
    assert not torch.allclose(z_s[:, 0], z_s[:, 1])


@pytest.mark.parametrize("meanflow, improved", [(False, False), (True, False), (True, True)])
def test_flow_losses(monkeypatch: pytest.MonkeyPatch, meanflow: bool, improved: bool) -> None:
    r"""Determines if the losses are positive scalars whose gradients reach every parameter, next to their errors."""

    processor = _flow(monkeypatch, meanflow=meanflow, improved=improved).train()

    z_out_s, z_out_o = _targets(2)
    loss_s, loss_o, mse_s, mse_o = processor(*_inputs(2), z_out_s=z_out_s, z_out_o=z_out_o)
    (loss_s + loss_o).backward()

    assert loss_s.ndim == 0 and loss_s > 0 and loss_o > 0
    assert all(p.grad is not None for p in processor.parameters())
    assert not mse_s.requires_grad and mse_s > 0 and mse_o > 0
    if not meanflow:
        assert torch.equal(loss_s.detach(), mse_s) and torch.equal(loss_o.detach(), mse_o)


def test_flow_meanflow_target(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if the MeanFlow target is v + h du/dt for an average velocity known in closed form."""

    processor = _flow(monkeypatch, meanflow=True)

    # A stand-in average velocity u = a x + b t + c h, whose derivative along the path is a v + b - c
    a, b, c = 0.5, 2.0, 3.0
    processor.velocity = lambda x, t, h, fields, date: (
        a * x + b * t[:, None, None, None] + c * h[:, None, None, None]
    )

    torch.manual_seed(1)
    x_1 = torch.randn(64, C_S + C_O * Z, Y, X)
    _, target = processor._losses(x_1, [], torch.zeros(64, 0))

    # Same draws again, to rebuild the path and the step of each sample
    torch.manual_seed(1)
    x_1 = torch.randn(64, C_S + C_O * Z, Y, X)
    x_0 = torch.randn_like(x_1)
    t, end = torch.sigmoid(0.4 + torch.randn(2, 64)).sort(dim=0).values
    end = torch.where(torch.rand(64) < 0.75, t, end)
    h = (end - t)[:, None, None, None]
    v = x_1 - x_0

    assert (h > 0).any() and (h == 0).any()
    assert torch.allclose(target, v + h * (a * v + b - c), atol=1e-5)


def test_flow_improved_meanflow_target(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if the improved MeanFlow target differentiates along the velocity predicted at a zero step."""

    processor = _flow(monkeypatch, meanflow=True, improved=True)

    # The same stand-in average velocity, whose predicted velocity at a zero step is a x + b t
    a, b, c = 0.5, 2.0, 3.0
    processor.velocity = lambda x, t, h, fields, date: (
        a * x + b * t[:, None, None, None] + c * h[:, None, None, None]
    )

    torch.manual_seed(1)
    x_1 = torch.randn(64, C_S + C_O * Z, Y, X)
    _, target = processor._losses(x_1, [], torch.zeros(64, 0))

    torch.manual_seed(1)
    x_1 = torch.randn(64, C_S + C_O * Z, Y, X)
    x_0 = torch.randn_like(x_1)
    t, end = torch.sigmoid(0.4 + torch.randn(2, 64)).sort(dim=0).values
    end = torch.where(torch.rand(64) < 0.75, t, end)
    h, t = (end - t)[:, None, None, None], t[:, None, None, None]
    x_t = (1 - t) * x_0 + t * x_1
    v, v_pred = x_1 - x_0, a * x_t + b * t

    assert torch.allclose(target, v + h * (a * v_pred + b - c), atol=1e-5)


def test_flow_improved_requires_meanflow(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if the improved variant is refused without MeanFlow."""

    with pytest.raises(AssertionError):
        _flow(monkeypatch, meanflow=False, improved=True)
