r"""Tests for neptune.loss."""

import torch

from neptune.loss import DynamicLoss, loss_crps, loss_crps_rollout


def test_loss_crps_typical() -> None:
    r"""Determines if the loss is the fair CRPS of two members, averaged over sea points only."""

    x_s, x_o = torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 1, 2, 2)
    x_pred_s = torch.zeros(1, 2, 1, 2, 2)
    x_pred_s[:, 0] = 1.0  # Members 1 and 0 → CRPS = (1 + 0) / 2 - 1 / 2 = 0
    x_pred_s[:, :, :, 0, 0] = 4.0  # Both members 4 → CRPS = 4, but this point is land
    x_pred_o = torch.full((1, 2, 1, 1, 2, 2), 2.0)  # Both members 2 → CRPS = 2 everywhere

    mask_surface = torch.ones(1, 2, 2)
    mask_surface[:, 0, 0] = 0
    mask_ocean = torch.ones(1, 1, 2, 2)

    loss_s, loss_o = loss_crps(x_pred_s, x_pred_o, x_s, x_o, mask_surface, mask_ocean)
    assert torch.isclose(loss_s, torch.tensor(0.0))
    assert torch.isclose(loss_o, torch.tensor(2.0))

    _, loss_o = loss_crps(
        x_pred_s,
        x_pred_o,
        x_s,
        x_o,
        mask_surface,
        mask_ocean,
        weights_surface=torch.ones(1),
        weights_ocean=torch.full((1, 1), 0.5),
    )
    assert torch.isclose(loss_o, torch.tensor(1.0))


def test_loss_crps_gradient() -> None:
    r"""Determines if gradients are finite and zero on land, despite the NaN-masked land points."""

    x_pred_s = torch.randn(2, 2, 3, 4, 4, requires_grad=True)
    x_pred_o = torch.randn(2, 2, 3, 2, 4, 4, requires_grad=True)
    mask_surface = (torch.rand(1, 4, 4) > 0.3).float()
    mask_ocean = (torch.rand(1, 2, 4, 4) > 0.3).float()

    loss_s, loss_o = loss_crps(
        x_pred_s,
        x_pred_o,
        torch.randn(2, 3, 4, 4),
        torch.randn(2, 3, 2, 4, 4),
        mask_surface,
        mask_ocean,
    )
    (loss_s + loss_o).backward()

    assert torch.isfinite(x_pred_s.grad).all()
    assert torch.isfinite(x_pred_o.grad).all()
    assert (x_pred_s.grad[:, :, :, mask_surface[0] == 0] == 0).all()


def test_loss_crps_rollout_typical() -> None:
    r"""Determines if the rollout loss is the CRPS of each day, averaged with normalized weights."""

    x_pred_s, x_pred_o = torch.randn(2, 2, 3, 3, 4, 4), torch.randn(2, 2, 3, 3, 2, 4, 4)
    x_s, x_o = torch.randn(2, 3, 3, 4, 4), torch.randn(2, 3, 3, 2, 4, 4)
    masks = torch.ones(1, 4, 4), torch.ones(1, 2, 4, 4)
    days = [
        loss_crps(x_pred_s[:, :, k], x_pred_o[:, :, k], x_s[:, k], x_o[:, k], *masks)
        for k in range(3)
    ]

    first = loss_crps_rollout(x_pred_s, x_pred_o, x_s, x_o, *masks, torch.tensor([2.0, 0.0, 0.0]))
    mean = loss_crps_rollout(x_pred_s, x_pred_o, x_s, x_o, *masks, torch.ones(3))

    assert torch.allclose(torch.stack(first), torch.stack(days[0]))
    assert torch.allclose(torch.stack(mean), torch.tensor(days).mean(dim=0))


def test_dynamic_loss_typical() -> None:
    r"""Determines if the weights move towards the inverse errors, so that a small error ends up weighing more."""

    mask = torch.ones(1, 2, 2, 2)
    loss = DynamicLoss(mask, (1, 2), window=1, cap=100.0)
    x, x_pred = torch.zeros(1, 1, 2, 2, 2), torch.zeros(1, 1, 2, 2, 2, requires_grad=True)
    with torch.no_grad():
        x_pred[:, :, 0] = 1.0  # Error 1 on the first level
        x_pred[:, :, 1] = 0.5  # Error 0.25 on the second level

    assert torch.isclose(loss(x, x_pred, mask), torch.tensor(0.625))  # Equal weights at first
    assert torch.allclose(
        loss.weights, torch.tensor([[1.0, 4.0]])
    )  # Window 1, the inverse errors at once
    assert torch.isclose(loss(x, x_pred, mask), torch.tensor(0.4))  # (0.4 * 1 + 1.6 * 0.25) / 2


def test_dynamic_loss_edge() -> None:
    r"""Determines if a level without sea is left out, the ratio of the weights capped, and the validation frozen."""

    mask = torch.ones(1, 3, 2, 2)
    mask[:, 2] = 0
    loss = DynamicLoss(mask, (1, 3), window=1, cap=2.0)
    x, x_pred = torch.zeros(1, 1, 3, 2, 2), torch.ones(1, 1, 3, 2, 2)
    x_pred[:, :, 1] = 0.1  # Error 0.01, an inverse 100 times larger than the first level

    with torch.no_grad():
        loss(x, x_pred, mask)
    assert torch.equal(loss.weights, torch.ones(1, 3))

    assert torch.isfinite(loss(x, x_pred.requires_grad_(), mask))
    assert torch.isclose(loss.weights[0, 1] / loss.weights[0, 0], torch.tensor(2.0))


def test_dynamic_loss_surface_factors() -> None:
    r"""Determines if surface fields count as a single level and the fixed factors multiply the weights."""

    mask = torch.ones(1, 2, 2)
    loss = DynamicLoss(mask, (2, 1), window=1, cap=100.0, factors=torch.tensor([2.0, 1.0]))
    x, x_pred = torch.zeros(1, 2, 2, 2), torch.ones(1, 2, 2, 2)  # Error 1 for both variables

    with torch.no_grad():
        assert torch.isclose(loss(x, x_pred, mask), torch.tensor(1.5))  # (2 * 1 + 1 * 1) / 2
    assert loss.weights.shape == (2, 1)
