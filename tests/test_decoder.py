r"""Tests of the decoders and of their loss."""

import pytest
import torch

from neptune.loss import (
    loss_crps_columns,
    loss_crps_levels,
    loss_gradient_columns,
    loss_mse_columns,
    loss_mse_levels,
    loss_mse_uniform,
)
from neptune.model.decoders import Decoder


@pytest.mark.parametrize(
    "group, shape", [("surface", (2, 4, 6)), ("ocean", (2, 4, 4, 6)), ("era5", (2, 4, 6))]
)
def test_decoder_shapes(
    group: str, shape: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""Determines if a decoder maps a latent grid to a state of the grid of its group, in float32."""

    import neptune.model.decoders as decoders

    channels = {"surface": 3, "ocean": 5, "era5": 6}[group]
    monkeypatch.setitem(
        decoders.GROUPS, group, (["v"] * channels, shape[1:] if group == "ocean" else shape[1:])
    )

    spatial = len(shape) - 1
    decoder = Decoder(
        group, lat_channels=shape[0], hid_channels=[4, 8], hid_blocks=[1, 1], stride=2
    )
    z = torch.randn(2, shape[0], *[n // 2 for n in shape[1:]])

    x = decoder(z)

    assert x.shape == (2, channels, *shape[1:]) and x.dtype == torch.float32
    assert decoder.shape == [n // 2 for n in shape[1:]] and len(decoder.shape) == spatial


def test_loss_mse_levels_typical() -> None:
    r"""Determines if each level weighs the same, whatever its number of sea points."""

    x = torch.zeros(1, 1, 2, 2, 2)
    x_pred = torch.ones(1, 1, 2, 2, 2)
    x_pred[:, :, 1] = 3.0
    mask = torch.ones(1, 2, 2, 2)
    mask[:, 1, 1:] = 0.0

    # Level 0: error 1 on 4 points, level 1: error 9 on 2 points, the mean of the two levels being 5
    assert torch.isclose(loss_mse_levels(x, x_pred, mask), torch.tensor(5.0))


def test_loss_mse_levels_land_level() -> None:
    r"""Determines if a level without any sea point is left out of the mean."""

    x = torch.zeros(1, 1, 2, 2, 2)
    x_pred = torch.full((1, 1, 2, 2, 2), 2.0)
    mask = torch.ones(1, 2, 2, 2)
    mask[:, 1] = 0.0

    assert torch.isclose(loss_mse_levels(x, x_pred, mask), torch.tensor(4.0))


def test_loss_mse_columns_typical() -> None:
    r"""Determines if a shallow water column weighs as much as a deep one."""

    x = torch.zeros(1, 1, 2, 1, 2)
    x_pred = torch.zeros(1, 1, 2, 1, 2)
    mask = torch.ones(1, 2, 1, 2)
    mask[:, 1, :, 0] = 0.0

    # Shallow column (1 level) with an error of 4, deep column (2 levels) without error: (4 + 0) / 2
    x_pred[:, :, 0, :, 0] = 2.0
    assert torch.isclose(loss_mse_columns(x, x_pred, mask), torch.tensor(2.0))

    # Deep column with an error of 4 on one of its two levels only: (0 + 4 / 2) / 2
    x_pred[:, :, 0, :, 0] = 0.0
    x_pred[:, :, 1, :, 1] = 2.0
    assert torch.isclose(loss_mse_columns(x, x_pred, mask), torch.tensor(1.0))


def test_loss_mse_columns_land() -> None:
    r"""Determines if the land is left out and a uniform error gives that error."""

    x = torch.zeros(2, 3, 2, 2, 2)
    x_pred = torch.full((2, 3, 2, 2, 2), 3.0)
    x_pred[..., 1, 1] = 100.0
    mask = torch.ones(1, 2, 2, 2)
    mask[..., 1, 1] = 0.0

    assert torch.isclose(loss_mse_columns(x, x_pred, mask), torch.tensor(9.0))


def test_loss_crps_columns_typical() -> None:
    r"""Determines if the CRPS of two identical members is the absolute error, weighted by column."""

    x = torch.zeros(1, 1, 2, 1, 2)
    x_pred = torch.zeros(1, 2, 1, 2, 1, 2)
    mask = torch.ones(1, 2, 1, 2)
    mask[:, 1, :, 0] = 0.0

    # Shallow column with an error of 2, deep column without error: (2 + 0) / 2
    x_pred[:, :, :, 0, :, 0] = 2.0
    assert torch.isclose(loss_crps_columns(x, x_pred, mask), torch.tensor(1.0))


def test_loss_crps_levels_spread() -> None:
    r"""Determines if the spread of the members lowers the CRPS of an ensemble centred on the truth."""

    x = torch.zeros(1, 1, 2, 2)
    x_pred = torch.stack([torch.ones(1, 1, 2, 2), -torch.ones(1, 1, 2, 2)], dim=1)
    mask = torch.ones(1, 2, 2)

    # Mean absolute error 1, minus half the mean absolute difference between the members (2 / 2)
    assert torch.isclose(loss_crps_levels(x, x_pred, mask), torch.tensor(0.0))


def test_loss_mse_uniform_typical() -> None:
    r"""Determines if every sea point weighs the same, whatever the number of sea points of its level."""

    x = torch.zeros(1, 1, 2, 2, 2)
    x_pred = torch.ones(1, 1, 2, 2, 2)
    x_pred[:, :, 1] = 3.0
    mask = torch.ones(1, 2, 2, 2)
    mask[:, 1, 1:] = 0.0

    # 4 sea points with an error of 1 and 2 with an error of 9: (4 + 18) / 6
    assert torch.isclose(loss_mse_uniform(x, x_pred, mask), torch.tensor(22.0 / 6.0))


def test_loss_mse_columns_variable_weights() -> None:
    r"""Determines if weighting a variable twice gives the weighted mean of the errors of the variables."""

    x = torch.zeros(1, 2, 2, 1, 2)
    x_pred = torch.zeros(1, 2, 2, 1, 2)
    x_pred[:, 0] = 1.0
    x_pred[:, 1] = 2.0
    mask = torch.ones(1, 2, 1, 2)

    # Errors 1 and 4, weights 2 and 1: (2 * 1 + 4) / 3
    loss = loss_mse_columns(x, x_pred, mask, torch.tensor([2.0, 1.0]))
    assert torch.isclose(loss, torch.tensor(2.0))


def test_loss_gradient_columns_typical() -> None:
    r"""Determines if a uniform error has no gradient error, and an error on one point is seen by its neighbours."""

    x = torch.zeros(1, 1, 1, 2, 3)
    mask = torch.ones(1, 1, 2, 3)
    assert torch.isclose(loss_gradient_columns(x, x + 5.0, mask), torch.tensor(0.0))

    # An error of 1 on a corner point differs from its two neighbours: 2 pairs over 6 columns
    x_pred = x.clone()
    x_pred[..., 0, 0] = 1.0
    assert torch.isclose(loss_gradient_columns(x, x_pred, mask), torch.tensor(2.0 / 6.0))


def test_loss_gradient_columns_land() -> None:
    r"""Determines if a pair with a land point is left out, whatever the value on land."""

    x = torch.zeros(1, 1, 1, 1, 3)
    x_pred = torch.zeros(1, 1, 1, 1, 3)
    x_pred[..., 2] = 100.0
    mask = torch.ones(1, 1, 1, 3)
    mask[..., 2] = 0.0

    assert torch.isclose(loss_gradient_columns(x, x_pred, mask), torch.tensor(0.0))
