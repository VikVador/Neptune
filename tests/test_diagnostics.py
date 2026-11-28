r"""Tests for neptune.diagnostics."""

import pytest
import torch

from neptune.data import (
    DATASET_CONDITIONING,
    DATASET_VARIABLES_OCEAN,
    DATASET_VARIABLES_SURFACE,
    X,
    Y,
    Z,
)
from neptune.diagnostics.latent import Restandardized, rollout
from neptune.diagnostics.metrics import _scores, _slice, forecast_ensemble
from neptune.model import FGN
from neptune.model.processor import Processor
from tests import test_processor as tiny
from tests.test_fgn import CONFIG

C_S = len(DATASET_VARIABLES_SURFACE)
C_O = len(DATASET_VARIABLES_OCEAN)
C_C = len(DATASET_CONDITIONING)


def test_scores_typical() -> None:
    r"""Determines if the scores are the square roots of the mean squares, with a unit ratio for a calibrated ensemble."""

    mse, members = torch.tensor([4.0, 9.0]), 4
    scores = _scores(mse, mse * members / (members + 1), members)

    assert torch.allclose(scores["skill"], torch.tensor([2.0, 3.0]))
    assert torch.allclose(scores["ratio"], torch.ones(2))


def test_slice_typical() -> None:
    r"""Determines if the ocean fields are sliced at a level (x-y), a longitude (y-z) or a latitude (z-x)."""

    x = torch.randn(2, 4, 5, 6)  # (M, Z, Y, X)

    assert torch.equal(_slice(x, "x-y", 1), x[:, 1])
    assert torch.equal(_slice(x, "y-z", 2), x[:, :, :, 2])
    assert torch.equal(_slice(x, "z-x", 3), x[:, :, 3])


@pytest.mark.integration
def test_forecast_ensemble_typical() -> None:
    r"""Determines if the ensemble yields every day of each chunk of members, differing between members."""

    torch.manual_seed(0)
    fgn = FGN(**{**CONFIG, "cond_channels_surface": 2 + C_C, "cond_channels_ocean": 2}).eval()
    dates = ["2018-01-01", "2018-01-02", "2018-01-03"]

    days = list(
        forecast_ensemble(
            fgn,
            torch.randn(2, C_S, Y, X),
            torch.randn(2, C_O, Z, Y, X),
            torch.randn(3, C_C, Y, X),
            dates,
            members=3,
            chunk=2,
            noise=[0.0, 0.1, 0.1],
        )
    )
    _, x_s, x_o = days[-1]

    assert [k for k, _, _ in days] == [0, 1, 2, 0, 1, 2]
    assert x_s.shape == (1, C_S, Y, X)
    assert x_o.shape == (1, C_O, Z, Y, X)
    assert not torch.equal(days[2][2][0], days[2][2][1])


def test_rollout_typical() -> None:
    r"""Determines if the latent rollout yields every day of every chunk, each step reading the previous forecast."""

    torch.manual_seed(0)
    processor = Processor(variant="joint", **tiny.CONFIG).eval()
    for layer in (processor.out_surface, processor.out_ocean):
        torch.nn.init.normal_(layer.weight, std=0.1)

    # The processor records its inputs, the decoders being identities
    inputs = []
    forward = processor.forward
    processor.forward = lambda z_s, z_o, *args, **kwargs: inputs.append(z_o.clone()) or forward(
        z_s, z_o, *args, **kwargs
    )

    days, members, chunk = 3, 3, 2
    yielded = list(
        rollout(
            processor,
            torch.nn.Identity(),
            torch.nn.Identity(),
            torch.randn(tiny.N, tiny.C_S, tiny.Y, tiny.X),
            torch.randn(tiny.N, tiny.C_O, tiny.Z, tiny.Y, tiny.X),
            torch.randn(days, tiny.C_F, tiny.Y, tiny.X),
            torch.randn(days, tiny.D_D),
            members,
            chunk,
        )
    )

    assert [k for k, *_ in yielded] == [0, 1, 2, 0, 1, 2]
    assert [len(x_s) for _, x_s, _ in yielded] == [2, 2, 2, 1, 1, 1]
    assert yielded[0][2].shape == (2, tiny.C_O, tiny.Z, tiny.Y, tiny.X)

    # The last input latent of a step is the forecast of the previous one
    assert torch.allclose(inputs[1][:, -1], yielded[0][2])
    assert torch.allclose(inputs[0][:, -1], inputs[1][:, -2])


def test_restandardized_typical() -> None:
    r"""Determines if a restandardized decoder decodes the raw latents as the decoder fed with its own standardization."""

    decoder = torch.nn.Conv2d(2, 3, 1)
    decoder.shape = [4, 6]
    mean, std = torch.tensor([1.0, -2.0]), torch.tensor([2.0, 0.5])
    mean_decoder, std_decoder = torch.tensor([0.5, 1.0]), torch.tensor([1.0, 4.0])
    scale = (std / std_decoder).view(-1, 1, 1)
    shift = ((mean - mean_decoder) / std_decoder).view(-1, 1, 1)
    z_raw = torch.randn(5, 2, 4, 6)

    x = Restandardized(decoder, scale, shift)((z_raw - mean.view(-1, 1, 1)) / std.view(-1, 1, 1))
    x_ref = decoder((z_raw - mean_decoder.view(-1, 1, 1)) / std_decoder.view(-1, 1, 1))

    assert torch.allclose(x, x_ref, atol=1e-5)


def test_restandardized_identity() -> None:
    r"""Determines if a restandardized decoder with the same standardization is the decoder itself."""

    decoder = torch.nn.Conv2d(2, 3, 1)
    decoder.shape = [4, 6]
    z = torch.randn(5, 2, 4, 6)

    x = Restandardized(decoder, torch.ones(2, 1, 1), torch.zeros(2, 1, 1))(z)

    assert torch.allclose(x, decoder(z))
