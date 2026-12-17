r"""Tests for the weight-space analysis of the autoencoders (experiments/ae-weight-analysis)."""

import numpy as np
import pytest
import sys
import torch

from pathlib import Path
from shaggy.layers import BoundaryConv
from shaggy.models.cae import ConvDecoder, ConvEncoder

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "ae-weight-analysis"))

import analysis  # noqa: E402
import correct  # noqa: E402
import probe  # noqa: E402
import refit  # noqa: E402
import spectra  # noqa: E402

CONFIG = {"hid_channels": (4, 8), "hid_blocks": (1, 1), "stride": 2}
SPOT = (16, 32)


def blob(shape: tuple[int, int], spot: tuple[int, int], sigma: float = 2.0) -> torch.Tensor:
    r"""Build a Gaussian blob of unit amplitude at a spot.

    Arguments:
        shape : (Y, X) of the field.
        spot  : (Y, X) of the centre of the blob.
        sigma : Standard deviation of the blob [pixels].

    Returns:
        field : Blob (Y, X).
    """

    yy, xx = torch.meshgrid(torch.arange(shape[0]), torch.arange(shape[1]), indexing="ij")

    return torch.exp(-((yy - spot[0]) ** 2 + (xx - spot[1]) ** 2) / (2 * sigma**2))


@pytest.mark.parametrize("spatial", [2, 3])
def test_dot_statistics_shapes(spatial: int) -> None:
    r"""Determines if the hooks record, for every layer, one map and one score per channel at its resolution."""

    model = ConvEncoder(3, 5, spatial=spatial, **CONFIG)
    layers = analysis.named_layers(model)
    statistics = analysis.DotStatistics(layers, [SPOT, (16, 44)], torch.ones(32, 64, dtype=bool))
    with torch.no_grad():
        for _ in range(2):
            model(torch.randn(1, 3, *(8, 32, 64)[-spatial:]))
    statistics.remove()

    assert len(layers) == 13 and set(statistics.maps) == set(layers)
    assert statistics.maps["in_proj"].shape == (4, 32, 64)
    assert statistics.maps["out_proj"].shape == (5, 16, 32)
    delta, score, series = statistics.summary("out_proj")
    assert delta.shape == score.shape == (5, 2) and series.shape == (2, 5)
    assert not model.in_proj._forward_hooks


def test_dot_statistics_finds_blob() -> None:
    r"""Determines if the dot score is large at a blob and small at a control point."""

    layer = torch.nn.Identity()
    statistics = analysis.DotStatistics(
        {"x": layer}, [SPOT, (16, 72)], torch.ones(32, 96, dtype=bool)
    )
    layer(blob((32, 96), SPOT)[None, None])
    _, score, _ = statistics.summary("x")

    assert score[0, 0] > 5 and score[0, 1].abs() < 0.1


def test_ablate_only_its_channel() -> None:
    r"""Determines if an ablation changes only its channel, everywhere or only inside the ring."""

    layer = BoundaryConv(3, 4)
    x = torch.randn(1, 3, 32, 64)
    _, _, disk = analysis.spot_masks((32, 64), SPOT)
    with torch.no_grad():
        reference = layer(x)
        with analysis.ablate(layer, [2], "zero", SPOT, size=32):
            zeroed = layer(x)
        with analysis.ablate(layer, [2], "ring", SPOT, size=32):
            patched = layer(x)
        restored = layer(x)

    assert torch.equal(zeroed[:, [0, 1, 3]], reference[:, [0, 1, 3]]) and (zeroed[:, 2] == 0).all()
    assert torch.equal(patched[:, [0, 1, 3]], reference[:, [0, 1, 3]])
    assert torch.equal(patched[:, 2][..., ~disk], reference[:, 2][..., ~disk])
    assert patched[:, 2][..., disk].std() < 1e-6 and not torch.equal(patched, reference)
    assert torch.equal(restored, reference)


def test_ablate_coarse_layer() -> None:
    r"""Determines if an ablation of every channel of a coarse 3D layer touches only the cells near the dot."""

    layer = torch.nn.Identity()
    x = torch.randn(1, 2, 3, 4, 8)
    with analysis.ablate(layer, None, "gate", SPOT, size=32):
        gated = layer(x.clone())
    changed = (gated != x).any(dim=(0, 1, 2))

    assert changed[2, 4] and changed.sum() < 8 and (gated[..., changed] == 0).all()


def test_bump_typical() -> None:
    r"""Determines if the bump finds a Gaussian blob and vanishes on a smooth field."""

    inner, ring, disk = analysis.spot_masks((64, 96), (30, 40))
    ramp = torch.linspace(0, 1, 96).expand(64, 96) + torch.linspace(0, 2, 64)[:, None]

    assert inner.sum() == 25 and not (inner & ring).any() and (disk & ~ring)[30, 40]
    assert analysis.bump(ramp + blob((64, 96), (30, 40)), inner, ring) > 0.5
    assert analysis.bump(ramp, inner, ring).abs() < 1e-3


def test_spot_masks_coarse() -> None:
    r"""Determines if the square and the ring stay non-empty on a grid 8 times coarser, around the right cell."""

    inner, ring, _ = analysis.spot_masks((32, 72), (99, 166), scale=8)

    assert inner.nonzero().tolist() == [[12, 20]]
    assert ring.sum() >= 8 and not ring[12, 20]


def test_radial_spectrum_sinusoid() -> None:
    r"""Determines if the radial spectrum of a 2D sinusoid peaks at its wavenumber, in the units of the spacing."""

    yy, xx = torch.meshgrid(torch.arange(64), torch.arange(128), indexing="ij")
    field = torch.sin(2 * torch.pi * xx / 8.0) + 0 * yy
    k, power = spectra.radial_spectrum(field, spacing=(1.0, 2.0))

    assert power.shape == k.shape
    assert abs(k[power.argmax()].item() - 1 / 16) < 1e-3
    assert power.max() / power.sum() > 0.5


def test_crossing_wavelength() -> None:
    r"""Determines if the wavelength of the first crossing of one half is found, and NaN without crossing."""

    k = np.array([0.01, 0.02, 0.05, 0.1])

    assert spectra.crossing_wavelength(k, np.array([1.0, 0.9, 0.4, 0.6])) == pytest.approx(20)
    assert spectra.crossing_wavelength(
        k, np.array([0.1, 0.2, 0.7, 0.9]), below=False
    ) == pytest.approx(20)
    assert np.isnan(spectra.crossing_wavelength(k, np.ones(4)))


def test_ridge_recovers_linear_map() -> None:
    r"""Determines if the ridge recovers a known linear map, and returns the prior under a huge penalty."""

    torch.manual_seed(0)
    x = torch.randn(500, 6, dtype=torch.float64)
    weights = torch.randn(6, 3, dtype=torch.float64)
    xtx, xty = x.T @ x, x.T @ (x @ weights)
    prior = torch.ones(6, 3, dtype=torch.float64)

    assert torch.allclose(analysis.ridge(xtx, xty, 0.0), weights, atol=1e-8)
    assert torch.allclose(analysis.ridge(xtx, xty, 1e-9, prior), weights, atol=1e-6)
    assert torch.allclose(analysis.ridge(xtx, xty, 1e12, prior), prior, atol=1e-6)


def test_project_direction_removes_it() -> None:
    r"""Determines if the rank-1 projection removes the direction from the inputs or the outputs, and only it."""

    torch.manual_seed(0)
    weight, direction = torch.randn(5, 4, 3, 3), torch.randn(4)
    other = torch.linalg.cross(direction[:3], torch.randn(3))
    other = torch.cat([other, torch.zeros(1)])
    inputs = analysis.project_direction(weight, direction, dim=1)
    outputs = analysis.project_direction(weight, torch.randn(5), dim=0)

    assert torch.einsum("oikl,i->okl", inputs, direction).abs().max() < 1e-5
    assert torch.allclose(
        torch.einsum("oikl,i->okl", inputs, other),
        torch.einsum("oikl,i->okl", weight, other),
        atol=1e-5,
    )
    assert inputs.shape == outputs.shape == weight.shape


def test_edit_project_blinds_convolution() -> None:
    r"""Determines if the convolution after a normalization is found and made blind to a direction of its inputs."""

    torch.manual_seed(0)
    decoder = ConvDecoder(5, 3, **CONFIG)
    layers = analysis.named_layers(decoder)
    direction = torch.randn(8)

    assert correct.next_convolution("ascent.0.0.norm", layers) == "ascent.0.0.ffn.0"
    assert correct.next_convolution("ascent.1", layers) == "ascent.2.0"
    assert correct.next_convolution("out_norm", layers) == "out_proj"
    assert correct.next_convolution("ascent.0.0", layers) is None

    conv = layers["ascent.2.0"].conv
    correct.edit_project(conv, direction, dim=1, share=1.0)()
    constant = direction.view(1, 8, 1, 1).expand(1, 8, 6, 6)
    with torch.no_grad():
        response = conv(constant) - conv(torch.zeros(1, 8, 6, 6))

    assert response.abs().max() < 1e-5


def test_try_edit_rolled_back() -> None:
    r"""Determines if a rejected edit leaves the weights identical, and a kept edit stays applied."""

    conv = BoundaryConv(3, 4).conv
    before = {k: v.clone() for k, v in conv.state_dict().items()}
    edit = lambda: analysis.scale_channel(conv, 1, 0.0)  # noqa: E731

    kept, result = analysis.try_edit([conv], edit, lambda: {"mse": 2.0}, lambda r: r["mse"] < 1)
    assert not kept and result == {"mse": 2.0}
    assert all(torch.equal(v, before[k]) for k, v in conv.state_dict().items())

    kept, _ = analysis.try_edit([conv], edit, lambda: {"mse": 0.5}, lambda r: r["mse"] < 1)
    assert kept and (conv.weight[1] == 0).all() and conv.bias[1] == 0
    assert torch.equal(conv.weight[0], before["weight"][0])


def test_accept_criteria() -> None:
    r"""Determines if an edit is kept only when the bump halves and the error grows by at most 0.5 %."""

    baseline = {"mse": 1.0, "bump": {"t": 2.0, "o": 10.0}}

    assert analysis.accept({"mse": 1.004, "bump": {"t": 0.8, "o": 5.0}}, baseline)
    assert not analysis.accept({"mse": 1.006, "bump": {"t": 0.8, "o": 5.0}}, baseline)
    assert not analysis.accept({"mse": 0.9, "bump": {"t": 1.2, "o": 6.0}}, baseline)
    assert analysis.relative_bump(baseline, baseline) == 1


def test_weight_outliers() -> None:
    r"""Determines if a channel with one huge weight is flagged, and clipped back without touching the others."""

    torch.manual_seed(0)
    weight = torch.randn(16, 8, 3, 3)
    weight[5, 0, 0, 0] = 500.0
    peak, norm = analysis.weight_anomalies(weight)
    clipped = analysis.clip_outliers(weight, 8.0)

    assert analysis.flag_outliers(peak).nonzero().tolist() == [[5]]
    assert analysis.flag_outliers(norm).nonzero().tolist() == [[5]]
    assert clipped[5].abs().max() < 10 and torch.equal(clipped[5, 1], weight[5, 1])


@pytest.mark.parametrize("kernel", [(3, 3), (5, 3, 3)])
def test_unfold_features_matches_convolution(kernel: tuple[int, ...]) -> None:
    r"""Determines if the unfolded inputs times the weights give the output of the zero-padded convolution."""

    torch.manual_seed(0)
    layer = BoundaryConv(4, 3, spatial=len(kernel), kernel_size=kernel)
    shape = (6, 7, 8)[-len(kernel) :]
    h = torch.randn(4, *shape)
    index = torch.stack([torch.randint(n, (50,)) for n in shape], dim=1)
    index[0] = 0

    with torch.no_grad():
        expected = layer(h[None])[0][(slice(None), *index.T)].T
    features = refit.unfold_features(h, index, kernel).double()
    features = torch.cat([features, torch.ones(50, 1, dtype=torch.float64)], dim=1)
    weights = refit.get_weights(layer.conv)

    assert torch.allclose(features @ weights, expected.double(), atol=1e-5)

    refit.set_weights(layer.conv, 2 * weights)
    assert torch.allclose(refit.get_weights(layer.conv), 2 * weights)


def test_highpass_patches() -> None:
    r"""Determines if the high-pass removes a smooth field, keeps a checkerboard, and the patches follow the cells."""

    mask = torch.ones(32, 64, dtype=bool)
    mask[:, :8] = False
    smooth = torch.ones(32, 64)
    checker = ((torch.arange(32)[:, None] + torch.arange(64)) % 2).float() * 2 - 1
    cut = probe.patches(torch.arange(32 * 64).reshape(32, 64), 8)

    assert probe.highpass(smooth, mask, 4.0).abs().max() < 1e-5
    assert (probe.highpass(checker, mask, 4.0)[:, 8:] - checker[:, 8:]).abs().max() < 0.05
    assert cut.shape == (32, 64) and cut[1].tolist()[:9] == [*range(8, 16), 72]
    assert probe.cell_features(torch.randn(5, 4, 8), 1).shape == (32, 46)


def test_spread_days() -> None:
    r"""Determines if the days are spread over the period, in the middle of their share."""

    days = [f"2020-{m:02d}-15" for m in range(1, 13)] + ["2021-01-15"]

    assert analysis.spread_days(days, "2020-01-01", "2020-12-31", 4) == [
        "2020-02-15",
        "2020-05-15",
        "2020-08-15",
        "2020-11-15",
    ]


@pytest.mark.integration
def test_control_spots_open_sea() -> None:
    r"""Determines if the dot and its control points lie in columns that are sea at every level."""

    import localize

    mask = analysis.sea_mask("ocean", "cpu")
    column = mask[0].all(dim=0)
    spots = localize.control_spots(analysis.SPOT, column)

    assert mask.shape == (1, 48, 256, 576) and analysis.sea_mask("era5", "cpu").all()
    assert column[analysis.SPOT] and len(spots) >= 3 and all(column[s] for s in spots)
    assert mask[0, 28, slice(*spectra.BOX[:2]), slice(*spectra.BOX[2:])].all()
