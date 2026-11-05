r"""Tests for experiments/forecast-latent-states/latents.py."""

import importlib.util
import numpy as np
import pytest
import torch
import xarray as xr

from pathlib import Path
from shaggy.tools import save
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

import neptune.model.encoders

from neptune.data import (
    DATASET_CONDITIONING,
    DATASET_VARIABLES_OCEAN,
    DATASET_VARIABLES_SURFACE,
    X,
    Y,
    Z,
)
from neptune.data.statistics import OnlineStats
from neptune.model.encoders import Encoder

# The script lives in an experiment folder, which is not a package
SPEC = importlib.util.spec_from_file_location(
    "latents",
    Path(__file__).parents[1] / "experiments" / "forecast-latent-states" / "latents.py",
)
latents = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(latents)

CONFIG = {
    "lat_channels": 8,
    "hid_channels": [4, 8],
    "hid_blocks": [1, 1],
    "patch_size": 8,
    "stride": 2,
}

# Tiny grid of the fake states, downsampled by 16 in the latent space
SHAPE = (16, 32, 32)
SHAPE_LATENT = {"surface": (2, 2), "ocean": (1, 2, 2), "era5": (2, 2)}


class FakeDataset(Dataset):
    r"""Creates random single states of every group on a tiny grid, with their dates, like NeptuneDataset.

    Arguments:
        dates : Date strings 'YYYY-MM-DD' of the samples.
    """

    def __init__(self, dates: list[str]) -> None:
        super().__init__()
        self.dates = dates

    def __len__(self) -> int:
        r"""Return the number of single states."""
        return len(self.dates)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, list[str]]:
        r"""Return a random single state of every group, with its date.

        Arguments:
            idx : Index of the state.

        Returns:
            sample : Surface, ocean, empty future states, forcing and date, as NeptuneDataset.
        """

        x_s = torch.randn(1, len(DATASET_VARIABLES_SURFACE), *SHAPE[1:])
        x_o = torch.randn(1, len(DATASET_VARIABLES_OCEAN), *SHAPE)
        c = torch.randn(1, len(DATASET_CONDITIONING), *SHAPE[1:])

        return x_s, x_o, torch.empty(0), torch.empty(0), c, [self.dates[idx]]


def tiny_encoder(group: str, monkeypatch: pytest.MonkeyPatch) -> Encoder:
    r"""Build an untrained encoder of a group, with a random mesh of the tiny grid instead of the real one.

    Arguments:
        group       : Group of variables, 'surface', 'ocean' or 'era5'.
        monkeypatch : Pytest fixture replacing the mesh.

    Returns:
        model : Encoder in evaluation mode.
    """

    mesh = (torch.randn(4, *SHAPE[1:]), torch.randn(6, *SHAPE))
    monkeypatch.setattr(neptune.model.encoders, "get_weights_mesh", lambda: mesh)

    return Encoder(group, **CONFIG).eval()


@pytest.mark.parametrize("group", ["surface", "ocean", "era5"])
def test_encode_typical(group: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if every day is encoded in order with its date, one day per chunk, with the statistics of its latents."""

    # Five days with a gap, as an excluded date leaves, in batches of two, the last one holding a single day
    dates = ["2000-01-01", "2000-01-02", "2000-01-04", "2000-01-05", "2000-01-06"]
    dataloader = DataLoader(FakeDataset(dates), batch_size=2)
    model = tiny_encoder(group, monkeypatch)

    stats = latents.encode(model, dataloader, tmp_path / "training.zarr", "ENC_test/last")
    latents.save_statistics(stats, group, tmp_path / "statistics.zarr")

    ds = xr.open_zarr(tmp_path / "training.zarr", group=group)
    z = ds[group].values
    assert z.shape == (5, 8, *SHAPE_LATENT[group]) and z.dtype == np.float32
    assert ds[group].encoding["chunks"] == (1, 8, *SHAPE_LATENT[group])
    assert np.array_equal(ds.time.values, np.array(dates, dtype="datetime64[ns]"))
    assert ds.attrs["checkpoint"] == "ENC_test/last" and np.isfinite(z).all()

    axes = (0, *range(2, z.ndim))
    saved = xr.open_zarr(tmp_path / "statistics.zarr", group=group)[group]
    assert saved.dims == ("statistic", "channel") and saved.shape == (2, 8)
    assert np.allclose(saved.sel(statistic="mean"), z.mean(axis=axes), rtol=1e-4, atol=1e-6)
    assert np.allclose(saved.sel(statistic="std"), z.std(axis=axes), rtol=1e-4, atol=1e-6)


def test_encode_groups_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if encoding a group again replaces only its own latents in the store of the split."""

    dates = ["2000-01-01", "2000-01-02", "2000-01-03"]
    path = tmp_path / "test.zarr"
    for group in ("surface", "ocean"):
        latents.encode(
            tiny_encoder(group, monkeypatch),
            DataLoader(FakeDataset(dates), batch_size=2),
            path,
            "ENC_test",
        )

    # A single day, in a single batch
    latents.encode(
        tiny_encoder("surface", monkeypatch), DataLoader(FakeDataset(dates[:1])), path, "ENC_test"
    )

    tree = xr.open_datatree(path, engine="zarr")
    assert sorted(tree.children) == ["ocean", "surface"]
    assert tree["surface"].dataset.surface.shape == (1, 8, *SHAPE_LATENT["surface"])
    assert tree["ocean"].dataset.ocean.shape == (3, 8, *SHAPE_LATENT["ocean"])


def test_statistics_constant_channel(tmp_path: Path) -> None:
    r"""Determines if a constant channel of a single day keeps its value as mean and a positive std."""

    z = np.ones((1, 2, 4, 6), dtype=np.float32)
    z[:, 1] = np.arange(24).reshape(4, 6)

    stats = [OnlineStats() for _ in range(2)]
    latents.update_statistics(stats, z)
    latents.save_statistics(stats, "surface", tmp_path / "statistics.zarr")

    saved = xr.open_zarr(tmp_path / "statistics.zarr", group="surface").surface.values
    assert saved[0, 0] == 1.0 and 0.0 < saved[1, 0] <= 1e-8
    assert np.isclose(saved[0, 1], 11.5) and np.isclose(saved[1, 1], np.arange(24).std())

    with pytest.raises(ValueError):
        latents.update_statistics(stats, np.ones((1, 3, 4, 6), dtype=np.float32))


@pytest.mark.integration
@pytest.mark.parametrize("group", ["surface", "ocean", "era5"])
def test_encode_split_typical(
    group: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""Determines if every day of a split is read, encoded and saved with its date and the training statistics."""

    checkpoint_name = "ENC_test/best-validation"
    save(
        Encoder(group, **CONFIG), {"group": group, **CONFIG}, tmp_path / "models" / checkpoint_name
    )
    monkeypatch.setattr(latents, "PATH_MODELS", tmp_path / "models")
    monkeypatch.setattr(latents, "PATH_LATENTS", tmp_path / "latents")
    monkeypatch.setattr(latents, "SPLITS", {"training": ("2000-01-01", "2000-01-03")})

    latents.encode_split(
        group, checkpoint_name, "training", batch_size=2, num_workers=0, prefetch_factor=1
    )

    shape = (Y // 16, X // 16) if group != "ocean" else (Z // 16, Y // 16, X // 16)
    ds = xr.open_zarr(tmp_path / "latents" / "training.zarr", group=group)
    dates = np.array(["2000-01-01", "2000-01-02", "2000-01-03"], dtype="datetime64[ns]")
    assert ds[group].shape == (3, 8, *shape) and np.isfinite(ds[group].values).all()
    assert np.array_equal(ds.time.values, dates)

    stats = xr.open_zarr(tmp_path / "latents" / "statistics.zarr", group=group)[group]
    assert stats.shape == (2, 8)
