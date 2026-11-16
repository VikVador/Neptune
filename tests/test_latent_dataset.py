r"""Tests of the dataset of the latent states."""

import numpy as np
import pytest
import torch
import xarray as xr

from pathlib import Path

import neptune.data.latents as latents

from neptune.data.latents import LatentDataset

# fmt: off
#
# ----- Tiny latents: channels and grid of each encoder
#
SHAPES = {
    "surface" : (3, 4, 6),
    "ocean"   : (5, 2, 4, 6),
    "era5"    : (2, 4, 6),
}
DATES = ["2000-01-01", "2000-01-02", "2000-01-03", "2000-01-05", "2000-01-06", "2000-01-07", "2000-01-08"]
# fmt: on


@pytest.fixture
def path_latents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    r"""Write tiny latents of every encoder, the value of each day being its index, with known statistics."""

    time = np.array(DATES, dtype="datetime64[ns]")
    for group, shape in SHAPES.items():
        z = np.arange(len(DATES), dtype=np.float32).reshape(-1, *[1] * len(shape)) * np.ones(
            shape, np.float32
        )
        dims = (
            ["time", "channel", "level", "y", "x"]
            if group == "ocean"
            else ["time", "channel", "y", "x"]
        )
        xr.Dataset({group: (dims, z)}, coords={"time": time}).to_zarr(
            tmp_path / group / "training.zarr"
        )

        statistics = np.stack([np.full(shape[0], 1.0), np.full(shape[0], 2.0)]).astype(np.float32)
        xr.Dataset({group: (["statistic", "channel"], statistics)}).to_zarr(
            tmp_path / group / "statistics.zarr"
        )

    monkeypatch.setattr(latents, "PATH_LATENTS", tmp_path)
    return tmp_path


@pytest.mark.parametrize("in_memory", [False, True])
def test_latent_dataset_typical(path_latents: Path, in_memory: bool) -> None:
    r"""Determines if a sample holds the previous states, the next ones and the forcing of the next day, standardized."""

    dataset = LatentDataset("training", input_states=2, in_memory=in_memory)
    z_inp_s, z_inp_o, z_f, date, z_out_s, z_out_o = dataset[0]

    assert z_inp_s.shape == (2, *SHAPES["surface"]) and z_inp_o.shape == (2, *SHAPES["ocean"])
    assert z_f.shape == SHAPES["era5"] and date.shape == (2,)
    assert z_out_s.shape == SHAPES["surface"] and z_out_o.shape == SHAPES["ocean"]

    # Days 0 and 1 as input, day 2 as output and forcing, standardized with a mean of 1 and a std of 2
    assert torch.allclose(z_inp_o[:, 0, 0, 0, 0], torch.tensor([-0.5, 0.0]))
    assert torch.allclose(z_out_s, torch.full_like(z_out_s, 0.5)) and torch.allclose(
        z_f, torch.full_like(z_f, 0.5)
    )
    assert torch.allclose(
        date, torch.tensor([np.sin(2 * np.pi * 3 / 366), np.cos(2 * np.pi * 3 / 366)]).float()
    )


def test_latent_dataset_gap(path_latents: Path) -> None:
    r"""Determines if the samples overlapping a missing day are left out."""

    # Days t such that t - 1, t and t + 1 are consecutive: 2000-01-02, 2000-01-06 and 2000-01-07
    dataset = LatentDataset("training", input_states=2)
    assert dataset.indices == [1, 4, 5] and len(dataset) == 3

    dataset = LatentDataset("training", input_states=1)
    assert dataset.indices == [0, 1, 3, 4, 5]


def test_latent_dataset_trajectory(path_latents: Path) -> None:
    r"""Determines if a trajectory of K next days needs N + K consecutive days and stacks them along a leading axis."""

    # Only 2000-01-06 has 2000-01-05 before it and 2000-01-07 and 2000-01-08 after it
    dataset = LatentDataset("training", input_states=2, output_states=2)
    assert dataset.indices == [4]

    _, z_inp_o, z_f, date, z_out_s, z_out_o = dataset[0]
    assert z_inp_o.shape == (2, *SHAPES["ocean"]) and z_out_o.shape == (2, *SHAPES["ocean"])
    assert z_f.shape == (2, *SHAPES["era5"]) and date.shape == (2, 2)

    # Days 5 and 6 as outputs and forcings, standardized with a mean of 1 and a std of 2
    assert torch.allclose(z_out_s[:, 0, 0, 0], torch.tensor([2.0, 2.5]))
    assert torch.allclose(z_f[:, 0, 0, 0], torch.tensor([2.0, 2.5]))


def test_latent_dataset_years(path_latents: Path) -> None:
    r"""Determines if only the days of the years kept are read, and if a year without days is refused."""

    dataset = LatentDataset("training", input_states=2, in_memory=True, years=[2000])
    assert len(dataset) == 3 and len(dataset.dates) == len(DATES)

    with pytest.raises(AssertionError):
        LatentDataset("training", input_states=2, years=[2001])

    with pytest.raises(AssertionError):
        LatentDataset("training", input_states=2, years=[2000, 2002])


def test_compute_increments_std_typical(path_latents: Path) -> None:
    r"""Determines if the std of the daily increments is the step of one day, in standardized units."""

    # One day more is a step of 1 / 2 once standardized, the missing day being skipped
    std_surface = latents.compute_increments_std("surface", days_step=1)
    std_ocean = latents.compute_increments_std("ocean", days_step=1)

    assert std_surface.shape == (3,) and std_ocean.shape == (5, 2)
    assert np.allclose(std_surface, 0.5) and np.allclose(std_ocean, 0.5)
