r"""Dataset and dataloaders of the latent states, encoded by the trained encoders, to train the latent processor."""

__all__ = [
    "DecoderDataset",
    "LatentDataset",
    "RolloutDataset",
    "compute_increments_std",
    "get_latent_dataloaders",
    "load_increments_std",
]

import numpy as np
import torch
import xarray as xr

from shaggy.dataloader import get_fixed_indices
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler

from neptune.config import PATH_LATENTS
from neptune.data import DATASET_DATES_TEST, DATASET_DATES_TRAINING, DATASET_DATES_VALIDATION
from neptune.data.dataset import NeptuneDataset

# fmt: off
#
# ----- Encoders of the latents, the states forecasted and the forcing
#
GROUPS = ("surface", "ocean", "era5")

#
# ----- First and last dates of each split, as encoded into latents
#
SPLITS = {
    "training"   : DATASET_DATES_TRAINING,
    "validation" : DATASET_DATES_VALIDATION,
    "test"       : DATASET_DATES_TEST,
}
# fmt: on


def _encode_date(date: np.datetime64) -> Tensor:
    r"""Encode the year progress of a date with sin/cos, as for the states.

    Arguments:
        date : Date of a latent state.

    Returns:
        encoding : (sin, cos) of the year progress (2,).
    """

    day = (date.astype("datetime64[D]") - date.astype("datetime64[Y]")).astype(int) + 1
    angle = torch.tensor(2 * torch.pi * day / 366)

    return torch.stack([angle.sin(), angle.cos()]).float()


class LatentDataset(Dataset):
    r"""Creates a dataset of latent states, the previous surface and ocean states, the forcing and the next states.

    Arguments:
        split        : Split of the latents, 'training', 'validation' or 'test'.
        input_states  : Number of previous states N given as input.
        in_memory     : Whether to load all the latents of the split in memory, instead of reading each sample.
        years         : Consecutive years of the split to keep, every year if None.
        output_states : Number of next states K, a trajectory adding a leading axis K to the forcing, the dates and
                        the next latents when K > 1.
    """

    def __init__(
        self,
        split: str,
        input_states: int = 2,
        in_memory: bool = False,
        years: list[int] | None = None,
        output_states: int = 1,
    ) -> None:
        super().__init__()

        # Security
        assert input_states > 0, f"ERROR - input_states must be positive, got {input_states}."
        assert output_states > 0, f"ERROR - output_states must be positive, got {output_states}."
        if years is not None:
            consecutive_years = sorted(years) == list(range(min(years), max(years) + 1))
            assert consecutive_years, f"ERROR - years must be consecutive, got {years}."

        self.input_states = input_states
        self.output_states = output_states

        # Without dask, the stores are read lazily one sample at a time, and in memory at once if asked
        latents = {
            g: xr.open_zarr(PATH_LATENTS / g / f"{split}.zarr", chunks=None)[g] for g in GROUPS
        }
        statistics = {
            g: xr.open_zarr(PATH_LATENTS / g / "statistics.zarr")[g].values for g in GROUPS
        }
        dates = latents["surface"].time.values

        same = all(np.array_equal(latents[g].time.values, dates) for g in GROUPS)
        assert same, "ERROR - The dates of the latents differ between the encoders."

        # Only the days of the years kept are read, so that a single year fits in memory
        if years is not None:
            kept = np.flatnonzero(np.isin(dates.astype("datetime64[Y]").astype(int) + 1970, years))
            assert len(kept) > 0, f"ERROR - No day of the years {years} in the {split} split."
            latents = {g: latents[g].isel(time=slice(kept[0], kept[-1] + 1)) for g in GROUPS}
            dates = dates[kept[0] : kept[-1] + 1]

        self.latents = {g: latents[g].values if in_memory else latents[g].variable for g in GROUPS}
        self.dates = dates

        # Mean and std of each channel, broadcast over the spatial axes of the latents
        self.mean, self.std = {}, {}
        for g in GROUPS:
            shape = (-1,) + (1,) * (latents[g].ndim - 2)
            self.mean[g] = torch.from_numpy(statistics[g][0]).view(shape)
            self.std[g] = torch.from_numpy(statistics[g][1]).view(shape)

        # A sample needs N + K consecutive days, the excluded days breaking the sequences
        days = dates.astype("datetime64[D]").astype(int)
        consecutive = np.diff(days) == 1
        self.indices = [
            t
            for t in range(input_states - 1, len(dates) - output_states)
            if consecutive[t - input_states + 1 : t + output_states].all()
        ]

    def __len__(self) -> int:
        r"""Return the number of samples.

        Returns:
            length : Number of days t with N previous states and a next one.
        """

        return len(self.indices)

    def _read(self, group: str, start: int, stop: int) -> Tensor:
        r"""Read and standardize the latents of a group over consecutive days.

        Arguments:
            group : Group of the latents, 'surface', 'ocean' or 'era5'.
            start : Index of the first day.
            stop  : Index after the last day.

        Returns:
            z : Standardized latents (stop - start, C, [Z',] Y', X').
        """

        z = torch.from_numpy(np.asarray(self.latents[group][start:stop], dtype=np.float32))

        return (z - self.mean[group]) / self.std[group]

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Return the latents of the i-th sample.

        Arguments:
            i : Index of the sample.

        Returns:
            z_inp_s : Previous surface latents, oldest first (N, C_s, Y', X').
            z_inp_o : Previous ocean latents, oldest first (N, C_o, Z', Y', X').
            z_f     : Forcing latents of the next days ([K,] C_f, Y', X').
            date    : Encoded date of the next days ([K,] 2).
            z_out_s : Next surface latents ([K,] C_s, Y', X').
            z_out_o : Next ocean latents ([K,] C_o, Z', Y', X').
        """

        t, n, k = self.indices[i], self.input_states, self.output_states
        start, stop = t - n + 1, t + k + 1

        z_s, z_o = self._read("surface", start, stop), self._read("ocean", start, stop)
        z_f = self._read("era5", t + 1, stop)
        date = torch.stack([_encode_date(self.dates[d]) for d in range(t + 1, stop)])

        # A single next day keeps the shapes of the one-step training
        if k == 1:
            return z_s[:n], z_o[:n], z_f[0], date[0], z_s[n], z_o[n]

        return z_s[:n], z_o[:n], z_f, date, z_s[n:], z_o[n:]


class DecoderDataset(Dataset):
    r"""Creates a dataset pairing the standardized latents of a group with its standardized states of the same day.

    Arguments:
        split : Split of the latents, 'training', 'validation' or 'test'.
        group : Group of variables, 'surface' or 'ocean'.
    """

    def __init__(self, split: str, group: str) -> None:
        super().__init__()

        # Security
        assert group in ("surface", "ocean"), (
            f"ERROR - group must be 'surface' or 'ocean', got {group}."
        )

        self.group = group
        self.states = NeptuneDataset(*SPLITS[split], input_states=1, output_states=0, group=group)
        self.latents = xr.open_zarr(PATH_LATENTS / group / f"{split}.zarr", chunks=None)[group]

        # The latents were encoded from the same days, in the same order
        days = [self.states.dates[i] for i in self.states.windows]
        dates = [str(d)[:10] for d in self.latents.time.values]
        assert dates == days, (
            f"ERROR - The days of the {group} latents differ from the days of the {split} states."
        )

        statistics = xr.open_zarr(PATH_LATENTS / group / "statistics.zarr")[group].values
        shape = (-1,) + (1,) * (self.latents.ndim - 2)
        self.mean = torch.from_numpy(statistics[0]).view(shape)
        self.std = torch.from_numpy(statistics[1]).view(shape)
        self.latents = self.latents.variable

    def __len__(self) -> int:
        r"""Return the number of days.

        Returns:
            length : Number of days with a latent and a state.
        """

        return len(self.states)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        r"""Return the standardized latent and the standardized state of the i-th day.

        Arguments:
            i : Index of the day.

        Returns:
            z : Standardized latent (C_z, [Z',] Y', X').
            x : Standardized state (C, [Z,] Y, X).
        """

        z = torch.from_numpy(np.asarray(self.latents[i], dtype=np.float32))
        x_s, x_o, *_ = self.states[i]

        return (z - self.mean) / self.std, (x_s if self.group == "surface" else x_o)[0]


class RolloutDataset(Dataset):
    r"""Creates a dataset pairing the latents of a trajectory, to forecast with the processor, with its true states.

    Arguments:
        split         : Split of the latents, 'training', 'validation' or 'test'.
        input_states  : Number of previous states N given to the processor.
        output_states : Number of forecasted days K.
    """

    def __init__(self, split: str, input_states: int = 2, output_states: int = 2) -> None:
        super().__init__()

        self.latents = LatentDataset(split, input_states, output_states=output_states)
        self.states = NeptuneDataset(*SPLITS[split], input_states=1, output_states=output_states)

        # The trajectories start on the same last input day in both, the days missing in one of them being left out
        windows = {self.states.dates[w]: i for i, w in enumerate(self.states.windows)}
        days = [str(d)[:10] for d in self.latents.dates.astype("datetime64[D]")]
        self.pairs = [
            (i, windows[days[t]]) for i, t in enumerate(self.latents.indices) if days[t] in windows
        ]

    def __len__(self) -> int:
        r"""Return the number of trajectories.

        Returns:
            length : Number of trajectories with their latents and their states.
        """

        return len(self.pairs)

    def __getitem__(self, i: int) -> tuple[Tensor, ...]:
        r"""Return the latents of the i-th trajectory and its true states.

        Arguments:
            i : Index of the trajectory.

        Returns:
            z_inp_s : Previous surface latents, oldest first (N, C_s, Y', X').
            z_inp_o : Previous ocean latents, oldest first (N, C_o, Z', Y', X').
            z_f     : Forcing latents of the forecasted days (K, C_f, Y', X').
            date    : Encoded date of the forecasted days (K, 2).
            x_s     : True surface states of the forecasted days, standardized (K, C_s, Y, X).
            x_o     : True ocean states of the forecasted days, standardized (K, C_o, Z, Y, X).
        """

        latent, state = self.pairs[i]
        z_inp_s, z_inp_o, z_f, date, *_ = self.latents[latent]
        _, _, x_s, x_o, *_ = self.states[state]

        # A single forecasted day gets back its day axis
        if self.latents.output_states == 1:
            z_f, date = z_f[None], date[None]

        return z_inp_s, z_inp_o, z_f, date, x_s, x_o


def compute_increments_std(group: str, days_step: int = 10) -> np.ndarray:
    r"""Compute the standard deviation of the daily increments of the standardized latents of a group.

    Arguments:
        group     : Group of the latents, 'surface', 'ocean' or 'era5'.
        days_step : Step between the days of the training split used, every day if 1.

    Returns:
        std : Standard deviation of each channel, and of each level for the ocean (C, [Z']).
    """

    # Security
    assert days_step > 0, f"ERROR - days_step must be positive, got {days_step}."

    dataset = LatentDataset("training", input_states=1)
    increments = []
    for t in dataset.indices[::days_step]:
        z = dataset._read(group, t, t + 2)
        increments.append((z[1] - z[0]).flatten(-2).numpy())

    # Moments over the days and the grid, (days, C, [Z',] Y' X') → (C, [Z'])
    increments = np.stack(increments)

    return np.sqrt(np.mean(increments**2, axis=(0, increments.ndim - 1))).astype(np.float32)


def load_increments_std(group: str) -> Tensor:
    r"""Load the standard deviation of the daily increments of the standardized latents of a group.

    Arguments:
        group : Group of the latents, 'surface' or 'ocean'.

    Returns:
        std : Standard deviation of each channel, and of each level for the ocean (C, [Z',] 1, 1).
    """

    std = xr.open_zarr(PATH_LATENTS / group / "statistics-increments.zarr")[group].values

    return torch.from_numpy(std)[..., None, None]


def get_latent_dataloaders(
    batch_size: int,
    num_workers: int,
    input_states: int = 2,
    in_memory: bool = False,
    years_training: list[int] | None = None,
    samples_validation: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    is_distributed: bool = False,
    seed: int = 0,
    output_states: int = 1,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    r"""Build the training, validation and test dataloaders of the latents.

    Arguments:
        batch_size         : Number of samples per batch (per GPU in distributed mode).
        num_workers        : Number of worker processes for data loading.
        input_states       : Number of previous states N given as input.
        in_memory          : Whether to load the training latents in memory.
        years_training     : Consecutive years of the training split to keep, every year if None.
        samples_validation : Number of samples of a fixed validation over all the GPUs (every sample if None).
        rank               : Global rank of the current process (distributed mode).
        world_size         : Total number of processes (distributed mode).
        is_distributed     : Whether to split each dataloader between the processes.
        seed               : Seed of the distributed shuffling, changed when a training resumes.
        output_states      : Number of next states K of each sample, a trajectory when K > 1.

    Returns:
        dataloader_training   : Shuffled training samples.
        dataloader_validation : Fixed validation samples, spread over the year.
        dataloader_test       : Test samples, in order.
    """

    datasets = [
        LatentDataset("training", input_states, in_memory, years_training, output_states),
        LatentDataset("validation", input_states, output_states=output_states),
        LatentDataset("test", input_states, output_states=output_states),
    ]

    # The same validation days at every validation, evenly spread over the split
    if samples_validation is not None:
        datasets[1] = Subset(datasets[1], get_fixed_indices(len(datasets[1]), samples_validation))

    dataloaders = []
    for dataset, shuffle in zip(datasets, (True, False, False), strict=True):
        sampler = (
            DistributedSampler(dataset, world_size, rank, shuffle=shuffle, seed=seed)
            if is_distributed
            else None
        )
        dataloaders.append(
            DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle and sampler is None,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=shuffle,
            )
        )

    return tuple(dataloaders)
