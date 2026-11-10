r"""Encode every split of the dataset into latent states with the trained encoders, and compute the statistics of the latents.

With --increments, compute instead the std of the daily increments of the standardized latents, once every group is encoded.
"""

import argparse
import dask
import numpy as np
import torch
import xarray as xr

from dawgz import job, schedule
from pathlib import Path
from shaggy.tools import load
from torch.utils.data import DataLoader

import neptune.data
import neptune.data.dataloader
import neptune.data.dataset
import neptune.data.latents
import neptune.data.statistics
import neptune.data.weights
import neptune.model.encoders

from neptune.config import PATH_LATENTS, PATH_MODELS
from neptune.data import DATASET_DATES_TEST, DATASET_DATES_TRAINING, DATASET_DATES_VALIDATION
from neptune.data.dataloader import _init_worker
from neptune.data.dataset import NeptuneDataset
from neptune.data.latents import compute_increments_std
from neptune.data.statistics import OnlineStats
from neptune.model.encoders import Encoder
from neptune.tools import freeze_modules, load_configuration

# fmt: off
#
# ----- Splits of the dataset
#
SPLITS = {
    "training"   : DATASET_DATES_TRAINING,
    "validation" : DATASET_DATES_VALIDATION,
    "test"       : DATASET_DATES_TEST,
}


def update_statistics(stats: list[OnlineStats], z: np.ndarray) -> None:
    r"""Update the statistics of each latent channel with a batch of latents.

    Arguments:
        stats : Statistics of each latent channel (C_z,).
        z     : Latents (B, C_z, [Z',] Y', X').
    """

    for stats_channel, z_channel in zip(stats, z.swapaxes(0, 1), strict=True):
        stats_channel.update(z_channel)


def save_statistics(stats: list[OnlineStats], group: str, path: Path) -> None:
    r"""Save the mean and standard deviation of each latent channel of a group in its statistics zarr store.

    Arguments:
        stats : Statistics of each latent channel (C_z,).
        group : Group of variables, 'surface', 'ocean' or 'era5', the name of the saved variable.
        path  : Path of the statistics zarr store.
    """

    statistics = xr.DataArray(
        np.array([[s.mean for s in stats], [s.std for s in stats]], dtype=np.float32),
        dims   = ["statistic", "channel"],
        coords = {"statistic": ["mean", "std"]},
    )

    xr.Dataset({group: statistics}).to_zarr(path, mode="w")


def save_increments_statistics(group: str, days_step: int) -> None:
    r"""Save the std of the daily increments of the standardized latents of a group next to its statistics.

    Arguments:
        group     : Group of the latents, 'surface' or 'ocean'.
        days_step : Step between the days of the training split used.
    """

    std  = compute_increments_std(group, days_step)
    dims = ["channel", "level"] if std.ndim == 2 else ["channel"]

    xr.Dataset({group: (dims, std)}).to_zarr(PATH_LATENTS / group / "statistics-increments.zarr", mode="w")


def encode(
    model           : Encoder,
    dataloader      : DataLoader,
    path            : Path,
    checkpoint_name : str,
) -> list[OnlineStats]:
    r"""Encode every state of a dataloader, in order, into the zarr store of the split, written one batch at a time.

    Arguments:
        model           : Encoder of a group of variables, in evaluation mode.
        dataloader      : Single states and their dates, from NeptuneDataset, in order.
        path            : Path of the latent zarr store of the group and split.
        checkpoint_name : Name of the checkpoint of the encoder, kept as an attribute of the latents.

    Returns:
        stats : Statistics of each latent channel over the encoded states (C_z,).
    """

    device = next(model.parameters()).device
    group  = model.group
    dims   = ["time", "channel", "level", "y", "x"] if group == "ocean" else ["time", "channel", "y", "x"]
    stats  = [OnlineStats() for _ in range(model.lat_channels)]

    for step, (x_inp_s, x_inp_o, _, _, c_inp, dates) in enumerate(dataloader):
        states = {"surface": x_inp_s, "ocean": x_inp_o, "era5": c_inp}[group][:, 0].to(device)

        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            z = model(states).float().cpu().numpy()

        update_statistics(stats, z)

        # The collate transposes the dates, those of the single state of each sample being the first list
        latents = xr.Dataset(
            {group: (dims, z)},
            coords = {"time": np.array(dates[0], dtype="datetime64[ns]")},
            attrs  = {"checkpoint": checkpoint_name},
        )

        # The store is replaced by the first batch, with one day per chunk, and extended by the next ones
        if step == 0:
            latents.to_zarr(path, mode="w", encoding={group: {"chunks": (1, *z.shape[1:])}})
        else:
            latents.to_zarr(path, append_dim="time")

    return stats


def encode_split(
    group           : str,
    checkpoint_name : str,
    split           : str,
    batch_size      : int,
    num_workers     : int,
    prefetch_factor : int,
) -> None:
    r"""Encode a split of the dataset with the trained encoder of a group, and save the statistics of the training latents.

    Arguments:
        group           : Group of variables, 'surface', 'ocean' or 'era5'.
        checkpoint_name : Name of the checkpoint of the encoder in PATH_MODELS, e.g. 'ENC_.../best-validation'.
        split           : Split of the dataset, 'training', 'validation' or 'test'.
        batch_size      : Number of states encoded at once.
        num_workers     : Number of worker processes loading the states.
        prefetch_factor : Number of batches prefetched per worker.
    """

    # Prevent xarray/dask deadlocks inside DataLoader workers
    dask.config.set(scheduler="synchronous")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = load(PATH_MODELS / checkpoint_name, Encoder, device=device)

    # Security
    assert model.group == group, f"ERROR - The checkpoint {checkpoint_name} encodes the group {model.group}, not {group}."

    # Every day of the split is encoded, in order, the last batch being possibly smaller
    dataset    = NeptuneDataset(*SPLITS[split], input_states=1, output_states=0, group=group)
    dataloader = DataLoader(
        dataset,
        batch_size      = batch_size,
        shuffle         = False,
        num_workers     = num_workers,
        prefetch_factor = prefetch_factor if num_workers > 0 else None,
        pin_memory      = True,
        worker_init_fn  = _init_worker,
    )

    # One folder per group, with one store per split, so that a group is re-encoded alone
    stats = encode(model, dataloader, PATH_LATENTS / group / f"{split}.zarr", checkpoint_name)

    # Only the training split defines the statistics used to standardize the latents
    if split == "training":
        save_statistics(stats, group, PATH_LATENTS / group / "statistics.zarr")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Encode every split of the dataset into latent states with the trained encoders.")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to the .yml configuration of the encoding, e.g. configs/latents.yml.",
    )

    parser.add_argument(
        "--backend",
        "-b",
        type=str,
        default="slurm",
        choices=["slurm", "async"],
        help="Computation backend, 'slurm' for cluster-based scheduling and 'async' for local execution.",
    )

    parser.add_argument(
        "--increments",
        action="store_true",
        help="Compute the std of the daily increments of the surface and ocean latents instead of encoding.",
    )

    args   = parser.parse_args()
    config = load_configuration(args.config)[0]

    # One job for the two states forecasted, every group being already encoded
    if args.increments:
        freeze_modules([neptune.data, neptune.data.latents])

        @job(**{k: v for k, v in config["Cluster"].items() if k not in ("gpus", "partition", "time")}, partition="debug", time="02:00:00")
        def increments() -> None:
            r"""Save the std of the daily increments of the surface and ocean latents, from one day in ten."""

            for group in ("surface", "ocean"):
                save_increments_statistics(group, days_step=10)

        schedule(increments, name="NEPT-INCREMENTS", backend=args.backend, export="ALL")
        raise SystemExit

    # One task per group and split, the groups without checkpoint being skipped
    tasks = [
        (group, checkpoint_name, split)
        for group, checkpoint_name in config["Checkpoints"].items() if checkpoint_name is not None
        for split in SPLITS
    ]

    # Security
    assert tasks, "ERROR - No checkpoint given, set the checkpoint of at least one group."

    # The jobs run the code as it is at submission
    freeze_modules([
        neptune.data,
        neptune.data.dataloader,
        neptune.data.dataset,
        neptune.data.statistics,
        neptune.data.weights,
        neptune.model.encoders,
    ])

    @job(array=len(tasks), **config["Cluster"])
    def latents(i: int) -> None:
        r"""Encode the split of the i-th task with the encoder of its group.

        Arguments:
            i : Index of the task.
        """

        encode_split(*tasks[i], **config["Encoding"])

    schedule(
        latents,
        name    = "NEPT-LATENTS",
        backend = args.backend,
        export  = "ALL",
    )
