r"""Evaluate latent processors and persistence on fixed days with fixed noise: CRPS, error, spread and inference time."""

import argparse
import numpy as np
import time
import torch

from albus.metrics import continuous_ranked_probability_score
from dawgz import job, schedule
from pathlib import Path
from shaggy.tools import load
from torch import Tensor

import neptune.data.latents
import neptune.model.processor

from neptune.config import PATH_MODELS
from neptune.data.latents import LatentDataset
from neptune.model.processor import Processor
from neptune.tools import freeze_modules

# fmt: off
#
# ----- Days of the evaluation: the training year of the overfitting experiments and the whole validation split
#
EVALUATION_SETS = {
    "fit"        : {"split": "training",   "years": [2008]},
    "validation" : {"split": "validation", "years": None},
}

#
# ----- Resources of one evaluation
#
CLUSTER = {
    "account"   : "bsmfc",
    "time"      : "02:00:00",
    "cpus"      : 8,
    "gpus"      : 1,
    "ram"       : "120GB",
}
# fmt: on


def forecast(
    model: Processor | None,
    sample: tuple[Tensor, ...],
    members: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    r"""Forecast the next latent states of one day, persistence being the last input state.

    Arguments:
        model   : Processor, or None for persistence.
        sample  : Previous latents, forcing, date and next latents of one day, from LatentDataset.
        members : Number of ensemble members E.
        device  : Target device.

    Returns:
        z_pred_s : Forecasted latent surface states (1, E, C_s, Y', X').
        z_pred_o : Forecasted latent ocean states (1, E, C_o, Z', Y', X').
    """

    z_inp_s, z_inp_o, z_f, date = (t[None].to(device) for t in sample[:4])
    if model is None:
        return z_inp_s[:, -1:], z_inp_o[:, -1:]

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        z_pred_s, z_pred_o = model(z_inp_s, z_inp_o, z_f, date, members=members)

    return z_pred_s.float(), z_pred_o.float()


def scores(z_true: Tensor, z_pred: Tensor, dims: str) -> tuple[float, float, float]:
    r"""Compute the CRPS, the squared error of the ensemble mean and the ensemble variance of one day.

    Arguments:
        z_true : True latent states (1, C, [Z',] Y', X').
        z_pred : Forecasted latent states (1, E, C, [Z',] Y', X').
        dims   : Names of the axes of z_pred, e.g. "B E C Y X".

    Returns:
        crps     : Fair CRPS, averaged over the channels and the grid.
        error    : Squared error of the ensemble mean, averaged over the channels and the grid.
        variance : Unbiased variance of the ensemble, averaged over the channels and the grid (0 if E = 1).
    """

    crps = continuous_ranked_probability_score(
        z_true, z_pred, dims=dims, ensemble="E", reduce=dims.replace("E", "").strip()
    )
    error = (z_pred.mean(dim=1) - z_true).square().mean()
    variance = z_pred.var(dim=1).mean() if z_pred.shape[1] > 1 else torch.zeros(())

    return crps.item(), error.item(), variance.item()


def inference_time(
    model: Processor,
    sample: tuple[Tensor, ...],
    members: int,
    device: torch.device,
    repeats: int = 20,
) -> tuple[float, float]:
    r"""Measure the time and the memory of one forecast of one day, after a warmup.

    Arguments:
        model   : Processor.
        sample  : Previous latents, forcing, date and next latents of one day.
        members : Number of ensemble members E.
        device  : Target device, a GPU.
        repeats : Number of timed forecasts.

    Returns:
        time_ms   : Time of one forecast of E members [ms].
        memory_gb : Peak memory of the GPU during a forecast [GB].
    """

    with torch.no_grad():
        for _ in range(5):
            forecast(model, sample, members, device)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()
        for _ in range(repeats):
            forecast(model, sample, members, device)
        torch.cuda.synchronize(device)

    time_ms = 1e3 * (time.perf_counter() - start) / repeats

    return time_ms, torch.cuda.max_memory_allocated(device) / 1e9


def evaluate(run: str, output: Path, members: int, seed: int) -> None:
    r"""Evaluate a processor, or persistence, on every evaluation set and save the scores of each day.

    Arguments:
        run     : Checkpoint of the processor in the models folder, e.g. "PRO_joint_.../last", or "persistence".
        output  : Folder of the saved scores, one .npz file per run.
        members : Number of ensemble members E.
        seed    : Seed of the noise, the day of index i using seed + i for every processor.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (
        None
        if run == "persistence"
        else load(PATH_MODELS / run, Processor, device=str(device)).eval()
    )
    members = 1 if model is None else members

    results = {}
    for name, evaluation_set in EVALUATION_SETS.items():
        dataset = LatentDataset(
            evaluation_set["split"], in_memory=True, years=evaluation_set["years"]
        )
        days = np.zeros((len(dataset), 6), dtype=np.float32)

        # The same noise for the same day, whatever the processor, so that the processors are compared day by day
        with torch.no_grad():
            for i in range(len(dataset)):
                sample = dataset[i]
                torch.manual_seed(seed + i)
                z_pred_s, z_pred_o = forecast(model, sample, members, device)
                z_true_s, z_true_o = (t[None].to(device) for t in sample[4:])
                days[i, :3] = scores(z_true_s, z_pred_s, "B E C Y X")
                days[i, 3:] = scores(z_true_o, z_pred_o, "B E C Z Y X")

        results[f"{name}_dates"] = dataset.dates[np.array(dataset.indices) + 1]
        for j, score in enumerate(("crps", "error", "variance")):
            results[f"{name}_{score}_surface"] = days[:, j]
            results[f"{name}_{score}_ocean"] = days[:, 3 + j]

        print(f"{run} | {name} | CRPS {days[:, 0].mean() + days[:, 3].mean():.4f}", flush=True)

    if model is not None and device.type == "cuda":
        results["time_ms"], results["memory_gb"] = inference_time(
            model, dataset[0], members, device
        )
        results["parameters"] = sum(p.numel() for p in model.parameters())

    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / f"{run.replace('/', '__')}.npz", members=members, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate latent processors and persistence on fixed days with fixed noise."
    )
    parser.add_argument(
        "--runs",
        "-r",
        type=str,
        nargs="+",
        required=True,
        help="Checkpoints of the processors in the models folder, e.g. PRO_joint_.../last, or persistence.",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Folder of the saved scores, one .npz file per run.",
    )

    parser.add_argument(
        "--members",
        "-m",
        type=int,
        default=8,
        help="Number of ensemble members of each forecast.",
    )

    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=0,
        help="Seed of the noise, the day of index i using seed + i.",
    )

    parser.add_argument(
        "--partition",
        "-p",
        type=str,
        default="debug-gpu",
        help="Slurm partition of the job, debug-gpu starting fast for evaluations under 2 h.",
    )

    parser.add_argument(
        "--backend",
        "-b",
        type=str,
        default="slurm",
        choices=["slurm", "async"],
        help="Computation backend, 'slurm' for cluster-based scheduling and 'async' for local execution.",
    )

    args = parser.parse_args()

    # The jobs run the code as it is at submission
    freeze_modules([neptune.data.latents, neptune.model.processor])

    # A single job evaluates the runs one after the other, debug-gpu running one job at a time
    @job(**CLUSTER, partition=args.partition)
    def evaluation() -> None:
        r"""Evaluate every run."""

        for run in args.runs:
            evaluate(run, args.output, args.members, args.seed)

    schedule(
        evaluation,
        name="NEPT-EVAL",
        backend=args.backend,
        export="ALL",
    )
