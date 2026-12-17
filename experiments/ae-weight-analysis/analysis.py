r"""Tools of the weight-space analysis of the autoencoders: data, metrics of the dot, hooks, weight edits and solvers."""

__all__ = [
    "FIELDS",
    "INDEX",
    "PATH_OUTPUT",
    "RING",
    "RUNS",
    "SPOT",
    "DotStatistics",
    "ablate",
    "accept",
    "available_days",
    "bump",
    "clip_outliers",
    "evaluate",
    "flag_outliers",
    "load_autoencoder",
    "load_state",
    "mse_sea",
    "named_layers",
    "open_dataset",
    "output_folder",
    "parser",
    "physical",
    "project_direction",
    "relative_bump",
    "ridge",
    "save_autoencoder",
    "scale_channel",
    "sea_mask",
    "spot_masks",
    "spread_days",
    "try_edit",
    "weight_anomalies",
]

import argparse
import numpy as np
import torch
import torch.nn as nn

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from shaggy.layers import BoundaryConv, FRMSNorm, ResidualBlock
from shaggy.tools import load, load_config, save
from torch import Tensor

from neptune.config import PATH_MODELS, PATH_NEP_PROJECT
from neptune.data import (
    DATASET_DATES_TRAINING,
    DATASET_DATES_VALIDATION,
    DATASET_VARIABLES_OCEAN,
    VARIABLES_LOG10,
)
from neptune.data.dataset import NeptuneDataset
from neptune.data.weights import get_weights_mask
from neptune.model.decoders import Decoder
from neptune.model.encoders import GROUPS, Encoder

PATH_OUTPUT = PATH_NEP_PROJECT / "analysis" / "reports" / "ae-weights"

# Grid point (Y, X) of the dot of the ocean autoencoder (31.6°E, 43.4°N)
SPOT = (99, 166)

# Inner and outer radius of the ring around the dot, and half-width of the square at the dot [pixels]
RING = (10.0, 14.0)
HALF = 2

# fmt: off
#
# ----- Fine-tuned autoencoder and position in a sample of the dataset, for each group
#
RUNS = {
    "ocean"   : "AE_ocean_lc256__5DEA_E468",
    "surface" : "AE_surface_lc32__D4E8_801C",
    "era5"    : "AE_era5_lc32__7BC8_949D",
}

INDEX = {"surface": 0, "ocean": 1, "era5": 4}

# ----- Fields studied in each group, as (channel, level), the 2D groups having a single level
#
FIELDS = {
    "ocean"   : {
        "temperature 0 m"  : (2, 0),
        "oxygen 0 m"       : (5, 0),
        "temperature 81 m" : (2, 28),
        "oxygen 81 m"      : (5, 28),
    },
    "surface" : {name: (c, 0) for c, name in enumerate(GROUPS["surface"][0])},
    "era5"    : {name: (c, 0) for c, name in enumerate(GROUPS["era5"][0])},
}
# fmt: on


def parser(description: str) -> argparse.ArgumentParser:
    r"""Create the command line parser shared by the scripts of the analysis.

    Arguments:
        description : Description of the script.

    Returns:
        parser : Parser with the group, the run, the days, the dot and the output folder.
    """

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--group", choices=list(RUNS), default="ocean")
    parser.add_argument(
        "--run", default=None, help="Run, the fine-tuned one of the group if None."
    )
    parser.add_argument("--models", type=Path, default=PATH_MODELS, help="Folder of the run.")
    parser.add_argument(
        "--days", nargs="+", default=None, help="Days 'YYYY-MM-DD', spread if None."
    )
    parser.add_argument("--count", type=int, default=4, help="Number of spread days of each set.")
    parser.add_argument("--spot", type=int, nargs=2, default=SPOT, help="(Y, X) of the dot.")
    parser.add_argument("--output", type=Path, default=None, help="Output folder.")
    parser.add_argument("--device", default="cuda")

    return parser


def output_folder(args: argparse.Namespace) -> Path:
    r"""Create and return the output folder of a script, by default the one of its group.

    Arguments:
        args : Parsed arguments, with the group and the output folder.

    Returns:
        path : Existing output folder.
    """

    path = args.output or PATH_OUTPUT / args.group
    path.mkdir(parents=True, exist_ok=True)

    return path


#
# ----- Data
#
def open_dataset(group: str) -> NeptuneDataset:
    r"""Open the dataset of single standardized states of a group, over the training and validation periods.

    Arguments:
        group : Group of variables, 'surface', 'ocean' or 'era5'.

    Returns:
        dataset : Dataset of the days from 1998 to 2020.
    """

    return NeptuneDataset(
        DATASET_DATES_TRAINING[0],
        DATASET_DATES_VALIDATION[1],
        input_states=1,
        output_states=0,
        group=group,
    )


def available_days(dataset: NeptuneDataset) -> list[str]:
    r"""List the days of a dataset of single states, in the order of its samples.

    Arguments:
        dataset : Dataset with input_states=1 and output_states=0.

    Returns:
        days : Days 'YYYY-MM-DD', the excluded ones left out.
    """

    return [dataset.dates[w] for w in dataset.windows]


def spread_days(days: Sequence[str], start: str, end: str, count: int) -> list[str]:
    r"""Pick days evenly spread over a period, each in the middle of its share of the period.

    Arguments:
        days  : Available days 'YYYY-MM-DD', sorted.
        start : First day of the period.
        end   : Last day of the period.
        count : Number of days to pick.

    Returns:
        picked : Evenly spread days (count,).
    """

    kept = [d for d in days if start <= d <= end]

    # Security
    assert 0 < count <= len(kept), f"ERROR - Cannot pick {count} days among {len(kept)}."

    return [kept[int((i + 0.5) * len(kept) / count)] for i in range(count)]


def load_state(dataset: NeptuneDataset, group: str, day: str, device: str = "cuda") -> Tensor:
    r"""Load the standardized state of one day, the land filled with zeros.

    Arguments:
        dataset : Dataset of single states.
        group   : Group of variables, 'surface', 'ocean' or 'era5'.
        day     : Day 'YYYY-MM-DD'.
        device  : Target device.

    Returns:
        x : State (1, C, [Z,] Y, X).
    """

    return dataset[available_days(dataset).index(day)][INDEX[group]][None, 0].to(device)


def sea_mask(group: str, device: str = "cuda") -> Tensor:
    r"""Load the mask of the points counted in the errors of a group, every point for the forcing.

    Arguments:
        group  : Group of variables, 'surface', 'ocean' or 'era5'.
        device : Target device.

    Returns:
        mask : Boolean mask (1, [Z,] Y, X), True on sea.
    """

    mask_surface, mask_ocean = get_weights_mask(device=device)
    masks = {"surface": mask_surface, "ocean": mask_ocean, "era5": torch.ones_like(mask_surface)}

    return masks[group] > 0


def physical(x: Tensor, group: str, dataset: NeptuneDataset) -> Tensor:
    r"""Undo the standardization, and the log10 of the ocean variables stored in log10.

    Arguments:
        x       : Standardized states (B, C, [Z,] Y, X).
        group   : Group of variables, 'surface', 'ocean' or 'era5'.
        dataset : Dataset holding the statistics.

    Returns:
        x : States in their physical units (B, C, [Z,] Y, X).
    """

    if group == "era5":
        mean, std = (s.to(x.device) for s in dataset.stats_conditioning)
        return x * std + mean

    mean_s, std_s, mean_o, std_o = (s.to(x.device) for s in dataset.stats)
    if group == "surface":
        return x * std_s + mean_s

    x = x * std_o + mean_o
    for c, var in enumerate(DATASET_VARIABLES_OCEAN):
        if var in VARIABLES_LOG10:
            x[:, c] = 10 ** x[:, c] - VARIABLES_LOG10[var]

    return x


#
# ----- Models
#
def load_autoencoder(
    run: str,
    device: str = "cuda",
    folder: Path = PATH_MODELS,
) -> tuple[Encoder, Decoder]:
    r"""Load the best encoder and decoder of a fine-tuned autoencoder.

    Arguments:
        run    : Name of the run.
        device : Target device.
        folder : Folder of the runs, PATH_MODELS or the output folder of an accepted edit.

    Returns:
        encoder : Encoder in eval mode.
        decoder : Decoder in eval mode, reading the latents of the encoder directly.
    """

    encoder = load(folder / run / "encoder" / "best-validation", Encoder, device=device)
    decoder = load(folder / run / "decoder" / "best-validation", Decoder, device=device)

    return encoder.eval(), decoder.eval()


def save_autoencoder(encoder: Encoder, decoder: Decoder, run: str, path: Path) -> None:
    r"""Save an edited autoencoder as a new checkpoint, with the layout and the configurations of its run.

    Arguments:
        encoder : Edited encoder.
        decoder : Edited decoder.
        run     : Run of PATH_MODELS the autoencoder comes from, giving the configurations.
        path    : New folder of the checkpoint, loaded with load_autoencoder(path.name, folder=path.parent).
    """

    # Security
    assert PATH_MODELS.resolve() not in path.resolve().parents, (
        f"ERROR - An edited autoencoder is never saved in {PATH_MODELS}."
    )

    for part, model in (("encoder", encoder), ("decoder", decoder)):
        config = load_config(PATH_MODELS / run / part / "best-validation")
        save(model, config, path / part / "best-validation")


def named_layers(model: nn.Module) -> dict[str, nn.Module]:
    r"""List the convolutions, the normalizations and the residual blocks of a model.

    Arguments:
        model : Encoder or decoder.

    Returns:
        layers : Layers by name, in the order of their registration.
    """

    kinds = (BoundaryConv, FRMSNorm, ResidualBlock)

    return {name: m for name, m in model.named_modules() if isinstance(m, kinds)}


#
# ----- Metrics
#
def spot_masks(
    shape: Sequence[int],
    spot: Sequence[int],
    scale: float = 1.0,
    ring: Sequence[float] = RING,
    half: float = HALF,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Build the square at the dot, the ring around it and the disk inside the ring, on a grid coarsened by a scale.

    Arguments:
        shape  : (Y', X') of the grid.
        spot   : (Y, X) of the dot on the full grid [pixels].
        scale  : Number of pixels of the full grid in a cell of the grid.
        ring   : Inner and outer radius of the ring [pixels].
        half   : Half-width of the square at the dot [pixels].
        device : Target device.

    Returns:
        inner : Cells of the square at the dot (Y', X'), at least the cell holding the dot.
        ring  : Cells of the ring (Y', X'), at least one cell wide.
        disk  : Cells closer to the dot than the ring (Y', X').
    """

    # The distances are measured on the full grid, from the centre of each cell
    cy = (torch.arange(shape[0], device=device) + 0.5) * scale - 0.5 - spot[0]
    cx = (torch.arange(shape[1], device=device) + 0.5) * scale - 0.5 - spot[1]
    dy, dx = torch.meshgrid(cy, cx, indexing="ij")
    r = torch.hypot(dy, dx)

    inner = torch.maximum(dy.abs(), dx.abs()) <= max(half, scale / 2)
    around = (r >= ring[0]) & (r <= max(ring[1], ring[0] + scale))

    return inner, around, r < ring[0]


def bump(field: Tensor, inner: Tensor, ring: Tensor) -> Tensor:
    r"""Compute the mean of a field in the square at the dot minus its mean on the ring around it.

    Arguments:
        field : Field (..., Y, X).
        inner : Cells of the square at the dot (Y, X).
        ring  : Cells of the ring (Y, X).

    Returns:
        bump : Difference of the two means (...).
    """

    return field[..., inner].mean(dim=-1) - field[..., ring].mean(dim=-1)


def mse_sea(x_pred: Tensor, x: Tensor, mask: Tensor) -> float:
    r"""Compute the mean squared error of standardized states over the sea.

    Arguments:
        x_pred : Reconstructed states (B, C, [Z,] Y, X).
        x      : True states (B, C, [Z,] Y, X).
        mask   : Boolean mask of the sea (1, [Z,] Y, X).

    Returns:
        mse : Mean squared error over the sea points of every channel.
    """

    squares = torch.where(mask, (x_pred - x).square(), 0).sum(dtype=torch.float64)

    return (squares / (mask.sum() * x.shape[0] * x.shape[1])).item()


@torch.no_grad()
def evaluate(
    encoder: Encoder,
    decoder: Decoder,
    states: Sequence[Tensor],
    group: str,
    dataset: NeptuneDataset,
    mask: Tensor,
    spot: Sequence[int] = SPOT,
    latents: Sequence[Tensor] | None = None,
) -> dict:
    r"""Reconstruct days and measure the standardized error over the sea and the bump of each surface field.

    Arguments:
        encoder : Encoder.
        decoder : Decoder.
        states  : Standardized states of each day (1, C, [Z,] Y, X).
        group   : Group of variables, 'surface', 'ocean' or 'era5'.
        dataset : Dataset holding the statistics.
        mask    : Boolean mask of the sea (1, [Z,] Y, X).
        spot    : (Y, X) of the dot.
        latents : Latents of each day if only the decoder changed, encoded otherwise.

    Returns:
        result : Mean over the days of the error ('mse') and of the absolute bump of each field ('bump'),
                 in physical units.
    """

    inner, ring, _ = spot_masks(states[0].shape[-2:], spot, device=states[0].device)
    fields = {name: (c, z) for name, (c, z) in FIELDS[group].items() if z == 0}
    errors, bumps = [], {name: [] for name in fields}

    for i, x in enumerate(states):
        x_pred = decoder(encoder(x) if latents is None else latents[i]).float()
        errors.append(mse_sea(x_pred, x, mask))

        x_phys = physical(x_pred, group, dataset)
        x_phys = x_phys if group == "ocean" else x_phys[:, :, None]
        for name, (c, z) in fields.items():
            bumps[name].append(bump(x_phys[0, c, z], inner, ring).abs().item())

    return {
        "mse": float(np.mean(errors)),
        "bump": {name: float(np.mean(values)) for name, values in bumps.items()},
    }


def relative_bump(result: dict, baseline: dict) -> float:
    r"""Compute the bump of an edited autoencoder relative to the one of the original, averaged over the fields.

    Arguments:
        result   : Evaluation of the edited autoencoder.
        baseline : Evaluation of the original autoencoder.

    Returns:
        ratio : Mean ratio of the bumps, 1 when unchanged and 0 when the bump is gone.
    """

    return float(
        np.mean([result["bump"][name] / baseline["bump"][name] for name in baseline["bump"]])
    )


def accept(result: dict, baseline: dict, drop: float = 0.5, tolerance: float = 0.005) -> bool:
    r"""Decide if an edit is kept: the bump drops enough and the global error barely gets worse.

    Arguments:
        result    : Evaluation of the edited autoencoder.
        baseline  : Evaluation of the original autoencoder.
        drop      : Smallest relative drop of the bump.
        tolerance : Largest relative increase of the standardized error.

    Returns:
        accepted : Whether both criteria hold.
    """

    smaller = relative_bump(result, baseline) <= 1 - drop
    harmless = result["mse"] <= baseline["mse"] * (1 + tolerance)

    return smaller and harmless


#
# ----- Hooks
#
class DotStatistics:
    r"""Creates forward hooks reducing the output of each layer to a map and a dot score per channel.

    Arguments:
        layers : Layers to hook, by name.
        spots  : (Y, X) of the dot, then of control points where no dot is expected.
        mask   : Boolean mask of the sea at the surface (Y, X).
    """

    def __init__(
        self,
        layers: dict[str, nn.Module],
        spots: Sequence[Sequence[int]],
        mask: Tensor,
    ) -> None:
        self.spots = spots
        self.mask = mask
        self.maps, self.deltas, self.stds = {}, {}, {}
        self.handles = [m.register_forward_hook(self._hook(name)) for name, m in layers.items()]

    def _hook(self, name: str) -> Callable:
        r"""Create the hook of one layer.

        Arguments:
            name : Name of the layer.

        Returns:
            hook : Forward hook accumulating the statistics of the layer.
        """

        def hook(module: nn.Module, inputs: tuple, output: Tensor) -> None:
            r"""Reduce the output of the layer for a single day.

            Arguments:
                module : Hooked layer.
                inputs : Inputs of the layer.
                output : Output of the layer (1, C, [Z',] Y', X').
            """

            # Security
            assert len(output) == 1, "ERROR - The statistics are accumulated one day at a time."

            # The depth is averaged, the dot spanning the upper levels
            h = output.detach().float()[0]
            h = h.mean(dim=1) if h.dim() == 4 else h
            scale = self.mask.shape[-2] / h.shape[-2]

            # A coarse cell is sea when most of its pixels are
            sea = nn.functional.adaptive_avg_pool2d(self.mask[None].float(), h.shape[-2:])[0] > 0.5
            masks = [spot_masks(h.shape[-2:], s, scale, device=h.device) for s in self.spots]
            delta = torch.stack([bump(h, inner, ring) for inner, ring, _ in masks], dim=-1)

            self.maps[name] = self.maps.get(name, 0) + h
            self.deltas.setdefault(name, []).append(delta)
            self.stds.setdefault(name, []).append(h[:, sea].std(dim=-1))

        return hook

    def remove(self) -> None:
        r"""Remove the hooks."""

        for handle in self.handles:
            handle.remove()

    def summary(self, name: str) -> tuple[Tensor, Tensor, Tensor]:
        r"""Summarize the statistics of one layer over the days.

        Arguments:
            name : Name of the layer.

        Returns:
            delta  : Value at each point minus its ring, averaged over the days (C, P).
            score  : The same divided by the spatial standard deviation of the channel over the sea (C, P).
            series : Score at the dot of each day (D, C).
        """

        deltas, stds = torch.stack(self.deltas[name]), torch.stack(self.stds[name])
        scores = deltas / stds[..., None].clamp(min=1e-12)

        return deltas.mean(dim=0), scores.mean(dim=0), scores[..., 0]


@contextmanager
def ablate(
    layer: nn.Module,
    channels: Sequence[int] | None,
    mode: str,
    spot: Sequence[int] = SPOT,
    size: int = 256,
    ring: Sequence[float] = RING,
) -> Iterator[None]:
    r"""Replace channels of the output of a layer during the forward passes run inside the context.

    Arguments:
        layer    : Layer whose output is edited.
        channels : Channels to replace, every channel if None.
        mode     : 'zero' everywhere, or only inside the ring around the dot: 'gate' (zero) or 'ring' (ring mean).
        spot     : (Y, X) of the dot on the full grid.
        size     : Number of pixels Y of the full grid, giving the scale of the layer.
        ring     : Inner and outer radius of the ring [pixels].
    """

    # Security
    assert mode in ("zero", "gate", "ring"), f"ERROR - Unknown ablation mode {mode}."

    select = slice(None) if channels is None else list(channels)

    def hook(module: nn.Module, inputs: tuple, output: Tensor) -> Tensor:
        r"""Edit the output of the layer.

        Arguments:
            module : Hooked layer.
            inputs : Inputs of the layer.
            output : Output of the layer (B, C, [Z',] Y', X').

        Returns:
            output : Edited output, same shape.
        """

        if mode == "zero":
            output[:, select] = 0
            return output

        shape = output.shape[-2:]
        _, around, disk = spot_masks(shape, spot, size / shape[0], ring, device=output.device)

        # Indexing with a list copies the channels, which are written back once edited
        patch = output[:, select]
        fill = patch[..., around].mean(dim=-1, keepdim=True) if mode == "ring" else 0
        patch[..., disk] = fill
        output[:, select] = patch

        return output

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


#
# ----- Weights
#
def weight_anomalies(weight: Tensor) -> tuple[Tensor, Tensor]:
    r"""Measure how much each output channel of a convolution stands out by its largest weight and its norm.

    Arguments:
        weight : Weights of a convolution (C_o, C_i, *K).

    Returns:
        peak : Largest absolute weight of each channel over its median absolute weight (C_o,).
        norm : Norm of the weights of each channel over the median norm of the layer (C_o,).
    """

    rows = weight.detach().float().flatten(1)
    peak = rows.abs().amax(dim=1) / rows.abs().median(dim=1).values.clamp(min=1e-12)
    norm = rows.norm(dim=1) / rows.norm(dim=1).median().clamp(min=1e-12)

    return peak, norm


def flag_outliers(values: Tensor, threshold: float = 5.0) -> Tensor:
    r"""Flag the values far from the others, by the robust z-score of their logarithm.

    Arguments:
        values    : Positive values (N,).
        threshold : Smallest absolute z-score of an outlier.

    Returns:
        flags : Whether each value is an outlier (N,).
    """

    logs = values.clamp(min=1e-12).log()
    deviation = logs - logs.median()

    # The median absolute deviation is scaled to the standard deviation of a normal distribution
    spread = 1.4826 * deviation.abs().median().clamp(min=1e-6)

    return deviation.abs() / spread > threshold


def scale_channel(conv: nn.Module, channel: int, factor: float) -> None:
    r"""Rescale, in place, the weights and the bias producing one output channel of a convolution.

    Arguments:
        conv    : Convolution, with a weight (C_o, C_i, *K) and a bias (C_o,).
        channel : Output channel to rescale.
        factor  : Factor, 0 removing the channel.
    """

    conv.weight.data[channel] *= factor
    if conv.bias is not None:
        conv.bias.data[channel] *= factor


def project_direction(weight: Tensor, direction: Tensor, dim: int) -> Tensor:
    r"""Remove a direction of the channels from weights, with a rank-1 projection.

    Arguments:
        weight    : Weights (C_o, C_i, *K), or a bias (C_o,).
        direction : Direction to remove (C,), in the space of the channels of dim.
        dim       : Dimension of the channels, 0 for the outputs and 1 for the inputs.

    Returns:
        weight : Weights blind to the direction (dim=1) or never writing along it (dim=0), same shape.
    """

    unit = (direction / direction.norm()).to(weight)
    moved = weight.movedim(dim, -1)
    moved = moved - (moved @ unit)[..., None] * unit

    return moved.movedim(-1, dim)


def clip_outliers(weight: Tensor, factor: float) -> Tensor:
    r"""Clip the weights of each output channel to a multiple of its median absolute weight.

    Arguments:
        weight : Weights of a convolution (C_o, C_i, *K).
        factor : Largest absolute weight allowed, in medians of the channel.

    Returns:
        weight : Clipped weights, same shape.
    """

    limit = factor * weight.abs().flatten(1).median(dim=1).values
    limit = limit.reshape(-1, *(1,) * (weight.dim() - 1))

    return torch.maximum(torch.minimum(weight, limit), -limit)


def try_edit(
    models: Sequence[nn.Module],
    edit: Callable[[], None],
    measure: Callable[[], dict],
    criterion: Callable[[dict], bool],
) -> tuple[bool, dict]:
    r"""Apply an edit of the weights, measure it, and roll the weights back if it is rejected.

    Arguments:
        models    : Models whose weights the edit may change.
        edit      : Function editing the weights in place.
        measure   : Function evaluating the edited models.
        criterion : Function deciding from the evaluation if the edit is kept.

    Returns:
        accepted : Whether the edit was kept.
        result   : Evaluation of the edited models.
    """

    backups = [{k: v.clone() for k, v in model.state_dict().items()} for model in models]

    edit()
    result = measure()
    accepted = criterion(result)

    if not accepted:
        for model, backup in zip(models, backups, strict=True):
            model.load_state_dict(backup)

    return accepted, result


#
# ----- Solvers
#
def ridge(xtx: Tensor, xty: Tensor, alpha: float, prior: Tensor | None = None) -> Tensor:
    r"""Solve a ridge regression in closed form from its normal equations, shrinking towards prior weights.

    Arguments:
        xtx   : Gram matrix of the features X^T X (F, F), in float64.
        xty   : Product of the features and the targets X^T Y (F, T), in float64.
        alpha : Strength of the penalty, relative to the mean of the diagonal of the Gram matrix.
        prior : Weights towards which the solution shrinks (F, T), zero if None.

    Returns:
        weights : Weights minimizing |X W - Y|^2 + penalty |W - prior|^2 (F, T).
    """

    penalty = alpha * xtx.diagonal().mean()
    rhs = xty if prior is None else xty + penalty * prior.to(xty)
    eye = torch.eye(len(xtx), dtype=xtx.dtype, device=xtx.device)

    return torch.linalg.solve(xtx + penalty * eye, rhs)
