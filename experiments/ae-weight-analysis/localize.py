r"""Step 1 of the weight-space analysis: localize the channels carrying the dot of an autoencoder.

Static scan of the weights and of the components that can make the network aware of its position, dot score of every
channel of every layer, then ablations of the best channels, of each whole layer and of each input variable."""

import dask
import json
import numpy as np
import torch
import torch.nn as nn

from analysis import (
    RUNS,
    DotStatistics,
    ablate,
    available_days,
    evaluate,
    flag_outliers,
    load_autoencoder,
    load_state,
    named_layers,
    open_dataset,
    output_folder,
    parser,
    relative_bump,
    sea_mask,
    spot_masks,
    spread_days,
    weight_anomalies,
)
from collections.abc import Sequence
from shaggy.layers import BoundaryConv
from torch import Tensor

from neptune.data.dataset import NeptuneDataset
from neptune.model.decoders import Decoder
from neptune.model.encoders import GROUPS, Encoder

# Offsets (Y, X) of the control points from the dot, multiples of the stride to keep the same place in a latent cell
CONTROLS = [(0, 40), (0, 80), (0, 120), (0, 160), (-24, 80), (24, 80), (-24, 160), (24, 160)]

# Radius around the dot inside which an input variable is zeroed [pixels]
RADIUS_INPUT = 64.0


def control_spots(spot: Sequence[int], mask: Tensor) -> list[tuple[int, int]]:
    r"""Pick the control points whose surroundings are open sea, as the dot.

    Arguments:
        spot : (Y, X) of the dot.
        mask : Boolean mask of the columns that are sea at every level (Y, X).

    Returns:
        spots : (Y, X) of the control points.
    """

    spots = []
    for dy, dx in CONTROLS:
        y, x = spot[0] + dy, spot[1] + dx
        if not (16 <= y < mask.shape[0] - 16 and 16 <= x < mask.shape[1] - 16):
            continue

        inner, ring, disk = spot_masks(mask.shape, (y, x), device=mask.device)
        if mask[inner | ring | disk].all():
            spots.append((y, x))

    return spots


def scan_weights(layers: dict[str, nn.Module]) -> list[dict]:
    r"""Scan the weights of every convolution for output channels that stand out.

    Arguments:
        layers : Layers by name.

    Returns:
        rows : For each convolution, its shape and its outlier channels with their peak and norm ratios.
    """

    rows = []
    for name, layer in layers.items():
        if not isinstance(layer, BoundaryConv):
            continue

        peak, norm = weight_anomalies(layer.conv.weight)
        flags = flag_outliers(peak) | flag_outliers(norm)
        rows.append({
            "layer": name,
            "shape": list(layer.conv.weight.shape),
            "peak_median": peak.median().item(),
            "peak_max": peak.max().item(),
            "norm_min": norm.min().item(),
            "norm_max": norm.max().item(),
            "outliers": [
                {"channel": c, "peak": peak[c].item(), "norm": norm[c].item()}
                for c in flags.nonzero().flatten().tolist()
            ],
        })

    return rows


def scan_location(encoder: Encoder, layers: dict[str, nn.Module]) -> dict:
    r"""List what can make the network aware of its position: the paddings and the mesh given to the encoder.

    Arguments:
        encoder : Encoder, whose first convolution reads the states and the sin/cos mesh.
        layers  : Layers by name.

    Returns:
        report : Padding of the convolutions, and share of the first weights reading the mesh.
    """

    convs = {name: m for name, m in layers.items() if isinstance(m, BoundaryConv)}
    paddings = {str((tuple(m.conv.padding), tuple(m.boundaries))) for m in convs.values()}

    # The states come first in the input of the encoder, then the mesh
    weight = encoder.encoder.in_proj.conv.weight.detach().float()
    states = len(GROUPS[encoder.group][0])
    share = weight[:, states:].square().sum() / weight.square().sum()

    return {
        "convolutions": len(convs),
        "kernels": sorted({str(tuple(m.conv.kernel_size)) for m in convs.values()}),
        "paddings (zeros, other boundaries)": sorted(paddings),
        "mesh_channels": weight.shape[1] - states,
        "mesh_share_of_first_weights": share.item(),
        "mesh_norm_per_channel": weight[:, states:].flatten(2).norm(dim=(0, 2)).tolist(),
        "state_norm_per_channel": weight[:, :states].flatten(2).norm(dim=(0, 2)).tolist(),
    }


@torch.no_grad()
def collect_scores(
    encoder: Encoder,
    decoder: Decoder,
    layers: dict[str, nn.Module],
    states: Sequence[Tensor],
    spots: Sequence[Sequence[int]],
    mask: Tensor,
) -> tuple[DotStatistics, list[Tensor]]:
    r"""Run the autoencoder on each day with the hooks reducing the output of every layer.

    Arguments:
        encoder : Encoder.
        decoder : Decoder.
        layers  : Layers of both models, by name.
        states  : Standardized states of each day (1, C, [Z,] Y, X).
        spots   : (Y, X) of the dot, then of the control points.
        mask    : Boolean mask of the sea at the surface (Y, X).

    Returns:
        statistics : Statistics of every layer.
        latents    : Latents of each day.
    """

    statistics = DotStatistics(layers, spots, mask)
    latents = []
    for x in states:
        latents.append(encoder(x))
        decoder(latents[-1])
    statistics.remove()

    return statistics, latents


def rank_channels(statistics: DotStatistics, names: Sequence[str]) -> dict[str, np.ndarray]:
    r"""Rank every channel of every layer by its score at the dot, beyond its largest score at a control point.

    Arguments:
        statistics : Statistics of every layer.
        names      : Names of the layers.

    Returns:
        table : Layer index, channel, deltas (N, P), scores (N, P), daily scores at the dot (N, D) and contrast
                (N,) of every channel, sorted by decreasing contrast.
    """

    columns = {"layer": [], "channel": [], "delta": [], "score": [], "series": []}
    for index, name in enumerate(names):
        delta, score, series = statistics.summary(name)
        columns["layer"].append(torch.full((len(delta),), index))
        columns["channel"].append(torch.arange(len(delta)))
        columns["delta"].append(delta.cpu())
        columns["score"].append(score.cpu())
        columns["series"].append(series.T.cpu())

    table = {key: torch.cat(values).numpy() for key, values in columns.items()}
    score = np.abs(table["score"])
    table["contrast"] = score[:, 0] - (score[:, 1:].max(axis=1) if score.shape[1] > 1 else 0)
    order = np.argsort(-table["contrast"])

    return {key: values[order] for key, values in table.items()}


def zero_input(x: Tensor, select: tuple, spot: Sequence[int]) -> Tensor:
    r"""Zero a part of the channels or levels of a state around the dot, with a smooth edge.

    Arguments:
        x      : Standardized state (1, C, [Z,] Y, X).
        select : Index of the channels and levels to zero.
        spot   : (Y, X) of the dot.

    Returns:
        x : Edited copy of the state.
    """

    yy, xx = torch.meshgrid(
        torch.arange(x.shape[-2], device=x.device),
        torch.arange(x.shape[-1], device=x.device),
        indexing="ij",
    )
    r = torch.hypot((yy - spot[0]).float(), (xx - spot[1]).float())
    x = x.clone()
    x[select] = x[select] * (1 - torch.sigmoid((RADIUS_INPUT - r) / 1.5))

    return x


def ablate_inputs(
    encoder: Encoder,
    decoder: Decoder,
    states: Sequence[Tensor],
    dataset: NeptuneDataset,
    mask: Tensor,
    spot: Sequence[int],
) -> dict[str, dict]:
    r"""Measure the bump once each input variable, or each band of levels, is zeroed around the dot.

    Arguments:
        encoder : Encoder.
        decoder : Decoder.
        states  : Standardized states of each day (1, C, [Z,] Y, X).
        dataset : Dataset holding the statistics.
        mask    : Boolean mask of the sea (1, [Z,] Y, X).
        spot    : (Y, X) of the dot.

    Returns:
        results : Evaluation of each edited input, by name.
    """

    group = encoder.group
    selections = {f"variable {v}": (slice(None), c) for c, v in enumerate(GROUPS[group][0])}
    if group == "ocean":
        levels = states[0].shape[2]
        for z in range(0, levels, levels // 4):
            band = slice(z, z + levels // 4)
            selections[f"levels {band.start}-{band.stop - 1}"] = (slice(None), slice(None), band)

    results = {}
    for name, select in selections.items():
        edited = [zero_input(x, select, spot) for x in states]
        results[name] = evaluate(encoder, decoder, edited, group, dataset, mask, spot)

        # The error is measured against the edited input, only the bump is compared
        del results[name]["mse"]

    return results


def main() -> None:
    r"""Scan the weights, score every channel, then ablate the best channels, the layers and the inputs."""

    args = parser(__doc__)
    args.add_argument("--top", type=int, default=32, help="Number of channels ablated.")
    args.add_argument(
        "--skip-layers", action="store_true", help="Skip the ablation of each layer."
    )
    args = args.parse_args()

    group, spot, device = args.group, tuple(args.spot), args.device
    output = output_folder(args)
    run = args.run or RUNS[group]

    dataset = open_dataset(group)
    days = args.days or spread_days(
        available_days(dataset), "2020-01-01", "2020-12-31", args.count
    )
    encoder, decoder = load_autoencoder(run, device, args.models)
    layers = {**named_layers(encoder), **named_layers(decoder)}
    names = list(layers)
    print(f"{run}: {len(names)} layers, days {days}", flush=True)

    # Static scans of the weights
    weights = {"location": scan_location(encoder, layers), "convolutions": scan_weights(layers)}
    json.dump(weights, open(output / "weights.json", "w"), indent=1)
    print(json.dumps(weights["location"], indent=1))
    print(f"{'convolution':48s} {'peak max':>9s} {'norm min':>9s} {'norm max':>9s}  outliers")
    for row in weights["convolutions"]:
        channels = [o["channel"] for o in row["outliers"]]
        print(
            f"{row['layer']:48s} {row['peak_max']:9.1f} {row['norm_min']:9.2f} "
            f"{row['norm_max']:9.2f}  {channels}"
        )

    # Dot score of every channel
    mask = sea_mask(group, device)
    column = mask[0].all(dim=0) if group == "ocean" else mask[0]
    spots = [spot, *control_spots(spot, column)]
    states = [load_state(dataset, group, day, device) for day in days]
    statistics, latents = collect_scores(encoder, decoder, layers, states, spots, column)
    table = rank_channels(statistics, names)

    top = range(min(args.top, len(table["layer"])))
    maps = {
        f"map_{k}": (statistics.maps[names[table["layer"][k]]][table["channel"][k]] / len(days))
        .cpu()
        .numpy()
        for k in top
    }
    np.savez(output / "scores.npz", names=np.array(names), spots=np.array(spots), **table, **maps)

    print(
        f"\n{len(spots) - 1} control points. Largest |score| of each layer, in the order of the network:"
    )
    for index, name in enumerate(names):
        rows = table["layer"] == index
        score = np.abs(table["score"][rows])
        controls = score[:, 1:].max() if len(spots) > 1 else float("nan")
        print(f"{name:48s} dot {score[:, 0].max():7.2f}   controls {controls:7.2f}")

    # Ablations, the decoder alone reading the stored latents when only it is edited
    baseline = evaluate(encoder, decoder, states, group, dataset, mask, spot)
    print(f"\nbaseline: mse {baseline['mse']:.4e}, bump {baseline['bump']}", flush=True)

    def measure(name: str, channels: Sequence[int] | None, mode: str) -> dict:
        r"""Evaluate the autoencoder with channels of a layer replaced.

        Arguments:
            name     : Name of the layer.
            channels : Channels to replace, every channel if None.
            mode     : Mode of the ablation.

        Returns:
            result : Evaluation, with the bump and the error relative to the baseline.
        """

        stored = latents if name.startswith("decoder") else None
        with ablate(layers[name], channels, mode, spot, states[0].shape[-2]):
            result = evaluate(encoder, decoder, states, group, dataset, mask, spot, stored)
        result["bump_ratio"] = relative_bump(result, baseline)
        result["mse_ratio"] = result["mse"] / baseline["mse"]

        return result

    ablations = {"baseline": baseline, "days": days, "channels": [], "layers": [], "inputs": {}}
    print(f"\n{'layer':48s} {'ch':>4s} {'score':>7s} {'mode':>5s} {'bump':>6s} {'mse':>7s}")
    for k in top:
        name, channel = names[table["layer"][k]], int(table["channel"][k])
        for mode in ("zero", "ring"):
            result = measure(name, [channel], mode)
            entry = {"layer": name, "channel": channel, "mode": mode, **result}
            entry["score"] = float(table["score"][k, 0])
            ablations["channels"].append(entry)
            print(
                f"{name:48s} {channel:4d} {entry['score']:7.2f} {mode:>5s} "
                f"{result['bump_ratio']:6.2f} {result['mse_ratio']:7.3f}",
                flush=True,
            )

    if not args.skip_layers:
        print("\nEvery channel of a layer set to its ring mean inside the ring:")
        for name in names:
            result = measure(name, None, "ring")
            ablations["layers"].append({"layer": name, **result})
            print(f"{name:48s} {result['bump_ratio']:6.2f} {result['mse_ratio']:7.3f}", flush=True)

    print(f"\nInput zeroed within {RADIUS_INPUT:.0f} px of the dot:")
    ablations["inputs"] = ablate_inputs(encoder, decoder, states, dataset, mask, spot)
    for name, result in ablations["inputs"].items():
        print(f"{name:24s} bump ratio {relative_bump(result, baseline):6.2f}")

    json.dump(ablations, open(output / "ablations.json", "w"), indent=1)


if __name__ == "__main__":
    dask.config.set(scheduler="synchronous")
    main()
