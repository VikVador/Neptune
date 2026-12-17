r"""Step 2 of the weight-space analysis: closed-form, gradient-free edits of the weights of the channels found in step 1.

Each edit is tuned on days of 2020 and verified on held-out days of 2019: it is kept only if the bump drops by at
least 50 % and the standardized error over the sea gets worse by at most 0.5 %, on both sets. The best kept edit is
saved as a new checkpoint in the output folder, the weights of PATH_MODELS being never touched."""

import dask
import json
import numpy as np
import torch
import torch.nn as nn

from analysis import (
    RUNS,
    ablate,
    accept,
    available_days,
    clip_outliers,
    evaluate,
    load_autoencoder,
    load_state,
    named_layers,
    open_dataset,
    output_folder,
    parser,
    project_direction,
    relative_bump,
    save_autoencoder,
    scale_channel,
    sea_mask,
    spread_days,
    try_edit,
)
from collections.abc import Callable
from functools import partial
from shaggy.layers import BoundaryConv
from torch import Tensor

# fmt: off
#
# ----- Strengths tried for each kind of edit
#
SCALES   = (0.0, 0.25, 0.5, 0.75)  # Factor of the weights producing a channel
CLIPS    = (2.0, 4.0, 8.0)         # Largest weight of a channel, in medians of its absolute weights
PROJECTS = (1.0, 0.5)              # Share of the direction of the dot removed from the weights
# fmt: on


def next_convolution(name: str, layers: dict[str, nn.Module]) -> str | None:
    r"""Find the convolution reading directly the output of a normalization.

    Arguments:
        name   : Name of the normalization.
        layers : Layers by name.

    Returns:
        name : Name of the convolution, or None if the channels are rearranged in between (encoder downsampling).
    """

    if name.endswith(".norm"):
        return f"{name[:-5]}.ffn.0"
    if name.endswith("out_norm"):
        return name.replace("out_norm", "out_proj")

    # A normalization of the ascent is followed by the convolution of the upsampling
    prefix, index = name.rsplit(".", 1)
    candidate = f"{prefix}.{int(index) + 1}.0" if index.isdigit() else ""

    return candidate if isinstance(layers.get(candidate), BoundaryConv) else None


def edit_scale(conv: nn.Module, channel: int, factor: float) -> Callable[[], None]:
    r"""Create the edit rescaling the weights producing one channel.

    Arguments:
        conv    : Convolution.
        channel : Output channel.
        factor  : Factor of its weights and bias.

    Returns:
        edit : Function applying the edit in place.
    """

    return lambda: scale_channel(conv, channel, factor)


def edit_clip(conv: nn.Module, channel: int, factor: float) -> Callable[[], None]:
    r"""Create the edit clipping the outlier weights of one channel.

    Arguments:
        conv    : Convolution.
        channel : Output channel.
        factor  : Largest absolute weight, in medians of the channel.

    Returns:
        edit : Function applying the edit in place.
    """

    def edit() -> None:
        r"""Clip the weights of the channel in place."""

        rows = slice(channel, channel + 1)
        conv.weight.data[rows] = clip_outliers(conv.weight.data[rows], factor)

    return edit


def edit_project(conv: nn.Module, direction: Tensor, dim: int, share: float) -> Callable[[], None]:
    r"""Create the edit removing the direction of the dot from the inputs or the outputs of a convolution.

    Arguments:
        conv      : Convolution.
        direction : Direction of the dot in the channels (C,).
        dim       : 1 to make the convolution blind to the direction, 0 to stop it from writing along it.
        share     : Share of the direction removed, 1 for the whole rank-1 projection.

    Returns:
        edit : Function applying the edit in place.
    """

    def edit() -> None:
        r"""Project the weights, and the bias on the side of the outputs, in place."""

        weight = conv.weight.data
        conv.weight.data = weight.lerp(project_direction(weight, direction, dim), share)
        if dim == 0 and conv.bias is not None:
            bias = conv.bias.data
            conv.bias.data = bias.lerp(project_direction(bias, direction, 0), share)

    return edit


def list_edits(
    scores: dict[str, np.ndarray],
    layers: dict[str, nn.Module],
    top_channels: int,
    top_layers: int,
) -> list[dict]:
    r"""List the edits to try, on the channels and the layers with the largest dot scores of step 1.

    Arguments:
        scores       : Table of step 1 (scores.npz), sorted by decreasing contrast.
        layers       : Layers by name.
        top_channels : Number of channels of convolutions edited.
        top_layers   : Number of layers whose direction of the dot is projected out.

    Returns:
        edits : Edits, each with its kind, layer, channel, strength and function.
    """

    names = [str(n) for n in scores["names"]]
    edits = []

    # Channels produced by a convolution, by decreasing contrast
    rows = [k for k, i in enumerate(scores["layer"]) if isinstance(layers[names[i]], BoundaryConv)]
    for k in rows[:top_channels]:
        name, channel = names[scores["layer"][k]], int(scores["channel"][k])
        conv = layers[name].conv
        site = {"layer": name, "channel": channel}
        edits += [
            {"kind": "scale", **site, "strength": s, "edit": edit_scale(conv, channel, s)}
            for s in SCALES
        ]
        edits += [
            {"kind": "clip", **site, "strength": s, "edit": edit_clip(conv, channel, s)}
            for s in CLIPS
        ]
        edits.append({"kind": "gate", **site, "strength": 0.0, "edit": None})

    # Layers ranked by the norm of their scores at the dot beyond the largest one at a control point
    strengths, directions = {}, {}
    for index, name in enumerate(names):
        mine = scores["layer"] == index
        order = np.argsort(scores["channel"][mine])
        norms = np.linalg.norm(scores["score"][mine], axis=0)
        strengths[name] = norms[0] - (norms[1:].max() if len(norms) > 1 else 0)
        directions[name] = torch.as_tensor(scores["delta"][mine][order, 0])

    for name in sorted(strengths, key=strengths.get, reverse=True):
        if isinstance(layers[name], BoundaryConv):
            target, dim = name, 0
        else:
            target, dim = next_convolution(name, layers), 1
        if target is None or target not in layers or top_layers == 0:
            continue

        top_layers -= 1
        kind = "project outputs" if dim == 0 else f"project inputs of {target}"
        conv = layers[target].conv
        edits += [
            {
                "kind": kind,
                "layer": name,
                "channel": -1,
                "strength": s,
                "edit": edit_project(conv, directions[name], dim, s),
            }
            for s in PROJECTS
        ]

    return edits


def main() -> None:
    r"""Try every edit on the tuning days, verify the kept ones on the held-out days, and save the best."""

    args = parser(__doc__)
    args.add_argument("--top-channels", type=int, default=8, help="Number of channels edited.")
    args.add_argument("--top-layers", type=int, default=6, help="Number of layers projected.")
    args.add_argument(
        "--drop", type=float, default=0.5, help="Smallest relative drop of the bump."
    )
    args.add_argument(
        "--tolerance", type=float, default=0.005, help="Largest increase of the error."
    )
    args = args.parse_args()

    group, spot, device = args.group, tuple(args.spot), args.device
    output = output_folder(args)
    run = args.run or RUNS[group]

    dataset = open_dataset(group)
    available = available_days(dataset)
    days = {
        "tune": args.days or spread_days(available, "2020-01-01", "2020-12-31", args.count),
        "verify": spread_days(available, "2019-01-01", "2019-12-31", args.count),
    }
    encoder, decoder = load_autoencoder(run, device, args.models)
    models = (encoder, decoder)
    layers = {**named_layers(encoder), **named_layers(decoder)}
    mask = sea_mask(group, device)
    edits = list_edits(
        dict(np.load(output / "scores.npz")), layers, args.top_channels, args.top_layers
    )
    print(f"{run}: {len(edits)} edits, days {days}", flush=True)

    states = {k: [load_state(dataset, group, day, device) for day in v] for k, v in days.items()}
    with torch.no_grad():
        latents = {k: [encoder(x) for x in v] for k, v in states.items()}
    original = [{k: v.clone() for k, v in model.state_dict().items()} for model in models]

    def measure(split: str, layer: str) -> dict:
        r"""Evaluate the current weights on the days of a set.

        Arguments:
            split : 'tune' or 'verify'.
            layer : Name of the edited layer, the stored latents being read when it is in the decoder.

        Returns:
            result : Evaluation of the autoencoder.
        """

        stored = latents[split] if layer.startswith("decoder") else None

        return evaluate(encoder, decoder, states[split], group, dataset, mask, spot, stored)

    baseline = {split: measure(split, "encoder") for split in days}
    for split, result in baseline.items():
        print(f"baseline {split}: mse {result['mse']:.4e}, bump {result['bump']}", flush=True)

    def criterion(split: str) -> Callable[[dict], bool]:
        r"""Create the acceptance test of a set of days.

        Arguments:
            split : 'tune' or 'verify'.

        Returns:
            criterion : Function deciding from an evaluation if the edit is kept.
        """

        return lambda result: accept(result, baseline[split], args.drop, args.tolerance)

    records = []
    print(f"\n{'kind':40s} {'layer':40s} {'ch':>4s} {'str':>5s} {'bump':>6s} {'mse':>7s}  verdict")
    for edit in edits:
        name = edit["layer"]
        record = {k: v for k, v in edit.items() if k != "edit"}

        # The gate is a reference only: it changes an activation near the dot, not a weight
        if edit["edit"] is None:
            with ablate(
                layers[name], [edit["channel"]], "gate", spot, states["tune"][0].shape[-2]
            ):
                results = {split: measure(split, name) for split in days}
            record["accepted"] = False
        else:
            kept, tune = try_edit(
                models, edit["edit"], partial(measure, "tune", name), criterion("tune")
            )
            results = {"tune": tune}
            if kept:
                results["verify"] = measure("verify", name)
                kept = criterion("verify")(results["verify"])
            record["accepted"] = kept

            # Every edit is tried alone, from the original weights
            for model, backup in zip(models, original, strict=True):
                model.load_state_dict(backup)

        for split, result in results.items():
            record[split] = {
                **result,
                "bump_ratio": relative_bump(result, baseline[split]),
                "mse_ratio": result["mse"] / baseline[split]["mse"],
            }
        records.append(record)

        last = record.get("verify", record["tune"])
        verdict = (
            "reference"
            if edit["edit"] is None
            else "KEPT"
            if record["accepted"]
            else "rolled back"
        )
        print(
            f"{edit['kind']:40s} {name:40s} {edit['channel']:4d} {edit['strength']:5.2f} "
            f"{last['bump_ratio']:6.2f} {last['mse_ratio']:7.4f}  {verdict}",
            flush=True,
        )

    json.dump(
        {"baseline": baseline, "days": days, "edits": records},
        open(output / "edits.json", "w"),
        indent=1,
    )

    # The kept edit with the smallest verified bump becomes a new checkpoint
    kept = [k for k, record in enumerate(records) if record["accepted"]]
    if not kept:
        print("\nNo edit passed both criteria on both sets of days: nothing saved.")
        return

    best = min(kept, key=lambda k: records[k]["verify"]["bump_ratio"])
    edits[best]["edit"]()
    save_autoencoder(encoder, decoder, run, output / "edited" / run)
    print(f"\nSaved {output / 'edited' / run}: {records[best]}")


if __name__ == "__main__":
    dask.config.set(scheduler="synchronous")
    main()
