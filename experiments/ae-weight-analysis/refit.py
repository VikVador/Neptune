r"""Step 4 of the weight-space analysis: closed-form ridge refit of the last convolution of the decoder.

The inputs of the last convolution (after the last normalization) and the standardized targets are collected on sea
points of training days, a ridge shrinking towards the current weights is solved for every output channel, and the
refitted decoder is saved as a new checkpoint if it lowers the error on the held-out days of 2019."""

import dask
import itertools
import json
import torch
import torch.nn.functional as F

from analysis import (
    RUNS,
    available_days,
    evaluate,
    load_autoencoder,
    load_state,
    open_dataset,
    output_folder,
    parser,
    relative_bump,
    ridge,
    save_autoencoder,
    sea_mask,
    spread_days,
    try_edit,
)
from collections.abc import Sequence
from torch import Tensor

from neptune.model.encoders import GROUPS

# Penalties tried for the ridge, relative to the mean of the diagonal of the Gram matrix
ALPHAS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)

# Number of points whose features are built at once
CHUNK = 50_000


def unfold_features(h: Tensor, index: Tensor, kernel: Sequence[int]) -> Tensor:
    r"""Gather the inputs seen by a zero-padded convolution at given points, in the order of its flattened weights.

    Arguments:
        h      : Input of the convolution (C, *S).
        index  : Coordinates of the points (N, len(S)).
        kernel : Kernel size of the convolution along each axis, odd.

    Returns:
        features : Inputs of each point (N, C * prod(kernel)).
    """

    padding = [k // 2 for k in reversed(kernel) for _ in range(2)]
    padded = F.pad(h, padding)

    taps = [
        padded[(slice(None), *(index[:, a] + o for a, o in enumerate(offsets)))]
        for offsets in itertools.product(*(range(k) for k in kernel))
    ]

    return torch.stack(taps, dim=-1).permute(1, 0, 2).flatten(1)


def set_weights(conv: torch.nn.Module, weights: Tensor) -> None:
    r"""Write the solution of a regression into a convolution, in place.

    Arguments:
        conv    : Convolution, with a weight (C_o, C_i, *K) and a bias (C_o,).
        weights : Weights of the regression (C_i * prod(K) + 1, C_o), the bias last.
    """

    conv.weight.data = weights[:-1].T.reshape(conv.weight.shape).to(conv.weight)
    conv.bias.data = weights[-1].to(conv.bias)


def get_weights(conv: torch.nn.Module) -> Tensor:
    r"""Read the weights of a convolution as those of a regression.

    Arguments:
        conv : Convolution, with a weight (C_o, C_i, *K) and a bias (C_o,).

    Returns:
        weights : Weights of the regression (C_i * prod(K) + 1, C_o), the bias last, in float64.
    """

    return torch.cat([conv.weight.data.flatten(1).T, conv.bias.data[None]]).double()


@torch.no_grad()
def main() -> None:
    r"""Accumulate the normal equations on training days, pick the penalty on 2020 and verify on 2019."""

    args = parser(__doc__)
    args.add_argument("--count-test", type=int, default=4, help="Days of each held-out set.")
    args.add_argument("--points", type=int, default=200_000, help="Sea points sampled per day.")
    args.set_defaults(count=24)
    args = args.parse_args()

    group, spot, device = args.group, tuple(args.spot), args.device
    output = output_folder(args)
    run = args.run or RUNS[group]

    dataset = open_dataset(group)
    available = available_days(dataset)
    days = {
        "fit": args.days or spread_days(available, "1998-01-01", "2017-12-31", args.count),
        "tune": spread_days(available, "2020-01-01", "2020-12-31", args.count_test),
        "verify": spread_days(available, "2019-01-01", "2019-12-31", args.count_test),
    }
    encoder, decoder = load_autoencoder(run, device, args.models)
    conv = decoder.decoder.out_proj.conv
    mask = sea_mask(group, device)
    sea = mask[0].nonzero()

    # Security
    assert not decoder.decoder.out_proj.boundaries, (
        "ERROR - The refit expects a zero-padded convolution."
    )
    assert conv.out_channels == len(GROUPS[group][0]), (
        "ERROR - The refit expects a patch size of 1."
    )

    # The input of the last convolution is the output of the last normalization
    seen = {}
    handle = decoder.decoder.out_norm.register_forward_hook(
        lambda module, inputs, result: seen.update(h=result)
    )
    generator = torch.Generator(device=device).manual_seed(0)
    gram, cross = 0, 0
    for day in days["fit"]:
        x = load_state(dataset, group, day, device)
        decoder(encoder(x))
        picked = sea[torch.randint(len(sea), (args.points,), generator=generator, device=device)]

        for index in picked.split(CHUNK):
            features = unfold_features(seen["h"][0].float(), index, conv.kernel_size).double()
            features = torch.cat([features, torch.ones_like(features[:, :1])], dim=1)
            target = x[0][(slice(None), *index.T)].T.double()
            gram = gram + features.T @ features
            cross = cross + features.T @ target
        print("fit", day, flush=True)
    handle.remove()

    states = {
        s: [load_state(dataset, group, day, device) for day in days[s]] for s in ("tune", "verify")
    }
    latents = {s: [encoder(x) for x in v] for s, v in states.items()}

    def measure(split: str) -> dict:
        r"""Evaluate the current decoder on the days of a set.

        Arguments:
            split : 'tune' or 'verify'.

        Returns:
            result : Evaluation of the autoencoder.
        """

        return evaluate(
            encoder, decoder, states[split], group, dataset, mask, spot, latents[split]
        )

    baseline = {split: measure(split) for split in states}
    prior = get_weights(conv)
    records = {}
    print(f"\n{'alpha':>8s} {'mse ratio':>10s} {'bump ratio':>11s}   (days of 2020)")
    for alpha in ALPHAS:
        set_weights(conv, ridge(gram, cross, alpha, prior))
        records[alpha] = result = measure("tune")
        result["mse_ratio"] = result["mse"] / baseline["tune"]["mse"]
        result["bump_ratio"] = relative_bump(result, baseline["tune"])
        print(f"{alpha:8.0e} {result['mse_ratio']:10.4f} {result['bump_ratio']:11.2f}", flush=True)
    set_weights(conv, prior)

    # The best penalty is kept only if it also lowers the error on the held-out days
    best = min(records, key=lambda a: records[a]["mse"])
    kept, verify = try_edit(
        (decoder,),
        lambda: set_weights(conv, ridge(gram, cross, best, prior)),
        lambda: measure("verify"),
        lambda result: result["mse"] < baseline["verify"]["mse"],
    )
    verify["mse_ratio"] = verify["mse"] / baseline["verify"]["mse"]
    verify["bump_ratio"] = relative_bump(verify, baseline["verify"])
    print(
        f"\nalpha {best:.0e} on the days of 2019: mse ratio {verify['mse_ratio']:.4f}, "
        f"bump ratio {verify['bump_ratio']:.2f} -> {'KEPT' if kept else 'rolled back'}"
    )

    summary = {
        "days": days,
        "baseline": baseline,
        "tune": records,
        "alpha": best,
        "verify": verify,
    }
    summary["accepted"] = kept
    json.dump(summary, open(output / "refit.json", "w"), indent=1)
    if kept:
        save_autoencoder(encoder, decoder, run, output / "refit" / run)
        print(f"Saved {output / 'refit' / run}")


if __name__ == "__main__":
    dask.config.set(scheduler="synchronous")
    main()
