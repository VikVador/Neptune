r"""Step 3 of the weight-space analysis: linear probe of the small scales, from the latent cells to the patches they cover.

A ridge regression maps the latent vector of each cell to the high-pass part (the truth minus a Gaussian smoothing)
of the patch of the field it covers. Its R2 on held-out days is compared with the R2 of the decoder on the same
high-pass part: a probe far above the decoder means that the decoder loses information present in the latent."""

import dask
import json
import torch
import torch.nn.functional as F

from analysis import (
    FIELDS,
    RUNS,
    available_days,
    load_autoencoder,
    load_state,
    open_dataset,
    output_folder,
    parser,
    ridge,
    sea_mask,
    spread_days,
)
from torch import Tensor

# Penalties tried for the ridge, relative to the mean of the diagonal of the Gram matrix
ALPHAS = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def gaussian_smooth(field: Tensor, mask: Tensor, sigma: float) -> Tensor:
    r"""Smooth a field with a Gaussian kernel, counting only the sea.

    Arguments:
        field : Field (Y, X).
        mask  : Boolean mask of the sea (Y, X).
        sigma : Standard deviation of the kernel [pixels].

    Returns:
        smooth : Smoothed field (Y, X), zero on land.
    """

    radius = int(3 * sigma)
    kernel = torch.arange(-radius, radius + 1, dtype=field.dtype, device=field.device)
    kernel = torch.exp(-0.5 * (kernel / sigma) ** 2)
    kernel = kernel / kernel.sum()

    def blur(x: Tensor) -> Tensor:
        r"""Convolve with the kernel along both axes.

        Arguments:
            x : Field (Y, X).

        Returns:
            x : Blurred field (Y, X).
        """

        x = F.conv2d(x[None, None], kernel.view(1, 1, -1, 1), padding=(radius, 0))

        return F.conv2d(x, kernel.view(1, 1, 1, -1), padding=(0, radius))[0, 0]

    # The weights of the land are removed from the average
    weights = blur(mask.to(field.dtype)).clamp(min=1e-6)

    return blur(field * mask) / weights * mask


def highpass(field: Tensor, mask: Tensor, sigma: float) -> Tensor:
    r"""Keep the small scales of a field: the field minus its Gaussian smoothing.

    Arguments:
        field : Field (Y, X).
        mask  : Boolean mask of the sea (Y, X).
        sigma : Standard deviation of the kernel [pixels].

    Returns:
        small : Small scales of the field (Y, X), zero on land.
    """

    return (field - gaussian_smooth(field, mask, sigma)) * mask


def patches(field: Tensor, size: int) -> Tensor:
    r"""Cut a field into the patches covered by the latent cells.

    Arguments:
        field : Field (Y, X).
        size  : Side of a patch [pixels].

    Returns:
        patches : Patches (Y / size * X / size, size * size).
    """

    rows, columns = field.shape[0] // size, field.shape[1] // size

    return field.reshape(rows, size, columns, size).permute(0, 2, 1, 3).reshape(rows * columns, -1)


def cell_features(z: Tensor, neighbours: int) -> Tensor:
    r"""Build the features of each latent cell: its vector, those of its neighbours, and a constant.

    Arguments:
        z          : Latent grid of one level (C_z, Y', X').
        neighbours : Number of cells around each cell whose vectors are also given, 0 for the cell alone.

    Returns:
        features : Features (Y' * X', C_z * (2 * neighbours + 1)^2 + 1).
    """

    features = F.unfold(z[None].float(), 2 * neighbours + 1, padding=neighbours)[0].T

    return torch.cat([features, torch.ones_like(features[:, :1])], dim=1)


@torch.no_grad()
def main() -> None:
    r"""Fit the probes on training days, pick the penalty on days of 2020 and compare with the decoder on 2019."""

    args = parser(__doc__)
    args.add_argument("--count-test", type=int, default=8, help="Days of each held-out set.")
    args.add_argument(
        "--sigma", type=float, default=4.0, help="Smoothing of the high-pass [pixels]."
    )
    args.add_argument(
        "--neighbours", type=int, default=0, help="Latent cells read around each cell."
    )
    args.set_defaults(count=32)
    args = args.parse_args()

    group, device = args.group, args.device
    output = output_folder(args)

    dataset = open_dataset(group)
    available = available_days(dataset)
    days = {
        "fit": args.days or spread_days(available, "1998-01-01", "2017-12-31", args.count),
        "select": spread_days(available, "2020-01-01", "2020-12-31", args.count_test),
        "test": spread_days(available, "2019-01-01", "2019-12-31", args.count_test),
    }
    encoder, decoder = load_autoencoder(args.run or RUNS[group], device, args.models)
    mask = sea_mask(group, device)
    mask = mask if group == "ocean" else mask[:, None]

    fields = FIELDS[group]
    gram = {name: 0 for name in fields}
    cross = {name: 0 for name in fields}
    held = {split: {name: [] for name in fields} for split in ("select", "test")}

    for split, picked in days.items():
        for day in picked:
            x = load_state(dataset, group, day, device)
            z = encoder(x)
            x_pred = decoder(z).float()
            x, x_pred = (x, x_pred) if group == "ocean" else (x[:, :, None], x_pred[:, :, None])
            z = z if group == "ocean" else z[:, :, None]
            size, depth = x.shape[-1] // z.shape[-1], x.shape[2] // z.shape[2]

            for name, (c, level) in fields.items():
                sea = mask[0, level]
                cells = patches(sea, size).all(dim=1)
                features = cell_features(z[0, :, level // depth], args.neighbours)[cells].double()
                target = patches(highpass(x[0, c, level], sea, args.sigma), size)[cells].double()

                # The probe is fitted from its normal equations, the held-out days are kept whole
                if split == "fit":
                    gram[name] = gram[name] + features.T @ features
                    cross[name] = cross[name] + features.T @ target
                else:
                    decoded = patches(highpass(x_pred[0, c, level], sea, args.sigma), size)[cells]
                    held[split][name].append((features, target, decoded.double()))
            print(split, day, flush=True)

    def r2(prediction: Tensor, target: Tensor) -> float:
        r"""Compute the share of the energy of the small scales that a prediction explains.

        Arguments:
            prediction : Predicted small scales (N, P).
            target     : True small scales (N, P).

        Returns:
            r2 : One minus the squared error over the energy of the target.
        """

        return (1 - (prediction - target).square().sum() / target.square().sum()).item()

    summary = {"days": days, "sigma": args.sigma, "neighbours": args.neighbours, "fields": {}}
    print(f"\n{'field':20s} {'alpha':>8s} {'R2 probe':>9s} {'R2 decoder':>11s}")
    for name in fields:
        sets = {s: [torch.cat(parts) for parts in zip(*held[s][name], strict=True)] for s in held}
        scores = {}
        for alpha in ALPHAS:
            weights = ridge(gram[name], cross[name], alpha)
            scores[alpha] = (r2(sets["select"][0] @ weights, sets["select"][1]), weights)

        alpha = max(scores, key=lambda a: scores[a][0])
        features, target, decoded = sets["test"]
        summary["fields"][name] = entry = {
            "alpha": alpha,
            "r2_probe_select": scores[alpha][0],
            "r2_probe": r2(features @ scores[alpha][1], target),
            "r2_decoder": r2(decoded, target),
            "cells": len(target),
        }
        print(f"{name:20s} {alpha:8.0e} {entry['r2_probe']:9.3f} {entry['r2_decoder']:11.3f}")

    tag = f"-n{args.neighbours}" if args.neighbours else ""
    json.dump(summary, open(output / f"probe{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    dask.config.set(scheduler="synchronous")
    main()
