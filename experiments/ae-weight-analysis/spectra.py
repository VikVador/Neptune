r"""Step 3 of the weight-space analysis: radially averaged power spectra of the truth, the reconstruction and the error.

The spectra are taken over a sea-only rectangle of the open basin, away from the dot, and give the wavelength below
which the reconstruction loses half of the true power."""

import dask
import json
import numpy as np
import torch

from analysis import (
    FIELDS,
    RUNS,
    available_days,
    load_autoencoder,
    load_state,
    open_dataset,
    output_folder,
    parser,
    sea_mask,
    spread_days,
)
from collections.abc import Sequence
from torch import Tensor

from neptune.data.weights import _mask_dataarray

# Largest rectangle (y0, y1, x0, x1) that is sea down to 81 m, cut on the west to leave the dot out
BOX = (48, 136, 184, 440)

# Length of a degree of latitude [km]
DEGREE = 111.2


def grid_spacing(box: Sequence[int]) -> tuple[float, float]:
    r"""Compute the spacing of the grid at the centre of a rectangle.

    Arguments:
        box : Rectangle (y0, y1, x0, x1) [pixels].

    Returns:
        dy : Spacing along the latitudes [km].
        dx : Spacing along the longitudes [km].
    """

    mask = _mask_dataarray()
    latitude, longitude = mask.latitude.values, mask.longitude.values
    centre = np.deg2rad(latitude[(box[0] + box[1]) // 2])
    dy = DEGREE * float(latitude[1] - latitude[0])
    dx = DEGREE * float(longitude[1] - longitude[0]) * float(np.cos(centre))

    return dy, dx


def radial_spectrum(field: Tensor, spacing: Sequence[float] = (1.0, 1.0)) -> tuple[Tensor, Tensor]:
    r"""Compute the power spectrum of a field summed over rings of wavenumber, after a Hann taper.

    Arguments:
        field   : Field (..., H, W).
        spacing : Spacing of the grid along H and W, e.g. [km].

    Returns:
        k     : Wavenumber at the centre of each ring (N,), in cycles per unit of spacing.
        power : Power in each ring (..., N), up to the smallest Nyquist wavenumber.
    """

    height, width = field.shape[-2:]
    field = field.double() - field.double().mean(dim=(-2, -1), keepdim=True)
    taper = torch.hann_window(height, periodic=False, dtype=torch.float64, device=field.device)[
        :, None
    ] * torch.hann_window(width, periodic=False, dtype=torch.float64, device=field.device)
    power = torch.fft.fft2(field * taper).abs().square()

    # The rings have the width of the coarsest spectral resolution of the two axes
    ky = torch.fft.fftfreq(height, spacing[0], dtype=torch.float64, device=field.device)
    kx = torch.fft.fftfreq(width, spacing[1], dtype=torch.float64, device=field.device)
    step = max(1 / (height * spacing[0]), 1 / (width * spacing[1]))
    rings = int(min(0.5 / spacing[0], 0.5 / spacing[1]) / step)
    index = torch.hypot(ky[:, None], kx[None, :]).div(step).round().long().clamp(max=rings + 1)

    total = torch.zeros(*field.shape[:-2], rings + 2, dtype=torch.float64, device=field.device)
    total.index_add_(-1, index.flatten(), power.flatten(-2))

    return torch.arange(1, rings + 1, device=field.device) * step, total[..., 1 : rings + 1]


def crossing_wavelength(k: np.ndarray, ratio: np.ndarray, below: bool = True) -> float:
    r"""Find the largest wavelength at which a ratio of spectra crosses one half.

    Arguments:
        k     : Wavenumbers, increasing (N,).
        ratio : Ratio of two spectra at each wavenumber (N,).
        below : Whether the crossing is the ratio falling below one half, or rising above it.

    Returns:
        wavelength : Wavelength 1 / k of the first crossing, NaN if the ratio never crosses.
    """

    crossed = ratio < 0.5 if below else ratio > 0.5

    return float(1 / k[np.argmax(crossed)]) if crossed.any() else float("nan")


@torch.no_grad()
def main() -> None:
    r"""Average the spectra of each field over the days and print the wavelengths where half of the power is lost."""

    args = parser(__doc__)
    args.add_argument("--box", type=int, nargs=4, default=BOX, help="Rectangle (y0, y1, x0, x1).")
    args.set_defaults(count=24)
    args = args.parse_args()

    group, device = args.group, args.device
    output = output_folder(args)
    y0, y1, x0, x1 = args.box
    spacing = grid_spacing(args.box)

    dataset = open_dataset(group)
    days = args.days or spread_days(
        available_days(dataset), "2018-01-01", "2020-12-31", args.count
    )
    encoder, decoder = load_autoencoder(args.run or RUNS[group], device, args.models)
    mask = sea_mask(group, device)
    mask = mask if group == "ocean" else mask[:, None]

    # Security
    for name, (_, z) in FIELDS[group].items():
        assert mask[0, z, y0:y1, x0:x1].all(), f"ERROR - The rectangle holds land for {name}."

    spectra = {}
    for day in days:
        x = load_state(dataset, group, day, device)
        x_pred = decoder(encoder(x)).float()
        x, x_pred = (x, x_pred) if group == "ocean" else (x[:, :, None], x_pred[:, :, None])

        for name, (c, z) in FIELDS[group].items():
            truth, pred = x[0, c, z, y0:y1, x0:x1], x_pred[0, c, z, y0:y1, x0:x1]
            k, power = radial_spectrum(torch.stack([truth, pred, pred - truth]), spacing)
            spectra[name] = spectra.get(name, 0) + power.cpu()
        print(day, flush=True)

    k = k.cpu().numpy()
    summary = {"days": days, "box": list(args.box), "spacing_km": spacing, "fields": {}}
    print(f"\n{'field':20s} {'power lost':>12s} {'error above':>12s} {'kept < 20 km':>13s}")
    for name, power in spectra.items():
        truth, pred, error = (power / len(days)).numpy()
        small = 1 / k < 20
        summary["fields"][name] = entry = {
            "half_power_wavelength_km": crossing_wavelength(k, pred / truth),
            "half_error_wavelength_km": crossing_wavelength(k, error / truth, below=False),
            "power_kept_below_20km": float(pred[small].sum() / truth[small].sum()),
            "error_share_below_20km": float(error[small].sum() / error.sum()),
        }
        print(
            f"{name:20s} {entry['half_power_wavelength_km']:9.1f} km "
            f"{entry['half_error_wavelength_km']:9.1f} km {entry['power_kept_below_20km']:12.1%}"
        )

    np.savez(
        output / "spectra.npz",
        k=k,
        wavelength_km=1 / k,
        fields=np.array(list(spectra)),
        power=np.stack([(p / len(days)).numpy() for p in spectra.values()]),
    )
    json.dump(summary, open(output / "spectra.json", "w"), indent=1)


if __name__ == "__main__":
    dask.config.set(scheduler="synchronous")
    main()
