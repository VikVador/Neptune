r"""Latent forecaster, a processor rolled out in the latent space whose forecasts are decoded into states each day."""

__all__ = [
    "LatentForecaster",
    "Restandardized",
    "load_decoder",
    "rollout",
]

import numpy as np
import torch
import torch.nn as nn
import xarray as xr

from collections.abc import Iterator
from shaggy.tools import load, load_config
from torch import Tensor

from neptune.config import PATH_LATENTS, PATH_MODELS
from neptune.data.latents import LatentDataset, _encode_date
from neptune.data.weights import get_weights_mask
from neptune.model.decoders import Decoder
from neptune.model.processor import Processor


@torch.no_grad()
def rollout(
    processor: nn.Module,
    decoder_surface: nn.Module,
    decoder_ocean: nn.Module,
    z_inp_s: Tensor,
    z_inp_o: Tensor,
    z_f: Tensor,
    dates: Tensor,
    members: int,
    chunk: int,
) -> Iterator[tuple[int, Tensor, Tensor]]:
    r"""Forecast autoregressively an ensemble in the latent space by chunks of members, decoding each forecasted day.

    Arguments:
        processor       : Latent processor in evaluation mode.
        decoder_surface : Surface decoder in evaluation mode.
        decoder_ocean   : Ocean decoder in evaluation mode.
        z_inp_s         : Previous standardized surface latents, oldest first (N, C_s, Y', X').
        z_inp_o         : Previous standardized ocean latents, oldest first (N, C_o, Z', Y', X').
        z_f             : Standardized ERA5 latents of each forecasted day (K, C_f, Y', X').
        dates           : Encoded date of each forecasted day (K, 2).
        members         : Number of ensemble members E.
        chunk           : Number of members forecasted at once.

    Returns:
        k   : Index of the forecasted day.
        x_s : Forecasted surface states of the members of the chunk, standardized (chunk, C_s, Y, X).
        x_o : Forecasted ocean states of the members of the chunk, standardized (chunk, C_o, Z, Y, X).
    """

    device = z_inp_s.device

    for e in range(0, members, chunk):
        size = min(chunk, members - e)
        z_s, z_o = z_inp_s.expand(size, *z_inp_s.shape), z_inp_o.expand(size, *z_inp_o.shape)

        for k in range(len(z_f)):
            # Each member is a sample of its own, so that it draws its own noise
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                y_s, y_o = processor(
                    z_s, z_o, z_f[k].expand(size, *z_f.shape[1:]), dates[k].expand(size, -1)
                )
                y_s, y_o = y_s[:, 0].float(), y_o[:, 0].float()
                x_s, x_o = decoder_surface(y_s), decoder_ocean(y_o)

            yield k, x_s.float(), x_o.float()

            # The window slides by one day in the latent space: the oldest latent goes out, the forecast comes in
            z_s, z_o = (
                torch.cat([z_s[:, 1:], y_s[:, None]], dim=1),
                torch.cat([z_o[:, 1:], y_o[:, None]], dim=1),
            )


class Restandardized(nn.Module):
    r"""Creates a decoder reading latents standardized otherwise than the latents it was trained with.

    Arguments:
        decoder : Decoder of a group.
        scale   : Ratio of the standard deviations, given over the decoder's, of each latent channel (C_z, [1,] 1, 1).
        shift   : Difference of the means, given minus the decoder's, over the decoder's std (C_z, [1,] 1, 1).
    """

    def __init__(self, decoder: Decoder, scale: Tensor, shift: Tensor) -> None:
        super().__init__()

        self.decoder = decoder
        self.shape = decoder.shape
        self.register_buffer("scale", scale)
        self.register_buffer("shift", shift)

    def forward(self, z: Tensor) -> Tensor:
        r"""Decode latents after moving them to the standardization of the decoder.

        Arguments:
            z : Latent grids, standardized as the given latents (B, C_z, [Z',] Y', X').

        Returns:
            x : Standardized states (B, C, [Z,] Y, X).
        """

        return self.decoder(z * self.scale + self.shift)


def load_decoder(run: str, group: str, device: str) -> nn.Module:
    r"""Load the best decoder of a run, trained alone or in an autoencoder, reading the latents of PATH_LATENTS.

    Arguments:
        run    : Run of the decoder or of the autoencoder in PATH_MODELS.
        group  : Group of variables, 'surface' or 'ocean'.
        device : Target device.

    Returns:
        decoder : Decoder in evaluation mode, moving the latents to its own standardization when it differs.
    """

    folder = (
        PATH_MODELS / run / "decoder"
        if (PATH_MODELS / run / "decoder").exists()
        else PATH_MODELS / run
    )
    decoder = load(folder / "best-validation", Decoder, device=device).eval()

    # Once the latents are re-encoded, a decoder keeps the standardization of its training next to it
    path = PATH_MODELS / run / "statistics-decoder.zarr"
    if not path.exists():
        return decoder

    mean, std = xr.open_zarr(PATH_LATENTS / group / "statistics.zarr")[group].values
    mean_decoder, std_decoder = xr.open_zarr(path)[group].values
    shape = (-1,) + (1,) * len(decoder.shape)
    scale = torch.as_tensor(std / std_decoder).view(shape)
    shift = torch.as_tensor((mean - mean_decoder) / std_decoder).view(shape)

    return Restandardized(decoder, scale, shift).to(device).eval()


class LatentForecaster(nn.Module):
    r"""Creates a forecaster rolling a latent processor out in the latent space and decoding each forecasted day.

    Arguments:
        name  : Runs of the processor, of the surface decoder and of the ocean decoder (or their autoencoders) in
                PATH_MODELS, joined by '+', whose best-validation weights are used.
        split : Split of the latents, 'validation' or 'test'.
    """

    def __init__(self, name: str, split: str) -> None:
        super().__init__()

        # Security
        runs = name.split("+")
        assert len(runs) == 3, (
            f"ERROR - name must join the processor and the two decoders with '+', got {name}."
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        path = PATH_MODELS / runs[0] / "best-validation"
        self.processor = load(path, Processor, device=device).eval()
        self.decoder_surface = load_decoder(runs[1], "surface", device)
        self.decoder_ocean = load_decoder(runs[2], "ocean", device)
        self.input_states = load_config(path).get("input_states", 2)
        self.latents = LatentDataset(split, input_states=self.input_states)

        mask_surface, mask_ocean = get_weights_mask()
        self.register_buffer("mask_surface", mask_surface.to(device), persistent=False)
        self.register_buffer("mask_ocean", mask_ocean.to(device), persistent=False)

    def _window(self, start: str, days: int) -> tuple[int, Tensor]:
        r"""Find the latents of a window and its encoded forecasted dates.

        Arguments:
            start : Date string 'YYYY-MM-DD' of the last input state.
            days  : Number of forecasted days K.

        Returns:
            t     : Index of the last input state in the latents.
            dates : Encoded date of each forecasted day (K, 2).
        """

        dates = self.latents.dates.astype("datetime64[D]")
        t = int(np.flatnonzero(dates == np.datetime64(start))[0])
        n = self.input_states

        # Security
        consecutive = np.all(np.diff(dates[t - n + 1 : t + days + 1].astype(int)) == 1)
        assert t - n + 1 >= 0 and t + days < len(dates) and consecutive, (
            f"ERROR - The latents of the window starting on {start} are not {n + days} consecutive days."
        )

        encoded = torch.stack([_encode_date(dates[t + 1 + k]) for k in range(days)])

        return t, encoded.to(self.mask_surface.device)

    def forecast(
        self, start: str, days: int, members: int, chunk: int
    ) -> Iterator[tuple[int, Tensor, Tensor]]:
        r"""Forecast an ensemble from the latents of the last input states, decoding each forecasted day.

        Arguments:
            start   : Date string 'YYYY-MM-DD' of the last input state.
            days    : Number of forecasted days K.
            members : Number of ensemble members E.
            chunk   : Number of members forecasted at once.

        Returns:
            k   : Index of the forecasted day.
            x_s : Forecasted surface states of the members of the chunk, standardized (chunk, C_s, Y, X).
            x_o : Forecasted ocean states of the members of the chunk, standardized (chunk, C_o, Z, Y, X).
        """

        t, dates = self._window(start, days)
        device, n = self.mask_surface.device, self.input_states

        z_inp_s = self.latents._read("surface", t - n + 1, t + 1).to(device)
        z_inp_o = self.latents._read("ocean", t - n + 1, t + 1).to(device)
        z_f = self.latents._read("era5", t + 1, t + 1 + days).to(device)

        yield from rollout(
            self.processor,
            self.decoder_surface,
            self.decoder_ocean,
            z_inp_s,
            z_inp_o,
            z_f,
            dates,
            members,
            chunk,
        )

    @torch.no_grad()
    def reconstruct(self, start: str, days: int) -> tuple[Tensor, Tensor]:
        r"""Decode the true latents of the forecasted days, the floor of the error of the decoders.

        Arguments:
            start : Date string 'YYYY-MM-DD' of the last input state.
            days  : Number of forecasted days K.

        Returns:
            x_s : Reconstructed surface states, standardized (K, C_s, Y, X).
            x_o : Reconstructed ocean states, standardized (K, C_o, Z, Y, X).
        """

        t, _ = self._window(start, days)
        device = self.mask_surface.device

        z_s = self.latents._read("surface", t + 1, t + 1 + days).to(device)
        z_o = self.latents._read("ocean", t + 1, t + 1 + days).to(device)

        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            x_s = torch.cat([self.decoder_surface(z[None]) for z in z_s])
            x_o = torch.cat([self.decoder_ocean(z[None]) for z in z_o])

        return x_s.float(), x_o.float()
