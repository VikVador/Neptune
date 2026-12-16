r"""Latent flow processor, a transformer turning a noise into the next latent states by flow matching or MeanFlow."""

__all__ = [
    "FlowProcessor",
]

import torch
import torch.nn as nn
import torch.nn.attention

from azula.nn.layers import SineEncoding
from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.solver import ODESolver
from torch import Tensor
from typing import Any

from neptune.model.processor import Processor


class FlowProcessor(Processor):
    r"""Creates the flow processor, the transformer of the processor moving a noise to the next latent states.

    The flow goes from the noise at the time 0 to the next states at the time 1, as in the library flow_matching.

    Arguments:
        meanflow : Whether the transformer predicts the average velocity over a time step (MeanFlow), or the
                   instantaneous velocity (flow matching).
        improved : Whether MeanFlow differentiates along the predicted velocity instead of the conditional one
                   (improved MeanFlow, Geng et al., 2026).
        steps    : Number of steps of the sampling, from the noise to the next states.
        solver   : Solver of the flow matching sampling ("euler" or "midpoint"), MeanFlow stepping with its average
                   velocity.
        kwargs   : Keyword arguments of the Processor, its mod_features being the dimension of the time embedding.
    """

    def __init__(
        self,
        meanflow: bool = False,
        improved: bool = False,
        steps: int = 16,
        solver: str = "euler",
        **kwargs: Any,
    ) -> None:
        assert not kwargs.pop("increments", False), (
            "ERROR - The flow predicts the next states, not increments."
        )
        assert steps > 0, f"ERROR - steps must be positive, got {steps}."
        assert meanflow or not improved, (
            "ERROR - improved is a variant of MeanFlow, meanflow must be True."
        )
        super().__init__(increments=False, **kwargs)

        self.meanflow = meanflow
        self.improved = improved
        self.steps = steps
        self.solver = solver
        self.path = AffineProbPath(scheduler=CondOTScheduler())

        # The noisy next states join the channels of each cell
        self.in_cells = nn.Linear(
            self.in_cells.in_features + sum(self.lat_channels), self.in_cells.out_features
        )

        # The flow time, and the step length for MeanFlow, are encoded with sines then mixed by a small network,
        # with lower frequencies for MeanFlow, whose target holds the derivative of the network along the time
        times = 2 if meanflow else 1
        self.time_scale = 1e1 if meanflow else 1e3
        self.time_encoding = SineEncoding(self.mod_features, omega=1e3)
        self.time_mlp = nn.Sequential(
            nn.Linear(times * self.mod_features, self.mod_features),
            nn.SiLU(),
            nn.Linear(self.mod_features, self.mod_features),
        )

    def velocity(
        self,
        x: Tensor,
        t: Tensor,
        h: Tensor | None,
        fields: list[Tensor],
        date: Tensor,
    ) -> Tensor:
        r"""Predict the velocity of the flow, or its average over a step for MeanFlow.

        Arguments:
            x      : Noisy next states, the surface then the ocean channels (B, C_s + C_o * Z', Y', X').
            t      : Flow time of each sample, 0 for the noise and 1 for the next states (B,).
            h      : Length of the step of each sample for MeanFlow, None for flow matching (B,).
            fields : Previous states and forcing of the cells [(B, C_i, Y', X')].
            date   : Features of the date of the forecasted day (B, D_d).

        Returns:
            v : Velocity, or average velocity over [t, t + h] (B, C_s + C_o * Z', Y', X').
        """

        times = t[:, None] if h is None else torch.stack([t, h], dim=-1)
        embedding = self.time_mlp(self.time_encoding(self.time_scale * times.float()).flatten(1))

        return self.trunk([*fields, x], torch.cat([embedding, date.to(embedding.dtype)], dim=-1))

    def _condition(
        self, z_inp_s: Tensor, z_inp_o: Tensor, z_f: Tensor, date: Tensor
    ) -> tuple[list[Tensor], Tensor]:
        r"""Gather the inputs of the cells and the features of the date.

        Arguments:
            z_inp_s : Previous latent surface states, oldest first (B, N, C_s, Y', X').
            z_inp_o : Previous latent ocean states, oldest first (B, N, C_o, Z', Y', X').
            z_f     : Latent ERA5 forcing of the forecasted day (B, C_f, Y', X').
            date    : Encoded date of the forecasted day (B, D_d).

        Returns:
            fields : Previous states and forcing of the cells [(B, C_i, Y', X')].
            date   : Features of the date, projected if the processor projects it (B, D_d').
        """

        date = date[:, : self.date_features]
        date = date if self.date_proj is None else self.date_proj(date)

        return [z_inp_s.flatten(1, 2), z_inp_o.flatten(1, 3), z_f], date

    def _losses(self, x_1: Tensor, fields: list[Tensor], date: Tensor) -> tuple[Tensor, Tensor]:
        r"""Compute the prediction and the target of the flow at random times.

        Arguments:
            x_1    : Next states, the surface then the ocean channels (B, C_s + C_o * Z', Y', X').
            fields : Previous states and forcing of the cells [(B, C_i, Y', X')].
            date   : Features of the date of the forecasted day (B, D_d).

        Returns:
            prediction : Predicted velocity, or average velocity (B, C_s + C_o * Z', Y', X').
            target     : Its target, without gradient (B, C_s + C_o * Z', Y', X').
        """

        x_0 = torch.randn_like(x_1)
        batch = len(x_1)

        if not self.meanflow:
            t = torch.rand(batch, device=x_1.device)
            sample = self.path.sample(x_0=x_0, x_1=x_1, t=t)
            return self.velocity(sample.x_t, t, None, fields, date), sample.dx_t

        # Start and end of a step, logit-normal as in MeanFlow, three steps out of four of length zero
        t, end = torch.sigmoid(0.4 + torch.randn(2, batch, device=x_1.device)).sort(dim=0).values
        end = torch.where(torch.rand(batch, device=x_1.device) < 0.75, t, end)
        h = end - t
        sample = self.path.sample(x_0=x_0, x_1=x_1, t=t)

        # The average velocity u over [t, t + h] satisfies u = v + h du/dt along the path, the end being fixed,
        # the attention computed by the math kernel as the fused ones have no forward-mode derivative
        with torch.no_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            # Improved MeanFlow follows the predicted velocity, a step of length zero, whose variance is lower
            tangent = sample.dx_t
            if self.improved:
                tangent = self.velocity(sample.x_t, t, torch.zeros_like(h), fields, date).float()
            _, dudt = torch.func.jvp(
                lambda x, t, h: self.velocity(x, t, h, fields, date),
                (sample.x_t, t, h),
                (tangent, torch.ones_like(t), -torch.ones_like(h)),
            )
            target = sample.dx_t + h[:, None, None, None] * dudt.float()

        return self.velocity(sample.x_t, t, h, fields, date), target

    def forward(
        self,
        z_inp_s: Tensor,
        z_inp_o: Tensor,
        z_f: Tensor,
        date: Tensor,
        members: int = 1,
        z_out_s: Tensor | None = None,
        z_out_o: Tensor | None = None,
    ) -> tuple[Tensor, ...]:
        r"""Sample the next latent states for each member of an ensemble, or compute the losses given the next states.

        Arguments:
            z_inp_s : Previous latent surface states, oldest first (B, N, C_s, Y', X').
            z_inp_o : Previous latent ocean states, oldest first (B, N, C_o, Z', Y', X').
            z_f     : Latent ERA5 forcing of the forecasted day (B, C_f, Y', X').
            date    : Encoded date of the forecasted day, e.g. (sin, cos) of its year progress (B, D_d).
            members : Number of ensemble members E, each from its own noise.
            z_out_s : Next latent surface states, to compute the losses instead of sampling (B, C_s, Y', X').
            z_out_o : Next latent ocean states, to compute the losses instead of sampling (B, C_o, Z', Y', X').

        Returns:
            z_out_s : Next latent surface states (B, E, C_s, Y', X'), or the loss of its flow (,).
            z_out_o : Next latent ocean states (B, E, C_o, Z', Y', X'), or the loss of its flow (,).
            mse_s   : Mean squared error of the flow of the surface, without weighting nor gradient, given the
                      next states only (,).
            mse_o   : Mean squared error of the flow of the ocean, without weighting nor gradient, given the
                      next states only (,).
        """

        # The losses go through the forward, so that DDP synchronizes their gradients
        if z_out_s is not None:
            fields, date = self._condition(z_inp_s, z_inp_o, z_f, date)
            x_1 = torch.cat([z_out_s, z_out_o.flatten(1, 2)], dim=1)
            prediction, target = self._losses(x_1, fields, date)
            error = (prediction.float() - target).square()
            mse_s, mse_o = (e.mean().detach() for e in error.split(self.lat_channels, dim=1))

            # MeanFlow weighs each sample by the inverse of its error, so that the large errors do not dominate
            if self.meanflow:
                error = error / (error.mean(dim=(1, 2, 3), keepdim=True) + 1e-3).detach()

            loss_s, loss_o = (e.mean() for e in error.split(self.lat_channels, dim=1))
            return loss_s, loss_o, mse_s, mse_o

        batch = len(z_inp_s)
        z_inp_s, z_inp_o, z_f, date = (
            t.repeat_interleave(members, dim=0) for t in (z_inp_s, z_inp_o, z_f, date)
        )
        fields, date = self._condition(z_inp_s, z_inp_o, z_f, date)

        x = torch.randn(len(z_f), sum(self.lat_channels), *self.shape_surface, device=z_f.device)
        grid = torch.linspace(0, 1, self.steps + 1, device=z_f.device)

        if self.meanflow:
            for t, end in zip(grid[:-1], grid[1:], strict=True):
                h = (end - t).expand(len(x))
                x = x + h[:, None, None, None] * self.velocity(
                    x, t.expand(len(x)), h, fields, date
                )
        else:
            solver = ODESolver(
                velocity_model=lambda x, t: self.velocity(x, t.expand(len(x)), None, fields, date)
            )
            x = solver.sample(x, step_size=None, method=self.solver, time_grid=grid)

        z_out_s, z_out_o = x.float().split(self.lat_channels, dim=1)
        z_out_o = z_out_o.unflatten(1, (-1, self.shape_ocean[0]))

        return z_out_s.unflatten(0, (batch, members)), z_out_o.unflatten(0, (batch, members))
