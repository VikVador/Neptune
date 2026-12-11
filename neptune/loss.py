r"""Training losses."""

__all__ = [
    "DynamicLoss",
    "loss_crps",
    "loss_crps_columns",
    "loss_crps_levels",
    "loss_crps_rollout",
    "loss_gradient_columns",
    "loss_mse_columns",
    "loss_mse_levels",
    "loss_mse_uniform",
]

import torch
import torch.distributed as dist
import torch.nn as nn

from albus.metrics import continuous_ranked_probability_score
from torch import Tensor


def loss_crps(
    x_pred_s: Tensor,
    x_pred_o: Tensor,
    x_s: Tensor,
    x_o: Tensor,
    mask_surface: Tensor,
    mask_ocean: Tensor,
    weights_surface: Tensor | None = None,
    weights_ocean: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Compute the (optionally weighted) fair CRPS of surface and ocean ensemble forecasts.

    References:
        | Fair scores for ensemble forecasts (Ferro, 2014)
        | https://doi.org/10.1002/qj.2270

    Arguments:
        x_pred_s        : Forecasted surface states (B, E, C_s, Y, X).
        x_pred_o        : Forecasted ocean states (B, E, C_o, Z, Y, X).
        x_s             : Target surface states (B, C_s, Y, X).
        x_o             : Target ocean states (B, C_o, Z, Y, X).
        mask_surface    : Land/sea mask of the surface (1, Y, X).
        mask_ocean      : Land/sea mask of the ocean (1, Z, Y, X).
        weights_surface : Weight of each surface variable (C_s,), or None to average them.
        weights_ocean   : Weight of each ocean variable-level (C_o, Z), or None to average them.

    Returns:
        loss_surface : CRPS of the surface variables.
        loss_ocean   : CRPS of the ocean variables.
    """

    crps_s = continuous_ranked_probability_score(
        x_s,
        x_pred_s,
        dims="B E C Y X",
        ensemble="E",
        reduce="Y X",
        mask=mask_surface,
    )

    crps_o = continuous_ranked_probability_score(
        x_o,
        x_pred_o,
        dims="B E C Z Y X",
        ensemble="E",
        reduce="Y X",
        mask=mask_ocean,
    )

    if weights_surface is None:
        loss_surface = crps_s.mean()
    else:
        loss_surface = (crps_s * weights_surface).sum(dim=-1).mean()

    if weights_ocean is None:
        loss_ocean = crps_o.mean()
    else:
        loss_ocean = (crps_o * weights_ocean).sum(dim=(-2, -1)).mean()

    return loss_surface, loss_ocean


def loss_crps_rollout(
    x_pred_s: Tensor,
    x_pred_o: Tensor,
    x_s: Tensor,
    x_o: Tensor,
    mask_surface: Tensor,
    mask_ocean: Tensor,
    weights_rollout: Tensor,
    weights_surface: Tensor | None = None,
    weights_ocean: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Compute the fair CRPS of surface and ocean ensemble rollouts, weighted over their days.

    Arguments:
        x_pred_s        : Forecasted surface states (B, E, K, C_s, Y, X).
        x_pred_o        : Forecasted ocean states (B, E, K, C_o, Z, Y, X).
        x_s             : Target surface states (B, K, C_s, Y, X).
        x_o             : Target ocean states (B, K, C_o, Z, Y, X).
        mask_surface    : Land/sea mask of the surface (1, Y, X).
        mask_ocean      : Land/sea mask of the ocean (1, Z, Y, X).
        weights_rollout : Weight of each day of the rollout (K,), normalized to sum to 1.
        weights_surface : Weight of each surface variable (C_s,), or None to average them.
        weights_ocean   : Weight of each ocean variable-level (C_o, Z), or None to average them.

    Returns:
        loss_surface : CRPS of the surface variables, weighted over the days of the rollout.
        loss_ocean   : CRPS of the ocean variables, weighted over the days of the rollout.
    """

    weights_rollout = weights_rollout / weights_rollout.sum()
    loss_surface, loss_ocean = 0.0, 0.0

    for k, weight in enumerate(weights_rollout):
        crps_s, crps_o = loss_crps(
            x_pred_s[:, :, k],
            x_pred_o[:, :, k],
            x_s[:, k],
            x_o[:, k],
            mask_surface,
            mask_ocean,
            weights_surface,
            weights_ocean,
        )

        loss_surface += weight * crps_s
        loss_ocean += weight * crps_o

    return loss_surface, loss_ocean


def _mean_levels(error: Tensor, mask: Tensor) -> Tensor:
    r"""Average an error over the sea of each variable and level, then over the variables and levels.

    Arguments:
        error : Error at each point (B, C, [Z,] Y, X).
        mask  : Land/sea mask, 1 on sea (1, [Z,] Y, X).

    Returns:
        loss : Mean error, each variable and level weighing the same, whatever its number of sea points.
    """

    sea = mask.sum(dim=(-2, -1))
    mean = (error * mask).sum(dim=(-2, -1)) / sea.clamp(min=1)

    # A level without any sea point is left out, instead of counting as a perfect level
    return mean[..., sea[0] > 0].mean()


def _mean_columns(error: Tensor, mask: Tensor, variable_weights: Tensor | None = None) -> Tensor:
    r"""Average an error so that every water column of a variable weighs the same, whatever its depth.

    Arguments:
        error            : Error at each point (B, C, Z, Y, X).
        mask             : Land/sea mask, 1 on sea (1, Z, Y, X).
        variable_weights : Weight of each variable (C,), None for equal weights.

    Returns:
        loss : Mean error, each variable sharing its weight equally between its water columns, then between the
               levels of each column, so that a shallow coastal column counts as much as a deep one.
    """

    depth = mask.sum(dim=-3, keepdim=True)
    weights = mask / depth.clamp(min=1) / (depth > 0).sum()
    per_variable = (error * weights).sum(dim=(-3, -2, -1))

    if variable_weights is None:
        return per_variable.mean()

    return (per_variable * variable_weights).sum(dim=-1).mean() / variable_weights.sum()


def loss_mse_uniform(x: Tensor, x_pred: Tensor, mask: Tensor) -> Tensor:
    r"""Compute the mean squared error where every sea point of a variable weighs the same, then average the variables.

    Arguments:
        x      : True states (B, C, [Z,] Y, X).
        x_pred : Predicted states (B, C, [Z,] Y, X).
        mask   : Land/sea mask, 1 on sea (1, [Z,] Y, X).

    Returns:
        loss : Mean squared error over the sea, without weighting between levels or water columns.
    """

    spatial = tuple(range(2, x.ndim))
    mse = ((x_pred - x).square() * mask).sum(dim=spatial) / mask.sum()

    return mse.mean()


def loss_mse_levels(x: Tensor, x_pred: Tensor, mask: Tensor) -> Tensor:
    r"""Compute the mean squared error over the sea of each variable and level, then average them.

    Arguments:
        x      : True states (B, C, [Z,] Y, X).
        x_pred : Predicted states (B, C, [Z,] Y, X).
        mask   : Land/sea mask, 1 on sea (1, [Z,] Y, X).

    Returns:
        loss : Mean squared error, each variable and level weighing the same, whatever its number of sea points.
    """

    return _mean_levels((x_pred - x).square(), mask)


def loss_mse_columns(
    x: Tensor, x_pred: Tensor, mask: Tensor, variable_weights: Tensor | None = None
) -> Tensor:
    r"""Compute the mean squared error where every water column of a variable weighs the same, whatever its depth.

    Arguments:
        x                : True states (B, C, Z, Y, X).
        x_pred           : Predicted states (B, C, Z, Y, X).
        mask             : Land/sea mask, 1 on sea (1, Z, Y, X).
        variable_weights : Weight of each variable (C,), None for equal weights.

    Returns:
        loss : Mean squared error, each water column of a variable weighing the same.
    """

    return _mean_columns((x_pred - x).square(), mask, variable_weights)


def loss_gradient_columns(x: Tensor, x_pred: Tensor, mask: Tensor) -> Tensor:
    r"""Compute the squared error of the horizontal gradients, every water column of a variable weighing the same.

    Arguments:
        x      : True states (B, C, Z, Y, X).
        x_pred : Predicted states (B, C, Z, Y, X).
        mask   : Land/sea mask, 1 on sea (1, Z, Y, X).

    Returns:
        loss : Mean squared difference between the gradients along x and y of the prediction and of the truth, counted
               only between two sea points, each pair weighing as the column of its first point.
    """

    depth = mask.sum(dim=-3, keepdim=True)
    weights = mask / depth.clamp(min=1) / (depth > 0).sum()
    error = x_pred - x

    # The difference of the gradients is the gradient of the error, kept where both neighbours are sea
    dx = (error[..., :, 1:] - error[..., :, :-1]).square() * (
        mask[..., :, 1:] * weights[..., :, :-1]
    )
    dy = (error[..., 1:, :] - error[..., :-1, :]).square() * (
        mask[..., 1:, :] * weights[..., :-1, :]
    )

    return (dx.sum(dim=(-3, -2, -1)) + dy.sum(dim=(-3, -2, -1))).mean()


def _crps(x: Tensor, x_pred: Tensor) -> Tensor:
    r"""Compute the fair CRPS of an ensemble at each point.

    Arguments:
        x      : True states (B, C, [Z,] Y, X).
        x_pred : Ensemble of predicted states (B, E, C, [Z,] Y, X).

    Returns:
        crps : CRPS at each point (B, C, [Z,] Y, X).
    """

    dims = "B E C Z Y X" if x.ndim == 5 else "B E C Y X"

    return continuous_ranked_probability_score(x, x_pred, dims=dims, ensemble="E", reduce="")


def loss_crps_levels(x: Tensor, x_pred: Tensor, mask: Tensor) -> Tensor:
    r"""Compute the fair CRPS of an ensemble over the sea of each variable and level, then average them.

    Arguments:
        x      : True states (B, C, [Z,] Y, X).
        x_pred : Ensemble of predicted states (B, E, C, [Z,] Y, X).
        mask   : Land/sea mask, 1 on sea (1, [Z,] Y, X).

    Returns:
        loss : CRPS, each variable and level weighing the same, whatever its number of sea points.
    """

    return _mean_levels(_crps(x, x_pred), mask)


def loss_crps_columns(x: Tensor, x_pred: Tensor, mask: Tensor) -> Tensor:
    r"""Compute the fair CRPS of an ensemble where every water column of a variable weighs the same.

    Arguments:
        x      : True states (B, C, Z, Y, X).
        x_pred : Ensemble of predicted states (B, E, C, Z, Y, X).
        mask   : Land/sea mask, 1 on sea (1, Z, Y, X).

    Returns:
        loss : CRPS, each water column of a variable weighing the same, whatever its depth.
    """

    return _mean_columns(_crps(x, x_pred), mask)


class DynamicLoss(nn.Module):
    r"""Creates the dynamic loss of Samudra 2, a mean squared error per variable and level weighted by its inverse.

    References:
        | Samudra 2: Scaling Ocean Emulators across Resolutions (Yuan et al., 2026), Section 3.4
        | https://arxiv.org/abs/2606.02610

    Arguments:
        mask    : Land/sea mask, 1 on sea (1, [Z,] Y, X).
        shape   : Number of variables and levels of the states (C, Z), Z = 1 for surface fields.
        window  : Window W of the moving average of the inverse errors, in training forwards.
        cap     : Largest ratio L between two weights.
        factors : Fixed factor of each variable, on top of its dynamic weight (C), None for 1 everywhere.
    """

    def __init__(
        self,
        mask: Tensor,
        shape: tuple[int, int],
        window: int = 256,
        cap: float = 20.0,
        factors: Tensor | None = None,
    ) -> None:
        super().__init__()

        assert window >= 1, f"ERROR - window must be at least 1, got {window}."
        assert cap >= 1, f"ERROR - cap must be at least 1, got {cap}."

        factors = torch.ones(shape[0]) if factors is None else torch.as_tensor(factors)

        self.window, self.cap = window, cap
        self.register_buffer("sea", mask.sum(dim=(-2, -1)).reshape(-1).to(torch.float32))
        self.register_buffer("weights", torch.ones(shape, device=mask.device))
        self.register_buffer("factors", factors.to(mask.device, torch.float32).view(-1, 1))

    def forward(self, x: Tensor, x_pred: Tensor, mask: Tensor) -> Tensor:
        r"""Compute the weighted mean squared error, and update the weights after each forward with gradients.

        Arguments:
            x      : True states (B, C, [Z,] Y, X).
            x_pred : Predicted states (B, C, [Z,] Y, X).
            mask   : Land/sea mask, 1 on sea (1, [Z,] Y, X).

        Returns:
            loss : Mean squared error of each variable and level, averaged with the weights (their mean being 1).
        """

        error = ((x_pred - x).square() * mask).sum(dim=(-2, -1)).mean(dim=0)
        error = error.view(self.weights.shape) / self.sea.clamp(min=1)

        # A level without any sea point is left out, instead of counting as a perfect level
        valid = (self.sea > 0).expand_as(error)
        weights = self.weights / self.weights[valid].mean() * self.factors
        loss = (weights * error)[valid].mean()

        if torch.is_grad_enabled():
            self.update(error.detach(), valid)

        return loss

    @torch.no_grad()
    def update(self, error: Tensor, valid: Tensor) -> None:
        r"""Move the weights towards the inverse of the errors, Eq. (6) of Samudra 2, then cap their ratio.

        Arguments:
            error : Mean squared error of each variable and level (C, Z).
            valid : Whether each level has sea points (C, Z).
        """

        # Every GPU keeps the same weights, from the errors of all of them
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(error, op=dist.ReduceOp.AVG)

        inverse = torch.where(valid, 1 / error.clamp(min=1e-12), self.weights)
        self.weights.mul_(self.window - 1).add_(inverse).div_(self.window)

        # The paper caps the largest ratio at L, so that a channel with little signal is not over-amplified
        largest = self.weights[valid].max()
        self.weights.clamp_(min=largest / self.cap)
