r"""Fine-tune an encoder and its decoder jointly, as an autoencoder of a group of variables, with a mean squared error.

The decoder of the ERA5 forcing is trained from scratch: it only serves to train its encoder, the forcing being never forecasted.
"""

import argparse
import dask
import math
import torch
import torch.distributed as dist
import torch.nn as nn
import wandb

from omegaconf import OmegaConf
from pathlib import Path
from shaggy.distributed import reduce_mean, setup_distributed
from shaggy.optimizers.gradients import safe_gradient_step
from shaggy.optimizers.soap import SOAP
from shaggy.schedulers import warmup_cosine_decay
from shaggy.tools import load_config, load_weights, save
from shaggy.training import load_state, save_state
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP

import neptune.data
import neptune.data.dataloader
import neptune.data.dataset
import neptune.data.weights
import neptune.loss
import neptune.model.decoders
import neptune.model.encoders
import neptune.training

from neptune.config import PATH_MODELS
from neptune.data import DATASET_CONDITIONING, DATASET_VARIABLES_OCEAN, DATASET_VARIABLES_SURFACE
from neptune.data.dataloader import get_dataloaders
from neptune.data.weights import get_weights_mask
from neptune.loss import (
    DynamicLoss,
    loss_gradient_columns,
    loss_mse_columns,
    loss_mse_levels,
    loss_mse_uniform,
)
from neptune.model.decoders import Decoder
from neptune.model.encoders import Encoder
from neptune.tools import (
    generate_run_name,
    get_wandb_hyperparameters,
    load_configuration,
    schedule_training,
)
from neptune.training import get_run_id, has_converged, submit_resume

# fmt: off
#
# ----- Losses of the autoencoders, every one of them being logged at each validation
#
LOSSES = {
    "uniform" : loss_mse_uniform,
    "levels"  : loss_mse_levels,
    "columns"  : loss_mse_columns,
    "gradient" : loss_gradient_columns,
}

#
# ----- Variables of each group, in the order of their channels
#
VARIABLES = {
    "surface" : DATASET_VARIABLES_SURFACE,
    "ocean"   : DATASET_VARIABLES_OCEAN,
    "era5"    : DATASET_CONDITIONING,
}


class Autoencoder(nn.Module):
    r"""Creates the autoencoder of a group, the decoder reading the latents of the encoder as they are.

    Arguments:
        encoder : Encoder of the group.
        decoder : Decoder of the group.
    """

    def __init__(self, encoder: Encoder, decoder: Decoder) -> None:
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x: Tensor) -> Tensor:
        r"""Encode states and decode them back.

        Arguments:
            x : States (B, C, [Z,] Y, X).

        Returns:
            x : Reconstructed states (B, C, [Z,] Y, X).
        """

        return self.decoder(self.encoder(x))


def _build_model(config_state: dict, config_model: dict, device: torch.device) -> tuple[Autoencoder, dict, dict]:
    r"""Build the autoencoder from a trained encoder and a trained or new decoder, with the dropout of the fine-tuning.

    Arguments:
        config_state : Checkpoints of the encoder and of the decoder, None for a new decoder.
        config_model : Group of variables, dropout of the fine-tuning and architecture of a new decoder.
        device       : Target device.

    Returns:
        model          : Autoencoder in training mode, on the target device.
        config_encoder : Constructor kwargs of the encoder.
        config_decoder : Constructor kwargs of the decoder.
    """

    group          = config_model["group"]
    path_encoder   = PATH_MODELS / config_state["encoder"]
    config_encoder = {**OmegaConf.to_container(load_config(path_encoder)), "dropout": config_model["dropout"]}
    encoder        = load_weights(Encoder(**config_encoder), path_encoder, device="cpu")

    # A new decoder reads the latent channels of the encoder, with the architecture given in the configuration
    if config_state["decoder"] is None:
        config_decoder = {**config_model["decoder"], "group": group, "lat_channels": encoder.lat_channels, "dropout": config_model["dropout"]}
        decoder        = Decoder(**config_decoder)
    else:
        path_decoder   = PATH_MODELS / config_state["decoder"]
        config_decoder = {**OmegaConf.to_container(load_config(path_decoder)), "dropout": config_model["dropout"]}
        decoder        = load_weights(Decoder(**config_decoder), path_decoder, device="cpu")

    model = Autoencoder(encoder, decoder)

    return model.to(device).train(), config_encoder, config_decoder


def forward_loss(
    model         : nn.Module,
    batch         : tuple,
    group         : str,
    mask          : Tensor,
    device        : torch.device,
    memory_format : torch.memory_format,
    losses        : tuple[str, ...] = ("uniform",),
    dtype         : torch.dtype = torch.bfloat16,
    functions     : dict | None = None,
) -> dict[str, Tensor]:
    r"""Encode and decode the states of a batch and compute the mean squared errors over the sea.

    Arguments:
        model         : Autoencoder, possibly wrapped by DDP.
        batch         : Single state, from NeptuneDataset.
        group         : Group of variables, 'surface', 'ocean' or 'era5'.
        mask          : Land/sea mask of the group, 1 on sea, or 1 everywhere for the forcing (1, [Z,] Y, X).
        device        : Target device.
        memory_format : Layout of the states in memory, the channels last during the training.
        losses        : Names of the losses, 'uniform' (each sea point weighing the same), 'levels' or 'columns'.
        dtype         : Precision of the autocast, float16 on the GPUs without bfloat16 (T4).
        functions     : Loss of each name, LOSSES and the losses of the training, None for LOSSES.

    Returns:
        losses : Mean squared error over the sea of each name.
    """

    x_inp_s, x_inp_o, _, _, c_inp, _ = batch
    x = {"surface": x_inp_s, "ocean": x_inp_o, "era5": c_inp}[group][:, 0].to(device, memory_format=memory_format)

    with torch.autocast(device_type=device.type, dtype=dtype):
        x_pred = model(x)

    functions = LOSSES if functions is None else functions

    return {name: functions[name](x, x_pred.float(), mask) for name in losses}


def training(
    config_state    : dict,
    config_training : dict,
    config_model    : dict,
    config_wandb    : dict,
    config_cluster  : dict,
) -> None:
    r"""Launch the joint fine-tuning of the encoder and of the decoder of a group of variables.

    Arguments:
        config_state    : Checkpoints of the encoder and of the decoder, saving option.
        config_training : Batch sizes, optimizer steps, learning rate schedule, validation and stopping.
        config_model    : Group of variables, dropout of the fine-tuning and architecture of a new decoder.
        config_wandb    : Weights & Biases entity, project and mode.
        config_cluster  : Slurm resources and number of jobs that may resume the training after the first one.
    """

    # Prevent xarray/dask deadlocks inside DataLoader workers
    dask.config.set(scheduler="synchronous")

    rank, local_rank, world_size, device, is_distributed = setup_distributed()

    # A job stopped by its time limit leaves the next one waiting in the queue, which resumes the same run
    if rank == 0:
        submit_resume(config_cluster["restarts"])

    group               = config_model["group"]
    loss_name           = config_training.get("loss", "uniform")
    # The dynamic loss changes its weights, so the best checkpoint is chosen on a fixed loss
    loss_selection      = config_training.get("loss_validation", loss_name)
    saving              = config_state["saving"]
    batch_size_per_step = config_training["batch_size_per_step"]
    batch_size_per_gpu  = config_training["batch_size_per_gpu"]
    steps_update        = config_training["steps_update"]
    samples_validation  = config_training["samples_validation"]
    stopping_window     = config_training["stopping_window"]
    dtype               = getattr(torch, config_training.get("precision", "bfloat16"))

    # The column-weighted variants of the ocean: chosen variables weighing more, or the gradients matched too
    functions = dict(LOSSES)
    if group == "ocean":
        variables = DATASET_VARIABLES_OCEAN
        weights   = config_training.get("variable_weights", {})
        weights   = torch.tensor([float(weights.get(v, 1.0)) for v in variables], device=device)
        gradient  = config_training.get("gradient_weight", 1.0)
        functions["columns_weighted"] = lambda x, x_pred, mask: loss_mse_columns(x, x_pred, mask, weights)
        functions["columns_gradient"] = lambda x, x_pred, mask: loss_mse_columns(x, x_pred, mask) + gradient * loss_gradient_columns(x, x_pred, mask)

    # Security
    assert loss_name in functions or loss_name == "dynamic", f"ERROR - loss must be one of {list(functions)} or dynamic, got {loss_name}."
    assert loss_name in ("uniform", "levels", "dynamic") or group == "ocean", f"ERROR - The surface has no water columns, got {loss_name}."
    samples_per_step = batch_size_per_gpu * world_size
    assert samples_validation % samples_per_step == 0, f"ERROR - samples_validation must be a multiple of {samples_per_step}, got {samples_validation}."

    model, config_encoder, config_decoder = _build_model(config_state, config_model, device)
    mask_surface, mask_ocean              = get_weights_mask(device=device)
    mask                                  = {"surface": mask_surface, "ocean": mask_ocean, "era5": torch.ones_like(mask_surface)}[group]

    # The dynamic loss of Samudra 2, one weight per variable and level, the surface fields having a single level
    factors              = config_training.get("variable_weights", {})
    factors              = torch.tensor([float(factors.get(v, 1.0)) for v in VARIABLES[group]])
    levels               = mask.shape[-3] if mask.dim() == 4 else 1
    functions["dynamic"] = DynamicLoss(mask, (len(VARIABLES[group]), levels), config_training.get("dynamic_window", 256), config_training.get("dynamic_cap", 20.0), factors)

    # The run is named after the group and the encoder it starts from, the jobs of a same training sharing its name
    run_name   = generate_run_name(f"AE_{group}_lc{model.encoder.lat_channels}", Path(config_state["encoder"]).parts[0], get_run_id())
    run_path   = PATH_MODELS / run_name
    state_path = run_path / "last" / "state.pt"
    state      = None
    if state_path.exists():
        state = load_state(state_path, device)
        model = load_weights(model, run_path / "last", device=str(device)).train()
        if rank == 0:
            print(f"Resuming {run_name} at update {state['optimizer_step']}", flush=True)

    if rank == 0:
        wandb.init(
            **config_wandb,
            name=run_name,
            id=run_name,
            resume="allow",
            config={
                "State"           : config_state,
                "Training"        : config_training,
                "Model"           : config_model,
                "Cluster"         : config_cluster,
                "Hyperparameters" : get_wandb_hyperparameters(config_training),
            },
        )
        wandb.log({"Informations/Trainable Parameters [M]": sum(p.numel() for p in model.parameters()) / 1e6})
        wandb.define_metric("*", step_metric="Informations/Steps Update")
    else:
        wandb.init(mode="disabled")

    update_logged               = wandb.run.summary.get("Informations/Steps Update", 0) if rank == 0 else 0
    steps_gradient_accumulation = max(1, math.ceil(batch_size_per_step / samples_per_step))
    optimizer_step              = 0 if state is None else state["optimizer_step"]

    dataloader_training, dataloader_validation, _ = get_dataloaders(
        batch_size         = batch_size_per_gpu,
        num_workers        = config_training["num_workers"],
        prefetch_factor    = config_training["prefetch_factor"],
        batches            = [(steps_update - optimizer_step) * steps_gradient_accumulation, None, None],
        shuffle            = [True, False, False],
        infinite           = [True, False, False],
        rank               = rank,
        world_size         = world_size,
        is_distributed     = is_distributed,
        samples_validation = samples_validation,
        seed               = optimizer_step,
        input_states       = 1,
        output_states      = 0,
        group              = group,
    )

    # The workers of the validation are forked now and kept: forked later in a busy process, they aborted (LLVM)
    iter(dataloader_validation)

    # The convolutions run faster in bfloat16 with the channels last, a layout of the training only
    spatial       = len(model.decoder.shape)
    memory_format = torch.channels_last if spatial == 2 else torch.channels_last_3d
    for parameter in model.parameters():
        if parameter.dim() == spatial + 2:
            parameter.data = parameter.data.contiguous(memory_format=memory_format)
    model.compile()

    if is_distributed:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        model      = DDP(model, broadcast_buffers=False, gradient_as_bucket_view=True, **ddp_kwargs)
    raw_model = model.module if hasattr(model, "module") else model

    # A trained encoder next to a new decoder learns more slowly, so that the first random decodings do not undo it
    scale_encoder = config_training.get("learning_rate_scale_encoder", 1.0)
    groups        = [
        {"params": raw_model.encoder.parameters(), "lr": config_training["learning_rate_peak"] * scale_encoder},
        {"params": raw_model.decoder.parameters(), "lr": config_training["learning_rate_peak"]},
    ]
    optimizer = SOAP(groups, lr=config_training["learning_rate_peak"], max_precond_size=1024)

    # Without bfloat16, the float16 gradients are scaled so that the small ones do not vanish
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
    scheduler = warmup_cosine_decay(
        optimizer    = optimizer,
        lr_start     = config_training["learning_rate_start"],
        lr_peak      = config_training["learning_rate_peak"],
        lr_end       = config_training["learning_rate_end"],
        warmup_steps = config_training["warmup_steps"],
        total_steps  = steps_update,
    )
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        if "loss_weights" in state:
            functions[loss_name].weights.copy_(state["loss_weights"])

    loss_accumulator     = 0.0
    loss_logging         = 0.0
    losses_validation    = []           if state is None else state["losses_validation"]
    loss_validation_best = float("inf") if state is None else state["loss_validation_best"]
    names                = {"surface": ("uniform", "levels"), "ocean": tuple(LOSSES), "era5": ("uniform",)}[group]
    names                = tuple(dict.fromkeys((*names, loss_name, loss_selection)))

    if is_distributed:
        dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)

    for step, batch in enumerate(dataloader_training):

        loss              = forward_loss(model, batch, group, mask, device, memory_format, (loss_name,), dtype, functions)[loss_name] / steps_gradient_accumulation
        loss_accumulator += loss.item()

        # Only the last accumulation step synchronizes the gradients
        is_last_accumulation_step = (step + 1) % steps_gradient_accumulation == 0
        if is_distributed and not is_last_accumulation_step:
            with model.no_sync():
                scaler.scale(loss).backward()
        else:
            scaler.scale(loss).backward()
        del batch, loss

        if not is_last_accumulation_step:
            continue

        gradient_norm     = safe_gradient_step(optimizer=optimizer, grad_clip=1.0, scaler=scaler if scaler.is_enabled() else None)
        loss_logging     += loss_accumulator
        loss_step         = loss_accumulator
        loss_accumulator  = 0.0
        optimizer_step   += 1
        scheduler.step()

        if config_wandb["mode"] == "disabled":
            print(f"Step {optimizer_step:6d} | Loss: {loss_step:.5f} | γ: {scheduler.get_last_lr()[0]:.6f} | ∇: {gradient_norm:.4f}", flush=True)

        if optimizer_step % config_training["steps_logging"] == 0:
            loss_mean    = loss_logging / config_training["steps_logging"]
            loss_logging = 0.0
            if is_distributed:
                loss_mean = reduce_mean(loss_mean, device)
            if rank == 0 and optimizer_step > update_logged:
                wandb.log({
                    "Training/Loss"              : loss_mean,
                    "Informations/Steps Update"  : optimizer_step,
                    "Informations/Gradient Norm" : gradient_norm,
                    "Informations/Learning Rate" : scheduler.get_last_lr()[0],
                })

        # Validation on the same days each time, every loss being measured, the one of the training choosing the best
        stop = False
        if optimizer_step % config_training["steps_validation"] == 0 or optimizer_step == steps_update:
            model.eval()
            metrics = dict.fromkeys(names, 0.0)
            with torch.no_grad():
                for batch in dataloader_validation:
                    for name, value in forward_loss(model, batch, group, mask, device, memory_format, names, dtype, functions).items():
                        metrics[name] += value.item() / len(dataloader_validation)
            model.train()

            if is_distributed:
                metrics = {name: reduce_mean(value, device) for name, value in metrics.items()}
            loss_validation = metrics[loss_selection]
            losses_validation.append(loss_validation)

            if rank == 0:
                if optimizer_step >= update_logged:
                    wandb.log({
                        "Validation/Loss"           : loss_validation,
                        **{f"Validation/MSE {name.capitalize()}": value for name, value in metrics.items()},
                        "Informations/Steps Update" : optimizer_step,
                    })

                # The encoder and the decoder are saved on their own, as the encoding and the diagnostics load them
                if saving and loss_validation < loss_validation_best:
                    save(raw_model.encoder, config_encoder, run_path / "encoder" / "best-validation")
                    save(raw_model.decoder, config_decoder, run_path / "decoder" / "best-validation")

            loss_validation_best = min(loss_validation_best, loss_validation)
            stop = stopping_window is not None and has_converged(losses_validation, stopping_window, config_training["stopping_threshold"])

        if saving and rank == 0 and (optimizer_step % config_training["steps_checkpoint"] == 0 or stop or optimizer_step == steps_update):
            save(raw_model, {}, run_path / "last")
            save_state(state_path, {
                "optimizer_step"       : optimizer_step,
                "optimizer"            : optimizer.state_dict(),
                "scheduler"            : scheduler.state_dict(),
                "losses_validation"    : losses_validation,
                "loss_validation_best" : loss_validation_best,
                "scaler"               : scaler.state_dict(),
                **({"loss_weights": functions[loss_name].weights} if loss_name == "dynamic" else {}),
            })

        if stop:
            break

    wandb.finish()
    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Fine-tune an encoder and its decoder jointly, as an autoencoder.")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to the .yml configuration, e.g. configs/autoencoder/autoencoder-ocean.yml.")
    parser.add_argument("--backend", "-b", type=str, default="slurm", choices=["slurm", "async"], help="Computation backend, 'slurm' for the cluster and 'async' for local execution.")

    args   = parser.parse_args()
    config = load_configuration(args.config)[0]

    def train() -> None:
        r"""Fine-tune the autoencoder of the configuration."""

        training(
            config_state    = config["State"],
            config_training = config["Training"],
            config_model    = config["Model"],
            config_wandb    = config["WandB"],
            config_cluster  = config["Cluster"],
        )

    if args.backend == "async":
        train()
    else:
        schedule_training(
            train,
            name           = f"NEPT-AE-{config['Model']['group'].upper()}",
            config_cluster = config["Cluster"],
            modules        = [
                neptune.data,
                neptune.data.dataloader,
                neptune.data.dataset,
                neptune.data.weights,
                neptune.loss,
                neptune.model.decoders,
                neptune.model.encoders,
                neptune.training,
            ],
        )
