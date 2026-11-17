r"""Fine-tune the surface and ocean decoders on the trajectories of a frozen processor, with the fair CRPS."""

import argparse
import contextlib
import dask
import math
import torch
import torch.distributed as dist
import torch.nn as nn
import wandb

from omegaconf import OmegaConf
from shaggy.dataloader import get_fixed_indices, infinite_dataloader
from shaggy.distributed import reduce_mean, setup_distributed
from shaggy.optimizers.gradients import safe_gradient_step
from shaggy.optimizers.soap import SOAP
from shaggy.schedulers import warmup_cosine_decay
from shaggy.tools import load, load_config, load_weights, save
from shaggy.training import load_state, save_state
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

import neptune.data
import neptune.data.dataloader
import neptune.data.dataset
import neptune.data.latents
import neptune.data.weights
import neptune.loss
import neptune.model.decoders
import neptune.model.processor
import neptune.training

from neptune.config import PATH_MODELS
from neptune.data.dataloader import _init_worker
from neptune.data.latents import RolloutDataset
from neptune.data.weights import get_weights_mask
from neptune.loss import loss_crps_columns, loss_crps_levels
from neptune.model.decoders import Decoder
from neptune.model.processor import Processor, ProcessorRollout
from neptune.tools import (
    generate_run_name,
    get_wandb_hyperparameters,
    load_configuration,
    schedule_training,
)
from neptune.training import get_run_id, submit_resume

# fmt: off
#
# ----- Groups decoded, in this order
#
GROUPS = ("surface", "ocean")


class Decoders(nn.Module):
    r"""Creates the pair of decoders, the surface one and the ocean one, trained together.

    Arguments:
        surface : Surface decoder.
        ocean   : Ocean decoder.
    """

    def __init__(self, surface: Decoder, ocean: Decoder) -> None:
        super().__init__()

        self.surface = surface
        self.ocean   = ocean

    def forward(self, z_s: Tensor, z_o: Tensor) -> tuple[Tensor, Tensor]:
        r"""Decode the latents of the members of a day.

        Arguments:
            z_s : Surface latents (B, E, C_zs, Y', X').
            z_o : Ocean latents (B, E, C_zo, Z', Y', X').

        Returns:
            x_s : Decoded surface states (B, E, C_s, Y, X).
            x_o : Decoded ocean states (B, E, C_o, Z, Y, X).
        """

        x_s = self.surface(z_s.flatten(0, 1)).unflatten(0, z_s.shape[:2])
        x_o = self.ocean(z_o.flatten(0, 1)).unflatten(0, z_o.shape[:2])

        return x_s, x_o


def _load_decoder(checkpoint_name: str, dropout: float, device: torch.device) -> tuple[Decoder, dict]:
    r"""Load a decoder from a checkpoint, with the dropout of the fine-tuning.

    Arguments:
        checkpoint_name : Name of the checkpoint in PATH_MODELS.
        dropout         : Dropout rate of the fine-tuning.
        device          : Target device.

    Returns:
        decoder : Decoder in training mode, on the target device.
        config  : Constructor kwargs.
    """

    path    = PATH_MODELS / checkpoint_name
    config  = {**OmegaConf.to_container(load_config(path)), "dropout": dropout}
    decoder = load_weights(Decoder(**config).to(device), path, device=str(device)).train()

    return decoder, config


def forward_loss(
    rollout    : ProcessorRollout,
    decoders   : nn.Module,
    batch      : tuple,
    members    : int,
    masks      : tuple[Tensor, Tensor],
    device     : torch.device,
    backward   : float | None = None,
    no_sync    : bool = False,
) -> tuple[float, float]:
    r"""Forecast trajectories with the frozen processor, decode each day and compute the fair CRPS of the decoders.

    Arguments:
        rollout  : Rollout of the frozen processor, in evaluation mode.
        decoders : Pair of decoders, possibly wrapped by DDP.
        batch    : Latents of the trajectories and their true states, from RolloutDataset.
        members  : Number of ensemble members E.
        masks    : Land/sea masks of the surface (1, Y, X) and of the ocean (1, Z, Y, X).
        device   : Target device.
        backward : Scale of the losses backpropagated day by day (bounding the memory to one day), None to skip it.
        no_sync  : Whether the gradients of the last day are not synchronized between the processes either.

    Returns:
        loss_surface : CRPS of the surface, weighted by level and averaged over the days.
        loss_ocean   : CRPS of the ocean, weighted by water column and averaged over the days.
    """

    z_inp_s, z_inp_o, z_f, date, x_s, x_o = (t.to(device, non_blocking=True) for t in batch)

    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        z_s, z_o = rollout(z_inp_s, z_inp_o, z_f, date, members=members)
    z_s, z_o = z_s.float(), z_o.float()

    days   = z_s.shape[2]
    losses = [0.0, 0.0]
    for k in range(days):
        # Only the last backward of an update synchronizes the gradients between the processes
        sync    = backward is not None and k == days - 1 and not no_sync
        context = decoders.no_sync() if isinstance(decoders, DDP) and not sync else contextlib.nullcontext()

        with context:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                y_s, y_o = decoders(z_s[:, :, k], z_o[:, :, k])

            loss_s = loss_crps_levels(x_s[:, k], y_s.float(), masks[0]) / days
            loss_o = loss_crps_columns(x_o[:, k], y_o.float(), masks[1]) / days

            if backward is not None:
                ((loss_s + loss_o) * backward).backward()

        losses[0] += loss_s.item()
        losses[1] += loss_o.item()

    return losses[0], losses[1]


def training(
    config_state    : dict,
    config_training : dict,
    config_wandb    : dict,
    config_cluster  : dict,
) -> None:
    r"""Launch the fine-tuning of the decoders on the trajectories of a frozen processor.

    Arguments:
        config_state    : Checkpoints of the processor and of the two decoders, saving option.
        config_training : Trajectories, ensemble, batch sizes, optimizer steps, learning rate schedule and validation.
        config_wandb    : Weights & Biases entity, project and mode.
        config_cluster  : Slurm resources and number of jobs that may resume the training after the first one.
    """

    # Prevent xarray/dask deadlocks inside DataLoader workers
    dask.config.set(scheduler="synchronous")

    rank, local_rank, world_size, device, is_distributed = setup_distributed()

    # A job stopped by its time limit leaves the next one waiting in the queue, which resumes the same run
    if rank == 0:
        submit_resume(config_cluster["restarts"])

    days, members                   = config_training["rollout_days"], config_training["members"]
    batch_size_per_step             = config_training["batch_size_per_step"]
    batch_size_per_gpu              = config_training["batch_size_per_gpu"]
    steps_update, samples_validation = config_training["steps_update"], config_training["samples_validation"]

    # Security
    assert members > 1, f"ERROR - The fair CRPS compares the members of an ensemble, members must be > 1, got {members}."
    samples_per_step = batch_size_per_gpu * world_size
    assert samples_validation % samples_per_step == 0, f"ERROR - samples_validation must be a multiple of {samples_per_step}, got {samples_validation}."

    # The processor is frozen, only the decoders learn
    processor = load(PATH_MODELS / config_state["processor"], Processor, device=str(device)).eval()
    processor.requires_grad_(False)
    rollout   = ProcessorRollout(processor, checkpointing=False).eval()

    (surface, config_s), (ocean, config_o) = (
        _load_decoder(config_state[f"decoder_{group}"], config_training["dropout"], device) for group in GROUPS
    )
    decoders = Decoders(surface, ocean)
    masks    = get_weights_mask(device=device)

    # The run is named after the processor, the jobs of a same training sharing its name
    run_name = generate_run_name(f"DEC_rollout_ro{days}_m{members}", config_state["processor"].split("/")[0], get_run_id())
    run_path = PATH_MODELS / run_name

    # A job restarted after a crash or a time limit always resumes exactly where its run stopped
    state_path = run_path / "last" / "state.pt"
    state      = None
    if state_path.exists():
        state    = load_state(state_path, device)
        decoders = load_weights(decoders, run_path / "last", device=str(device)).train()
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
                "Cluster"         : config_cluster,
                "Hyperparameters" : get_wandb_hyperparameters(config_training),
            },
        )
        wandb.define_metric("*", step_metric="Informations/Steps Update")
    else:
        wandb.init(mode="disabled")

    update_logged               = wandb.run.summary.get("Informations/Steps Update", 0) if rank == 0 else 0
    steps_gradient_accumulation = max(1, math.ceil(batch_size_per_step / samples_per_step))
    optimizer_step              = 0 if state is None else state["optimizer_step"]

    # Trajectories of the training split, and fixed ones of the validation split spread over the years
    datasets    = [RolloutDataset("training", processor_states(config_state), days), RolloutDataset("validation", processor_states(config_state), days)]
    datasets[1] = Subset(datasets[1], get_fixed_indices(len(datasets[1]), samples_validation))
    dataloaders = []
    for dataset, shuffle, workers in zip(datasets, (True, False), (config_training["num_workers"], 2), strict=True):
        sampler = DistributedSampler(dataset, world_size, rank, shuffle=shuffle, seed=optimizer_step) if is_distributed else None
        dataloaders.append(DataLoader(
            dataset,
            batch_size         = batch_size_per_gpu,
            shuffle            = shuffle and sampler is None,
            sampler            = sampler,
            num_workers        = workers,
            pin_memory         = True,
            drop_last          = shuffle,
            worker_init_fn     = _init_worker,
            persistent_workers = True,
        ))

    # The workers are forked once, now, and kept: forked later in a busy process, they aborted (LLVM pthread_join)
    iter(dataloaders[1])
    dataloader_training = infinite_dataloader(dataloaders[0], batches=(steps_update - optimizer_step) * steps_gradient_accumulation, is_distributed=is_distributed)

    if is_distributed:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        decoders   = DDP(decoders, broadcast_buffers=False, gradient_as_bucket_view=True, **ddp_kwargs)
    raw_decoders = decoders.module if hasattr(decoders, "module") else decoders

    optimizer = SOAP(decoders.parameters(), lr=config_training["learning_rate_peak"], max_precond_size=1024)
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

    losses_accumulator   = [0.0, 0.0]
    losses_logging       = [0.0, 0.0]
    loss_validation_best = float("inf") if state is None else state["loss_validation_best"]
    losses_validation    = []           if state is None else state["losses_validation"]

    for step, batch in enumerate(dataloader_training):

        # The losses are backpropagated day by day, the gradients being synchronized at the last day of an update only
        is_last_accumulation_step = (step + 1) % steps_gradient_accumulation == 0
        loss_s, loss_o            = forward_loss(rollout, decoders, batch, members, masks, device, backward=1 / steps_gradient_accumulation, no_sync=not is_last_accumulation_step)
        losses_accumulator        = [losses_accumulator[0] + loss_s / steps_gradient_accumulation, losses_accumulator[1] + loss_o / steps_gradient_accumulation]

        if not is_last_accumulation_step:
            continue

        gradient_norm      = safe_gradient_step(optimizer=optimizer, grad_clip=1.0)
        losses_logging     = [a + b for a, b in zip(losses_logging, losses_accumulator, strict=True)]
        losses_accumulator = [0.0, 0.0]
        optimizer_step    += 1
        scheduler.step()

        if config_wandb["mode"] == "disabled":
            print(f"Step {optimizer_step:6d} | CRPS: {sum(losses_logging):.4f} | γ: {scheduler.get_last_lr()[0]:.6f} | ∇: {gradient_norm:.4f}", flush=True)

        if optimizer_step % config_training["steps_logging"] == 0:
            loss_s, loss_o = (loss / config_training["steps_logging"] for loss in losses_logging)
            losses_logging = [0.0, 0.0]
            if is_distributed:
                loss_s, loss_o = reduce_mean(loss_s, device), reduce_mean(loss_o, device)
            if rank == 0 and optimizer_step > update_logged:
                wandb.log({
                    "Training/Loss"              : loss_s + loss_o,
                    "Training/CRPS Surface"      : loss_s,
                    "Training/CRPS Ocean"        : loss_o,
                    "Informations/Steps Update"  : optimizer_step,
                    "Informations/Gradient Norm" : gradient_norm,
                    "Informations/Learning Rate" : scheduler.get_last_lr()[0],
                })

        # Validation on the same trajectories each time, the noise of the processor being fixed too
        if optimizer_step % config_training["steps_validation"] == 0 or optimizer_step == steps_update:
            decoders.eval()
            losses = [0.0, 0.0]
            with torch.no_grad(), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.manual_seed(0)
                for batch in dataloaders[1]:
                    loss_s, loss_o = forward_loss(rollout, decoders, batch, members, masks, device)
                    losses = [losses[0] + loss_s / len(dataloaders[1]), losses[1] + loss_o / len(dataloaders[1])]
            decoders.train()

            if is_distributed:
                losses = [reduce_mean(loss, device) for loss in losses]
            loss_validation = sum(losses)
            losses_validation.append(loss_validation)

            if rank == 0:
                if optimizer_step >= update_logged:
                    wandb.log({
                        "Validation/Loss"           : loss_validation,
                        "Validation/CRPS Surface"   : losses[0],
                        "Validation/CRPS Ocean"     : losses[1],
                        "Informations/Steps Update" : optimizer_step,
                    })

                # Each decoder is saved on its own, as the diagnostics load it
                if config_state["saving"] and loss_validation < loss_validation_best:
                    save(raw_decoders.surface, config_s, PATH_MODELS / f"{run_name}_surface" / "best-validation")
                    save(raw_decoders.ocean, config_o, PATH_MODELS / f"{run_name}_ocean" / "best-validation")
            loss_validation_best = min(loss_validation_best, loss_validation)

        if config_state["saving"] and rank == 0 and (optimizer_step % config_training["steps_checkpoint"] == 0 or optimizer_step == steps_update):
            save(raw_decoders, {}, run_path / "last")
            save_state(state_path, {
                "optimizer_step"       : optimizer_step,
                "optimizer"            : optimizer.state_dict(),
                "scheduler"            : scheduler.state_dict(),
                "losses_validation"    : losses_validation,
                "loss_validation_best" : loss_validation_best,
            })

    wandb.finish()
    if is_distributed:
        dist.destroy_process_group()


def processor_states(config_state: dict) -> int:
    r"""Read the number of previous states given to the processor.

    Arguments:
        config_state : Checkpoints of the processor and of the decoders.

    Returns:
        states : Number of previous states N.
    """

    return load_config(PATH_MODELS / config_state["processor"]).get("input_states", 2)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Fine-tune the decoders on the trajectories of a frozen processor.")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to the .yml configuration, e.g. configs/decoder/decoders-rollout.yml.")
    parser.add_argument("--backend", "-b", type=str, default="slurm", choices=["slurm", "async"], help="Computation backend, 'slurm' for the cluster and 'async' for local execution.")

    args   = parser.parse_args()
    config = load_configuration(args.config)[0]

    def train() -> None:
        r"""Fine-tune the decoders of the configuration."""

        training(
            config_state    = config["State"],
            config_training = config["Training"],
            config_wandb    = config["WandB"],
            config_cluster  = config["Cluster"],
        )

    if args.backend == "async":
        train()
    else:
        schedule_training(
            train,
            name           = "NEPT-DEC-ROLLOUT",
            config_cluster = config["Cluster"],
            modules        = [
                neptune.data,
                neptune.data.dataloader,
                neptune.data.dataset,
                neptune.data.latents,
                neptune.data.weights,
                neptune.loss,
                neptune.model.decoders,
                neptune.model.processor,
                neptune.training,
            ],
        )
