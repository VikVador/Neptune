r"""Train the latent processor forecasting the next latent surface and ocean states, an FGN trained with the CRPS or a
flow trained by flow matching or MeanFlow."""

import argparse
import math
import time
import torch
import torch.distributed as dist
import wandb

from albus.metrics import continuous_ranked_probability_score
from omegaconf import OmegaConf
from pathlib import Path
from shaggy.dataloader import get_fixed_indices, infinite_dataloader
from shaggy.distributed import reduce_mean, setup_distributed
from shaggy.optimizers.gradients import safe_gradient_step
from shaggy.optimizers.soap import SOAP
from shaggy.schedulers import warmup_cosine_decay
from shaggy.tools import load_config, load_weights, save
from shaggy.training import load_state, save_state
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

import neptune.data
import neptune.data.latents
import neptune.model.flow
import neptune.model.processor
import neptune.training

from neptune.config import PATH_MODELS
from neptune.data.latents import get_latent_dataloaders
from neptune.model.flow import FlowProcessor
from neptune.model.processor import Processor, ProcessorRollout
from neptune.tools import (
    generate_run_name,
    get_wandb_hyperparameters,
    load_configuration,
    schedule_training,
)
from neptune.training import get_run_id, has_converged, submit_resume


# fmt: off
#
def _processor(config: dict) -> Processor:
    r"""Build the processor of a configuration, an FGN or a flow trained by flow matching or MeanFlow.

    Arguments:
        config : Constructor kwargs, with the method "fgn", "flow", "meanflow" or "imeanflow" (FGN if absent).

    Returns:
        model : Processor.
    """

    config = dict(config)
    method = config.pop("method", "fgn")
    assert method in ("fgn", "flow", "meanflow", "imeanflow"), (
        f"ERROR - method must be fgn, flow, meanflow or imeanflow, got {method}."
    )

    if method == "fgn":
        return Processor(**config)

    return FlowProcessor(meanflow="meanflow" in method, improved=method == "imeanflow", **config)


def _build_model(
    config_model    : dict,
    checkpoint_name : str | None,
    device          : torch.device,
) -> tuple[Processor, dict]:
    r"""Build a processor from scratch, or resume it from a checkpoint.

    Arguments:
        config_model    : Constructor kwargs of the processor, used when training from scratch, and its dropout and
                          checkpointing when fine-tuning a checkpoint.
        checkpoint_name : Name of the checkpoint to resume from (if applicable).
        device          : Target device.

    Returns:
        model  : Processor in training mode, on the target device.
        config : Constructor kwargs.
    """

    if checkpoint_name is not None:
        ckpt_path = PATH_MODELS / checkpoint_name
        # The dropout and the checkpointing of a fine-tuning come from its own configuration, the rest from the checkpoint
        config    = OmegaConf.to_container(load_config(ckpt_path))
        config    = {**config, **{key: config_model[key] for key in ("dropout", "checkpointing") if key in config_model}}
        model     = load_weights(_processor(config).to(device), ckpt_path, device=str(device)).train()
    else:
        config = config_model
        model  = _processor(config).to(device)

    return model, config


def validate(
    model      : torch.nn.Module,
    dataloader : torch.utils.data.DataLoader,
    members    : int,
    device     : torch.device,
) -> list[float]:
    r"""Compute the CRPS of fixed days, and the squared error of the flow of a flow, with the same noise each time.

    Arguments:
        model      : Processor, possibly wrapped by DDP.
        dataloader : Fixed days to forecast.
        members    : Number of ensemble members E per state.
        device     : Target device.

    Returns:
        losses : CRPS of the latent surface and ocean states, then for a flow the squared errors of its flow,
                 averaged over the days.
    """

    raw_model = model.module if hasattr(model, "module") else model
    flow      = isinstance(raw_model, FlowProcessor)

    model.eval()
    losses = [0.0] * (4 if flow else 2)
    with torch.no_grad(), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(0)
        for batch in dataloader:
            # One day at a time, the members of a whole batch and their CRPS not fitting next to the training
            for day in zip(*(t.split(1) for t in batch), strict=True):
                values = forward_loss(model, day, members, device)
                if flow:
                    values = (*values, *forward_loss(model, day, members, device, training=True)[2:])
                for i, value in enumerate(values):
                    losses[i] += value.item() / (len(dataloader) * len(batch[0]))
    model.train()

    return losses


def forward_loss(
    model    : torch.nn.Module,
    batch    : tuple,
    members  : int,
    device   : torch.device,
    training : bool = False,
) -> tuple[Tensor, Tensor]:
    r"""Forecast the next latent states of a batch with an ensemble and compute their fair CRPS, or the flow losses.

    Arguments:
        model    : Processor, possibly wrapped by DDP.
        batch    : Previous latents, forcing, date and next latents, from LatentDataset, a trajectory of K days
                   when the processor is a ProcessorRollout.
        members  : Number of ensemble members E per state.
        device   : Target device.
        training : Whether a flow returns its training losses, instead of the CRPS of its samples.

    Returns:
        loss_surface : CRPS of the latent surface states, averaged over the days, the channels and the grid, or the
                       training loss of the flow of the surface, followed by its unweighted squared error.
        loss_ocean   : CRPS of the latent ocean states, averaged over the days, the channels and the grid, or the
                       training loss of the flow of the ocean, followed by its unweighted squared error.
    """

    z_inp_s, z_inp_o, z_f, date, z_out_s, z_out_o = (t.to(device, non_blocking=True) for t in batch)

    # A flow is trained on the squared error of its velocity, going through the forward of DDP
    raw_model = model.module if hasattr(model, "module") else model
    if training and isinstance(raw_model, FlowProcessor):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            return model(z_inp_s, z_inp_o, z_f, date, z_out_s=z_out_s, z_out_o=z_out_o)

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        z_pred_s, z_pred_o = model(z_inp_s, z_inp_o, z_f, date, members=members)

    # A trajectory has a day axis K after the members, its CRPS being averaged over every day
    k = "K " if z_f.ndim == 5 else ""
    loss_surface = continuous_ranked_probability_score(
        z_out_s, z_pred_s.float(), dims=f"B E {k}C Y X", ensemble="E", reduce=f"B {k}C Y X"
    )
    loss_ocean = continuous_ranked_probability_score(
        z_out_o, z_pred_o.float(), dims=f"B E {k}C Z Y X", ensemble="E", reduce=f"B {k}C Z Y X"
    )

    return loss_surface, loss_ocean


def training(
    config_state    : dict,
    config_training : dict,
    config_model    : dict,
    config_wandb    : dict,
    config_cluster  : dict,
) -> None:
    r"""Launch the training of the latent processor.

    Arguments:
        config_state    : Saving option, checkpoint to resume from and whether its optimizer state is resumed too.
        config_training : Ensemble, batch sizes, optimizer steps, learning rate schedule, validation and stopping.
        config_model    : Architecture of the processor.
        config_wandb    : Weights & Biases entity, project and mode.
        config_cluster  : Slurm resources and number of jobs that may resume the training after the first one.
    """

    # Initialize distributed setup
    rank, local_rank, world_size, device, is_distributed = setup_distributed()

    # A job stopped by its time limit leaves the next one waiting in the queue, which resumes the same run
    if rank == 0:
        submit_resume(config_cluster["restarts"])

    (
        saving,
        checkpoint_name,
        resume_optimizer,
        members,
        members_validation,
        steps_update,
        steps_logging,
        steps_validation,
        steps_checkpoint,
        samples_validation,
        stopping_window,
        stopping_threshold,
        batch_size_per_step,
        batch_size_per_gpu,
        num_workers,
        in_memory,
        lr_start,
        lr_peak,
        lr_end,
        warmup_steps,
        years_training,
        samples_fit,
        rollout_days,
        samples_training,
    ) = (
        config_state["saving"],
        config_state["checkpoint_name"],
        config_state["resume_optimizer"],
        config_training["members"],
        config_training["members_validation"],
        config_training["steps_update"],
        config_training["steps_logging"],
        config_training["steps_validation"],
        config_training["steps_checkpoint"],
        config_training["samples_validation"],
        config_training["stopping_window"],
        config_training["stopping_threshold"],
        config_training["batch_size_per_step"],
        config_training["batch_size_per_gpu"],
        config_training["num_workers"],
        config_training["in_memory"],
        config_training["learning_rate_start"],
        config_training["learning_rate_peak"],
        config_training["learning_rate_end"],
        config_training["warmup_steps"],
        config_training.get("years_training"),
        config_training.get("samples_fit"),
        config_training.get("rollout_days", 1),
        config_training.get("samples_training"),
    )

    # Security
    method = config_model.get("method", "fgn")
    assert method != "fgn" or members > 1, f"ERROR - The fair CRPS compares the members of an ensemble, members must be > 1, got {members}."
    assert method == "fgn" or rollout_days == 1, "ERROR - The flows are trained on a single day, rollout_days must be 1."
    # Each GPU reads its share of the fixed days, whole batches only: any other number would drop days without a word
    samples_per_step = batch_size_per_gpu * world_size
    assert samples_validation % samples_per_step == 0, f"ERROR - samples_validation counts the days of all the GPUs, it must be a multiple of {samples_per_step}, got {samples_validation}."

    # The model is loaded from a checkpoint or built from scratch
    model, config = _build_model(config_model, checkpoint_name, device)

    # The Weights & Biases run is named after the architecture, the jobs of a same training sharing its name
    previous_name = None if checkpoint_name is None else Path(checkpoint_name).parts[0]
    # The target is the state (z) or the increment (dz), the positions coming from RoPE only or from the static fields only
    positions     = "_ropeonly" if config.get("rope", False) else "_norope"
    target        = "dz" if config.get("increments", True) else "z"
    years         = "" if years_training is None else f"_y{min(years_training)}" + ("" if len(years_training) == 1 else f"-{max(years_training)}")
    kind          = "cells" if method == "fgn" else method
    metric        = "CRPS" if method == "fgn" else "MSE"
    run_name      = generate_run_name(f"PRO_{kind}_hc{config.get('hid_channels', 1024)}_hb{config.get('hid_blocks', 16)}_ff{config.get('ffn_factor', 4)}{positions}_{target}{years}{f'_ro{rollout_days}' if rollout_days > 1 else ''}{f'_m{members}' if method == 'fgn' and members != 2 else ''}", previous_name, get_run_id())
    run_path      = PATH_MODELS / run_name

    # A job restarted after a crash or a time limit always resumes exactly where its run stopped
    state_path = run_path / "last" / "state.pt"
    state      = None
    if state_path.exists():
        state = load_state(state_path, device)
        model = load_weights(model, run_path / "last", device=str(device)).train()
        if rank == 0:
            print(f"Resuming {run_name} at update {state['optimizer_step']}", flush=True)
    elif checkpoint_name is not None and resume_optimizer:
        state_path_resumed = PATH_MODELS / checkpoint_name / "state.pt"
        assert state_path_resumed.exists(), f"ERROR - No optimizer state in {checkpoint_name}, use its last/ folder or resume_optimizer: false."
        state = load_state(state_path_resumed, device)

    if rank == 0:
        wandb.init(
            **config_wandb,
            name=run_name,
            id=run_name,
            resume="allow",
            config={
                "State"           : config_state,
                "Training"        : config_training,
                "Model"           : config,
                "Cluster"         : config_cluster,
                "Hyperparameters" : get_wandb_hyperparameters({**config_training, **config}),
            },
        )
        wandb.log({
            "Informations/Trainable Parameters [M]" : sum(p.numel() for p in model.parameters()) / 1e6,
            "Informations/Tokens"                   : len(model.positions),
        })
        wandb.define_metric("*", step_metric="Informations/Steps Update")
    else:
        wandb.init(mode="disabled")

    # The updates redone after a resume are not logged again, so that the curves continue from their last point
    update_logged = wandb.run.summary.get("Informations/Steps Update", 0) if rank == 0 else 0

    # Number of steps to accumulate gradients before updating model parameters
    steps_gradient_accumulation = max(1, math.ceil(batch_size_per_step / (batch_size_per_gpu * world_size)))
    optimizer_step              = 0 if state is None else state["optimizer_step"]

    dataloader_training, dataloader_validation, _ = get_latent_dataloaders(
        batch_size         = batch_size_per_gpu,
        num_workers        = num_workers,
        input_states       = config.get("input_states", 2),
        in_memory          = in_memory,
        years_training     = years_training,
        samples_validation = samples_validation,
        rank               = rank,
        world_size         = world_size,
        is_distributed     = is_distributed,
        seed               = optimizer_step,
        output_states      = rollout_days,
        samples_training   = samples_training,
    )

    # Fixed training days, to follow how well the training days themselves are fitted
    dataloader_fit = None
    if samples_fit is not None:
        dataset_fit    = Subset(dataloader_training.dataset, get_fixed_indices(len(dataloader_training.dataset), samples_fit))
        sampler_fit    = DistributedSampler(dataset_fit, world_size, rank, shuffle=False) if is_distributed else None
        dataloader_fit = DataLoader(dataset_fit, batch_size=batch_size_per_gpu, sampler=sampler_fit, num_workers=num_workers)

    dataloader_training = infinite_dataloader(
        dataloader_training,
        batches        = (steps_update - optimizer_step) * steps_gradient_accumulation,
        is_distributed = is_distributed,
    )

    # A trajectory is forecasted in a single forward of a wrapper, as DDP expects, each day being recomputed
    if rollout_days > 1:
        model = ProcessorRollout(model, checkpointing=True)

    # The noise and the dates are identical on every process, so the buffers are not broadcast
    if is_distributed:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        model      = DDP(model, broadcast_buffers=False, gradient_as_bucket_view=True, **ddp_kwargs)

    # Setting up training tools
    optimizer = SOAP(
        model.parameters(),
        lr=lr_peak,
        max_precond_size=1024,
    )

    scheduler = warmup_cosine_decay(
        optimizer    = optimizer,
        lr_start     = lr_start,
        lr_peak      = lr_peak,
        lr_end       = lr_end,
        warmup_steps = warmup_steps,
        total_steps  = steps_update,
    )

    # The learning rate schedule and the moments of the optimizer come back with a state, not with the weights alone
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    losses_accumulator       = [0.0, 0.0]
    losses_logging           = [0.0, 0.0]
    loss_training_window     = 0.0
    updates_training_window  = 0
    gradient_norm            = float("inf")
    samples_seen             = 0   if state is None else state["samples_seen"]
    losses_validation        = []  if state is None else state["losses_validation"]
    loss_validation_best     = float("inf") if state is None else state["loss_validation_best"]
    loss_training_best       = float("inf") if state is None else state["loss_training_best"]
    time_training            = 0.0 if state is None else state.get("time_training", 0.0)
    raw_model                = model.module if hasattr(model, "module") else model
    raw_model                = raw_model.processor if isinstance(raw_model, ProcessorRollout) else raw_model

    # Waiting for processes to be ready
    if is_distributed:
        dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)

    time_start = time.perf_counter()
    for step, batch in enumerate(dataloader_training):

        # Forward pass and loss, the surface and the ocean weighing the same
        # A flow logs the unweighted squared errors of its flow, the FGN its CRPS
        losses                   = forward_loss(model, batch, members, device, training=True)
        loss_surface, loss_ocean = losses[:2]
        loss                     = (loss_surface + loss_ocean) / steps_gradient_accumulation
        samples_seen            += batch_size_per_gpu * world_size

        losses_accumulator[0] += losses[-2].item() / steps_gradient_accumulation
        losses_accumulator[1] += losses[-1].item() / steps_gradient_accumulation

        # Only sync gradients on last accumulation step
        is_last_accumulation_step = ((step + 1) % steps_gradient_accumulation == 0)

        if is_distributed and not is_last_accumulation_step:
            with model.no_sync():
                loss.backward()
        else:
            loss.backward()

        # Cleaning up memory
        del batch, loss, losses, loss_surface, loss_ocean

        if not is_last_accumulation_step:
            continue

        # Optimization step
        gradient_norm            = safe_gradient_step(optimizer=optimizer, grad_clip=1.0)
        loss_step                = sum(losses_accumulator)
        losses_logging           = [a + b for a, b in zip(losses_logging, losses_accumulator, strict=True)]
        loss_training_window    += loss_step
        updates_training_window += 1
        losses_accumulator       = [0.0, 0.0]
        optimizer_step          += 1
        scheduler.step()

        # The training time excludes the validations and the checkpoints
        time_training += time.perf_counter() - time_start
        if is_distributed:
            time_training = reduce_mean(time_training, device)
        learning_rate = optimizer.param_groups[0]["lr"]

        # Logging to console if not using WandB
        if config_wandb["mode"] == "disabled":
            print(f"Step {optimizer_step:6d} | Loss: {loss_step:.4f} | γ: {learning_rate:.6f} | ∇: {gradient_norm:.4f}")

        # Logging results, averaged over the logging window and the processes
        if optimizer_step % steps_logging == 0:
            loss_surface_mean, loss_ocean_mean = (loss / steps_logging for loss in losses_logging)
            losses_logging                     = [0.0, 0.0]

            if is_distributed:
                loss_surface_mean = reduce_mean(loss_surface_mean, device)
                loss_ocean_mean   = reduce_mean(loss_ocean_mean, device)

            if rank == 0 and optimizer_step > update_logged:
                wandb.log({
                    "Training/Loss"              : loss_surface_mean + loss_ocean_mean,
                    f"Training/{metric} Surface" : loss_surface_mean,
                    f"Training/{metric} Ocean"   : loss_ocean_mean,
                    "Informations/Steps Update"  : optimizer_step,
                    "Informations/Samples Seen"  : samples_seen,
                    "Informations/Gradient Norm" : gradient_norm,
                    "Informations/Learning Rate" : learning_rate,
                    "Informations/Training Time [min]" : time_training / 60,
                })

        # Validation, on the same days and with the same noise each time, and saving the best models
        stop = False
        if optimizer_step % steps_validation == 0:
            losses     = validate(model, dataloader_validation, members_validation, device)
            losses_fit = None if dataloader_fit is None else validate(model, dataloader_fit, members_validation, device)

            # The training loss of one batch is noisy, the mean since the last validation is what gets compared
            loss_training           = loss_training_window / updates_training_window
            loss_training_window    = 0.0
            updates_training_window = 0

            if is_distributed:
                losses        = [reduce_mean(loss, device) for loss in losses]
                losses_fit    = None if losses_fit is None else [reduce_mean(loss, device) for loss in losses_fit]
                loss_training = reduce_mean(loss_training, device)

            loss_validation = sum(losses[:2])
            losses_validation.append(loss_validation)

            if rank == 0:
                # A job can stop during a validation, after logging the training loss of this same update
                if optimizer_step >= update_logged:
                    wandb.log({
                        "Validation/Loss"                  : loss_validation,
                        "Validation/CRPS Surface"          : losses[0],
                        "Validation/CRPS Ocean"            : losses[1],
                        "Informations/Steps Update"        : optimizer_step,
                        "Informations/Training Time [min]" : time_training / 60,
                    })
                    if len(losses) == 4:
                        wandb.log({
                            "Validation/MSE Surface"    : losses[2],
                            "Validation/MSE Ocean"      : losses[3],
                            "Informations/Steps Update" : optimizer_step,
                        })
                    if losses_fit is not None:
                        wandb.log({
                            "Fit/Loss"                  : sum(losses_fit[:2]),
                            "Fit/CRPS Surface"          : losses_fit[0],
                            "Fit/CRPS Ocean"            : losses_fit[1],
                            "Informations/Steps Update" : optimizer_step,
                        })
                        if len(losses_fit) == 4:
                            wandb.log({
                                "Fit/MSE Surface"           : losses_fit[2],
                                "Fit/MSE Ocean"             : losses_fit[3],
                                "Informations/Steps Update" : optimizer_step,
                            })

                if saving and loss_validation < loss_validation_best:
                    save(raw_model, config, run_path / "best-validation")
                if saving and loss_training < loss_training_best:
                    save(raw_model, config, run_path / "best-training")

            loss_validation_best = min(loss_validation_best, loss_validation)
            loss_training_best   = min(loss_training_best, loss_training)

            # Every process reads the same reduced losses, so that they all stop at the same update
            stop = stopping_window is not None and has_converged(losses_validation, stopping_window, stopping_threshold)

        # Everything needed to resume from this exact update, also written at the very end to continue a finished run
        is_last = stop or optimizer_step == steps_update
        if saving and rank == 0 and (optimizer_step % steps_checkpoint == 0 or is_last):
            save(raw_model, config, run_path / "last")
            save_state(state_path, {
                "optimizer_step"       : optimizer_step,
                "samples_seen"         : samples_seen,
                "optimizer"            : optimizer.state_dict(),
                "scheduler"            : scheduler.state_dict(),
                "losses_validation"    : losses_validation,
                "loss_validation_best" : loss_validation_best,
                "loss_training_best"   : loss_training_best,
                "time_training"        : time_training,
            })

        if stop:
            if rank == 0:
                wandb.log({"Informations/Stopped Early": 1, "Informations/Steps Update": optimizer_step})
            break

        time_start = time.perf_counter()

    # Closing run
    wandb.finish()
    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Launch the training of the latent processor.")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to the .yml configuration of the processor, e.g. configs/processor/processor-v4.yml.",
    )

    parser.add_argument(
        "--backend",
        "-b",
        type=str,
        default="slurm",
        choices=["slurm", "async"],
        help="Computation backend, 'slurm' for cluster-based scheduling and 'async' for local execution.",
    )

    args           = parser.parse_args()
    config         = load_configuration(args.config)[0]
    config_cluster = config["Cluster"]

    def train() -> None:
        r"""Train the processor of the configuration."""

        training(
            config_state    = config["State"],
            config_training = config["Training"],
            config_model    = config["Model"],
            config_wandb    = config["WandB"],
            config_cluster  = config_cluster,
        )

    # Local
    if args.backend == "async":
        train()

    # Cluster
    else:
        schedule_training(
            train,
            name           = "NEPT-PRO",
            config_cluster = config_cluster,
            modules        = [
                neptune.data,
                neptune.data.latents,
                neptune.model.flow,
                neptune.model.processor,
                neptune.training,
            ],
        )
