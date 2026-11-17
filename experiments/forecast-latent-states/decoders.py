r"""Launch the training of the deterministic decoder of a group of variables, from its latents back to its states."""

import argparse
import dask
import math
import torch
import torch.distributed as dist
import wandb

from omegaconf import OmegaConf
from pathlib import Path
from shaggy.dataloader import get_fixed_indices, infinite_dataloader
from shaggy.distributed import reduce_mean, setup_distributed
from shaggy.optimizers.gradients import safe_gradient_step
from shaggy.optimizers.soap import SOAP
from shaggy.schedulers import warmup_cosine_decay
from shaggy.tools import load_config, load_weights, save
from shaggy.training import has_stagnated, load_state, save_state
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
import neptune.model.encoders
import neptune.training

from neptune.config import PATH_MODELS
from neptune.data.dataloader import _init_worker
from neptune.data.latents import DecoderDataset
from neptune.data.weights import get_weights_mask
from neptune.loss import loss_mse_columns, loss_mse_levels
from neptune.model.decoders import Decoder
from neptune.tools import (
    generate_run_name,
    get_wandb_hyperparameters,
    load_configuration,
    schedule_training,
)
from neptune.training import get_run_id, submit_resume

# fmt: off
#
# ----- Losses of the decoders, every one of them being logged at each validation
#
LOSSES = {
    "levels"  : loss_mse_levels,
    "columns" : loss_mse_columns,
}


def _build_model(
    config_model    : dict,
    checkpoint_name : str | None,
    device          : torch.device,
) -> tuple[Decoder, dict]:
    r"""Build a decoder from scratch, or resume it from a checkpoint.

    Arguments:
        config_model    : Constructor kwargs of the decoder (group, ...), used when training from scratch, and its
                          dropout when fine-tuning a checkpoint.
        checkpoint_name : Name of the checkpoint to resume from (if applicable).
        device          : Target device.

    Returns:
        model  : Decoder in training mode, on the target device.
        config : Constructor kwargs.
    """

    if checkpoint_name is not None:
        ckpt_path = PATH_MODELS / checkpoint_name
        # The dropout of a fine-tuning comes from its own configuration, the other kwargs from the checkpoint
        config    = OmegaConf.to_container(load_config(ckpt_path))
        config    = {**config, **{key: config_model[key] for key in ("dropout",) if key in config_model}}
        model     = load_weights(Decoder(**config).to(device), ckpt_path, device=str(device)).train()
    else:
        config = config_model
        model  = Decoder(**config).to(device)

    return model, config


def forward_loss(
    model         : torch.nn.Module,
    batch         : tuple,
    mask          : Tensor,
    device        : torch.device,
    memory_format : torch.memory_format,
    losses        : tuple[str, ...] = ("levels",),
) -> dict[str, Tensor]:
    r"""Decode the latents of a batch and compute the mean squared errors with their states.

    Arguments:
        model         : Decoder, possibly wrapped by DDP.
        batch         : Standardized latents and states, from DecoderDataset.
        mask          : Land/sea mask of the group, 1 on sea (1, [Z,] Y, X).
        device        : Target device.
        memory_format : Layout of the latents in memory, the channels last during the training.
        losses        : Names of the losses to compute, 'levels' (each variable and level weighing the same) or
                        'columns' (each water column of a variable weighing the same, ocean only).

    Returns:
        losses : Mean squared error over the sea of each name.
    """

    z, x = batch
    z, x = z.to(device, memory_format=memory_format), x.to(device)

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
        x_pred = model(z)

    return {name: LOSSES[name](x, x_pred.float(), mask) for name in losses}


def get_decoder_dataloaders(
    group              : str,
    batch_size         : int,
    num_workers        : int,
    prefetch_factor    : int,
    batches            : int,
    samples_validation : int,
    rank               : int,
    world_size         : int,
    is_distributed     : bool,
    seed               : int,
) -> tuple[DataLoader, DataLoader]:
    r"""Build the training and validation dataloaders of the latents and states of a group.

    Arguments:
        group              : Group of variables, 'surface' or 'ocean'.
        batch_size         : Number of days per batch (per GPU in distributed mode).
        num_workers        : Number of worker processes of the training loader, at most 2 for the validation one.
        prefetch_factor    : Number of batches prefetched per worker.
        batches            : Number of training batches still to draw, the training loader being infinite.
        samples_validation : Number of fixed validation days over all the GPUs.
        rank               : Global rank of the current process (distributed mode).
        world_size         : Total number of processes (distributed mode).
        is_distributed     : Whether to split each dataloader between the processes.
        seed               : Seed of the distributed shuffling, changed when a training resumes.

    Returns:
        dataloader_training   : Shuffled training days, without end.
        dataloader_validation : Fixed validation days, spread over the split.
    """

    datasets = [DecoderDataset("training", group), DecoderDataset("validation", group)]

    # The same validation days at every validation, evenly spread over the split
    datasets[1] = Subset(datasets[1], get_fixed_indices(len(datasets[1]), samples_validation))

    # The validation needs fewer workers, each worker holding its own copy of the large arrays in memory
    dataloaders = []
    for dataset, shuffle, workers in zip(datasets, (True, False), (num_workers, min(num_workers, 2)), strict=True):
        sampler = DistributedSampler(dataset, world_size, rank, shuffle=shuffle, seed=seed) if is_distributed else None
        dataloaders.append(DataLoader(
            dataset,
            batch_size         = batch_size,
            shuffle            = shuffle and sampler is None,
            sampler            = sampler,
            num_workers        = workers,
            prefetch_factor    = prefetch_factor if workers > 0 else None,
            pin_memory         = True,
            drop_last          = shuffle,
            worker_init_fn     = _init_worker,
            persistent_workers = workers > 0,
        ))

    # The workers are forked once, now, and kept: forked later in a busy process, they aborted (LLVM pthread_join)
    if num_workers > 0:
        iter(dataloaders[1])

    dataloaders[0] = infinite_dataloader(dataloaders[0], batches=batches, is_distributed=is_distributed)

    return tuple(dataloaders)


def training(
    config_state    : dict,
    config_training : dict,
    config_model    : dict,
    config_wandb    : dict,
    config_cluster  : dict,
) -> None:
    r"""Launch the training of the decoder of a group of variables.

    Arguments:
        config_state    : Saving option, checkpoint to resume from and whether its optimizer state is resumed too.
        config_training : Batch sizes, optimizer steps, learning rate schedule, validation and stopping.
        config_model    : Group of variables, latent channels and architecture of the decoder.
        config_wandb    : Weights & Biases entity, project and mode.
        config_cluster  : Slurm resources and number of jobs that may resume the training after the first one.
    """

    # Initialize distributed setup
    rank, local_rank, world_size, device, is_distributed = setup_distributed()

    # A job stopped by its time limit leaves the next one waiting in the queue, which resumes the same run
    if rank == 0:
        submit_resume(config_cluster["restarts"])

    # Prevent xarray/dask deadlocks inside DataLoader workers
    dask.config.set(scheduler="synchronous")

    group = config_model["group"]

    (
        saving,
        checkpoint_name,
        resume_optimizer,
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
        prefetch_factor,
        lr_start,
        lr_peak,
        lr_end,
        warmup_steps,
    ) = (
        config_state["saving"],
        config_state["checkpoint_name"],
        config_state["resume_optimizer"],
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
        config_training["prefetch_factor"],
        config_training["learning_rate_start"],
        config_training["learning_rate_peak"],
        config_training["learning_rate_end"],
        config_training["warmup_steps"],
    )
    loss_name = config_training.get("loss", "levels")

    # Security
    assert loss_name in LOSSES, f"ERROR - loss must be one of {list(LOSSES)}, got {loss_name}."
    assert loss_name == "levels" or group == "ocean", f"ERROR - The surface has no water columns, use the 'levels' loss, got {loss_name}."

    # Security
    # Each GPU reads its share of the fixed days, whole batches only: any other number would drop days without a word
    samples_per_step = batch_size_per_gpu * world_size
    assert samples_validation % samples_per_step == 0, f"ERROR - samples_validation counts the days of all the GPUs, it must be a multiple of {samples_per_step}, got {samples_validation}."

    # The model is loaded from a checkpoint or built from scratch
    model, config = _build_model(config_model, checkpoint_name, device)

    # Land/sea mask of the group, computed once
    mask_surface, mask_ocean = get_weights_mask(device=device)
    mask = mask_surface if group == "surface" else mask_ocean

    # The Weights & Biases run is named after the architecture, the jobs of a same training sharing its name
    previous_name = None if checkpoint_name is None else Path(checkpoint_name).parts[0]
    run_name      = generate_run_name(f"DEC_{group}_lc{model.lat_channels}_hc{config['hid_channels'][-1]}_hb{sum(config['hid_blocks'])}", previous_name, get_run_id())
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
        })
        wandb.define_metric("*", step_metric="Informations/Steps Update")
    else:
        wandb.init(mode="disabled")

    # The updates redone after a resume are not logged again, so that the curves continue from their last point
    update_logged = wandb.run.summary.get("Informations/Steps Update", 0) if rank == 0 else 0

    # Number of steps to accumulate gradients before updating model parameters
    steps_gradient_accumulation = max(1, math.ceil(batch_size_per_step / (batch_size_per_gpu * world_size)))
    optimizer_step              = 0 if state is None else state["optimizer_step"]

    # Each sample is the latent of a day and its state
    dataloader_training, dataloader_validation = get_decoder_dataloaders(
        group              = group,
        batch_size         = batch_size_per_gpu,
        num_workers        = num_workers,
        prefetch_factor    = prefetch_factor,
        batches            = (steps_update - optimizer_step) * steps_gradient_accumulation,
        samples_validation = samples_validation,
        rank               = rank,
        world_size         = world_size,
        is_distributed     = is_distributed,
        seed               = optimizer_step,
    )

    # The convolutions run faster in bfloat16 with the channels last, a layout of the training only: the shapes do
    # not change, and a saved decoder loads back with the usual layout
    spatial       = len(model.shape)
    memory_format = torch.channels_last if spatial == 2 else torch.channels_last_3d
    for parameter in model.parameters():
        if parameter.dim() == spatial + 2:
            parameter.data = parameter.data.contiguous(memory_format=memory_format)

    # The network is compiled at its first batch, its normalizations and activations fused around the convolutions
    model.compile()

    # Masks and meshes are identical on every process, so they are not broadcast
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

    loss_accumulator         = 0.0
    loss_logging_accumulator = 0.0
    loss_training_window     = 0.0
    updates_training_window  = 0
    gradient_norm            = float("inf")
    samples_seen             = 0   if state is None else state["samples_seen"]
    losses_validation        = []  if state is None else state["losses_validation"]
    loss_validation_best     = float("inf") if state is None else state["loss_validation_best"]
    loss_training_best       = float("inf") if state is None else state["loss_training_best"]
    raw_model                = model.module if hasattr(model, "module") else model

    # Waiting for processes to be ready
    if is_distributed:
        dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)

    for step, batch in enumerate(dataloader_training):

        # Forward pass and loss
        loss = forward_loss(model, batch, mask, device, memory_format, (loss_name,))[loss_name]
        samples_seen += batch_size_per_gpu * world_size

        # Gradient accumulation
        loss              = loss / steps_gradient_accumulation
        loss_accumulator += loss.item()

        # Only sync gradients on last accumulation step
        is_last_accumulation_step = ((step + 1) % steps_gradient_accumulation == 0)

        if is_distributed and not is_last_accumulation_step:
            with model.no_sync():
                loss.backward()
        else:
            loss.backward()

        # Cleaning up memory
        del batch, loss

        if not is_last_accumulation_step:
            continue

        # Optimization step
        gradient_norm             = safe_gradient_step(optimizer=optimizer, grad_clip=1.0)
        loss_step                 = loss_accumulator
        loss_logging_accumulator += loss_accumulator
        loss_training_window     += loss_accumulator
        updates_training_window  += 1
        loss_accumulator          = 0.0
        optimizer_step           += 1
        scheduler.step()

        # Logging to console if not using WandB
        if config_wandb["mode"] == "disabled":
            print(f"Step {optimizer_step:6d} | Loss: {loss_step:.4f} | γ: {scheduler.get_last_lr()[0]:.6f} | ∇: {gradient_norm:.4f}")

        # Logging results, averaged over the logging window and the processes
        if optimizer_step % steps_logging == 0:
            loss_mean                = loss_logging_accumulator / steps_logging
            loss_logging_accumulator = 0.0

            if is_distributed:
                loss_mean = reduce_mean(loss_mean, device)

            if rank == 0 and optimizer_step > update_logged:
                wandb.log({
                    "Training/Loss"              : loss_mean,
                    "Informations/Steps Update"  : optimizer_step,
                    "Informations/Samples Seen"  : samples_seen,
                    "Informations/Gradient Norm" : gradient_norm,
                    "Informations/Learning Rate" : scheduler.get_last_lr()[0],
                })

        # Validation, on the same days each time, and saving the best models
        stop = False
        if optimizer_step % steps_validation == 0:
            # Every loss is measured, the one of the training choosing the best model
            model.eval()
            names   = tuple(LOSSES) if group == "ocean" else ("levels",)
            metrics = dict.fromkeys(names, 0.0)
            with torch.no_grad():
                for batch in dataloader_validation:
                    for name, value in forward_loss(model, batch, mask, device, memory_format, names).items():
                        metrics[name] += value.item() / len(dataloader_validation)
            model.train()
            loss_validation = metrics[loss_name]

            # The training loss of one batch is noisy, the mean since the last validation is what gets compared
            loss_training           = loss_training_window / updates_training_window
            loss_training_window    = 0.0
            updates_training_window = 0

            if is_distributed:
                metrics         = {name: reduce_mean(value, device) for name, value in metrics.items()}
                loss_validation = metrics[loss_name]
                loss_training   = reduce_mean(loss_training, device)

            losses_validation.append(loss_validation)

            if rank == 0:
                # A job can stop during a validation, after logging the training loss of this same update
                if optimizer_step >= update_logged:
                    wandb.log({
                        "Validation/Loss"           : loss_validation,
                        **{f"Validation/MSE {name.capitalize()}": value for name, value in metrics.items()},
                        "Informations/Steps Update" : optimizer_step,
                    })

                if saving and loss_validation < loss_validation_best:
                    save(raw_model, config, run_path / "best-validation")
                if saving and loss_training < loss_training_best:
                    save(raw_model, config, run_path / "best-training")

            loss_validation_best = min(loss_validation_best, loss_validation)
            loss_training_best   = min(loss_training_best, loss_training)

            # Every process reads the same reduced losses, so that they all stop at the same update
            stop = stopping_window is not None and has_stagnated(losses_validation, stopping_window, stopping_threshold)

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
            })

        if stop:
            if rank == 0:
                wandb.log({"Informations/Stopped Early": 1, "Informations/Steps Update": optimizer_step})
            break

    # Closing run
    wandb.finish()
    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Launch the training of the decoder of a group of variables.")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to the .yml configuration of the decoder, e.g. configs/decoder/decoder-ocean.yml.",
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
        r"""Train the decoder of the configuration."""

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
            name           = f"NEPT-DEC-{config['Model']['group'].upper()}",
            config_cluster = config_cluster,
            modules        = [
                neptune.data,
                neptune.data.dataset,
                neptune.data.weights,
                neptune.data.dataloader,
                neptune.data.latents,
                neptune.loss,
                neptune.model.encoders,
                neptune.model.decoders,
                neptune.training,
            ],
        )
