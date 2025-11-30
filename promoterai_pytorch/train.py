"""PyTorch training script for PromoterAI."""

import argparse
import os
import math
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from model import PromoterAI, PromoterAIWithMLM
from dataset import PromoterDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train PromoterAI")
    # Data paths
    parser.add_argument("--tss_file", required=True, help="Path to TSS annotation TSV")
    parser.add_argument("--fasta_file", required=True, help="Path to reference genome FASTA")
    parser.add_argument("--bigwig_file", required=True, help="Path to bigwig file list TSV")
    parser.add_argument("--bigwig_dir", default=None, help="Directory containing bigwig files")

    # Model params
    parser.add_argument("--num_blocks", type=int, default=24)
    parser.add_argument("--model_dim", type=int, default=1024)
    parser.add_argument("--kernel_size", type=int, default=5)
    parser.add_argument("--input_length", type=int, default=20480)
    parser.add_argument("--output_length", type=int, default=4096)

    # Training params
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--grad_clip", type=float, default=0.1)
    parser.add_argument("--epoch_fraction", type=float, default=0.1, help="Fraction of data to use per epoch")

    # MLM params
    parser.add_argument("--with_mlm", action="store_true", help="Enable dual MLM+track objective")
    parser.add_argument("--mlm_weight", type=float, default=0.1, help="Weight for MLM loss")
    parser.add_argument("--mlm_mask_prob", type=float, default=0.15, help="Target masking fraction (10-15%)")
    parser.add_argument("--mlm_mean_span_length", type=float, default=5.0, help="Mean span length for MLM masking")

    # Output
    parser.add_argument("--output_dir", required=True, help="Output directory for checkpoints")
    parser.add_argument("--save_every", type=int, default=1, help="Save checkpoint every N epochs")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")

    # Distributed
    parser.add_argument("--local_rank", type=int, default=-1)

    # Memory and speed optimization
    parser.add_argument("--amp", action="store_true", help="Use automatic mixed precision")
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile() for faster execution")
    parser.add_argument("--grad_checkpoint", action="store_true", help="Use gradient checkpointing (saves memory, allows larger batches)")
    parser.add_argument("--channels_last", action="store_true", help="Use channels_last memory format for faster convolutions")

    # Wandb logging
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--wandb_project", type=str, default="promoterai", help="Wandb project name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Wandb run name")
    parser.add_argument("--wandb_entity", type=str, default=None, help="Wandb entity/team name")

    return parser.parse_args()


def setup_distributed():
    """Setup distributed training if available."""
    if "WORLD_SIZE" in os.environ:
        world_size = int(os.environ["WORLD_SIZE"])
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])

        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)

        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def get_lr_schedule_scale(epoch, total_epochs):
    """Linear warmup (10%), plateau (80%), linear cooldown (10%) - matches paper."""
    warmup_epochs = 0.1 * total_epochs
    cooldown_start = 0.9 * total_epochs

    if epoch < warmup_epochs:
        # Linear warmup: 0 -> 1 over first 10% of epochs
        return (epoch + 1) / warmup_epochs
    elif epoch >= cooldown_start:
        # Linear cooldown: 1 -> 0 over last 10% of epochs
        return (total_epochs - epoch) / (total_epochs - cooldown_start)
    else:
        # Plateau: full LR for middle 80%
        return 1.0


def compute_loss(model_output, batch, with_mlm=False, mlm_weight=0.1):
    """Compute combined track + MLM loss."""
    tracks_target = batch["tracks"]
    valid_mask = batch["valid"]

    if with_mlm:
        track_pred, mlm_logits = model_output
    else:
        track_pred = model_output
        mlm_logits = None

    # Track MSE loss (only for valid samples)
    track_loss = F.mse_loss(track_pred, tracks_target, reduction="none")
    track_loss = track_loss.mean(dim=(1, 2))  # (B,)
    track_loss = (track_loss * valid_mask.float()).sum() / valid_mask.float().sum().clamp(min=1)

    # MLM cross-entropy loss (only for masked positions in valid samples)
    mlm_loss = torch.tensor(0.0, device=track_loss.device)
    if mlm_logits is not None and with_mlm:
        mlm_mask = batch["mlm_mask"]  # (B, L)
        seq_original = batch["seq_original"]  # (B, 4, L)

        # Get target labels from original sequence
        targets = seq_original.argmax(dim=1)  # (B, L)

        # Only compute loss for masked positions in valid samples
        valid_mlm = mlm_mask & valid_mask.unsqueeze(1)
        if valid_mlm.any():
            mlm_loss = F.cross_entropy(
                mlm_logits[valid_mlm],  # (N, 4)
                targets[valid_mlm],     # (N,)
                reduction="mean"
            )

    total_loss = track_loss + mlm_weight * mlm_loss
    return total_loss, track_loss, mlm_loss


def train_epoch(model, loader, optimizer, device, with_mlm, mlm_weight, grad_clip, scaler=None, grad_accum=1, wandb_log=False, epoch=0, rank=0, current_lr=None):
    """Train for one epoch."""
    model.train()
    total_loss_sum = 0.0
    track_loss_sum = 0.0
    mlm_loss_sum = 0.0
    n_batches = 0
    use_amp = scaler is not None
    log_interval = 10  # Log every N batches

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(loader):
        # Move to device
        seq = batch["seq"].to(device)
        batch = {k: v.to(device) for k, v in batch.items()}

        # Determine if this is an accumulation step (no sync) or update step (sync)
        is_accumulating = (batch_idx + 1) % grad_accum != 0

        # Context manager for gradient sync control in DDP
        # Only sync gradients on the last accumulation step
        if hasattr(model, 'no_sync') and is_accumulating:
            context = model.no_sync()
        else:
            context = nullcontext()

        with context:
            # Forward with optional AMP
            with torch.amp.autocast('cuda', enabled=use_amp):
                if with_mlm:
                    output = model(seq, return_mlm=True)
                else:
                    output = model(seq)

                # Loss (scaled for gradient accumulation)
                total_loss, track_loss, mlm_loss = compute_loss(output, batch, with_mlm, mlm_weight)
                scaled_loss = total_loss / grad_accum

            # Backward with optional AMP
            if use_amp:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        # Optimizer step on accumulation boundary
        if not is_accumulating:
            if use_amp:
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            optimizer.zero_grad()

        total_loss_sum += total_loss.item()
        track_loss_sum += track_loss.item()
        mlm_loss_sum += mlm_loss.item()
        n_batches += 1

        # Real-time wandb logging (only on main process)
        if wandb_log and rank == 0 and (batch_idx + 1) % log_interval == 0:
            global_step = epoch * len(loader) + batch_idx
            wandb.log({
                "batch/total_loss": total_loss.item(),
                "batch/track_loss": track_loss.item(),
                "batch/mlm_loss": mlm_loss.item(),
                "batch/lr": current_lr,
                "batch/step": global_step,
                "batch/epoch_progress": (batch_idx + 1) / len(loader),
            }, step=global_step)

    # Handle any remaining accumulated gradients at end of epoch
    if n_batches % grad_accum != 0:
        if use_amp:
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        optimizer.zero_grad()

    return {
        "total_loss": total_loss_sum / n_batches,
        "track_loss": track_loss_sum / n_batches,
        "mlm_loss": mlm_loss_sum / n_batches,
    }


@torch.no_grad()
def validate(model, loader, device, with_mlm, mlm_weight, use_amp=False):
    """Validate the model."""
    model.eval()
    total_loss_sum = 0.0
    track_loss_sum = 0.0
    mlm_loss_sum = 0.0
    n_batches = 0

    for batch in loader:
        seq = batch["seq"].to(device)
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.amp.autocast('cuda', enabled=use_amp):
            if with_mlm:
                output = model(seq, return_mlm=True)
            else:
                output = model(seq)

            total_loss, track_loss, mlm_loss = compute_loss(output, batch, with_mlm, mlm_weight)

        total_loss_sum += total_loss.item()
        track_loss_sum += track_loss.item()
        mlm_loss_sum += mlm_loss.item()
        n_batches += 1

    return {
        "total_loss": total_loss_sum / n_batches,
        "track_loss": track_loss_sum / n_batches,
        "mlm_loss": mlm_loss_sum / n_batches,
    }


def main():
    args = parse_args()

    # Setup distributed
    is_distributed, rank, world_size, local_rank = setup_distributed()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if is_main:
        print(f"Training PromoterAI {'with' if args.with_mlm else 'without'} MLM")
        print(f"Distributed: {is_distributed}, World size: {world_size}")
        print(f"Device: {device}")

    # Initialize wandb (only on main process)
    use_wandb = args.wandb and WANDB_AVAILABLE and is_main
    if args.wandb and not WANDB_AVAILABLE:
        print("Warning: wandb requested but not installed. Install with: pip install wandb")
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config=vars(args),
            dir=args.output_dir,
        )
        print(f"Wandb initialized: {wandb.run.url}")

    # Create output directory
    output_dir = Path(args.output_dir)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)

    # Chromosome splits
    train_chroms = [f"chr{i}" for i in range(1, 21)]
    val_chroms = ["chr21", "chr22"]

    # Create datasets
    train_dataset = PromoterDataset(
        tss_file=args.tss_file,
        fasta_file=args.fasta_file,
        bigwig_file=args.bigwig_file,
        bigwig_dir=args.bigwig_dir,
        input_length=args.input_length,
        output_length=args.output_length,
        chroms=train_chroms,
        augment=True,
        mlm_mask_prob=args.mlm_mask_prob if args.with_mlm else 0.0,
        mlm_mean_span_length=args.mlm_mean_span_length,
    )

    val_dataset = PromoterDataset(
        tss_file=args.tss_file,
        fasta_file=args.fasta_file,
        bigwig_file=args.bigwig_file,
        bigwig_dir=args.bigwig_dir,
        input_length=args.input_length,
        output_length=args.output_length,
        chroms=val_chroms,
        augment=False,
        mlm_mask_prob=0.0,  # No masking for validation
    )

    if is_main:
        print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
        print(f"Number of tracks: {train_dataset.num_tracks}")

    # Create data loaders
    train_sampler = DistributedSampler(train_dataset) if is_distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if is_distributed else None

    # Use persistent_workers to avoid worker respawning overhead and memory issues
    use_persistent = args.num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=use_persistent,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=use_persistent,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    # Create model
    output_crop = args.input_length - args.output_length

    if args.with_mlm:
        model = PromoterAIWithMLM(
            num_blocks=args.num_blocks,
            model_dim=args.model_dim,
            output_dim=train_dataset.num_tracks,
            kernel_size=args.kernel_size,
            output_crop=output_crop,
            gradient_checkpointing=args.grad_checkpoint,
        )
    else:
        model = PromoterAI(
            num_blocks=args.num_blocks,
            model_dim=args.model_dim,
            output_dim=train_dataset.num_tracks,
            kernel_size=args.kernel_size,
            output_crop=output_crop,
            gradient_checkpointing=args.grad_checkpoint,
        )

    model = model.to(device)

    # Apply channels_last memory format for faster convolutions
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
        if is_main:
            print("Using channels_last memory format")

    if is_distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank
        )

    # Compile model for faster execution (PyTorch 2.0+)
    # NOTE: torch.compile() must be called AFTER DDP wrapping
    if args.compile:
        if is_main:
            print("Compiling model with torch.compile()...")
        # Disable DDP optimizer to avoid incompatibility with higher-order ops
        # This may cause slight performance degradation (single bucket for entire graph)
        # See: https://github.com/pytorch/pytorch/issues/104674
        if is_distributed:
            import torch._dynamo as _dynamo
            _dynamo.config.optimize_ddp = False
        model = torch.compile(model)

    if is_main:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model parameters: {n_params / 1e6:.1f}M")
        if args.grad_checkpoint:
            print("Using gradient checkpointing (saves memory)")
        if use_wandb:
            wandb.config.update({"n_params": n_params})

    # Optimizer with fused implementation for faster updates
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=torch.cuda.is_available(),  # Use fused CUDA kernel
    )

    # Create GradScaler for AMP
    scaler = torch.amp.GradScaler('cuda') if args.amp else None
    if is_main:
        if args.amp:
            print("Using automatic mixed precision (AMP)")
        if args.grad_accum > 1:
            effective_batch = args.batch_size * args.grad_accum * world_size
            print(f"Gradient accumulation: {args.grad_accum} steps, effective batch size: {effective_batch}")

    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler is not None and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        if is_main:
            print(f"Resumed from epoch {start_epoch}")

    # Training loop
    best_val_loss = float("inf")
    log_file = output_dir / "training.log"

    for epoch in range(start_epoch, args.epochs):
        # Apply epoch-based LR and WD schedule (linear warmup/cooldown)
        scale = get_lr_schedule_scale(epoch, args.epochs)
        current_lr = args.lr * scale
        current_wd = args.weight_decay * scale
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr
            param_group['weight_decay'] = current_wd

        if is_distributed:
            train_sampler.set_epoch(epoch)

        # Create epoch subset sampler (10% of data per epoch, as per paper)
        if args.epoch_fraction < 1.0:
            n_samples = len(train_dataset)
            subset_size = int(n_samples * args.epoch_fraction)
            subset_indices = torch.randperm(n_samples)[:subset_size].tolist()

            if is_distributed:
                # For distributed, create a subset sampler
                from torch.utils.data import SubsetRandomSampler
                epoch_sampler = SubsetRandomSampler(subset_indices)
            else:
                from torch.utils.data import SubsetRandomSampler
                epoch_sampler = SubsetRandomSampler(subset_indices)

            epoch_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                sampler=epoch_sampler,
                num_workers=args.num_workers,
                pin_memory=True,
                drop_last=True,
                persistent_workers=args.num_workers > 0,
                prefetch_factor=2 if args.num_workers > 0 else None,
            )
        else:
            epoch_loader = train_loader

        # Train
        train_metrics = train_epoch(
            model, epoch_loader, optimizer, device,
            args.with_mlm, args.mlm_weight, args.grad_clip, scaler, args.grad_accum,
            wandb_log=use_wandb, epoch=epoch, rank=rank, current_lr=current_lr
        )

        # Validate
        val_metrics = validate(model, val_loader, device, args.with_mlm, args.mlm_weight, args.amp)

        if is_main:
            log_msg = (
                f"Epoch {epoch+1}/{args.epochs} | "
                f"LR: {current_lr:.2e} | WD: {current_wd:.2e} | "
                f"Train Loss: {train_metrics['total_loss']:.4f} "
                f"(track: {train_metrics['track_loss']:.4f}, mlm: {train_metrics['mlm_loss']:.4f}) | "
                f"Val Loss: {val_metrics['total_loss']:.4f} "
                f"(track: {val_metrics['track_loss']:.4f}, mlm: {val_metrics['mlm_loss']:.4f})"
            )
            print(log_msg)

            with open(log_file, "a") as f:
                f.write(log_msg + "\n")

            # Log to wandb
            if use_wandb:
                wandb.log({
                    "epoch": epoch + 1,
                    "lr": current_lr,
                    "weight_decay": current_wd,
                    "train/total_loss": train_metrics["total_loss"],
                    "train/track_loss": train_metrics["track_loss"],
                    "train/mlm_loss": train_metrics["mlm_loss"],
                    "val/total_loss": val_metrics["total_loss"],
                    "val/track_loss": val_metrics["track_loss"],
                    "val/mlm_loss": val_metrics["mlm_loss"],
                })

            # Save checkpoint
            if (epoch + 1) % args.save_every == 0 or val_metrics["total_loss"] < best_val_loss:
                model_state = model.module.state_dict() if is_distributed else model.state_dict()
                checkpoint = {
                    "epoch": epoch,
                    "model": model_state,
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "args": vars(args),
                    "val_loss": val_metrics["total_loss"],
                }

                torch.save(checkpoint, output_dir / f"checkpoint_epoch{epoch+1}.pt")

                if val_metrics["total_loss"] < best_val_loss:
                    best_val_loss = val_metrics["total_loss"]
                    torch.save(checkpoint, output_dir / "best_model.pt")
                    print(f"  -> New best model saved!")

    if is_distributed:
        dist.destroy_process_group()

    if is_main:
        print(f"Training complete. Best val loss: {best_val_loss:.4f}")
        if use_wandb:
            wandb.finish()


if __name__ == "__main__":
    main()
