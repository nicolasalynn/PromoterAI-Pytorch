"""Fine-tune PromoterAI for variant effect prediction on GTEx data."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyfaidx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from model import PromoterAI, PromoterAIWithMLM


def onehot_encode(seq: str) -> np.ndarray:
    """One-hot encode a DNA sequence."""
    NUC_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    encoding = np.zeros((len(seq), 4), dtype=np.float32)
    for i, nuc in enumerate(seq):
        idx = NUC_TO_IDX.get(nuc, -1)
        if idx >= 0:
            encoding[i, idx] = 1.0
    return encoding


class VariantFinetuneDataset(Dataset):
    """Dataset for variant effect fine-tuning with target z-scores."""

    def __init__(
        self,
        df_var: pd.DataFrame,
        fasta: pyfaidx.Fasta,
        input_length: int,
        target_col: str = 'z'
    ):
        self.df_var = df_var.reset_index(drop=True)
        self.fasta = fasta
        self.input_length = input_length
        self.target_col = target_col

    def __len__(self):
        return len(self.df_var)

    def __getitem__(self, idx: int) -> dict:
        row = self.df_var.iloc[idx]
        chrom = row['chrom']
        pos = int(row['pos']) - 1  # 0-indexed
        ref = row['ref']
        alt = row['alt']
        strand = row['strand']
        target = float(row[self.target_col]) if self.target_col in row else 0.0

        half = self.input_length // 2
        idx_ref = half

        # Get reference sequence
        try:
            seq_ref = self.fasta[chrom][pos - half:pos + half].seq.upper()
        except (KeyError, ValueError):
            return self._dummy_sample()

        if len(seq_ref) < self.input_length:
            return self._dummy_sample()

        # Validate reference matches
        if ref != seq_ref[idx_ref:idx_ref + len(ref)]:
            return self._dummy_sample()

        # Validate alt allele
        if not set(alt).issubset({'A', 'C', 'G', 'T'}):
            return self._dummy_sample()

        # Create alt sequence (handle indels)
        seq_alt = seq_ref[:idx_ref] + alt + seq_ref[idx_ref + len(ref):]
        seq_alt = seq_alt.ljust(len(seq_ref), 'N')[:len(seq_ref)]

        # One-hot encode
        ref_onehot = onehot_encode(seq_ref)
        alt_onehot = onehot_encode(seq_alt)

        # Apply reverse complement for negative strand
        if strand == -1 or strand == '-':
            ref_onehot = ref_onehot[::-1, ::-1].copy()
            alt_onehot = alt_onehot[::-1, ::-1].copy()

        return {
            'seq_ref': torch.from_numpy(ref_onehot.T.copy()),  # (4, L)
            'seq_alt': torch.from_numpy(alt_onehot.T.copy()),  # (4, L)
            'target': torch.tensor(target, dtype=torch.float32),
            'valid': torch.tensor(True)
        }

    def _dummy_sample(self) -> dict:
        return {
            'seq_ref': torch.zeros(4, self.input_length),
            'seq_alt': torch.zeros(4, self.input_length),
            'target': torch.tensor(0.0),
            'valid': torch.tensor(False)
        }


class TwinModel(nn.Module):
    """Twin model wrapper for variant effect prediction.

    Computes: mean(model(alt) - model(ref)) to predict effect direction.
    """

    def __init__(self, base_model: nn.Module, freeze_backbone: bool = True):
        super().__init__()
        self.base_model = base_model
        self.is_mlm_model = isinstance(base_model, PromoterAIWithMLM)

        if freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        """Freeze all layers except output/track heads."""
        for name, param in self.base_model.named_parameters():
            # Only train output heads (track_heads or output_heads)
            if 'head' in name.lower() or 'output' in name.lower():
                param.requires_grad = True
            else:
                param.requires_grad = False

        # Print trainable params
        trainable = sum(p.numel() for p in self.base_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.base_model.parameters())
        print(f"Trainable parameters: {trainable / 1e6:.2f}M / {total / 1e6:.2f}M")

    def forward(self, seq_ref: torch.Tensor, seq_alt: torch.Tensor) -> torch.Tensor:
        """Compute variant effect score.

        Args:
            seq_ref: Reference sequences (B, 4, L)
            seq_alt: Alternate sequences (B, 4, L)

        Returns:
            Effect scores (B,) - positive = over-expression, negative = under-expression
        """
        if self.is_mlm_model:
            pred_ref, _ = self.base_model(seq_ref, return_mlm=False)
            pred_alt, _ = self.base_model(seq_alt, return_mlm=False)
        else:
            pred_ref = self.base_model(seq_ref)
            pred_alt = self.base_model(seq_alt)

        # Compute difference and reduce to scalar
        diff = pred_alt - pred_ref  # (B, L', num_tracks)
        score = diff.mean(dim=(1, 2))  # (B,)
        return score


def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    """Cosine decay with linear warmup."""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_epoch(model, loader, optimizer, scheduler, device, grad_clip=1.0):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc="Training", leave=False):
        seq_ref = batch['seq_ref'].to(device)
        seq_alt = batch['seq_alt'].to(device)
        target = batch['target'].to(device)
        valid = batch['valid'].to(device)

        optimizer.zero_grad()

        pred = model(seq_ref, seq_alt)

        # MSE loss only on valid samples
        loss = F.mse_loss(pred, target, reduction='none')
        loss = (loss * valid.float()).sum() / valid.float().sum().clamp(min=1)

        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def validate(model, loader, device):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        seq_ref = batch['seq_ref'].to(device)
        seq_alt = batch['seq_alt'].to(device)
        target = batch['target'].to(device)
        valid = batch['valid'].to(device)

        pred = model(seq_ref, seq_alt)

        loss = F.mse_loss(pred, target, reduction='none')
        loss = (loss * valid.float()).sum() / valid.float().sum().clamp(min=1)

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


def main():
    parser = argparse.ArgumentParser(description="Fine-tune PromoterAI on variant effects")
    parser.add_argument('--model_path', required=True, help="Path to pre-trained model checkpoint")
    parser.add_argument('--var_file', required=True, help="Path to variant file (GTEx format)")
    parser.add_argument('--fasta_file', required=True, help="Path to reference FASTA")
    parser.add_argument('--output_dir', required=True, help="Output directory for fine-tuned model")
    parser.add_argument('--input_length', type=int, default=20480)
    parser.add_argument('--output_length', type=int, default=4096)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=5e-6)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--target_col', default='z', help="Column name for target values")
    parser.add_argument('--with_mlm', action='store_true', help="Use MLM model architecture")
    # Wandb logging
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--wandb_project", type=str, default="promoterai-finetune", help="Wandb project name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Wandb run name")
    parser.add_argument("--wandb_entity", type=str, default=None, help="Wandb entity/team name")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize wandb
    use_wandb = args.wandb and WANDB_AVAILABLE
    if args.wandb and not WANDB_AVAILABLE:
        print("Warning: wandb requested but not installed. Install with: pip install wandb")
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config=vars(args),
        )
        print(f"Wandb initialized: {wandb.run.url}")

    # Load and filter variant data
    print(f"Loading variants from {args.var_file}")
    df_var = pd.read_csv(args.var_file, sep='\t')
    print(f"Total variants: {len(df_var)}")

    # Apply GTEx filtering if columns exist
    if 'in_cds' in df_var.columns and 'spliceai' in df_var.columns:
        df_var = df_var[(df_var['in_cds'] == 0) & (df_var['spliceai'] < 0.05)]
        print(f"After CDS/spliceai filter: {len(df_var)}")

    if 'p_under' in df_var.columns and 'p_over' in df_var.columns:
        df_outlier = df_var[(df_var['p_under'] < 0.01) | (df_var['p_over'] < 0.01)]
        df_var = df_var[df_var['gene'].isin(df_outlier['gene'])]
        print(f"After outlier gene filter: {len(df_var)}")

    # Split train/val by chromosome
    train_chroms = [f'chr{i}' for i in range(1, 21, 2)]  # Odd chromosomes
    val_chroms = ['chr21', 'chr22']

    df_train = df_var[df_var['chrom'].isin(train_chroms)]
    df_val = df_var[df_var['chrom'].isin(val_chroms)]
    print(f"Train samples: {len(df_train)}, Val samples: {len(df_val)}")

    # Load FASTA
    fasta = pyfaidx.Fasta(args.fasta_file)

    # Create datasets
    train_dataset = VariantFinetuneDataset(df_train, fasta, args.input_length, args.target_col)
    val_dataset = VariantFinetuneDataset(df_val, fasta, args.input_length, args.target_col)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Load pre-trained model
    print(f"Loading pre-trained model from {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location='cpu')

    ckpt_args = checkpoint.get('args', {})
    num_blocks = ckpt_args.get('num_blocks', 24)
    model_dim = ckpt_args.get('model_dim', 1024)
    output_dim = ckpt_args.get('output_dim', 498)
    output_crop = args.input_length - args.output_length

    if args.with_mlm or ckpt_args.get('with_mlm', False):
        base_model = PromoterAIWithMLM(
            num_blocks=num_blocks,
            model_dim=model_dim,
            output_dim=output_dim,
            output_crop=output_crop
        )
    else:
        base_model = PromoterAI(
            num_blocks=num_blocks,
            model_dim=model_dim,
            output_dim=output_dim,
            output_crop=output_crop
        )

    base_model.load_state_dict(checkpoint['model'])

    # Create twin model (freezes backbone)
    model = TwinModel(base_model, freeze_backbone=True)
    model = model.to(device)

    # Optimizer (only trainable params)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    # Scheduler
    steps_per_epoch = len(train_loader) // 5  # Match TF behavior
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * 5
    scheduler = get_lr_scheduler(optimizer, warmup_steps, total_steps)

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    best_val_loss = float('inf')
    log_file = output_dir / "finetune.log"

    print(f"\nStarting fine-tuning for {args.epochs} epochs")
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, args.grad_clip)
        val_loss = validate(model, val_loader, device)

        lr = scheduler.get_last_lr()[0]
        log_msg = f"Epoch {epoch+1}/{args.epochs} | LR: {lr:.2e} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
        print(log_msg)

        with open(log_file, 'a') as f:
            f.write(log_msg + '\n')

        # Log to wandb
        if use_wandb:
            wandb.log({
                "epoch": epoch + 1,
                "lr": lr,
                "train/loss": train_loss,
                "val/loss": val_loss,
            })

        # Save checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                'epoch': epoch,
                'model': model.base_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'args': vars(args),
                'val_loss': val_loss
            }
            torch.save(checkpoint, output_dir / 'best_model.pt')
            print(f"  -> New best model saved!")

    print(f"\nFine-tuning complete. Best val loss: {best_val_loss:.4f}")
    print(f"Model saved to {output_dir}")

    if use_wandb:
        wandb.finish()


if __name__ == '__main__':
    main()
