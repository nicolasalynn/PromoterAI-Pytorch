"""Variant effect scoring with PyTorch PromoterAI model."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyfaidx
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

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


class VariantDataset(Dataset):
    """Dataset for variant effect prediction."""

    def __init__(
        self,
        df_var: pd.DataFrame,
        fasta: pyfaidx.Fasta,
        input_length: int
    ):
        self.df_var = df_var.reset_index(drop=True)
        self.fasta = fasta
        self.input_length = input_length

    def __len__(self):
        return len(self.df_var)

    def __getitem__(self, idx: int) -> dict:
        row = self.df_var.iloc[idx]
        chrom = row['chrom']
        pos = int(row['pos']) - 1  # 0-indexed
        ref = row['ref']
        alt = row['alt']
        strand = row['strand']

        half = self.input_length // 2
        idx_ref = half

        # Get reference sequence
        try:
            seq_ref = self.fasta[chrom][pos - half:pos + half].seq.upper()
        except (KeyError, ValueError):
            return self._dummy_sample(idx, "pos_issue")

        if len(seq_ref) < self.input_length:
            return self._dummy_sample(idx, "pos_issue")

        # Validate reference matches
        if ref != seq_ref[idx_ref:idx_ref + len(ref)]:
            return self._dummy_sample(idx, "ref_mismatch")

        # Validate alt allele
        if not set(alt).issubset({'A', 'C', 'G', 'T'}):
            return self._dummy_sample(idx, "alt_issue")

        # Create alt sequence (handle indels)
        seq_alt = seq_ref[:idx_ref] + alt + seq_ref[idx_ref + len(ref):]
        # Pad/truncate to input_length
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
            'valid': torch.tensor(True),
            'idx': idx
        }

    def _dummy_sample(self, idx: int, reason: str) -> dict:
        return {
            'seq_ref': torch.zeros(4, self.input_length),
            'seq_alt': torch.zeros(4, self.input_length),
            'valid': torch.tensor(False),
            'idx': idx
        }


def score_variants(
    model: torch.nn.Module,
    df_var: pd.DataFrame,
    fasta: pyfaidx.Fasta,
    input_length: int,
    batch_size: int = 32,
    device: torch.device = None
) -> np.ndarray:
    """Score variants using twin model approach.

    Computes tanh(mean(model(alt) - model(ref))) for each variant.

    Args:
        model: Trained PromoterAI model
        df_var: DataFrame with columns: chrom, pos, ref, alt, strand
        fasta: Reference genome FASTA
        input_length: Input sequence length
        batch_size: Batch size for inference
        device: Device for computation

    Returns:
        Array of scores in [-1, 1], one per variant
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)
    model.eval()

    dataset = VariantDataset(df_var, fasta, input_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    scores = np.zeros(len(df_var))
    valid_mask = np.zeros(len(df_var), dtype=bool)

    with torch.no_grad():
        for batch in tqdm(loader, desc="Scoring variants"):
            seq_ref = batch['seq_ref'].to(device)
            seq_alt = batch['seq_alt'].to(device)
            valid = batch['valid']
            indices = batch['idx'].numpy()

            # Get model outputs (handle MLM model)
            if isinstance(model, PromoterAIWithMLM):
                pred_ref, _ = model(seq_ref, return_mlm=False)
                pred_alt, _ = model(seq_alt, return_mlm=False)
            else:
                pred_ref = model(seq_ref)
                pred_alt = model(seq_alt)

            # Compute difference and mean over spatial and track dims
            diff = pred_alt - pred_ref  # (B, L', num_tracks)
            score = diff.mean(dim=(1, 2))  # (B,)
            score = torch.tanh(score)

            # Store results
            for i, idx in enumerate(indices):
                if valid[i]:
                    scores[idx] = score[i].cpu().item()
                    valid_mask[idx] = True

    return scores, valid_mask


def main():
    parser = argparse.ArgumentParser(description="Score variant effects with PromoterAI")
    parser.add_argument('--model_path', required=True, help="Path to model checkpoint")
    parser.add_argument('--var_file', required=True, help="Path to variant TSV file")
    parser.add_argument('--fasta_file', required=True, help="Path to reference FASTA")
    parser.add_argument('--input_length', type=int, default=20480)
    parser.add_argument('--output_length', type=int, default=4096)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--output_file', default=None, help="Output file (default: input with model suffix)")
    parser.add_argument('--with_mlm', action='store_true', help="Use MLM model architecture")
    args = parser.parse_args()

    # Load model
    model_path = Path(args.model_path)
    var_file = Path(args.var_file)

    print(f"Loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location='cpu')

    # Get model config from checkpoint
    ckpt_args = checkpoint.get('args', {})
    num_blocks = ckpt_args.get('num_blocks', 24)
    model_dim = ckpt_args.get('model_dim', 1024)
    output_dim = ckpt_args.get('output_dim', 498)
    output_crop = args.input_length - args.output_length

    if args.with_mlm or ckpt_args.get('with_mlm', False):
        model = PromoterAIWithMLM(
            num_blocks=num_blocks,
            model_dim=model_dim,
            output_dim=output_dim,
            output_crop=output_crop
        )
    else:
        model = PromoterAI(
            num_blocks=num_blocks,
            model_dim=model_dim,
            output_dim=output_dim,
            output_crop=output_crop
        )

    model.load_state_dict(checkpoint['model'])
    print(f"Loaded model with {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    # Load variants
    print(f"Loading variants from {var_file}")
    df_var = pd.read_csv(var_file, sep='\t')

    required_cols = {'chrom', 'pos', 'ref', 'alt', 'strand'}
    missing_cols = required_cols - set(df_var.columns)
    if missing_cols:
        print(f"Error: Variant file missing column(s): {missing_cols}")
        sys.exit(1)

    print(f"Found {len(df_var)} variants")

    # Load FASTA
    fasta = pyfaidx.Fasta(args.fasta_file)

    # Score variants
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    scores, valid_mask = score_variants(
        model, df_var, fasta, args.input_length, args.batch_size, device
    )

    # Add scores to dataframe
    df_var['score'] = np.round(scores, 4)
    df_var['scored'] = valid_mask

    n_scored = valid_mask.sum()
    n_failed = (~valid_mask).sum()
    print(f"Scored {n_scored} variants, {n_failed} failed")

    # Save output
    if args.output_file:
        output_file = Path(args.output_file)
    else:
        output_file = var_file.with_name(f'{var_file.stem}.{model_path.stem}{var_file.suffix}')

    df_var.to_csv(output_file, sep='\t', index=False)
    print(f"Saved scores to {output_file}")


if __name__ == '__main__':
    main()
