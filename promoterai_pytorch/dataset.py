"""PyTorch Dataset for PromoterAI training."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import pyfaidx
import pyBigWig
from pathlib import Path
from typing import Callable


# Nucleotide to index mapping
NUC_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': -1}


def generate_span_mask(length: int, mask_prob: float, mean_span_length: float = 5.0) -> np.ndarray:
    """Generate span-based masking for MLM.

    Uses a geometric distribution to sample span lengths with the given mean.
    Spans are placed randomly until ~mask_prob fraction of positions are masked.

    Args:
        length: Sequence length
        mask_prob: Target fraction of positions to mask (e.g., 0.15 for 15%)
        mean_span_length: Mean span length (default 5 nucleotides)

    Returns:
        Boolean mask array of shape (length,)
    """
    mask = np.zeros(length, dtype=bool)
    target_masked = int(length * mask_prob)

    if target_masked == 0:
        return mask

    # Geometric distribution parameter p = 1 / mean_span_length
    # This gives E[X] = 1/p = mean_span_length for geometric distribution
    p = 1.0 / mean_span_length

    masked_count = 0
    attempts = 0
    max_attempts = 1000  # Prevent infinite loops

    while masked_count < target_masked and attempts < max_attempts:
        # Sample span length from geometric distribution (minimum 1)
        span_length = np.random.geometric(p)
        span_length = min(span_length, length)  # Clamp to sequence length

        # Sample random start position
        max_start = length - span_length
        if max_start < 0:
            attempts += 1
            continue

        start = np.random.randint(0, max_start + 1)
        end = start + span_length

        # Apply mask to span
        mask[start:end] = True
        masked_count = mask.sum()
        attempts += 1

    return mask


def onehot_encode(seq: str) -> np.ndarray:
    """One-hot encode a DNA sequence.

    Args:
        seq: DNA sequence string (uppercase)

    Returns:
        Array of shape (L, 4) with one-hot encoding
    """
    encoding = np.zeros((len(seq), 4), dtype=np.float32)
    for i, nuc in enumerate(seq):
        idx = NUC_TO_IDX.get(nuc, -1)
        if idx >= 0:
            encoding[i, idx] = 1.0
    return encoding


def reverse_complement(seq_onehot: np.ndarray) -> np.ndarray:
    """Reverse complement a one-hot encoded sequence."""
    # Reverse both the sequence and the nucleotide order (A<->T, C<->G)
    return np.ascontiguousarray(seq_onehot[::-1, ::-1])


class PromoterDataset(Dataset):
    """Dataset for PromoterAI training with track prediction and MLM.

    Loads sequences from FASTA and targets from bigwig files.
    Supports data augmentation (reverse complement, jittering) and MLM masking.
    """

    def __init__(
        self,
        tss_file: str | Path,
        fasta_file: str | Path,
        bigwig_file: str | Path,
        bigwig_dir: str | Path | None = None,
        input_length: int = 20480,
        output_length: int = 4096,
        chroms: list[str] | None = None,
        augment: bool = False,
        mlm_mask_prob: float = 0.15,
        mlm_mask_token_prob: float = 0.8,
        mlm_random_token_prob: float = 0.1,
        mlm_mean_span_length: float = 5.0,
        cache_bigwig: bool = True
    ):
        """Initialize dataset.

        Args:
            tss_file: Path to TSS annotation TSV (chrom, pos, strand columns)
            fasta_file: Path to reference genome FASTA
            bigwig_file: Path to bigwig file list TSV (fwd, rev, xform columns)
            bigwig_dir: Directory containing bigwig files (prepended to relative paths)
            input_length: Input sequence length
            output_length: Output track length
            chroms: List of chromosomes to include (None = all)
            augment: Whether to apply data augmentation
            mlm_mask_prob: Probability of masking a token for MLM (10-15% target)
            mlm_mask_token_prob: Probability of replacing masked token with zeros
            mlm_random_token_prob: Probability of replacing masked token with random
            mlm_mean_span_length: Mean length of masked spans (default 5 nucleotides)
            cache_bigwig: Whether to keep bigwig file handles open
        """
        self.input_length = input_length
        self.output_length = output_length
        self.augment = augment
        self.mlm_mask_prob = mlm_mask_prob
        self.mlm_mask_token_prob = mlm_mask_token_prob
        self.mlm_random_token_prob = mlm_random_token_prob
        self.mlm_mean_span_length = mlm_mean_span_length

        # Load TSS positions
        df_tss = pd.read_csv(tss_file, sep='\t')
        if chroms is not None:
            df_tss = df_tss[df_tss['chrom'].isin(chroms)]
        self.positions = df_tss[['chrom', 'pos', 'strand']].values

        # Load FASTA
        self.fasta = pyfaidx.Fasta(str(fasta_file))

        # Load bigwig file info
        df_bw = pd.read_csv(bigwig_file, sep='\t')
        self.num_tracks = len(df_bw)

        # Handle bigwig paths - prepend bigwig_dir if paths are relative
        def resolve_bw_path(p):
            p = Path(p)
            if p.is_absolute() or bigwig_dir is None:
                return str(p)
            return str(Path(bigwig_dir) / p)

        bw_fwd_paths = [resolve_bw_path(p) for p in df_bw['fwd']]
        bw_rev_paths = [resolve_bw_path(p) for p in df_bw['rev']]

        # Get transforms from xform column if available
        has_xform = 'xform' in df_bw.columns
        xform_strs = df_bw['xform'].values if has_xform else [None] * len(df_bw)

        # Default transform if not specified
        def default_xform(x):
            return np.arcsinh(np.nan_to_num(x))

        # Validate bigwig files exist and are readable
        self.bw_fwd_paths = []
        self.bw_rev_paths = []
        self.bw_xforms = []
        self.valid_track_indices = []
        missing_tracks = []

        for i, (fwd_path, rev_path, xform_str) in enumerate(zip(bw_fwd_paths, bw_rev_paths, xform_strs)):
            fwd_exists = Path(fwd_path).exists()
            rev_exists = Path(rev_path).exists()

            if fwd_exists and rev_exists:
                # Try to open to verify they're valid bigwig files
                try:
                    bw_fwd = pyBigWig.open(fwd_path)
                    bw_rev = pyBigWig.open(rev_path)
                    # Quick sanity check - try to access header
                    _ = bw_fwd.chroms()
                    _ = bw_rev.chroms()
                    bw_fwd.close()
                    bw_rev.close()

                    self.bw_fwd_paths.append(fwd_path)
                    self.bw_rev_paths.append(rev_path)

                    # Use transform from xform column if available
                    if xform_str is not None and isinstance(xform_str, str) and xform_str.strip():
                        # Evaluate the lambda expression from the TSV
                        # Note: This assumes trusted input from the bigwig TSV file
                        xform_func = eval(xform_str)
                        self.bw_xforms.append(xform_func)
                    else:
                        self.bw_xforms.append(default_xform)

                    self.valid_track_indices.append(i)
                except Exception as e:
                    missing_tracks.append((i, fwd_path, f"invalid/corrupted: {e}"))
            else:
                missing = []
                if not fwd_exists:
                    missing.append(f"fwd: {fwd_path}")
                if not rev_exists:
                    missing.append(f"rev: {rev_path}")
                missing_tracks.append((i, ", ".join(missing), "missing"))

        # Update num_tracks to reflect valid tracks only
        self.num_tracks = len(self.bw_fwd_paths)

        # Warn about missing tracks
        if missing_tracks:
            import warnings
            msg = f"WARNING: {len(missing_tracks)} of {len(df_bw)} bigwig tracks are unavailable:\n"
            for idx, path, reason in missing_tracks[:10]:  # Show first 10
                msg += f"  Track {idx}: {reason} - {path}\n"
            if len(missing_tracks) > 10:
                msg += f"  ... and {len(missing_tracks) - 10} more\n"
            msg += f"Training will proceed with {self.num_tracks} available tracks."
            warnings.warn(msg)

        if self.num_tracks == 0:
            raise RuntimeError("No valid bigwig tracks found. Cannot train.")

        # Cache bigwig handles
        self.cache_bigwig = cache_bigwig
        self._bw_fwd = None
        self._bw_rev = None

    def _get_bigwig_handles(self):
        """Get or create bigwig file handles."""
        if self._bw_fwd is None or not self.cache_bigwig:
            self._bw_fwd = [pyBigWig.open(p) for p in self.bw_fwd_paths]
            self._bw_rev = [pyBigWig.open(p) for p in self.bw_rev_paths]
        return self._bw_fwd, self._bw_rev

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, idx: int) -> dict:
        """Get a single sample.

        Returns dict with:
            - seq: (4, L) one-hot encoded sequence (possibly masked)
            - seq_original: (4, L) original one-hot (for MLM targets)
            - mlm_mask: (L,) boolean mask of masked positions
            - tracks: (L', num_tracks) target track values
            - valid: boolean indicating if sample is valid
        """
        chrom, pos, strand = self.positions[idx]
        pos = int(pos) - 1  # Convert to 0-indexed

        # Calculate window
        half_input = self.input_length // 2
        half_output = self.output_length // 2

        # Apply jitter augmentation (truncated normal with stddev 3072, as per paper)
        if self.augment:
            # Paper: "randomly shifted TSS positions during sampling based on a
            # truncated normal distribution (mean 0 and standard deviation 3072)"
            max_shift = (self.input_length - self.output_length) // 2  # Maximum allowable shift
            # Sample from truncated normal: clip to [-max_shift, max_shift]
            shift = np.clip(
                np.random.normal(0, 3072),
                -max_shift,
                max_shift
            )
            pos = pos + int(shift)

        # Get sequence
        start = pos - half_input
        end = pos + half_input

        try:
            seq = self.fasta[chrom][start:end].seq.upper()
        except (KeyError, ValueError):
            # Return dummy data for invalid positions
            return self._dummy_sample()

        # Ensure exact length (handle edge cases in FASTA indexing)
        if len(seq) < self.input_length:
            return self._dummy_sample()
        seq = seq[:self.input_length]

        # One-hot encode
        seq_onehot = onehot_encode(seq)  # (L, 4)

        # Get track values
        bw_fwd, bw_rev = self._get_bigwig_handles()
        track_start = pos - half_output
        track_end = pos + half_output

        tracks = np.zeros((self.output_length, self.num_tracks), dtype=np.float32)

        try:
            is_reverse = (strand == -1) or (strand == '-')
            bw_list = bw_rev if is_reverse else bw_fwd

            for j, (bw, xform) in enumerate(zip(bw_list, self.bw_xforms)):
                values = bw.values(chrom, track_start, track_end)
                if values is not None:
                    values = np.array(values, dtype=np.float32)
                    tracks[:, j] = xform(values)

            if is_reverse:
                tracks = np.ascontiguousarray(tracks[::-1])
        except Exception:
            pass  # Keep zeros for failed tracks

        # Apply reverse complement augmentation
        if self.augment and np.random.random() < 0.25:
            seq_onehot = reverse_complement(seq_onehot)
            tracks = np.ascontiguousarray(tracks[::-1])

        # Store original sequence for MLM targets
        seq_original = seq_onehot.copy()

        # Apply span-based MLM masking
        mlm_mask = np.zeros(self.input_length, dtype=bool)
        if self.mlm_mask_prob > 0:
            # Generate span-based mask instead of random positions
            mlm_mask = generate_span_mask(
                self.input_length,
                self.mlm_mask_prob,
                self.mlm_mean_span_length
            )

            for i in np.where(mlm_mask)[0]:
                rand = np.random.random()
                if rand < self.mlm_mask_token_prob:
                    # Replace with zeros (mask token)
                    seq_onehot[i] = 0
                elif rand < self.mlm_mask_token_prob + self.mlm_random_token_prob:
                    # Replace with random nucleotide
                    seq_onehot[i] = 0
                    seq_onehot[i, np.random.randint(4)] = 1
                # else: keep original (for prediction)

        # Transpose to (C, L) format for PyTorch conv
        # Use .clone() to ensure tensors own their storage (required for pin_memory with multiprocessing)
        return {
            'seq': torch.from_numpy(np.ascontiguousarray(seq_onehot.T)).clone(),  # (4, L)
            'seq_original': torch.from_numpy(np.ascontiguousarray(seq_original.T)).clone(),  # (4, L)
            'mlm_mask': torch.from_numpy(np.ascontiguousarray(mlm_mask)).clone(),  # (L,)
            'tracks': torch.from_numpy(np.ascontiguousarray(tracks)).clone(),  # (L', num_tracks)
            'valid': torch.tensor(True)
        }

    def _dummy_sample(self) -> dict:
        """Return a dummy sample for invalid positions."""
        return {
            'seq': torch.zeros(4, self.input_length),
            'seq_original': torch.zeros(4, self.input_length),
            'mlm_mask': torch.zeros(self.input_length, dtype=torch.bool),
            'tracks': torch.zeros(self.output_length, self.num_tracks),
            'valid': torch.tensor(False)
        }


class MultiSpeciesDataset(Dataset):
    """Dataset that samples from multiple species datasets."""

    def __init__(self, datasets: list[PromoterDataset], weights: list[float] | None = None):
        """
        Args:
            datasets: List of PromoterDataset instances (one per species)
            weights: Sampling weights for each dataset (default: proportional to size)
        """
        self.datasets = datasets
        self.lengths = [len(d) for d in datasets]
        self.total_length = sum(self.lengths)

        if weights is None:
            weights = [l / self.total_length for l in self.lengths]
        self.weights = np.array(weights) / sum(weights)

        # Create cumulative boundaries for indexing
        self.boundaries = np.cumsum([0] + self.lengths)

    def __len__(self) -> int:
        return self.total_length

    def __getitem__(self, idx: int) -> dict:
        # Sample a dataset according to weights
        dataset_idx = np.random.choice(len(self.datasets), p=self.weights)
        dataset = self.datasets[dataset_idx]

        # Sample a random index from that dataset
        sample_idx = np.random.randint(len(dataset))
        sample = dataset[sample_idx]

        # Add species indicator
        sample['species_idx'] = torch.tensor(dataset_idx)
        return sample


def create_dataloaders(
    tss_file: str,
    fasta_file: str,
    bigwig_file: str,
    bigwig_dir: str | None = None,
    input_length: int = 20480,
    output_length: int = 4096,
    batch_size: int = 32,
    num_workers: int = 2,
    train_chroms: list[str] | None = None,
    val_chroms: list[str] | None = None,
    mlm_mask_prob: float = 0.15,
    mlm_mean_span_length: float = 5.0
) -> tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders.

    Args:
        tss_file: Path to TSS annotation file
        fasta_file: Path to reference FASTA
        bigwig_file: Path to bigwig file list
        bigwig_dir: Directory containing bigwig files
        input_length: Input sequence length
        output_length: Output track length
        batch_size: Batch size
        num_workers: Number of data loading workers
        train_chroms: Chromosomes for training (default: chr1-20)
        val_chroms: Chromosomes for validation (default: chr21-22)
        mlm_mask_prob: MLM mask probability
        mlm_mean_span_length: Mean span length for MLM masking

    Returns:
        train_loader, val_loader
    """
    if train_chroms is None:
        train_chroms = [f'chr{i}' for i in range(1, 21)]
    if val_chroms is None:
        val_chroms = ['chr21', 'chr22']

    train_dataset = PromoterDataset(
        tss_file=tss_file,
        fasta_file=fasta_file,
        bigwig_file=bigwig_file,
        bigwig_dir=bigwig_dir,
        input_length=input_length,
        output_length=output_length,
        chroms=train_chroms,
        augment=True,
        mlm_mask_prob=mlm_mask_prob,
        mlm_mean_span_length=mlm_mean_span_length
    )

    val_dataset = PromoterDataset(
        tss_file=tss_file,
        fasta_file=fasta_file,
        bigwig_file=bigwig_file,
        bigwig_dir=bigwig_dir,
        input_length=input_length,
        output_length=output_length,
        chroms=val_chroms,
        augment=False,
        mlm_mask_prob=0.0  # No masking for validation
    )

    # Use persistent workers to avoid respawning overhead
    use_persistent = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=use_persistent,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=use_persistent,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    return train_loader, val_loader
