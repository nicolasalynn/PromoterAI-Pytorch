"""Configuration management for PromoterAI PyTorch.

Provides default paths and model configurations.
"""

from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class DataConfig:
    """Data paths configuration."""
    # Genome and annotations
    fasta_file: str = "/tamir2/nicolaslynn/data/genomes/grch38/full/hg38.fa"
    tss_file: str = "data/annotation/tss_hg38.tsv"
    bigwig_file: str = "data/bigwig/hg38.tsv"
    bigwig_dir: str = "data/bigwig/files"
    finetune_file: str = "data/annotation/finetune_gtex.tsv"

    # Chromosome splits
    train_chroms: list = field(default_factory=lambda: [f"chr{i}" for i in range(1, 21)])
    val_chroms: list = field(default_factory=lambda: ["chr21", "chr22"])

    def resolve_paths(self, project_dir: str | Path = None):
        """Resolve relative paths against project directory."""
        if project_dir is None:
            project_dir = Path(__file__).parent.parent
        project_dir = Path(project_dir)

        for attr in ["tss_file", "bigwig_file", "bigwig_dir", "finetune_file"]:
            path = getattr(self, attr)
            if not Path(path).is_absolute():
                setattr(self, attr, str(project_dir / path))


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    num_blocks: int = 24
    model_dim: int = 1024
    kernel_size: int = 5
    shortcut_layer_freq: int = 4
    output_dim: int = 498  # Number of tracks


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    input_length: int = 20480
    output_length: int = 4096
    batch_size: int = 8
    epochs: int = 100
    lr: float = 5e-4
    weight_decay: float = 5e-6
    grad_clip: float = 1.0
    num_workers: int = 4

    # MLM settings
    with_mlm: bool = True
    mlm_weight: float = 0.1
    mlm_mask_prob: float = 0.15

    @property
    def output_crop(self) -> int:
        return self.input_length - self.output_length


@dataclass
class FinetuneConfig:
    """Fine-tuning configuration."""
    batch_size: int = 8
    epochs: int = 100
    lr: float = 5e-4
    weight_decay: float = 5e-6
    target_col: str = "z"
    freeze_backbone: bool = True


def get_default_configs():
    """Get default configuration objects."""
    return DataConfig(), ModelConfig(), TrainingConfig()
