"""PromoterAI PyTorch implementation.

A deep learning model for predicting the impact of promoter variants on gene expression.
Supports joint track prediction and masked language modeling (MLM) objectives.
"""

from .model import (
    PromoterAI,
    PromoterAIWithMLM,
    MetaFormerBlock,
    create_model,
)

from .dataset import (
    PromoterDataset,
    MultiSpeciesDataset,
    create_dataloaders,
    onehot_encode,
    reverse_complement,
)

from .config import (
    DataConfig,
    ModelConfig,
    TrainingConfig,
    FinetuneConfig,
    get_default_configs,
)

__version__ = "1.0.0"

__all__ = [
    # Models
    "PromoterAI",
    "PromoterAIWithMLM",
    "MetaFormerBlock",
    "create_model",
    # Data
    "PromoterDataset",
    "MultiSpeciesDataset",
    "create_dataloaders",
    "onehot_encode",
    "reverse_complement",
    # Config
    "DataConfig",
    "ModelConfig",
    "TrainingConfig",
    "FinetuneConfig",
    "get_default_configs",
]
