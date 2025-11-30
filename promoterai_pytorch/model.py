"""PromoterAI model architecture in PyTorch."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class MetaFormerBlock(nn.Module):
    """MetaFormer block: DepthwiseConv + MLP with residual connections."""

    def __init__(self, model_dim: int, kernel_size: int, dilation_rate: int):
        super().__init__()
        # Token mixing via depthwise conv
        self.norm1 = nn.BatchNorm1d(model_dim)
        self.dwconv = nn.Conv1d(
            model_dim, model_dim,
            kernel_size=kernel_size,
            dilation=dilation_rate,
            padding=(kernel_size - 1) * dilation_rate // 2,
            groups=model_dim  # depthwise
        )

        # Channel mixing via MLP
        self.norm2 = nn.BatchNorm1d(model_dim)
        self.mlp_up = nn.Linear(model_dim, model_dim * 4)
        self.mlp_down = nn.Linear(model_dim * 4, model_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.mlp_up.weight, std=0.01)
        nn.init.trunc_normal_(self.mlp_down.weight, std=0.01)
        nn.init.zeros_(self.mlp_up.bias)
        nn.init.zeros_(self.mlp_down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        # Token mixing
        residual = x
        x = self.norm1(x)
        x = self.dwconv(x)
        x = residual + x

        # Channel mixing
        residual = x
        x = self.norm2(x)
        x = x.transpose(1, 2)  # (B, L, C)
        x = self.mlp_up(x)
        x = F.relu(x)
        x = self.mlp_down(x)
        x = x.transpose(1, 2)  # (B, C, L)
        x = residual + x

        return x


class PromoterAI(nn.Module):
    """PromoterAI model for track prediction.

    Args:
        num_blocks: Number of MetaFormer blocks
        model_dim: Hidden dimension
        output_dim: Number of output tracks
        kernel_size: Convolution kernel size
        shortcut_layer_freq: Frequency of layers to use for skip connections
        output_crop: Amount to crop from output (for input/output length mismatch)
    """

    def __init__(
        self,
        num_blocks: int = 24,
        model_dim: int = 1024,
        output_dim: int = 498,
        kernel_size: int = 5,
        shortcut_layer_freq: int = 4,
        output_crop: int = 0,
        gradient_checkpointing: bool = False
    ):
        super().__init__()
        self.num_blocks = num_blocks
        self.model_dim = model_dim
        self.output_dim = output_dim
        self.shortcut_layer_freq = shortcut_layer_freq
        self.output_crop = output_crop
        self.gradient_checkpointing = gradient_checkpointing

        # Input projection: (B, 4, L) -> (B, model_dim, L)
        self.input_proj = nn.Conv1d(4, model_dim, kernel_size=1)

        # MetaFormer blocks with exponentially increasing dilation
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            dilation_rate = max(1, 2 ** (i // 2 - 1))
            self.blocks.append(
                MetaFormerBlock(model_dim, kernel_size, dilation_rate)
            )

        # Output heads for each shortcut layer
        num_shortcuts = (num_blocks + shortcut_layer_freq - 1) // shortcut_layer_freq
        self.output_heads = nn.ModuleList([
            nn.Linear(model_dim, output_dim)
            for _ in range(num_shortcuts)
        ])

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.input_proj.weight, std=0.01)
        nn.init.zeros_(self.input_proj.bias)
        for head in self.output_heads:
            nn.init.trunc_normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, 4, L) - one-hot encoded DNA

        Returns:
            Output tensor of shape (B, L', output_dim) where L' = L - output_crop
        """
        # Input projection
        x = self.input_proj(x)
        x = F.relu(x)

        # Store intermediate outputs for skip connections
        layer_outputs = []

        # Apply MetaFormer blocks
        for i, block in enumerate(self.blocks):
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
            # Collect outputs at shortcut layers (going backwards from last)
            layer_idx = i + 1
            if layer_idx % self.shortcut_layer_freq == 0 or layer_idx == self.num_blocks:
                layer_outputs.append(x)

        # Reverse to match TF order (from deepest to shallowest)
        layer_outputs = layer_outputs[::-1]

        # Average predictions from shortcut layers
        outputs = []
        for i, (layer_out, head) in enumerate(zip(layer_outputs, self.output_heads)):
            out = layer_out.transpose(1, 2)  # (B, L, C)
            out = head(out)  # (B, L, output_dim)
            out = F.relu(out)
            outputs.append(out)

        # Average across shortcut layers
        output = torch.stack(outputs, dim=0).mean(dim=0)

        # Crop output if needed
        if self.output_crop > 0:
            crop = self.output_crop // 2
            output = output[:, crop:-crop, :]

        return output

    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Get intermediate embeddings (last block output)."""
        x = self.input_proj(x)
        x = F.relu(x)
        for block in self.blocks:
            x = block(x)
        return x  # (B, C, L)


class PromoterAIWithMLM(nn.Module):
    """PromoterAI with joint track prediction and MLM objectives.

    This model shares the backbone and produces two outputs:
    1. Track predictions (regulatory signals)
    2. MLM predictions (nucleotide reconstruction at masked positions)
    """

    def __init__(
        self,
        num_blocks: int = 24,
        model_dim: int = 1024,
        output_dim: int = 498,
        kernel_size: int = 5,
        shortcut_layer_freq: int = 4,
        output_crop: int = 0,
        mlm_head_dim: int = 256,
        gradient_checkpointing: bool = False
    ):
        super().__init__()
        self.num_blocks = num_blocks
        self.model_dim = model_dim
        self.output_dim = output_dim
        self.shortcut_layer_freq = shortcut_layer_freq
        self.output_crop = output_crop
        self.gradient_checkpointing = gradient_checkpointing

        # Input projection: (B, 4, L) -> (B, model_dim, L)
        self.input_proj = nn.Conv1d(4, model_dim, kernel_size=1)

        # MetaFormer blocks
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            dilation_rate = max(1, 2 ** (i // 2 - 1))
            self.blocks.append(
                MetaFormerBlock(model_dim, kernel_size, dilation_rate)
            )

        # Track prediction heads (skip connections)
        num_shortcuts = (num_blocks + shortcut_layer_freq - 1) // shortcut_layer_freq
        self.track_heads = nn.ModuleList([
            nn.Linear(model_dim, output_dim)
            for _ in range(num_shortcuts)
        ])

        # MLM head: predict nucleotide at each position
        self.mlm_head = nn.Sequential(
            nn.Linear(model_dim, mlm_head_dim),
            nn.ReLU(),
            nn.Linear(mlm_head_dim, 4)  # 4 nucleotides: A, C, G, T
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.input_proj.weight, std=0.01)
        nn.init.zeros_(self.input_proj.bias)
        for head in self.track_heads:
            nn.init.trunc_normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_mlm: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, 4, L) - one-hot encoded DNA (may have masks)
            return_mlm: Whether to return MLM predictions

        Returns:
            track_pred: Track predictions of shape (B, L', output_dim)
            mlm_logits: MLM logits of shape (B, L, 4) if return_mlm else None
        """
        # Input projection
        h = self.input_proj(x)
        h = F.relu(h)

        # Store intermediate outputs for skip connections
        layer_outputs = []

        # Apply MetaFormer blocks
        for i, block in enumerate(self.blocks):
            if self.gradient_checkpointing and self.training:
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
            layer_idx = i + 1
            if layer_idx % self.shortcut_layer_freq == 0 or layer_idx == self.num_blocks:
                layer_outputs.append(h)

        # Track prediction from skip connections
        layer_outputs_rev = layer_outputs[::-1]
        track_outputs = []
        for layer_out, head in zip(layer_outputs_rev, self.track_heads):
            out = layer_out.transpose(1, 2)  # (B, L, C)
            out = head(out)
            out = F.relu(out)
            track_outputs.append(out)

        track_pred = torch.stack(track_outputs, dim=0).mean(dim=0)

        if self.output_crop > 0:
            crop = self.output_crop // 2
            track_pred = track_pred[:, crop:-crop, :]

        # MLM prediction from final hidden state
        mlm_logits = None
        if return_mlm:
            h_final = h.transpose(1, 2)  # (B, L, C)
            mlm_logits = self.mlm_head(h_final)  # (B, L, 4)

        return track_pred, mlm_logits


def create_model(
    num_blocks: int = 24,
    model_dim: int = 1024,
    output_dim: int = 498,
    with_mlm: bool = True,
    **kwargs
) -> nn.Module:
    """Factory function to create PromoterAI model."""
    if with_mlm:
        return PromoterAIWithMLM(
            num_blocks=num_blocks,
            model_dim=model_dim,
            output_dim=output_dim,
            **kwargs
        )
    else:
        return PromoterAI(
            num_blocks=num_blocks,
            model_dim=model_dim,
            output_dim=output_dim,
            **kwargs
        )
