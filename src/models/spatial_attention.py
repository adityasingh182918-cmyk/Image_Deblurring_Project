"""Standalone spatial attention map used by the NAFNet-SA experiment."""

from __future__ import annotations

import torch
from torch import nn


class SpatialAttention(nn.Module):
    """CBAM-style spatial branch only: channel mean/max -> 7x7 conv -> sigmoid.

    This module is not a full CBAM block and includes no channel-attention branch.
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd number")
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=True)
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def compute_attention_map(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f"SpatialAttention expects NCHW input; received {tuple(features.shape)}")
        if features.shape[1] < 1 or features.shape[2] < 1 or features.shape[3] < 1:
            raise ValueError(f"SpatialAttention requires positive channel and spatial dimensions; got {tuple(features.shape)}")
        channel_average = features.mean(dim=1, keepdim=True)
        channel_maximum = features.amax(dim=1, keepdim=True)
        pooled = torch.cat((channel_average, channel_maximum), dim=1)
        return torch.sigmoid(self.conv(pooled))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features * self.compute_attention_map(features)
