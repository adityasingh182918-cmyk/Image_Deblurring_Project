"""Standalone squeeze-and-excitation-style channel attention."""

from __future__ import annotations

import torch
from torch import nn


class ChannelAttention(nn.Module):
    """Recalibrate NCHW features with pooled channel descriptors and an MLP."""

    def __init__(self, channels: int, reduction_ratio: int = 16) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        if reduction_ratio < 1:
            raise ValueError("reduction_ratio must be positive")
        self.channels = channels
        self.reduction_ratio = reduction_ratio
        self.hidden_channels = max(1, channels // reduction_ratio)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, self.hidden_channels)
        self.relu = nn.ReLU(inplace=False)
        self.fc2 = nn.Linear(self.hidden_channels, channels)
        self.sigmoid = nn.Sigmoid()
        nn.init.kaiming_uniform_(self.fc1.weight, a=5**0.5)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def compute_attention_weights(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f"ChannelAttention expects NCHW input; received {tuple(features.shape)}")
        if features.shape[1] != self.channels:
            raise ValueError(f"Expected {self.channels} channels, received {features.shape[1]}")
        if features.shape[2] < 1 or features.shape[3] < 1:
            raise ValueError("Spatial dimensions must be positive")
        descriptor = self.pool(features).flatten(1)
        weights = self.sigmoid(self.fc2(self.relu(self.fc1(descriptor))))
        return weights.view(features.shape[0], self.channels, 1, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features * self.compute_attention_weights(features)
