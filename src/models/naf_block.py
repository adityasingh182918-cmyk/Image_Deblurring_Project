"""Original NAFBlock, SimpleGate, simplified channel attention, and LayerNorm2d."""

from __future__ import annotations

import torch
from torch import nn


class SimpleGate(nn.Module):
    """Split channels into two halves and multiply them elementwise."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] % 2:
            raise ValueError(f"SimpleGate expects NCHW with an even channel count; got {tuple(x.shape)}")
        first, second = x.chunk(2, dim=1)
        return first * second


class _LayerNormFunction(torch.autograd.Function):
    """Channel-wise LayerNorm2d math used by the official NAFNet implementation."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
        _, channels, _, _ = x.shape
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).pow(2).mean(dim=1, keepdim=True)
        normalized = (x - mean) / torch.sqrt(variance + eps)
        ctx.save_for_backward(normalized, variance, weight)
        ctx.eps = eps
        return weight.view(1, channels, 1, 1) * normalized + bias.view(1, channels, 1, 1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        eps = ctx.eps
        normalized, variance, weight = ctx.saved_tensors
        grad = grad_output * weight.view(1, -1, 1, 1)
        mean_grad = grad.mean(dim=1, keepdim=True)
        mean_grad_norm = (grad * normalized).mean(dim=1, keepdim=True)
        grad_input = torch.rsqrt(variance + eps) * (grad - normalized * mean_grad_norm - mean_grad)
        grad_weight = (grad_output * normalized).sum(dim=(0, 2, 3))
        grad_bias = grad_output.sum(dim=(0, 2, 3))
        return grad_input, grad_weight, grad_bias, None


class LayerNorm2d(nn.Module):
    """Normalize over channels independently at each spatial location."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _LayerNormFunction.apply(x, self.weight, self.bias, self.eps)


class NAFBlock(nn.Module):
    """Nonlinear-activation-free block from the original NAFNet baseline."""

    def __init__(
        self,
        channels: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if channels < 1 or dw_expand < 1 or ffn_expand < 1:
            raise ValueError("channels and expansion ratios must be positive")
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in [0,1)")

        dw_channels = channels * dw_expand
        if dw_channels % 2:
            raise ValueError("channels * dw_expand must be even for SimpleGate")
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_channels, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_channels, dw_channels, kernel_size=3, padding=1, groups=dw_channels, bias=True)
        gated_channels = dw_channels // 2
        self.sg = SimpleGate()
        # Original NAFNet's internal Simplified Channel Attention (SCA): pooled
        # channel statistics followed by a pointwise channel transform and multiply.
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gated_channels, gated_channels, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(gated_channels, channels, kernel_size=1, bias=True)
        self.dropout1 = nn.Dropout(dropout_rate) if dropout_rate > 0.0 else nn.Identity()

        ffn_channels = channels * ffn_expand
        if ffn_channels % 2:
            raise ValueError("channels * ffn_expand must be even for SimpleGate")
        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_channels, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channels // 2, channels, kernel_size=1, bias=True)
        self.dropout2 = nn.Dropout(dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.beta = nn.Parameter(torch.zeros((1, channels, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, channels, 1, 1)), requires_grad=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.dropout1(self.conv3(x))
        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.dropout2(self.conv5(x))
        return y + x * self.gamma
