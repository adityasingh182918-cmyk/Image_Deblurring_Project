"""Training losses including the official NAFNet PSNRLoss formulation."""

from __future__ import annotations

import math

import torch
from torch import nn


class PSNRLoss(nn.Module):
    """Official-reference PSNRLoss: (10/ln(10))*mean(log(MSE + eps))."""

    def __init__(self, loss_weight: float = 1.0, reduction: str = "mean", to_y: bool = False,
                 mse_epsilon: float = 1e-8) -> None:
        super().__init__()
        if reduction != "mean":
            raise ValueError("Official-reference PSNRLoss requires reduction='mean'")
        if loss_weight <= 0 or mse_epsilon <= 0:
            raise ValueError("loss_weight and mse_epsilon must be positive")
        self.loss_weight = float(loss_weight)
        self.reduction = reduction
        self.to_y = bool(to_y)
        self.mse_epsilon = float(mse_epsilon)
        # Official coefficients; registered buffer follows module device/state.
        self.register_buffer("rgb_to_y", torch.tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.ndim != 4 or target.ndim != 4 or pred.shape != target.shape:
            raise ValueError(f"PSNRLoss expects equal NCHW tensors; got {tuple(pred.shape)} and {tuple(target.shape)}")
        if self.to_y:
            if pred.shape[1] != 3:
                raise ValueError("to_y=True requires three-channel RGB input")
            coef = self.rgb_to_y.to(device=pred.device, dtype=pred.dtype)
            pred = ((pred * coef).sum(1, keepdim=True) + 16.0) / 255.0
            target = ((target * coef).sum(1, keepdim=True) + 16.0) / 255.0
        # Keep reduction stable for half/bfloat inputs while retaining gradients.
        mse = (pred.float() - target.float()).square().mean(dim=(1, 2, 3))
        return self.loss_weight * (10.0 / math.log(10.0)) * torch.log(mse + self.mse_epsilon).mean()


class CharbonnierLoss(nn.Module):
    """Configurable alternative for a separate experiment; not used by Stage 7B defaults."""

    def __init__(self, weight: float = 1.0, epsilon: float = 1e-3) -> None:
        super().__init__()
        if weight <= 0 or epsilon <= 0:
            raise ValueError("weight and epsilon must be positive")
        self.weight, self.epsilon = float(weight), float(epsilon)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError("Prediction and target shapes must match")
        return self.weight * torch.sqrt((pred.float() - target.float()).square() + self.epsilon**2).mean()


def build_loss(config: dict[str, object]) -> nn.Module:
    kind = str(config.get("type", "psnr")).lower()
    if kind == "psnr":
        return PSNRLoss(float(config.get("weight", 1.0)), str(config.get("reduction", "mean")),
                        bool(config.get("to_y", False)), float(config.get("mse_epsilon", 1e-8)))
    if kind == "charbonnier":
        return CharbonnierLoss(float(config.get("weight", 1.0)), float(config.get("epsilon", 1e-3)))
    raise ValueError(f"Unsupported loss type: {kind}")
