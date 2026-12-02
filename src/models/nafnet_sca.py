"""NAFNet with sequential spatial then SE channel attention after each block."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .channel_attention import ChannelAttention
from .model_config import NAFNetConfig, PROJECT_ROOT
from .nafnet import NAFNet
from .spatial_attention import SpatialAttention

DEFAULT_SCA_CONFIG_PATH = PROJECT_ROOT / "configs" / "nafnet_gopro_width32_sca.json"


@dataclass(frozen=True)
class NAFNetSCAConfig:
    backbone: NAFNetConfig
    spatial_attention_enabled: bool = True
    spatial_attention_kernel: int = 7
    channel_attention_enabled: bool = True
    attention_type: str = "se"
    reduction_ratio: int = 16
    attention_placement: str = "after_each_nafblock"

    def __post_init__(self) -> None:
        if not self.spatial_attention_enabled or not self.channel_attention_enabled:
            raise ValueError("NAFNetSCA requires both attention mechanisms enabled")
        if self.spatial_attention_kernel < 1 or self.spatial_attention_kernel % 2 == 0:
            raise ValueError("spatial_attention_kernel must be a positive odd number")
        if self.attention_type.lower() != "se":
            raise ValueError("Only SE channel attention is supported")
        if self.reduction_ratio < 1:
            raise ValueError("reduction_ratio must be positive")
        if self.attention_placement != "after_each_nafblock":
            raise ValueError("Only after_each_nafblock placement is supported")


def load_nafnet_sca_config(path: Path | None = None) -> NAFNetSCAConfig:
    with (Path(path) if path else DEFAULT_SCA_CONFIG_PATH).open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if data.get("attention_order", ["spatial", "channel"]) != ["spatial", "channel"]:
        raise ValueError("Attention order must be spatial then channel")
    return NAFNetSCAConfig(
        backbone=NAFNetConfig.from_dict(data),
        spatial_attention_enabled=bool(data.get("spatial_attention_enabled", False)),
        spatial_attention_kernel=int(data.get("spatial_attention_kernel", 7)),
        channel_attention_enabled=bool(data.get("channel_attention_enabled", False)),
        attention_type=str(data.get("attention_type", "")),
        reduction_ratio=int(data.get("reduction_ratio", 16)),
        attention_placement=str(data.get("attention_placement", "")),
    )


class CombinedAttention(nn.Module):
    """Apply spatial gating first, then channel recalibration."""

    def __init__(self, channels: int, spatial_kernel: int = 7, reduction_ratio: int = 16) -> None:
        super().__init__()
        self.spatial = SpatialAttention(spatial_kernel)
        self.channel = ChannelAttention(channels, reduction_ratio)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.channel(self.spatial(features))


class NAFNetSCA(nn.Module):
    """Combined-attention wrapper; the original NAFNet backbone is unmodified."""

    def __init__(self, config: NAFNetSCAConfig | None = None) -> None:
        super().__init__()
        self.config = config or load_nafnet_sca_config()
        self.backbone = NAFNet(self.config.backbone)
        cfg = self.config.backbone
        make = lambda channels: CombinedAttention(channels, self.config.spatial_attention_kernel, self.config.reduction_ratio)
        self.encoder_attentions = nn.ModuleList(
            nn.ModuleList(make(cfg.width * (2 ** stage)) for _ in range(count))
            for stage, count in enumerate(cfg.encoder_blocks)
        )
        self.middle_attentions = nn.ModuleList(
            make(cfg.width * (2 ** len(cfg.encoder_blocks))) for _ in range(cfg.middle_blocks)
        )
        self.decoder_attentions = nn.ModuleList(
            nn.ModuleList(make(cfg.width * (2 ** (len(cfg.decoder_blocks) - stage - 1))) for _ in range(count))
            for stage, count in enumerate(cfg.decoder_blocks)
        )

    def load_backbone_state_dict(self, state_dict: Mapping[str, torch.Tensor], strict: bool = True):
        """Load baseline NAFNet parameters only; attention parameters stay initialized."""
        payload = state_dict
        for key in ("params_ema", "params", "state_dict"):
            if isinstance(payload.get(key), Mapping):
                payload = payload[key]
                break
        backbone_keys = set(self.backbone.state_dict())
        normalized = {}
        for key, value in payload.items():
            key = str(key)
            if key.startswith("module."):
                key = key[7:]
            if key.startswith("backbone."):
                key = key[9:]
            if key in backbone_keys:
                normalized[key] = value
        return self.backbone.load_state_dict(normalized, strict=strict)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        backbone, cfg = self.backbone, self.config.backbone
        if inp.ndim != 4 or inp.shape[1] != cfg.input_channels:
            raise ValueError(f"Expected NCHW input with {cfg.input_channels} channels; got {tuple(inp.shape)}")
        h, w = inp.shape[-2:]
        if h < 1 or w < 1:
            raise ValueError("Input height and width must be positive")
        padded = backbone.check_image_size(inp)
        x = backbone.intro(padded)
        skips = []
        for blocks, down, gates in zip(backbone.encoders, backbone.downs, self.encoder_attentions):
            for block, gate in zip(blocks, gates):
                x = gate(block(x))
            skips.append(x)
            x = down(x)
        for block, gate in zip(backbone.middle_blks, self.middle_attentions):
            x = gate(block(x))
        for blocks, up, skip, gates in zip(backbone.decoders, backbone.ups, reversed(skips), self.decoder_attentions):
            x = up(x) + skip
            for block, gate in zip(blocks, gates):
                x = gate(block(x))
        return (backbone.ending(x) + padded)[:, :, :h, :w]
