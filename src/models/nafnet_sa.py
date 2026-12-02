"""Original NAFNet backbone with a separate spatial gate after every NAFBlock."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .model_config import NAFNetConfig, PROJECT_ROOT, load_model_config
from .spatial_attention import SpatialAttention
from .nafnet import NAFNet


DEFAULT_SA_CONFIG_PATH = PROJECT_ROOT / "configs" / "nafnet_gopro_width32_sa.json"


@dataclass(frozen=True)
class NAFNetSAConfig:
    backbone: NAFNetConfig
    spatial_attention_enabled: bool = True
    spatial_attention_kernel: int = 7
    attention_placement: str = "after_each_nafblock"

    def __post_init__(self) -> None:
        if not self.spatial_attention_enabled:
            raise ValueError("NAFNetSA requires spatial_attention_enabled=true")
        if self.spatial_attention_kernel < 1 or self.spatial_attention_kernel % 2 == 0:
            raise ValueError("spatial_attention_kernel must be a positive odd number")
        if self.attention_placement != "after_each_nafblock":
            raise ValueError("Only attention_placement='after_each_nafblock' is supported")


def load_nafnet_sa_config(path: Path | None = None) -> NAFNetSAConfig:
    config_path = Path(path) if path is not None else DEFAULT_SA_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    backbone_config = NAFNetConfig.from_dict(data)
    return NAFNetSAConfig(
        backbone=backbone_config,
        spatial_attention_enabled=bool(data.get("spatial_attention_enabled", False)),
        spatial_attention_kernel=int(data.get("spatial_attention_kernel", 7)),
        attention_placement=str(data.get("attention_placement", "after_each_nafblock")),
    )


class NAFNetSA(nn.Module):
    """NAFNet-SA; wraps an unchanged NAFNet and gates every NAFBlock output."""

    def __init__(self, config: NAFNetSAConfig | None = None) -> None:
        super().__init__()
        self.config = config or load_nafnet_sa_config()
        self.backbone = NAFNet(self.config.backbone)
        kernel = self.config.spatial_attention_kernel
        cfg = self.config.backbone

        encoder_channels = [cfg.width * (2**stage) for stage in range(len(cfg.encoder_blocks))]
        decoder_channels = [cfg.width * (2**stage) for stage in reversed(range(len(cfg.decoder_blocks)))]
        self.encoder_attentions = nn.ModuleList(
            nn.ModuleList(SpatialAttention(kernel) for _ in range(block_count))
            for block_count in cfg.encoder_blocks
        )
        self.middle_attentions = nn.ModuleList(
            SpatialAttention(kernel) for _ in range(cfg.middle_blocks)
        )
        self.decoder_attentions = nn.ModuleList(
            nn.ModuleList(SpatialAttention(kernel) for _ in range(block_count))
            for block_count in cfg.decoder_blocks
        )
        self._feature_channels = {
            "encoder": encoder_channels,
            "middle": cfg.width * (2 ** len(cfg.encoder_blocks)),
            "decoder": decoder_channels,
        }

    def load_backbone_state_dict(self, state_dict: Mapping[str, torch.Tensor], strict: bool = True):
        """Load original NAFNet weights into the wrapped backbone only.

        Accepts a raw NAFNet state dict or common checkpoint wrappers. The new
        attention layers keep their independent initialization.
        """
        payload = state_dict
        for wrapper_key in ("params_ema", "params", "state_dict"):
            nested = payload.get(wrapper_key) if isinstance(payload, Mapping) else None
            if isinstance(nested, Mapping):
                payload = nested
                break
        backbone_keys = set(self.backbone.state_dict())
        normalized = {}
        for key, value in payload.items():
            key = str(key)
            if key.startswith("module."):
                key = key[len("module."):]
            if key.startswith("backbone."):
                key = key[len("backbone."):]
            if key in backbone_keys:
                normalized[key] = value
        return self.backbone.load_state_dict(normalized, strict=strict)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        backbone = self.backbone
        cfg = self.config.backbone
        if inp.ndim != 4:
            raise ValueError(f"NAFNetSA expects a 4D NCHW tensor; received shape {tuple(inp.shape)}")
        if inp.shape[1] != cfg.input_channels:
            raise ValueError(f"Expected {cfg.input_channels} input channels, received {inp.shape[1]}")
        original_h, original_w = inp.shape[-2:]
        if original_h < 1 or original_w < 1:
            raise ValueError("Input height and width must be positive")
        padded_input = backbone.check_image_size(inp)
        x = backbone.intro(padded_input)

        encoder_features = []
        for stage, (blocks, down, attentions) in enumerate(
            zip(backbone.encoders, backbone.downs, self.encoder_attentions)
        ):
            for block, attention in zip(blocks, attentions):
                x = attention(block(x))
            encoder_features.append(x)
            x = down(x)

        for block, attention in zip(backbone.middle_blks, self.middle_attentions):
            x = attention(block(x))

        for blocks, up, skip, attentions in zip(
            backbone.decoders, backbone.ups, reversed(encoder_features), self.decoder_attentions
        ):
            x = up(x) + skip
            for block, attention in zip(blocks, attentions):
                x = attention(block(x))

        restored = backbone.ending(x) + padded_input
        return restored[:, :, :original_h, :original_w]
