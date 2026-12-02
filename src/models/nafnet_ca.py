"""Original NAFNet backbone with separate SE-style Channel Attention gates."""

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


DEFAULT_CA_CONFIG_PATH = PROJECT_ROOT / "configs" / "nafnet_gopro_width32_ca.json"


@dataclass(frozen=True)
class NAFNetCAConfig:
    backbone: NAFNetConfig
    channel_attention_enabled: bool = True
    attention_type: str = "se"
    reduction_ratio: int = 16
    attention_placement: str = "after_each_nafblock"

    def __post_init__(self) -> None:
        if not self.channel_attention_enabled:
            raise ValueError("NAFNetCA requires channel_attention_enabled=true")
        if self.attention_type.lower() != "se":
            raise ValueError("Only attention_type='se' is supported in Stage 5")
        if self.reduction_ratio < 1:
            raise ValueError("reduction_ratio must be positive")
        if self.attention_placement != "after_each_nafblock":
            raise ValueError("Only attention_placement='after_each_nafblock' is supported")


def load_nafnet_ca_config(path: Path | None = None) -> NAFNetCAConfig:
    config_path = Path(path) if path is not None else DEFAULT_CA_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    return NAFNetCAConfig(
        backbone=NAFNetConfig.from_dict(data),
        channel_attention_enabled=bool(data.get("channel_attention_enabled", False)),
        attention_type=str(data.get("attention_type", "")),
        reduction_ratio=int(data.get("reduction_ratio", 16)),
        attention_placement=str(data.get("attention_placement", "after_each_nafblock")),
    )


class NAFNetCA(nn.Module):
    """NAFNet-CA wraps unmodified NAFNet and gates each NAFBlock output."""

    def __init__(self, config: NAFNetCAConfig | None = None) -> None:
        super().__init__()
        self.config = config or load_nafnet_ca_config()
        self.backbone = NAFNet(self.config.backbone)
        cfg = self.config.backbone
        ratio = self.config.reduction_ratio

        self.encoder_attentions = nn.ModuleList(
            nn.ModuleList(ChannelAttention(cfg.width * (2**stage), ratio) for _ in range(block_count))
            for stage, block_count in enumerate(cfg.encoder_blocks)
        )
        middle_channels = cfg.width * (2 ** len(cfg.encoder_blocks))
        self.middle_attentions = nn.ModuleList(
            ChannelAttention(middle_channels, ratio) for _ in range(cfg.middle_blocks)
        )
        self.decoder_attentions = nn.ModuleList(
            nn.ModuleList(
                ChannelAttention(cfg.width * (2 ** (len(cfg.decoder_blocks) - stage - 1)), ratio)
                for _ in range(block_count)
            )
            for stage, block_count in enumerate(cfg.decoder_blocks)
        )

    def load_backbone_state_dict(self, state_dict: Mapping[str, torch.Tensor], strict: bool = True):
        """Load compatible original NAFNet weights, leaving new CA layers initialized.

        Supports raw NAFNet state dicts, `module.` prefixes, and common
        `params`, `params_ema`, or `state_dict` checkpoint wrappers.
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
            raise ValueError(f"NAFNetCA expects a 4D NCHW tensor; received shape {tuple(inp.shape)}")
        if inp.shape[1] != cfg.input_channels:
            raise ValueError(f"Expected {cfg.input_channels} input channels, received {inp.shape[1]}")
        original_h, original_w = inp.shape[-2:]
        if original_h < 1 or original_w < 1:
            raise ValueError("Input height and width must be positive")
        padded_input = backbone.check_image_size(inp)
        x = backbone.intro(padded_input)

        encoder_features = []
        for blocks, down, attentions in zip(backbone.encoders, backbone.downs, self.encoder_attentions):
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
