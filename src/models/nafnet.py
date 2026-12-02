"""Original U-shaped NAFNet image restoration architecture."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .model_config import NAFNetConfig, load_model_config
from .naf_block import NAFBlock


class NAFNet(nn.Module):
    """NAFNet with official-style encoder/decoder blocks and residual output."""

    def __init__(self, config: NAFNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or load_model_config()
        cfg = self.config
        self.intro = nn.Conv2d(cfg.input_channels, cfg.width, kernel_size=3, padding=1, bias=True)
        self.ending = nn.Conv2d(cfg.width, cfg.output_channels, kernel_size=3, padding=1, bias=True)
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()

        channels = cfg.width
        for block_count in cfg.encoder_blocks:
            self.encoders.append(
                nn.Sequential(*(NAFBlock(channels, cfg.dw_expand, cfg.ffn_expand, cfg.dropout_rate) for _ in range(block_count)))
            )
            self.downs.append(nn.Conv2d(channels, 2 * channels, kernel_size=2, stride=2, bias=True))
            channels *= 2

        self.middle_blks = nn.Sequential(
            *(NAFBlock(channels, cfg.dw_expand, cfg.ffn_expand, cfg.dropout_rate) for _ in range(cfg.middle_blocks))
        )

        for block_count in cfg.decoder_blocks:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(channels, 2 * channels, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            channels //= 2
            self.decoders.append(
                nn.Sequential(*(NAFBlock(channels, cfg.dw_expand, cfg.ffn_expand, cfg.dropout_rate) for _ in range(block_count)))
            )
        self.padder_size = cfg.padding_factor

    def check_image_size(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        pad_h = (self.padder_size - height % self.padder_size) % self.padder_size
        pad_w = (self.padder_size - width % self.padder_size) % self.padder_size
        return F.pad(x, (0, pad_w, 0, pad_h))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        if inp.ndim != 4:
            raise ValueError(f"NAFNet expects a 4D NCHW tensor; received shape {tuple(inp.shape)}")
        if inp.shape[1] != self.config.input_channels:
            raise ValueError(f"Expected {self.config.input_channels} input channels, received {inp.shape[1]}")
        original_h, original_w = inp.shape[-2:]
        if original_h < 1 or original_w < 1:
            raise ValueError("Input height and width must be positive")
        padded_input = self.check_image_size(inp)

        x = self.intro(padded_input)
        encoder_features = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encoder_features.append(x)
            x = down(x)

        x = self.middle_blks(x)
        for decoder, up, skip in zip(self.decoders, self.ups, reversed(encoder_features)):
            x = up(x)
            x = x + skip
            x = decoder(x)

        restored = self.ending(x) + padded_input
        return restored[:, :, :original_h, :original_w]
