"""Configurable four-level U-Net for RGB image restoration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "unet_gopro.json"


@dataclass(frozen=True)
class UNetConfig:
    input_channels: int = 3
    output_channels: int = 3
    encoder_channels: tuple[int, ...] = (64, 128, 256, 512)
    bottleneck_channels: int = 1024

    def __post_init__(self) -> None:
        if self.input_channels < 1 or self.output_channels < 1:
            raise ValueError("Input and output channels must be positive")
        if len(self.encoder_channels) != 4 or any(channel < 1 for channel in self.encoder_channels):
            raise ValueError("This U-Net requires four positive encoder channel widths")
        if self.bottleneck_channels < 1:
            raise ValueError("bottleneck_channels must be positive")

    @classmethod
    def from_dict(cls, values: dict) -> "UNetConfig":
        return cls(
            input_channels=int(values["input_channels"]),
            output_channels=int(values["output_channels"]),
            encoder_channels=tuple(int(x) for x in values["encoder_channels"]),
            bottleneck_channels=int(values["bottleneck_channels"]),
        )


def load_unet_config(path: Path | None = None) -> UNetConfig:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as stream:
        return UNetConfig.from_dict(json.load(stream))


class ConvBlock(nn.Module):
    """Two same-padded Conv2d-BatchNorm-ReLU layers."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class UNet(nn.Module):
    """Standard four-stage encoder-decoder U-Net with RGB restoration output.

    Spatial input dimensions are padded on the bottom/right to a multiple of 16,
    then the prediction is cropped back to the original size. Pixel values are
    not normalized or clipped inside the model; callers use the project's
    existing float32 RGB [0, 1] tensor convention.
    """

    def __init__(self, config: UNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or load_unet_config()
        cfg = self.config
        widths = cfg.encoder_channels

        encoders = []
        previous = cfg.input_channels
        for width in widths:
            encoders.append(ConvBlock(previous, width))
            previous = width
        self.encoders = nn.ModuleList(encoders)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = ConvBlock(widths[-1], cfg.bottleneck_channels)

        decoder_inputs = (cfg.bottleneck_channels, *reversed(widths[1:]))
        decoder_outputs = tuple(reversed(widths))
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        current = decoder_inputs[0]
        for up_channels, out_channels in zip(decoder_inputs, decoder_outputs):
            self.upconvs.append(
                nn.ConvTranspose2d(up_channels, out_channels, kernel_size=2, stride=2)
            )
            self.decoders.append(ConvBlock(2 * out_channels, out_channels))
            current = out_channels
        self.output = nn.Conv2d(current, cfg.output_channels, kernel_size=1)

    @staticmethod
    def _pad_to_factor(image: torch.Tensor, factor: int) -> tuple[torch.Tensor, int, int]:
        height, width = image.shape[-2:]
        pad_h = (factor - height % factor) % factor
        pad_w = (factor - width % factor) % factor
        if pad_h or pad_w:
            image = F.pad(image, (0, pad_w, 0, pad_h))
        return image, pad_h, pad_w

    @staticmethod
    def _match_skip(features: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Align a decoder feature map to its skip size for odd/custom dimensions."""
        diff_h = skip.shape[-2] - features.shape[-2]
        diff_w = skip.shape[-1] - features.shape[-1]
        if diff_h > 0 or diff_w > 0:
            features = F.pad(features, (0, max(0, diff_w), 0, max(0, diff_h)))
        return features[..., : skip.shape[-2], : skip.shape[-1]]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError(f"U-Net expects a 4D NCHW tensor; received {tuple(image.shape)}")
        if image.shape[1] != self.config.input_channels:
            raise ValueError(
                f"Expected {self.config.input_channels} input channels, received {image.shape[1]}"
            )
        height, width = image.shape[-2:]
        if height < 1 or width < 1:
            raise ValueError("Input height and width must be positive")

        factor = 2 ** len(self.encoders)
        features, _, _ = self._pad_to_factor(image, factor)
        skips = []
        x = features
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)

        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = self._match_skip(upconv(x), skip)
            x = decoder(torch.cat((skip, x), dim=1))

        return self.output(x)[..., :height, :width]
