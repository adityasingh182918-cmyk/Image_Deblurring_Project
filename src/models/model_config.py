"""Architecture-only configuration for the original GoPro NAFNet baseline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "nafnet_gopro_width32.json"


@dataclass(frozen=True)
class NAFNetConfig:
    input_channels: int
    output_channels: int
    width: int
    encoder_blocks: tuple[int, ...]
    middle_blocks: int
    decoder_blocks: tuple[int, ...]
    dw_expand: int = 2
    ffn_expand: int = 2
    dropout_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.input_channels < 1 or self.output_channels < 1:
            raise ValueError("Input and output channel counts must be positive")
        if self.input_channels != self.output_channels:
            raise ValueError("Original NAFNet uses an input residual; input and output channels must match")
        if self.width < 1 or self.middle_blocks < 1:
            raise ValueError("width and middle_blocks must be positive")
        if not self.encoder_blocks or len(self.encoder_blocks) != len(self.decoder_blocks):
            raise ValueError("Encoder and decoder block lists must be non-empty and have equal lengths")
        if any(n < 0 for n in (*self.encoder_blocks, *self.decoder_blocks)):
            raise ValueError("Encoder and decoder block counts cannot be negative")
        if self.dw_expand < 1 or self.ffn_expand < 1:
            raise ValueError("Expansion ratios must be positive")
        if not 0.0 <= self.dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in [0,1)")

    @property
    def padding_factor(self) -> int:
        return 2 ** len(self.encoder_blocks)

    @classmethod
    def from_dict(cls, values: dict) -> "NAFNetConfig":
        return cls(
            input_channels=int(values["input_channels"]),
            output_channels=int(values["output_channels"]),
            width=int(values["width"]),
            encoder_blocks=tuple(int(x) for x in values["encoder_blocks"]),
            middle_blocks=int(values["middle_blocks"]),
            decoder_blocks=tuple(int(x) for x in values["decoder_blocks"]),
            dw_expand=int(values.get("dw_expand", 2)),
            ffn_expand=int(values.get("ffn_expand", 2)),
            dropout_rate=float(values.get("dropout_rate", 0.0)),
        )


def load_model_config(path: Path | None = None) -> NAFNetConfig:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    return NAFNetConfig.from_dict(data)
