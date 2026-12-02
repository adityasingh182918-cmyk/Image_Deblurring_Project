"""PyTorch dataset for paired GoPro blur/sharp images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from .splits import _image_map
from .transforms import PairedImageTransform


@dataclass(frozen=True)
class ImagePair:
    split: str
    sequence: str
    stem: str
    blur_path: Path
    sharp_path: Path


class GoProDeblurDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load filename-matched `blur/` and `sharp/` images; never reads `blur_gamma/`."""

    def __init__(
        self,
        dataset_root: Path,
        split: str,
        sequences: list[str] | tuple[str, ...],
        transform: Callable[[Image.Image, Image.Image], tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError("split must name the physical dataset directory: 'train' or 'test'")
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.split = split
        self.sequences = tuple(sequences)
        self.transform = transform or PairedImageTransform()
        self.pairs: list[ImagePair] = []
        split_root = self.dataset_root / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"Dataset split folder does not exist: {split_root}")
        if len(set(self.sequences)) != len(self.sequences):
            raise ValueError(f"Duplicate sequence names requested for {split}")
        for sequence in self.sequences:
            sequence_root = split_root / sequence
            if not sequence_root.is_dir():
                raise FileNotFoundError(f"Sequence folder does not exist: {sequence_root}")
            blur_map = _image_map(sequence_root / "blur")
            sharp_map = _image_map(sequence_root / "sharp")
            duplicates = sorted(stem for stem, files in (*blur_map.items(), *sharp_map.items()) if len(files) != 1)
            if duplicates:
                raise ValueError(f"Duplicate image filename stems in {split}/{sequence}: {duplicates[:10]}")
            missing_sharp = sorted(blur_map.keys() - sharp_map.keys())
            missing_blur = sorted(sharp_map.keys() - blur_map.keys())
            if missing_sharp or missing_blur:
                raise ValueError(
                    f"Unpaired filenames in {split}/{sequence}; missing sharp for {missing_sharp[:10]}, "
                    f"missing blur for {missing_blur[:10]}"
                )
            for stem in sorted(blur_map):
                blur_path, sharp_path = blur_map[stem][0], sharp_map[stem][0]
                if blur_path.stem.casefold() != sharp_path.stem.casefold():
                    raise ValueError(f"Pair stem mismatch: {blur_path} vs {sharp_path}")
                self.pairs.append(ImagePair(split, sequence, stem, blur_path, sharp_path))
        if not self.pairs:
            raise ValueError(f"No matched blur/sharp image pairs found for {split} sequences {self.sequences}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self.pairs[index]
        try:
            with Image.open(pair.blur_path) as image:
                blur = image.convert("RGB")
                blur.load()
            with Image.open(pair.sharp_path) as image:
                sharp = image.convert("RGB")
                sharp.load()
        except (OSError, UnidentifiedImageError) as exc:
            raise RuntimeError(
                f"Could not decode paired images for {pair.split}/{pair.sequence}/{pair.stem}: "
                f"blur={pair.blur_path}, sharp={pair.sharp_path}: {exc}"
            ) from exc
        if blur.size != sharp.size:
            raise ValueError(
                f"Pair dimensions differ for {pair.split}/{pair.sequence}/{pair.stem}: "
                f"blur={blur.size}, sharp={sharp.size}"
            )
        try:
            blur_tensor, sharp_tensor = self.transform(blur, sharp)
        except Exception as exc:
            raise RuntimeError(
                f"Transform failed for {pair.split}/{pair.sequence}/{pair.stem} "
                f"({blur.width}x{blur.height}): {exc}"
            ) from exc
        if blur_tensor.shape != sharp_tensor.shape:
            raise RuntimeError(
                f"Transformed pair shape mismatch for {pair.sequence}/{pair.stem}: "
                f"blur={tuple(blur_tensor.shape)}, sharp={tuple(sharp_tensor.shape)}"
            )
        return blur_tensor, sharp_tensor
