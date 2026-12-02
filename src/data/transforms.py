"""Paired crop, augmentation, and RGB tensor conversion."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


class PairedImageTransform:
    """Apply matching geometry to a blur/target pair, then return RGB float tensors."""

    def __init__(self, patch_size: int | tuple[int, int] | None = None, augment: bool = False) -> None:
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        if patch_size is not None and (len(patch_size) != 2 or min(patch_size) < 1):
            raise ValueError("patch_size must be a positive int, (height, width), or None")
        self.patch_size = patch_size
        self.augment = augment

    def __call__(self, blur: Image.Image, sharp: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        if blur.size != sharp.size:
            raise ValueError(f"Paired image dimensions differ: blur={blur.size}, sharp={sharp.size}")
        blur, sharp = blur.convert("RGB"), sharp.convert("RGB")
        if self.patch_size is not None:
            patch_h, patch_w = self.patch_size
            image_w, image_h = blur.size
            if patch_h > image_h or patch_w > image_w:
                raise ValueError(
                    f"Patch {patch_w}x{patch_h} exceeds image bounds {image_w}x{image_h}"
                )
            top = int(torch.randint(0, image_h - patch_h + 1, ()).item())
            left = int(torch.randint(0, image_w - patch_w + 1, ()).item())
            box = (left, top, left + patch_w, top + patch_h)
            blur, sharp = blur.crop(box), sharp.crop(box)
        if self.augment:
            if bool(torch.rand(()) < 0.5):
                blur, sharp = blur.transpose(Image.Transpose.FLIP_LEFT_RIGHT), sharp.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if bool(torch.rand(()) < 0.5):
                blur, sharp = blur.transpose(Image.Transpose.FLIP_TOP_BOTTOM), sharp.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            turns = int(torch.randint(0, 4, ()).item())
            for _ in range(turns):
                blur, sharp = blur.transpose(Image.Transpose.ROTATE_90), sharp.transpose(Image.Transpose.ROTATE_90)
        return self.to_tensor(blur), self.to_tensor(sharp)

    @staticmethod
    def to_tensor(image: Image.Image) -> torch.Tensor:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        return torch.from_numpy(array).permute(2, 0, 1).contiguous().to(dtype=torch.float32).div_(255.0)
