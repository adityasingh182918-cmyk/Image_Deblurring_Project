"""GPU-friendly PSNR/SSIM and validation loop preserving project metric settings.

SSIM is the RGB skimage formulation used by :mod:`metrics.py`: Gaussian weights
with sigma=1.5/truncate=3.5, range=1, population covariance, channel mean, and
the same valid-center border crop.  The implementation may be enabled for
training only after the recorded parity check passes on the target device.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def _gaussian_kernel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # skimage/scipy gaussian_filter default: sigma=1.5, truncate=3.5 => radius 5.
    coord = torch.arange(-5, 6, dtype=dtype, device=device)
    gaussian = torch.exp(-0.5 * (coord / 1.5).square())
    gaussian = gaussian / gaussian.sum()
    return torch.outer(gaussian, gaussian).view(1, 1, 11, 11)


def ssim_torch_rgb(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Return one RGB SSIM value per image, with skimage-compatible settings."""
    if pred.ndim != 4 or pred.shape != target.shape or pred.shape[1] != 3:
        raise ValueError("ssim_torch_rgb expects matching [N,3,H,W] tensors")
    if min(pred.shape[-2:]) < 11:
        raise ValueError("SSIM needs both spatial dimensions at least 11 for the 11-pixel window")
    # Match the existing metric's clipping and float32 arithmetic.
    x = pred.detach().float().clamp(0.0, data_range)
    y = target.detach().float().clamp(0.0, data_range)
    n, c, h, w = x.shape
    # Five Gaussian moments in one grouped convolution reduce launch overhead.
    moments = torch.cat((x, y, x.square(), y.square(), x * y), dim=1)
    kernel = _gaussian_kernel(x.device, x.dtype).expand(n * 5 * c, 1, 11, 11).contiguous()
    filtered = F.conv2d(moments.reshape(1, n * 5 * c, h, w), kernel,
                        groups=n * 5 * c).reshape(n, 5, c, h - 10, w - 10)
    ux, uy, uxx, uyy, uxy = filtered.unbind(dim=1)
    vx = uxx - ux.square()
    vy = uyy - uy.square()
    vxy = uxy - ux * uy
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    score = ((2.0 * ux * uy + c1) * (2.0 * vxy + c2)) / (
        (ux.square() + uy.square() + c1) * (vx + vy + c2)
    )
    return score.to(torch.float64).mean(dim=(1, 2, 3)).to(torch.float32)


def psnr_torch(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Return per-image PSNR using the project's clamp-to-[0,1] MSE definition."""
    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError("psnr_torch expects matching NCHW tensors")
    p = pred.detach().float().clamp(0.0, data_range)
    t = target.detach().float().clamp(0.0, data_range)
    mse = (p - t).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
    return 10.0 * torch.log10((data_range ** 2) / mse)


@torch.inference_mode()
def validate_epoch_optimized(model, loader, loss_fn, device: torch.device,
                             description: str = "Validation", total_images: int | None = None) -> dict[str, Any]:
    """Compute validation metrics with one scalar transfer after all images."""
    model.eval()
    count = 0
    sums = torch.zeros(3, device=device, dtype=torch.float64)
    progress = tqdm(loader, desc=description, total=len(loader), unit="image", leave=True,
                    mininterval=0.5, dynamic_ncols=True)
    for blur, sharp in progress:
        blur = blur.to(device, non_blocking=True)
        sharp = sharp.to(device, non_blocking=True)
        pred = model(blur)
        batch = int(blur.shape[0])
        loss = loss_fn(pred, sharp).detach().double()
        psnr = psnr_torch(pred, sharp, 1.0).double()
        ssim = ssim_torch_rgb(pred, sharp, 1.0).double()
        sums[0].add_(loss * batch)
        sums[1].add_(psnr.sum())
        sums[2].add_(ssim.sum())
        count += batch
    if not count:
        raise ValueError("Validation loader is empty")
    # A single D2H synchronization for final metrics.
    loss_value, psnr_value, ssim_value = (sums / count).cpu().tolist()
    result = {"validation_loss": float(loss_value), "psnr": float(psnr_value),
              "ssim": float(ssim_value), "images": count}
    if total_images is not None and count != total_images:
        raise RuntimeError(f"Validation consumed {count}/{total_images} images")
    return result
