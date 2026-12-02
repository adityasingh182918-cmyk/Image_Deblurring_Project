"""Validation loss, PSNR, and RGB SSIM for [0,1] GoPro tensors."""

from __future__ import annotations

import math

import numpy as np
import torch
from skimage.metrics import structural_similarity


def batch_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float=1.0) -> list[float]:
    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError("batch_psnr expects matching NCHW tensors")
    p=pred.detach().float().clamp(0.0,data_range)
    t=target.detach().float().clamp(0.0,data_range)
    mse=(p-t).square().mean(dim=(1,2,3)).clamp_min(1e-12)
    return [10.0*math.log10(data_range**2/float(x)) for x in mse.cpu()]


def batch_ssim(pred: torch.Tensor, target: torch.Tensor, data_range: float=1.0) -> list[float]:
    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError("batch_ssim expects matching NCHW tensors")
    p=pred.detach().float().clamp(0.0,data_range).cpu().permute(0,2,3,1).numpy()
    t=target.detach().float().clamp(0.0,data_range).cpu().permute(0,2,3,1).numpy()
    if min(p.shape[1:3]) < 7:
        raise ValueError("SSIM requires image height and width at least 7")
    return [float(structural_similarity(a,b,data_range=data_range,channel_axis=-1,
            gaussian_weights=True,use_sample_covariance=False)) for a,b in zip(p,t)]


@torch.inference_mode()
def validate_epoch(model, loader, loss_fn, device: torch.device) -> dict[str,float]:
    model.eval(); weighted_loss=0.0; count=0; psnr_values=[]; ssim_values=[]
    for blur,sharp in loader:
        blur=blur.to(device,non_blocking=True); sharp=sharp.to(device,non_blocking=True)
        pred=model(blur); loss=loss_fn(pred,sharp); batch=int(blur.shape[0])
        weighted_loss += float(loss.detach().float().cpu())*batch; count += batch
        psnr_values.extend(batch_psnr(pred,sharp,1.0)); ssim_values.extend(batch_ssim(pred,sharp,1.0))
    if not count: raise ValueError("Validation loader is empty")
    return {"validation_loss":weighted_loss/count,"psnr":float(np.mean(psnr_values)),"ssim":float(np.mean(ssim_values)),"images":count}
