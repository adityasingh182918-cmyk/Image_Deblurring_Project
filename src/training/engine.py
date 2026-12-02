"""Epoch training/validation engine for the next approved training stage.

This module defines the training procedure but is not executed by Stage 7B setup checks.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import torch
from tqdm.auto import tqdm

from .checkpoint import load_checkpoint, save_checkpoint
from .config import TrainingConfig, seed_everything
from .losses import build_loss
from .lr_scheduler import ExtendableCosineScheduler
from .metrics import validate_epoch
from .models import build_model


def create_optimizer(model, config: TrainingConfig):
    opt=config.values["optimizer"]
    if opt["type"].lower() != "adamw": raise ValueError("Only AdamW is configured")
    return torch.optim.AdamW(model.parameters(),lr=float(opt["learning_rate"]),
        weight_decay=float(opt["weight_decay"]),betas=tuple(opt["betas"]),eps=float(opt["eps"]))


def create_scheduler(optimizer, config: TrainingConfig):
    return ExtendableCosineScheduler(optimizer,config.total_steps,
        float(config.values["scheduler"]["minimum_learning_rate"]))


def _gpu_utilization_percent() -> str:
    try:
        value=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu","--format=csv,noheader,nounits"],
            text=True,timeout=3,stderr=subprocess.DEVNULL).strip().splitlines()[0]
        return value+"%"
    except Exception:
        return "unavailable"


def train_configured_model(config: TrainingConfig, train_loader, validation_loader, *,
                           resume_from: Path | None=None, extend_schedule: bool=False,
                           device: torch.device | None=None, latest_checkpoint_name: str="latest.pt",
                           best_checkpoint_name: str="best_psnr.pt", checkpoint_dir: Path | None=None,
                           log_dir: Path | None=None) -> list[dict]:
    """Run configured epochs; call only when the project owner authorizes training."""
    seed_everything(int(config.values["seed"]),bool(config.values["deterministic"]))
    device=device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=build_model(config.model_name).to(device)
    # Decouple identical data-order/augmentation RNG from architecture-specific construction.
    if resume_from is None:
        seed_everything(int(config.values["seed"]),bool(config.values["deterministic"]))
    optimizer=create_optimizer(model,config)
    scheduler=create_scheduler(optimizer,config)
    loss_fn=build_loss(config.values["loss"]).to(device)
    start_epoch=0; global_step=0; best_psnr=float("-inf"); lr_history=[]; metrics=[]
    if resume_from is not None:
        state=load_checkpoint(resume_from,model,optimizer,scheduler,device=device,
            loader_generator=getattr(train_loader,"generator",None),expected_total_steps=config.total_steps,
            allow_schedule_extension=extend_schedule)
        start_epoch=int(state["epoch"]); global_step=int(state["global_step"])
        best_psnr=float(state["best_validation_psnr"]); lr_history=list(state["lr_history"])
    out=config.output_dir; out.mkdir(parents=True,exist_ok=True)
    checkpoint_dir=Path(checkpoint_dir) if checkpoint_dir is not None else out
    log_dir=Path(log_dir) if log_dir is not None else out
    checkpoint_dir.mkdir(parents=True,exist_ok=True);log_dir.mkdir(parents=True,exist_ok=True)
    for epoch in range(start_epoch,int(config.values["epochs"])):
        epoch_started=time.perf_counter()
        if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
        model.train(); loss_sum=None; n=0; batch_index=0
        progress=tqdm(train_loader,desc=f"{config.model_name} epoch {epoch+1}/{config.values['epochs']}",
                      mininterval=1.0,leave=False)
        for blur,sharp in progress:
            blur=blur.to(device,non_blocking=True); sharp=sharp.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction=model(blur); loss=loss_fn(prediction,sharp)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite training output/loss at epoch {epoch+1}, step {global_step}")
            loss.backward()
            batch_index += 1
            if batch_index % 50 == 0 or batch_index == len(train_loader):
                finite_terms=[torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                if finite_terms and not bool(torch.stack(finite_terms).all()):
                    raise FloatingPointError(f"Nonfinite gradient at epoch {epoch+1}, step {global_step}")
            used_lr=scheduler.get_last_lr()[0]
            optimizer.step(); scheduler.step(); global_step += 1
            n += blur.shape[0]
            term=loss.detach().float()*blur.shape[0]
            loss_sum=term if loss_sum is None else loss_sum+term
            lr_history.append({"global_step":global_step,"learning_rate_used":used_lr,
                               "learning_rate_next":scheduler.get_last_lr()[0]})
            if batch_index % 20 == 0 or batch_index == len(train_loader):
                progress.set_postfix(loss=f"{float((loss_sum/max(1,n)).detach().cpu()):.4f}",lr=f"{used_lr:.2e}")
        expected_training=int(config.values["training_pairs"])
        if n != expected_training:
            raise RuntimeError(f"Epoch {epoch+1} consumed {n}/{expected_training} training pairs; refusing to continue")
        val=validate_epoch(model,validation_loader,loss_fn,device)
        expected_validation=int(config.values["validation_pairs"])
        if val["images"] != expected_validation:
            raise RuntimeError(f"Epoch {epoch+1} validated {val['images']}/{expected_validation} pairs; refusing to continue")
        row={"epoch":epoch+1,"global_step":global_step,"training_loss":float((loss_sum/max(1,n)).cpu()) if loss_sum is not None else 0.0,**val,
             "learning_rate":scheduler.get_last_lr()[0],"epoch_duration_seconds":time.perf_counter()-epoch_started,
             "training_images":n,"training_batches":batch_index,
             "peak_allocated_gpu_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0,
             "peak_reserved_gpu_bytes":torch.cuda.max_memory_reserved(device) if device.type=="cuda" else 0}
        metrics.append(row)
        best_improved=row["psnr"] > best_psnr
        if best_improved:
            best_psnr=row["psnr"]
            save_checkpoint(checkpoint_dir/best_checkpoint_name,model,optimizer,scheduler,epoch+1,global_step,best_psnr,
                config.values,lr_history,getattr(train_loader,"generator",None))
        save_checkpoint(checkpoint_dir/latest_checkpoint_name,model,optimizer,scheduler,epoch+1,global_step,best_psnr,
            config.values,lr_history,getattr(train_loader,"generator",None))
        with (log_dir/"metrics.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
        (log_dir/"learning_rate_history.json").write_text(json.dumps(lr_history,indent=2),encoding="utf-8")
        print(f"MODEL: {config.model_name}\nEPOCH: {epoch+1}/{config.values['epochs']}\n"
              f"TRAINING BATCHES: {batch_index}/{len(train_loader)}\n"
              f"TRAINING LOSS: {row['training_loss']:.6f}\n"
              f"VALIDATION LOSS: {row['validation_loss']:.6f}\n"
              f"VALIDATION PSNR: {row['psnr']:.4f} dB\nVALIDATION SSIM: {row['ssim']:.6f}\n"
              f"EPOCH TIME: {row['epoch_duration_seconds']/60:.2f} min\n"
              f"GPU UTILIZATION: {_gpu_utilization_percent()}\n"
              f"GPU MEMORY: peak allocated={row['peak_allocated_gpu_bytes']/2**30:.2f} GiB; "
              f"peak reserved={row['peak_reserved_gpu_bytes']/2**30:.2f} GiB\n"
              f"CHECKPOINT STATUS: latest={latest_checkpoint_name} saved; "
              f"best={best_checkpoint_name} {'updated' if best_improved else 'unchanged'}\n",flush=True)
    return metrics
