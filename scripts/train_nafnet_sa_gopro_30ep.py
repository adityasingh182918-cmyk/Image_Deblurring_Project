"""Preflight and train an independent 30-epoch NAFNet-SA GoPro run."""
from __future__ import annotations

import ctypes
import json
import math
import msvcrt
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import GoProDeblurDataset
from src.data.transforms import PairedImageTransform
from src.models.nafnet_sa import NAFNetSA, load_nafnet_sa_config
from src.models.naf_block import NAFBlock
from src.models.spatial_attention import SpatialAttention
from src.training.checkpoint import capture_rng_state, restore_rng_state
from src.training.config import seed_everything
from src.training.engine import create_optimizer, create_scheduler
from src.training.final_engine import ResourceMonitor, gpu_snapshot, ram_snapshot
from src.training.losses import build_loss
from src.training.metrics_optimized import validate_epoch_optimized


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _dataset_loaders(config: dict, manifest: dict):
    dataset_root = ROOT / config["dataset_root"]
    train = GoProDeblurDataset(
        dataset_root, "train", manifest[config["training_split_key"]],
        PairedImageTransform(config["patch_size"], augment=True),
    )
    validation = GoProDeblurDataset(
        dataset_root, "train", manifest[config["validation_split_key"]],
        PairedImageTransform(None, augment=False),
    )
    generator = torch.Generator().manual_seed(int(config["seed"]))
    common = {
        "num_workers": int(config["num_workers"]),
        "pin_memory": bool(config["pin_memory"]),
        "persistent_workers": False,
        "drop_last": False,
    }
    train_loader = DataLoader(train, batch_size=int(config["batch_size"]), shuffle=True,
                              generator=generator, **common)
    val_loader = DataLoader(validation, batch_size=1, shuffle=False,
                            num_workers=0, pin_memory=bool(config["pin_memory"]), drop_last=False)
    quick_indices = []
    by_sequence = {seq: [] for seq in manifest[config["validation_split_key"]]}
    for index, pair in enumerate(validation.pairs):
        by_sequence[pair.sequence].append(index)
    import random
    rng = random.Random(int(config["seed"]))
    for sequence in manifest[config["validation_split_key"]]:
        samples = by_sequence[sequence]
        if not samples:
            raise RuntimeError(f"Validation sequence has no image pairs: {sequence}")
        quick_indices.extend(sorted(rng.sample(samples, min(4, len(samples)))))
    quick_loader = DataLoader(Subset(validation, sorted(quick_indices)), batch_size=1, shuffle=False,
                              num_workers=0, pin_memory=bool(config["pin_memory"]), drop_last=False)
    return train_loader, val_loader, quick_loader, generator


def _config_adapter(config: dict):
    class Adapter:
        values = config
        total_steps = int(config["scheduler"]["total_steps"])
    return Adapter()


def _save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, global_step: int,
                     best_psnr: float, config: dict, history: list[dict], lr_history: list[dict],
                     loader_generator: torch.Generator) -> None:
    payload = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "epoch": int(epoch),
        "global_step": int(global_step), "best_validation_psnr": float(best_psnr),
        "config": config, "training_history": history, "lr_history": lr_history,
        "rng_state": capture_rng_state(loader_generator),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load_checkpoint(path: Path, model, optimizer, scheduler, device,
                     loader_generator, config: dict) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved = payload.get("config", {})
    if saved.get("experiment_id") != config["experiment_id"] or saved.get("model_name") != "NAFNet-SA":
        raise RuntimeError("Refusing to resume a checkpoint from another experiment or model")
    if int(payload.get("scheduler", {}).get("total_steps", -1)) != int(config["scheduler"]["total_steps"]):
        raise RuntimeError("Checkpoint cosine schedule differs from this 30-epoch experiment")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    restore_rng_state(payload["rng_state"], loader_generator)
    return payload


def _write_status(root: Path, config: dict, status: str, epoch: int,
                  global_step: int, errors: list[str] | None = None) -> None:
    payload = {
        "experiment_id": config["experiment_id"], "model": "NAFNet-SA",
        "status": status, "last_completed_epoch": int(epoch),
        "global_step": int(global_step), "updated_utc": datetime.now(timezone.utc).isoformat(),
        "official_test_used": False, "errors": errors or [],
    }
    (root / "training_status.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _report(config: dict, history: list[dict], root: Path, start_utc: str,
            total_runtime_seconds: float, errors: list[str] | None = None,
            status: str = "RUNNING") -> dict:
    full_rows = [row for row in history if row.get("full_validation") is not None]
    best = max(full_rows, key=lambda row: row["full_validation"]["psnr"]) if full_rows else None
    return {
        "status": status, "experiment_id": config["experiment_id"], "model": "NAFNet-SA",
        "architecture_config": config["model_config"], "initialization": "scratch",
        "epochs_target": int(config["epochs"]), "epochs_completed": len(history),
        "global_step": history[-1]["global_step"] if history else 0,
        "training_pairs_per_epoch": int(config["training_pairs"]),
        "training_batches_per_epoch": int(config["scheduler"]["steps_per_epoch"]),
        "configuration": config, "device": torch.cuda.get_device_name(0),
        "started_utc": start_utc, "total_runtime_seconds": float(total_runtime_seconds),
        "summed_epoch_duration_seconds": sum(float(x["epoch_duration_seconds"]) for x in history),
        "summed_validation_seconds": sum(float(x["validation_duration_seconds"]) for x in history),
        "peak_allocated_gpu_bytes": max((int(x["peak_allocated_gpu_bytes"]) for x in history), default=0),
        "peak_reserved_gpu_bytes": max((int(x["peak_reserved_gpu_bytes"]) for x in history), default=0),
        "best_full_validation": ({"epoch": best["epoch"], **best["full_validation"]} if best else None),
        "checkpoint_latest": str(root / "checkpoints" / "latest.pth"),
        "checkpoint_best_full_validation_psnr": (str(root / "checkpoints" / "best_psnr.pth") if best else None),
        "official_test_used": False, "training_history": history, "errors": errors or [],
    }


def _write_markdown(path: Path, report: dict) -> None:
    best = report["best_full_validation"]
    lines = [
        "# NAFNet-SA GoPro 30-Epoch Training Report", "",
        f"Status: **{report['status']}**", "",
        f"- Completed: {report['epochs_completed']}/{report['epochs_target']} epochs.",
        f"- Training data: {report['training_pairs_per_epoch']} pairs / {report['training_batches_per_epoch']} batches per epoch.",
        "- Architecture: NAFNet-SA, width 32, encoder [1, 1, 1, 28], one middle block, decoder [1, 1, 1, 1], RGB; 36 separate 7×7 spatial gates after every NAFBlock; no extra SE-style channel attention.",
        "- Initialization: from scratch; no pretrained or prior experiment checkpoint loaded. Backbone layers use their implementation defaults. Every spatial gate uses the existing Xavier-uniform convolution weight and zero-bias initialization.",
        "- Training: batch 4, 256×256, FP32, AdamW (lr 0.001, wd 0.001, betas 0.9/0.9), PSNRLoss, 30-epoch cosine schedule.",
        f"- Total runtime: {report['total_runtime_seconds'] / 3600:.2f} hours; summed epoch time {report['summed_epoch_duration_seconds'] / 3600:.2f} hours.",
        f"- Peak CUDA memory: {report['peak_allocated_gpu_bytes'] / 2**30:.2f} GiB allocated / {report['peak_reserved_gpu_bytes'] / 2**30:.2f} GiB reserved.",
        f"- Best full-validation result: epoch {best['epoch']}, PSNR {best['psnr']:.4f} dB, SSIM {best['ssim']:.6f}, loss {best['validation_loss']:.6f} over {best['images']} images." if best else "- Best full-validation result: unavailable.",
        f"- Latest checkpoint: `{report['checkpoint_latest']}`.",
        f"- Best checkpoint: `{report['checkpoint_best_full_validation_psnr']}`.",
        "- Official GoPro test split used: **No**.", "",
        "## Epoch metrics", "",
        "| Epoch | Train loss | Validation kind | Val loss | PSNR dB | SSIM | Images | Train min | Val min | Peak allocated GiB | Peak reserved GiB |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["training_history"]:
        lines.append(f"| {row['epoch']} | {row['training_loss']:.6f} | {row['validation_kind']} | {row['validation_loss']:.6f} | {row['validation_psnr']:.4f} | {row['validation_ssim']:.6f} | {row['validation_images']} | {row['training_duration_seconds']/60:.2f} | {row['validation_duration_seconds']/60:.2f} | {row['peak_allocated_gpu_bytes']/2**30:.2f} | {row['peak_reserved_gpu_bytes']/2**30:.2f} |")
    lines += ["", "Quick-subset validation is monitoring-only. Best checkpoint selection uses full validation over all 378 images.", ""]
    if report["errors"]:
        lines += ["## Errors", ""] + [f"- {item}" for item in report["errors"]] + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_plots(root: Path, history: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plots = root / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, [row["training_loss"] for row in history], "o-", label="training PSNRLoss")
    ax.set(xlabel="Epoch", ylabel="PSNRLoss", title="NAFNet-SA Training Loss")
    ax.grid(True, alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(plots / "training_loss.png", dpi=150); plt.close(fig)
    full = [row for row in history if row.get("full_validation")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if full:
        ax.plot([r["epoch"] for r in full], [r["full_validation"]["psnr"] for r in full], "o-", label="full validation PSNR")
        ax.set(xlabel="Epoch", ylabel="PSNR (dB)", title="Full Validation PSNR")
        ax.grid(True, alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(plots / "validation_psnr.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if full:
        ax.plot([r["epoch"] for r in full], [r["full_validation"]["ssim"] for r in full], "o-", label="full validation SSIM")
        ax.set(xlabel="Epoch", ylabel="SSIM", title="Full Validation SSIM")
        ax.grid(True, alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(plots / "validation_ssim.png", dpi=150)
    plt.close(fig)


def _load_prior_state(config: dict, root: Path, model, optimizer, scheduler,
                      loader_generator: torch.Generator, device):
    latest = root / "checkpoints" / "latest.pth"
    if latest.is_file():
        payload = _load_checkpoint(latest, model, optimizer, scheduler, device,
                                   loader_generator, config)
        return (int(payload["epoch"]), int(payload["global_step"]),
                float(payload["best_validation_psnr"]), list(payload.get("training_history", [])),
                list(payload.get("lr_history", [])))
    allowed = {"preflight_report.json", "training_config.json", "training_status.json", "training.lock"}
    if root.exists():
        unexpected = [p.name for p in root.iterdir()
                      if p.name not in allowed and not p.name.startswith("preflight_attempt")]
        if unexpected:
            raise RuntimeError(f"Fresh experiment directory contains unexpected files: {unexpected}")
    return 0, 0, float("-inf"), [], []


def train(config: dict, train_loader, validation_loader, quick_loader,
          loader_generator: torch.Generator, root: Path) -> dict:
    device = torch.device("cuda")
    seed_everything(int(config["seed"]), bool(config["deterministic"]))
    model = NAFNetSA(load_nafnet_sa_config(ROOT / config["model_config"])).to(device)
    seed_everything(int(config["seed"]), bool(config["deterministic"]))
    training_config = _config_adapter(config)
    optimizer = create_optimizer(model, training_config)
    scheduler = create_scheduler(optimizer, training_config)
    loss_fn = build_loss(config["loss"]).to(device)
    start_epoch, global_step, best_psnr, history, lr_history = _load_prior_state(
        config, root, model, optimizer, scheduler, loader_generator, device,
    )
    if start_epoch >= int(config["epochs"]):
        if start_epoch == int(config["epochs"]):
            return _report(config, history, root, history[0].get("started_utc", datetime.now(timezone.utc).isoformat()), 0.0,
                            status="COMPLETED")
        raise RuntimeError("Checkpoint epoch exceeds configured 30-epoch budget")

    (root / "checkpoints").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    config_path = root / "training_config.json"
    if config_path.exists() and _read_json(config_path) != config:
        raise RuntimeError("Saved experiment config differs; refusing to continue")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    started_utc = datetime.now(timezone.utc).isoformat()
    monitor = ResourceMonitor(root / "logs", interval=5.0)
    monitor.start()
    run_started = time.perf_counter()
    errors: list[str] = []
    status = "RUNNING"
    try:
        from tqdm.auto import tqdm
        expected_batches = int(config["scheduler"]["steps_per_epoch"])
        for epoch_index in range(start_epoch, int(config["epochs"])):
            epoch = epoch_index + 1
            train_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            model.train()
            loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            seen = 0
            print(f"\nNAFNet-SA Epoch {epoch}/{config['epochs']}", flush=True)
            progress = tqdm(train_loader, total=expected_batches, desc=f"Training {epoch}/{config['epochs']}",
                            unit="batch", leave=True, mininterval=.5, dynamic_ncols=True)
            for batch_index, (blur, sharp) in enumerate(progress, start=1):
                blur = blur.to(device, non_blocking=True); sharp = sharp.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                pred = model(blur)
                loss = loss_fn(pred, sharp)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, batch {batch_index}")
                loss.backward()
                if batch_index % 50 == 0 or batch_index == expected_batches:
                    grads = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                    if grads and not bool(torch.stack(grads).all()):
                        raise FloatingPointError(f"Nonfinite gradient at epoch {epoch}, batch {batch_index}")
                used_lr = scheduler.get_last_lr()[0]
                optimizer.step(); scheduler.step(); global_step += 1
                batch_size = int(blur.shape[0]); seen += batch_size
                loss_sum.add_(loss.detach().double() * batch_size)
                lr_history.append({"global_step": global_step, "learning_rate_used": used_lr,
                                   "learning_rate_next": scheduler.get_last_lr()[0]})
                if batch_index % 10 == 0 or batch_index == expected_batches:
                    progress.set_postfix(loss=f"{float((loss_sum / seen).cpu()):.4f}", lr=f"{used_lr:.2e}")
                del pred, loss, blur, sharp
            training_duration = time.perf_counter() - train_started
            if seen != int(config["training_pairs"]) or batch_index != expected_batches:
                raise RuntimeError(f"Epoch consumed {seen} pairs in {batch_index} batches; expected 1725 / 432")

            validation_started = time.perf_counter()
            full = epoch in set(config["validation"]["full_validation_epochs"])
            val_loader = validation_loader if full else quick_loader
            val_count = int(config["validation_pairs"]) if full else len(quick_loader.dataset)
            val = validate_epoch_optimized(model, val_loader, loss_fn, device,
                                           description=f"{'Full' if full else 'Quick'} validation {epoch}",
                                           total_images=val_count)
            validation_duration = time.perf_counter() - validation_started
            if full and val["images"] != int(config["validation_pairs"]):
                raise RuntimeError(f"Full validation used {val['images']}/378 pairs")
            row = {
                "epoch": epoch, "global_step": global_step,
                "training_loss": float((loss_sum / seen).cpu()),
                "validation_kind": "full" if full else "quick",
                "validation_loss": val["validation_loss"], "validation_psnr": val["psnr"],
                "validation_ssim": val["ssim"], "validation_images": val["images"],
                "full_validation": val if full else None, "quick_validation": val if not full else None,
                "learning_rate": scheduler.get_last_lr()[0],
                "training_duration_seconds": training_duration,
                "validation_duration_seconds": validation_duration,
                "epoch_duration_seconds": training_duration + validation_duration,
                "training_pairs": seen, "training_batches": batch_index,
                "peak_allocated_gpu_bytes": int(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_gpu_bytes": int(torch.cuda.max_memory_reserved(device)),
                "gpu_at_epoch_end": gpu_snapshot(), "ram_at_epoch_end": ram_snapshot(),
            }
            history.append(row)
            improved = full and row["validation_psnr"] > best_psnr
            if improved:
                best_psnr = row["validation_psnr"]
                _save_checkpoint(root / "checkpoints" / "best_psnr.pth", model, optimizer, scheduler,
                                 epoch, global_step, best_psnr, config, history, lr_history, loader_generator)
            _save_checkpoint(root / "checkpoints" / "latest.pth", model, optimizer, scheduler,
                             epoch, global_step, best_psnr, config, history, lr_history, loader_generator)
            with (root / "logs" / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            (root / "logs" / "learning_rate_history.json").write_text(json.dumps(lr_history, indent=2) + "\n", encoding="utf-8")
            _write_status(root, config, "RUNNING", epoch, global_step)
            label = "FULL" if full else "QUICK (monitoring only)"
            print(
                f"EPOCH COMPLETE: {epoch}/{config['epochs']}\nTRAINING LOSS: {row['training_loss']:.6f}\n"
                f"VALIDATION ({label}): loss={row['validation_loss']:.6f}; PSNR={row['validation_psnr']:.4f} dB; "
                f"SSIM={row['validation_ssim']:.6f}; images={row['validation_images']}\n"
                f"EPOCH TIME: {row['epoch_duration_seconds']/60:.2f} min\nGPU: {row['gpu_at_epoch_end']}\n"
                f"RAM: {row['ram_at_epoch_end']}\nPEAK CUDA MEMORY: allocated={row['peak_allocated_gpu_bytes']/2**30:.2f} GiB; "
                f"reserved={row['peak_reserved_gpu_bytes']/2**30:.2f} GiB\n"
                f"CHECKPOINTS: latest saved; best_psnr {'updated' if improved else 'unchanged'}\n", flush=True,
            )
        status = "COMPLETED"
    except torch.cuda.OutOfMemoryError as exc:
        status = "OOM_STOPPED"
        errors.append(f"CUDA OOM: {exc}")
        print("CUDA OOM: stopped; latest checkpoint remains at last completed epoch.", flush=True)
    except BaseException as exc:
        status = "INTERRUPTED_OR_FAILED"
        errors.append(f"{type(exc).__name__}: {exc}")
        if isinstance(exc, KeyboardInterrupt):
            print("Interrupted; latest checkpoint remains at last completed epoch.", flush=True)
        else:
            print(f"Training stopped after error; latest checkpoint remains at the last completed epoch: {exc}", flush=True)
    finally:
        monitor.close()
    runtime = time.perf_counter() - run_started
    final_report = _report(config, history, root, started_utc, runtime, errors, status)
    (root / "training_report.json").write_text(json.dumps(final_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_markdown(root / "training_report.md", final_report)
    _write_plots(root, history)
    _write_status(root, config, status, history[-1]["epoch"] if history else start_epoch,
                  history[-1]["global_step"] if history else global_step, errors)
    return final_report


def main() -> int:
    config_path = ROOT / "configs/training/nafnet_sa_gopro_30ep.json"
    config = _read_json(config_path)
    root = ROOT / config["output_dir"]
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "training.lock"
    lock = lock_path.open("a+b")
    try:
        lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print("Another NAFNet-SA experiment process holds this run's lock; refusing duplicate run.", flush=True)
        return 2

    # Keep every preflight result. A retry after a failed preflight archives the prior report.
    prior_status_path = root / "training_status.json"
    prior_report_path = root / "preflight_report.json"
    if prior_report_path.exists() and prior_status_path.exists():
        prior_status = _read_json(prior_status_path)
        if prior_status.get("status") == "PREFLIGHT_FAILED" and not (root / "checkpoints" / "latest.pth").exists():
            attempt = 1
            while (root / f"preflight_attempt{attempt:02d}.json").exists():
                attempt += 1
            shutil.copy2(prior_report_path, root / f"preflight_attempt{attempt:02d}.json")

    checks: list[dict] = []
    preflight: dict = {"experiment_id": config["experiment_id"], "created_utc": datetime.now(timezone.utc).isoformat(),
                       "training_started": False, "official_test_used": False}
    def record(name: str, ok: bool, details) -> None:
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "details": details})
        print(f"{'PASS' if ok else 'FAIL'} — {name}: {details}", flush=True)

    latest_path = root / "checkpoints" / "latest.pth"
    resumable_checkpoint = False
    checkpoint_detail = "No checkpoint found; fresh initialization only if directory is empty"
    if latest_path.is_file():
        try:
            saved = torch.load(latest_path, map_location="cpu", weights_only=False)
            resumable_checkpoint = (int(saved.get("epoch", 0)) == 8 and int(saved.get("global_step", 0)) == 3456 and
                                    all(k in saved for k in ("model", "optimizer", "scheduler", "rng_state")) and
                                    saved.get("config", {}).get("experiment_id") == config["experiment_id"])
            checkpoint_detail = {"epoch": saved.get("epoch"), "global_step": saved.get("global_step"),
                                 "scheduler_total_steps": saved.get("scheduler", {}).get("total_steps"),
                                 "optimizer_state_entries": len(saved.get("optimizer", {}).get("state", {})),
                                 "rng_state_keys": sorted(saved.get("rng_state", {}).keys())}
        except Exception as exc:
            checkpoint_detail = {"checkpoint_read_error": repr(exc)}
    unexpected = [p.name for p in root.iterdir() if p.name not in
                  {"training.lock", "preflight_report.json", "training_status.json", "training_config.json", "checkpoints", "logs", "plots"}
                  and not p.name.startswith("preflight_attempt")]
    preflight_safe = resumable_checkpoint and not unexpected
    record("Safe resume from existing checkpoint", preflight_safe,
           checkpoint_detail if preflight_safe else {"details": checkpoint_detail, "unexpected_files": unexpected})

    try:
        sa_config = load_nafnet_sa_config(ROOT / config["model_config"])
        model_config = sa_config.backbone
        model = NAFNetSA(sa_config)
        param_count = sum(p.numel() for p in model.parameters())
        module_names = {type(m).__name__ for m in model.modules()}
        nafblock_count = sum(isinstance(m, NAFBlock) for m in model.modules())
        spatial_count = sum(isinstance(m, SpatialAttention) for m in model.modules())
        attention_cfg_ok = (sa_config.spatial_attention_enabled and sa_config.spatial_attention_kernel == 7 and
                            sa_config.attention_placement == "after_each_nafblock")
        arch_ok = (model_config.input_channels == 3 and model_config.output_channels == 3 and
                   model_config.width == 32 and model_config.encoder_blocks == (1, 1, 1, 28) and
                   model_config.middle_blocks == 1 and model_config.decoder_blocks == (1, 1, 1, 1) and
                   nafblock_count == 36 and spatial_count == 36 and attention_cfg_ok and
                   param_count == 17115471 and "ChannelAttention" not in module_names and "SELayer" not in module_names)
        record("NAFNet-SA architecture, attention placement, and parameter count", arch_ok,
               {"model": type(model).__name__, "input_channels": model_config.input_channels,
                "output_channels": model_config.output_channels, "width": model_config.width,
                "encoder_blocks": model_config.encoder_blocks, "middle_blocks": model_config.middle_blocks,
                "decoder_blocks": model_config.decoder_blocks, "nafblocks": nafblock_count,
                "spatial_attention_modules": spatial_count, "kernel": sa_config.spatial_attention_kernel,
                "placement": sa_config.attention_placement, "parameters": param_count,
                "external_channel_attention_modules": sorted(module_names.intersection({"ChannelAttention", "SELayer"}))})
    except Exception as exc:
        model = None; param_count = None; record("NAFNet-SA architecture, attention placement, and parameter count", False, repr(exc))

    cfg_ok = (config["model_name"] == "NAFNet-SA" and config["epochs"] == 30 and config["batch_size"] == 4 and config["patch_size"] == 256 and
              config["precision"] == "FP32" and config["seed"] == 42 and
              config["optimizer"]["type"] == "AdamW" and config["optimizer"]["learning_rate"] == .001 and
              config["optimizer"]["weight_decay"] == .001 and tuple(config["optimizer"]["betas"]) == (.9, .9) and
              config["scheduler"]["steps_per_epoch"] == 432 and config["scheduler"]["total_steps"] == 12960 and
              config["initialize_from"] == "scratch" and config["loss"]["type"] == "psnr" and
              config["loss"]["weight"] == 1.0 and config["loss"]["reduction"] == "mean" and
              config["official_test_access"] is False)
    record("Training configuration", cfg_ok, {k: config[k] for k in ("epochs", "batch_size", "patch_size", "precision", "seed", "initialize_from")} |
           {"optimizer": config["optimizer"], "loss": config["loss"], "scheduler": config["scheduler"]})

    manifest_path = ROOT / config["split_manifest"]
    split_ok = False; manifest = None
    try:
        manifest = _read_json(manifest_path)
        split_ok = (manifest["seed"] == 42 and manifest["pair_totals"] == {"train": 1725, "validation": 378, "test": 1111} and
                    set(manifest["training_sequences"]).isdisjoint(manifest["validation_sequences"]) and
                    set(manifest["official_test_sequences"]).isdisjoint(manifest["training_sequences"]) and
                    set(manifest["official_test_sequences"]).isdisjoint(manifest["validation_sequences"]) and
                    not config["official_test_access"] and (ROOT / config["dataset_root"] / "train").is_dir())
    except Exception as exc:
        preflight["split_error"] = repr(exc)
    record("Dataset paths and sequence manifests", split_ok,
           "1,725 train / 378 validation / 1,111 official test; sequence sets disjoint; only physical train directory will be opened")

    free_disk = shutil.disk_usage(ROOT).free
    record("Available disk space", free_disk >= 5 * 2**30, {"free_bytes": free_disk, "free_gib": free_disk / 2**30, "required_gib": 5})
    record("CUDA and target GPU", torch.cuda.is_available() and torch.backends.cuda.is_built() and
           "RTX 4050" in torch.cuda.get_device_name(0),
           {"cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "total_vram_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None})
    preflight["gpu_before"] = gpu_snapshot(); preflight["ram_before"] = ram_snapshot()
    try:
        free_vram, total_vram = torch.cuda.mem_get_info(0)
        gpu_mem_ok = int(free_vram) >= 1 * 2**30
        record("Baseline available GPU memory", gpu_mem_ok,
               {"free_bytes": int(free_vram), "total_bytes": int(total_vram), "minimum_free_bytes": 1 * 2**30})
    except Exception as exc:
        record("Baseline available GPU memory", False, repr(exc))
    ram_start = preflight["ram_before"]
    ram_ok = bool(ram_start and int(ram_start.get("available_bytes", 0)) >= 1 * 2**30)
    record("Available system RAM", ram_ok,
           ram_start if ram_start else "Windows memory status API unavailable")

    train_loader = val_loader = quick_loader = loader_generator = None
    loader_ok = False
    if split_ok and manifest:
        try:
            train_loader, val_loader, quick_loader, loader_generator = _dataset_loaders(config, manifest)
            loader_ok = (len(train_loader.dataset) == 1725 and len(train_loader) == 432 and
                         len(val_loader.dataset) == 378 and len(val_loader) == 378 and
                         len(quick_loader.dataset) == 16)
            record("Real GoPro DataLoaders", loader_ok, {"train_pairs": len(train_loader.dataset),
                   "train_batches": len(train_loader), "validation_pairs": len(val_loader.dataset),
                   "quick_validation_pairs": len(quick_loader.dataset), "workers": 0,
                   "pin_memory": True, "official_test_loader_created": False})
        except Exception as exc:
            record("Real GoPro DataLoaders", False, repr(exc))
    else:
        record("Real GoPro DataLoaders", False, "Split manifest/dataset check failed")

    optimizer_ok = False
    if model is not None:
        try:
            opt = create_optimizer(model, _config_adapter(config))
            sch = create_scheduler(opt, _config_adapter(config))
            g = opt.param_groups[0]
            optimizer_ok = (type(opt) is torch.optim.AdamW and g["lr"] == .001 and g["weight_decay"] == .001 and
                            tuple(g["betas"]) == (.9, .9) and sch.total_steps == 12960 and sch.get_last_lr()[0] == .001)
            record("AdamW and cosine scheduler", optimizer_ok, {"lr": g["lr"], "weight_decay": g["weight_decay"],
                   "betas": g["betas"], "total_steps": sch.total_steps, "initial_lr": sch.get_last_lr()[0]})
            del opt, sch
        except Exception as exc:
            record("AdamW and cosine scheduler", False, repr(exc))
    else:
        record("AdamW and cosine scheduler", False, "Architecture did not load")

    step_ok = False; memory_details = {}
    if loader_ok and model is not None and torch.cuda.is_available():
        optimizer = None; loss_fn = None; blur = sharp = pred = loss = None
        try:
            seed_everything(42, True)
            trial = model.to("cuda").train()
            optimizer = create_optimizer(trial, _config_adapter(config))
            loss_fn = build_loss(config["loss"]).to("cuda")
            blur, sharp = next(iter(train_loader))
            batch_shape_ok = tuple(blur.shape) == (4, 3, 256, 256) and tuple(sharp.shape) == tuple(blur.shape)
            blur = blur.cuda(non_blocking=True); sharp = sharp.cuda(non_blocking=True)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            optimizer.zero_grad(set_to_none=True)
            pred = trial(blur); loss = loss_fn(pred, sharp); loss.backward()
            grads_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in trial.parameters())
            optimizer.step()
            torch.cuda.synchronize()
            free_after, total_mem = torch.cuda.mem_get_info()
            alloc_peak = int(torch.cuda.max_memory_allocated()); reserved_peak = int(torch.cuda.max_memory_reserved())
            optimizer_state_entries = len(optimizer.state)
            step_ok = (batch_shape_ok and tuple(pred.shape) == (4, 3, 256, 256) and bool(torch.isfinite(loss)) and grads_finite and
                       optimizer_state_entries > 0 and free_after >= 512 * 2**20)
            memory_details = {"batch_shape": list(blur.shape), "prediction_shape": list(pred.shape),
                              "finite_loss": bool(torch.isfinite(loss)), "finite_gradients": grads_finite,
                              "temporary_optimizer_step_performed": True, "optimizer_state_entries": optimizer_state_entries,
                              "peak_allocated_bytes": alloc_peak, "peak_reserved_bytes": reserved_peak,
                              "free_after_step_bytes": int(free_after), "total_vram_bytes": int(total_mem),
                              "minimum_free_headroom_bytes": 512 * 2**20,
                              "sample_pairs": [f"{p.sequence}/{p.stem}" for p in train_loader.dataset.pairs[:4]]}
            del pred, loss, blur, sharp, loss_fn, optimizer, trial
            torch.cuda.empty_cache()
            model = None
            record("Real-data FP32 forward/backward AdamW-step memory preflight", step_ok, memory_details)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache(); memory_details = {"error": "CUDA OOM", "message": str(exc)}
            record("Real-data FP32 forward/backward AdamW-step memory preflight", False, memory_details)
        except Exception as exc:
            torch.cuda.empty_cache(); memory_details = {"error": type(exc).__name__, "message": str(exc)}
            record("Real-data FP32 forward/backward AdamW-step memory preflight", False, memory_details)
    else:
        record("Real-data FP32 forward/backward AdamW-step memory preflight", False, "CUDA, loaders, or model unavailable")
    preflight["memory_preflight"] = memory_details
    preflight["gpu_after_preflight"] = gpu_snapshot(); preflight["ram_after_preflight"] = ram_snapshot()
    preflight["checks"] = checks
    preflight["status"] = "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL"
    # New experiment folder is kept clear except for this audit until training begins.
    (root / "preflight_report.json").write_text(json.dumps(preflight, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    print(f"\nPREFLIGHT {preflight['status']}: {sum(c['status']=='PASS' for c in checks)}/{len(checks)} checks", flush=True)
    if preflight["status"] != "PASS":
        resume_epoch = resume_step = 0
        latest_path = root / "checkpoints" / "latest.pth"
        if latest_path.is_file():
            try:
                saved = torch.load(latest_path, map_location="cpu", weights_only=False)
                resume_epoch, resume_step = int(saved.get("epoch", 0)), int(saved.get("global_step", 0))
            except Exception:
                pass
        _write_status(root, config, "PREFLIGHT_FAILED", resume_epoch, resume_step,
                      ["One or more preflight checks failed; training did not start."])
        return 1

    # Re-seed the data-order generator after preflight's throwaway loader access.
    loader_generator.manual_seed(int(config["seed"]))
    # Training is explicitly authorized in the Task 3 request once all checks pass.
    result = train(config, train_loader, val_loader, quick_loader, loader_generator, root)
    print(f"TASK 4 — NAFNET-SA TRAINING {result['status']}: {result['epochs_completed']}/{result['epochs_target']}", flush=True)
    return 0 if result["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        traceback.print_exc()
        raise
    raise SystemExit(code)
