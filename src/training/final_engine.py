"""Deadline-aware NAFNet-SCA final training with quick and milestone validation."""
from __future__ import annotations

import json
import math
import subprocess
import time
import threading
import ctypes
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from src.models.nafnet_sca import NAFNetSCA, load_nafnet_sca_config
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.config import seed_everything
from src.training.engine import create_optimizer, create_scheduler
from src.training.losses import build_loss
from src.training.metrics import validate_epoch as validate_reference
from src.training.metrics_optimized import validate_epoch_optimized


def gpu_snapshot() -> dict:
    try:
        query = "utilization.gpu,memory.total,memory.used,temperature.gpu,power.draw"
        fields = subprocess.check_output(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                                         text=True, timeout=3, stderr=subprocess.DEVNULL).strip().split(",")
        return {"utilization_percent": int(fields[0]), "memory_total_mib": float(fields[1]),
                "memory_used_mib": float(fields[2]), "temperature_c": int(fields[3]),
                "power_w": None if fields[4].strip().lower() == "n/a" else float(fields[4])}
    except Exception as exc:
        return {"error": str(exc)}


def ram_snapshot() -> dict | None:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    try:
        value = MemoryStatus(); value.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
            return {"total_bytes": value.ullTotalPhys, "available_bytes": value.ullAvailPhys,
                    "load_percent": value.dwMemoryLoad}
    except Exception:
        pass
    return None


class ResourceMonitor:
    def __init__(self, directory: Path, interval: float = 5.0):
        self.path = directory / "resource_monitor.jsonl"
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None

    def _run(self):
        while not self.stop_event.wait(self.interval):
            record = {"utc": datetime.now(timezone.utc).isoformat(), "gpu": gpu_snapshot(), "ram": ram_snapshot()}
            try:
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
            except OSError:
                pass

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=6)


def make_quick_validation_subset(dataset, validation_sequences: list[str], samples_per_sequence: int = 4,
                                 seed: int = 42) -> list[int]:
    import random
    by_sequence: dict[str, list[int]] = {sequence: [] for sequence in validation_sequences}
    for index, pair in enumerate(dataset.pairs):
        by_sequence[pair.sequence].append(index)
    rng = random.Random(seed)
    chosen = []
    for sequence in validation_sequences:
        indices = by_sequence.get(sequence, [])
        if not indices:
            raise RuntimeError(f"Validation sequence has no pairs: {sequence}")
        chosen.extend(sorted(rng.sample(indices, min(samples_per_sequence, len(indices)))))
    return sorted(chosen)


def train_final_sca(config: dict, train_loader: DataLoader, validation_loader: DataLoader,
                    quick_loader: DataLoader, model_config_path: Path, baseline_checkpoint: Path,
                    experiment_root: Path, *, num_epochs: int = 30, full_validation_interval: int = 5,
                    resume: bool = True, use_optimized_metrics: bool = False,
                    metric_parity_path: Path | None = None, device: torch.device | None = None,
                    stop_after_epoch: int | None = None) -> dict:
    """Train only NAFNet-SCA; full metrics remain distinct from quick subset metrics."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Final training is configured for CUDA; refusing silent CPU fallback")
    if use_optimized_metrics:
        if not metric_parity_path or not metric_parity_path.is_file():
            raise RuntimeError("GPU metric parity proof is required before optimized validation can be enabled")
        proof = json.loads(metric_parity_path.read_text(encoding="utf-8"))
        if proof.get("gpu_status") != "PASS" or proof.get("tolerance") != 1e-4:
            raise RuntimeError("GPU metric parity proof failed or uses an unexpected tolerance")
    expected_train_pairs = int(config["training_pairs"])
    expected_val_pairs = int(config["validation_pairs"])
    if len(train_loader.dataset) != expected_train_pairs or len(validation_loader.dataset) != expected_val_pairs:
        raise RuntimeError("Loader sizes differ from the approved train/validation split")
    if len(train_loader) != math.ceil(expected_train_pairs / int(config["batch_size"])):
        raise RuntimeError("Training batch count mismatch")
    seed_everything(int(config["seed"]), bool(config.get("deterministic", True)))
    model = NAFNetSCA(load_nafnet_sca_config(model_config_path))
    latest_path = experiment_root / "checkpoints" / "latest.pth"
    best_path = experiment_root / "checkpoints" / "best_psnr.pth"
    state = None
    if resume and latest_path.is_file():
        state_raw = torch.load(latest_path, map_location="cpu", weights_only=False)
        saved_cfg = state_raw.get("config", {})
        if saved_cfg.get("experiment_id") != config["experiment_id"] or saved_cfg.get("model_name") != "NAFNet-SCA":
            raise RuntimeError("Refusing to resume a checkpoint from a different experiment/model")
        model.to(device)
        optimizer = create_optimizer(model, _as_training_config(config, model_config_path, experiment_root))
        scheduler = create_scheduler(optimizer, _as_training_config(config, model_config_path, experiment_root))
        loss_fn = build_loss(config["loss"]).to(device)
        state = load_checkpoint(latest_path, model, optimizer, scheduler, device=device,
                                loader_generator=getattr(train_loader, "generator", None),
                                expected_total_steps=num_epochs * len(train_loader))
        init_info = {"mode": "resume", "checkpoint": str(latest_path), "epoch": state["epoch"]}
    else:
        base = torch.load(baseline_checkpoint, map_location="cpu", weights_only=False)
        base_cfg = base.get("config", {})
        if base_cfg.get("model_name") != "NAFNet" or int(base.get("epoch", 0)) < 1:
            raise RuntimeError("Baseline warm-start checkpoint is not a trained Original NAFNet checkpoint")
        result = model.load_backbone_state_dict(base.get("model", {}), strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(f"NAFNet backbone compatibility check failed: {result}")
        init_info = {"mode": "trained_baseline_backbone_plus_fresh_attention", "checkpoint": str(baseline_checkpoint),
                     "source_architecture": "NAFNet", "source_epoch": int(base["epoch"]),
                     "source_global_step": int(base["global_step"]), "attention_parameters_initialized": True,
                     "baseline_validation_psnr_db": base.get("best_validation_psnr"),
                     "optimizer_scheduler_state_reused": False, "backbone_keys_loaded_strictly": len(model.backbone.state_dict())}
        del base
        model.to(device)
        training_cfg = _as_training_config(config, model_config_path, experiment_root)
        optimizer = create_optimizer(model, training_cfg)
        scheduler = create_scheduler(optimizer, training_cfg)
        loss_fn = build_loss(config["loss"]).to(device)
    start_epoch = int(state["epoch"]) if state else 0
    global_step = int(state["global_step"]) if state else 0
    best_full_psnr = float(state["best_validation_psnr"]) if state else float("-inf")
    lr_history = list(state["lr_history"]) if state else []
    history_path = experiment_root / "logs" / "metrics.jsonl"
    config["initialization"] = init_info
    report_path = experiment_root / "training_report.json"
    report = {"experiment_id": config["experiment_id"], "status": "RUNNING", "model": "NAFNet-SCA",
              "device": torch.cuda.get_device_name(device), "started_utc": datetime.now(timezone.utc).isoformat(),
              "epochs_target": num_epochs, "epochs_completed": start_epoch,
              "batch_size": config["batch_size"], "patch_size": config["patch_size"],
              "precision": "FP32", "training_pairs": expected_train_pairs, "validation_pairs": expected_val_pairs,
              "official_test_used": False, "full_validation_every_epochs": full_validation_interval,
              "quick_validation_images": len(quick_loader.dataset), "initialization": init_info,
              "checkpoint_latest": str(latest_path), "checkpoint_best_full_psnr": str(best_path),
              "training_history": [], "errors": []}
    if history_path.exists():
        report["training_history"] = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    monitor = ResourceMonitor(experiment_root / "logs")
    monitor.start()
    run_started = time.perf_counter()
    paused = False
    try:
        for epoch_index in range(start_epoch, num_epochs):
            epoch_number = epoch_index + 1
            epoch_started = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model.train()
            seen = 0
            batches = 0
            loss_sum = None
            bar = tqdm(train_loader, desc=f"NAFNet-SCA Epoch {epoch_number}/{num_epochs} | Training",
                       total=len(train_loader), unit="batch", mininterval=1.0, leave=True, dynamic_ncols=True)
            for blur, sharp in bar:
                blur = blur.to(device, non_blocking=True)
                sharp = sharp.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                pred = model(blur)
                loss = loss_fn(pred, sharp)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Nonfinite loss at epoch {epoch_number}, step {global_step}")
                loss.backward()
                batches += 1
                if batches % 50 == 0 or batches == len(train_loader):
                    terms = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                    if terms and not bool(torch.stack(terms).all()):
                        raise FloatingPointError(f"Nonfinite gradients at epoch {epoch_number}, step {global_step}")
                lr_used = scheduler.get_last_lr()[0]
                optimizer.step()
                scheduler.step()
                global_step += 1
                batch_size = int(blur.shape[0])
                seen += batch_size
                batch_loss = loss.detach().float() * batch_size
                loss_sum = batch_loss if loss_sum is None else loss_sum + batch_loss
                lr_history.append({"global_step": global_step, "learning_rate_used": lr_used,
                                   "learning_rate_next": scheduler.get_last_lr()[0]})
                if batches % 20 == 0 or batches == len(train_loader):
                    bar.set_postfix(avg_loss=f"{float((loss_sum / max(seen, 1)).detach().cpu()):.4f}",
                                    lr=f"{lr_used:.2e}")
            if seen != expected_train_pairs or batches != len(train_loader):
                raise RuntimeError(f"Epoch {epoch_number} consumed {seen}/{expected_train_pairs} images, {batches}/{len(train_loader)} batches")

            quick = (validate_epoch_optimized(model, quick_loader, loss_fn, device,
                       description=f"QUICK VALIDATION: {epoch_number}/{num_epochs}",
                       total_images=len(quick_loader.dataset)) if use_optimized_metrics else
                     validate_reference(model, quick_loader, loss_fn, device))
            is_full_epoch = epoch_number % full_validation_interval == 0 or epoch_number == num_epochs
            full = None
            if is_full_epoch:
                full = (validate_epoch_optimized(model, validation_loader, loss_fn, device,
                         description=f"Validation: {epoch_number} ({expected_val_pairs} images)",
                         total_images=expected_val_pairs) if use_optimized_metrics else
                        validate_reference(model, validation_loader, loss_fn, device))
            row = {"epoch": epoch_number, "global_step": global_step,
                   "training_loss": float((loss_sum / max(seen, 1)).detach().cpu()),
                   "quick_validation": quick, "full_validation": full,
                   "learning_rate": float(scheduler.get_last_lr()[0]),
                   "epoch_duration_seconds": time.perf_counter() - epoch_started,
                   "training_pairs": seen, "training_batches": batches,
                   "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device),
                   "peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved(device),
                   "gpu_at_epoch_end": gpu_snapshot(), "ram_at_epoch_end": ram_snapshot()}
            report["training_history"].append(row)
            latest_config = dict(config)
            latest_config["completed_epochs"] = epoch_number
            latest_config["latest_epoch_metrics"] = row
            if full is not None and full["psnr"] > best_full_psnr:
                best_full_psnr = float(full["psnr"])
                save_checkpoint(best_path, model, optimizer, scheduler, epoch_number, global_step,
                                best_full_psnr, latest_config, lr_history, getattr(train_loader, "generator", None))
                best_status = "updated from full validation"
            else:
                best_status = "unchanged (quick metrics never select the full-validation best)"
            save_checkpoint(latest_path, model, optimizer, scheduler, epoch_number, global_step,
                            best_full_psnr, latest_config, lr_history, getattr(train_loader, "generator", None))
            with history_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            (experiment_root / "logs" / "learning_rate_history.json").write_text(
                json.dumps(lr_history, indent=2), encoding="utf-8")
            report["epochs_completed"] = epoch_number
            report["best_full_validation_psnr"] = None if not math.isfinite(best_full_psnr) else best_full_psnr
            report["status"] = "RUNNING"
            report["updated_utc"] = datetime.now(timezone.utc).isoformat()
            report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            print(f"\nNAFNet-SCA TRAINING — EPOCH {epoch_number}/{num_epochs}\n"
                  f"Training: {batches}/{len(train_loader)} batches ({seen}/{expected_train_pairs} pairs)\n"
                  f"QUICK VALIDATION ({quick['images']} images): loss={quick['validation_loss']:.6f}, "
                  f"PSNR={quick['psnr']:.4f} dB, SSIM={quick['ssim']:.6f}\n", flush=True)
            if full is not None:
                print(f"FULL VALIDATION ({full['images']}/{expected_val_pairs}): loss={full['validation_loss']:.6f}, "
                      f"PSNR={full['psnr']:.4f} dB, SSIM={full['ssim']:.6f}\n", flush=True)
            print(f"Epoch Duration: {row['epoch_duration_seconds']/60:.2f} min\n"
                  f"GPU: {row['gpu_at_epoch_end']}\n"
                  f"Peak VRAM: allocated={row['peak_allocated_gpu_bytes']/2**30:.2f} GiB; "
                  f"reserved={row['peak_reserved_gpu_bytes']/2**30:.2f} GiB\n"
                  f"Checkpoint Saved: latest.pth; best_psnr.pth {best_status}\n", flush=True)
            if stop_after_epoch is not None and epoch_number >= stop_after_epoch and epoch_number < num_epochs:
                paused = True
                report["pause_reason"] = f"Requested checkpoint-safe pause after epoch {epoch_number}"
                break
        report["status"] = ("PAUSED_AT_CHECKPOINT_BOUNDARY" if paused else
                             "COMPLETED" if report["epochs_completed"] == num_epochs else "INCOMPLETE")
    except BaseException as exc:
        report["status"] = "OOM_STOPPED" if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower() else "INTERRUPTED_OR_FAILED"
        report["errors"].append({"utc": datetime.now(timezone.utc).isoformat(), "error": repr(exc)})
        raise
    finally:
        monitor.close()
        report["total_runtime_seconds"] = time.perf_counter() - run_started
        report["updated_utc"] = datetime.now(timezone.utc).isoformat()
        report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        (experiment_root / "training_report.md").write_text(_report_markdown(report), encoding="utf-8")
    return report


def _as_training_config(values: dict, model_config_path: Path, output_dir: Path):
    from src.training.config import TrainingConfig
    specific = Path(model_config_path)
    return TrainingConfig("NAFNet-SCA", specific.resolve(), Path(output_dir),
                          Path(values["common_config_path"]).resolve(), values)


def _report_markdown(report: dict) -> str:
    lines = ["# Final NAFNet-SCA Training Report", "", f"Status: **{report['status']}**",
             f"Epochs completed: **{report['epochs_completed']}/{report['epochs_target']}**",
             f"Official test used: **No**", "", "| Epoch | Train Loss | Quick PSNR | Quick SSIM | Full PSNR | Full SSIM | Duration min |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["training_history"]:
        quick, full = row["quick_validation"], row.get("full_validation")
        lines.append(f"| {row['epoch']} | {row['training_loss']:.6f} | {quick['psnr']:.4f} | {quick['ssim']:.6f} | "
                     f"{full['psnr']:.4f} | {full['ssim']:.6f} | {row['epoch_duration_seconds']/60:.2f} |" if full else
                     f"| {row['epoch']} | {row['training_loss']:.6f} | {quick['psnr']:.4f} | {quick['ssim']:.6f} | — | — | {row['epoch_duration_seconds']/60:.2f} |")
    lines += ["", f"Best full-validation PSNR: {report.get('best_full_validation_psnr', 'not yet measured')}",
              "Quick-subset results are explicitly labeled and do not select the full-validation best checkpoint.", ""]
    return "\n".join(lines)
