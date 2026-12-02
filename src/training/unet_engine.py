"""Independent resumable U-Net training loop using the shared project utilities."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.training.checkpoint import capture_rng_state, restore_rng_state
from src.training.config import seed_everything
from src.training.engine import create_optimizer, create_scheduler
from src.training.final_engine import gpu_snapshot, ram_snapshot
from src.training.losses import build_loss
from src.training.metrics_optimized import validate_epoch_optimized
from src.models.unet import UNet, load_unet_config


def _save_unet_checkpoint(path: Path, model, optimizer, scheduler, epoch: int,
                          global_step: int, best_psnr: float, config: dict,
                          history: list[dict], lr_history: list[dict],
                          loader_generator: torch.Generator) -> None:
    """Atomic checkpoint with full epoch history included for recovery."""
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_validation_psnr": float(best_psnr),
        "config": config,
        "training_history": history,
        "lr_history": lr_history,
        "rng_state": capture_rng_state(loader_generator),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load_unet_checkpoint(path: Path, model, optimizer, scheduler, device,
                          loader_generator, expected_total_steps: int,
                          config: dict) -> dict:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("config", {}).get("experiment_id") != config["experiment_id"]:
        raise RuntimeError("Checkpoint experiment ID differs; refusing cross-run resume")
    if payload.get("config", {}).get("model_name") != "U-Net":
        raise RuntimeError("Checkpoint is not a U-Net checkpoint")
    if int(payload.get("scheduler", {}).get("total_steps", -1)) != expected_total_steps:
        raise RuntimeError("Checkpoint scheduler budget differs from the 30-epoch experiment")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    if scheduler.total_steps != expected_total_steps:
        raise RuntimeError("Restored scheduler total_steps mismatch")
    restore_rng_state(payload["rng_state"], loader_generator)
    return payload


def train_unet(config: dict, train_loader: DataLoader, validation_loader: DataLoader,
               quick_loader: DataLoader, experiment_root: Path,
               *, device: torch.device | None = None) -> dict:
    device = device or torch.device("cuda")
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This U-Net experiment requires CUDA; refusing CPU fallback")
    if len(train_loader.dataset) != int(config["training_pairs"]):
        raise RuntimeError("Training dataset size changed after preflight")
    if len(validation_loader.dataset) != int(config["validation_pairs"]):
        raise RuntimeError("Validation dataset size changed after preflight")
    expected_batches = math.ceil(int(config["training_pairs"]) / int(config["batch_size"]))
    if len(train_loader) != expected_batches or expected_batches != 432:
        raise RuntimeError("Unexpected training batch count; expected 432")
    parity_path = Path(config["validation"]["metric_parity_report"])
    if not parity_path.is_absolute():
        parity_path = Path(__file__).resolve().parents[2] / parity_path
    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    if parity.get("gpu_status") != "PASS" or parity.get("tolerance") != 1e-4:
        raise RuntimeError("Verified GPU metric parity report is missing or failed")

    seed_everything(int(config["seed"]), bool(config["deterministic"]))
    model = UNet(load_unet_config(Path(__file__).resolve().parents[2] / config["model_config"])).to(device)
    # Re-seed after architecture construction so augmentation randomness is
    # independent of parameter-construction RNG consumption.
    seed_everything(int(config["seed"]), bool(config["deterministic"]))
    optimizer = create_optimizer(_TrainingModelAdapter(model), _optimizer_config(config))
    scheduler = create_scheduler(optimizer, _scheduler_config(config, expected_batches))
    loss_fn = build_loss(config["loss"]).to(device)

    experiment_root = Path(experiment_root)
    checkpoints = experiment_root / "checkpoints"
    logs = experiment_root / "logs"
    plots = experiment_root / "plots"
    latest_path = checkpoints / "latest.pth"
    best_path = checkpoints / "best_psnr.pth"
    experiment_preexisted = experiment_root.exists()
    if experiment_preexisted and not latest_path.exists() and any(experiment_root.iterdir()):
        raise RuntimeError("Experiment directory contains files but no valid latest checkpoint; refusing overwrite")
    if not experiment_preexisted:
        experiment_root.mkdir(parents=True, exist_ok=False)
    for directory in (checkpoints, logs, plots):
        directory.mkdir(parents=True, exist_ok=True)
    snapshot = experiment_root / "training_config.json"
    if not snapshot.exists():
        snapshot.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    history: list[dict] = []
    lr_history: list[dict] = []
    start_epoch = 0
    global_step = 0
    best_psnr = float("-inf")
    if latest_path.is_file():
        state = _load_unet_checkpoint(latest_path, model, optimizer, scheduler, device,
                                      train_loader.generator, int(config["scheduler"]["total_steps"]), config)
        history = list(state.get("training_history", []))
        lr_history = list(state.get("lr_history", []))
        start_epoch = int(state["epoch"])
        global_step = int(state["global_step"])
        best_psnr = float(state["best_validation_psnr"])
        if start_epoch >= int(config["epochs"]):
            if start_epoch == int(config["epochs"]):
                return _finish_report(config, experiment_root, history, best_path, latest_path)
            raise RuntimeError("Checkpoint epoch is beyond configured training budget")
        print(f"Resuming U-Net from completed epoch {start_epoch}; global step {global_step}.", flush=True)
        # Repair a log that could have been interrupted after the atomic save.
        (logs / "metrics.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in history), encoding="utf-8")
    else:
        if best_path.exists():
            raise RuntimeError("best_psnr.pth exists without latest.pth; refusing ambiguous resume")

    print("UNET TRAINING", flush=True)
    monitor = _ResourceMonitor(logs / "resource_monitor.jsonl")
    monitor.start()
    run_started = time.perf_counter()
    try:
        for epoch_index in range(start_epoch, int(config["epochs"])):
            epoch = epoch_index + 1
            epoch_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            model.train()
            loss_sum = torch.zeros((), device=device, dtype=torch.float64)
            seen = 0
            print(f"\nEpoch {epoch}/{config['epochs']}", flush=True)
            progress = tqdm(train_loader, desc="Training", total=expected_batches,
                            unit="batch", leave=True, mininterval=0.5, dynamic_ncols=True)
            for batch_index, (blur, sharp) in enumerate(progress, start=1):
                blur = blur.to(device, non_blocking=True)
                sharp = sharp.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(blur)
                loss = loss_fn(prediction, sharp)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, batch {batch_index}")
                loss.backward()
                if batch_index % 50 == 0 or batch_index == expected_batches:
                    grad_finite = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                    if grad_finite and not bool(torch.stack(grad_finite).all()):
                        raise FloatingPointError(f"Nonfinite gradient at epoch {epoch}, batch {batch_index}")
                lr_used = scheduler.get_last_lr()[0]
                optimizer.step()
                scheduler.step()
                global_step += 1
                batch_size = int(blur.shape[0])
                seen += batch_size
                loss_sum.add_(loss.detach().double() * batch_size)
                lr_history.append({"global_step": global_step, "learning_rate_used": lr_used,
                                   "learning_rate_next": scheduler.get_last_lr()[0]})
                if batch_index % 10 == 0 or batch_index == expected_batches:
                    print(f"Training: {batch_index}/{expected_batches}", flush=True)
                    progress.set_postfix(loss=f"{float((loss_sum / max(1, seen)).cpu()):.4f}", lr=f"{lr_used:.2e}")
                del prediction, loss, blur, sharp
            if seen != int(config["training_pairs"]):
                raise RuntimeError(f"Epoch consumed {seen}/{config['training_pairs']} training pairs")

            full_epochs = set(config["validation"]["full_validation_epochs"])
            if epoch in full_epochs:
                validation = validate_epoch_optimized(
                    model, validation_loader, loss_fn, device,
                    description=f"Full validation {epoch}: 0/{config['validation_pairs']}",
                    total_images=int(config["validation_pairs"]),
                )
                validation_kind = "full"
            else:
                validation = validate_epoch_optimized(
                    model, quick_loader, loss_fn, device,
                    description=f"Quick validation {epoch}: 0/{len(quick_loader.dataset)}",
                    total_images=int(config["validation"]["quick_images"]),
                )
                validation_kind = "quick"

            row = {
                "epoch": epoch,
                "global_step": global_step,
                "training_loss": float((loss_sum / max(1, seen)).cpu()),
                "validation_kind": validation_kind,
                "validation_loss": validation["validation_loss"],
                "validation_psnr": validation["psnr"],
                "validation_ssim": validation["ssim"],
                "validation_images": validation["images"],
                "full_validation": validation if validation_kind == "full" else None,
                "quick_validation": validation if validation_kind == "quick" else None,
                "learning_rate": scheduler.get_last_lr()[0],
                "epoch_duration_seconds": time.perf_counter() - epoch_started,
                "training_pairs": seen,
                "training_batches": expected_batches,
                "peak_allocated_gpu_bytes": int(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_gpu_bytes": int(torch.cuda.max_memory_reserved(device)),
                "gpu_at_epoch_end": gpu_snapshot(),
                "ram_at_epoch_end": ram_snapshot(),
            }
            history.append(row)
            is_full = validation_kind == "full"
            improved = is_full and row["validation_psnr"] > best_psnr
            if improved:
                best_psnr = row["validation_psnr"]
                _save_unet_checkpoint(best_path, model, optimizer, scheduler, epoch,
                                      global_step, best_psnr, config, history,
                                      lr_history, train_loader.generator)
            _save_unet_checkpoint(latest_path, model, optimizer, scheduler, epoch,
                                  global_step, best_psnr, config, history,
                                  lr_history, train_loader.generator)
            with (logs / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            (logs / "learning_rate_history.json").write_text(json.dumps(lr_history, indent=2) + "\n", encoding="utf-8")
            val_label = "FULL" if is_full else "QUICK (monitoring only)"
            print(
                f"EPOCH COMPLETE: {epoch}/{config['epochs']}\n"
                f"TRAINING LOSS: {row['training_loss']:.6f}\n"
                f"VALIDATION ({val_label}): loss={row['validation_loss']:.6f}; "
                f"PSNR={row['validation_psnr']:.4f} dB; SSIM={row['validation_ssim']:.6f}; "
                f"images={row['validation_images']}\n"
                f"LEARNING RATE: {row['learning_rate']:.8g}\n"
                f"EPOCH TIME: {row['epoch_duration_seconds'] / 60:.2f} min\n"
                f"GPU: {row['gpu_at_epoch_end']}\nRAM: {row['ram_at_epoch_end']}\n"
                f"PEAK CUDA MEMORY: allocated={row['peak_allocated_gpu_bytes'] / 2**30:.2f} GiB; "
                f"reserved={row['peak_reserved_gpu_bytes'] / 2**30:.2f} GiB\n"
                f"CHECKPOINTS: latest saved; best_psnr {'updated' if improved else 'unchanged'}\n",
                flush=True,
            )
            write_status(experiment_root, "RUNNING", epoch, global_step, history)
    except BaseException as exc:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        completed = int(history[-1]["epoch"]) if history else start_epoch
        write_status(experiment_root, "INTERRUPTED_OR_FAILED", completed, global_step, history,
                     error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        monitor.close()

    report = _finish_report(config, experiment_root, history, best_path, latest_path)
    report["total_training_runtime_seconds_this_process"] = time.perf_counter() - run_started
    (experiment_root / "training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_markdown_report(experiment_root / "training_report.md", report)
    write_status(experiment_root, "COMPLETED", int(config["epochs"]), global_step, history)
    _write_plots(experiment_root / "plots", history)
    return report


class _TrainingModelAdapter:
    """Small adapter so shared AdamW construction accepts its normal config API."""
    def __init__(self, model):
        self._model = model
    def parameters(self):
        return self._model.parameters()


class _TrainingConfigAdapter:
    def __init__(self, values):
        self.values = values
    @property
    def total_steps(self):
        return int(self.values["scheduler"]["total_steps"])


def _optimizer_config(config: dict) -> _TrainingConfigAdapter:
    return _TrainingConfigAdapter({"optimizer": config["optimizer"]})


def _scheduler_config(config: dict, steps_per_epoch: int) -> _TrainingConfigAdapter:
    return _TrainingConfigAdapter({
        "scheduler": config["scheduler"],
        "epochs": config["epochs"],
        "training_pairs": config["training_pairs"],
        "batch_size": config["batch_size"],
    })


class _ResourceMonitor:
    def __init__(self, path: Path, interval: float = 5.0):
        from src.training.final_engine import ResourceMonitor
        self._monitor = ResourceMonitor(path.parent, interval)
    def start(self):
        self._monitor.start()
    def close(self):
        self._monitor.close()


def write_status(root: Path, status: str, epoch: int, global_step: int,
                 history: list[dict], error: str | None = None) -> None:
    payload = {"experiment_id": "unet_gopro_30ep_run01", "status": status,
               "last_completed_epoch": epoch, "global_step": global_step,
               "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "errors": [error] if error else [], "epochs_recorded": len(history)}
    (root / "training_status.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _finish_report(config: dict, root: Path, history: list[dict], best_path: Path, latest_path: Path) -> dict:
    full = [row for row in history if row["full_validation"] is not None]
    best = max(full, key=lambda row: row["full_validation"]["psnr"]) if full else None
    return {
        "status": "COMPLETED" if len(history) >= int(config["epochs"]) else "RUNNING",
        "experiment_id": config["experiment_id"],
        "model": "U-Net",
        "architecture_config": config["model_config"],
        "initialization": "scratch",
        "parameters": 31_037_763,
        "epochs_target": int(config["epochs"]),
        "epochs_completed": len(history),
        "total_logged_epoch_duration_seconds": sum(float(row["epoch_duration_seconds"]) for row in history),
        "peak_allocated_gpu_bytes": max((int(row["peak_allocated_gpu_bytes"]) for row in history), default=0),
        "peak_reserved_gpu_bytes": max((int(row["peak_reserved_gpu_bytes"]) for row in history), default=0),
        "training_pairs_per_epoch": int(config["training_pairs"]),
        "training_batches_per_epoch": int(config["scheduler"]["steps_per_epoch"]),
        "global_step": history[-1]["global_step"] if history else 0,
        "configuration": config,
        "best_full_validation": ({"epoch": best["epoch"], **best["full_validation"]} if best else None),
        "training_history": history,
        "checkpoint_latest": str(latest_path),
        "checkpoint_best_full_validation_psnr": str(best_path) if best else None,
        "official_test_used": False,
        "errors": [],
    }


def _write_markdown_report(path: Path, report: dict) -> None:
    lines = ["# U-Net GoPro 30-Epoch Training Report", "",
             f"Status: **{report['status']}**", "",
             f"- Completed: {report['epochs_completed']}/{report['epochs_target']} epochs.",
             f"- Training: {report['training_pairs_per_epoch']} pairs / {report['training_batches_per_epoch']} batches per epoch.",
             f"- Optimizer: AdamW, lr 0.001, weight decay 0.001, betas (0.9, 0.9).",
             f"- Loss: project PSNRLoss; precision FP32; batch 4; 256x256 patches.",
             f"- Sum of logged epoch durations: {report['total_logged_epoch_duration_seconds'] / 3600:.2f} hours.",
             f"- Peak GPU memory: {report['peak_allocated_gpu_bytes'] / 2**30:.2f} GiB allocated / {report['peak_reserved_gpu_bytes'] / 2**30:.2f} GiB reserved.",
             f"- Best full-validation checkpoint: {report['best_full_validation']}.",
             f"- Latest checkpoint: `{report['checkpoint_latest']}`.",
             f"- Best checkpoint: `{report['checkpoint_best_full_validation_psnr']}`.",
             "- Official GoPro test split used: **No**.", "",
             "## Epoch history", "",
             "| Epoch | Train loss | Validation kind | Validation loss | PSNR dB | SSIM | Images | Duration min | Peak allocated GiB | Peak reserved GiB |",
             "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["training_history"]:
        lines.append(f"| {row['epoch']} | {row['training_loss']:.6f} | {row['validation_kind']} | {row['validation_loss']:.6f} | {row['validation_psnr']:.4f} | {row['validation_ssim']:.6f} | {row['validation_images']} | {row['epoch_duration_seconds']/60:.2f} | {row['peak_allocated_gpu_bytes']/2**30:.2f} | {row['peak_reserved_gpu_bytes']/2**30:.2f} |")
    lines += ["", "Quick-subset rows are monitoring only. Best checkpoint selection uses only full-validation PSNR.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_plots(directory: Path, history: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(8, 4.5)); plt.plot(epochs, [r["training_loss"] for r in history], label="training")
    plt.xlabel("Epoch"); plt.ylabel("PSNRLoss"); plt.grid(True, alpha=.25); plt.legend(); plt.tight_layout()
    plt.savefig(directory / "training_loss.png", dpi=150); plt.close()
    full = [r for r in history if r["full_validation"] is not None]
    quick = [r for r in history if r["quick_validation"] is not None]
    plt.figure(figsize=(8, 4.5))
    if full:
        plt.plot([r["epoch"] for r in full], [r["full_validation"]["psnr"] for r in full], "o-", label="full validation PSNR")
        plt.plot([r["epoch"] for r in full], [r["full_validation"]["ssim"] for r in full], "s-", label="full validation SSIM")
    if quick:
        plt.plot([r["epoch"] for r in quick], [r["quick_validation"]["psnr"] for r in quick], ".--", alpha=.6, label="quick PSNR (monitoring only)")
    plt.xlabel("Epoch"); plt.ylabel("Metric"); plt.grid(True, alpha=.25); plt.legend(); plt.tight_layout()
    plt.savefig(directory / "validation_metrics.png", dpi=150); plt.close()
