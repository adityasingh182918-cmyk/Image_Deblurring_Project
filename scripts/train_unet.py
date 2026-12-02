"""Preflight and train the isolated 30-epoch GoPro U-Net baseline."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import GoProDeblurDataset
from src.data.transforms import PairedImageTransform
from src.models.unet import UNet, load_unet_config
from src.training.config import seed_everything
from src.training.engine import create_optimizer, create_scheduler
from src.training.final_engine import ram_snapshot
from src.training.losses import build_loss
from src.training.unet_engine import train_unet


CONFIG_PATH = ROOT / "configs" / "training" / "unet_gopro_30ep.json"


def preflight(config: dict) -> tuple[dict, DataLoader, DataLoader, DataLoader, torch.Generator] | tuple[dict, None, None, None, None]:
    checks: list[dict] = []
    details: dict = {"experiment_id": config["experiment_id"], "scope": "training preflight only", "checks": checks}

    def record(name: str, passed: bool, message: str) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "details": message})
        print(f"{'PASS' if passed else 'FAIL'}: {name}: {message}", flush=True)

    required = {
        "epochs": 30, "batch_size": 4, "patch_size": 256, "precision": "FP32",
        "experiment_id": "unet_gopro_30ep_run01", "official_test_access": False,
    }
    mismatch = {key: (config.get(key), value) for key, value in required.items() if config.get(key) != value}
    opt = config.get("optimizer", {})
    optimizer_ok = (opt.get("type") == "AdamW" and opt.get("learning_rate") == 0.001
                    and opt.get("weight_decay") == 0.001 and opt.get("betas") == [0.9, 0.9])
    sched_ok = config.get("scheduler", {}).get("total_steps") == 12960
    record("Training configuration", not mismatch and optimizer_ok and sched_ok,
           f"target values verified; mismatches={mismatch}; optimizer={optimizer_ok}; scheduler_12960={sched_ok}")

    manifest_path = ROOT / config["split_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_counts = {"train": 1725, "validation": 378, "test": 1111}
    split_counts = manifest.get("pair_totals", {})
    sequence_counts = (len(manifest.get(config["training_split_key"], [])),
                       len(manifest.get(config["validation_split_key"], [])),
                       len(manifest.get("official_test_sequences", [])))
    split_ok = split_counts == expected_counts and sequence_counts == (18, 4, 11)
    record("Verified dataset split manifest", split_ok,
           f"pairs={split_counts}; sequences train/val/test={sequence_counts}; test is not instantiated or read by this run")
    config["training_pairs"] = expected_counts["train"]
    config["validation_pairs"] = expected_counts["validation"]
    config["training_sequences"] = manifest[config["training_split_key"]]
    config["validation_sequences"] = manifest[config["validation_split_key"]]

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    cuda_ok = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    gpu_total = int(torch.cuda.get_device_properties(0).total_memory) if cuda_ok else 0
    record("CUDA device", cuda_ok and "RTX 4050" in str(gpu_name),
           f"cuda_available={cuda_ok}; GPU={gpu_name}; VRAM={gpu_total / 1024**2:.0f} MiB; torch_cuda={torch.version.cuda}")
    details["environment"] = {
        "python": sys.version.split()[0], "pytorch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda, "gpu": gpu_name,
        "gpu_total_vram_bytes": gpu_total, "ram": ram_snapshot(),
    }

    model_config_path = ROOT / config["model_config"]
    model_config = load_unet_config(model_config_path)
    architecture_ok = (model_config.input_channels == 3 and model_config.output_channels == 3
                       and tuple(model_config.encoder_channels) == (64, 128, 256, 512)
                       and model_config.bottleneck_channels == 1024)
    seed_everything(int(config["seed"]), bool(config["deterministic"]))
    model = UNet(model_config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    record("U-Net architecture and parameters", architecture_ok and parameter_count == 31_037_763,
           f"channels=3->64,128,256,512->1024->512,256,128,64->3; parameters={parameter_count:,}; architecture unchanged")
    details["parameter_count"] = parameter_count

    output_root = ROOT / config["output_dir"]
    directory_ok = not output_root.exists()
    resume_status = "NEW EXPERIMENT; no directory/checkpoints exist" if directory_ok else "EXISTING DIRECTORY"
    if output_root.exists():
        latest = output_root / "checkpoints" / "latest.pth"
        if latest.is_file():
            try:
                state = torch.load(latest, map_location="cpu", weights_only=False)
                valid = (state.get("config", {}).get("experiment_id") == config["experiment_id"]
                         and state.get("config", {}).get("model_name") == "U-Net"
                         and "optimizer" in state and "scheduler" in state and "rng_state" in state
                         and 0 <= int(state.get("epoch", -1)) <= int(config["epochs"]))
                resume_status = f"{'VALID RESUME' if valid else 'INVALID RESUME'}: epoch={state.get('epoch')}, step={state.get('global_step')}"
                directory_ok = valid
            except Exception as exc:
                resume_status = f"INVALID CHECKPOINT: {type(exc).__name__}: {exc}"
                directory_ok = False
        else:
            resume_status = "EXISTING NONEMPTY DIRECTORY WITHOUT latest.pth; refusing overwrite"
            directory_ok = False
    record("Output directory and checkpoint/resume status", directory_ok,
           f"path={output_root}; {resume_status}")
    details["output_directory"] = str(output_root)
    details["checkpoint_resume_status"] = resume_status

    disk = shutil.disk_usage(ROOT)
    disk_ok = disk.free >= 2 * 1024**3
    record("Disk capacity", disk_ok, f"free={disk.free / 1024**3:.2f} GiB; requires at least 2 GiB")
    details["free_disk_bytes"] = disk.free

    # Metrics are used only after the already-recorded GPU/skimage parity proof.
    parity_path = ROOT / config["validation"]["metric_parity_report"]
    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    metrics_ok = parity.get("gpu_status") == "PASS" and parity.get("tolerance") == 1e-4
    record("Validation metric implementation", metrics_ok,
           f"GPU/skimage parity={parity.get('gpu_status')}; tolerance={parity.get('tolerance')}; max SSIM diff={parity.get('max_ssim_abs_diff')}; max PSNR diff={parity.get('max_psnr_abs_diff')}")

    dataset_root = ROOT / config["dataset_root"]
    train_data = GoProDeblurDataset(
        dataset_root, "train", config["training_sequences"],
        PairedImageTransform(patch_size=int(config["patch_size"]), augment=True),
    )
    validation_data = GoProDeblurDataset(
        dataset_root, "train", config["validation_sequences"],
        PairedImageTransform(patch_size=None, augment=False),
    )
    loader_generator = torch.Generator().manual_seed(int(config["seed"]))
    train_loader = DataLoader(train_data, batch_size=int(config["batch_size"]), shuffle=True,
                              num_workers=0, pin_memory=True, persistent_workers=False,
                              drop_last=False, generator=loader_generator)
    validation_loader = DataLoader(validation_data, batch_size=int(config["validation"]["batch_size"]),
                                   shuffle=False, num_workers=0, pin_memory=True,
                                   persistent_workers=False, drop_last=False)
    if len(validation_data) >= int(config["validation"]["quick_images"]):
        # Four fixed entries per held-out sequence, analogous to the SCA protocol.
        import random
        by_sequence: dict[str, list[int]] = {seq: [] for seq in config["validation_sequences"]}
        for index, pair in enumerate(validation_data.pairs):
            by_sequence[pair.sequence].append(index)
        rng = random.Random(int(config["seed"]))
        quick_indices = []
        for sequence in config["validation_sequences"]:
            quick_indices.extend(sorted(rng.sample(by_sequence[sequence], 4)))
        quick_loader = DataLoader(Subset(validation_data, sorted(quick_indices)), batch_size=1,
                                  shuffle=False, num_workers=0, pin_memory=True,
                                  persistent_workers=False, drop_last=False)
    else:
        quick_loader = None
    loader_ok = (len(train_data) == 1725 and len(validation_data) == 378
                 and len(train_loader) == 432 and quick_loader is not None
                 and len(quick_loader.dataset) == 16)
    record("Training and validation DataLoaders", loader_ok,
           f"train={len(train_data)} pairs/{len(train_loader)} batches; validation={len(validation_data)} full-resolution pairs; quick subset={len(quick_loader.dataset) if quick_loader else 0}; workers=0; pin_memory=True; no test loader constructed")

    memory_details = {}
    memory_ok = False
    if cuda_ok and train_loader is not None:
        memory_ok, memory_details = _measure_real_batch_memory(
            model, train_loader, config, device,
        )
        # The temporary preflight iterator consumes a shuffle permutation;
        # restore the intended experiment order before the first real epoch.
        train_loader.generator.manual_seed(int(config["seed"]))
    record("Real-batch FP32 AdamW memory preflight", memory_ok,
           json.dumps(memory_details, separators=(",", ":")))
    details["memory_estimate"] = memory_details

    all_passed = all(row["status"] == "PASS" for row in checks)
    details["overall_status"] = "PASS" if all_passed else "FAIL"
    print("\nTRAINING PREFLIGHT REPORT", flush=True)
    print(json.dumps(details, indent=2, allow_nan=False), flush=True)
    if not all_passed or quick_loader is None:
        return details, None, None, None, None
    return details, train_loader, validation_loader, quick_loader, loader_generator


def _measure_real_batch_memory(model, loader, config: dict, device: torch.device) -> tuple[bool, dict]:
    """One throwaway real-data AdamW step; all temporary weights/states are discarded."""
    free_before, total = torch.cuda.mem_get_info(device)
    torch.cuda.empty_cache()
    base_allocated = int(torch.cuda.memory_allocated(device))
    base_reserved = int(torch.cuda.memory_reserved(device))
    trial_model = model.to(device).train()
    optimizer = torch.optim.AdamW(
        trial_model.parameters(), lr=float(config["optimizer"]["learning_rate"]),
        weight_decay=float(config["optimizer"]["weight_decay"]),
        betas=tuple(config["optimizer"]["betas"]), eps=float(config["optimizer"]["eps"]),
    )
    scheduler = create_scheduler(
        optimizer, _ConfigAdapter(config, math.ceil(config["training_pairs"] / config["batch_size"]))
    )
    loss_fn = build_loss(config["loss"]).to(device)
    try:
        blur, sharp = next(iter(loader))
        if tuple(blur.shape) != (4, 3, 256, 256) or tuple(sharp.shape) != tuple(blur.shape):
            raise RuntimeError(f"Unexpected actual training batch shapes: {tuple(blur.shape)}, {tuple(sharp.shape)}")
        blur = blur.to(device, non_blocking=True)
        sharp = sharp.to(device, non_blocking=True)
        torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = trial_model(blur)
        loss = loss_fn(prediction, sharp)
        loss.backward()
        optimizer.step()  # Temporary model only; not an experiment step/checkpoint.
        scheduler.step()
        torch.cuda.synchronize(device)
        param_bytes = sum(p.numel() * p.element_size() for p in trial_model.parameters())
        grad_bytes = sum(p.grad.numel() * p.grad.element_size() for p in trial_model.parameters() if p.grad is not None)
        optimizer_bytes = sum(v.numel() * v.element_size() for state in optimizer.state.values()
                              for v in state.values() if torch.is_tensor(v))
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        incremental_reserved = max(0, peak_reserved - base_reserved)
        remaining_conservative = free_before - incremental_reserved
        activation_workspace_estimate = max(0, peak_allocated - param_bytes - grad_bytes - optimizer_bytes)
        result = {
            "actual_batch_shape": list(blur.shape),
            "optimizer_step": "temporary throwaway preflight model only; discarded before training",
            "parameter_bytes": int(param_bytes), "gradient_bytes": int(grad_bytes),
            "adam_state_bytes": int(optimizer_bytes),
            "activation_plus_workspace_estimate_bytes": int(activation_workspace_estimate),
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
            "preflight_free_vram_bytes": int(free_before),
            "conservative_free_after_peak_reservation_bytes": int(remaining_conservative),
            "safety_headroom_required_bytes": 1 * 1024**3,
            "finite_loss": bool(torch.isfinite(loss)),
            "gpu_total_bytes": int(total),
        }
        passed = (bool(torch.isfinite(loss)) and peak_allocated > 0
                  and remaining_conservative >= 1 * 1024**3
                  and tuple(prediction.shape) == (4, 3, 256, 256))
        return passed, result
    except torch.cuda.OutOfMemoryError as exc:
        return False, {"oom": True, "error": str(exc), "preflight_free_vram_bytes": int(free_before)}
    finally:
        try:
            optimizer.zero_grad(set_to_none=True)
        except Exception:
            pass
        del trial_model, optimizer, scheduler, loss_fn
        for name in ("blur", "sharp", "prediction", "loss"):
            if name in locals():
                del locals()[name]
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)


class _ConfigAdapter:
    def __init__(self, values: dict, steps_per_epoch: int):
        self.values = {"scheduler": values["scheduler"], "epochs": values["epochs"],
                       "training_pairs": values["training_pairs"], "batch_size": values["batch_size"]}
        self.total_steps = int(values["epochs"]) * int(steps_per_epoch)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true", help="run all checks and memory trial, then exit")
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["model_config"] = str(Path(config["model_config"]))
    config["output_dir"] = str(Path(config["output_dir"]))
    config["validation"]["metric_parity_report"] = str(Path(config["validation"]["metric_parity_report"]))
    config["output_dir"] = str((ROOT / config["output_dir"]).resolve())
    details, train_loader, validation_loader, quick_loader, _ = preflight(config)
    if details["overall_status"] != "PASS":
        print("PREFLIGHT FAILED. Training was not started.", flush=True)
        return 2
    if args.preflight_only:
        print("PREFLIGHT PASSED. Training not started (--preflight-only).", flush=True)
        return 0
    config["preflight"] = {
        "overall_status": details["overall_status"],
        "environment": details["environment"],
        "memory_estimate": details["memory_estimate"],
        "checkpoint_resume_status": details["checkpoint_resume_status"],
    }
    report = train_unet(config, train_loader, validation_loader, quick_loader,
                        Path(config["output_dir"]), device=torch.device("cuda"))
    print(f"\nTASK 2 — U-NET TRAINING COMPLETE: {report['epochs_completed']}/{report['epochs_target']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
