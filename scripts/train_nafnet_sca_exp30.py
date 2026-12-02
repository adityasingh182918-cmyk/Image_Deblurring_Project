"""Run the isolated, fresh-start NAFNet-SCA 30-epoch experiment."""
from __future__ import annotations

import json
import sys
import threading
import time
import traceback
import subprocess
import ctypes
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import replace

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import GoProDeblurDataset
from src.data.transforms import PairedImageTransform
from src.training.config import load_training_config
from src.training.engine import train_configured_model

EXP = ROOT / "results/training/experiments/nafnet_sca_scratch_30ep_20261120_run01"
STOP = threading.Event()
SAMPLES: list[dict] = []


def gpu_sample():
    try:
        q = "name,utilization.gpu,memory.total,memory.used,temperature.gpu,power.draw"
        line = subprocess.check_output(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                                       text=True, timeout=4, stderr=subprocess.DEVNULL).strip().splitlines()[0]
        v = [x.strip() for x in line.split(",")]
        return {"name": v[0], "utilization_percent": int(v[1]), "memory_total_mib": float(v[2]),
                "memory_used_mib": float(v[3]), "temperature_c": int(v[4]),
                "power_w": float(v[5]) if v[5].lower() != "n/a" else None}
    except Exception as e:
        return {"error": str(e)}


def ram_sample():
    class M(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    try:
        m = M(); m.dwLength = ctypes.sizeof(M)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return {"total_bytes": m.ullTotalPhys, "available_bytes": m.ullAvailPhys,
                    "load_percent": m.dwMemoryLoad}
    except Exception:
        pass
    return None


def monitor():
    while not STOP.wait(5):
        SAMPLES.append({"utc": datetime.now(timezone.utc).isoformat(), "gpu": gpu_sample(), "ram": ram_sample()})


def main():
    cfg_path = EXP / "experiment_config.json"
    exp = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not (EXP / "preflight_audit.json").exists():
        raise RuntimeError("Preflight audit missing; refusing to train")
    audit = json.loads((EXP / "preflight_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or audit.get("training_started") is not False:
        raise RuntimeError("Preflight did not pass cleanly; refusing to train")
    train_cfg = exp["training"]
    if exp["initialization"]["mode"] != "scratch" or exp["resume"]["enabled"]:
        raise RuntimeError("Expected independent scratch initialization")
    if train_cfg["epochs"] != 30 or train_cfg["epoch_counter_start"] != 1 or train_cfg["total_steps"] != 12960:
        raise RuntimeError("Experiment config does not match the reviewed 30-epoch setup")
    latest = Path(exp["paths"]["latest_checkpoint"])
    best = Path(exp["paths"]["best_checkpoint"])
    if latest.exists() or best.exists():
        raise RuntimeError("Dedicated checkpoint path already contains files; refusing fresh-start overwrite")
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4050 Laptop GPU":
        raise RuntimeError("Expected RTX 4050 CUDA device is unavailable")

    runtime = load_training_config("NAFNet-SCA")
    values = dict(runtime.values)
    values["epochs"] = 30
    values["seed"] = 42
    values["batch_size"] = 4
    values["patch_size"] = 256
    values["num_workers"] = 0
    values["pin_memory"] = True
    values["scheduler"] = dict(values["scheduler"])
    values["scheduler"]["resolved_total_steps"] = 12960
    values["experiment_id"] = exp["experiment_id"]
    runtime = replace(runtime, output_dir=EXP, values=values)

    split = json.loads((ROOT / values["split_manifest"]).read_text(encoding="utf-8"))
    train_ds = GoProDeblurDataset(ROOT / "GOPRO_Large", "train", split[values["train_split_key"]],
                                  PairedImageTransform(256, augment=True))
    val_ds = GoProDeblurDataset(ROOT / "GOPRO_Large", "train", split[values["validation_split_key"]],
                                PairedImageTransform(None, augment=False))
    if len(train_ds) != 1725 or len(val_ds) != 378:
        raise RuntimeError("Training or validation pair totals differ from the audited manifest")
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0, pin_memory=True,
                              persistent_workers=False, drop_last=False, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=True,
                            persistent_workers=False, drop_last=False)
    if len(train_loader) != 432 or len(val_loader) != 378:
        raise RuntimeError("DataLoader batch counts differ from preflight")

    status_path = EXP / "preparation_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update({"training_started": True, "training_started_utc": datetime.now(timezone.utc).isoformat(),
                   "experiment_id": exp["experiment_id"], "preflight": "PASS (13/13)", "device": torch.cuda.get_device_name(0)})
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    exp["training_started"] = True
    exp["training_started_utc"] = status["training_started_utc"]
    cfg_path.write_text(json.dumps(exp, indent=2), encoding="utf-8")
    report = {"experiment_id": exp["experiment_id"], "status": "RUNNING", "started_utc": status["training_started_utc"],
              "model": "NAFNet-SCA", "initialization": "scratch", "epochs_planned": 30,
              "epochs_completed": 0, "official_test_used": False, "preflight": "PASS (13/13)",
              "checkpoint_latest": str(latest), "checkpoint_best": str(best), "monitor_samples": SAMPLES,
              "epoch_metrics": []}
    report_json = EXP / "training_report.json"
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Starting isolated fresh NAFNet-SCA run: epoch 1/30", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | batch=4 | patch=256 | precision=FP32 | train batches=432", flush=True)
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    start = time.perf_counter()
    try:
        rows = train_configured_model(runtime, train_loader, val_loader, device=torch.device("cuda"),
                                      latest_checkpoint_name="latest.pth", best_checkpoint_name="best_psnr.pth",
                                      checkpoint_dir=EXP / "checkpoints", log_dir=EXP / "logs")
        report["epoch_metrics"] = rows
        report["epochs_completed"] = len(rows)
        report["status"] = "COMPLETED" if len(rows) == 30 else "INCOMPLETE"
    except BaseException as e:
        report["status"] = "FAILED_OR_INTERRUPTED"
        report["error"] = repr(e)
        report["traceback"] = traceback.format_exc()
        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
            report["failure_type"] = "CUDA_OOM"
        raise
    finally:
        STOP.set(); monitor_thread.join(timeout=6)
        report["total_duration_seconds"] = time.perf_counter() - start
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report["monitor_samples"] = SAMPLES
        if latest.exists():
            try:
                state = torch.load(latest, map_location="cpu", weights_only=False)
                report["latest_checkpoint_epoch"] = int(state["epoch"])
                report["latest_checkpoint_global_step"] = int(state["global_step"])
            except Exception as e:
                report["checkpoint_read_error"] = repr(e)
        report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        md = ["# NAFNet-SCA Independent 30-Epoch Training Report", "", f"Status: **{report['status']}**",
              f"Epochs completed: **{report['epochs_completed']}/30**", f"Official test used: **No**",
              f"Latest checkpoint: `{latest}`", f"Best checkpoint: `{best}`", "",
              "Epoch results are recorded in `logs/metrics.jsonl`. GPU and RAM samples are in `training_report.json`.", ""]
        (EXP / "training_report.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
