"""Prepare or resume the isolated final NAFNet-SCA run from trained NAFNet weights."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import GoProDeblurDataset
from src.data.transforms import PairedImageTransform
from src.training.config import load_training_config
from src.training.final_engine import make_quick_validation_subset, train_final_sca, gpu_snapshot
from src.models.nafnet_sca import NAFNetSCA, load_nafnet_sca_config

EXP_ID = "nafnet_sca_final_20261120_run02"
EXP = ROOT / "results" / "training" / "experiments" / EXP_ID
BASELINE = ROOT / "results" / "training" / "nafnet" / "best_psnr.pt"
REPORT = EXP / "training_report.json"
PARITY = ROOT / "results" / "stage7" / "stage7c_gpu_metric_parity.json"


def prepare():
    base = load_training_config("NAFNet-SCA")
    vals = dict(base.values)
    vals.update({"epochs": 30, "batch_size": 4, "patch_size": 256, "precision": "fp32",
                 "num_workers": 0, "pin_memory": True, "persistent_workers": False,
                 "drop_last": False, "seed": 42, "deterministic": True,
                 "training_pairs": 1725, "validation_pairs": 378, "model_name": "NAFNet-SCA",
                 "experiment_id": EXP_ID,
                 "common_config_path": str(base.common_path),
                 "model_config_path": str(base.model_config_path),
                 "output_dir": str(EXP), "full_validation_interval": 5,
                 "quick_validation_samples_per_sequence": 4,
                 "quick_validation_sample_count": 16,
                 "optimizer_state_start": "fresh", "scheduler_state_start": "fresh",
                 "official_test_access": False})
    vals["scheduler"] = dict(base.values["scheduler"])
    vals["scheduler"]["resolved_total_steps"] = 30 * math.ceil(1725 / 4)
    if vals["scheduler"]["resolved_total_steps"] != 12960:
        raise RuntimeError("Scheduler total-step configuration mismatch")
    if len(vals["training_sequences"]) != 18 or len(vals["validation_sequences"]) != 4:
        raise RuntimeError("Sequence manifest differs from the verified train/validation split")
    if not BASELINE.is_file():
        raise FileNotFoundError(f"Trained NAFNet baseline checkpoint missing: {BASELINE}")
    ckpt = torch.load(BASELINE, map_location="cpu", weights_only=False)
    if ckpt.get("config", {}).get("model_name") != "NAFNet" or int(ckpt.get("epoch", 0)) < 1:
        raise RuntimeError("Baseline checkpoint is not a trained original NAFNet checkpoint")
    model = NAFNetSCA(load_nafnet_sca_config(base.model_config_path))
    loaded = model.load_backbone_state_dict(ckpt["model"], strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError(f"Strict SCA-backbone checkpoint compatibility failed: {loaded}")
    attention_parameters = sum(p.numel() for n, p in model.named_parameters() if "attention" in n)
    split_path = ROOT / vals["split_manifest"]
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    checks = {
        "baseline_is_trained_NAFNet": {"passed": True, "epoch": int(ckpt["epoch"]),
                                       "global_step": int(ckpt["global_step"]),
                                       "validation_psnr_db": ckpt.get("best_validation_psnr"),
                                       "optimizer_state_present": bool(ckpt.get("optimizer")),
                                       "scheduler_state_present": bool(ckpt.get("scheduler"))},
        "strict_backbone_key_match": {"passed": True, "backbone_keys": len(model.backbone.state_dict()),
                                      "attention_modules": sum(m.__class__.__name__ == "CombinedAttention" for m in model.modules()),
                                      "attention_parameter_count": attention_parameters,
                                      "attention_initialization": "fresh deterministic PyTorch initialization"},
        "dataset_split": {"passed": manifest["pair_totals"]["train"] == 1725 and manifest["pair_totals"]["validation"] == 378 and manifest["pair_totals"]["test"] == 1111,
                          "training_pairs": manifest["pair_totals"]["train"], "validation_pairs": manifest["pair_totals"]["validation"],
                          "official_test_pairs_excluded": manifest["pair_totals"]["test"]},
        "fresh_training_state": {"passed": True, "optimizer": "AdamW fresh", "scheduler": "Cosine 12960 steps fresh",
                                 "baseline_optimizer_scheduler_not_reused": True},
        "independent_experiment": {"passed": True, "experiment_id": EXP_ID, "path": str(EXP),
                                   "prior_scratch_attempt_preserved": str(ROOT / "results/training/experiments/nafnet_sca_scratch_30ep_20261120_run01")},
    }
    EXP.mkdir(parents=True, exist_ok=True)
    for name in ("checkpoints", "logs", "validation_examples"):
        (EXP / name).mkdir(exist_ok=True)
    config_snapshot = {
        "experiment_id": EXP_ID, "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "NAFNet-SCA", "architecture_config": str(base.model_config_path.relative_to(ROOT)),
        "initialization": {"mode": "trained_nafnet_backbone_plus_fresh_attention", "source_checkpoint": str(BASELINE.relative_to(ROOT)),
                           "source_epoch": int(ckpt["epoch"]), "source_global_step": int(ckpt["global_step"]),
                           "source_best_psnr_db": ckpt.get("best_validation_psnr"), "attention_parameters": attention_parameters},
        "training": {"epochs": 30, "batch_size": 4, "patch_size": 256, "precision": "FP32",
                     "optimizer": vals["optimizer"], "loss": vals["loss"], "scheduler": vals["scheduler"],
                     "seed": 42, "steps_per_epoch": 432, "total_steps": 12960,
                     "num_workers": 0, "pin_memory": True, "drop_last": False},
        "validation": {"full_pairs": 378, "resolution": "native/original", "quick_subset": 16,
                       "quick_subset_selection": "4 deterministic pairs per validation sequence, seed 42",
                       "full_validation_epochs": [5, 10, 15, 20, 25, 30],
                       "quick_validation_is_not_reported_as_full": True,
                       "metrics": ["PSNRLoss", "PSNR", "RGB SSIM"]},
        "dataset": {"training_pairs": 1725, "validation_pairs": 378, "official_test_pairs": 1111,
                    "official_test_used": False, "split_manifest": vals["split_manifest"]},
        "outputs": {"latest": str((EXP / "checkpoints/latest.pth").relative_to(ROOT)),
                    "best_full_validation_psnr": str((EXP / "checkpoints/best_psnr.pth").relative_to(ROOT)),
                    "metrics": str((EXP / "logs/metrics.jsonl").relative_to(ROOT))},
        "checks": checks, "training_started": False,
    }
    cfg_path = EXP / "experiment_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if old.get("experiment_id") != EXP_ID:
            raise RuntimeError("Refusing to overwrite a different experiment directory")
        # Preserve original snapshot's initialization record and stable hyperparameters.
        config_snapshot = old
    else:
        cfg_path.write_text(json.dumps(config_snapshot, indent=2), encoding="utf-8")
    if not REPORT.exists():
        REPORT.write_text(json.dumps({"experiment_id": EXP_ID, "status": "PREPARED",
                                      "epochs_target": 30, "epochs_completed": 0,
                                      "official_test_used": False, "checks": checks,
                                      "training_history": []}, indent=2), encoding="utf-8")
    return vals, config_snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true", help="Audit and prepare outputs without starting training")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--optimized-metrics", action="store_true", help="Requires stage7c_gpu_metric_parity.json PASS")
    parser.add_argument("--stop-after-epoch", type=int, default=None,
                        help="Stop safely after this epoch's validation and checkpoint save; scheduler remains the 30-epoch schedule")
    args = parser.parse_args()
    if args.workers < 0 or args.workers > 4:
        parser.error("--workers must be from 0 through 4")
    vals, exp_cfg = prepare()
    audit = {"utc": datetime.now(timezone.utc).isoformat(), "gpu": gpu_snapshot(),
             "cuda_available": torch.cuda.is_available(), "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             "checks": exp_cfg["checks"]}
    free_bytes = None
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        audit["cuda_memory"] = {"free_bytes": int(free_bytes), "total_bytes": int(total_bytes)}
    (EXP / "pretraining_hardware_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    if args.prepare_only:
        print("PREPARED ONLY: no training was started", flush=True)
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4050 Laptop GPU":
        raise RuntimeError("RTX 4050 CUDA is required; no CPU fallback")
    # The approved real-GoPro batch-4 FP32 SCA backward smoke test peaked at
    # 4.38 GiB reserved. 4.75 GiB leaves ~0.37 GiB safety margin while allowing
    # for the observed Windows WDDM accounting; the training configuration is unchanged.
    minimum_free_bytes = int(4.75 * 1024**3)
    if free_bytes is None or free_bytes < minimum_free_bytes:
        raise RuntimeError(f"GPU has only {0 if free_bytes is None else free_bytes/1024**3:.2f} GiB free; "
                           f"need at least {minimum_free_bytes/1024**3:.2f} GiB based on the measured 4.38-GiB batch-4 smoke-test peak")
    manifest = json.loads((ROOT / vals["split_manifest"]).read_text(encoding="utf-8"))
    train_ds = GoProDeblurDataset(ROOT / vals["dataset_root"], "train", manifest[vals["train_split_key"]],
                                  PairedImageTransform(256, augment=True))
    val_ds = GoProDeblurDataset(ROOT / vals["dataset_root"], "train", manifest[vals["validation_split_key"]],
                                PairedImageTransform(None, augment=False))
    if len(train_ds) != 1725 or len(val_ds) != 378:
        raise RuntimeError("Dataset inventory does not match verified counts")
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=args.workers,
                              pin_memory=True, persistent_workers=args.workers > 0,
                              prefetch_factor=2 if args.workers else None, drop_last=False, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0,
                            pin_memory=True, drop_last=False)
    quick_indices = make_quick_validation_subset(val_ds, manifest[vals["validation_split_key"]], 4, 42)
    quick_loader = DataLoader(Subset(val_ds, quick_indices), batch_size=1, shuffle=False,
                              num_workers=0, pin_memory=True, drop_last=False)
    exp_cfg["training_started"] = True
    exp_cfg["training_started_utc"] = datetime.now(timezone.utc).isoformat()
    exp_cfg["training"]["num_workers"] = args.workers
    (EXP / "experiment_config.json").write_text(json.dumps(exp_cfg, indent=2), encoding="utf-8")
    train_final_sca(vals, train_loader, val_loader, quick_loader, ROOT / vals["model_config_path"], BASELINE,
                    EXP, num_epochs=30, full_validation_interval=5,
                    use_optimized_metrics=args.optimized_metrics,
                    metric_parity_path=PARITY if args.optimized_metrics else None,
                    stop_after_epoch=args.stop_after_epoch)


if __name__ == "__main__":
    main()
