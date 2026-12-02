"""Final, one-time NAFNet-SCA evaluation on the official GoPro test split.

This script refuses to open the test split until the configured 30-epoch run is
complete and the selected checkpoint is the saved best full-validation model.
It is prepared for post-training use; do not run during training.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import GoProDeblurDataset
from src.data.transforms import PairedImageTransform
from src.models.nafnet_sca import NAFNetSCA, load_nafnet_sca_config
from src.training.losses import build_loss
from src.training.metrics_optimized import psnr_torch, ssim_torch_rgb

EXPERIMENT = ROOT / "results/training/experiments/nafnet_sca_final_20261120_run02"
DEFAULT_CHECKPOINT = EXPERIMENT / "checkpoints/best_psnr.pth"
DEFAULT_OUTPUT = ROOT / "results/final_evaluation/nafnet_sca_official_test.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers must be nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("Final evaluation requires CUDA; no CPU fallback is allowed")
    device = torch.device("cuda")

    # Guard before touching the test split or constructing its Dataset.
    report_path = EXPERIMENT / "training_report.json"
    if not report_path.is_file():
        raise RuntimeError(f"Training completion report is missing: {report_path}")
    train_report = json.loads(report_path.read_text(encoding="utf-8"))
    if train_report.get("status") != "COMPLETED" or int(train_report.get("epochs_completed", 0)) != 30:
        raise RuntimeError("Official test data is locked until all 30 training epochs are completed")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Evaluation checkpoint does not exist: {args.checkpoint}")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if payload.get("config", {}).get("model_name") != "NAFNet-SCA":
        raise RuntimeError("Selected checkpoint is not identified as NAFNet-SCA")
    if payload.get("config", {}).get("experiment_id") != EXPERIMENT.name:
        raise RuntimeError("Selected checkpoint does not belong to the completed final SCA experiment")
    full_rows = [row for row in train_report.get("training_history", []) if row.get("full_validation")]
    if not full_rows:
        raise RuntimeError("No full-validation history is available to identify the selected checkpoint")
    best_row = max(full_rows, key=lambda row: float(row["full_validation"]["psnr"]))
    best_epoch = int(best_row["epoch"])
    if args.checkpoint.resolve() == DEFAULT_CHECKPOINT.resolve():
        if int(payload.get("epoch", 0)) != int(best_epoch or -1):
            raise RuntimeError("Best checkpoint epoch does not match the full-validation training report")
        if payload.get("global_step") != int(best_epoch) * 432:
            raise RuntimeError("Best checkpoint global step does not match its completed epoch")
    elif int(payload.get("epoch", 0)) != 30 or payload.get("global_step") != 30 * 432:
        raise RuntimeError("An explicitly selected checkpoint must be from the completed 30-epoch run")

    manifest_path = ROOT / "data/splits/sequence_splits.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_sequences = manifest["official_test_sequences"]
    expected_pairs = int(manifest["pair_totals"]["test"])
    dataset = GoProDeblurDataset(
        ROOT / manifest["dataset_root"], "test", test_sequences,
        PairedImageTransform(None, augment=False),
    )
    if len(dataset) != expected_pairs or expected_pairs != 1111:
        raise RuntimeError(f"Official test manifest expected 1,111 pairs; found {len(dataset)}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True, drop_last=False)

    model = NAFNetSCA(load_nafnet_sca_config())
    incompat = model.load_state_dict(payload["model"], strict=True)
    if incompat.missing_keys or incompat.unexpected_keys:
        raise RuntimeError(f"Strict checkpoint load failed: {incompat}")
    model.to(device).eval()
    loss_fn = build_loss(payload["config"].get("loss", {"type": "psnr"})).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    sums = torch.zeros(3, device=device, dtype=torch.float64)
    count = 0
    inference_seconds = 0.0
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            for blur, sharp in tqdm(loader, desc="Official GoPro test evaluation", unit="batch"):
                blur = blur.to(device, non_blocking=True)
                sharp = sharp.to(device, non_blocking=True)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                pred = model(blur)
                torch.cuda.synchronize(device)
                inference_seconds += time.perf_counter() - t0
                batch = int(blur.shape[0])
                sums[0].add_(loss_fn(pred, sharp).detach().double() * batch)
                sums[1].add_(psnr_torch(pred, sharp, 1.0).double().sum())
                sums[2].add_(ssim_torch_rgb(pred, sharp, 1.0).double().sum())
                count += batch
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise RuntimeError("CUDA OOM during test evaluation; no alternate precision or resolution was applied") from exc
    total_seconds = time.perf_counter() - started
    if count != expected_pairs:
        raise RuntimeError(f"Evaluation consumed {count}/{expected_pairs} official test pairs")
    loss_value, psnr_value, ssim_value = (sums / count).cpu().tolist()
    output = {
        "status": "COMPLETED",
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "split": "official_test",
        "official_test_used": True,
        "pairs": count,
        "sequences": test_sequences,
        "model": "NAFNet-SCA",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(payload["epoch"]),
        "global_step": int(payload["global_step"]),
        "device": torch.cuda.get_device_name(device),
        "precision": "FP32",
        "metrics": {"loss": float(loss_value), "psnr_db": float(psnr_value), "ssim": float(ssim_value)},
        "timing": {
            "total_seconds": total_seconds,
            "inference_seconds": inference_seconds,
            "mean_inference_seconds_per_image": inference_seconds / count,
            "images_per_second": count / inference_seconds if inference_seconds else None,
        },
        "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(device),
        "metric_definition": "Project PSNRLoss, clipped RGB PSNR (data_range=1), skimage-compatible RGB SSIM; native-resolution images.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(output, indent=2), encoding="utf-8")
    temp.replace(args.output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
