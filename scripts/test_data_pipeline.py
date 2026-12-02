"""Exercise Stage 2 paired data loading, sequence splits, and CUDA transfer."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "results" / "stage2" / ".mplconfig"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.config import DataConfig
from src.data.dataloader import create_dataloaders, create_datasets
from src.data.splits import create_sequence_splits, save_sequence_splits
from src.data.transforms import PairedImageTransform

STAGE1_EXPECTED = {"train": 2103, "test": 1111}


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().permute(1, 2, 0).numpy().clip(0.0, 1.0)


def save_visualizations(train_dataset, output_dir: Path, count: int = 5) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    selected = sorted(rng.sample(range(len(train_dataset)), k=min(count, len(train_dataset))))
    saved = []
    for number, index in enumerate(selected, start=1):
        pair = train_dataset.pairs[index]
        with Image.open(pair.blur_path) as image:
            blur_full = np.asarray(image.convert("RGB"))
        with Image.open(pair.sharp_path) as image:
            sharp_full = np.asarray(image.convert("RGB"))
        blur_patch, sharp_patch = train_dataset[index]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes[0, 0].imshow(blur_full)
        axes[0, 0].set_title("Blurry input (full resolution)")
        axes[0, 1].imshow(sharp_full)
        axes[0, 1].set_title("Sharp target (full resolution)")
        axes[1, 0].imshow(tensor_to_image(blur_patch))
        axes[1, 0].set_title("Training blur patch")
        axes[1, 1].imshow(tensor_to_image(sharp_patch))
        axes[1, 1].set_title("Paired sharp patch")
        for axis in axes.flat:
            axis.axis("off")
        fig.suptitle(f"{pair.sequence} / {pair.stem}")
        fig.tight_layout()
        target = output_dir / f"stage2_pair_{number:02d}_{pair.sequence}_{pair.stem}.png"
        fig.savefig(target, dpi=120, bbox_inches="tight")
        plt.close(fig)
        saved.append(target)
    return saved


def write_report(path: Path, checks: list[dict], split_info: dict, config: DataConfig, details: dict) -> None:
    all_passed = bool(checks) and all(check["passed"] for check in checks)
    lines = [
        "# Stage 2 Data Pipeline Verification",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "Scope: dataset path configuration, sequence-level split, paired dataset, transforms, DataLoaders, full-resolution evaluation loading, and CUDA batch transfer. No model was implemented or trained.",
        "",
        "## Split counts",
        "",
        "| Split | Sequences | Paired images |",
        "|---|---:|---:|",
    ]
    for name, key in (("Train", "train"), ("Validation", "validation"), ("Test", "test")):
        lines.append(f"| {name} | {split_info['sequence_counts'][key]} | {split_info['pair_totals'][key]} |")
    lines += [
        "",
        f"Dataset root: `{config.dataset_root}`",
        f"Patch size: `{config.patch_size}×{config.patch_size}`; batch size: `{config.batch_size}`; workers: `{config.num_workers}`.",
        "",
        "## Verification results",
        "",
        "| Check | Result | Details |",
        "|---|---|---|",
    ]
    for check in checks:
        result = "PASS" if check["passed"] else "FAIL"
        lines.append(f"| {check['name']} | **{result}** | {check['details'].replace('|', '\\|')} |")
    lines += [
        "",
        f"Training batch shapes: input `{details.get('train_input_shape', 'not available')}`, target `{details.get('train_target_shape', 'not available')}`.",
        f"Validation batch shapes: input `{details.get('validation_shape', 'not available')}`.",
        f"Test batch shapes: input `{details.get('test_shape', 'not available')}`.",
        "",
        f"PyTorch CUDA: `{details.get('cuda', 'not available')}`; CUDA runtime: `{details.get('cuda_runtime', 'not available')}`; GPU: `{details.get('gpu', 'not available')}`; VRAM bytes: `{details.get('device_vram_bytes', 'not available')}`.",
        "",
        f"## Overall status: {'PASS' if all_passed else 'FAIL'}",
        "",
        "## Limitations",
        "",
        "Full-resolution validation and test batches were loaded on CPU; the tested training patch batch was transferred to CUDA. Model inference, tiled inference, and training were not part of Stage 2.",
        "",
        "Stage 3 and model training remain out of scope.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    args = parser.parse_args()

    config = DataConfig(
        dataset_root=args.dataset_root,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
    )
    checks: list[dict] = []
    details: dict = {}

    def check(name: str, passed: bool, description: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "details": description})
        print(f"{'PASS' if passed else 'FAIL'}: {name} — {description}")

    try:
        split_info = create_sequence_splits(config.dataset_root, config.validation_fraction, config.seed)
        save_sequence_splits(split_info, config.split_json, config.split_csv)
        repeat = create_sequence_splits(config.dataset_root, config.validation_fraction, config.seed)
        deterministic = split_info["training_sequences"] == repeat["training_sequences"] and split_info["validation_sequences"] == repeat["validation_sequences"]
        check("Deterministic 80:20 sequence split", deterministic, f"seed={config.seed}; {split_info['sequence_counts']['train']} train and {split_info['sequence_counts']['validation']} validation sequences")

        train_set = set(split_info["training_sequences"])
        validation_set = set(split_info["validation_sequences"])
        test_set = set(split_info["official_test_sequences"])
        no_overlap = not (train_set & validation_set or train_set & test_set or validation_set & test_set)
        check("No sequence leakage", no_overlap, "train, validation, and official test sequence sets are disjoint")
        check("Official test preserved", len(test_set) == 11 and test_set == {p.name for p in config.official_test_root.iterdir() if p.is_dir()}, f"all {len(test_set)} official test sequences are retained")

        datasets = create_datasets(config, split_info)
        check("PyTorch Dataset loads", len(datasets["train"]) > 0 and len(datasets["validation"]) > 0 and len(datasets["test"]) > 0,
              f"train={len(datasets['train'])}, validation={len(datasets['validation'])}, test={len(datasets['test'])} pairs")
        pairs_match = all(pair.blur_path.stem.casefold() == pair.sharp_path.stem.casefold() and pair.blur_path.parent.name == "blur" and pair.sharp_path.parent.name == "sharp"
                          for dataset in datasets.values() for pair in dataset.pairs)
        check("Filename pair correspondence", pairs_match, "every indexed blur/target pair matches by stem within its sequence")
        count_matches = (
            len(datasets["train"]) + len(datasets["validation"]) == STAGE1_EXPECTED["train"]
            and len(datasets["test"]) == STAGE1_EXPECTED["test"]
            and len(datasets["train"]) + len(datasets["validation"]) + len(datasets["test"]) == 3214
        )
        check("Counts match Stage 1", count_matches,
              f"train={len(datasets['train'])}, validation={len(datasets['validation'])}, test={len(datasets['test'])}; original train+val={STAGE1_EXPECTED['train']}, test={STAGE1_EXPECTED['test']}")

        loaders = create_dataloaders(config, datasets)
        train_blur, train_sharp = next(iter(loaders["train"]))
        details["train_input_shape"] = list(train_blur.shape)
        details["train_target_shape"] = list(train_sharp.shape)
        shape_ok = tuple(train_blur.shape) == (config.batch_size, 3, config.patch_size, config.patch_size) and train_blur.shape == train_sharp.shape
        check("Training patch and paired tensor shapes", shape_ok, f"input={tuple(train_blur.shape)}, target={tuple(train_sharp.shape)}")
        values_ok = bool(torch.isfinite(train_blur).all() and torch.isfinite(train_sharp).all() and train_blur.min() >= 0 and train_blur.max() <= 1 and train_sharp.min() >= 0 and train_sharp.max() <= 1)
        check("Tensor values are finite in [0,1]", values_ok, f"input range=[{train_blur.min().item():.4f},{train_blur.max().item():.4f}], target range=[{train_sharp.min().item():.4f},{train_sharp.max().item():.4f}]")
        check("Tensor dtype is float32", train_blur.dtype == torch.float32 and train_sharp.dtype == torch.float32, f"input={train_blur.dtype}, target={train_sharp.dtype}")

        probe = Image.open(datasets["train"].pairs[0].blur_path).convert("RGB")
        paired_aug = PairedImageTransform(patch_size=config.patch_size, augment=True)
        torch.manual_seed(config.seed)
        aug_a, aug_b = paired_aug(probe.copy(), probe.copy())
        augmentation_ok = aug_a.shape == aug_b.shape and torch.equal(aug_a, aug_b)
        check("Paired crop and augmentation correspondence", augmentation_ok, "identical probe images remain identical after shared crop, flips, and 90-degree rotation")

        val_blur, val_sharp = next(iter(loaders["validation"]))
        test_blur, test_sharp = next(iter(loaders["test"]))
        details["validation_shape"] = list(val_blur.shape)
        details["test_shape"] = list(test_blur.shape)
        check("Validation full-resolution loading", tuple(val_blur.shape[1:]) == (3, 720, 1280) and val_blur.shape == val_sharp.shape, f"batch tensor shape={tuple(val_blur.shape)}")
        check("Test full-resolution loading", tuple(test_blur.shape[1:]) == (3, 720, 1280) and test_blur.shape == test_sharp.shape, f"batch tensor shape={tuple(test_blur.shape)}")
        val_again = datasets["validation"][0]
        test_again = datasets["test"][0]
        deterministic_eval = torch.equal(val_again[0], datasets["validation"][0][0]) and torch.equal(val_again[1], datasets["validation"][0][1])
        deterministic_eval = deterministic_eval and torch.equal(test_again[0], datasets["test"][0][0]) and torch.equal(test_again[1], datasets["test"][0][1])
        check("Validation/test transforms deterministic", deterministic_eval, "repeated reads return identical full-resolution tensors")
        # Validate sampler policy directly: RandomSampler for train; SequentialSampler for eval.
        from torch.utils.data import RandomSampler, SequentialSampler
        loader_ok = isinstance(loaders["train"].sampler, RandomSampler) and isinstance(loaders["validation"].sampler, SequentialSampler) and isinstance(loaders["test"].sampler, SequentialSampler)
        expected_persistent = config.num_workers > 0 and config.persistent_workers
        loader_ok = loader_ok and all(loader.num_workers == config.num_workers and loader.pin_memory == torch.cuda.is_available() and loader.persistent_workers == expected_persistent for loader in loaders.values())
        check("DataLoader policies", loader_ok, f"train shuffled only; validation/test sequential; pin_memory follows CUDA; workers={config.num_workers}; persistent_workers={expected_persistent}")

        cuda_ok = torch.cuda.is_available()
        check("PyTorch CUDA available", cuda_ok, f"PyTorch CUDA runtime={torch.version.cuda}")
        if cuda_ok:
            device = torch.device("cuda:0")
            transferred = train_blur.to(device, non_blocking=True)
            target_device = train_sharp.to(device, non_blocking=True)
            torch.cuda.synchronize()
            cuda_ok = transferred.is_cuda and target_device.is_cuda and transferred.shape == target_device.shape
            cuda_detail = f"{torch.cuda.get_device_name(0)}; input and target transferred with shape {tuple(transferred.shape)}"
        else:
            cuda_detail = "CUDA is not available"
        check("GPU batch transfer", cuda_ok, cuda_detail)

        saved = save_visualizations(datasets["train"], config.stage2_dir / "visualizations", count=5)
        check("Sample visualizations saved", len(saved) == min(5, len(datasets["train"])) and all(path.is_file() for path in saved), f"{len(saved)} plots in {config.stage2_dir / 'visualizations'}")
        manifests_ok = config.split_json.is_file() and config.split_csv.is_file()
        check("Split manifests saved", manifests_ok, f"{config.split_json} and {config.split_csv}")
        details.update({
            "cuda": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
            "pytorch_version": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "device_vram_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
            "patch_size": config.patch_size,
            "batch_size": config.batch_size,
        })
    except Exception as exc:
        check("Pipeline execution", False, f"{type(exc).__name__}: {exc}")
        split_info = locals().get("split_info", {"sequence_counts": {}, "pair_totals": {}})

    json_path = config.stage2_dir / "stage2_completion_report.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(config.dataset_root),
        "checks": checks,
        "overall_pass": bool(checks) and all(item["passed"] for item in checks),
        "split_info": split_info,
        "details": details,
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_report(config.stage2_dir / "stage2_completion_report.md", checks, split_info, config, details)
    overall = "PASS" if report["overall_pass"] else "FAIL"
    print(f"\nStage 2 pipeline result: {overall}")
    print(f"Report: {config.stage2_dir / 'stage2_completion_report.md'}")
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
