"""Deterministic sequence-level train/validation split utilities."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _image_map(folder: Path) -> dict[str, list[Path]]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Required image directory is missing: {folder}")
    mapping: dict[str, list[Path]] = {}
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            mapping.setdefault(path.stem.casefold(), []).append(path)
    return mapping


def count_sequence_pairs(dataset_root: Path, split: str, sequence: str) -> int:
    sequence_root = dataset_root / split / sequence
    blur = _image_map(sequence_root / "blur")
    sharp = _image_map(sequence_root / "sharp")
    duplicate = {stem for stem, files in (*blur.items(), *sharp.items()) if len(files) != 1}
    if duplicate:
        raise ValueError(f"Duplicate image stems in {split}/{sequence}: {sorted(duplicate)}")
    missing_sharp = sorted(blur.keys() - sharp.keys())
    missing_blur = sorted(sharp.keys() - blur.keys())
    if missing_sharp or missing_blur:
        raise ValueError(
            f"Unpaired files in {split}/{sequence}; missing sharp={missing_sharp[:10]}, "
            f"missing blur={missing_blur[:10]}"
        )
    return len(blur)


def create_sequence_splits(
    dataset_root: Path,
    validation_fraction: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    dataset_root = Path(dataset_root).resolve()
    train_root, test_root = dataset_root / "train", dataset_root / "test"
    if not train_root.is_dir() or not test_root.is_dir():
        raise FileNotFoundError(f"Expected train/ and test/ below dataset root {dataset_root}")
    train_sequences = sorted(p.name for p in train_root.iterdir() if p.is_dir())
    official_test = sorted(p.name for p in test_root.iterdir() if p.is_dir())
    if len(train_sequences) < 2 or not official_test:
        raise ValueError("Need at least two train sequences and one official test sequence")
    val_count = max(1, min(len(train_sequences) - 1, round(len(train_sequences) * validation_fraction)))
    shuffled = train_sequences.copy()
    random.Random(seed).shuffle(shuffled)
    validation = sorted(shuffled[:val_count])
    train = sorted(shuffled[val_count:])
    # Count exact pairs while preparing the manifest, without opening or changing image contents.
    counts = {
        "train": {name: count_sequence_pairs(dataset_root, "train", name) for name in train},
        "validation": {name: count_sequence_pairs(dataset_root, "train", name) for name in validation},
        "test": {name: count_sequence_pairs(dataset_root, "test", name) for name in official_test},
    }
    all_sets = [set(train), set(validation), set(official_test)]
    if all_sets[0] & all_sets[1] or all_sets[0] & all_sets[2] or all_sets[1] & all_sets[2]:
        raise RuntimeError("Sequence leakage detected across train, validation, and test")
    return {
        "dataset_root": str(dataset_root),
        "seed": seed,
        "validation_fraction_requested": validation_fraction,
        "training_sequences": train,
        "validation_sequences": validation,
        "official_test_sequences": official_test,
        "pair_counts": counts,
        "sequence_counts": {name: len(values) for name, values in (("train", train), ("validation", validation), ("test", official_test))},
        "pair_totals": {name: sum(value.values()) for name, value in counts.items()},
    }


def save_sequence_splits(split_info: dict[str, Any], json_path: Path, csv_path: Path) -> None:
    json_path, csv_path = Path(json_path), Path(csv_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    rows = []
    for label, key in (("train", "training_sequences"), ("validation", "validation_sequences"), ("test", "official_test_sequences")):
        for sequence in split_info[key]:
            count_split = "test" if label == "test" else label
            rows.append({"split": label, "sequence": sequence, "pair_count": split_info["pair_counts"][count_split][sequence], "seed": split_info["seed"]})
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=("split", "sequence", "pair_count", "seed"))
        writer.writeheader()
        writer.writerows(rows)
