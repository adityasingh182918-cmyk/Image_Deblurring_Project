"""Configurable paths and loader defaults for Stage 2 data preparation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataConfig:
    project_root: Path = PROJECT_ROOT
    dataset_root: Path | None = None
    patch_size: int = 256
    batch_size: int = 4
    num_workers: int = 0
    seed: int = 42
    validation_fraction: float = 0.20
    pin_memory: bool | None = None
    persistent_workers: bool = True

    def __post_init__(self) -> None:
        project_root = Path(self.project_root).expanduser().resolve()
        configured_root = self.dataset_root or os.environ.get("GOPRO_DATASET_ROOT")
        dataset_root = Path(configured_root).expanduser() if configured_root else project_root / "GOPRO_Large"
        if not dataset_root.is_absolute():
            dataset_root = project_root / dataset_root
        object.__setattr__(self, "project_root", project_root)
        object.__setattr__(self, "dataset_root", dataset_root.resolve())
        if self.patch_size < 1:
            raise ValueError("patch_size must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1")

    @property
    def train_root(self) -> Path:
        return self.dataset_root / "train"

    @property
    def official_test_root(self) -> Path:
        return self.dataset_root / "test"

    @property
    def split_dir(self) -> Path:
        return self.project_root / "data" / "splits"

    @property
    def split_json(self) -> Path:
        return self.split_dir / "sequence_splits.json"

    @property
    def split_csv(self) -> Path:
        return self.split_dir / "sequence_splits.csv"

    @property
    def stage2_dir(self) -> Path:
        return self.project_root / "results" / "stage2"
