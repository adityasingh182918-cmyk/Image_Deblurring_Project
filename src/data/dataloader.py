"""DataLoader assembly for patch-based train and full-resolution eval."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from .config import DataConfig
from .dataset import GoProDeblurDataset
from .splits import create_sequence_splits
from .transforms import PairedImageTransform


def create_datasets(config: DataConfig, split_info: dict[str, Any] | None = None) -> dict[str, GoProDeblurDataset]:
    split_info = split_info or create_sequence_splits(
        config.dataset_root, validation_fraction=config.validation_fraction, seed=config.seed
    )
    return {
        "train": GoProDeblurDataset(
            config.dataset_root,
            "train",
            split_info["training_sequences"],
            PairedImageTransform(patch_size=config.patch_size, augment=True),
        ),
        "validation": GoProDeblurDataset(
            config.dataset_root,
            "train",
            split_info["validation_sequences"],
            PairedImageTransform(patch_size=None, augment=False),
        ),
        "test": GoProDeblurDataset(
            config.dataset_root,
            "test",
            split_info["official_test_sequences"],
            PairedImageTransform(patch_size=None, augment=False),
        ),
    }


def create_dataloaders(
    config: DataConfig,
    datasets: dict[str, GoProDeblurDataset] | None = None,
) -> dict[str, DataLoader]:
    datasets = datasets or create_datasets(config)
    pin_memory = torch.cuda.is_available() if config.pin_memory is None else config.pin_memory
    persistent = config.num_workers > 0 and config.persistent_workers
    return {
        name: DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=(name == "train"),
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
            drop_last=False,
        )
        for name, dataset in datasets.items()
    }
