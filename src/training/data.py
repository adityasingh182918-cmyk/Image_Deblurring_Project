"""Train/validation loaders sourced only from the persisted sequence manifest."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.dataset import GoProDeblurDataset
from src.data.transforms import PairedImageTransform
from .config import ROOT, TrainingConfig


def build_train_validation_loaders(config: TrainingConfig):
    values=config.values
    manifest=json.loads((ROOT/values["split_manifest"]).read_text(encoding="utf-8"))
    dataset_root=ROOT/values["dataset_root"]
    train=GoProDeblurDataset(dataset_root,"train",manifest[values["train_split_key"]],
                             PairedImageTransform(values["patch_size"],augment=True))
    validation=GoProDeblurDataset(dataset_root,"train",manifest[values["validation_split_key"]],
                                  PairedImageTransform(None,augment=False))
    generator=torch.Generator().manual_seed(int(values["seed"]))
    common={"num_workers":int(values["num_workers"]),"pin_memory":bool(values["pin_memory"]),
            "persistent_workers":bool(values["persistent_workers"] and values["num_workers"]>0),"drop_last":False}
    train_loader=DataLoader(train,batch_size=int(values["batch_size"]),shuffle=True,generator=generator,**common)
    val_loader=DataLoader(validation,batch_size=int(values["validation"]["batch_size"]),shuffle=False,
                          num_workers=int(values["num_workers"]),pin_memory=bool(values["pin_memory"]),drop_last=False)
    return train_loader,val_loader,generator
