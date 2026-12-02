"""Shared/model-specific training configuration loading and deterministic setup."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIGS = {
    "NAFNet":"nafnet_training.json", "NAFNet-SA":"nafnet_sa_training.json",
    "NAFNet-CA":"nafnet_ca_training.json", "NAFNet-SCA":"nafnet_sca_training.json",
}


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str
    model_config_path: Path
    output_dir: Path
    common_path: Path
    values: dict

    @property
    def training_steps_per_epoch(self) -> int:
        n=int(self.values["training_pairs"]); b=int(self.values["batch_size"])
        return (n+b-1)//b

    @property
    def total_steps(self) -> int:
        return int(self.values["epochs"])*self.training_steps_per_epoch


def load_training_config(model_name: str, training_root: Path | None = None) -> TrainingConfig:
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model {model_name}; choose one of {tuple(MODEL_CONFIGS)}")
    config_root=Path(training_root) if training_root else ROOT/"configs"/"training"
    specific_path=config_root/MODEL_CONFIGS[model_name]
    specific=json.loads(specific_path.read_text(encoding="utf-8"))
    common_path=(ROOT/specific["common_config"]).resolve()
    common=json.loads(common_path.read_text(encoding="utf-8"))
    manifest_path=ROOT/common["split_manifest"]
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    values={**common,"training_pairs":int(manifest["pair_totals"]["train"]),
            "validation_pairs":int(manifest["pair_totals"]["validation"]),
            "training_sequences":manifest[common["train_split_key"]],
            "validation_sequences":manifest[common["validation_split_key"]],
            "model_name":model_name,"model_config":specific["model_config"],
            "optimizer":dict(common["optimizer"]),"loss":dict(common["loss"]),
            "scheduler":dict(common["scheduler"]),"validation":dict(common["validation"]),
            "checkpointing":dict(common["checkpointing"])}
    out=(ROOT/specific["output_dir"]).resolve()
    values["scheduler"]["resolved_total_steps"]=(int(values["epochs"])*
        ((values["training_pairs"]+values["batch_size"]-1)//values["batch_size"]))
    return TrainingConfig(model_name,(ROOT/specific["model_config"]).resolve(),out,common_path,values)


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=bool(deterministic)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
