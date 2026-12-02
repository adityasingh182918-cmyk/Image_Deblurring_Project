"""Atomic epoch-boundary checkpoint save/resume including optimizer and RNG state."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


def capture_rng_state(loader_generator: torch.Generator | None=None) -> dict:
    state={"python":random.getstate(),"numpy":np.random.get_state(),"torch_cpu":torch.get_rng_state()}
    if torch.cuda.is_available(): state["torch_cuda"]=torch.cuda.get_rng_state_all()
    if loader_generator is not None: state["loader_generator"]=loader_generator.get_state()
    return state


def restore_rng_state(state: dict, loader_generator: torch.Generator | None=None) -> None:
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    # Checkpoints may be loaded with map_location='cuda' for model/optimizer
    # tensors. RNG APIs require the CPU generator state to remain a CPU ByteTensor.
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["torch_cuda"]])
    if loader_generator is not None and state.get("loader_generator") is not None:
        loader_generator.set_state(state["loader_generator"].cpu())


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, global_step: int,
                    best_validation_psnr: float, config: dict, lr_history: list[dict],
                    loader_generator: torch.Generator | None=None) -> None:
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    payload={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
        "epoch":int(epoch),"global_step":int(global_step),"best_validation_psnr":float(best_validation_psnr),
        "config":config,"lr_history":lr_history,"rng_state":capture_rng_state(loader_generator)}
    temp=path.with_suffix(path.suffix+".tmp")
    torch.save(payload,temp); temp.replace(path)


def load_checkpoint(path: Path, model, optimizer, scheduler, device="cpu", loader_generator=None,
                    expected_total_steps: int | None=None, allow_schedule_extension: bool=False) -> dict:
    payload=torch.load(Path(path),map_location=device,weights_only=False)
    model.load_state_dict(payload["model"],strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    if expected_total_steps is not None and expected_total_steps != scheduler.total_steps:
        if not allow_schedule_extension or expected_total_steps < scheduler.total_steps:
            raise ValueError(f"Checkpoint schedule has {scheduler.total_steps} steps; requested {expected_total_steps}. "
                             "Explicit extension is required to continue with a longer budget.")
        scheduler.extend(expected_total_steps)
    restore_rng_state(payload["rng_state"],loader_generator)
    return {k:payload[k] for k in ("epoch","global_step","best_validation_psnr","config","lr_history")}
