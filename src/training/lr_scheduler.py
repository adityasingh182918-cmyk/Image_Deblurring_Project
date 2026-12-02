"""Step-based cosine scheduler with continuous schedule extension support."""

from __future__ import annotations

import math
from typing import Any


class ExtendableCosineScheduler:
    """Cosine decay per optimizer update; extension preserves the current LR exactly."""

    def __init__(self, optimizer, total_steps: int, min_lr: float = 1e-7) -> None:
        if total_steps < 1 or min_lr < 0:
            raise ValueError("total_steps must be positive and min_lr nonnegative")
        self.optimizer = optimizer
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        if any(min_lr > lr for lr in self.base_lrs):
            raise ValueError("min_lr cannot exceed an optimizer group's initial lr")
        self.min_lr = float(min_lr)
        self.total_steps = int(total_steps)
        self.step_count = 0
        self.phase_start_step = 0
        self.phase_end_step = self.total_steps
        self.phase_start_lrs = list(self.base_lrs)
        self._apply(self.base_lrs)

    def _apply(self, lrs: list[float]) -> None:
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = max(self.min_lr, float(lr))

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def step(self) -> None:
        if self.step_count >= self.total_steps:
            return
        self.step_count += 1
        span = max(1, self.phase_end_step - self.phase_start_step)
        progress = min(1.0, max(0.0, (self.step_count-self.phase_start_step)/span))
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        lrs = [self.min_lr + (start-self.min_lr)*factor for start in self.phase_start_lrs]
        self._apply(lrs)

    def extend(self, new_total_steps: int) -> None:
        new_total_steps = int(new_total_steps)
        if new_total_steps <= self.total_steps or new_total_steps <= self.step_count:
            raise ValueError("Extension must increase total_steps beyond the current schedule")
        current = self.get_last_lr()
        self.phase_start_step = self.step_count
        self.phase_end_step = new_total_steps
        self.phase_start_lrs = current
        self.total_steps = new_total_steps

    def state_dict(self) -> dict[str, Any]:
        return {"base_lrs":self.base_lrs,"min_lr":self.min_lr,"total_steps":self.total_steps,
                "step_count":self.step_count,"phase_start_step":self.phase_start_step,
                "phase_end_step":self.phase_end_step,"phase_start_lrs":self.phase_start_lrs}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.base_lrs=list(state["base_lrs"]); self.min_lr=float(state["min_lr"])
        self.total_steps=int(state["total_steps"]); self.step_count=int(state["step_count"])
        self.phase_start_step=int(state["phase_start_step"]); self.phase_end_step=int(state["phase_end_step"])
        self.phase_start_lrs=list(state["phase_start_lrs"])
        # Restore LR corresponding to saved progress without advancing.
        if self.step_count == self.phase_start_step:
            lrs=self.phase_start_lrs
        else:
            span=max(1,self.phase_end_step-self.phase_start_step)
            progress=min(1.0,max(0.0,(self.step_count-self.phase_start_step)/span))
            f=0.5*(1+math.cos(math.pi*progress))
            lrs=[self.min_lr+(start-self.min_lr)*f for start in self.phase_start_lrs]
        self._apply(lrs)
