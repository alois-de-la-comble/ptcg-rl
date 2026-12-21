"""Learning rates for cloning and PPO. Only plateau depends on evaluation results."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class ScheduleConfig:
    kind: str = "constant"
    # ReduceLROnPlateau defaults. min_lr is also the floor for cosine.
    factor: float = 0.1
    patience: int = 10
    threshold: float = 1e-4
    threshold_mode: str = "rel"
    cooldown: int = 0
    min_lr: float = 0.0
    eps: float = 1e-8

    def __post_init__(self):
        if self.kind not in ("constant", "cosine", "plateau"):
            raise ValueError("scheduler.kind must be constant, cosine or plateau")
        if self.threshold_mode not in ("abs", "rel"):
            raise ValueError("scheduler.threshold_mode must be abs or rel")
        if not 0 < self.factor < 1:
            raise ValueError("scheduler.factor must be between 0 and 1 (exclusive)")
        for name in ("patience", "cooldown", "threshold", "min_lr", "eps"):
            value = getattr(self, name)
            if value < 0 or not math.isfinite(value):
                raise ValueError(f"scheduler.{name} must be finite and nonnegative")

    def check_rate(self, rate: float):
        if not math.isfinite(rate) or rate <= 0 or self.min_lr > rate:
            raise ValueError("learning_rate must be positive, finite and at least scheduler.min_lr")


class LearningRate:
    """Step cosine after each update, plateau only when a new metric is available."""

    def __init__(self, optimizer, config: ScheduleConfig, steps: int, mode: str):
        self.optimizer = optimizer
        self.config = config
        self.steps = steps
        self.initial = self.rate
        config.check_rate(self.initial)
        self.plateau = None
        if config.kind == "plateau":
            options = asdict(config)
            del options["kind"]
            self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=mode, **options)

    @property
    def rate(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def step(self, completed: int) -> None:
        if self.config.kind == "cosine":
            scale = 0.5 * (1 + math.cos(math.pi * min(completed, self.steps) / self.steps))
            self._set_rate(self.config.min_lr + (self.initial - self.config.min_lr) * scale)

    def observe(self, metric: float) -> None:
        if self.plateau is not None:
            self.plateau.step(metric)

    def _set_rate(self, rate: float):
        for group in self.optimizer.param_groups:
            group["lr"] = rate

    def state_dict(self) -> dict:
        return {
            "initial": self.initial,
            "rate": self.rate,
            "plateau": self.plateau.state_dict() if self.plateau is not None else None,
        }

    def resume(self, completed: int, state: dict | None) -> None:
        # The cosine horizon can be extended by --iterations. Recompute from the absolute step.
        if self.config.kind == "cosine":
            self.step(completed)
        elif self.plateau is not None and state and state["initial"] == self.initial:
            self.plateau.load_state_dict(state["plateau"])
            self._set_rate(state["rate"])
