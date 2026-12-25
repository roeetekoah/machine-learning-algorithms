"""Step size schedules, with the first update at t = 0."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FixedLR:
    base_lr: float

    def lr_step(self, **lr_kwargs) -> float:
        return self.base_lr


@dataclass(frozen=True)
class ExponentialLR(FixedLR):
    decay_rate: float

    def lr_step(self, t: int, **lr_kwargs) -> float:
        return self.base_lr * (self.decay_rate ** t)
