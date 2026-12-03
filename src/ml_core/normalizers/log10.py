from __future__ import annotations

import torch

from ml_core.normalizers.base import Normalizer


class Log10(Normalizer):
    """``log10(x + offset)`` and inverse ``10**y - offset`` for positive multi-scale targets."""

    def __init__(self, channels: int | None = None, offset: float = 0.0):
        super().__init__()
        self.offset = offset

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        shifted = x + self.offset
        if (shifted <= 0).any():
            raise ValueError(
                f"Log10 requires x + offset > 0 (offset={self.offset:g}, min x={x.min().item():.6g})."
            )
        return torch.log10(shifted)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.pow(10.0, x) - self.offset

    def describe(self) -> str:
        return f"Log10(offset={self.offset:g})" if self.offset else "Log10"
