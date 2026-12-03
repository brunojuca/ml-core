from __future__ import annotations

import torch

from ml_core.normalizers.base import Normalizer


class Standardize(Normalizer):
    """Per-channel z-score: ``(x - mean) / std`` over batch and spatial dims.

    Pass explicit ``mean`` and ``std`` to use fixed stats; otherwise they are fitted on the
    training split before epoch 0.
    """

    mean: torch.Tensor
    std: torch.Tensor
    fitted: torch.Tensor

    def __init__(self, channels: int = 1, mean=None, std=None, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(channels))
        self.register_buffer("std", torch.ones(channels))
        self.register_buffer("fitted", torch.tensor(False))
        if mean is not None and std is not None:
            self._set(mean, std)

        self._count = 0
        self._sum: torch.Tensor | None = None
        self._sum_sq: torch.Tensor | None = None

    @torch.no_grad()
    def _set(self, mean, std) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=self.mean.dtype).expand_as(self.mean))
        std_t = torch.as_tensor(std, dtype=self.std.dtype).expand_as(self.std)
        self.std.copy_(torch.where(std_t.abs() < self.eps, torch.ones_like(std_t), std_t))
        self.fitted.fill_(True)

    @staticmethod
    def _view(stat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError(
                f"Standardize expects batches shaped (B, C, ...), got {tuple(x.shape)}."
            )
        return stat.view(1, -1, *([1] * (x.ndim - 2)))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._view(self.mean, x)) / self._view(self.std, x)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._view(self.std, x) + self._view(self.mean, x)

    def needs_fit(self) -> bool:
        return not bool(self.fitted)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.to(torch.float64).transpose(0, 1).reshape(x.shape[1], -1)
        if self._sum is None:
            self._sum = torch.zeros(flat.shape[0], dtype=torch.float64)
            self._sum_sq = torch.zeros(flat.shape[0], dtype=torch.float64)
        self._sum += flat.sum(dim=1)
        self._sum_sq += (flat * flat).sum(dim=1)
        self._count += flat.shape[1]

    def finalize(self) -> None:
        if self._sum is None or self._sum_sq is None or self._count == 0:
            raise RuntimeError("Standardize.finalize() called before any update() calls.")
        mean = self._sum / self._count
        std = (self._sum_sq / self._count - mean**2).clamp_min(0.0).sqrt()
        self._set(mean, std)
        self._count = 0
        self._sum = None
        self._sum_sq = None
