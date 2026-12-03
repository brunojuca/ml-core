from __future__ import annotations

from typing import Any

import torch
from hydra.utils import instantiate
from torch import nn

from ml_core.normalizers.base import Normalizer


class PerChannel(Normalizer):
    """Apply an independent normalizer (or ``None`` for identity) to each channel."""

    def __init__(self, channels: int, normalizers: list[Any]):
        super().__init__()
        if len(normalizers) != channels:
            raise ValueError(
                f"PerChannel received {len(normalizers)} normalizers for {channels} channels."
            )
        self.norms = nn.ModuleList(self._build(spec) for spec in normalizers)

    @staticmethod
    def _build(spec: Any) -> Normalizer:
        if spec is None:
            return Normalizer()
        if isinstance(spec, Normalizer):
            return spec
        return instantiate(spec, channels=1)

    def _split(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.ndim < 2 or x.shape[1] != len(self.norms):
            raise ValueError(
                f"PerChannel expects shape (B, {len(self.norms)}, ...), got {tuple(x.shape)}."
            )
        return list(x.split(1, dim=1))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [n.normalize(c) for n, c in zip(self.norms, self._split(x), strict=True)], dim=1
        )

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [n.denormalize(c) for n, c in zip(self.norms, self._split(x), strict=True)], dim=1
        )

    def needs_fit(self) -> bool:
        return any(n.needs_fit() for n in self.norms)

    def update(self, x: torch.Tensor) -> None:
        for n, c in zip(self.norms, self._split(x), strict=True):
            if n.needs_fit():
                n.update(c)

    def finalize(self) -> None:
        for n in self.norms:
            if n.needs_fit():
                n.finalize()

    def describe(self) -> str:
        return f"PerChannel({', '.join(n.describe() for n in self.norms)})"
