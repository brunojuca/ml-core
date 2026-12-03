from __future__ import annotations

import torch
from torch import nn


class Normalizer(nn.Module):
    """Identity normalizer and base interface for stateful/stateless normalizers.

    State required at inference is stored in registered buffers so it travels inside the
    PyTorch checkpoint alongside the model weights.
    """

    def __init__(self, channels: int | None = None):
        super().__init__()

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def needs_fit(self) -> bool:
        return False

    def update(self, x: torch.Tensor) -> None:
        """Accumulate statistics from one raw (B, C, *spatial) training batch."""

    def finalize(self) -> None:
        """Finalize accumulated statistics into registered buffers."""

    def describe(self) -> str:
        return "Identity" if type(self) is Normalizer else type(self).__name__


class NormalizedModel(nn.Module):
    """Wraps a backbone between input and output normalizers (raw units in and out)."""

    def __init__(self, backbone: nn.Module, input_norm: Normalizer, output_norm: Normalizer):
        super().__init__()
        self.backbone = backbone
        self.input_norm = input_norm
        self.output_norm = output_norm

    def forward(self, x: torch.Tensor, denormalize: bool = True) -> torch.Tensor:
        out = self.backbone(self.input_norm.normalize(x))
        return self.output_norm.denormalize(out) if denormalize else out
