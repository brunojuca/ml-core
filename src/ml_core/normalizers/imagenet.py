from __future__ import annotations

import torch

from ml_core.normalizers.standardize import Standardize

RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


class ImageNet(Standardize):
    """Fixed ImageNet statistics scaled by ``max_value`` (supports 3-channel RGB or gray/multi-channel)."""

    def __init__(self, channels: int = 3, max_value: float = 1.0):
        mean, std = torch.tensor(RGB_MEAN), torch.tensor(RGB_STD)
        if channels != 3:
            mean, std = mean.mean(), std.mean()
        super().__init__(channels=channels, mean=mean * max_value, std=std * max_value)
        self.max_value = max_value

    def describe(self) -> str:
        return f"ImageNet(max={self.max_value:g})"
