"""Task-agnostic YAML MetricCollection builder and reusable custom torchmetrics."""

from __future__ import annotations

from typing import Any, Literal

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torchmetrics import Metric, MetricCollection
from torchmetrics.image import StructuralSimilarityIndexMeasure


class PooledR2Score(Metric):
    """R^2 = 1 - SS_res / SS_tot pooled across all elements in float64.

    Avoids torchmetrics' R2Score absolute 1e-4 threshold bug on small-magnitude targets.
    """

    full_state_update = False
    higher_is_better = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for name in ("sum_sq_err", "sum_target", "sum_sq_target", "count"):
            self.add_state(
                name, default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum"
            )

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds = preds.detach().to(torch.float64)
        target = target.detach().to(torch.float64)
        self.sum_sq_err += ((target - preds) ** 2).sum()
        self.sum_target += target.sum()
        self.sum_sq_target += (target**2).sum()
        self.count += target.numel()

    def compute(self) -> torch.Tensor:
        ss_tot = self.sum_sq_target - self.sum_target**2 / self.count
        return torch.where(ss_tot > 0, 1.0 - self.sum_sq_err / ss_tot, torch.nan)


class RelativeL2Error(Metric):
    """Relative L2 error ``||pred - true||_2 / ||true||_2`` (optionally on spatial gradients).

    ``reduction="sample"`` (default) averages the per-sample relative L2 error across samples.
    ``reduction="global"`` pools squared errors and squared targets across the full split,
    computing ``sqrt(sum(|pred - true|^2)) / sqrt(sum(|true|^2))`` (equivalently
    ``sqrt(MSE) / rms(true)``).
    """

    full_state_update = False
    higher_is_better = False

    def __init__(
        self,
        gradient: bool = False,
        reduction: Literal["sample", "global"] = "sample",
        eps: float = 1e-12,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if reduction not in ("sample", "global"):
            raise ValueError(f"reduction must be 'sample' or 'global', got {reduction!r}")
        self.gradient = gradient
        self.reduction = reduction
        self.eps = eps
        if reduction == "sample":
            self.add_state(
                "total", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum"
            )
            self.add_state(
                "count", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum"
            )
        else:
            self.add_state(
                "sum_sq_err", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum"
            )
            self.add_state(
                "sum_sq_target",
                default=torch.tensor(0.0, dtype=torch.float64),
                dist_reduce_fx="sum",
            )

    def _field(self, x: torch.Tensor) -> torch.Tensor:
        if self.gradient:
            x = torch.stack(torch.gradient(x, dim=tuple(range(2, x.ndim))), dim=1)
        return x.flatten(1)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds_f = self._field(preds.detach().to(torch.float64))
        target_f = self._field(target.detach().to(torch.float64))
        if self.reduction == "sample":
            err = (preds_f - target_f).norm(dim=1) / target_f.norm(dim=1).clamp_min(self.eps)
            self.total += err.sum()
            self.count += float(err.numel())
        else:
            self.sum_sq_err += ((preds_f - target_f) ** 2).sum()
            self.sum_sq_target += (target_f**2).sum()

    def compute(self) -> torch.Tensor:
        if self.reduction == "sample":
            return (self.total / self.count.clamp_min(1.0)).to(torch.float32)
        return (self.sum_sq_err.sqrt() / self.sum_sq_target.sqrt().clamp_min(self.eps)).to(
            torch.float32
        )


class SampleSSIM(StructuralSimilarityIndexMeasure):
    """SSIM with each sample/channel normalized to [0, 1] by its own target range."""

    def __init__(self, **kwargs):
        super().__init__(data_range=1.0, **kwargs)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds_f = preds.detach().float()
        target_f = target.detach().float()
        dims = tuple(range(2, target_f.ndim))
        low = target_f.amin(dim=dims, keepdim=True)
        scale = (target_f.amax(dim=dims, keepdim=True) - low).clamp_min(1e-12)
        super().update((preds_f - low) / scale, (target_f - low) / scale)


def build_metric_collection(metrics_cfg: DictConfig | dict[str, Any] | None) -> MetricCollection:
    """Build a ``MetricCollection`` from a YAML mapping ``{name: {_target_: ...}}``.

    Also supports a single callable config ``{_target_: ...}`` returning a ``MetricCollection``.
    """
    if not metrics_cfg:
        return MetricCollection({})
    if "_target_" in metrics_cfg:
        return instantiate(metrics_cfg)
    built = {str(name): instantiate(spec) for name, spec in metrics_cfg.items() if spec is not None}
    return MetricCollection(built)


__all__ = [
    "PooledR2Score",
    "RelativeL2Error",
    "SampleSSIM",
    "build_metric_collection",
]
