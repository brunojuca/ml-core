"""Generic Hydra-instantiated LightningModule with encapsulated normalizers and YAML metrics."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import lightning as L
import torch
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from ml_core.metrics import build_metric_collection
from ml_core.normalizers import NormalizedModel, Normalizer
from ml_core.utils import is_global_zero_env


def _build_normalizer(norm_cfg: DictConfig | dict[str, Any] | None, channels: int) -> Normalizer:
    if norm_cfg is None:
        return Normalizer()
    return instantiate(norm_cfg, channels=channels)


class LitModule(L.LightningModule):
    """Wraps any Hydra-instantiated backbone between input/output normalizers.

    - Loss is computed on normalized targets.
    - Metrics are built from YAML (`{name: {_target_: ...}}`), computed in raw physical units
      (or in normalized units with ``metrics_space: normalized``), and synchronized across DDP
      ranks.
    - Full resolved config is saved inside checkpoints for self-contained post-hoc evaluation.
    """

    def __init__(self, cfg: DictConfig | dict[str, Any], in_channels: int, out_channels: int):
        super().__init__()
        self.cfg: DictConfig = OmegaConf.create(cfg) if not isinstance(cfg, DictConfig) else cfg
        clean_cfg = OmegaConf.create({k: self.cfg[k] for k in self.cfg if k != "hydra"})
        plain_cfg = OmegaConf.to_container(clean_cfg, resolve=True)
        self.save_hyperparameters(
            {
                "cfg": plain_cfg,
                "in_channels": int(in_channels),
                "out_channels": int(out_channels),
            }
        )

        backbone = instantiate(self.cfg.model, _convert_="all")
        norm_cfg = self.cfg.get("normalization") or {}
        input_norm = _build_normalizer(norm_cfg.get("input"), in_channels)
        output_norm = _build_normalizer(norm_cfg.get("output"), out_channels)
        self.model = NormalizedModel(backbone, input_norm, output_norm)

        self.loss_fn = instantiate(self.cfg.criterion)

        self.metrics_normalized = str(self.cfg.get("metrics_space", "physical")) == "normalized"
        metrics = build_metric_collection(self.cfg.get("metrics"))
        self.train_metrics = metrics.clone(prefix="train_")
        self.val_metrics = metrics.clone(prefix="val_")
        self.test_metrics = metrics.clone(prefix="test_")

    def load_state_dict(self, state_dict, *args, **kwargs):
        version_info = getattr(state_dict, "_metadata", None)
        cleaned = OrderedDict((k, v) for k, v in state_dict.items() if k != "_metadata")
        if version_info is not None:
            cleaned._metadata = version_info  # type: ignore[attr-defined]
        return super().load_state_dict(cleaned, *args, **kwargs)

    def load_base_model(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded base model {path}. Missing: {missing} | Unexpected: {unexpected}")

    @torch.no_grad()
    def fit_normalizers(self, loader) -> None:
        norms = (self.model.input_norm, self.model.output_norm)
        pending = [(i, norm) for i, norm in enumerate(norms) if norm.needs_fit()]
        if not pending:
            return
        is_zero = is_global_zero_env() and (self._trainer is None or self.global_rank == 0)
        for batch in tqdm(loader, desc="Fitting normalizers", disable=not is_zero):
            for idx, norm in pending:
                norm.update(batch[idx])
        for _, norm in pending:
            norm.finalize()
            if is_zero:
                stats = {k: v.tolist() for k, v in norm.state_dict().items()}
                logger.info(f"Fitted {type(norm).__name__}: {stats}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _common_step(self, batch, phase: str) -> torch.Tensor:
        x, y = batch
        y_pred_norm = self.model(x, denormalize=False)
        y_norm = self.model.output_norm.normalize(y)
        loss = self.loss_fn(y_pred_norm, y_norm)

        self.log(
            f"{phase}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=x.shape[0],
        )
        metrics = getattr(self, f"{phase}_metrics")
        if len(metrics) > 0:
            if self.metrics_normalized:
                metrics.update(y_pred_norm.detach(), y_norm)
            else:
                metrics.update(self.model.output_norm.denormalize(y_pred_norm.detach()), y)
            self.log_dict(metrics, on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._common_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._common_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._common_step(batch, "test")

    def predict_step(self, batch, batch_idx):
        x, _ = batch
        return self(x)

    def configure_optimizers(self):
        optimizer = instantiate(self.cfg.optimizer, params=self.model.parameters())
        scheduler_cfg = self.cfg.get("scheduler")
        if not scheduler_cfg:
            return optimizer
        sched_dict = (
            OmegaConf.to_container(scheduler_cfg, resolve=True)
            if isinstance(scheduler_cfg, DictConfig)
            else dict(scheduler_cfg)
        )
        assert isinstance(sched_dict, dict)
        interval = str(sched_dict.pop("interval", "epoch"))
        frequency = int(sched_dict.pop("frequency", 1))
        monitor = str(sched_dict.pop("monitor", self.cfg.get("monitor", "val_loss")))
        scheduler = instantiate(sched_dict, optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": interval,
                "frequency": frequency,
                "monitor": monitor,
            },
        }
