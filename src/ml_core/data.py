"""Unified LightningDataModule supporting standard train/val/test splits AND K-fold CV."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import lightning as L
import pandas as pd
from hydra.utils import get_class, instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, DistributedSampler


def _to_plain(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, DictConfig):
        return OmegaConf.to_container(obj, resolve=True)  # type: ignore[return-value]
    return dict(obj)


class SplitDataModule(L.LightningDataModule):
    """Manifest-CSV LightningDataModule supporting two split schemes:

    1. **Standard split** (``k_folds: null``): reads ``split_col`` (default ``"split"``)
       with values ``"train"``, ``"val"``, ``"test"``.
    2. **K-fold CV** (``k_folds: K`` and ``fold: 0..K-1``): reads ``fold_col`` (default
       ``"fold"``) where ``fold`` = test, ``(fold + 1) % K`` = val, remaining = train.

    If ``group_col`` is configured, strictly asserts zero group overlap across splits.
    Datasets return raw (unnormalized) tensors; normalization lives in ``LitModule``.
    """

    def __init__(
        self,
        data_cfg: DictConfig | dict[str, Any],
        fold: int | None = None,
        seed: int = 42,
    ):
        super().__init__()
        self.data_cfg = (
            OmegaConf.create(data_cfg) if not isinstance(data_cfg, DictConfig) else data_cfg
        )
        self.seed = int(seed)
        self.k_folds: int | None = (
            int(self.data_cfg.k_folds) if self.data_cfg.get("k_folds") is not None else None
        )
        self.fold: int | None = int(fold) if fold is not None else None
        self.val_fold: int | None = None

        csv_path = Path(str(self.data_cfg.csv)).expanduser()
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Dataset manifest CSV not found: {csv_path}. "
                "Generate or prepare your dataset first (and verify ML_DATA_ROOT)."
            )
        df = pd.read_csv(csv_path, quotechar='"', sep=",")

        if self.k_folds is not None:
            if self.fold is None or not (0 <= self.fold < self.k_folds):
                raise ValueError(
                    f"K-fold mode (k_folds={self.k_folds}) requires 0 <= fold < {self.k_folds}, got {self.fold}."
                )
            fold_col = str(self.data_cfg.get("fold_col", "fold"))
            df = df[df[fold_col].notna()].reset_index(drop=True)
            folds = df[fold_col]
            self.val_fold = (self.fold + 1) % self.k_folds
            self.train_df = df[(folds != self.fold) & (folds != self.val_fold)].reset_index(
                drop=True
            )
            self.val_df = df[folds == self.val_fold].reset_index(drop=True)
            self.test_df = df[folds == self.fold].reset_index(drop=True)
            label = f"Fold {self.fold} (val {self.val_fold})"
        else:
            split_col = str(self.data_cfg.get("split_col", "split"))
            if split_col not in df.columns:
                raise ValueError(
                    f"Standard split mode expects column '{split_col}' in {csv_path}. "
                    "Set data.split_col or set data.k_folds for K-fold CV."
                )
            df = df[df[split_col].notna()].reset_index(drop=True)
            splits = df[split_col].astype(str).str.lower()
            self.train_df = df[splits == "train"].reset_index(drop=True)
            self.val_df = df[splits.isin(["val", "validation"])].reset_index(drop=True)
            self.test_df = df[splits == "test"].reset_index(drop=True)
            label = "Standard split"

        self._check_no_leakage()

        self.train_dataset = self._make_dataset(self.train_df, train=True)
        self.val_dataset = self._make_dataset(self.val_df, train=False, augment=False)
        self.test_dataset = self._make_dataset(self.test_df, train=False, augment=False)

        logger.info(
            f"{label} -> Train: {len(self.train_dataset)} | "
            f"Val: {len(self.val_dataset)} | Test: {len(self.test_dataset)}"
        )

    def _check_no_leakage(self) -> None:
        group_col = self.data_cfg.get("group_col")
        if not group_col:
            return
        if group_col not in self.train_df.columns:
            # A typo here used to disable the check silently.
            raise ValueError(
                f"data.group_col='{group_col}' is not a column of the manifest "
                f"(columns: {list(self.train_df.columns)})."
            )
        train_g = set(self.train_df[group_col])
        val_g = set(self.val_df[group_col])
        test_g = set(self.test_df[group_col])
        overlap = (train_g & val_g) | (train_g & test_g) | (val_g & test_g)
        if overlap:
            raise ValueError(
                f"Data leakage detected on group_col='{group_col}': "
                f"{len(overlap)} overlapping groups across train/val/test."
            )

    def _make_dataset(self, df: pd.DataFrame, train: bool, augment: bool | None = None):
        ds_cfg = self.data_cfg.dataset
        ds_cls = get_class(ds_cfg._target_)
        sig = inspect.signature(ds_cls.__init__)
        kwargs: dict[str, Any] = {"df": df.reset_index(drop=True)}
        if "train" in sig.parameters:
            kwargs["train"] = train
        if augment is not None and "augment" in sig.parameters:
            kwargs["augment"] = augment
        return instantiate(ds_cfg, **kwargs)

    def channels(self) -> tuple[int, int]:
        """Infer (in_channels, out_channels) from sample 0; 0-D scalar counts as 1."""
        x, y = self.train_dataset[0]
        return (x.shape[0] if x.ndim else 1), (y.shape[0] if y.ndim else 1)

    def _dataloader(self, dataset, train: bool) -> DataLoader:
        loader = _to_plain(self.data_cfg.get("loader"))
        shuffle = bool(loader.pop("shuffle", True)) and train
        sampler_cfg = self.data_cfg.get("sampler")

        rank, world_size = (
            (self.trainer.global_rank, self.trainer.world_size) if self.trainer else (0, 1)
        )

        if sampler_cfg:
            sampler = instantiate(
                sampler_cfg,
                dataset=dataset,
                shuffle=bool(sampler_cfg.get("shuffle", shuffle)) and train,
                num_replicas=world_size,
                rank=rank,
                seed=self.seed,
            )
        elif world_size > 1:
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=shuffle,
                seed=self.seed,
            )
        else:
            sampler = None

        return DataLoader(
            dataset,
            sampler=sampler,
            shuffle=shuffle if sampler is None else False,
            **loader,
        )

    def train_dataloader(self) -> DataLoader:
        return self._dataloader(self.train_dataset, train=True)

    def val_dataloader(self) -> DataLoader:
        return self._dataloader(self.val_dataset, train=False)

    def test_dataloader(self) -> DataLoader:
        return self._dataloader(self.test_dataset, train=False)

    def eval_dataset(self, split: str):
        if split == "train":
            return self._make_dataset(self.train_df, train=True, augment=False)
        return {"val": self.val_dataset, "test": self.test_dataset}[split]

    def stats_dataloader(self) -> DataLoader:
        dataset = self.eval_dataset("train")
        loader = _to_plain(self.data_cfg.get("loader"))
        loader["persistent_workers"] = False
        loader.pop("shuffle", None)
        return DataLoader(dataset, shuffle=False, **loader)
