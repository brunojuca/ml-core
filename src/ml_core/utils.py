"""Minimal atomic I/O, distributed rank helper, and training-log utilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import DictConfig, OmegaConf


def is_global_zero_env() -> bool:
    """Detect global rank 0 from environment variables even before Lightning initializes DDP."""
    for var in ("RANK", "SLURM_PROCID"):
        val = os.environ.get(var)
        if val is not None and val.isdigit():
            return int(val) == 0
    return True


def write_json(path: Path | str, data: dict[str, Any]) -> None:
    """Atomic JSON write so concurrent readers never observe partial files."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    tmp.replace(target)


def write_yaml(path: Path | str, cfg: DictConfig) -> None:
    """Atomic resolved YAML write (safe across multi-rank srun launches)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = OmegaConf.create({k: cfg[k] for k in cfg if k != "hydra"}) if "hydra" in cfg else cfg
    tmp = target.with_suffix(f".tmp.{os.getpid()}")
    OmegaConf.save(clean, tmp, resolve=True)
    tmp.replace(target)


def extract_best_metrics_from_csv(
    csv_path: Path | str,
    monitor: str = "val_loss",
    mode: str = "min",
) -> tuple[int | None, dict[str, float]]:
    """Return ``(best_epoch, metrics_at_best_epoch)`` from Lightning's ``metrics.csv``."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return None, {}
    df = pd.read_csv(csv_path)
    if monitor not in df.columns or df[monitor].isna().all():
        return None, {}

    best_idx = df[monitor].idxmax() if mode == "max" else df[monitor].idxmin()
    best_epoch_val = df.loc[best_idx, "epoch"]
    best_epoch = int(best_epoch_val) if pd.notna(best_epoch_val) else None
    epoch_df = df[df["epoch"] == best_epoch_val]

    extracted: dict[str, float] = {}
    for col in epoch_df.columns:
        if col.startswith(("val_", "train_")):
            valid = epoch_df[col].dropna()
            if not valid.empty:
                extracted[col] = float(valid.iloc[-1])
    return best_epoch, extracted
