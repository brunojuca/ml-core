"""Collect code, dataset, environment, and cluster provenance on rank 0."""

from __future__ import annotations

import hashlib
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from ml_core.paths import RunPaths
from ml_core.utils import write_json


def _collect_hydra_choices(cfg: DictConfig) -> dict[str, str]:
    """Extract clean Hydra config-group choices (e.g. model, case, data, experiment)."""
    hydra_node = cfg.get("hydra") if "hydra" in cfg else None
    if hydra_node is None and HydraConfig.initialized():
        hydra_node = HydraConfig.get()
    if hydra_node is None:
        return {}
    try:
        raw_choices = hydra_node.runtime.choices or {}
    except Exception:
        return {}
    skip = {"paths", "cluster", "metrics"}
    out: dict[str, str] = {}
    for k, v in raw_choices.items():
        ks = str(k)
        if ks.startswith("hydra") or ks in skip or v is None:
            continue
        out[ks] = str(v)
    return out


def _git_cmd(args: list[str], cwd: Path | None = None) -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", *args],
                cwd=str(cwd) if cwd else None,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            or None
        )
    except Exception:
        return None


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def collect_run_metadata(cfg: DictConfig) -> tuple[dict[str, Any], str | None]:
    """Return ``(metadata_dict, git_diff_text_or_none)``."""
    cwd = Path.cwd()
    git_sha = _git_cmd(["rev-parse", "HEAD"], cwd)
    git_branch = _git_cmd(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
    git_status = _git_cmd(["status", "--porcelain"], cwd)
    git_dirty = bool(git_status)
    git_diff = _git_cmd(["diff", "HEAD"], cwd) if git_dirty else None

    csv_path = (
        Path(str(cfg.data.csv)).expanduser() if cfg.get("data") and cfg.data.get("csv") else None
    )
    csv_sha = sha256_file(csv_path) if csv_path else None

    cluster_cfg = cfg.get("cluster")
    cluster_name = (
        str(cluster_cfg.get("name", "local"))
        if cluster_cfg is not None and hasattr(cluster_cfg, "get")
        else os.environ.get("ML_CLUSTER", "local")
    )

    meta: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": str(cfg.get("project", cwd.name)),
        "experiment": str(cfg.get("experiment", "default")),
        "run_id": str(cfg.get("run_id", cfg.get("run", "unnamed"))),
        "cluster": cluster_name,
        "hostname": socket.gethostname(),
        "choices": _collect_hydra_choices(cfg),
        "git": {
            "commit": git_sha,
            "branch": git_branch,
            "dirty": git_dirty,
        },
        "dataset": {
            "csv": str(csv_path) if csv_path else None,
            "csv_sha256": csv_sha,
        },
        "slurm": {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "partition": os.environ.get("SLURM_JOB_PARTITION"),
            "nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        },
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "hip": getattr(torch.version, "hip", None),
            "container": os.environ.get("SINGULARITY_NAME") or os.environ.get("APPTAINER_NAME"),
        },
    }
    return meta, git_diff


def write_run_metadata(
    paths: RunPaths,
    metadata: dict[str, Any],
    git_diff: str | None,
    fold: int | None = None,
) -> None:
    write_json(paths.metadata(fold), metadata)
    if git_diff:
        paths.git_diff(fold).write_text(git_diff, encoding="utf-8")
