"""Environment-aware paths and minimal on-disk run bundle layout.

All run outputs live outside Git under ``$ML_RUNS_DIR/<experiment>/<run_id>/``:

Single-split run (``data.k_folds: null``):
    <run_dir>/
        config.yaml               resolved Hydra config (OmegaConf)
        run_metadata.json         git SHA/dirty, dataset SHA-256, hardware, model size, fit time
        git_diff.patch            uncommitted diff if repo was dirty
        best.ckpt, last.ckpt      Lightning checkpoints (include normalizer buffers)
        metrics.csv               Lightning CSVLogger output (preserved across auto-resumes)
        system_metrics.csv        rank-0 GPU/VRAM/CPU/RAM samples
        eval_metrics.json         post-hoc split metrics written by ml-eval
        eval_info.json            what the last ml-eval computed, with which code (provenance)
        per_sample_<split>.csv    per-sample predictions/errors from ml-eval

Baseline run (``kind: baseline`` in config.yaml): config.yaml, run_metadata.json and
eval_metrics.json written by a training-free baseline. ml-eval skips it; ml-sync ingests it
like any other run, so the baseline sits next to the models in MLflow.

K-fold CV run (``data.k_folds: K``):
    <run_dir>/
        config.yaml
        eval_info.json
        fold_<k>/                 run_metadata.json, git_diff.patch, best.ckpt, last.ckpt,
                                  metrics.csv, system_metrics.csv, eval_metrics.json,
                                  per_sample_<split>.csv
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def resolve_data_dir(default: Path | str = "data") -> Path:
    return Path(os.environ.get("ML_DATA_ROOT") or default).expanduser().resolve()


def resolve_runs_dir(default: Path | str = "runs") -> Path:
    return Path(os.environ.get("ML_RUNS_DIR") or default).expanduser().resolve()


def resolve_hub_dir(default: Path | str | None = None) -> Path:
    if env := os.environ.get("ML_HUB_DIR"):
        return Path(env).expanduser().resolve()
    if default is not None:
        return Path(default).expanduser().resolve()
    return (Path.home() / ".ml-hub").resolve()


def resolve_tracking_uri(tracking_uri: str | None = None) -> str:
    if tracking_uri:
        return tracking_uri
    if env := os.environ.get("MLFLOW_TRACKING_URI"):
        return env
    hub_dir = resolve_hub_dir()
    hub_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(hub_dir / 'mlflow.db').resolve()}"


def resolve_run_suffix(run_suffix: str | None = None) -> str:
    """Resolve a suffix shared across DDP ranks and Slurm array tasks."""
    if run_suffix:
        return str(run_suffix)
    if env_suffix := os.environ.get("ML_RUN_SUFFIX"):
        return env_suffix
    slurm_id = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    if slurm_id and os.environ.get("SLURM_JOB_NAME") != "interactive":
        return f"slurm{slurm_id}"
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


@dataclass(frozen=True)
class RunPaths:
    """Structured accessor for a single run bundle (supports single-split or K-fold)."""

    root: Path

    @classmethod
    def for_run(cls, runs_dir: Path | str, experiment: str, run_id: str) -> RunPaths:
        return cls(Path(runs_dir).expanduser().resolve() / experiment / run_id)

    @property
    def config(self) -> Path:
        return self.root / "config.yaml"

    def unit_dir(self, fold: int | None = None) -> Path:
        return self.root if fold is None else self.root / f"fold_{fold}"

    def metadata(self, fold: int | None = None) -> Path:
        return self.unit_dir(fold) / "run_metadata.json"

    def git_diff(self, fold: int | None = None) -> Path:
        return self.unit_dir(fold) / "git_diff.patch"

    def checkpoint(self, fold: int | None = None) -> Path:
        return self.unit_dir(fold) / "best.ckpt"

    def last_checkpoint(self, fold: int | None = None) -> Path:
        return self.unit_dir(fold) / "last.ckpt"

    def training_log(self, fold: int | None = None) -> Path:
        return self.unit_dir(fold) / "metrics.csv"

    def system_metrics(self, fold: int | None = None) -> Path:
        return self.unit_dir(fold) / "system_metrics.csv"

    def eval_metrics(self, fold: int | None = None) -> Path:
        return self.unit_dir(fold) / "eval_metrics.json"

    @property
    def eval_info(self) -> Path:
        return self.root / "eval_info.json"

    def per_sample(self, split: str, fold: int | None = None) -> Path:
        return self.unit_dir(fold) / f"per_sample_{split}.csv"

    def per_group(self, split: str, fold: int | None = None) -> Path:
        return self.unit_dir(fold) / f"per_group_{split}.csv"
