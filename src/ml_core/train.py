"""Hydra-driven training entrypoint (standard split or K-fold CV, local/DDP/Slurm).

Usage from any project repo containing ``configs/config.yaml``:

    ml-train experiment=santos_smoke
    ml-train experiment=santos_N128 model=sno_psi2
    ml-train -m experiment=santos_N128 model=fno,sno_psi2 cluster=cluster_a
"""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path
from typing import Any, cast

import hydra
import lightning as L
import pandas as pd
import torch
from hydra.utils import instantiate
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from ml_core.callbacks import SystemMetricsCallback
from ml_core.data import SplitDataModule
from ml_core.module import LitModule
from ml_core.paths import RunPaths, resolve_run_suffix, resolve_runs_dir
from ml_core.schema import validate_config
from ml_core.tracking.metadata import collect_run_metadata, write_run_metadata
from ml_core.utils import extract_best_metrics_from_csv, is_global_zero_env, write_yaml


def _resolve_units(cfg: DictConfig) -> list[int | None]:
    """Return ``[None]`` for standard train/val/test split, or fold indices for K-fold CV."""
    k_folds = cfg.data.get("k_folds")
    if k_folds is None:
        return [None]

    folds_cfg = cfg.get("folds")
    if folds_cfg is not None:
        return [int(folds_cfg)] if isinstance(folds_cfg, int) else [int(f) for f in folds_cfg]

    env_fold = os.environ.get("ML_FOLD")
    if env_fold is not None and env_fold != "":
        return [int(env_fold)]

    if cfg.get("use_slurm_array_as_fold", False):
        slurm_task = os.environ.get("SLURM_ARRAY_TASK_ID")
        if slurm_task is not None and slurm_task != "":
            return [int(slurm_task)]

    return list(range(int(k_folds)))


def _deterministic_flag(value: Any) -> bool | str:
    """Map ``trainer.deterministic`` to Lightning's ``True | False | "warn"``."""
    if isinstance(value, str):
        v = value.strip().lower()
        if v == "warn":
            return "warn"
        if v in ("true", "1", "yes"):
            return True
        if v in ("false", "0", "no", ""):
            return False
        raise ValueError(f"trainer.deterministic must be true, false or 'warn', got {value!r}.")
    return bool(value)


def _device_name() -> str | None:
    if not torch.cuda.is_available():
        return None
    try:
        return torch.cuda.get_device_name(0)
    except Exception:
        return "gpu"


def _param_stats(lit_model: LitModule) -> dict[str, Any]:
    params = list(lit_model.model.backbone.parameters())

    def _count(ps) -> int:
        return int(sum(p.numel() * (2 if p.is_complex() else 1) for p in ps))

    return {
        "parameters": _count(params),
        "trainable_parameters": _count(p for p in params if p.requires_grad),
        "size_mb": float(sum(p.numel() * p.element_size() for p in params)) / (2**20),
    }


def _load_prior_csv(csv_path: Path) -> pd.DataFrame | None:
    """Load pre-resume metrics from ``metrics.csv`` and any ``metrics.csv.prior`` crash backup."""
    backup_path = csv_path.with_suffix(".csv.prior")
    dfs: list[pd.DataFrame] = []
    for p in (backup_path, csv_path):
        if p.exists():
            try:
                df = pd.read_csv(p)
                if not df.empty:
                    dfs.append(df)
            except Exception:
                pass
    if not dfs:
        return None
    if len(dfs) == 1:
        return dfs[0]
    first, second = dfs[0], dfs[1]
    if "epoch" in first.columns and "epoch" in second.columns:
        first_new = second["epoch"].dropna().min()
        if pd.notna(first_new):
            first = first[first["epoch"] < first_new]
    return pd.concat([first, second], ignore_index=True)


def _preserve_csv_history(prior_df: pd.DataFrame | None, csv_path: Path) -> None:
    """Prepend pre-resume rows so ``metrics.csv`` stays unbroken after Lightning auto-resume."""
    backup_path = csv_path.with_suffix(".csv.prior")
    if prior_df is None or prior_df.empty:
        backup_path.unlink(missing_ok=True)
        return

    def _atomic_write_df(df: pd.DataFrame) -> None:
        tmp = csv_path.with_suffix(f".tmp.{os.getpid()}")
        df.to_csv(tmp, index=False)
        tmp.replace(csv_path)

    if not csv_path.exists():
        _atomic_write_df(prior_df)
        backup_path.unlink(missing_ok=True)
        return
    try:
        new_df = pd.read_csv(csv_path)
    except Exception:
        _atomic_write_df(prior_df)
        backup_path.unlink(missing_ok=True)
        return
    if new_df.empty:
        _atomic_write_df(prior_df)
        backup_path.unlink(missing_ok=True)
        return
    if "epoch" not in new_df.columns or "epoch" not in prior_df.columns:
        backup_path.unlink(missing_ok=True)
        return
    first_new_epoch = new_df["epoch"].dropna().min()
    if pd.isna(first_new_epoch):
        backup_path.unlink(missing_ok=True)
        return
    mask = prior_df["epoch"] < first_new_epoch
    if "step" in prior_df.columns and "step" in new_df.columns:
        first_new_step = new_df["step"].dropna().min()
        if pd.notna(first_new_step):
            mask = mask | (prior_df["epoch"].isna() & (prior_df["step"] < first_new_step))
    kept = prior_df[mask]
    if not kept.empty:
        _atomic_write_df(pd.concat([kept, new_df], ignore_index=True))
    backup_path.unlink(missing_ok=True)


def train_unit(cfg: DictConfig, paths: RunPaths, fold: int | None) -> None:
    unit_label = "single split" if fold is None else f"fold_{fold}"
    unit_dir = paths.unit_dir(fold)
    logger.info(f"Starting {unit_label} in {unit_dir}")

    seed = int(cfg.seed)
    L.seed_everything(seed, workers=True)

    matmul_prec = cfg.trainer.get("matmul_precision")
    if matmul_prec:
        torch.set_float32_matmul_precision(str(matmul_prec))

    datamodule = SplitDataModule(cfg.data, fold=fold, seed=seed)
    in_ch, out_ch = datamodule.channels()
    lit_model = LitModule(cfg, in_channels=in_ch, out_channels=out_ch)

    if base_model := cfg.get("base_model"):
        lit_model.load_base_model(str(base_model))

    ckpt_path: str | None = None
    prior_metrics_df: pd.DataFrame | None = None
    if bool(cfg.trainer.get("auto_resume", True)) and paths.last_checkpoint(fold).exists():
        ckpt_path = str(paths.last_checkpoint(fold))
        logger.info(f"Resuming {unit_label} from {ckpt_path}")
        if is_global_zero_env():
            log_csv = paths.training_log(fold)
            prior_metrics_df = _load_prior_csv(log_csv)
            if prior_metrics_df is not None and not prior_metrics_df.empty:
                # Persist backup on disk before CSVLogger deletes metrics.csv on startup,
                # so even SIGKILL / OOM / preemption mid-resume never loses earlier epochs.
                backup_path = log_csv.with_suffix(".csv.prior")
                tmp_bak = backup_path.with_suffix(f".tmp.{os.getpid()}")
                prior_metrics_df.to_csv(tmp_bak, index=False)
                tmp_bak.replace(backup_path)
    else:
        # Normalizer buffers are already inside last.ckpt when resuming; only fit on fresh start.
        lit_model.fit_normalizers(datamodule.stats_dataloader())

    monitor = str(cfg.get("monitor", "val_loss"))
    monitor_mode = str(cfg.get("monitor_mode", "min"))
    save_last = bool(cfg.trainer.get("save_last", True))

    checkpoint_cb = ModelCheckpoint(
        dirpath=unit_dir,
        filename=paths.checkpoint(fold).stem,
        monitor=monitor,
        mode=monitor_mode,
        save_top_k=1,
        save_last=save_last,
        enable_version_counter=False,
    )

    callbacks: list[L.Callback] = [
        checkpoint_cb,
        SystemMetricsCallback(
            paths.system_metrics(fold),
            every_n_epochs=int(cfg.trainer.get("system_metrics_every_n_epochs", 1)),
        ),
    ]

    patience = cfg.trainer.patience
    early_stopping_cb: EarlyStopping | None = None
    if patience is not None:
        early_stopping_cb = EarlyStopping(
            monitor=monitor, patience=int(patience), mode=monitor_mode
        )
        callbacks.append(early_stopping_cb)

    if cfg.get("scheduler"):
        callbacks.append(LearningRateMonitor(logging_interval="epoch"))

    if extra_cbs := cfg.get("callbacks"):
        items = extra_cbs.values() if isinstance(extra_cbs, (dict, DictConfig)) else extra_cbs
        for cb_cfg in items:
            if cb_cfg is not None:
                callbacks.append(instantiate(cb_cfg))

    csv_logger = CSVLogger(
        save_dir=unit_dir.parent if fold is not None else unit_dir,
        name="",
        version=unit_dir.name if fold is not None else "",
        flush_logs_every_n_steps=1,
    )

    trainer = L.Trainer(
        max_epochs=int(cfg.trainer.max_epochs),
        accelerator=cfg.trainer.get("accelerator", "auto"),
        devices=cfg.trainer.get("devices", 1),
        num_nodes=int(cfg.trainer.get("num_nodes", 1)),
        strategy=cfg.trainer.get("strategy", "auto"),
        precision=cast(Any, str(cfg.trainer.precision)),
        deterministic=_deterministic_flag(cfg.trainer.get("deterministic", False)),
        fast_dev_run=cfg.trainer.get("fast_dev_run", False),
        gradient_clip_val=cfg.trainer.get("gradient_clip_val"),
        log_every_n_steps=int(cfg.trainer.get("log_every_n_steps", 1)),
        enable_progress_bar=bool(cfg.trainer.get("enable_progress_bar", True)),
        callbacks=callbacks,
        logger=csv_logger,
        use_distributed_sampler=False,
    )

    meta, diff_text = collect_run_metadata(cfg) if trainer.is_global_zero else ({}, None)
    if trainer.is_global_zero:
        meta["fold"] = fold
        meta["model"] = _param_stats(lit_model)
        write_run_metadata(paths, meta, diff_text, fold=fold)

    start = time.perf_counter()
    try:
        trainer.fit(lit_model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)
    finally:
        if trainer.is_global_zero:
            _preserve_csv_history(prior_metrics_df, paths.training_log(fold))
    fit_time = time.perf_counter() - start

    if not checkpoint_cb.best_model_path and not trainer.fast_dev_run:
        trainer.save_checkpoint(paths.checkpoint(fold))

    if trainer.is_global_zero:
        best_epoch, best_metrics = extract_best_metrics_from_csv(
            paths.training_log(fold), monitor=monitor, mode=monitor_mode
        )
        meta["training"] = {
            "completed": True,
            "epochs_run": int(trainer.current_epoch),
            "best_epoch": best_epoch,
            "stopped_early": bool(early_stopping_cb and early_stopping_cb.stopped_epoch > 0),
            "fit_time_s": fit_time,
            "devices": int(trainer.world_size),
            "num_nodes": int(trainer.num_nodes),
            "gpu": _device_name(),
            "best_epoch_logged_metrics": best_metrics,
        }
        write_run_metadata(paths, meta, None, fold=fold)

    del trainer, lit_model, datamodule
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_training(cfg: DictConfig) -> RunPaths:
    """Validate config and run training (used by Hydra CLI and programmatic callers)."""
    cfg = validate_config(cfg)
    suffix = resolve_run_suffix(cfg.get("run_suffix"))
    os.environ["ML_RUN_SUFFIX"] = suffix

    run_base = str(cfg.run)
    run_id = run_base if run_base.endswith(f"_{suffix}") else f"{run_base}_{suffix}"
    runs_dir = resolve_runs_dir(cfg.paths.runs_dir)
    paths = RunPaths.for_run(runs_dir, str(cfg.experiment), run_id)

    OmegaConf.set_struct(cfg, False)
    cfg.run_id = run_id
    cfg.run_dir = str(paths.root)

    logger.info(f"Run dir: {paths.root}")

    if is_global_zero_env():
        write_yaml(paths.config, cfg)

    for fold in _resolve_units(cfg):
        train_unit(cfg, paths, fold)

    logger.info(f"Done. Evaluate with: ml-eval {paths.root}")
    return paths


@hydra.main(config_path="pkg://ml_core.conf", config_name="config", version_base="1.3")
def _hydra_main(cfg: DictConfig) -> None:
    run_training(cfg)


def _normalize_cli_config_path(argv: list[str]) -> list[str]:
    """Resolve relative ``--config-path`` against cwd, or default to ``$PWD/configs``."""
    args = list(argv)
    has_cp = False
    i = 1
    while i < len(args):
        tok = args[i]
        if tok in ("--config-path", "-cp") and i + 1 < len(args):
            has_cp = True
            cand = Path(args[i + 1])
            if not cand.is_absolute() and not args[i + 1].startswith("pkg://"):
                cwd_cand = (Path.cwd() / cand).resolve()
                if cwd_cand.exists():
                    args[i + 1] = str(cwd_cand)
            i += 2
            continue
        if tok.startswith(("--config-path=", "-cp=")):
            has_cp = True
            flag, val = tok.split("=", 1)
            cand = Path(val)
            if not cand.is_absolute() and not val.startswith("pkg://"):
                cwd_cand = (Path.cwd() / cand).resolve()
                if cwd_cand.exists():
                    args[i] = f"{flag}={cwd_cand}"
        i += 1

    if not has_cp:
        default_cfg_dir = Path.cwd() / "configs"
        if (default_cfg_dir / "config.yaml").exists():
            args.insert(1, f"--config-path={default_cfg_dir.resolve()}")
    return args


def cli() -> None:
    sys.argv = _normalize_cli_config_path(sys.argv)
    _hydra_main()


if __name__ == "__main__":
    cli()
