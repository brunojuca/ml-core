"""Post-training evaluation entrypoint (supports single run dirs or whole experiment folders).

Computes split metrics and per-sample tables using saved best checkpoints, with full
support for overriding or swapping the metric set at evaluation time and rebasing dataset
paths when evaluating remote cluster checkpoints locally:

    ml-eval runs/<exp>/<run_id>                              # train + val with training metrics
    ml-eval runs/<exp> --test                                # evaluate every run under <exp>
    ml-eval runs/<exp> --test -m configs/metrics/pde_eval.yaml
    ml-eval runs/<exp>/<run_id> --test -s metrics.r2._target_=ml_core.metrics.PooledR2Score
    ml-eval runs/<exp> --test --skip-done                     # only runs not yet evaluated so

Each evaluated run also gets ``eval_info.json``: the splits, the resolved metric set, the
checkpoints used, and the code that computed them (package commits, venv setup mode, Slurm
job). Its ``signature`` lets ``--skip-done`` (and ``ml-submit --eval``) skip runs whose last
evaluation already matches the request. Baseline runs (``kind: baseline``) are skipped.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from typer import Argument, Option, Typer

from ml_core.data import SplitDataModule
from ml_core.metrics import build_metric_collection
from ml_core.module import LitModule
from ml_core.paths import RunPaths, resolve_data_dir
from ml_core.tracking.metadata import package_provenance, setup_mode
from ml_core.tracking.sync import find_run_dirs
from ml_core.utils import write_json

app = Typer(help="Evaluate trained checkpoints on train/val (and --test) splits.")

SPLITS = ("train", "val", "test")


def _describe(dataset, index: int) -> str:
    if hasattr(dataset, "describe"):
        return f"{dataset.describe(index)} (sample {index})"
    return f"sample {index}"


def _load_metrics_yaml(path: Path) -> DictConfig:
    """Load a metrics YAML file, resolving simple same-directory ``defaults:`` entries."""
    raw = OmegaConf.load(path)
    assert isinstance(raw, DictConfig)
    merged = OmegaConf.create({})
    if defaults := raw.get("defaults"):
        for item in defaults:
            if isinstance(item, str) and item != "_self_":
                base_path = path.parent / f"{item}.yaml"
                if base_path.exists():
                    merged = OmegaConf.merge(merged, _load_metrics_yaml(base_path))
    # masked_copy keeps interpolations unresolved: a metrics file may refer to the run's
    # config (e.g. ``targets: ${data.targets}``), resolved once it sits in cfg.metrics.
    cleaned = OmegaConf.masked_copy(raw, [k for k in raw.keys() if k != "defaults"])
    return OmegaConf.merge(merged, cleaned)  # type: ignore[return-value]


def _rebase_path_str(val: str, saved_root: str, local_root: Path) -> str:
    """If ``val`` sits under ``saved_root`` and doesn't exist locally, rebase onto ``local_root``."""
    p = Path(val).expanduser()
    if p.exists():
        return val
    saved_p = Path(saved_root).expanduser()
    try:
        rel = p.relative_to(saved_p)
    except ValueError:
        return val
    candidate = local_root / rel
    return str(candidate) if candidate.exists() else val


def _rebase_data_paths(cfg: DictConfig) -> None:
    """Rebase baked remote cluster data paths onto local ``$ML_DATA_ROOT`` when needed."""
    saved_root = str(cfg.paths.data_dir) if cfg.get("paths") and cfg.paths.get("data_dir") else ""
    if not saved_root:
        return
    local_root = resolve_data_dir()
    if cfg.get("data"):
        if cfg.data.get("csv"):
            cfg.data.csv = _rebase_path_str(str(cfg.data.csv), saved_root, local_root)
        if cfg.data.get("dataset"):
            for k, v in list(cfg.data.dataset.items()):
                if isinstance(v, str) and k != "_target_":
                    cfg.data.dataset[k] = _rebase_path_str(v, saved_root, local_root)


def load_unit_model(paths: RunPaths, fold: int | None) -> LitModule:
    """Load checkpoint strictly against saved training config (decoupled from eval overrides)."""
    saved_cfg = OmegaConf.to_container(OmegaConf.load(paths.config), resolve=True)
    return LitModule.load_from_checkpoint(
        paths.checkpoint(fold),
        map_location="cpu",
        weights_only=False,
        cfg=saved_cfg,
    )


@torch.no_grad()
def evaluate_split(
    lit_model: LitModule,
    dataset,
    loader_cfg: dict[str, Any],
    metrics_cfg: DictConfig | dict[str, Any] | None,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame | None]:
    device = lit_model.device
    model, output_norm = lit_model.model, lit_model.model.output_norm
    grouped = hasattr(dataset, "group")
    offset = getattr(dataset, "report_offset", None)

    split_metrics = build_metric_collection(metrics_cfg).to(device)
    sample_metrics = {
        name: m.to(device) for name, m in build_metric_collection(metrics_cfg).items()
    }

    loader_kwargs = dict(loader_cfg)
    loader_kwargs["persistent_workers"] = False
    loader_kwargs.pop("shuffle", None)

    rows: list[dict[str, Any]] = []
    groups: dict[str, dict[str, Any]] = {}

    for x, y in DataLoader(dataset, shuffle=False, **loader_kwargs):
        x, y = x.to(device), y.to(device)
        y_pred_norm = model(x, denormalize=False)
        y_norm = output_norm.normalize(y)
        y_pred = output_norm.denormalize(y_pred_norm)
        indices = range(len(rows), len(rows) + len(x))

        if getattr(lit_model, "metrics_normalized", False):
            # Score in the loss space (``metrics_space: normalized``); no report offset.
            y_pred, y = y_pred_norm, y_norm
        elif offset:
            shift = torch.tensor([offset(i) for i in indices], dtype=y.dtype, device=device)
            shift = shift.view(-1, *([1] * (y.ndim - 1)))
            y_pred, y = y_pred + shift, y + shift

        if not grouped and len(split_metrics) > 0:
            split_metrics.update(y_pred, y)

        for i, index in enumerate(indices):
            row: dict[str, Any] = {
                "sample": index,
                "reference": _describe(dataset, index),
                "loss": float(lit_model.loss_fn(y_pred_norm[i : i + 1], y_norm[i : i + 1])),
            }
            if y[i].numel() == 1:
                row["target"], row["prediction"] = float(y[i]), float(y_pred[i])
            for name, metric in sample_metrics.items():
                try:
                    metric.update(y_pred[i : i + 1], y[i : i + 1])
                    row[name] = float(metric.compute())
                except (ValueError, RuntimeError):
                    row[name] = math.nan
                finally:
                    metric.reset()
            if grouped:
                key = str(dataset.group(index))
                row["group"] = key
                entry = groups.setdefault(key, {"sum": 0, "n": 0, "target": y[i]})
                entry["sum"] = entry["sum"] + y_pred[i]
                entry["n"] += 1
            rows.append(row)

    per_sample = pd.DataFrame(rows)
    per_group: pd.DataFrame | None = None
    if grouped:
        preds = torch.stack([g["sum"] / g["n"] for g in groups.values()])
        targets = torch.stack([g["target"] for g in groups.values()])
        if len(split_metrics) > 0:
            split_metrics.update(preds, targets)
        per_group = pd.DataFrame(
            {"group": list(groups), "samples": [g["n"] for g in groups.values()]}
        )
        if targets[0].numel() == 1:
            per_group["target"] = targets.flatten().tolist()
            per_group["prediction"] = preds.flatten().tolist()
            per_group["error"] = per_group["prediction"] - per_group["target"]
            spread = per_sample.groupby("group", sort=False)["prediction"].std()
            per_group["prediction_std"] = spread.reindex(per_group["group"]).to_numpy()

    computed = (
        {k: float(v) for k, v in split_metrics.compute().items()} if len(split_metrics) else {}
    )
    whole_split = {"loss": float(per_sample["loss"].mean()), **computed}
    return whole_split, per_sample, per_group


def evaluate_unit(
    cfg: DictConfig,
    paths: RunPaths,
    fold: int | None,
    splits: list[str],
) -> dict[str, dict[str, float]]:
    label = "single split" if fold is None else f"fold_{fold}"
    logger.info(f"Evaluating {paths.root.name} ({label}) on {splits}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lit_model = load_unit_model(paths, fold).to(device).eval()
    datamodule = SplitDataModule(cfg.data, fold=fold, seed=int(cfg.get("seed", 42)))

    metrics_by_split: dict[str, dict[str, float]] = {}
    if paths.eval_metrics(fold).exists():
        metrics_by_split = json.loads(paths.eval_metrics(fold).read_text(encoding="utf-8"))

    loader_cfg = OmegaConf.to_container(cfg.data.get("loader", {}), resolve=True) or {}
    assert isinstance(loader_cfg, dict)

    for split in splits:
        dataset = datamodule.eval_dataset(split)
        if len(dataset) == 0:
            logger.warning(f"{label} split '{split}' is empty; skipping.")
            continue
        whole_split, per_sample, per_group = evaluate_split(
            lit_model, dataset, loader_cfg, cfg.get("metrics")
        )
        metrics_by_split[split] = whole_split

        paths.unit_dir(fold).mkdir(parents=True, exist_ok=True)
        per_sample.to_csv(paths.per_sample(split, fold), index=False)
        if per_group is not None:
            per_group.to_csv(paths.per_group(split, fold), index=False)
        logger.info(f"{paths.root.name} {label} {split}: {whole_split}")

    ordered = {s: metrics_by_split[s] for s in SPLITS if s in metrics_by_split}
    write_json(paths.eval_metrics(fold), ordered)

    del lit_model, datamodule
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ordered


def _discover_units(cfg: DictConfig, paths: RunPaths, folds: list[int] | None) -> list[int | None]:
    k_folds = cfg.data.get("k_folds")
    if k_folds is None:
        if not paths.checkpoint(None).exists():
            raise FileNotFoundError(f"Checkpoint not found: {paths.checkpoint(None)}")
        return [None]
    if folds is not None:
        return [int(f) for f in folds]
    found = [k for k in range(int(k_folds)) if paths.checkpoint(k).exists()]
    if not found:
        raise FileNotFoundError(f"No fold checkpoints found under {paths.root}")
    return found


def aggregate_eval_metrics(
    per_unit: dict[int | None, dict[str, dict[str, float]]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute mean and std across evaluated units for each split and metric."""
    agg: dict[str, dict[str, dict[str, float]]] = {}
    for split in SPLITS:
        entries = [m[split] for m in per_unit.values() if split in m]
        if not entries:
            continue
        keys = list(entries[0].keys())
        agg[split] = {}
        for k in keys:
            vals = [e[k] for e in entries if k in e and not math.isnan(e[k])]
            if vals:
                agg[split][k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=0)),
                }
    return agg


def is_baseline(run_dir: Path) -> bool:
    """A baseline run (``kind: baseline``) has precomputed metrics and no checkpoint."""
    cfg = OmegaConf.load(RunPaths(Path(run_dir)).config)
    return str(cfg.get("kind") or "") == "baseline"


def _prepare_cfg(
    paths: RunPaths, metrics_file: Path | None, overrides: list[str] | None
) -> DictConfig:
    cfg = OmegaConf.load(paths.config)
    assert isinstance(cfg, DictConfig)
    OmegaConf.set_struct(cfg, False)
    if metrics_file is not None:
        cfg.metrics = _load_metrics_yaml(metrics_file)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))  # type: ignore[assignment]
    _rebase_data_paths(cfg)
    return cfg


def _unit_name(fold: int | None) -> str:
    return "single" if fold is None else f"fold_{fold}"


def _file_sig(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def eval_request(
    cfg: DictConfig, paths: RunPaths, test: bool, folds: list[int] | None
) -> dict[str, Any]:
    """What an evaluation computes: splits, metric set and checkpoints, plus its signature.

    Two evaluations with the same signature give the same numbers with the same code.
    The signature does not cover code versions: after a fix in a metric or a dataset,
    re-evaluate without ``--skip-done``.
    """
    units = _discover_units(cfg, paths, folds)
    request: dict[str, Any] = {
        "splits": ["train", "val"] + (["test"] if test else []),
        "metrics": OmegaConf.to_container(cfg.get("metrics") or {}, resolve=True),
        "checkpoints": {_unit_name(u): _file_sig(paths.checkpoint(u)) for u in units},
    }
    blob = json.dumps(request, sort_keys=True, default=str).encode()
    request["signature"] = hashlib.sha256(blob).hexdigest()[:16]
    return request


def is_evaluated(
    run_dir: Path,
    test: bool = False,
    folds: list[int] | None = None,
    metrics_file: Path | None = None,
    overrides: list[str] | None = None,
) -> bool:
    """True when the run's last ``ml-eval`` matches this request (same signature)."""
    paths = RunPaths(Path(run_dir).resolve())
    if not paths.eval_info.exists():
        return False
    try:
        info = json.loads(paths.eval_info.read_text(encoding="utf-8"))
        cfg = _prepare_cfg(paths, metrics_file, overrides)
        request = eval_request(cfg, paths, test, folds)
    except (OSError, ValueError, FileNotFoundError):
        return False
    units = _discover_units(cfg, paths, folds)
    return info.get("signature") == request["signature"] and all(
        paths.eval_metrics(u).exists() for u in units
    )


def _code_provenance(cfg: DictConfig) -> dict[str, Any]:
    packages: dict[str, Any] = {}
    for name in cfg.get("provenance_packages") or []:
        info, _ = package_provenance(str(name))
        git = info.get("git") or {}
        source = info.get("source") or {}
        packages[str(name)] = {
            "version": info.get("version"),
            "commit": source.get("commit_id") or git.get("commit"),
            "dirty": git.get("dirty"),
        }
    return {
        "setup_mode": setup_mode(),
        "packages": packages,
        "hostname": socket.gethostname(),
        "cluster": os.environ.get("ML_CLUSTER", "local"),
        "slurm_job_id": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
    }


def evaluate_run(
    run_dir: Path,
    test: bool = False,
    folds: list[int] | None = None,
    metrics_file: Path | None = None,
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    paths = RunPaths(Path(run_dir).resolve())
    cfg = _prepare_cfg(paths, metrics_file, overrides)
    request = eval_request(cfg, paths, test, folds)
    units = _discover_units(cfg, paths, folds)

    results: dict[int | None, dict[str, dict[str, float]]] = {}
    for fold in units:
        results[fold] = evaluate_unit(cfg, paths, fold, request["splits"])

    write_json(
        paths.eval_info,
        {
            "signature": request["signature"],
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "splits": request["splits"],
            "units": [_unit_name(u) for u in units],
            "metrics_file": str(metrics_file) if metrics_file else None,
            "overrides": list(overrides or []),
            "metrics": request["metrics"],
            "checkpoints": request["checkpoints"],
            **_code_provenance(cfg),
        },
    )
    return {
        "units": results,
        "aggregate": aggregate_eval_metrics(results),
    }


def pending_runs(
    targets: list[Path],
    test: bool = False,
    folds: list[int] | None = None,
    metrics_file: Path | None = None,
    overrides: list[str] | None = None,
    skip_done: bool = True,
) -> tuple[list[Path], dict[str, list[Path]]]:
    """Run dirs to evaluate under ``targets``, and the ones left out (by reason)."""
    todo: list[Path] = []
    skipped: dict[str, list[Path]] = {"baseline": [], "evaluated": [], "no checkpoint": []}
    for run_dir in find_run_dirs(targets):
        if is_baseline(run_dir):
            skipped["baseline"].append(run_dir)
            continue
        paths = RunPaths(run_dir)
        try:
            _discover_units(_prepare_cfg(paths, None, None), paths, folds)
        except FileNotFoundError:
            skipped["no checkpoint"].append(run_dir)
            continue
        if skip_done and is_evaluated(run_dir, test, folds, metrics_file, overrides):
            skipped["evaluated"].append(run_dir)
            continue
        todo.append(run_dir)
    return todo, skipped


def _format_summary(
    run_name: str, aggregate: dict[str, dict[str, dict[str, float]]], multi: bool
) -> str:
    lines = [f"=== {run_name} ==="]
    for split, metrics in aggregate.items():
        if multi:
            parts = [f"{m}={s['mean']:.4g}±{s['std']:.2g}" for m, s in metrics.items()]
        else:
            parts = [f"{m}={s['mean']:.4g}" for m, s in metrics.items()]
        lines.append(f"  [{split}] " + " | ".join(parts))
    return "\n".join(lines)


@app.command()
def main(
    targets: Annotated[
        list[Path],
        Argument(
            help="One or more run dirs OR parent experiment/runs folders",
            exists=True,
        ),
    ],
    test: Annotated[bool, Option("--test", help="Include test split (final results only)")] = False,
    folds: Annotated[
        list[int] | None,
        Option("--fold", "-f", help="Fold(s) to evaluate for K-fold runs. Default: all trained."),
    ] = None,
    metrics_file: Annotated[
        Path | None,
        Option("--metrics-file", "-m", help="YAML file defining evaluation metrics", exists=True),
    ] = None,
    overrides: Annotated[
        list[str] | None,
        Option("--set", "-s", help="OmegaConf override, e.g. -s metrics.r2._target_=..."),
    ] = None,
    skip_done: Annotated[
        bool,
        Option(
            "--skip-done",
            help="Skip runs whose eval_info.json already matches this request "
            "(same splits, metrics and checkpoints).",
        ),
    ] = False,
) -> None:
    if not find_run_dirs(targets):
        raise FileNotFoundError(f"No run directories (containing config.yaml) found in {targets}")
    run_dirs, skipped = pending_runs(
        targets, test, folds, metrics_file, overrides, skip_done=skip_done
    )
    for reason, dirs in skipped.items():
        if dirs:
            log = logger.warning if reason == "no checkpoint" else logger.info
            log(f"Skipping {len(dirs)} run(s), {reason}: {[d.name for d in dirs]}")
    for run_dir in run_dirs:
        res = evaluate_run(
            run_dir, test=test, folds=folds, metrics_file=metrics_file, overrides=overrides
        )
        print(_format_summary(run_dir.name, res["aggregate"], multi=len(res["units"]) > 1))


def cli() -> None:
    app()


if __name__ == "__main__":
    cli()
