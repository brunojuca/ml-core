"""Submit ``ml-eval`` as a Slurm array, using the same cluster profile as training.

Run through ``ml-submit`` from the project root on a login node (it runs this module in the
container, then calls the host ``sbatch``)::

    ml-submit <base.sif> --eval cluster=<name> [hydra.launcher.*=...] [--force] \\
        -- runs/<experiment> [more targets] --test -m configs/metrics/<eval>.yaml

Before ``--``: the cluster profile and launcher overrides (as for a training sweep) plus
``--force``. After ``--``: the ``ml-eval`` arguments, unchanged. Each run to evaluate becomes
one line of the array (packed with ``pack_size`` / ``pack_parallel`` as in training). Runs
whose ``eval_info.json`` already matches the request are left out unless ``--force``; baseline
runs and runs without a checkpoint are always left out. Results land in each run folder, so
``ml-pull`` then brings them into MLflow.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from ml_core.evaluate import pending_runs

# Eval jobs are short and idempotent: no requeue trap, and a job name that says what they are.
EVAL_DEFAULTS = {
    "hydra.launcher.job_name": "ml-eval",
    "hydra.launcher.requeue_signal": "null",
}


def _eval_parser() -> argparse.ArgumentParser:
    """The ``ml-eval`` options this module needs to read (it forwards them all unchanged)."""
    ap = argparse.ArgumentParser(prog="ml-eval", add_help=False)
    ap.add_argument("targets", nargs="+", type=Path)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--fold", "-f", dest="folds", type=int, action="append")
    ap.add_argument("--metrics-file", "-m", type=Path)
    ap.add_argument("--set", "-s", dest="overrides", action="append")
    ap.add_argument("--skip-done", action="store_true")
    return ap


def split_args(argv: list[str]) -> tuple[list[str], list[str], bool, str | None]:
    """``[overrides/flags] -- [ml-eval args]`` -> (overrides, eval_args, force, emit_to)."""
    if "--" not in argv:
        raise SystemExit(
            "Usage: ml-submit <sif> --eval cluster=<name> [overrides] [--force] "
            "-- <ml-eval targets and options>"
        )
    cut = argv.index("--")
    head, eval_args = argv[:cut], argv[cut + 1 :]
    force = "--force" in head
    emit_to = None
    overrides: list[str] = []
    i = 0
    while i < len(head):
        tok = head[i]
        if tok == "--force":
            pass
        elif tok == "--emit-sbatch-to":
            emit_to = head[i + 1]
            i += 1
        elif tok == "--dry-run":
            overrides.append("hydra.launcher.dry_run=true")
        elif tok.startswith("-"):
            raise SystemExit(f"Unknown option before '--': {tok}")
        else:
            overrides.append(tok)
        i += 1
    return overrides, eval_args, force, emit_to


def compose_profile(overrides: list[str], config_dir: Path | None = None) -> DictConfig:
    """Compose the project config (``./configs`` if present) with the cluster profile."""
    given = {ov.split("=", 1)[0].lstrip("+") for ov in overrides}
    full = [f"{k}={v}" for k, v in EVAL_DEFAULTS.items() if k not in given] + overrides
    GlobalHydra.instance().clear()
    config_dir = config_dir or Path.cwd() / "configs"
    if (config_dir / "config.yaml").exists():
        ctx = initialize_config_dir(config_dir=str(config_dir.resolve()), version_base="1.3")
    else:
        ctx = initialize_config_module(config_module="ml_core.conf", version_base="1.3")
    with ctx:
        cfg = compose(config_name="config", overrides=full, return_hydra_config=True)
    if cfg.hydra.launcher.get("_target_", "").rsplit(".", 1)[-1] != "MlSlurmLauncher":
        raise SystemExit("Pick a Slurm cluster profile, e.g. cluster=<name>.")
    return cfg


def build_commands(
    run_dirs: list[Path], eval_args: list[str], python_bin: str, launcher
) -> list[str]:
    """One ``python -m ml_core.evaluate <run_dir> <options>`` per run, wrapped for Slurm."""
    parsed = _eval_parser().parse_args(eval_args)
    target_strs = {str(t) for t in parsed.targets}
    options = [a for a in eval_args if a not in target_strs]
    return [
        launcher.wrap_command([python_bin, "-m", "ml_core.evaluate", str(d), *options])
        for d in run_dirs
    ]


def main(argv: list[str] | None = None) -> int:
    overrides, eval_args, force, emit_to = split_args(list(sys.argv[1:] if argv is None else argv))
    parsed = _eval_parser().parse_args(eval_args)

    todo, skipped = pending_runs(
        parsed.targets,
        test=parsed.test,
        folds=parsed.folds,
        metrics_file=parsed.metrics_file,
        overrides=parsed.overrides,
        skip_done=not force,
    )
    for reason, dirs in skipped.items():
        if dirs:
            print(f"[ml-submit --eval] Skipping {len(dirs)} run(s), {reason}")
            if reason == "no checkpoint":
                for d in dirs:
                    print(f"    {d}")
    if not todo:
        print("[ml-submit --eval] Nothing to evaluate (use --force to re-evaluate).")
        return 0
    print(f"[ml-submit --eval] {len(todo)} run(s) to evaluate")

    cfg = compose_profile(overrides)
    HydraConfig.instance().set_config(cfg)
    launcher = instantiate(cfg.hydra.launcher)
    launcher.setup(hydra_context=None, task_function=lambda _: None, config=cfg)
    if emit_to:
        launcher.params["emit_sbatch_to"] = emit_to
    python_bin = str(launcher.params.get("python_bin", "/opt/ml/bin/python3"))
    commands = build_commands(todo, eval_args, python_bin, launcher)
    launcher.submit_commands(commands)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
