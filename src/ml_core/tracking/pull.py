"""Pull lightweight run bundles from remote HPC clusters via rsync and ingest into MLflow.

Configure your private cluster remotes once on your local machine in ``~/.ml-hub/clusters.yaml``
(never committed to Git):

    clusters:
      cluster_a:
        host: user@cluster-a.example.org
        runs_dir: /scratch/user/ml-runs
      cluster_b:
        host: user@cluster-b.example.org
        runs_dir: /work/user/ml-runs

Usage:
    ml-pull cluster_a cluster_b         # rsync lightweight metadata/CSVs/evals + ml-sync
    ml-pull cluster_a --include-ckpts   # also pull best.ckpt / last.ckpt
    ml-pull cluster_a --dry-run         # inspect rsync command without transferring
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Annotated

import yaml
from loguru import logger
from typer import Argument, Option, Typer

from ml_core.paths import resolve_hub_dir, resolve_tracking_uri
from ml_core.tracking.sync import sync_paths

app = Typer(help="Pull HPC run bundles via rsync and ingest them into the local MLflow Hub.")


def _load_remotes(config_path: Path) -> dict[str, dict[str, str]]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Cluster registry not found at {config_path}.\n"
            "Create it with:\n"
            "  clusters:\n"
            "    cluster_a:\n"
            "      host: user@cluster.example.org\n"
            "      runs_dir: /scratch/user/ml-runs\n"
        )
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return data.get("clusters", {})


@app.command()
def main(
    clusters: Annotated[
        list[str] | None,
        Argument(help="Cluster names from clusters.yaml (default: all configured clusters)"),
    ] = None,
    config: Annotated[
        Path | None,
        Option(
            "--config",
            "-c",
            help="Path to private clusters.yaml (default: ~/.ml-hub/clusters.yaml)",
        ),
    ] = None,
    include_ckpts: Annotated[
        bool, Option("--include-ckpts", help="Also transfer *.ckpt files (skipped by default)")
    ] = False,
    tracking_uri: Annotated[
        str | None,
        Option(envvar="MLFLOW_TRACKING_URI", help="MLflow tracking URI for sync"),
    ] = None,
    no_sync: Annotated[bool, Option("--no-sync", help="Only rsync; skip ml-sync")] = False,
    dry_run: Annotated[
        bool, Option("--dry-run", help="Pass --dry-run to rsync and skip sync")
    ] = False,
) -> None:
    hub_dir = resolve_hub_dir()
    cfg_path = config or (hub_dir / "clusters.yaml")
    remotes = _load_remotes(cfg_path)

    selected = clusters or list(remotes.keys())
    pulled_dirs: list[Path] = []

    for name in selected:
        if name not in remotes:
            raise KeyError(f"Unknown cluster '{name}'. Available: {sorted(remotes)}")
        entry = remotes[name]
        host = entry["host"]
        remote_dir = entry["runs_dir"].rstrip("/") + "/"
        local_dir = hub_dir / "synced" / name
        local_dir.mkdir(parents=True, exist_ok=True)

        cmd = ["rsync", "-avz", "--progress", "--exclude", ".hydra/", "--exclude", ".slurm/"]
        if dry_run:
            cmd.append("--dry-run")
        if not include_ckpts:
            cmd.extend(["--exclude", "*.ckpt", "--exclude", "*.pt", "--exclude", "*.pth"])
        if extra := entry.get("ssh_opts"):
            cmd.extend(["-e", f"ssh {extra}"])
        cmd.extend([f"{host}:{remote_dir}", str(local_dir) + "/"])

        logger.info(f"Pulling '{name}': {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        pulled_dirs.append(local_dir)

    if not dry_run and not no_sync and pulled_dirs:
        uri = resolve_tracking_uri(tracking_uri)
        logger.info(f"Ingesting pulled runs into {uri}...")
        sync_paths(pulled_dirs, tracking_uri=uri)


if __name__ == "__main__":
    app()
