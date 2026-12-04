"""Collect code, dataset, environment, and cluster provenance on rank 0."""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import importlib.util
import json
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


def _git_info(path: Path) -> dict[str, Any] | None:
    """Commit, branch and dirty state of the git work tree containing ``path``."""
    root = _git_cmd(["rev-parse", "--show-toplevel"], path)
    if root is None:
        return None
    status = _git_cmd(["status", "--porcelain"], Path(root))
    return {
        "root": root,
        "commit": _git_cmd(["rev-parse", "HEAD"], Path(root)),
        "branch": _git_cmd(["rev-parse", "--abbrev-ref", "HEAD"], Path(root)),
        "dirty": bool(status),
    }


def _direct_url(dist: importlib_metadata.Distribution) -> dict[str, Any] | None:
    """Install source from PEP 610 ``direct_url.json`` (``None`` for index installs).

    For a non-editable install from git (``pkg @ git+https://...@<sha>``) this is
    the only place the commit survives, since the installed copy has no ``.git``.
    """
    try:
        raw = dist.read_text("direct_url.json")
        data = json.loads(raw) if raw else None
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    out: dict[str, Any] = {"url": data.get("url")}
    vcs = data.get("vcs_info")
    if isinstance(vcs, dict):
        out["vcs"] = vcs.get("vcs")
        out["commit_id"] = vcs.get("commit_id")
        out["requested_revision"] = vcs.get("requested_revision")
    if isinstance(data.get("dir_info"), dict):
        out["editable"] = bool(data["dir_info"].get("editable", False))
    return out


def package_provenance(name: str) -> tuple[dict[str, Any], str | None]:
    """Version, install location and git state of an importable package.

    Editable installs of sibling repositories are the usual case where a run
    depends on code that the experiment repo's own git SHA does not pin.
    Returns ``(info, git_diff_or_none)``; the diff is only read when dirty.
    """
    info: dict[str, Any] = {"version": None, "location": None, "git": None, "source": None}
    try:
        info["version"] = importlib_metadata.version(name)
        info["source"] = _direct_url(importlib_metadata.distribution(name))
    except importlib_metadata.PackageNotFoundError:
        pass
    module = name.replace("-", "_")
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        info["error"] = "not importable"
        return info, None
    origin = spec.origin or (list(spec.submodule_search_locations or []) or [None])[0]
    if origin is None:
        return info, None
    location = Path(origin).resolve()
    location = location.parent if location.is_file() else location
    info["location"] = str(location)
    git = _git_info(location)
    info["git"] = git
    diff = None
    if git and git.get("dirty"):
        diff = _git_cmd(["diff", "HEAD"], Path(git["root"]))
    return info, diff


def setup_mode() -> str | None:
    """Mode ``cluster_setup.sh`` built this venv in (``locked`` or ``dev``), if it did."""
    marker = Path(sys.prefix) / "SETUP_MODE"
    try:
        return marker.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def installed_distributions() -> list[str]:
    """Sorted ``name==version`` list of every installed distribution."""
    seen: dict[str, str] = {}
    for dist in importlib_metadata.distributions():
        name = dist.metadata["Name"] if dist.metadata else None
        if name:
            seen.setdefault(str(name).lower(), str(dist.version))
    return [f"{k}=={v}" for k, v in sorted(seen.items())]


def _container_info() -> dict[str, Any] | None:
    name = os.environ.get("SINGULARITY_NAME") or os.environ.get("APPTAINER_NAME")
    path = os.environ.get("SINGULARITY_CONTAINER") or os.environ.get("APPTAINER_CONTAINER")
    if not name and not path:
        return None
    info: dict[str, Any] = {"name": name, "path": path}
    # Written at build time by containers/Dockerfile (ml-core commit, backend, uv.lock hash).
    image_info = Path(os.environ.get("ML_IMAGE_INFO", "/opt/ml/IMAGE_INFO.json"))
    if image_info.is_file():
        try:
            info["build"] = json.loads(image_info.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info["build"] = None
    if path and Path(path).is_file():
        st = Path(path).stat()
        info["size_bytes"] = st.st_size
        info["mtime"] = datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(
            timespec="seconds"
        )
    return info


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

    packages: dict[str, Any] = {}
    package_diffs: dict[str, str] = {}
    for name in cfg.get("provenance_packages") or []:
        info, diff = package_provenance(str(name))
        packages[str(name)] = info
        if diff:
            package_diffs[str(name)] = diff
    distributions = installed_distributions()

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
            "container_image": _container_info(),
            "setup_mode": setup_mode(),
            "distributions_sha256": hashlib.sha256("\n".join(distributions).encode()).hexdigest(),
        },
        "packages": packages,
        # Popped by write_run_metadata and written as separate files.
        "_package_diffs": package_diffs,
        "_distributions": distributions,
    }
    return meta, git_diff


def write_run_metadata(
    paths: RunPaths,
    metadata: dict[str, Any],
    git_diff: str | None,
    fold: int | None = None,
) -> None:
    package_diffs = metadata.pop("_package_diffs", None) or {}
    distributions = metadata.pop("_distributions", None)
    write_json(paths.metadata(fold), metadata)
    if git_diff:
        paths.git_diff(fold).write_text(git_diff, encoding="utf-8")
    for name, diff in package_diffs.items():
        paths.git_diff(fold).with_name(f"git_diff_{name}.patch").write_text(diff, encoding="utf-8")
    if distributions is not None:
        paths.metadata(fold).with_name("environment.txt").write_text(
            "\n".join(distributions) + "\n", encoding="utf-8"
        )
