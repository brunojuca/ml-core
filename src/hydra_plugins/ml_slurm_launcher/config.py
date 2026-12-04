"""Structured config for the ``hydra/launcher=ml_slurm`` plugin.

Resource-critical and site-specific fields default to ``MISSING`` (``???``) so you cannot
accidentally submit an unconfigured or mis-sized Slurm job.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING


@dataclass
class MlSlurmLauncherConf:
    _target_: str = "hydra_plugins.ml_slurm_launcher.launcher.MlSlurmLauncher"

    # --- Required Slurm resources & site fields (no silent defaults!) ---
    partition: str = MISSING
    gpus_per_node: int = MISSING
    cpus_per_task: int = MISSING
    mem_gb: int = MISSING
    time: str = MISSING
    array_parallelism: int = MISSING  # Explicit concurrency cap to avoid hogging the cluster

    # --- Optional Slurm fields ---
    job_name: str = "ml-train"
    account: str | None = None
    qos: str | None = None
    nodes: int = 1
    gres: str | None = None  # Override --gpus-per-node when a cluster requires --gres=gpu:...
    tasks_per_node: int = 1
    pack_size: int = 1  # Sweep jobs per array task (run one after another by default)
    # Run the jobs of a pack at the same time, one GPU each (slot k -> GPU k % pack_gpus).
    # For small models, or partitions that allocate whole multi-GPU nodes.
    pack_parallel: bool = False
    pack_gpus: int | None = (
        None  # GPUs to spread a parallel pack over; null = count them on the node
    )
    requeue_signal: str | None = "B:USR1@120"
    additional_sbatch: list[str] = field(default_factory=list)

    # --- Container / runtime ---
    runtime: str = "singularity"  # "singularity", "apptainer", or "native"
    container: str | None = MISSING  # Path to .sif (explicitly null only when runtime == "native")
    gpu_flag: str | None = None  # "--nv" (NVIDIA), "--rocm" (AMD), or null (CPU)
    binds: list[str] = field(default_factory=list)  # e.g. ["/host/data:/data:ro"]
    python_bin: str = "/opt/ml/bin/python3"
    extra_pythonpath: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    setup: list[str] = field(default_factory=list)  # e.g. ["module load singularity"]

    # --- Invocation options ---
    submit_dir: str = "${paths.runs_dir}/.slurm"
    logs_dir: str = "${paths.runs_dir}/.slurm/logs"
    sync_slurm_devices: bool = True
    dry_run: bool = False
    emit_sbatch_to: str | None = (
        None  # Write sbatch path here & skip sbatch (for container->host bridge)
    )


ConfigStore.instance().store(
    group="hydra/launcher",
    name="ml_slurm",
    node=MlSlurmLauncherConf,
    provider="ml_slurm_launcher",
)
