"""Strict OmegaConf/Hydra config schema and runtime validation.

Scientifically consequential fields default to ``MISSING`` (``???``) so training fails fast
unless the user makes an explicit choice (e.g., ``trainer.patience: null`` to disable early
stopping, or ``normalization.output: null`` for unnormalized targets).

Operational fields (paths, cluster, device orchestration, checkpointing) carry safe defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from omegaconf import MISSING, DictConfig, OmegaConf


@dataclass
class PathsConfig:
    data_dir: str = "${oc.env:ML_DATA_ROOT,data}"
    runs_dir: str = "${oc.env:ML_RUNS_DIR,runs}"
    hub_dir: str = "${oc.env:ML_HUB_DIR,${oc.env:HOME}/.ml-hub}"


@dataclass
class ClusterConfig:
    name: str = "local"


@dataclass
class NormalizationConfig:
    """Explicitly set to ``null`` to disable, or ``{_target_: ...}`` to enable."""

    input: Any = MISSING
    output: Any = MISSING


@dataclass
class TrainerConfig:
    # --- Required scientific choices (no silent defaults!) ---
    max_epochs: int = MISSING
    patience: int | None = MISSING  # Explicitly set null to disable EarlyStopping
    precision: str = MISSING  # e.g. "32", "16-mixed", "bf16-mixed"

    # --- Safe operational defaults ---
    matmul_precision: str | None = "high"
    accelerator: str = "auto"
    devices: Any = 1
    num_nodes: int = 1
    strategy: str = "auto"
    deterministic: Any = False  # true, false or "warn" (Lightning semantics)
    fast_dev_run: Any = False
    gradient_clip_val: float | None = None
    log_every_n_steps: int = 1
    enable_progress_bar: bool = True
    save_last: bool = True
    auto_resume: bool = True
    system_metrics_every_n_epochs: int = 1


@dataclass
class RunConfig:
    # --- Required experiment identity & reproducibility ---
    experiment: str = MISSING
    run: str = MISSING
    seed: int = MISSING

    # --- Required ML components ---
    data: dict[str, Any] = MISSING
    model: dict[str, Any] = MISSING
    criterion: dict[str, Any] = MISSING
    optimizer: dict[str, Any] = MISSING
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)

    # --- Safe operational / optional fields ---
    project: str = "ml-core"
    run_suffix: str | None = None
    folds: Any = None
    use_slurm_array_as_fold: bool = False
    base_model: str | None = None
    monitor: str = "val_loss"
    monitor_mode: str = "min"
    scheduler: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    # Units the metrics are computed in: "physical" (denormalized, default) or
    # "normalized" (the space the loss uses, e.g. to match papers that report
    # errors on z-scored data). The loss is always on normalized targets.
    metrics_space: str = "physical"
    callbacks: dict[str, Any] = field(default_factory=dict)
    # Importable packages whose version, install path and git state are recorded
    # in run_metadata.json (e.g. editable installs of sibling repositories).
    provenance_packages: list[str] = field(default_factory=list)
    paths: PathsConfig = field(default_factory=PathsConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)

    # Populated automatically at runtime by ml-train
    run_id: str | None = None
    run_dir: str | None = None


def register_schemas() -> None:
    cs = ConfigStore.instance()
    cs.store(name="ml_core_schema", node=RunConfig)


def validate_config(cfg: DictConfig) -> DictConfig:
    """Validate ``cfg`` against ``RunConfig`` (catches typos and missing required fields).

    Legitimate project-defined Hydra config groups (recorded in ``cfg.hydra.runtime.choices``,
    such as ``case=...``) are preserved, while unknown/misspelled keys raise ``ConfigKeyError``.
    """
    hydra_node = None
    if "hydra" in cfg and cfg.hydra is not None:
        hydra_node = cfg.hydra
        if "job" in cfg.hydra:
            try:
                HydraConfig.instance().set_config(cfg)
            except Exception:
                pass
    elif HydraConfig.initialized():
        hydra_node = HydraConfig.get()

    active_groups: set[str] = set()
    if hydra_node is not None:
        try:
            choices = hydra_node.runtime.choices or {}
            active_groups = {
                str(k).split("/", 1)[0] for k in choices if not str(k).startswith("hydra")
            }
        except Exception:
            active_groups = set()

    raw_all = OmegaConf.to_container(cfg, resolve=False)
    assert isinstance(raw_all, dict)
    raw_all.pop("hydra", None)

    known_top = set(RunConfig.__dataclass_fields__.keys())
    extra_groups = {
        k: raw_all.pop(k) for k in list(raw_all) if k not in known_top and k in active_groups
    }

    schema = OmegaConf.structured(RunConfig)
    merged = OmegaConf.merge(schema, OmegaConf.create(raw_all))
    assert isinstance(merged, DictConfig)

    if extra_groups:
        OmegaConf.set_struct(merged, False)
        for k, v in extra_groups.items():
            merged[k] = v

    missing = set(OmegaConf.missing_keys(merged))
    if "data" not in missing:
        data_cfg = merged.data
        if not data_cfg.get("csv"):
            missing.add("data.csv")
        ds = data_cfg.get("dataset")
        if not ds or not ds.get("_target_"):
            missing.add("data.dataset._target_")
        loader = data_cfg.get("loader") or {}
        if "batch_size" not in loader or loader["batch_size"] is None:
            missing.add("data.loader.batch_size")

    if missing:
        keys = ", ".join(sorted(missing))
        raise ValueError(
            f"Missing required config field(s): {keys}. "
            "Set them explicitly in your config (use null where disabling an option)."
        )

    if str(merged.monitor_mode) not in ("min", "max"):
        raise ValueError(f"monitor_mode must be 'min' or 'max', got {merged.monitor_mode!r}.")

    if str(merged.metrics_space) not in ("physical", "normalized"):
        raise ValueError(
            f"metrics_space must be 'physical' or 'normalized', got {merged.metrics_space!r}."
        )

    return merged


register_schemas()
