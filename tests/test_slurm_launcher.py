from pathlib import Path

import pytest
from hydra import compose, initialize_config_module
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf.errors import MissingMandatoryValue


def _base_rocm_overrides(tmp_path: Path) -> list[str]:
    return [
        "experiment=test_sweep",
        "cluster=slurm_rocm",
        "cluster.name=amd_cluster",
        f"paths.runs_dir={tmp_path}",
        "hydra.launcher.partition=gpu-part",
        "hydra.launcher.container=/opt/containers/ml-base-rocm.sif",
        "hydra.launcher.gpus_per_node=4",
        "hydra.launcher.tasks_per_node=4",
        "hydra.launcher.cpus_per_task=8",
        "hydra.launcher.mem_gb=64",
        "hydra.launcher.time=04:00:00",
        "hydra.launcher.array_parallelism=2",
        "hydra.launcher.pack_size=2",
        "hydra.launcher.dry_run=true",
    ]


def test_slurm_launcher_dry_run_rocm_valid(tmp_path):
    with initialize_config_module(version_base="1.3", config_module="ml_core.conf"):
        cfg = compose(
            config_name="config",
            overrides=_base_rocm_overrides(tmp_path),
            return_hydra_config=True,
        )
        HydraConfig.instance().set_config(cfg)
        launcher = instantiate(cfg.hydra.launcher)
        launcher.setup(hydra_context=None, task_function=lambda _: None, config=cfg)

        results = launcher.launch(
            job_overrides=[
                ["experiment=santos", "model=fno", "hydra/launcher=ml_slurm"],
                ["experiment=santos", "model=sno_psi2", "hydra/launcher=ml_slurm"],
                ["experiment=santos", "model=sno_psi", "hydra/launcher=ml_slurm"],
            ],
            initial_job_idx=0,
        )
        assert len(results) == 3

        script_path = Path(results[0].return_value["script"])
        cmds_path = Path(results[0].return_value["commands"])
        sbatch_text = script_path.read_text(encoding="utf-8")
        cmds_text = cmds_path.read_text(encoding="utf-8")

        assert "#SBATCH --partition=gpu-part" in sbatch_text
        assert "#SBATCH --array=0-1%2" in sbatch_text
        assert "#SBATCH --gpus-per-node=4" in sbatch_text
        assert "#SBATCH --ntasks-per-node=4" in sbatch_text
        assert "PACK_SIZE=2" in sbatch_text

        assert "singularity exec --rocm" in cmds_text
        assert "MIOPEN_USER_DB_PATH=/tmp/miopen-cache" in cmds_text
        assert "hydra/launcher=basic" in cmds_text
        assert "run_suffix=slurm${SLURM_ARRAY_JOB_ID:-0}_j0" in cmds_text
        assert "run_suffix=slurm${SLURM_ARRAY_JOB_ID:-0}_j2" in cmds_text
        assert "trainer.devices=${SLURM_NTASKS_PER_NODE:-1}" in cmds_text


def test_slurm_launcher_rejects_missing_required_fields(tmp_path):
    # Inheriting cluster=slurm_nvidia without filling partition/resources/container must fail fast
    with initialize_config_module(version_base="1.3", config_module="ml_core.conf"):
        cfg = compose(
            config_name="config",
            overrides=[
                "experiment=test_sweep",
                "cluster=slurm_nvidia",
                f"paths.runs_dir={tmp_path}",
            ],
            return_hydra_config=True,
        )
        HydraConfig.instance().set_config(cfg)
        with pytest.raises(MissingMandatoryValue):
            instantiate(cfg.hydra.launcher)


def test_slurm_launcher_guards_ddp_mismatch_and_missing_container(tmp_path):
    # 1. Requesting 4 GPUs with 1 task/node wastes 3 GPUs in Lightning DDP -> must raise
    with initialize_config_module(version_base="1.3", config_module="ml_core.conf"):
        overrides = [
            ov
            for ov in _base_rocm_overrides(tmp_path)
            if not ov.startswith("hydra.launcher.tasks_per_node=")
        ]
        overrides.append("hydra.launcher.tasks_per_node=1")
        cfg = compose(config_name="config", overrides=overrides, return_hydra_config=True)
        HydraConfig.instance().set_config(cfg)
        launcher = instantiate(cfg.hydra.launcher)
        launcher.setup(hydra_context=None, task_function=lambda _: None, config=cfg)
        with pytest.raises(ValueError, match="DDP resource mismatch"):
            launcher.launch(job_overrides=[["experiment=santos"]], initial_job_idx=0)

    # 2. Non-dry-run submission must verify container .sif exists before calling sbatch
    with initialize_config_module(version_base="1.3", config_module="ml_core.conf"):
        overrides = [
            ov
            for ov in _base_rocm_overrides(tmp_path)
            if not ov.startswith("hydra.launcher.dry_run=")
        ]
        overrides.append("hydra.launcher.dry_run=false")
        cfg = compose(config_name="config", overrides=overrides, return_hydra_config=True)
        HydraConfig.instance().set_config(cfg)
        launcher = instantiate(cfg.hydra.launcher)
        launcher.setup(hydra_context=None, task_function=lambda _: None, config=cfg)
        with pytest.raises(FileNotFoundError, match="Container image not found"):
            launcher.launch(job_overrides=[["experiment=santos"]], initial_job_idx=0)


def test_slurm_launcher_emit_sbatch_to_bridge(tmp_path):
    marker = tmp_path / "emit_marker.txt"

    # 1. With dry_run=true, emit_sbatch_to must NOT write the marker (prevents accidental sbatch)
    with initialize_config_module(version_base="1.3", config_module="ml_core.conf"):
        overrides = [
            *_base_rocm_overrides(tmp_path),
            f"hydra.launcher.emit_sbatch_to={marker}",
        ]
        cfg = compose(config_name="config", overrides=overrides, return_hydra_config=True)
        HydraConfig.instance().set_config(cfg)
        launcher = instantiate(cfg.hydra.launcher)
        launcher.setup(hydra_context=None, task_function=lambda _: None, config=cfg)
        launcher.launch(job_overrides=[["experiment=santos"]], initial_job_idx=0)
        assert not marker.exists()

    # 2. With dry_run=false and emit_sbatch_to set, writes sbatch path + required host paths
    #    without calling sbatch or requiring unmounted host binds inside the outer container
    with initialize_config_module(version_base="1.3", config_module="ml_core.conf"):
        overrides = [
            ov
            for ov in _base_rocm_overrides(tmp_path)
            if not ov.startswith("hydra.launcher.dry_run=")
        ]
        overrides.extend(
            [
                "hydra.launcher.dry_run=false",
                "hydra.launcher.binds=[/unmounted/lustre/data:/data:ro]",
                f"hydra.launcher.emit_sbatch_to={marker}",
            ]
        )
        cfg = compose(config_name="config", overrides=overrides, return_hydra_config=True)
        HydraConfig.instance().set_config(cfg)
        launcher = instantiate(cfg.hydra.launcher)
        launcher.setup(hydra_context=None, task_function=lambda _: None, config=cfg)
        res = launcher.launch(job_overrides=[["experiment=santos"]], initial_job_idx=0)

        assert res[0].cfg.job_id == "emitted"
        lines = marker.read_text(encoding="utf-8").strip().splitlines()
        assert Path(lines[0]).is_file()
        assert lines[1] == "/opt/containers/ml-base-rocm.sif"
        assert lines[2] == "/unmounted/lustre/data"
