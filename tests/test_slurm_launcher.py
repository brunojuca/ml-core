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
        assert "#SBATCH --signal=B:USR1@120" in sbatch_text
        assert "#SBATCH --requeue" in sbatch_text
        assert "trap requeue_task USR1" in sbatch_text

        assert "singularity exec --rocm" in cmds_text
        assert "MIOPEN_USER_DB_PATH=/tmp/miopen-cache" in cmds_text
        assert "hydra/launcher" not in cmds_text
        assert "hydra.launcher." not in cmds_text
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


def _render_script(tmp_path, commands: list[str]) -> Path:
    from hydra_plugins.ml_slurm_launcher.launcher import MlSlurmLauncher

    launcher = MlSlurmLauncher.__new__(MlSlurmLauncher)
    launcher.params = {
        "partition": "p",
        "nodes": 1,
        "tasks_per_node": 1,
        "cpus_per_task": 1,
        "mem_gb": 1,
        "time": "00:10:00",
        "array_parallelism": 1,
        "gpus_per_node": 0,
        "requeue_signal": "B:USR1@120",
        "pack_size": len(commands),
        "setup": [],
    }
    cmds = tmp_path / "commands.sh"
    cmds.write_text("\n".join(commands) + "\n")
    script = tmp_path / "job.sbatch"
    script.write_text(launcher._render_sbatch(cmds, 1, tmp_path))
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "scontrol").write_text(f'#!/bin/bash\necho "$@" >> {tmp_path}/scontrol.log\n')
    (bindir / "scontrol").chmod(0o755)
    return script


def _env(tmp_path):
    import os

    env = dict(os.environ)
    env.update(
        PATH=f"{tmp_path}/bin:{env['PATH']}",
        SLURM_SUBMIT_DIR=str(tmp_path),
        SLURM_ARRAY_JOB_ID="77",
        SLURM_ARRAY_TASK_ID="0",
        SLURM_JOB_ID="78",
    )
    return env


def test_sbatch_pack_continues_after_failure_and_exits_nonzero(tmp_path):
    import subprocess

    marker = tmp_path / "ran_second"
    script = _render_script(tmp_path, ["false", f"touch {marker}"])
    proc = subprocess.run(["bash", str(script)], env=_env(tmp_path), capture_output=True, text=True)
    assert proc.returncode == 1
    assert marker.exists()
    assert "1 command(s) failed" in proc.stderr


def test_sbatch_requeues_array_task_on_signal(tmp_path):
    import signal
    import subprocess
    import time

    script = _render_script(tmp_path, ["sleep 3"])
    proc = subprocess.Popen(
        ["bash", str(script)], env=_env(tmp_path), stdout=subprocess.PIPE, text=True
    )
    time.sleep(1.0)
    proc.send_signal(signal.SIGUSR1)
    proc.wait(timeout=10)
    log = (tmp_path / "scontrol.log").read_text()
    assert log.strip() == "requeue 77_0"


def _render_parallel(tmp_path, commands: list[str], pack_gpus=None) -> Path:
    from hydra_plugins.ml_slurm_launcher.launcher import MlSlurmLauncher

    script = _render_script(tmp_path, commands)
    launcher = MlSlurmLauncher.__new__(MlSlurmLauncher)
    launcher.params = {
        "partition": "p",
        "nodes": 1,
        "tasks_per_node": 1,
        "cpus_per_task": 1,
        "mem_gb": 1,
        "time": "00:10:00",
        "array_parallelism": 1,
        "gpus_per_node": 0,
        "requeue_signal": "B:USR1@120",
        "pack_size": len(commands),
        "pack_parallel": True,
        "pack_gpus": pack_gpus,
        "setup": [],
    }
    script.write_text(
        launcher._render_sbatch(tmp_path / "commands.sh", 1, tmp_path / "logs"),
        encoding="utf-8",
    )
    return script


def test_parallel_pack_runs_concurrently_one_gpu_per_slot(tmp_path):
    import subprocess
    import time

    out = tmp_path / "out"
    out.mkdir()
    # Each command waits for all others to start: only passes if they run at the same time.
    cmds = [
        f"touch {out}/start$K; for i in $(seq 50); do [ $(ls {out}/start* | wc -l) -ge 3 ] && break;"
        f" sleep 0.1; done; [ $(ls {out}/start* | wc -l) -ge 3 ] && echo $ML_PACK_GPU > {out}/gpu$K"
        for _ in range(3)
    ]
    cmds = [c.replace("$K", str(i)) for i, c in enumerate(cmds)]
    script = _render_parallel(tmp_path, cmds, pack_gpus=2)
    t0 = time.time()
    proc = subprocess.run(["bash", str(script)], env=_env(tmp_path), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert time.time() - t0 < 10
    gpus = [(out / f"gpu{i}").read_text().strip() for i in range(3)]
    assert gpus == ["0", "1", "0"]  # slot k -> GPU k % pack_gpus
    assert len(list((tmp_path / "logs").glob("*_slot*.log"))) == 3


def test_parallel_pack_counts_failures(tmp_path):
    import subprocess

    marker = tmp_path / "ok"
    script = _render_parallel(tmp_path, ["false", f"touch {marker}"], pack_gpus=1)
    proc = subprocess.run(["bash", str(script)], env=_env(tmp_path), capture_output=True, text=True)
    assert proc.returncode == 1
    assert marker.exists()
    assert "Slot 0 failed" in proc.stderr


def test_parallel_pack_requeues_on_signal(tmp_path):
    import signal
    import subprocess
    import time

    script = _render_parallel(tmp_path, ["sleep 3", "sleep 3"], pack_gpus=2)
    proc = subprocess.Popen(
        ["bash", str(script)], env=_env(tmp_path), stdout=subprocess.PIPE, text=True
    )
    time.sleep(1.0)
    proc.send_signal(signal.SIGUSR1)
    proc.wait(timeout=15)
    assert (tmp_path / "scontrol.log").read_text().strip() == "requeue 77_0"


def test_parallel_pack_command_pins_gpu_and_overlaps(tmp_path):
    with initialize_config_module(version_base="1.3", config_module="ml_core.conf"):
        overrides = [
            o
            for o in _base_rocm_overrides(tmp_path)
            if not o.startswith(("hydra.launcher.gpus_per_node", "hydra.launcher.tasks_per_node"))
        ] + [
            "hydra.launcher.gpus_per_node=0",
            "hydra.launcher.tasks_per_node=1",
            "hydra.launcher.pack_parallel=true",
        ]
        cfg = compose(config_name="config", overrides=overrides, return_hydra_config=True)
        HydraConfig.instance().set_config(cfg)
        launcher = instantiate(cfg.hydra.launcher)
        launcher.setup(hydra_context=None, task_function=lambda _: None, config=cfg)
        res = launcher.launch(job_overrides=[["model=a"], ["model=b"]], initial_job_idx=0)
        cmds = Path(res[0].return_value["commands"]).read_text(encoding="utf-8")
        sbatch = Path(res[0].return_value["script"]).read_text(encoding="utf-8")
    for line in cmds.strip().splitlines():
        assert line.startswith("srun --overlap singularity exec --rocm")
        assert "--env CUDA_VISIBLE_DEVICES=${ML_PACK_GPU}" in line
    assert "NGPU=$(nvidia-smi -L" in sbatch
    assert "--gpus-per-node" not in sbatch


def test_parallel_pack_rejects_ddp(tmp_path):
    with initialize_config_module(version_base="1.3", config_module="ml_core.conf"):
        cfg = compose(
            config_name="config",
            overrides=[*_base_rocm_overrides(tmp_path), "hydra.launcher.pack_parallel=true"],
            return_hydra_config=True,
        )
        HydraConfig.instance().set_config(cfg)
        launcher = instantiate(cfg.hydra.launcher)
        launcher.setup(hydra_context=None, task_function=lambda _: None, config=cfg)
        with pytest.raises(ValueError, match="pack_parallel"):
            launcher.launch(job_overrides=[["model=a"]], initial_job_idx=0)


def test_job_overrides_compose_with_cluster_profile():
    """Regression: a compute-node job keeps cluster=<profile>, whose defaults select ml_slurm
    and set hydra.launcher.* keys; forcing hydra/launcher=basic made composition fail."""
    from hydra_plugins.ml_slurm_launcher.launcher import _filter_launcher_overrides

    overrides = _filter_launcher_overrides(
        [
            "experiment=test_sweep",
            "cluster=slurm_nvidia",
            "cluster.name=x",
            "hydra/launcher=ml_slurm",
            "hydra.launcher.partition=p",
        ]
    )
    assert overrides == ["experiment=test_sweep", "cluster=slurm_nvidia", "cluster.name=x"]
    with initialize_config_module(version_base="1.3", config_module="ml_core.conf"):
        cfg = compose(config_name="config", overrides=overrides, return_hydra_config=True)
    assert cfg.cluster.name == "x"
