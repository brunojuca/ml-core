"""Slurm + Singularity/Apptainer Hydra launcher (no cross-host Python pickling)."""

from __future__ import annotations

import logging
import shlex
import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hydra.core.hydra_config import HydraConfig
from hydra.core.utils import JobReturn, JobStatus
from hydra.plugins.launcher import Launcher
from hydra.types import HydraContext, TaskFunction
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)


def _filter_launcher_overrides(overrides: Sequence[str]) -> list[str]:
    """Strip launcher-only overrides so compute-node jobs execute locally via basic launcher."""
    filtered = [
        ov
        for ov in overrides
        if not ov.startswith(("hydra/launcher=", "hydra.launcher.", "+hydra.launcher."))
    ]
    filtered.append("hydra/launcher=basic")
    return filtered


def _signal_name(spec: str) -> str:
    """``"B:USR1@120"`` -> ``"USR1"`` (Slurm ``--signal`` syntax)."""
    name = spec.split(":", 1)[1] if ":" in spec else spec
    return name.split("@", 1)[0]


class MlSlurmLauncher(Launcher):
    """Generates a Slurm array script wrapping ``singularity exec`` / ``apptainer exec``.

    Enforces pre-flight validation on Slurm resources, DDP task/GPU alignment, cluster name,
    container presence, and bind mounts before invoking ``sbatch``.
    """

    def __init__(self, **params: Any) -> None:
        self.params = params
        self.config: DictConfig | None = None
        self.hydra_context: HydraContext | None = None
        self.task_function: TaskFunction | None = None

    def setup(
        self,
        *,
        hydra_context: HydraContext,
        task_function: TaskFunction,
        config: DictConfig,
    ) -> None:
        self.hydra_context = hydra_context
        self.task_function = task_function
        self.config = config

    def _validate_params(self) -> None:
        assert self.config is not None
        p = self.params

        cluster_name = (
            str(self.config.cluster.get("name", "")).strip() if self.config.get("cluster") else ""
        )
        if not cluster_name or cluster_name == "local":
            raise ValueError(
                "cluster.name must be set to a real cluster identifier (not 'local') when "
                "submitting via ml_slurm, so MLflow provenance tags are accurate."
            )

        if not p.get("partition"):
            raise ValueError("hydra.launcher.partition must be set explicitly.")
        if not p.get("time"):
            raise ValueError("hydra.launcher.time must be set explicitly (e.g. '04:00:00').")

        for field_name in (
            "nodes",
            "tasks_per_node",
            "cpus_per_task",
            "mem_gb",
            "array_parallelism",
            "pack_size",
        ):
            val = int(p[field_name])
            if val < 1:
                raise ValueError(f"hydra.launcher.{field_name} must be >= 1, got {val}.")

        gpus = int(p["gpus_per_node"])
        tasks = int(p["tasks_per_node"])
        if gpus < 0:
            raise ValueError(f"hydra.launcher.gpus_per_node must be >= 0, got {gpus}.")

        if gpus > 0 and tasks != gpus and p.get("sync_slurm_devices", True):
            raise ValueError(
                f"DDP resource mismatch: gpus_per_node={gpus} but tasks_per_node={tasks}. "
                "PyTorch Lightning DDP expects tasks_per_node == gpus_per_node (one task per GPU) "
                "so GPUs do not sit idle."
            )

        runtime = str(p.get("runtime", "singularity"))
        if runtime not in ("singularity", "apptainer", "native"):
            raise ValueError(
                f"Invalid hydra.launcher.runtime='{runtime}' (expected singularity|apptainer|native)."
            )

        if runtime != "native":
            container = p.get("container")
            if not container:
                raise ValueError(f"hydra.launcher.container must be set when runtime='{runtime}'.")
            if gpus > 0 and not p.get("gpu_flag"):
                raise ValueError(
                    "gpus_per_node > 0 inside a container requires hydra.launcher.gpu_flag "
                    "('--nv' for NVIDIA or '--rocm' for AMD)."
                )
            # When emit_sbatch_to is set (running inside Singularity via submit_slurm.sh),
            # host path existence is verified on the real host login node before sbatch.
            if not bool(p.get("dry_run", False)) and not p.get("emit_sbatch_to"):
                sif_path = Path(str(container)).expanduser()
                if not sif_path.exists():
                    raise FileNotFoundError(
                        f"Container image not found: {sif_path}. Pull it before submitting."
                    )
                for bind in p.get("binds") or []:
                    host_src = Path(str(bind).split(":", 1)[0]).expanduser()
                    if not host_src.exists():
                        raise FileNotFoundError(
                            f"Bind source path does not exist on host: {host_src} (from '{bind}')."
                        )

    def _resolve_config_args(self) -> list[str]:
        """Reconstruct ``--config-path`` and ``--config-name`` for the inner ml-train call."""
        assert self.config is not None
        hydra_cfg = self.config.get("hydra") or HydraConfig.get()
        cfg_name = hydra_cfg.job.config_name or "config"
        args: list[str] = [f"--config-name={cfg_name}"]
        for src in hydra_cfg.runtime.config_sources:
            if src.provider == "main" and src.schema == "file":
                args.insert(0, f"--config-path={src.path}")
                break
        return args

    def _build_inner_command(self, overrides: Sequence[str], job_idx: int, total_jobs: int) -> str:
        p = self.params
        runtime = str(p.get("runtime", "singularity"))
        python_bin = str(p.get("python_bin", "/opt/ml/bin/python3"))
        cfg_args = self._resolve_config_args()
        clean_overrides = _filter_launcher_overrides(overrides)

        # Prevent packed/hyperparameter sweep jobs sharing one SLURM_ARRAY_JOB_ID from
        # colliding in the same run_dir unless the user explicitly pinned run_suffix=.
        has_explicit_suffix = any(
            ov.startswith(("run_suffix=", "+run_suffix=")) for ov in clean_overrides
        )
        if total_jobs > 1 and not has_explicit_suffix:
            clean_overrides.append(f"run_suffix=slurm${{SLURM_ARRAY_JOB_ID:-0}}_j{job_idx}")

        if p.get("sync_slurm_devices", True):
            clean_overrides.append("trainer.devices=${SLURM_NTASKS_PER_NODE:-1}")
            clean_overrides.append("trainer.num_nodes=${SLURM_JOB_NUM_NODES:-1}")

        py_cmd = [python_bin, "-m", "ml_core.train", *cfg_args, *clean_overrides]
        py_cmd_str = " ".join(tok if "${SLURM_" in tok else shlex.quote(tok) for tok in py_cmd)

        if runtime == "native":
            return f"srun {py_cmd_str}"

        container = p["container"]
        exec_parts = ["srun", runtime, "exec"]
        if gpu_flag := p.get("gpu_flag"):
            exec_parts.append(str(gpu_flag))
        for bind in p.get("binds") or []:
            exec_parts.extend(["-B", shlex.quote(str(bind))])

        extra_pp = [str(x) for x in (p.get("extra_pythonpath") or [])]
        if extra_pp:
            pp_expr = ":".join(extra_pp)
            exec_parts.extend(["--env", f'PYTHONPATH="{pp_expr}${{PYTHONPATH:+:$PYTHONPATH}}"'])

        for k, v in (p.get("env") or {}).items():
            exec_parts.extend(["--env", shlex.quote(f"{k}={v}")])

        exec_parts.append(shlex.quote(str(container)))
        exec_parts.append(py_cmd_str)
        return " ".join(exec_parts)

    def _render_sbatch(self, commands_file: Path, num_tasks: int, logs_dir: Path) -> str:
        p = self.params
        cap = int(p["array_parallelism"])
        array_spec = f"0-{num_tasks - 1}%{cap}" if num_tasks > 1 else "0"

        headers = [
            "#!/bin/bash",
            f"#SBATCH --job-name={p.get('job_name', 'ml-train')}",
            f"#SBATCH --partition={p['partition']}",
            f"#SBATCH --nodes={int(p['nodes'])}",
            f"#SBATCH --ntasks-per-node={int(p['tasks_per_node'])}",
            f"#SBATCH --cpus-per-task={int(p['cpus_per_task'])}",
            f"#SBATCH --mem={int(p['mem_gb'])}G",
            f"#SBATCH --time={p['time']}",
            f"#SBATCH --array={array_spec}",
            f"#SBATCH --output={logs_dir}/%x_%A_%a.log",
        ]
        if acct := p.get("account"):
            headers.append(f"#SBATCH --account={acct}")
        if qos := p.get("qos"):
            headers.append(f"#SBATCH --qos={qos}")
        if gres := p.get("gres"):
            headers.append(f"#SBATCH --gres={gres}")
        elif int(p["gpus_per_node"]) > 0:
            headers.append(f"#SBATCH --gpus-per-node={int(p['gpus_per_node'])}")
        sig = p.get("requeue_signal")
        if sig:
            headers.append(f"#SBATCH --signal={sig}")
            headers.append("#SBATCH --requeue")
        for extra in p.get("additional_sbatch") or []:
            headers.append(f"#SBATCH {extra}")

        setup_lines = [str(line) for line in (p.get("setup") or [])]
        pack_size = int(p["pack_size"])

        requeue_lines: list[str] = []
        if sig:
            # The signal goes to the batch shell ("B:" prefix), not to srun, so the
            # shell must handle it: requeue this array task and let Slurm stop it.
            # The next attempt resumes from last.ckpt (trainer.auto_resume).
            signame = _signal_name(str(sig))
            requeue_lines = [
                "requeue_task() {",
                '    echo "[ml-slurm] Received '
                + signame
                + ': requeueing ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"',
                '    if [[ -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then',
                '        scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"',
                "    else",
                '        scontrol requeue "${SLURM_JOB_ID}"',
                "    fi",
                "}",
                f"trap requeue_task {signame}",
                "",
            ]

        body = [
            "",
            "set -euo pipefail",
            'cd "$SLURM_SUBMIT_DIR"',
            "export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-1}",
            *setup_lines,
            "",
            f"PACK_SIZE={pack_size}",
            f"COMMANDS_FILE={shlex.quote(str(commands_file))}",
            *requeue_lines,
            "TASK_ID=${SLURM_ARRAY_TASK_ID:-0}",
            "START_LINE=$((TASK_ID * PACK_SIZE + 1))",
            "END_LINE=$((START_LINE + PACK_SIZE - 1))",
            "",
            'echo "[ml-slurm] Job ${SLURM_JOB_ID:-local} task ${TASK_ID} running lines ${START_LINE}..${END_LINE}"',
            "# A failing run must not skip the remaining runs of the pack.",
            "set +e",
            "FAILED=0",
            'for LINE_NUM in $(seq "$START_LINE" "$END_LINE"); do',
            '    CMD=$(sed -n "${LINE_NUM}p" "$COMMANDS_FILE")',
            '    if [[ -z "$CMD" ]]; then',
            "        break",
            "    fi",
            '    echo "[ml-slurm] Executing: $CMD"',
            "    # Run in the background and wait, so the shell can handle the signal.",
            '    eval "$CMD" &',
            "    PID=$!",
            '    wait "$PID"',
            "    STATUS=$?",
            '    while kill -0 "$PID" 2>/dev/null; do wait "$PID"; STATUS=$?; done',
            '    if [[ "$STATUS" -ne 0 ]]; then',
            '        echo "[ml-slurm] Line ${LINE_NUM} failed with status ${STATUS}" >&2',
            "        FAILED=$((FAILED + 1))",
            "    fi",
            "done",
            "",
            'if [[ "$FAILED" -gt 0 ]]; then',
            '    echo "[ml-slurm] ${FAILED} command(s) failed in this task" >&2',
            "    exit 1",
            "fi",
            "",
        ]
        return "\n".join(headers + body)

    def launch(
        self, job_overrides: Sequence[Sequence[str]], initial_job_idx: int
    ) -> Sequence[JobReturn]:
        self._validate_params()
        assert self.config is not None
        p = self.params
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        submit_root = Path(str(p.get("submit_dir", ".slurm"))).expanduser().resolve() / stamp
        logs_dir = Path(str(p.get("logs_dir", submit_root / "logs"))).expanduser().resolve()
        submit_root.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        total_jobs = len(job_overrides)
        commands = [
            self._build_inner_command(ov, initial_job_idx + idx, total_jobs)
            for idx, ov in enumerate(job_overrides)
        ]
        commands_file = submit_root / "commands.sh"
        commands_file.write_text("\n".join(commands) + "\n", encoding="utf-8")

        pack_size = int(p["pack_size"])
        num_tasks = (len(commands) + pack_size - 1) // pack_size

        sbatch_script = submit_root / "submit.sbatch"
        sbatch_script.write_text(
            self._render_sbatch(commands_file, num_tasks, logs_dir), encoding="utf-8"
        )
        sbatch_script.chmod(0o755)

        dry_run = bool(p.get("dry_run", False))
        emit_to = p.get("emit_sbatch_to")
        if emit_to and not dry_run:
            out_marker = Path(str(emit_to)).expanduser().resolve()
            out_marker.parent.mkdir(parents=True, exist_ok=True)
            lines = [str(sbatch_script)]
            if str(p.get("runtime", "singularity")) != "native":
                lines.append(str(Path(str(p["container"])).expanduser()))
                for bind in p.get("binds") or []:
                    lines.append(str(Path(str(bind).split(":", 1)[0]).expanduser()))
            out_marker.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if dry_run:
            log.info(
                f"[DRY RUN] Generated {sbatch_script} ({len(commands)} jobs in {num_tasks} array tasks)"
            )
            print(f"[ml-slurm dry-run] Script: {sbatch_script}")
            print(f"[ml-slurm dry-run] Commands ({len(commands)}): {commands_file}")
            job_id = "dry_run"
        elif emit_to:
            log.info(
                f"[EMIT] Generated {sbatch_script} ({len(commands)} jobs in {num_tasks} array tasks)"
            )
            print(f"[ml-slurm emit] Script: {sbatch_script}")
            print(f"[ml-slurm emit] Commands ({len(commands)}): {commands_file}")
            job_id = "emitted"
        else:
            res = subprocess.run(
                ["sbatch", str(sbatch_script)],
                check=True,
                capture_output=True,
                text=True,
            )
            job_id = res.stdout.strip()
            log.info(f"Submitted Slurm array: {job_id} ({sbatch_script})")
            print(f"[ml-slurm] Submitted: {job_id} ({sbatch_script})")

        returns: list[JobReturn] = []
        for idx, ov in enumerate(job_overrides):
            ret = JobReturn()
            ret.cfg = OmegaConf.create({"slurm_script": str(sbatch_script), "job_id": job_id})
            ret.overrides = list(ov)
            ret.status = JobStatus.COMPLETED
            ret.return_value = {
                "script": str(sbatch_script),
                "commands": str(commands_file),
                "idx": initial_job_idx + idx,
            }
            returns.append(ret)
        return returns
