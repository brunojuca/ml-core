"""Idempotent Spoke-and-Hub MLflow importer (``ml-sync``).

Supports both single-split runs (one flat MLflow run) and K-fold CV runs (one parent run
with cross-fold mean/std aggregates + nested child run per fold), including runs that were
resumed for additional epochs after an earlier sync.

    ml-sync                         # syncs $ML_RUNS_DIR + $ML_HUB_DIR/synced/
    ml-sync /path/to/runs           # syncs a specific directory or run folder
    ml-sync --watch 60              # live local watch loop
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from mlflow.entities import Metric, Param, RunStatus
from mlflow.tracking import MlflowClient
from typer import Argument, Option, Typer

from ml_core.paths import RunPaths, resolve_hub_dir, resolve_runs_dir, resolve_tracking_uri

app = Typer(help="Ingest offline run bundles into the local MLflow Hub.")

TAG_RUN_ID = "ml_core.run_id"
TAG_FOLD = "ml_core.fold"
TAG_IS_TOP_LEVEL = "ml_core.top_level"
TAG_SYNCED_ROWS = "ml_core.synced_rows"
TAG_SYNCED_SYS_ROWS = "ml_core.synced_sys_rows"
TAG_METADATA = "ml_core.metadata_mtime"
TAG_EVAL_METRICS = "ml_core.eval_metrics_mtime"
TAG_AGG_SIGNATURE = "ml_core.agg_signature"
TAG_EVAL_INFO = "ml_core.eval_info_mtime"


def _batched(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = json.dumps(v) if isinstance(v, (list, dict)) else str(v)
    return out


def _numeric_items(d: dict[str, Any]):
    for k, v in d.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(v):
            yield k, float(v)


def _artifact_root(tracking_uri: str) -> Path:
    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri.removeprefix("sqlite:///"))
        return (db_path.parent / "mlartifacts").resolve()
    return (resolve_hub_dir() / "mlartifacts").resolve()


SKIP_PARAM_PREFIXES = ("hydra.", "paths.", "cluster.", "metrics.")
SKIP_PARAM_KEYS = {
    "run_dir",
    "run_id",
    "base_model",
    "folds",
    "use_slurm_array_as_fold",
    "callbacks",
    "project",
    "data.csv",
    "data.dataset.data_dir",
    "trainer.enable_progress_bar",
    "trainer.log_every_n_steps",
    "trainer.save_last",
    "trainer.auto_resume",
    "trainer.system_metrics_every_n_epochs",
    "trainer.fast_dev_run",
}


def _parse_iso_ms(ts_str: str | None) -> int | None:
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
        return int(dt.timestamp() * 1000)
    except Exception:
        return None


def _format_curve_metric(key: str, prefix: str = "") -> str:
    """Format metric keys with ``/`` sections so MLflow groups charts cleanly."""
    if prefix:
        return f"{prefix}{key}"
    for phase in ("train", "val", "test"):
        if key.startswith(f"{phase}_"):
            return f"{phase}/{key.removeprefix(f'{phase}_')}"
    return key


def _choice_tags(cfg: dict[str, Any], meta: dict[str, Any]) -> dict[str, str]:
    """Derive concise top-level tags (e.g. ``model``, ``case``) for MLflow Group-By & filtering."""
    tags: dict[str, str] = {}
    for k, v in (meta.get("choices") or {}).items():
        if k not in ("project", "cluster", "run_dir", "experiment") and v is not None:
            tags[str(k)] = str(v)

    # Backwards-compatible fallback for runs recorded before choices were stored in metadata
    if "case" not in tags:
        case_cfg = cfg.get("case")
        if isinstance(case_cfg, dict) and case_cfg.get("name"):
            tags["case"] = str(case_cfg["name"])
        elif isinstance(cfg.get("data"), dict) and cfg["data"].get("case"):
            tags["case"] = str(cfg["data"]["case"])

    if "model" not in tags:
        run_base = str(cfg.get("run") or "")
        case_name = tags.get("case", "")
        if case_name and run_base.endswith(f"_{case_name}"):
            tags["model"] = run_base.removesuffix(f"_{case_name}")
        elif isinstance(cfg.get("model"), dict) and cfg["model"].get("_target_"):
            tags["model"] = str(cfg["model"]["_target_"]).rsplit(".", 1)[-1]
    return tags


def _tags_from_metadata(meta: dict[str, Any]) -> dict[str, str]:
    tags: dict[str, str] = {}
    if meta.get("git", {}).get("commit"):
        tags["mlflow.source.git.commit"] = str(meta["git"]["commit"])
        tags["git.dirty"] = str(meta["git"].get("dirty", False))
    if meta.get("dataset", {}).get("csv_sha256"):
        tags["dataset.csv_sha256"] = str(meta["dataset"]["csv_sha256"])
    if meta.get("slurm", {}).get("job_id"):
        tags["slurm.job_id"] = str(meta["slurm"]["job_id"])
    if meta.get("runtime", {}).get("container"):
        tags["runtime.container"] = str(meta["runtime"]["container"])
    if meta.get("runtime", {}).get("setup_mode"):
        tags["setup_mode"] = str(meta["runtime"]["setup_mode"])
    if meta.get("training", {}).get("gpu"):
        tags["hardware.gpu"] = str(meta["training"]["gpu"])
    return tags


class Syncer:
    """Incremental, idempotent sync from on-disk run bundles into MLflow."""

    def __init__(self, tracking_uri: str, log_artifacts: bool = True):
        self.tracking_uri = tracking_uri
        self.client = MlflowClient(tracking_uri=tracking_uri)
        self.artifact_root = _artifact_root(tracking_uri)
        self.log_artifacts = log_artifacts

    def _experiment_id(self, name: str) -> str:
        exp = self.client.get_experiment_by_name(name)
        if exp:
            return exp.experiment_id
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        return self.client.create_experiment(
            name, artifact_location=(self.artifact_root / name).resolve().as_uri()
        )

    def _get_or_create_run(
        self,
        experiment_id: str,
        run_name: str,
        key_tags: dict[str, str],
        extra_tags: dict[str, str] | None = None,
        start_time: int | None = None,
    ):
        flt = " and ".join(f"tags.`{k}` = '{v}'" for k, v in key_tags.items())
        runs = self.client.search_runs([experiment_id], filter_string=flt, max_results=1)
        if runs:
            return runs[0]
        return self.client.create_run(
            experiment_id,
            start_time=start_time,
            run_name=run_name,
            tags={**key_tags, **(extra_tags or {})},
        )

    def _log_metrics(self, run_id: str, metrics: list[Metric]) -> None:
        for chunk in _batched(metrics, 1000):
            self.client.log_batch(run_id, metrics=chunk)

    def _log_values(self, run_id: str, values: dict[str, Any], step: int = 0) -> None:
        now = int(time.time() * 1000)
        batch = [Metric(k, v, now, step) for k, v in _numeric_items(values)]
        if batch:
            self._log_metrics(run_id, batch)

    def _log_file(self, run_id: str, path: Path, artifact_path: str | None = None) -> None:
        if self.log_artifacts and path.exists():
            self.client.log_artifact(run_id, str(path), artifact_path=artifact_path)

    def _log_params_once(self, run, cfg: dict[str, Any], paths: RunPaths) -> None:
        if run.data.params:
            return
        flat_cfg = {
            k: v
            for k, v in _flatten(cfg).items()
            if not k.startswith(SKIP_PARAM_PREFIXES) and k not in SKIP_PARAM_KEYS
        }
        params = [Param(k[:250], v[:5000]) for k, v in flat_cfg.items()]
        for chunk in _batched(params, 100):
            self.client.log_batch(run.info.run_id, params=chunk)
        self._log_file(run.info.run_id, paths.config)

    def _sync_csv(self, run, csv_path: Path, row_tag: str, prefix: str = "") -> bool:
        """Push unsynced CSV rows into MLflow, indexing curves by ``epoch`` when available."""
        synced_rows = int(run.data.tags.get(row_tag, 0))
        try:
            df = pd.read_csv(csv_path)
        except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError):
            return True

        if len(df) < synced_rows:
            return False
        if len(df) == synced_rows:
            return True

        default_ts = int(csv_path.stat().st_mtime * 1000)
        metrics: list[Metric] = []
        for _, row in df.iloc[synced_rows:].iterrows():
            if "epoch" in row and pd.notna(row["epoch"]):
                x_step = int(row["epoch"])
            elif "step" in row and pd.notna(row["step"]):
                x_step = int(row["step"])
            else:
                x_step = 0

            ts = (
                int(row["timestamp_ms"])
                if "timestamp_ms" in row and pd.notna(row["timestamp_ms"])
                else default_ts
            )
            for key, value in row.items():
                if key in ("epoch", "step", "timestamp_ms") or pd.isna(value):
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metrics.append(
                        Metric(_format_curve_metric(key, prefix), float(value), ts, x_step)
                    )

        if metrics:
            self._log_metrics(run.info.run_id, metrics)
        self.client.set_tag(run.info.run_id, row_tag, str(len(df)))
        return True

    @staticmethod
    def _file_sig(path: Path) -> str:
        st = path.stat()
        return f"{st.st_mtime_ns}:{st.st_size}"

    @classmethod
    def _changed(cls, run, tag: str, path: Path) -> bool:
        return path.exists() and run.data.tags.get(tag) != cls._file_sig(path)

    def _mark_synced(self, run_id: str, tag: str, path: Path) -> None:
        self.client.set_tag(run_id, tag, self._file_sig(path))

    def _sync_eval_info(self, run, paths: RunPaths) -> None:
        """Tag the top-level run with how its eval metrics were computed (eval_info.json)."""
        path = paths.eval_info
        if not self._changed(run, TAG_EVAL_INFO, path):
            return
        info = json.loads(path.read_text(encoding="utf-8"))
        run_id = run.info.run_id
        for key in ("signature", "created_at", "setup_mode", "metrics_file", "slurm_job_id"):
            if info.get(key) is not None:
                self.client.set_tag(run_id, f"eval.{key}", str(info[key]))
        self._log_file(run_id, path)
        self._mark_synced(run_id, TAG_EVAL_INFO, path)

    def _sync_unit_contents(
        self,
        experiment_id: str,
        run_name: str,
        key_tags: dict[str, str],
        extra_tags: dict[str, str],
        paths: RunPaths,
        fold: int | None,
        cfg: dict[str, Any] | None = None,
        start_time: int | None = None,
    ):
        run = self._get_or_create_run(
            experiment_id, run_name, key_tags, extra_tags, start_time=start_time
        )
        mlflow_id = run.info.run_id

        if cfg is not None:
            self._log_params_once(run, cfg, paths)

        # Always check CSVs and metadata (even if run was previously FINISHED and later resumed).
        if not self._sync_csv(run, paths.training_log(fold), TAG_SYNCED_ROWS):
            logger.warning(f"{run_name}: metrics.csv shrank; recreating run.")
            self.client.delete_run(mlflow_id)
            run = self._get_or_create_run(
                experiment_id, run_name, key_tags, extra_tags, start_time=start_time
            )
            mlflow_id = run.info.run_id
            if cfg is not None:
                self._log_params_once(run, cfg, paths)
            self._sync_csv(run, paths.training_log(fold), TAG_SYNCED_ROWS)

        self._sync_csv(run, paths.system_metrics(fold), TAG_SYNCED_SYS_ROWS, prefix="system/")

        meta_path = paths.metadata(fold)
        if self._changed(run, TAG_METADATA, meta_path):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for tk, tv in _tags_from_metadata(meta).items():
                self.client.set_tag(mlflow_id, tk, tv)
            if model_stats := meta.get("model"):
                self._log_values(mlflow_id, {f"model/{k}": v for k, v in model_stats.items()})
            if training := meta.get("training"):
                best = training.get("best_epoch_logged_metrics") or {}
                self._log_values(mlflow_id, {f"best/{k}": v for k, v in best.items()})
                self._log_values(mlflow_id, {f"training/{k}": v for k, v in training.items()})
                if training.get("completed") and run.info.status != RunStatus.to_string(
                    RunStatus.FINISHED
                ):
                    run_start = _parse_iso_ms(meta.get("created_at")) or run.info.start_time
                    fit_s = training.get("fit_time_s")
                    end_ms = (
                        run_start + int(round(float(fit_s) * 1000))
                        if run_start is not None and isinstance(fit_s, (int, float))
                        else None
                    )
                    self.client.set_terminated(mlflow_id, "FINISHED", end_time=end_ms)
            self._log_file(mlflow_id, meta_path)
            self._log_file(mlflow_id, paths.git_diff(fold))
            self._mark_synced(mlflow_id, TAG_METADATA, meta_path)

        eval_path = paths.eval_metrics(fold)
        if self._changed(run, TAG_EVAL_METRICS, eval_path):
            eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
            self._log_values(
                mlflow_id,
                {
                    f"eval/{split}/{m}": v
                    for split, vals in eval_data.items()
                    for m, v in vals.items()
                },
            )
            self._log_file(mlflow_id, eval_path)
            self._mark_synced(mlflow_id, TAG_EVAL_METRICS, eval_path)

        return run

    def sync_run_dir(self, run_dir: Path) -> str:
        paths = RunPaths(run_dir.resolve())
        cfg = yaml.safe_load(paths.config.read_text(encoding="utf-8")) or {}
        experiment = str(cfg.get("experiment", paths.root.parent.name))
        run_id = str(cfg.get("run_id", paths.root.name))

        fold_dirs = sorted(
            int(d.name.removeprefix("fold_"))
            for d in paths.root.glob("fold_*")
            if d.is_dir() and d.name.removeprefix("fold_").isdigit()
        )

        sample_meta_path = paths.metadata(fold_dirs[0] if fold_dirs else None)
        meta: dict[str, Any] = (
            json.loads(sample_meta_path.read_text(encoding="utf-8"))
            if sample_meta_path.exists()
            else {}
        )
        cluster = str(meta.get("cluster", cfg.get("cluster", {}).get("name", "local")))
        run_key = f"{cluster}:{experiment}:{run_id}"
        experiment_id = self._experiment_id(experiment)

        start_ms = _parse_iso_ms(meta.get("created_at"))
        base_tags = {
            "project": str(meta.get("project", cfg.get("project", "unknown"))),
            "cluster": cluster,
            "run_dir": str(paths.root),
            **_choice_tags(cfg, meta),
            **_tags_from_metadata(meta),
        }

        if not fold_dirs:
            run = self._sync_unit_contents(
                experiment_id=experiment_id,
                run_name=run_id,
                key_tags={TAG_RUN_ID: run_key, TAG_FOLD: "single"},
                extra_tags={**base_tags, TAG_IS_TOP_LEVEL: "true"},
                paths=paths,
                fold=None,
                cfg=cfg,
                start_time=start_ms,
            )
            self._sync_eval_info(run, paths)
            # Baselines have no training to finish: mark them done once they have metrics.
            if (
                cfg.get("kind") == "baseline"
                and paths.eval_metrics(None).exists()
                and run.info.status != RunStatus.to_string(RunStatus.FINISHED)
            ):
                self.client.set_terminated(run.info.run_id, "FINISHED")
            logger.info(f"Synced [{cluster}] {experiment}/{run_id} (single split)")
            return run.info.run_id

        parent = self._get_or_create_run(
            experiment_id,
            run_id,
            {TAG_RUN_ID: run_key, TAG_FOLD: "all"},
            extra_tags={**base_tags, TAG_IS_TOP_LEVEL: "true"},
            start_time=start_ms,
        )
        parent_id = parent.info.run_id
        self._log_params_once(parent, cfg, paths)
        if model_stats := meta.get("model"):
            self._log_values(parent_id, {f"model/{k}": v for k, v in model_stats.items()})

        fold_evals: dict[int, dict[str, dict[str, float]]] = {}
        sig_parts: list[str] = []
        for k in fold_dirs:
            fold_meta_path = paths.metadata(k)
            fold_start = (
                _parse_iso_ms(
                    json.loads(fold_meta_path.read_text(encoding="utf-8")).get("created_at")
                )
                if fold_meta_path.exists()
                else start_ms
            )
            self._sync_unit_contents(
                experiment_id=experiment_id,
                run_name=f"fold_{k}",
                key_tags={TAG_RUN_ID: run_key, TAG_FOLD: str(k)},
                extra_tags={"mlflow.parentRunId": parent_id, TAG_IS_TOP_LEVEL: "false"},
                paths=paths,
                fold=k,
                start_time=fold_start,
            )
            ep = paths.eval_metrics(k)
            if ep.exists():
                fold_evals[k] = json.loads(ep.read_text(encoding="utf-8"))
                sig_parts.append(f"{k}:{self._file_sig(ep)}")

        signature = "|".join(sig_parts)
        if fold_evals and parent.data.tags.get(TAG_AGG_SIGNATURE) != signature:
            agg_metrics: dict[str, float] = {}
            for split in ("train", "val", "test"):
                entries = [m[split] for m in fold_evals.values() if split in m]
                if not entries:
                    continue
                for metric_name in entries[0]:
                    vals = [
                        e[metric_name]
                        for e in entries
                        if metric_name in e and not math.isnan(e[metric_name])
                    ]
                    if vals:
                        agg_metrics[f"eval/{split}/{metric_name}/mean"] = float(np.mean(vals))
                        agg_metrics[f"eval/{split}/{metric_name}/std"] = float(np.std(vals, ddof=0))
            self._log_values(parent_id, agg_metrics)
            self.client.set_tag(parent_id, TAG_AGG_SIGNATURE, signature)
            if parent.info.status != RunStatus.to_string(RunStatus.FINISHED):
                self.client.set_terminated(parent_id, "FINISHED")

        self._sync_eval_info(parent, paths)
        logger.info(f"Synced [{cluster}] {experiment}/{run_id} ({len(fold_dirs)} folds)")
        return parent_id


def find_run_dirs(roots: list[Path]) -> list[Path]:
    found: set[Path] = set()
    for root in roots:
        root = root.expanduser().resolve()
        if not root.exists():
            continue
        if (root / "config.yaml").exists():
            found.add(root)
            continue
        for cfg_path in root.rglob("config.yaml"):
            if "mlartifacts" in cfg_path.parts or ".hydra" in cfg_path.parts:
                continue
            found.add(cfg_path.parent)
    return sorted(found)


def sync_paths(
    paths: list[Path],
    tracking_uri: str | None = None,
    log_artifacts: bool = True,
) -> list[str]:
    uri = resolve_tracking_uri(tracking_uri)
    syncer = Syncer(uri, log_artifacts=log_artifacts)
    return [syncer.sync_run_dir(run_dir) for run_dir in find_run_dirs(paths)]


@app.command()
def main(
    paths: Annotated[
        list[Path] | None,
        Argument(help="Run dirs or root folders. Default: $ML_RUNS_DIR and $ML_HUB_DIR/synced"),
    ] = None,
    tracking_uri: Annotated[
        str | None,
        Option(
            envvar="MLFLOW_TRACKING_URI", help="MLflow store URI (default: ~/.ml-hub/mlflow.db)"
        ),
    ] = None,
    watch: Annotated[int | None, Option(help="Re-sync every N seconds (Ctrl+C to stop)")] = None,
    no_artifacts: Annotated[
        bool,
        Option("--no-artifacts", help="Skip copying small metadata/eval JSONs into mlartifacts"),
    ] = False,
) -> None:
    uri = resolve_tracking_uri(tracking_uri)
    targets = paths or [resolve_runs_dir(), resolve_hub_dir() / "synced"]
    syncer = Syncer(uri, log_artifacts=not no_artifacts)
    logger.info(f"MLflow Hub URI: {uri}")

    while True:
        for run_dir in find_run_dirs(targets):
            try:
                syncer.sync_run_dir(run_dir)
            except Exception as exc:
                logger.exception(f"Failed to sync {run_dir}: {exc}")
        if watch is None:
            break
        time.sleep(watch)


if __name__ == "__main__":
    app()
