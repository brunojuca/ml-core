import json
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from ml_core.evaluate import evaluate_run, is_evaluated, pending_runs
from ml_core.submit_eval import main as submit_eval_main
from ml_core.submit_eval import split_args
from ml_core.tracking.query import load_runs_df
from ml_core.tracking.sync import sync_paths
from ml_core.train import run_training
from tests.test_train_eval_sync import _base_cfg


def _profile(tmp_path: Path) -> list[str]:
    return [
        "experiment=eval_exp",
        "cluster=slurm_nvidia",
        "cluster.name=gpu_cluster",
        f"paths.runs_dir={tmp_path / 'runs'}",
        "hydra.launcher.partition=gpulong",
        "hydra.launcher.account=acct",
        "hydra.launcher.container=/containers/base.sif",
        "hydra.launcher.gpus_per_node=0",
        "hydra.launcher.cpus_per_task=8",
        "hydra.launcher.mem_gb=32",
        "hydra.launcher.time=01:00:00",
        "hydra.launcher.array_parallelism=2",
        "hydra.launcher.pack_size=4",
        "hydra.launcher.pack_parallel=true",
    ]


def _train(tmp_path: Path) -> Path:
    csv_path = tmp_path / "split.csv"
    pd.DataFrame(
        {"idx": list(range(12)), "split": ["train"] * 8 + ["val"] * 2 + ["test"] * 2}
    ).to_csv(csv_path, index=False)
    raw = _base_cfg(tmp_path / "runs", csv_path)
    raw["experiment"] = "eval_exp"
    return run_training(OmegaConf.create(raw)).root


def _baseline(tmp_path: Path) -> Path:
    d = tmp_path / "runs" / "eval_exp" / "persistence_case"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(
        "kind: baseline\nexperiment: eval_exp\nrun_id: persistence_case\n", encoding="utf-8"
    )
    (d / "run_metadata.json").write_text(
        json.dumps({"cluster": "local", "choices": {"model": "persistence", "case": "case"}}),
        encoding="utf-8",
    )
    (d / "eval_metrics.json").write_text(json.dumps({"test": {"mse": 0.5}}), encoding="utf-8")
    return d


def test_split_args():
    ov, ev, force, emit = split_args(
        ["cluster=c", "--force", "--emit-sbatch-to", "/tmp/m", "--", "runs/x", "--test"]
    )
    assert ov == ["cluster=c"] and ev == ["runs/x", "--test"] and force and emit == "/tmp/m"


def test_eval_info_skip_done_and_baseline(tmp_path):
    run_dir = _train(tmp_path)
    baseline = _baseline(tmp_path)
    runs = tmp_path / "runs"

    todo, skipped = pending_runs([runs], test=True)
    assert todo == [run_dir] and skipped["baseline"] == [baseline]

    evaluate_run(run_dir, test=True)
    info = json.loads((run_dir / "eval_info.json").read_text(encoding="utf-8"))
    assert info["splits"] == ["train", "val", "test"]
    assert "single" in info["checkpoints"] and info["signature"]

    assert is_evaluated(run_dir, test=True)
    assert not is_evaluated(run_dir, test=False)  # different splits -> different request
    todo, skipped = pending_runs([runs], test=True)
    assert todo == [] and skipped["evaluated"] == [run_dir]
    todo, _ = pending_runs([runs], test=True, skip_done=False)
    assert todo == [run_dir]

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    sync_paths([runs], tracking_uri=uri)
    df = load_runs_df("eval_exp", tracking_uri=uri)
    by_name = df.set_index("tags.mlflow.runName")
    assert by_name.loc["persistence_case", "metrics.eval/test/mse"] == 0.5
    assert by_name.loc["persistence_case", "tags.model"] == "persistence"
    assert by_name.loc["persistence_case", "status"] == "FINISHED"
    assert by_name.loc[run_dir.name, "tags.eval.signature"] == info["signature"]


def test_submit_eval_dry_run(tmp_path, monkeypatch):
    run_dir = _train(tmp_path)
    _baseline(tmp_path)
    monkeypatch.chdir(tmp_path)  # no ./configs: falls back to ml_core.conf
    rc = submit_eval_main(
        [*_profile(tmp_path), "--dry-run", "--", "runs/eval_exp", "--test", "-s", "a.b=1"]
    )
    assert rc == 0
    submit_root = sorted((tmp_path / "runs" / ".slurm").glob("2*"))[-1]
    sbatch = (submit_root / "submit.sbatch").read_text(encoding="utf-8")
    cmds = (submit_root / "commands.sh").read_text(encoding="utf-8").splitlines()
    assert "#SBATCH --job-name=ml-eval" in sbatch
    assert "#SBATCH --account=acct" in sbatch
    assert "--signal" not in sbatch and "--requeue" not in sbatch
    assert "--gpus-per-node" not in sbatch
    assert len(cmds) == 1  # the baseline is not evaluated
    assert cmds[0].startswith("srun --overlap singularity exec --nv")
    assert f"-m ml_core.evaluate {run_dir} --test -s a.b=1" in cmds[0]

    evaluate_run(run_dir, test=True)
    before = sorted((tmp_path / "runs" / ".slurm").glob("2*"))
    assert (
        submit_eval_main([*_profile(tmp_path), "--dry-run", "--", "runs/eval_exp", "--test"]) == 0
    )
    assert sorted((tmp_path / "runs" / ".slurm").glob("2*")) == before  # nothing new to submit
