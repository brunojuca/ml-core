import shutil

import mlflow
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import Dataset
from typer.testing import CliRunner

from ml_core.evaluate import app as eval_app
from ml_core.evaluate import evaluate_run
from ml_core.tracking.query import load_runs_df
from ml_core.tracking.sync import sync_paths
from ml_core.train import run_training


class SyntheticFieldDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool = True, root_dir: str | None = None):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.root_dir = root_dir

    def __len__(self) -> int:
        return len(self.df)

    def describe(self, idx: int) -> str:
        return f"item_{int(self.df.iloc[idx]['idx'])}"

    def __getitem__(self, idx: int):
        if self.root_dir is not None:
            marker = f"{self.root_dir}/marker.txt"
            with open(marker, encoding="utf-8") as f:
                scale = float(f.read().strip())
        else:
            scale = 2.0
        v = float(self.df.iloc[idx]["idx"]) / 10.0 + 0.1
        x = torch.full((1, 8, 8), v, dtype=torch.float32)
        y = scale * x + 0.5
        return x, y


class TinyConvNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1):
        super().__init__()
        self.net = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _base_cfg(runs_dir, csv_path):
    return {
        "project": "test-proj",
        "experiment": "single_split_exp",
        "run": "tiny_conv",
        "run_suffix": "s1",
        "seed": 42,
        "cluster": {"name": "local"},
        "paths": {"runs_dir": str(runs_dir)},
        "data": {
            "csv": str(csv_path),
            "split_col": "split",
            "k_folds": None,
            "dataset": {"_target_": "tests.test_train_eval_sync.SyntheticFieldDataset"},
            "loader": {"batch_size": 2, "num_workers": 0},
        },
        "model": {
            "_target_": "tests.test_train_eval_sync.TinyConvNet",
            "in_channels": 1,
            "out_channels": 1,
        },
        "normalization": {
            "input": {"_target_": "ml_core.normalizers.Standardize"},
            "output": {"_target_": "ml_core.normalizers.Standardize"},
        },
        "criterion": {"_target_": "torch.nn.MSELoss"},
        "optimizer": {"_target_": "torch.optim.AdamW", "lr": 1e-2},
        "scheduler": None,
        "metrics": {
            "mse": {"_target_": "torchmetrics.MeanSquaredError"},
        },
        "trainer": {
            "max_epochs": 2,
            "patience": None,
            "precision": "32",
            "accelerator": "cpu",
            "devices": 1,
            "num_nodes": 1,
            "strategy": "auto",
            "enable_progress_bar": False,
            "log_every_n_steps": 1,
            "save_last": True,
            "auto_resume": True,
            "system_metrics_every_n_epochs": 1,
        },
    }


def test_single_split_train_sync_resume_eval_and_resync(tmp_path):
    csv_path = tmp_path / "split.csv"
    pd.DataFrame(
        {
            "idx": list(range(12)),
            "split": ["train"] * 8 + ["val"] * 2 + ["test"] * 2,
        }
    ).to_csv(csv_path, index=False)

    runs_dir = tmp_path / "runs"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    cfg = OmegaConf.create(_base_cfg(runs_dir, csv_path))

    # 1. Train 2 epochs and sync to MLflow (marks MLflow run FINISHED)
    paths = run_training(cfg)
    assert paths.checkpoint(None).exists()
    assert paths.last_checkpoint(None).exists()
    assert paths.system_metrics(None).exists()
    assert paths.metadata(None).exists()

    ids_initial = sync_paths([runs_dir], tracking_uri=tracking_uri)
    df_initial = load_runs_df("single_split_exp", tracking_uri=tracking_uri)
    assert df_initial.iloc[0]["metrics.training/epochs_run"] == 2.0

    # 2. Resume the ALREADY-SYNCED & FINISHED run to 4 epochs and re-sync!
    # Also verify crash-safe CSV recovery if a previous resume was SIGKILLed after CSVLogger
    # deleted metrics.csv (simulated by moving metrics.csv -> metrics.csv.prior).
    metrics_csv = paths.training_log(None)
    metrics_csv.rename(metrics_csv.with_suffix(".csv.prior"))
    assert not metrics_csv.exists()

    cfg.trainer.max_epochs = 4
    paths = run_training(cfg)

    # Re-running again at max_epochs=4 (0 new epochs) must NOT wipe metrics.csv
    paths = run_training(cfg)

    hist = pd.read_csv(paths.training_log(None))
    epochs_seen = set(hist["epoch"].dropna().astype(int).tolist())
    assert {0, 1, 2, 3}.issubset(epochs_seen)
    assert not metrics_csv.with_suffix(".csv.prior").exists()

    # 3. Evaluate with a richer post-hoc metrics YAML not logged during training
    eval_metrics_yaml = tmp_path / "eval_metrics.yaml"
    eval_metrics_yaml.write_text(
        "mse:\n  _target_: torchmetrics.MeanSquaredError\n"
        "rel_l2:\n  _target_: ml_core.metrics.RelativeL2Error\n"
        "r2:\n  _target_: ml_core.metrics.PooledR2Score\n",
        encoding="utf-8",
    )
    res = evaluate_run(paths.root, test=True, metrics_file=eval_metrics_yaml)
    assert paths.eval_metrics(None).exists()
    assert "rel_l2" in res["aggregate"]["test"]
    assert "r2" in res["aggregate"]["test"]

    # 4. Re-sync into MLflow Hub and verify epochs 0..3, updated epochs_run, and no 'epoch' metric
    ids_resumed = sync_paths([runs_dir], tracking_uri=tracking_uri)
    assert ids_initial == ids_resumed

    df = load_runs_df("single_split_exp", tracking_uri=tracking_uri)
    assert len(df) == 1
    assert df.iloc[0]["metrics.training/epochs_run"] == 4.0
    assert "metrics.training/best_epoch" in df.columns
    assert "metrics.eval/test/rel_l2" in df.columns
    assert "metrics.system/ram_pct" in df.columns
    assert "metrics.epoch" not in df.columns

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    val_hist = client.get_metric_history(ids_resumed[0], "val/loss")
    assert {m.step for m in val_hist} == {0, 1, 2, 3}


def test_monitor_mode_max_with_lr_scheduler(tmp_path):
    csv_path = tmp_path / "split.csv"
    pd.DataFrame(
        {
            "idx": list(range(12)),
            "split": ["train"] * 8 + ["val"] * 2 + ["test"] * 2,
        }
    ).to_csv(csv_path, index=False)

    runs_dir = tmp_path / "runs"
    raw = _base_cfg(runs_dir, csv_path)
    raw["run_suffix"] = "max_r2"
    raw["monitor"] = "val_r2"
    raw["monitor_mode"] = "max"
    raw["metrics"] = {"r2": {"_target_": "ml_core.metrics.PooledR2Score"}}
    raw["scheduler"] = {
        "_target_": "torch.optim.lr_scheduler.CosineAnnealingLR",
        "T_max": 3,
        "interval": "epoch",
    }
    raw["trainer"]["max_epochs"] = 3

    paths = run_training(OmegaConf.create(raw))
    assert paths.checkpoint(None).exists()
    meta = pd.read_json(paths.metadata(None), typ="series")
    assert meta["training"]["epochs_run"] == 3
    assert "val_r2" in meta["training"]["best_epoch_logged_metrics"]


def test_cross_machine_path_rebasing_and_batch_eval_cli(tmp_path, monkeypatch):
    # Simulate training on a remote cluster path (orig_data), then moving data to local_data
    orig_data = tmp_path / "remote_cluster_scratch" / "data"
    (orig_data / "sub").mkdir(parents=True)
    (orig_data / "sub" / "marker.txt").write_text("2.0\n", encoding="utf-8")
    csv_path = orig_data / "sub" / "split.csv"
    pd.DataFrame(
        {
            "idx": list(range(10)),
            "split": ["train"] * 6 + ["val"] * 2 + ["test"] * 2,
        }
    ).to_csv(csv_path, index=False)

    runs_dir = tmp_path / "runs"
    for suffix in ("r1", "r2"):
        raw = _base_cfg(runs_dir, csv_path)
        raw["experiment"] = "batch_exp"
        raw["run_suffix"] = suffix
        raw["paths"]["data_dir"] = str(orig_data)
        raw["data"]["dataset"]["root_dir"] = str(orig_data / "sub")
        raw["trainer"]["max_epochs"] = 1
        run_training(OmegaConf.create(raw))

    # Relocate dataset to simulate pulling runs onto laptop with a different $ML_DATA_ROOT
    local_data = tmp_path / "laptop_data"
    shutil.move(str(orig_data), str(local_data))
    assert not orig_data.exists()
    monkeypatch.setenv("ML_DATA_ROOT", str(local_data))

    runner = CliRunner()
    result = runner.invoke(eval_app, [str(runs_dir / "batch_exp"), "--test"])
    assert result.exit_code == 0, result.output
    assert "tiny_conv_r1" in result.output
    assert "tiny_conv_r2" in result.output
    assert (runs_dir / "batch_exp" / "tiny_conv_r1" / "eval_metrics.json").exists()
    assert (runs_dir / "batch_exp" / "tiny_conv_r2" / "eval_metrics.json").exists()


def test_kfold_cv_train_eval_and_sync(tmp_path):
    csv_path = tmp_path / "kfold.csv"
    pd.DataFrame({"idx": list(range(12)), "fold": [i % 3 for i in range(12)]}).to_csv(
        csv_path, index=False
    )

    runs_dir = tmp_path / "runs"
    cfg = OmegaConf.create(
        {
            "project": "test-proj",
            "experiment": "kfold_exp",
            "run": "tiny_cv",
            "run_suffix": "cv1",
            "seed": 42,
            "folds": [0, 1],
            "cluster": {"name": "local"},
            "paths": {"runs_dir": str(runs_dir)},
            "data": {
                "csv": str(csv_path),
                "fold_col": "fold",
                "k_folds": 3,
                "dataset": {"_target_": "tests.test_train_eval_sync.SyntheticFieldDataset"},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "model": {
                "_target_": "tests.test_train_eval_sync.TinyConvNet",
                "in_channels": 1,
                "out_channels": 1,
            },
            "normalization": {
                "input": {"_target_": "ml_core.normalizers.Standardize"},
                "output": {"_target_": "ml_core.normalizers.Standardize"},
            },
            "criterion": {"_target_": "torch.nn.MSELoss"},
            "optimizer": {"_target_": "torch.optim.AdamW", "lr": 1e-2},
            "scheduler": None,
            "metrics": {"rel_l2": {"_target_": "ml_core.metrics.RelativeL2Error"}},
            "trainer": {
                "max_epochs": 2,
                "patience": None,
                "precision": "32",
                "accelerator": "cpu",
                "devices": 1,
                "num_nodes": 1,
                "strategy": "auto",
                "enable_progress_bar": False,
                "log_every_n_steps": 1,
                "save_last": True,
                "auto_resume": False,
                "system_metrics_every_n_epochs": 1,
            },
        }
    )

    paths = run_training(cfg)
    assert paths.checkpoint(0).exists()
    assert paths.checkpoint(1).exists()

    evaluate_run(paths.root, test=True)
    tracking_uri = f"sqlite:///{tmp_path / 'cv.db'}"
    sync_paths([runs_dir], tracking_uri=tracking_uri)

    df = load_runs_df("kfold_exp", tracking_uri=tracking_uri, top_level_only=True)
    assert len(df) == 1
    assert "metrics.eval/test/rel_l2/mean" in df.columns
    assert "metrics.eval/test/rel_l2/std" in df.columns


def test_metrics_space_normalized_scores_in_loss_units(tmp_path):
    """``metrics_space: normalized`` reports metrics on normalized tensors (= the loss)."""
    csv_path = tmp_path / "split.csv"
    pd.DataFrame(
        {"idx": list(range(12)), "split": ["train"] * 8 + ["val"] * 2 + ["test"] * 2}
    ).to_csv(csv_path, index=False)

    results = {}
    for space in ("physical", "normalized"):
        cfg = _base_cfg(tmp_path / f"runs_{space}", csv_path)
        cfg["metrics_space"] = space
        cfg["trainer"]["max_epochs"] = 1
        paths = run_training(OmegaConf.create(cfg))
        results[space] = evaluate_run(paths.root, test=True)["units"][None]["test"]

    norm = results["normalized"]
    # MSE on normalized tensors equals the MSE loss on normalized targets.
    assert abs(norm["mse"] - norm["loss"]) < 1e-6
    # Physical MSE differs by the output std^2 (targets have std != 1 here).
    assert abs(results["physical"]["mse"] - results["physical"]["loss"]) > 1e-6


def test_metrics_space_is_validated():
    import pytest

    from ml_core.schema import validate_config

    cfg = _base_cfg("runs", "split.csv")
    cfg["metrics_space"] = "z"
    with pytest.raises(ValueError, match="metrics_space"):
        validate_config(OmegaConf.create(cfg))


def test_metrics_yaml_keeps_interpolations(tmp_path):
    """A metrics file may refer to the run config; it resolves once attached to cfg.metrics."""
    from ml_core.evaluate import _load_metrics_yaml

    (tmp_path / "base.yaml").write_text("mse:\n  _target_: torchmetrics.MeanSquaredError\n")
    (tmp_path / "m.yaml").write_text(
        "defaults:\n  - base\n  - _self_\nper_field:\n  names: ${data.targets}\n"
    )
    metrics = _load_metrics_yaml(tmp_path / "m.yaml")
    cfg = OmegaConf.create({"data": {"targets": ["pressure", "velocity"]}})
    cfg.metrics = metrics
    assert list(cfg.metrics.per_field.names) == ["pressure", "velocity"]
    assert cfg.metrics.mse._target_ == "torchmetrics.MeanSquaredError"
