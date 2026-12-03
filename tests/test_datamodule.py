import pandas as pd
import pytest
import torch
from torch.utils.data import Dataset

from ml_core.data import SplitDataModule


class DummyDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool = True, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        v = float(self.df.iloc[idx]["val"])
        return torch.full((1, 8, 8), v), torch.full((1, 8, 8), v * 2.0)


def test_standard_split_mode_and_leakage_guard(tmp_path):
    csv_ok = tmp_path / "split.csv"
    pd.DataFrame(
        {
            "val": list(range(10)),
            "group": [f"g{i}" for i in range(10)],
            "split": ["train"] * 6 + ["val"] * 2 + ["test"] * 2,
        }
    ).to_csv(csv_ok, index=False)

    dm = SplitDataModule(
        {
            "csv": str(csv_ok),
            "split_col": "split",
            "group_col": "group",
            "k_folds": None,
            "dataset": {"_target_": "tests.test_datamodule.DummyDataset"},
            "loader": {"batch_size": 2, "num_workers": 0},
        }
    )
    assert len(dm.train_df) == 6
    assert len(dm.val_df) == 2
    assert len(dm.test_df) == 2
    assert dm.channels() == (1, 1)


def test_kfold_mode_and_group_leakage_guard(tmp_path):
    csv_ok = tmp_path / "ok.csv"
    pd.DataFrame(
        {
            "val": list(range(15)),
            "group": [f"g{i // 5}" for i in range(15)],
            "fold": [i // 5 for i in range(15)],
        }
    ).to_csv(csv_ok, index=False)

    dm = SplitDataModule(
        {
            "csv": str(csv_ok),
            "fold_col": "fold",
            "group_col": "group",
            "k_folds": 3,
            "dataset": {"_target_": "tests.test_datamodule.DummyDataset"},
            "loader": {"batch_size": 2, "num_workers": 0},
        },
        fold=0,
    )
    assert len(dm.train_df) == 5
    assert len(dm.val_df) == 5
    assert len(dm.test_df) == 5
    assert not dm.val_dataset.augment

    csv_bad = tmp_path / "bad.csv"
    pd.DataFrame(
        {"val": [0, 1, 2], "group": ["leaked", "leaked", "clean"], "fold": [0, 1, 2]}
    ).to_csv(csv_bad, index=False)

    with pytest.raises(ValueError, match="Data leakage detected"):
        SplitDataModule(
            {
                "csv": str(csv_bad),
                "fold_col": "fold",
                "group_col": "group",
                "k_folds": 3,
                "dataset": {"_target_": "tests.test_datamodule.DummyDataset"},
            },
            fold=0,
        )


def test_missing_manifest_csv_raises_friendly_error(tmp_path):
    missing_csv = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="Dataset manifest CSV not found"):
        SplitDataModule(
            {
                "csv": str(missing_csv),
                "split_col": "split",
                "k_folds": None,
                "dataset": {"_target_": "tests.test_datamodule.DummyDataset"},
            }
        )


def test_misspelled_group_col_raises(tmp_path):
    csv_ok = tmp_path / "ok.csv"
    pd.DataFrame(
        {"val": [0, 1, 2], "group": ["a", "b", "c"], "split": ["train", "val", "test"]}
    ).to_csv(csv_ok, index=False)
    with pytest.raises(ValueError, match="not a column of the manifest"):
        SplitDataModule(
            {
                "csv": str(csv_ok),
                "split_col": "split",
                "group_col": "gruop",
                "k_folds": None,
                "dataset": {"_target_": "tests.test_datamodule.DummyDataset"},
                "loader": {"batch_size": 1, "num_workers": 0},
            }
        )
