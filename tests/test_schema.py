import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from ml_core.schema import validate_config


def _valid_base():
    return {
        "experiment": "exp",
        "run": "r1",
        "seed": 42,
        "data": {
            "csv": "data.csv",
            "dataset": {"_target_": "my_proj.MyDataset"},
            "loader": {"batch_size": 16},
        },
        "model": {"_target_": "torch.nn.Identity"},
        "criterion": {"_target_": "torch.nn.MSELoss"},
        "optimizer": {"_target_": "torch.optim.AdamW", "lr": 1e-3},
        "normalization": {"input": None, "output": None},
        "trainer": {"max_epochs": 10, "patience": None, "precision": "32"},
    }


def test_validate_config_accepts_explicit_valid_config():
    cfg = validate_config(OmegaConf.create(_valid_base()))
    assert cfg.trainer.max_epochs == 10
    assert cfg.trainer.patience is None
    assert cfg.normalization.output is None


@pytest.mark.parametrize(
    "drop_path",
    [
        ("trainer", "patience"),
        ("trainer", "max_epochs"),
        ("trainer", "precision"),
        ("normalization", "output"),
        ("normalization", "input"),
        ("criterion",),
        ("optimizer",),
        ("seed",),
        ("data", "loader", "batch_size"),
    ],
)
def test_validate_config_rejects_missing_required_fields(drop_path):
    raw = _valid_base()
    node = raw
    for key in drop_path[:-1]:
        node = node[key]
    del node[drop_path[-1]]

    with pytest.raises(ValueError, match="Missing required config field"):
        validate_config(OmegaConf.create(raw))


def test_validate_config_catches_typos():
    raw = _valid_base()
    raw["trainer"]["max_epchs"] = 5  # nested typo!
    with pytest.raises(ConfigKeyError):
        validate_config(OmegaConf.create(raw))

    raw_top = _valid_base()
    raw_top["schedulr"] = {"_target_": "torch.optim.lr_scheduler.StepLR"}  # top-level typo!
    with pytest.raises(ConfigKeyError):
        validate_config(OmegaConf.create(raw_top))

    raw_mode = _valid_base()
    raw_mode["monitor_mode"] = "invalid_mode"
    with pytest.raises(ValueError, match="monitor_mode"):
        validate_config(OmegaConf.create(raw_mode))


def test_validate_config_allows_registered_hydra_domain_groups():
    raw = _valid_base()
    raw["case"] = {"name": "multi_angle_shocks", "domain_padding": 0.1}
    raw["hydra"] = {"runtime": {"choices": {"case": "multi_angle_shocks", "model": "fno"}}}

    cfg = validate_config(OmegaConf.create(raw))
    assert cfg.case.name == "multi_angle_shocks"
    assert cfg.case.domain_padding == 0.1

    # Unregistered top-level key alongside a valid Hydra group must still fail!
    raw["unregistered_typo"] = 123
    with pytest.raises(ConfigKeyError):
        validate_config(OmegaConf.create(raw))
