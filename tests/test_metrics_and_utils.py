import math

import pandas as pd
import pytest
import torch

from ml_core.metrics import PooledR2Score, RelativeL2Error, SampleSSIM
from ml_core.utils import extract_best_metrics_from_csv, is_global_zero_env


def test_pooled_r2_on_small_magnitude_targets():
    # Standard torchmetrics R2Score returns 0 on variance < 1e-4; PooledR2Score stays exact.
    target = torch.linspace(0.0, 1e-5, 64).reshape(4, 1, 4, 4)
    preds = target + 1e-7
    metric = PooledR2Score()
    metric.update(preds[:2], target[:2])
    metric.update(preds[2:], target[2:])
    r2 = float(metric.compute())
    assert 0.99 < r2 <= 1.0


def test_relative_l2_and_gradient_relative_l2():
    x = torch.linspace(0.0, 1.0, 64).reshape(1, 1, 8, 8)
    y = 2.0 * x
    m_val = RelativeL2Error(gradient=False)
    m_grad = RelativeL2Error(gradient=True)
    m_val.update(x, y)
    m_grad.update(x, y)
    assert abs(float(m_val.compute()) - 0.5) < 1e-6
    assert abs(float(m_grad.compute()) - 0.5) < 1e-6


def test_relative_l2_sample_vs_global_reduction():
    # Two samples with different target norms and different relative errors:
    # sample 0: target = [1, 0], pred = [0, 0] -> err_norm=1, ref_norm=1 -> rel=1.0
    # sample 1: target = [2, 0], pred = [2, 0] -> err_norm=0, ref_norm=2 -> rel=0.0
    # sample mean = (1.0 + 0.0) / 2 = 0.5
    # global pooled = sqrt(1^2 + 0^2) / sqrt(1^2 + 2^2) = 1 / sqrt(5)
    target = torch.tensor([[[1.0, 0.0]], [[2.0, 0.0]]])
    preds = torch.tensor([[[0.0, 0.0]], [[2.0, 0.0]]])

    m_sample = RelativeL2Error(reduction="sample")
    m_global = RelativeL2Error(reduction="global")
    for i in range(2):
        m_sample.update(preds[i : i + 1], target[i : i + 1])
        m_global.update(preds[i : i + 1], target[i : i + 1])

    assert abs(float(m_sample.compute()) - 0.5) < 1e-6
    assert abs(float(m_global.compute()) - 1.0 / math.sqrt(5.0)) < 1e-6

    with pytest.raises(ValueError, match="reduction"):
        RelativeL2Error(reduction="invalid")  # type: ignore[arg-type]


def test_sample_ssim_float32_and_bfloat16():
    target = torch.rand(2, 1, 16, 16, dtype=torch.float32) * 100.0 - 50.0
    m32 = SampleSSIM()
    m32.update(target, target)
    assert abs(float(m32.compute()) - 1.0) < 1e-5

    m_bf16 = SampleSSIM()
    m_bf16.update(target.to(torch.bfloat16), target.to(torch.bfloat16))
    assert abs(float(m_bf16.compute()) - 1.0) < 1e-3


def test_is_global_zero_env_and_extract_best_metrics(tmp_path, monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("SLURM_PROCID", raising=False)
    assert is_global_zero_env()

    monkeypatch.setenv("SLURM_PROCID", "0")
    assert is_global_zero_env()
    monkeypatch.setenv("SLURM_PROCID", "2")
    assert not is_global_zero_env()

    csv_path = tmp_path / "metrics.csv"
    pd.DataFrame(
        {
            "epoch": [0, 1, 2],
            "val_loss": [0.9, 0.3, 0.5],
            "val_r2": [0.1, 0.85, 0.7],
            "train_loss": [1.0, 0.4, 0.35],
        }
    ).to_csv(csv_path, index=False)

    best_ep_min, best_min = extract_best_metrics_from_csv(csv_path, monitor="val_loss", mode="min")
    assert best_ep_min == 1
    assert best_min["val_loss"] == 0.3

    best_ep_max, best_max = extract_best_metrics_from_csv(csv_path, monitor="val_r2", mode="max")
    assert best_ep_max == 1
    assert best_max["val_r2"] == 0.85
