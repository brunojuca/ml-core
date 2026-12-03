import pytest
import torch

from ml_core.normalizers import (
    ImageNet,
    Log10,
    NormalizedModel,
    Normalizer,
    PerChannel,
    Standardize,
)


def test_standardize_roundtrip_and_constant_channel():
    x = torch.randn(8, 2, 16, 16) * 5.0 + 3.0
    x[:, 1] = 7.0  # constant channel must not divide by zero

    norm = Standardize(channels=2)
    assert norm.needs_fit()
    norm.update(x[:4])
    norm.update(x[4:])
    norm.finalize()
    assert not norm.needs_fit()

    z = norm.normalize(x)
    assert torch.allclose(z[:, 0].mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(z[:, 0].std(unbiased=False), torch.tensor(1.0), atol=1e-4)
    assert torch.allclose(norm.denormalize(z), x, atol=1e-4)


def test_log10_roundtrip_and_domain_guard():
    norm = Log10(offset=1e-3)
    x = torch.tensor([[[[0.0, 1.0, 100.0]]]])
    assert torch.allclose(norm.denormalize(norm.normalize(x)), x, atol=1e-5)

    with pytest.raises(ValueError):
        Log10(offset=0.0).normalize(torch.tensor([0.0, 1.0]))


def test_per_channel_and_normalized_model():
    x = torch.rand(4, 2, 8, 8) + 0.5
    norm = PerChannel(channels=2, normalizers=[Standardize(channels=1), Log10()])
    assert norm.needs_fit()
    norm.update(x)
    norm.finalize()
    assert not norm.needs_fit()
    assert torch.allclose(norm.denormalize(norm.normalize(x)), x, atol=1e-4)

    model = NormalizedModel(torch.nn.Identity(), norm, Normalizer())
    out = model(x)
    assert out.shape == x.shape

    im_norm = ImageNet(channels=1, max_value=255.0)
    assert not im_norm.needs_fit()
