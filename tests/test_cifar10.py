import numpy as np
import pytest
import torch

from speedrun_tax.models.airbench import CIFAR_MEAN, CIFAR_STD

from speedrun_tax.data.cifar10 import (
    DATA_ROOT,
    channel_mean_std,
    load_cifar10,
    to_float_chw,
)

needs_data = pytest.mark.skipif(
    not (DATA_ROOT / "cifar-10-batches-py").exists(),
    reason="CIFAR-10 is not downloaded",
)


@pytest.fixture(scope="module")
def cifar():
    return load_cifar10()


def test_to_float_chw_layout():
    """Synthetic uint8 (2, 4, 5, 3) -> shape (2, 3, 4, 5), float32, values 0-1,
    and every pixel satisfies out[n, c, h, w] == fake[n, h, w, c] / 255."""
    fake = np.arange(2 * 4 * 5 * 3, dtype=np.uint8).reshape(2, 4, 5, 3)  # values 0..119, all different

    out = to_float_chw(fake)
    assert out.shape == (2, 3, 4, 5)
    assert out.dtype == torch.float32
    assert out.min() >= 0
    assert out.max() <= 1
    for n, h, w, c in np.ndindex(fake.shape):
        assert out[n, c, h, w].item() == pytest.approx(fake[n, h, w, c] / 255)


@needs_data
def test_shapes(cifar):
    """x_train (50000, 3, 32, 32), y_train (50000,), x_test (10000, 3, 32, 32), y_test (10000,)."""

    assert cifar['x_train'].shape == (50000, 3, 32, 32)
    assert cifar['y_train'].shape == (50000,)
    assert cifar['x_test'].shape == (10000, 3, 32, 32)
    assert cifar['y_test'].shape == (10000,)


@needs_data
def test_dtypes(cifar):
    """Images float32, labels int64."""

    assert cifar['x_train'].dtype == torch.float32
    assert cifar['y_train'].dtype == torch.int64
    assert cifar['x_test'].dtype == torch.float32
    assert cifar['y_test'].dtype == torch.int64


@needs_data
def test_train_is_normalized(cifar):
    """Train: per-channel mean ~ 0 and std ~ 1 (atol 1e-3)."""
    mean, std = channel_mean_std(cifar["x_train"])
    torch.testing.assert_close(mean, torch.zeros(3), rtol=0, atol=1e-3)
    torch.testing.assert_close(std, torch.ones(3), rtol=0, atol=1e-3)


@needs_data
def test_class_counts(cifar):
    """5,000 images per class in train, 1,000 in test."""
    train_counts = torch.bincount(cifar["y_train"], minlength=10)
    test_counts = torch.bincount(cifar["y_test"], minlength=10)
    assert train_counts.tolist() == [5000] * 10
    assert test_counts.tolist() == [1000] * 10

@needs_data
def test_normalization_matches_airbench(cifar):
    assert torch.allclose(cifar["mean"], CIFAR_MEAN, atol=1e-4, rtol=0)
    assert torch.allclose(cifar["std"], CIFAR_STD, atol=1e-4, rtol=0)
