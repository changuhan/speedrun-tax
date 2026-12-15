"""Tests for eval/corruptions.py on tiny fake CIFAR-10-C files, so no real data is needed."""

import numpy as np
import torch

from speedrun_tax.data.cifar10 import normalize, to_float_chw
from speedrun_tax.eval.corruptions import (
    corruption_accuracy,
    load_corruption,
    severity_slice,
)
from speedrun_tax.models.mlp import MLP
from speedrun_tax.train import evaluate_accuracy

MEAN = torch.tensor([0.49, 0.48, 0.45])
STD = torch.tensor([0.25, 0.24, 0.26])


def make_fake_c(tmp_path, n=40):
    """A fake corruption file with the real layout: n 'clean' images repeated five times (uint8, N x 32 x 32 x 3)."""
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)
    labels = rng.integers(0, 10, size=n).astype(np.uint8)
    np.save(tmp_path / "fake.npy", np.tile(images, (5, 1, 1, 1)))
    np.save(tmp_path / "labels.npy", np.tile(labels, 5))
    return images, labels


def test_load_corruption_matches_clean_preprocessing(tmp_path):
    images, labels = make_fake_c(tmp_path)
    x, y = load_corruption("fake", MEAN, STD, root=tmp_path)
    assert x.shape == (200, 3, 32, 32) and x.dtype == torch.float32
    assert y.shape == (200,) and y.dtype == torch.int64
    # the first block must be prepared exactly like the clean test set
    assert torch.allclose(x[:40], normalize(to_float_chw(images), MEAN, STD))
    assert torch.equal(y[:40], torch.from_numpy(labels).long())


def test_severity_slice_picks_the_right_block():
    idx = torch.arange(50)  # index numbers as fake data, easy to trace
    for s in range(1, 6):
        xs, ys = severity_slice(idx, idx, s)
        assert xs.tolist() == list(range((s - 1) * 10, s * 10))
        assert torch.equal(xs, ys)


def test_clean_repeated_five_times_gives_clean_accuracy(tmp_path):
    images, labels = make_fake_c(tmp_path)
    x, y = load_corruption("fake", MEAN, STD, root=tmp_path)
    torch.manual_seed(0)
    model = MLP(hidden_dim=16)
    x_clean = normalize(to_float_chw(images), MEAN, STD)
    clean_acc = evaluate_accuracy(model, x_clean, torch.from_numpy(labels).long())
    for s in range(1, 6):
        assert corruption_accuracy(model, x, y, s) == clean_acc
