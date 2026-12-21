"""Tests for eval/corruptions.py on tiny fake CIFAR-10-C files, so no real data is needed."""

import numpy as np
import torch

from speedrun_tax.data.cifar10 import normalize, to_float_chw
from speedrun_tax.eval.corruptions import (
    CORRUPTIONS_ALL,
    CORRUPTIONS_BENCHMARK,
    CORRUPTIONS_EXTRA,
    CORRUPTIONS_V0,
    SEVERITIES,
    corruption_accuracy,
    evaluate_all,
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


# ---- v1: all 19 corruptions and evaluate_all ----

N_FAKE = 20  # images per severity block in the fake folder


def make_fake_folder(tmp_path, names=CORRUPTIONS_ALL, n=N_FAKE):
    """A fake CIFAR-10-C folder: one file per name (different random images in each) and one labels.npy.

    The labels are not one block repeated five times: block s holds 2 * s zeros,
    so every severity has its own share of label 0 (0.1, 0.2, 0.3, 0.4, 0.5 for n = 20).
    """
    rng = np.random.default_rng(1)
    blocks = []
    for s in SEVERITIES:
        block = rng.integers(1, 10, size=n).astype(np.uint8)  # labels 1-9 ...
        block[: 2 * s] = 0  # ... then 2 * s of them become 0
        blocks.append(block)
    labels = np.concatenate(blocks)
    np.save(tmp_path / "labels.npy", labels)
    for name in names:
        images = rng.integers(0, 256, size=(5 * n, 32, 32, 3), dtype=np.uint8)
        np.save(tmp_path / f"{name}.npy", images)
    return labels


def always_class_0(xb):
    """A 'model' that ignores the image and always answers class 0."""
    logits = torch.zeros(len(xb), 10)
    logits[:, 0] = 1.0
    return logits


def bright_or_dark(xb):
    """A 'model' that looks at one number per image: class 1 if the top-left red value is above 0, else class 0."""
    logits = torch.zeros(len(xb), 10)
    logits[:, 0] = 0.5
    logits[:, 1] = (xb[:, 0, 0, 0] > 0).float()  # 1.0 beats 0.5, 0.0 loses to it
    return logits


def test_corruption_lists():
    extras = {"speckle_noise", "gaussian_blur", "spatter", "saturate"}
    assert len(CORRUPTIONS_BENCHMARK) == 15
    assert set(CORRUPTIONS_EXTRA) == extras
    assert CORRUPTIONS_ALL == CORRUPTIONS_BENCHMARK + CORRUPTIONS_EXTRA
    assert len(set(CORRUPTIONS_ALL)) == 19  # no name twice
    assert set(CORRUPTIONS_V0) <= set(CORRUPTIONS_BENCHMARK)


def test_evaluate_all_gives_95_accuracies(tmp_path):
    make_fake_folder(tmp_path)
    accs = evaluate_all(always_class_0, MEAN, STD, root=tmp_path)
    assert len(accs) == 95
    assert set(accs) == {(name, s) for name in CORRUPTIONS_ALL for s in SEVERITIES}
    assert all(isinstance(a, float) for a in accs.values())


def test_always_class_0_scores_the_share_of_label_0(tmp_path):
    labels = make_fake_folder(tmp_path)
    accs = evaluate_all(always_class_0, MEAN, STD, root=tmp_path)
    for s in SEVERITIES:
        block = labels[(s - 1) * N_FAKE : s * N_FAKE]
        share = int((block == 0).sum()) / N_FAKE  # 0.1, 0.2, 0.3, 0.4, 0.5
        for name in CORRUPTIONS_ALL:
            assert accs[(name, s)] == share


def test_each_key_holds_the_accuracy_of_its_own_file(tmp_path):
    names = ["fog", "snow", "spatter"]
    make_fake_folder(tmp_path, names=names)
    # make the labels equal to this model's answers on fog: fog must then score 1.0 at every severity,
    # and the other two files (different random images) cannot
    x_fog, _ = load_corruption("fog", MEAN, STD, root=tmp_path)
    answers = bright_or_dark(x_fog).argmax(dim=1)
    np.save(tmp_path / "labels.npy", answers.numpy().astype(np.uint8))

    accs = evaluate_all(bright_or_dark, MEAN, STD, corruptions=names, root=tmp_path)
    assert len(accs) == 15  # only the three files asked for were loaded
    for s in SEVERITIES:
        assert accs[("fog", s)] == 1.0
        assert accs[("snow", s)] < 1.0
        assert accs[("spatter", s)] < 1.0
