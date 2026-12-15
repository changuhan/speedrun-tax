"""CIFAR-10-C v0: accuracy of a trained model on corrupted copies of the CIFAR-10 test set.

One file per corruption, e.g. data/CIFAR-10-C/fog.npy: uint8 (50000, 32, 32, 3).
It is the 10,000 test images five times over, one block per severity:
    rows     0-9999  = severity 1 (mildest)
    rows 10000-19999 = severity 2
    ...
    rows 40000-49999 = severity 5 (strongest)
labels.npy (50000,) is the test labels repeated five times (checked on 12-14 in scripts/check_cifar10c.py).

v0 uses the two corruptions unpacked so far: fog and gaussian_noise.

After you finish each function, run the tests (from the repo root):
    uv run pytest tests/test_corruptions.py
"""

from pathlib import Path

import numpy as np
import torch

from speedrun_tax.data.cifar10 import normalize, to_float_chw
from speedrun_tax.train import evaluate_accuracy

C_ROOT = Path("data/CIFAR-10-C")
CORRUPTIONS_V0 = ["fog", "gaussian_noise"]
SEVERITIES = [1, 2, 3, 4, 5]


def load_corruption(
    name: str, mean: torch.Tensor, std: torch.Tensor, root: Path = C_ROOT
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one corruption file and prepare it exactly like the clean test set.

    Inputs:
    - name: file name without .npy, e.g. "fog"
    - mean, std: (3,) channel stats of the TRAINING set, i.e. data["mean"] and data["std"]
    - root: folder that holds <name>.npy and labels.npy

    Returns: x (50000, 3, 32, 32) float32 normalized, y (50000,) int64

    Hint: load_cifar10() in data/cifar10.py does the same steps for the clean test set.
    """

    images, labels = np.load(root / f"{name}.npy"), np.load(root / "labels.npy")
    x_float = to_float_chw(images)
    x = normalize(x_float, mean, std)
    y = torch.from_numpy(labels).long()

    return x, y


def severity_slice(
    x: torch.Tensor, y: torch.Tensor, severity: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The block of rows for one severity (1 to 5). Each block has len(x) // 5 rows.

    Example with 50,000 rows (n = 10,000): severity 1 -> rows [0, 10000), severity 3 -> rows [20000, 30000).
    """
    ### START CODE HERE ### (≈ 3 lines)
    # 1. n = number of rows in one block
    n = len(x) // 5
    start = (severity - 1) * n
    x = x[start : start + n]
    y = y[start : start + n]

    return x, y


def corruption_accuracy(
    model, x: torch.Tensor, y: torch.Tensor, severity: int
) -> float:
    """Accuracy of model on one severity block of one corruption (10,000 images for the real files)."""
    ### START CODE HERE ### (≈ 2 lines)
    # Use the two functions you already have: severity_slice, then evaluate_accuracy.
    x_s, y_s = severity_slice(x, y, severity=severity)
    return evaluate_accuracy(model, x_s, y_s, batch_size=1000)
    ### END CODE HERE ###
