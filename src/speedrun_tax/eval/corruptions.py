"""CIFAR-10-C: accuracy of a trained model on corrupted copies of the CIFAR-10 test set.

One file per corruption, e.g. data/CIFAR-10-C/fog.npy: uint8 (50000, 32, 32, 3).
It is the 10,000 test images five times over, one block per severity:
    rows     0-9999  = severity 1 (mildest)
    rows 10000-19999 = severity 2
    ...
    rows 40000-49999 = severity 5 (strongest)
labels.npy (50000,) is the test labels repeated five times (checked in scripts/check_cifar10c.py).

CORRUPTIONS_BENCHMARK: the 15 benchmark corruptions (noise, blur, weather, digital)uv run ruff check src scripts tests.
CORRUPTIONS_EXTRA: 4 more files in the download, for validation; kept apart from the benchmark.
CORRUPTIONS_ALL: both lists, 19 names; evaluate_all scores a model on all of them.
CORRUPTIONS_V0: the two used in week 1 (fog and gaussian_noise).
"""

from pathlib import Path

import numpy as np
import torch

from speedrun_tax.data.cifar10 import normalize, to_float_chw
from speedrun_tax.train import evaluate_accuracy

C_ROOT = Path("data/CIFAR-10-C")
CORRUPTIONS_BENCHMARK = [
    # noise
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    # blur
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    # weather
    "snow",
    "frost",
    "fog",
    "brightness",
    # digital
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]
# released with CIFAR-10-C for validation, so kept apart from the benchmark
CORRUPTIONS_EXTRA = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]
CORRUPTIONS_ALL = CORRUPTIONS_BENCHMARK + CORRUPTIONS_EXTRA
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
    n = len(x) // 5
    start = (severity - 1) * n
    x = x[start : start + n]
    y = y[start : start + n]

    return x, y


def corruption_accuracy(
    model, x: torch.Tensor, y: torch.Tensor, severity: int
) -> float:
    """Accuracy of model on one severity block of one corruption (10,000 images for the real files)."""
    x_s, y_s = severity_slice(x, y, severity=severity)
    return evaluate_accuracy(model, x_s, y_s, batch_size=1000)


def evaluate_all(
    model,
    mean: torch.Tensor,
    std: torch.Tensor,
    corruptions: list[str] = CORRUPTIONS_ALL,
    root: Path = C_ROOT,
) -> dict[tuple[str, int], float]:
    """Accuracy of model on every (corruption, severity): 95 numbers for all 19 corruptions.

    One file is loaded at a time, since one file is 614 MB as float32.
    Returns {(corruption, severity): accuracy}, e.g. {("fog", 1): 0.3984, ...}
    """
    accs = {}

    for name in corruptions:
        x, y = load_corruption(name, mean, std, root=root)
        for severity in SEVERITIES:
            accs[(name, severity)] = corruption_accuracy(model, x, y, severity=severity)

    return accs
