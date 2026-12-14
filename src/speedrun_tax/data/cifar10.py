from pathlib import Path

import numpy as np
import torch
import torchvision

DATA_ROOT = Path("data")  # repo root 기준 → 항상 repo root에서 `uv run`으로 실행


def load_raw(root: Path, train: bool) -> tuple[np.ndarray, np.ndarray]:
    """Output: images uint8 (N, 32, 32, 3), labels int64 (N,)."""
    if train:
        trainset = torchvision.datasets.CIFAR10(root=root, train=True, download=True)
        X_train = trainset.data
        y_train = np.array(trainset.targets)
        return X_train, y_train
    else:
        testset = torchvision.datasets.CIFAR10(root=root, train=False, download=True)
        X_test = testset.data
        y_test = np.array(testset.targets)
        return X_test, y_test


def to_float_chw(images: np.ndarray) -> torch.Tensor:
    """Input: uint8 (N, H, W, C), 0–255. Output: float32 (N, C, H, W), 0–1."""
    x = (torch.from_numpy(images).to(torch.float32)) / 255
    y = torch.permute(x, (0, 3, 1, 2)).contiguous()

    return y


def channel_mean_std(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Input: (N, C, H, W). Output: mean (C,), std (C,) over all images and pixels."""
    mean_c = torch.mean(x, dim=(0, 2, 3))
    std_c = torch.std(x, dim=(0, 2, 3))

    return mean_c, std_c


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """(x - mean) / std, channel by channel. Same shape as x. # z-score norm"""
    mean = mean.view(1, 3, 1, 1)
    std = std.view(1, 3, 1, 1)
    norm = (x - mean) / std
    return norm


def load_cifar10(root: Path = DATA_ROOT) -> dict[str, torch.Tensor]:
    """Stats from train only, applied to train and test.
    Keys: x_train, y_train, x_test, y_test, mean, std."""
    train_images, train_labels = load_raw(root, True)
    x_train = to_float_chw(train_images)
    mean, std = channel_mean_std(x_train)

    test_images, test_labels = load_raw(root, False)
    x_test = to_float_chw(test_images)

    return {
        "x_train": normalize(x_train, mean, std),
        "y_train": torch.from_numpy(train_labels),
        "x_test": normalize(x_test, mean, std),
        "y_test": torch.from_numpy(test_labels),
        "mean": mean,
        "std": std,
    }
