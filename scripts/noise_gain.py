"""Noise gain of the first layer: airbench94 with whitening (A) and without it (C)."""

from pathlib import Path
from statistics import mean

import torch

from speedrun_tax.data.cifar10 import load_cifar10
from speedrun_tax.eval.noise_gain import noise_gain


GROUPS = {
    "A": ("airbench94-s", 9.9),
    "C": ("airbench94-nowhiten-s", 25.0),
    "C, settings of A": ("airbench94-nowhiten-s", 9.9),
}


def main() -> None:
    images = load_cifar10()["x_train"][:5000]

    for name, (start, epochs) in GROUPS.items():
        gains = []
        for path in sorted(Path("checkpoints").glob(f"{start}*.pt")):
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            if ckpt["meta"]["epochs"] != epochs:
                continue
            weight = ckpt['state']['0.weight'].float()
            gains.append(noise_gain(weight, images))
        print(f"{name:17s} n={len(gains):2d}  mean {mean(gains):.1f}  from {min(gains):.1f} to {max(gains):.1f}")


if __name__ == "__main__":
    main()
