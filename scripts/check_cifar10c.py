from pathlib import Path

import numpy as np

from speedrun_tax.data.cifar10 import load_raw

labels = np.load("data/CIFAR-10-C/labels.npy")
fog = np.load("data/CIFAR-10-C/fog.npy", mmap_mode="r")
_, y_test = load_raw(Path("data"), train=False)

print(
    "fog:",
    fog.shape,
    fog.dtype,
    "| labels:",
    labels.shape,
    labels.dtype,
    "| y_test:",
    y_test.dtype,
)
print("labels[:10000] == y_test:", np.array_equal(labels[:10000], y_test))
print("block 1 == block 2:", np.array_equal(labels[:10000], labels[10000:20000]))
