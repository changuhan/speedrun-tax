"""Check the CIFAR-10-C folder before using it.

Three checks: the 19 corruption files are all there, each holds 50,000 uint8 images
of 32 x 32 x 3, and labels.npy is the CIFAR-10 test labels repeated five times.
Exits with code 1 if anything is wrong, so a command chained after it with && does not run.

Run from the repo root:
    uv run python scripts/check_cifar10c.py
"""

from pathlib import Path

import numpy as np

from speedrun_tax.data.cifar10 import load_raw
from speedrun_tax.eval.corruptions import C_ROOT, CORRUPTIONS_ALL


def main() -> None:
    ok = True

    # check 1: the folder holds exactly the 19 names in CORRUPTIONS_ALL (4-2)
    names = sorted(p.stem for p in Path(C_ROOT).glob("*.npy") if p.stem != "labels")
    if names == sorted(CORRUPTIONS_ALL):
        print(f"check 1: all {len(names)} names match CORRUPTIONS_ALL")
    else:
        print("check 1: names differ from CORRUPTIONS_ALL")
        print("  missing:", sorted(set(CORRUPTIONS_ALL) - set(names)))
        print("  not expected:", sorted(set(names) - set(CORRUPTIONS_ALL)))
        ok = False

    # check 2: every file is (50000, 32, 32, 3) uint8 (4-3)
    for name in CORRUPTIONS_ALL:
        images = np.load(C_ROOT / f"{name}.npy", mmap_mode="r")
        if images.shape == (50000, 32, 32, 3) and images.dtype == np.uint8:
            print(f"check 2: {name} ok")
        else:
            print(f"check 2: {name} WRONG: {images.shape} {images.dtype}")
            ok = False

    # check 3: labels.npy is the test labels repeated five times (4-4)
    labels = np.load(C_ROOT / "labels.npy")
    _, y_test = load_raw(Path("data"), train=False)
    if labels.shape == (50000,) and np.array_equal(labels, np.tile(y_test, 5)):
        print("check 3: labels are the test labels repeated five times")
    else:
        print(f"check 3: labels WRONG: shape {labels.shape}")
        ok = False

    if ok:
        print("ALL OK")
    else:
        print("PROBLEM FOUND")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
