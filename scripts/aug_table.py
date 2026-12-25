"""One row per conv32 run: seed, augment, clean accuracy, mean CIFAR-10-C accuracy.

Run from the repo root:
    uv run python scripts/aug_table.py

Writes results/aug_conv32.csv from results/results.csv (usable runs only, see load_runs).
"""

import csv
from pathlib import Path

from speedrun_tax.analysis.probit import load_runs

OUT_PATH = Path("results/aug_conv32.csv")

def main() -> None:
    runs = load_runs()
    rows = []

    for run in runs.values():
        arch, width, _epochs, _lr, _batch_size, seed, aug = run["config"]
        if arch != "conv" or width != "32":
            continue
        clean = run["clean"]
        c_values = run["c"].values()
        c_mean = sum(c_values) / len(c_values)
        rows.append((int(seed), aug, clean, round(c_mean, 4)))

    rows.sort()
    assert len(rows) == 6, len(rows)

    with OUT_PATH.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "augment", "clean", "c_mean"])
        writer.writerows(rows)

    for row in rows:
        print(*row, sep=",")


if __name__ == "__main__":
    main()
