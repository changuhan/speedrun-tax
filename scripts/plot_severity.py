"""Accuracy against corruption severity: one line per model, one panel per corruption.

Run from the repo root:
    uv run python scripts/plot_severity.py

Writes figures/severity_v0.png from results/results.csv (usable runs only, see load_runs).
"""

from pathlib import Path

import matplotlib.pyplot as plt

from speedrun_tax.analysis.probit import load_runs
from speedrun_tax.eval.corruptions import CORRUPTIONS_V0, SEVERITIES

FIG_PATH = Path("figures/severity_v0.png")
# one shape per model, so the lines can be told apart without colour
MARKERS = ["o", "s", "^", "D", "v"]


def main() -> None:
    runs = load_runs()

    fig, axes = plt.subplots(1, len(CORRUPTIONS_V0), figsize=(9.2, 4.2), sharey=True)
    for ax, corruption in zip(axes, CORRUPTIONS_V0):
        for (run_id, run), marker in zip(runs.items(), MARKERS):
            accs = [run["c"][(corruption, s)] for s in SEVERITIES]
            label = run_id.split("-")[0]
            ax.plot(SEVERITIES, accs, marker=marker, label=label)
        ax.set_title(corruption.replace("_", " "), loc="left")
        ax.set_xlabel("severity")
        ax.set_xticks(SEVERITIES)
    axes[0].set_ylabel("accuracy on 10,000 test images")
    axes[0].legend(frameon=False)
    fig.suptitle(
        "CIFAR-10-C accuracy by severity: one run per model (seed 0)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    FIG_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)
    print(f"saved {FIG_PATH}")


if __name__ == "__main__":
    main()
