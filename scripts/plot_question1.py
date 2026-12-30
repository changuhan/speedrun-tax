"""The table and the two figures of question 1 in the README.

Run from the repo root:
    uv run python scripts/plot_question1.py

Gap = effective robustness (ER) of airbench94 minus ER of ResNet-18, in points.
The four kinds of corruption are the ones in section 8 of notes/preregistration.md.
Prints the table, and writes figures/noise_example.png and figures/gap_by_corruption.png.
"""

import matplotlib.pyplot as plt
import numpy as np

from speedrun_tax.analysis.probit import effective_robustness, fit_all, load_runs
from speedrun_tax.analysis.verdict import welch
from speedrun_tax.data.cifar10 import DATA_ROOT, load_raw
from speedrun_tax.eval.corruptions import C_ROOT, CORRUPTIONS_BENCHMARK, SEVERITIES

KINDS = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "frost", "fog", "brightness"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}
ORANGE, BLUE, GRAY = "#D85A30", "#2A78D6", "0.55"  # airbench94, ResNet-18, no clear difference
PHOTO = 1  # which test image to show: a ship


def slices(names: list[str]) -> list[tuple[str, int]]:
    """All (corruption, severity) pairs of these corruptions."""
    return [(name, severity) for name in names for severity in SEVERITIES]


def clean_acc(runs: list[dict]) -> float:
    """Mean clean accuracy (%) of a group of runs."""
    return 100 * np.mean([run["clean"] for run in runs])


def mean_acc(runs: list[dict], keys: list[tuple[str, int]]) -> float:
    """Mean accuracy (%) of a group of runs on these slices."""
    return 100 * np.mean([run["c"][key] for run in runs for key in keys])


def mean_er(run: dict, fits: dict, keys: list[tuple[str, int]]) -> float:
    """Mean ER of one run on these slices, in points."""
    return 100 * np.mean([effective_robustness(fits[key], run["clean"], run["c"][key]) for key in keys])


def gap(air: list[dict], res: list[dict], fits: dict, names: list[str]) -> tuple[float, float, float]:
    """airbench94 minus ResNet-18: the mean gap, and the low and high end of its Welch 95% interval."""
    keys = slices(names)
    return welch([mean_er(run, fits, keys) for run in air], [mean_er(run, fits, keys) for run in res])


def print_table(air: list[dict], res: list[dict], fits: dict) -> None:
    print("| Test images | airbench94 | ResNet-18 | Gap at the same clean accuracy | 95% interval |")
    print("|---|---|---|---|---|")
    print(f"| clean | {clean_acc(air):.1f}% | {clean_acc(res):.1f}% | | |")
    for label, names in {"all 15 corruptions": CORRUPTIONS_BENCHMARK, **KINDS}.items():
        mid, low, high = gap(air, res, fits, names)
        accs = " | ".join(f"{mean_acc(runs, slices(names)):.1f}%" for runs in (air, res))
        print(f"| {label} | {accs} | {mid:+.1f} points | {low:+.1f} to {high:+.1f} |")


def draw_example(air: list[dict], res: list[dict]) -> None:
    """One photo, clean and with the weakest noise, above the mean accuracy of both models."""
    columns = [("clean", load_raw(DATA_ROOT, train=False)[0][PHOTO], [clean_acc(air), clean_acc(res)])]
    for name, title in (("gaussian_noise", "Gaussian noise"), ("impulse_noise", "impulse noise")):
        noisy = np.load(C_ROOT / f"{name}.npy", mmap_mode="r")[PHOTO]  # the first 10,000 rows are severity 1
        columns.append((f"{title}, severity 1 of 5", noisy, [mean_acc(runs, [(name, 1)]) for runs in (air, res)]))

    fig, axes = plt.subplots(2, 3, figsize=(9, 4.7), height_ratios=[3, 1], layout="constrained")
    for (photo, bars), (title, image, accs) in zip(axes.T, columns, strict=True):
        photo.imshow(image, interpolation="nearest")
        photo.set_title(title, fontsize=12)
        bars.barh([1, 0], accs, color=[ORANGE, BLUE], height=0.62)
        for y, acc in zip([1, 0], accs, strict=True):
            bars.text(acc - 2, y, f"{acc:.0f}%", ha="right", va="center", color="white", weight="bold")
        bars.set_xlim(0, 100)
        for ax in (photo, bars):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
    axes[1, 0].set_yticks([1, 0], ["airbench94", "ResNet-18"], fontsize=11)
    axes[1, 0].tick_params(length=0)
    axes[1, 1].set_xlabel("test accuracy, mean of 10 seeds", fontsize=11)
    fig.savefig("figures/noise_example.png", dpi=170)


def draw_gaps(air: list[dict], res: list[dict], fits: dict) -> None:
    """The gap for each of the 15 corruptions, grouped by kind."""
    fig, ax = plt.subplots(figsize=(8, 5.6), layout="constrained")
    y, ticks = 0.0, {}
    for kind, names in KINDS.items():
        ax.text(12.5, y + (len(names) - 1) / 2, kind, va="center", fontsize=11)
        for (mid, low, high), name in sorted((gap(air, res, fits, [name]), name) for name in names):
            color = BLUE if high < 0 else ORANGE if low > 0 else GRAY
            ax.plot([low, high], [y, y], color=color, linewidth=2)
            ax.plot(mid, y, "o", color=color, markersize=7)
            ticks[y] = name.replace("_", " ")
            y += 1
        y += 0.6
    labels = {BLUE: "ResNet-18 is better", GRAY: "no clear difference", ORANGE: "airbench94 is better"}
    for color, label in labels.items():
        ax.plot([], [], "o-", color=color, linewidth=2, markersize=7, label=label)
    fig.legend(loc="outside upper center", ncols=3, frameon=False, fontsize=11)
    ax.axvline(0, color="0.6", linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.92")
    ax.set_yticks(list(ticks), list(ticks.values()))
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(-34, 12)
    ax.set_xlabel("airbench94 minus ResNet-18 at the same clean accuracy (percentage points)", fontsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig("figures/gap_by_corruption.png", dpi=170)


def main() -> None:
    runs = list(load_runs().values())
    air = [run for run in runs if run["config"][0] == "airbench94"]
    res = [run for run in runs if run["config"][0] == "resnet18"]
    standard = {i: run for i, run in enumerate(runs) if run["config"][0] in ("conv", "resnet18")}
    fits = {(fit["corruption"], fit["severity"]): fit for fit in fit_all(standard)}
    print(f"{len(air)} airbench94 runs, {len(res)} ResNet-18 runs, lines fitted on {len(standard)} standard runs\n")
    print_table(air, res, fits)
    draw_example(air, res)
    draw_gaps(air, res, fits)


if __name__ == "__main__":
    main()
