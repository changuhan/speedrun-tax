"""Accuracy on the line: one probit fit per (corruption, severity), a scatter, and ER for test models.

Run from the repo root:
    uv run python scripts/plot_probit.py                   # every usable run goes into the fit
    uv run python scripts/plot_probit.py --test-arch conv  # conv runs stay out of the fit; each gets an ER
    uv run python scripts/plot_probit.py --fit-arch conv resnet18 --name conv_family  # only conv nets in the fit

Writes results/probit_fits_<n>models.csv and figures/probit_<n>models[_test-<arch>].png,
and with --test-arch also results/er_test-<arch>.csv.
With --name the first two are results/line_<name>.csv and figures/probit_<name>.png.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from speedrun_tax.analysis.probit import (
    CONFIG_KEYS,
    effective_robustness,
    fit_all,
    load_runs,
    predict_shift_acc,
    probit,
)

MARKERS = ["o", "s", "^", "D", "v"]  # severity 1..5; the shape repeats the colour, so greyscale still works


def arch_of(run: dict) -> str:
    return run["config"][CONFIG_KEYS.index("arch")]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()} for row in rows)


def set_percent_ticks(ax) -> None:
    """Axes are in probit units; label them with the accuracies they stand for (at most 8 ticks)."""
    for get_lim, set_ticks in ((ax.get_xlim, ax.set_xticks), (ax.get_ylim, ax.set_yticks)):
        lo, hi = get_lim()
        for step in (0.05, 0.10, 0.20):
            keep = [c for c in np.round(np.arange(step, 1.0, step), 2) if lo <= probit(c) <= hi]
            if len(keep) <= 8:
                break
        set_ticks(probit(np.array(keep)), [f"{c:.0%}" for c in keep])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-arch", help="runs of this arch stay out of the fit; each gets an ER against the line")
    # two new options. nargs="+" takes one or more values and gives a list; an option not given is None.
    parser.add_argument("--fit-arch", nargs="+", help="only runs of these archs go into the fit")
    parser.add_argument("--name", help="name for the output files, for example conv_family")
    args = parser.parse_args()

    runs = load_runs()
    fit_runs = {k: r for k, r in runs.items() if arch_of(r) != args.test_arch}
    # keep only the wanted archs. Filter fit_runs, not runs, so test_runs below can still find its arch.
    if args.fit_arch:
        fit_runs = {k: r for k, r in fit_runs.items() if arch_of(r) in args.fit_arch}
    test_runs = {k: r for k, r in runs.items() if arch_of(r) == args.test_arch}
    if args.test_arch and not test_runs:
        raise SystemExit(f"no usable runs with arch {args.test_arch!r} (clean + cifar10c rows, not -dirty)")

    print(f"fit on {len(fit_runs)} runs: {', '.join(fit_runs)}")
    fits = fit_all(fit_runs)
    print(f"{'corruption':15s} {'sev':>3s} {'n':>3s} {'slope':>6s} {'icpt':>6s} {'r':>6s}")
    for f in fits:
        print(f"{f['corruption']:15s} {f['severity']:3d} {f['n_models']:3d} "
              f"{f['slope']:6.2f} {f['intercept']:6.2f} {f['r']:6.3f}")
    # with --name the csv is results/line_<name>.csv; without it, the old name.
    fits_path = Path(f"results/line_{args.name}.csv" if args.name else f"results/probit_fits_{len(fit_runs)}models.csv")
    write_csv(fits_path, fits)
    saved = [fits_path]

    if test_runs:
        er_rows = []
        for run_id, r in test_runs.items():
            for f in fits:
                key = (f["corruption"], f["severity"])
                if key in r["c"]:
                    er_rows.append({
                        "run_id": run_id, "corruption": key[0], "severity": key[1], "clean": r["clean"],
                        "predicted": predict_shift_acc(f, r["clean"]), "actual": r["c"][key],
                        "er_points": 100 * effective_robustness(f, r["clean"], r["c"][key]),
                    })
        print(f"\nER of {args.test_arch} runs against the {len(fit_runs)}-model line "
              "(accuracy points; negative = below the line)")
        print(f"{'run_id':28s} {'corruption':15s} {'sev':>3s} {'clean':>6s} {'pred':>6s} {'actual':>6s} {'ER':>6s}")
        for e in er_rows:
            print(f"{e['run_id']:28s} {e['corruption']:15s} {e['severity']:3d} {e['clean']:6.4f} "
                  f"{e['predicted']:6.4f} {e['actual']:6.4f} {e['er_points']:+6.2f}")
        er_path = Path(f"results/er_test-{args.test_arch}.csv")
        write_csv(er_path, er_rows)
        saved.append(er_path)

    # figure: one panel per corruption, one colour + marker per severity; open markers = test runs
    severities = sorted({f["severity"] for f in fits})
    colors = dict(zip(severities, plt.cm.Blues(np.linspace(0.6, 1.0, len(severities)))))
    markers = dict(zip(severities, MARKERS))
    fit_list, test_list = list(fit_runs.values()), list(test_runs.values())
    x_fit = probit(np.array([r["clean"] for r in fit_list]))
    x_all = probit(np.array([r["clean"] for r in fit_list + test_list]))
    grid = np.linspace(x_all.min() - 0.1, x_all.max() + 0.1, 50)

    corruptions = sorted({f["corruption"] for f in fits})
    ncols = min(len(corruptions), 4)
    nrows = math.ceil(len(corruptions) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.2 * nrows), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(corruptions):]:
        ax.set_visible(False)
    for ax, corruption in zip(axes, corruptions):
        ax.plot(grid, grid, ls="--", lw=1, color="0.55")
        for f in (f for f in fits if f["corruption"] == corruption):
            sev, color = f["severity"], colors[f["severity"]]
            ax.plot(grid, f["intercept"] + f["slope"] * grid, lw=1, color=color)
            y_fit = probit(np.array([r["c"][(corruption, sev)] for r in fit_list]))
            ax.scatter(x_fit, y_fit, s=22, marker=markers[sev], color=color, zorder=3)
            for r in test_list:
                if (corruption, sev) in r["c"]:
                    ax.scatter(probit(r["clean"]), probit(r["c"][(corruption, sev)]), s=60, marker=markers[sev],
                               facecolor="white", edgecolor=color, linewidth=1.6, zorder=4)
        ax.set_title(corruption.replace("_", " "), loc="left")
    for ax in axes[(nrows - 1) * ncols:]:
        ax.set_xlabel("clean test accuracy (probit scale)")
    for ax in axes[::ncols]:
        ax.set_ylabel("CIFAR-10-C accuracy (probit scale)")
    for ax in axes[:len(corruptions)]:
        set_percent_ticks(ax)

    first = corruptions[0]
    slope_of = {f["severity"]: f["slope"] for f in fits if f["corruption"] == first}
    handles = [Line2D([], [], color=colors[s], marker=markers[s], lw=1, label=f"severity {s}: slope {slope_of[s]:.2f}")
               for s in severities]
    handles.append(Line2D([], [], color="0.55", ls="--", lw=1, label="y = x (no drop)"))
    if test_list:
        handles.append(Line2D([], [], color="0.3", marker="o", markerfacecolor="white", lw=0,
                              label=f"open marker: {args.test_arch} (not in fit)"))
    axes[0].legend(handles=handles, fontsize=8, frameon=False, loc="upper left",
                   title=f"slopes: {first.replace('_', ' ')}" if len(corruptions) > 1 else None, title_fontsize=8)
    fig.suptitle(f"Accuracy on the line: fit on {len(fit_runs)} standard models, one line per severity"
                 + (f", {args.test_arch} as test points" if test_list else ""), x=0.01, ha="left")
    # leave the top 2% of the figure for the title, which used to overlap the first panel's name.
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    # with --name the figure is figures/probit_<name>.png; without it, the old name.
    fig_name = args.name if args.name else f"{len(fit_runs)}models"
    fig_path = Path(f"figures/probit_{fig_name}" + (f"_test-{args.test_arch}" if test_list else "") + ".png")
    fig_path.parent.mkdir(exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    saved.append(fig_path)
    print("\nsaved " + ", ".join(map(str, saved)))


if __name__ == "__main__":
    main()
