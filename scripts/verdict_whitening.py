from statistics import mean

from plot_question1 import KINDS, gap

from speedrun_tax.analysis.probit import fit_all, load_runs
from speedrun_tax.analysis.verdict import primary_number, welch

GROUPS = {
    "A": ("airbench94", "9.9", "11.5"),
    "C": ("airbench94-nowhiten", "25.0", "9.0"),
    "C, settings of A": ("airbench94-nowhiten", "9.9", "11.5"),
}


def main() -> None:
    runs = load_runs()
    fits = fit_all({k: r for k, r in runs.items() if r["config"][0] in ("conv", "resnet18")})

    groups = {name: [] for name in GROUPS}
    for run in runs.values():
        arch, _, epochs, lr, *_ = run["config"]
        for name, setting in GROUPS.items():
            if (arch, epochs, lr) == setting:
                groups[name].append(run)


    numbers = {}
    for name, group in groups.items():
        numbers[name] = [primary_number(run, fits) for run in group]
        clean = 100 * mean(run["clean"] for run in group)
        print(f"{name:17s} n={len(group):2d}  clean {clean:.2f}%  mean ER {mean(numbers[name]):+.2f}")


    for name in ("C, settings of A", "C"):
        diff, low, high = welch(numbers["A"], numbers[name])

        print(f"A minus {name}: {diff:+.2f} points, 95% interval {low:+.2f} to {high:+.2f}")

    if high < 0:
        print("verdict: whitening lowers robustness")
    else:
        print("verdict: not shown, the interval is not below 0")

    by_slice = {(f["corruption"], f["severity"]): f for f in fits}
    for kind, names in KINDS.items():
        diff, low, high = gap(groups["A"], groups["C"], by_slice, names)
        print(f"  {kind:8s} {diff:+.1f}  ({low:+.1f} to {high:+.1f})")


if __name__ == "__main__":
    main()




