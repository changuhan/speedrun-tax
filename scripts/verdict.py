"""Question 1 of notes/preregistration.md: does airbench94 score below the line?

Run from the repo root:
    uv run python scripts/verdict.py

Fits the 95 lines on the conv and ResNet-18 runs in results/results.csv and prints each run's
primary number. Once airbench94 runs are in results.csv, it also prints the verdict.
"""

from speedrun_tax.analysis.probit import fit_all, load_runs
from speedrun_tax.analysis.verdict import decide, primary_number, welch
from speedrun_tax.results import read_rows


def main() -> None:
    runs = load_runs()
    groups = {arch: {k: r for k, r in runs.items() if r["config"][0] == arch}
              for arch in ("conv", "resnet18", "airbench94")}
    standard = {**groups["conv"], **groups["resnet18"]}
    fits = fit_all(standard)
    print(f"{len(fits)} lines, fitted on {len(standard)} standard runs")

    # section 6: each clean accuracy must be within 0.1 points of the one measured in training
    trained = {r["run_id"]: float(r["acc"]) for r in read_rows("results/airbench94_runs.csv")}
    for run_id, run in groups["airbench94"].items():
        gap = round(100 * abs(run["clean"] - trained[run_id]), 2)
        if gap > 0.1:
            raise SystemExit(f"{run_id}: clean accuracy is {gap} points away from training. Fix the evaluation first.")

    numbers = {arch: [primary_number(r, fits) for r in group.values()] for arch, group in groups.items()}
    for arch, values in numbers.items():
        print(f"{arch:10s} n={len(values):2d}  " + "  ".join(f"{v:+.2f}" for v in values))

    if not numbers["airbench94"]:
        print("no airbench94 run is scored yet, so there is no verdict")
        return
    diff, low, high = welch(numbers["airbench94"], numbers["resnet18"])
    print(f"airbench94 minus ResNet-18: {diff:+.2f} points, 95% interval {low:+.2f} to {high:+.2f}")
    print(f"verdict: {decide(low, high)}")


if __name__ == "__main__":
    main()
