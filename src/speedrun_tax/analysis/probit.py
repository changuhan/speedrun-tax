"""Accuracy on the line: fit probit(shift acc) = intercept + slope * probit(clean acc) across standard models.

One line per (corruption, severity). Everything comes from results/results.csv:
a run is one trained model (one run_id). Its clean row gives x, its cifar10c rows give y.

After you finish each function, run the tests (from the repo root):
    uv run pytest tests/test_probit.py
"""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import norm

RESULTS = Path("results/results.csv")
CONFIG_KEYS = ("arch", "width", "epochs", "lr", "batch_size", "seed")


def probit(p):
    """PROVIDED. Inverse of the standard normal CDF: 0.5 -> 0, 0.8413 -> 1.0. Works on floats and arrays."""
    return norm.ppf(p)


def load_runs(path: Path = RESULTS) -> dict[str, dict]:
    """One entry per usable run.

    Usable: the run has a clean row AND at least one cifar10c row, and its git_commit does not end in "-dirty".
    If several usable runs share a config (the CONFIG_KEYS values), keep the one that comes LAST in the file.

    Returns {run_id: {"config": tuple of CONFIG_KEYS values, "clean": float, "c": {(corruption, severity): float}}}
    with severity as an int.
    """
    runs = {}

    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            run_id = row["run_id"]

            run = runs.setdefault(
                run_id,
                {
                    "config": tuple(row[k] for k in CONFIG_KEYS),
                    "clean": None,
                    "c": {},
                    "dirty": False
                }
            )

            if row["git_commit"].endswith("-dirty"):
                run["dirty"] = True
                continue

            acc = float(row["acc"])

            if row["eval_set"] == "clean":
                run["clean"] = acc
            else:
                corruption = row["corruption"]
                severity = int(row["severity"])

                run["c"][(corruption, severity)] = acc

    usable = {}

    for run_id, run in runs.items():

        if run["clean"] is None:
            continue

        if not run["c"]:
            continue

        if run["dirty"]:
            continue

        usable[run["config"]] = (run_id, run)

    return {
        run_id: {
            "config": run["config"],
            "clean": run["clean"],
            "c": run["c"]
        }
        for run_id, run in usable.values()
    }

def fit_line(x, y) -> tuple[float, float, float]:
    """Least-squares line y = intercept + slope * x. Returns (slope, intercept, r) as Python floats."""
    slope, intercept = np.polyfit(x, y, deg=1)
    r = np.corrcoef(x, y)[0, 1]
    return float(slope), float(intercept), float(r)


def fit_all(runs: dict[str, dict]) -> list[dict]:
    """One fit per (corruption, severity) that every run has. Both axes in probit units.

    Returns a list of {"corruption", "severity", "n_models", "slope", "intercept", "r"},
    sorted by corruption, then severity.
    """
    fit = []
    keys = set.intersection(*(set(r["c"]) for r in runs.values()))
    x = probit(np.array([r["clean"] for r in runs.values()]))

    for key in sorted(keys):
        y = probit(np.array([r["c"][key] for r in runs.values()]))

        slope, intercept, r_value = fit_line(x, y)

        fit.append(
        {
        "corruption": key[0],
        "severity": key[1],
        "n_models": len(runs),
        "slope": slope,
        "intercept": intercept,
        "r": r_value
        }
    )

    return fit


def predict_shift_acc(fit: dict, clean_acc: float) -> float:
    """Shift accuracy the line expects at this clean accuracy: into probit space, along the line, back out.

    fit is one dict from fit_all (it has "slope" and "intercept"). Return a Python float.
    """
    ### START CODE HERE ### (≈ 1 line)
    # norm.cdf is the way back out of probit space (the inverse of norm.ppf).
    return float(norm.cdf(
        fit["slope"] * norm.ppf(clean_acc) + fit["intercept"]
    ))
    ### END CODE HERE ###


def effective_robustness(fit: dict, clean_acc: float, shift_acc: float) -> float:
    """ER = actual shift accuracy - what the line predicts. Below the line (a robustness tax) is negative."""
    ### START CODE HERE ### (≈ 1 line)
    ### END CODE HERE ###
    ER = float(shift_acc - predict_shift_acc(fit, clean_acc))
    return ER
    # Why judge a model against the line, and not by its own drop (clean_acc - shift_acc)? ____
