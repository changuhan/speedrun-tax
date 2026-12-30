"""The verdict on question 1: airbench94 against ResNet-18.

The rules are in notes/preregistration.md, sections 3 and 5.
"""

import numpy as np
from scipy.stats import ttest_ind

from speedrun_tax.analysis.probit import effective_robustness
from speedrun_tax.eval.corruptions import CORRUPTIONS_BENCHMARK


def primary_number(run: dict, fits: list[dict]) -> float:
    """Mean ER of one run over the 75 benchmark slices, in points.

    run is one value of load_runs(), fits is what fit_all() returns.
    """
    ers = []
    for fit in fits:
        if fit["corruption"] not in CORRUPTIONS_BENCHMARK:
            continue
        key = (fit["corruption"], fit["severity"])
        er = effective_robustness(fit, run["clean"], run["c"][key])
        ers.append(100 * er)
    assert len(ers) == 75, f"{len(ers)} slices, expected 75"
    return float(np.mean(ers))


def welch(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Mean of a minus mean of b, and the low and high end of its Welch 95% interval."""
    diff = np.mean(a) - np.mean(b)
    ci = ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    return float(diff), float(ci.low), float(ci.high)


def decide(low: float, high: float) -> str:
    """The word that the pre-registered rule gives to an interval from low to high (points)."""
    if high < 0:
        return "tax"
    if low > 0:
        return "more robust"
    if low > -1.0:
        return "no tax that matters"
    return "undecided"
