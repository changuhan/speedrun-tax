"""Tests for analysis/verdict.py on made-up numbers, so every answer can be checked by hand."""

import math

import pytest

from speedrun_tax.analysis.probit import predict_shift_acc
from speedrun_tax.analysis.verdict import decide, primary_number, welch
from speedrun_tax.eval.corruptions import CORRUPTIONS_ALL, CORRUPTIONS_EXTRA, SEVERITIES

FITS = [{"corruption": c, "severity": s, "slope": 0.5, "intercept": 0.1}
        for c in CORRUPTIONS_ALL for s in SEVERITIES]


def fake_run(benchmark, extra=0.0):
    """A run at 93% clean whose mean distance from the line is `benchmark` on the 15 benchmark corruptions.

    The distance grows with severity: a third of `benchmark` at severity 1, five thirds at severity 5.
    On the 4 extra corruptions it is always `extra`.
    """
    c = {}
    for fit in FITS:
        distance = extra if fit["corruption"] in CORRUPTIONS_EXTRA else benchmark * fit["severity"] / 3
        c[(fit["corruption"], fit["severity"])] = predict_shift_acc(fit, 0.93) + distance
    return {"clean": 0.93, "c": c}


def test_primary_number_is_in_points():
    assert math.isclose(primary_number(fake_run(-0.02), FITS), -2.0, abs_tol=1e-9)


def test_primary_number_ignores_the_four_extra_corruptions():
    assert math.isclose(primary_number(fake_run(-0.02, extra=0.10), FITS), -2.0, abs_tol=1e-9)


def test_primary_number_stops_if_slices_are_missing():
    with pytest.raises(AssertionError):
        primary_number(fake_run(-0.02), FITS[:10])


def test_welch_on_two_small_groups():
    # Means 2 and 6, variances 1 and 4. Assuming equal variances would give -7.58 to -0.42,
    # and that interval leaves out 0.
    diff, low, high = welch([1.0, 2.0, 3.0], [4.0, 6.0, 8.0])
    assert math.isclose(diff, -4.0)
    assert math.isclose(low, -8.16, abs_tol=0.01)
    assert math.isclose(high, 0.16, abs_tol=0.01)


@pytest.mark.parametrize("low, high, word", [
    (-2.5, -1.5, "tax"),
    (-0.4, -0.1, "tax"),
    (0.2, 1.0, "more robust"),
    (-0.8, 0.3, "no tax that matters"),
    (-1.5, 0.3, "undecided"),
])
def test_decide_follows_the_preregistration(low, high, word):
    assert decide(low, high) == word
