"""Tests for analysis/probit.py on tiny hand-made inputs, so the numbers are easy to check by eye."""

import math

import numpy as np

from speedrun_tax.analysis.probit import (
    effective_robustness,
    fit_all,
    fit_line,
    load_runs,
    predict_shift_acc,
    probit,
)

HEADER = (
    "run_id,date,git_commit,device,torch_version,arch,width,epochs,lr,"
    "batch_size,seed,eval_set,corruption,severity,tta,n,acc\n"
)


def row(run_id, commit, arch, lr, eval_set, acc, corruption="", severity=""):
    """One results.csv line with the fields the tests care about; the rest are fixed."""
    return f"{run_id},d,{commit},cpu,t,{arch},,10,{lr},256,0,{eval_set},{corruption},{severity},off,100,{acc}\n"


def test_probit_known_values():
    assert probit(0.5) == 0
    assert math.isclose(probit(0.8413447), 1.0, abs_tol=1e-6)


def test_fit_line_recovers_a_known_line():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    slope, intercept, r = fit_line(x, 2 * x + 1)
    assert math.isclose(slope, 2)
    assert math.isclose(intercept, 1)
    assert math.isclose(r, 1)


def test_load_runs_filters_and_dedupes(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text(
        HEADER
        + row("a", "c1", "logreg", 0.01, "clean", 0.40)
        + row("a", "c1", "logreg", 0.01, "cifar10c", 0.30, "fog", 1)
        + row("b", "c1", "mlp", 0.03, "clean", 0.50)  # no C row -> dropped
        + row("c", "c1-dirty", "mlp", 0.1, "clean", 0.50)  # dirty -> dropped
        + row("c", "c1-dirty", "mlp", 0.1, "cifar10c", 0.40, "fog", 1)
        + row("d", "c2", "logreg", 0.01, "clean", 0.41)  # same config as "a", later -> replaces "a"
        + row("d", "c2", "logreg", 0.01, "cifar10c", 0.31, "fog", 1)
    )
    runs = load_runs(path)
    assert list(runs) == ["d"]
    assert runs["d"]["clean"] == 0.41
    assert runs["d"]["c"] == {("fog", 1): 0.31}



def test_load_runs_filters_before_it_dedupes(tmp_path):
    # results.csv has this pattern: a good run, then later runs of the same config that are not usable
    path = tmp_path / "results.csv"
    path.write_text(
        HEADER
        + row("a", "c1", "logreg", 0.01, "clean", 0.40)
        + row("a", "c1", "logreg", 0.01, "cifar10c", 0.30, "fog", 1)
        + row("e", "c2-dirty", "logreg", 0.01, "clean", 0.40)  # same config, later, dirty
        + row("e", "c2-dirty", "logreg", 0.01, "cifar10c", 0.30, "fog", 1)
        + row("f", "c3", "logreg", 0.01, "clean", 0.41)  # same config, later, no C rows (a crashed run)
    )
    assert list(load_runs(path)) == ["a"]  # the usable run survives

def test_fit_all_one_fit_per_corruption_and_severity():
    runs = {
        "a": {"config": 1, "clean": 0.40, "c": {("fog", 1): 0.35, ("fog", 2): 0.30}},
        "b": {"config": 2, "clean": 0.50, "c": {("fog", 1): 0.45, ("fog", 2): 0.32}},
        "c": {"config": 3, "clean": 0.60, "c": {("fog", 1): 0.55, ("fog", 2): 0.34}},
    }
    fits = fit_all(runs)
    assert [(f["corruption"], f["severity"]) for f in fits] == [("fog", 1), ("fog", 2)]
    assert all(f["n_models"] == 3 for f in fits)
    assert fits[0]["slope"] > fits[1]["slope"]  # at severity 2, y barely moves with clean accuracy


def test_effective_robustness_toy_line():
    # the toy from the ER explanation: line probit(y) = -0.5 + 0.9 * probit(x), a model at 94% clean
    fit = {"slope": 0.9, "intercept": -0.5}
    assert math.isclose(predict_shift_acc(fit, 0.94), 0.8158, abs_tol=1e-4)  # the line expects 81.6%
    assert math.isclose(effective_robustness(fit, 0.94, 0.790), -0.0258, abs_tol=1e-4)  # 79.0% actual: 2.6 below
    assert math.isclose(effective_robustness(fit, 0.94, predict_shift_acc(fit, 0.94)), 0, abs_tol=1e-12)
