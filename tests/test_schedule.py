import pytest

from speedrun_tax.train import lr_at

TOTAL, WARMUP, MAX_LR = 100, 10, 0.1


def test_peak_is_at_the_last_warmup_step():
    lr = lr_at(WARMUP - 1, TOTAL, WARMUP, MAX_LR)
    assert lr == pytest.approx(MAX_LR)

def test_last_lr_is_almost_zero():
    lr = lr_at(TOTAL - 1, TOTAL, WARMUP, MAX_LR)
    assert 0 < lr < MAX_LR / 100


def test_rises_during_warmup_then_never_rises():
    lrs = [lr_at(s, TOTAL, WARMUP, MAX_LR) for s in range(TOTAL)]
    for s in range(WARMUP-1):
        assert lrs[s] < lrs[s + 1]
    for s in range(WARMUP - 1, TOTAL -1):
        assert lrs[s] >= lrs[s + 1]

def test_two_values_from_paper():
    step_0 = lr_at(0, TOTAL, WARMUP, MAX_LR)
    assert step_0 == pytest.approx(0.01)

    step_55 = lr_at(55, TOTAL, WARMUP, MAX_LR)
    assert step_55 == pytest.approx(0.05)
