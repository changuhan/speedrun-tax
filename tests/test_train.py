"""evaluate_accuracy must score a model in eval mode and leave its mode as it was."""

import pytest
import torch
from torch import nn

from speedrun_tax.models.logreg import SoftmaxRegression
from speedrun_tax.train import evaluate_accuracy, pick_device, train_torch


def bn_model():
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Flatten(), nn.Linear(12, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 3)
    )


def fake_data(n=64):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, 3, 2, 2, generator=g), torch.randint(0, 3, (n,), generator=g)


def test_batchnorm_running_stats_stay_the_same():
    model = bn_model().train()
    x, y = fake_data()
    before = model[2].running_mean.clone()
    evaluate_accuracy(model, x, y, batch_size=16)
    assert torch.equal(model[2].running_mean, before)


def test_accuracy_does_not_depend_on_batch_size():
    model = bn_model().train()
    x, y = fake_data()
    assert evaluate_accuracy(model, x, y, batch_size=5) == evaluate_accuracy(model, x, y, batch_size=64)


def test_train_mode_comes_back():
    model = bn_model().train()
    x, y = fake_data()
    evaluate_accuracy(model, x, y, batch_size=16)
    assert model.training


def test_eval_mode_stays():
    model = bn_model().eval()
    x, y = fake_data()
    evaluate_accuracy(model, x, y, batch_size=16)
    assert not model.training


def test_softmax_regression_still_works():
    model = SoftmaxRegression(12, 3, seed=0)
    x, y = fake_data()
    assert 0.0 <= evaluate_accuracy(model, x, y, batch_size=16) <= 1.0

def test_pick_device_cpu():
    assert pick_device("cpu") == torch.device("cpu")

def test_missing_device_stops(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda:False)
    with pytest.raises(ValueError, match='cuda'):
        pick_device('cuda')

@pytest.mark.parametrize("name", ["cpu", "cuda", "mps"])    # 같은 test를 세 번, name만 바꿔서
def test_two_steps_and_eval_on_the_models_device(name):
    try:
        device = pick_device(name)
    except ValueError:
        pytest.skip(f"no {name} here")                      # 없는 device는 건너뜀
    model = bn_model().to(device)
    x, y = fake_data(n=8)                                   # data는 CPU에 그대로
    train_torch(model, x, y, epochs=1, lr=0.01, batch_size=4, verbose=False)    # 8 / 4 = 2 steps
    assert 0.0 <= evaluate_accuracy(model, x, y) <= 1.0
    assert next(model.parameters()).device.type == name
