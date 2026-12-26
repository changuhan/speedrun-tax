"""evaluate_accuracy must score a model in eval mode and leave its mode as it was."""

import math

import pytest
import torch
from torch import nn

import speedrun_tax.train as train_module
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

@pytest.mark.parametrize("name", ["cpu", "cuda", "mps"])
def test_two_steps_and_eval_on_the_models_device(name):
    try:
        device = pick_device(name)
    except ValueError:
        pytest.skip(f"no {name} here")
    model = bn_model().to(device)
    x, y = fake_data(n=8)
    train_torch(model, x, y, epochs=1, lr=0.01, batch_size=4, verbose=False)
    assert 0.0 <= evaluate_accuracy(model, x, y) <= 1.0
    assert next(model.parameters()).device.type == name


def test_warmup_changes_the_training():
    x, y = fake_data(n=8)
    weights = []
    for warmup in [None, 0.5]:
        model = bn_model()  # seeded, so the same starting weights both times
        train_torch(model, x, y, epochs=2, lr=0.1, batch_size=4, warmup=warmup, verbose=False)
        weights.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
    assert not torch.equal(weights[0], weights[1])


@pytest.mark.parametrize("amp, expected", [(False, torch.float32), (True, torch.bfloat16)])
def test_amp_changes_the_forward_pass_but_not_the_weights(amp, expected):
    model = bn_model()
    x, y = fake_data(n=8)
    seen = []
    # a hook runs on every forward pass of this layer; it writes down the dtype of the output
    model[1].register_forward_hook(lambda layer, inputs, output: seen.append(output.dtype))
    history = train_torch(model, x, y, epochs=1, lr=0.01, batch_size=4, amp=amp, verbose=False)
    assert seen == [expected, expected]  # 8 images / 4 = 2 steps
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert math.isfinite(history[0])


def test_schedule_reaches_the_optimizer(monkeypatch):
    calls = []

    def fake_lr_at(step, total, warmup, max_lr):
        calls.append((step, total, warmup, max_lr))
        return 0.0

    monkeypatch.setattr(train_module, "lr_at", fake_lr_at)
    model = bn_model()
    before = [p.detach().clone() for p in model.parameters()]
    x, y = fake_data(n=250)
    train_torch(model, x, y, epochs=3, lr=0.1, batch_size=64, warmup=0.2, verbose=False)
    # 250 images / 64 = 4 steps per epoch (the last batch is smaller), 3 epochs = 12 steps
    assert [c[0] for c in calls] == list(range(12))
    assert all(c[1:] == (12, 2, 0.1) for c in calls)  # total, warmup steps, max lr
    # the fake always gave lr 0, so no weight may move
    for p, b in zip(model.parameters(), before):
        assert torch.equal(p, b)


def test_no_schedule_by_default(monkeypatch):
    def fail(*args):
        raise AssertionError("lr_at was called without warmup")

    monkeypatch.setattr(train_module, "lr_at", fail)
    x, y = fake_data(n=64)
    train_torch(bn_model(), x, y, epochs=1, lr=0.1, batch_size=16, verbose=False)
