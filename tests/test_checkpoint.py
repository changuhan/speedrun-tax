"""save_checkpoint then load_checkpoint must give back the same weights and meta."""

import torch
from torch import nn

from speedrun_tax.checkpoint import load_checkpoint, save_checkpoint
from speedrun_tax.models.conv import SimpleConv
from speedrun_tax.models.logreg import SoftmaxRegression

META = {
    "run_id": "conv8-s0-20261220-120000",
    "git_commit": "abc1234",
    "arch": "conv",
    "width": 8,
    "epochs": 10,
    "lr": 0.1,
    "seed": 0,
}


def images(n=4):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, 3, 32, 32, generator=g)


def bn_model():
    return nn.Sequential(
        nn.Flatten(), nn.Linear(3 * 32 * 32, 8), nn.BatchNorm1d(8), nn.Linear(8, 10)
    )


def test_conv_round_trip(tmp_path):
    torch.manual_seed(0)
    model = SimpleConv(base=8)
    torch.manual_seed(1)
    fresh = SimpleConv(base=8)  # same architecture, different random weights
    x = images()
    assert not torch.equal(fresh(x), model(x))  # they differ before loading

    save_checkpoint(model, tmp_path / "conv.pt", META)
    load_checkpoint(fresh, tmp_path / "conv.pt")
    assert torch.equal(fresh(x), model(x))


def test_softmax_regression_round_trip(tmp_path):
    model = SoftmaxRegression(3 * 32 * 32, 10, seed=0)
    # b starts at zero for every seed, so move it: a b that is not restored must show
    model.params["b"] += torch.arange(10.0)
    fresh = SoftmaxRegression(3 * 32 * 32, 10, seed=1)
    x = images()
    assert not torch.equal(fresh(x), model(x))

    meta = {**META, "arch": "logreg", "width": ""}  # a copy of META, two values changed
    save_checkpoint(model, tmp_path / "logreg.pt", meta)
    load_checkpoint(fresh, tmp_path / "logreg.pt")
    assert torch.equal(fresh(x), model(x))


def test_meta_comes_back(tmp_path):
    save_checkpoint(SimpleConv(base=8), tmp_path / "conv.pt", META)
    assert load_checkpoint(SimpleConv(base=8), tmp_path / "conv.pt") == META


def test_batchnorm_running_stats_are_saved(tmp_path):
    torch.manual_seed(0)
    model = bn_model().train()
    model(images(16))  # one forward pass in train mode moves the running stats
    assert not torch.equal(model[2].running_mean, torch.zeros(8))

    save_checkpoint(model, tmp_path / "bn.pt", META)
    fresh = bn_model()
    load_checkpoint(fresh, tmp_path / "bn.pt")
    assert torch.equal(fresh[2].running_mean, model[2].running_mean)
    assert torch.equal(fresh[2].running_var, model[2].running_var)


def test_save_creates_the_folder(tmp_path):
    path = tmp_path / "checkpoints" / "run.pt"  # this folder does not exist yet
    save_checkpoint(SimpleConv(base=8), path, META)
    assert path.exists()


def test_path_can_be_a_string(tmp_path):
    path = str(tmp_path / "checkpoints" / "run.pt")
    save_checkpoint(SimpleConv(base=8), path, META)
    assert load_checkpoint(SimpleConv(base=8), path) == META


def test_file_holds_only_tensors_and_plain_values(tmp_path):
    path = tmp_path / "conv.pt"
    save_checkpoint(SimpleConv(base=8), path, META)
    torch.load(path, weights_only=True)  # raises if the file holds a whole model object
