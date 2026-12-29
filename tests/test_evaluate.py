"""Tests for eval/evaluate.py: a tiny saved model, a fake test set and fake CIFAR-10-C files in tmp_path."""

import numpy as np
import pytest
import torch

from speedrun_tax.checkpoint import save_checkpoint
from speedrun_tax.eval.corruptions import CORRUPTIONS_ALL
from speedrun_tax.eval.evaluate import build_model, evaluate_checkpoint
from speedrun_tax.models.airbench import make_net
from speedrun_tax.models.mlp import MLP
from speedrun_tax.models.resnet import ResNet18
from speedrun_tax.results import append_row, read_rows
from speedrun_tax.train import evaluate_accuracy, pick_device

N = 20  # images in the fake test set, and in each severity block of the fake CIFAR-10-C files
RUN_ID = "mlp16-s0-20261221-130000"


def make_setup(tmp_path):
    """A saved MLP, fake data and a fake CIFAR-10-C folder. Returns (checkpoint path, data, folder, model)."""
    rng = np.random.default_rng(0)
    c_root = tmp_path / "CIFAR-10-C"
    c_root.mkdir()
    labels = rng.integers(0, 10, size=N).astype(np.uint8)
    np.save(c_root / "labels.npy", np.tile(labels, 5))
    for name in CORRUPTIONS_ALL:
        images = rng.integers(0, 256, size=(5 * N, 32, 32, 3), dtype=np.uint8)
        np.save(c_root / f"{name}.npy", images)
    data = {
        "x_test": torch.randn(N, 3, 32, 32, generator=torch.Generator().manual_seed(0)),
        "y_test": torch.from_numpy(labels).long(),
        "mean": torch.tensor([0.49, 0.48, 0.45]),
        "std": torch.tensor([0.25, 0.24, 0.26]),
    }
    torch.manual_seed(0)
    model = MLP(hidden_dim=16)
    meta = {
        "run_id": RUN_ID,
        "git_commit": "abc1234",
        "arch": "mlp",
        "width": 16,
        "epochs": 1,
        "lr": 0.1,
        "batch_size": 256,
        "seed": 0,
    }
    ckpt = tmp_path / f"{RUN_ID}.pt"
    save_checkpoint(model, ckpt, meta)
    return ckpt, data, c_root, model


def test_first_call_adds_96_rows_under_one_run_id(tmp_path):
    ckpt, data, c_root, _ = make_setup(tmp_path)
    results = tmp_path / "results.csv"

    added = evaluate_checkpoint(ckpt, data, results_path=results, root=c_root)

    rows = read_rows(results)
    assert added == 96 and len(rows) == 96
    assert {r["run_id"] for r in rows} == {RUN_ID}
    assert sum(r["eval_set"] == "clean" for r in rows) == 1
    assert sum(r["eval_set"] == "cifar10c" for r in rows) == 95


def test_second_call_adds_nothing(tmp_path):
    ckpt, data, c_root, _ = make_setup(tmp_path)
    results = tmp_path / "results.csv"
    evaluate_checkpoint(ckpt, data, results_path=results, root=c_root)

    added = evaluate_checkpoint(ckpt, data, results_path=results, root=c_root)

    assert added == 0
    assert len(read_rows(results)) == 96


def test_rows_hold_the_saved_models_accuracy(tmp_path):
    ckpt, data, c_root, model = make_setup(tmp_path)
    results = tmp_path / "results.csv"
    evaluate_checkpoint(ckpt, data, results_path=results, root=c_root)

    clean = next(r for r in read_rows(results) if r["eval_set"] == "clean")
    expected = round(evaluate_accuracy(model, data["x_test"], data["y_test"]), 4)
    assert float(clean["acc"]) == expected


def test_a_stored_number_that_differs_stops_before_writing(tmp_path):
    ckpt, data, c_root, _ = make_setup(tmp_path)
    results = tmp_path / "results.csv"
    # an impossible stored accuracy for fog, severity 3, of the same run
    append_row(
        {
            "run_id": RUN_ID,
            "eval_set": "cifar10c",
            "corruption": "fog",
            "severity": 3,
            "tta": "off",
            "acc": 2.0,
        },
        results,
    )

    with pytest.raises(ValueError, match="fog"):
        evaluate_checkpoint(ckpt, data, results_path=results, root=c_root)

    assert len(read_rows(results)) == 1

@pytest.mark.parametrize("name", ["cpu", "cuda", "mps"])
def test_rows_record_the_device_used(tmp_path, name):
    try:
        pick_device(name)
    except ValueError:
        pytest.skip(f"no {name} here")
    ckpt, data, c_root, _ = make_setup(tmp_path)
    results = tmp_path / "results.csv"
    evaluate_checkpoint(ckpt, data, results_path=results, root=c_root, device=name)
    assert {r["device"] for r in read_rows(results)} == {name}

def test_build_model():
    model = build_model('resnet18', '')
    assert isinstance(model, ResNet18)

def test_airbench94_checkpoint_gets_96_rows(tmp_path):
    _, data, c_root, _ = make_setup(tmp_path)
    model = make_net()
    run_id = "airbench94-s0-20261229-150000"
    meta = {"run_id": run_id, "arch": "airbench94", "width": "", "epochs": 9.9, "lr": 11.5, "batch_size": 1024, "seed": 0}
    ckpt = tmp_path / f"{run_id}.pt"
    save_checkpoint(model, ckpt, meta)
    results = tmp_path / "results.csv"

    added = evaluate_checkpoint(ckpt, data, results_path=results, root=c_root)

    rows = read_rows(results)
    assert added == 96  # 1 clean + 95 corruption rows
    assert {r["tta"] for r in rows} == {"off"}
