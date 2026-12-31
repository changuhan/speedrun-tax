import torch

from speedrun_tax.airbench_runs import run_seeds
from speedrun_tax.checkpoint import load_checkpoint
from speedrun_tax.models.airbench import make_net
from speedrun_tax.results import read_rows
from speedrun_tax.airbench_runs import run_seeds, split_loader
from types import SimpleNamespace


def fake_train(seed):
    return make_net(), 0.93, 0.94, 3.8


def test_two_seeds_give_two_rows_and_two_checkpoints(tmp_path):
    run_seeds([0, 1], fake_train, csv_path=tmp_path / "runs.csv", ckpt_dir=tmp_path)
    rows = read_rows(tmp_path / "runs.csv")
    assert len(rows) == 2
    assert rows[0]["run_id"] != rows[1]["run_id"]

    for row in rows:
        meta = load_checkpoint(make_net(), tmp_path / f"{row['run_id']}.pt")
        assert meta["run_id"] == row["run_id"]


def test_c_is_saved_under_its_own_name(tmp_path):
    run_seeds(
        [0],
        fake_train,
        "airbench94-nowhiten",
        20.0,
        6.0,
        csv_path=tmp_path / "runs.csv",
        ckpt_dir=tmp_path,
    )
    row = read_rows(tmp_path / "runs.csv")[0]
    meta = load_checkpoint(make_net(), tmp_path / f"{row['run_id']}.pt")
    assert row["run_id"].startswith("airbench94-nowhiten-s0-")
    assert meta["arch"] == "airbench94-nowhiten"
    assert meta["epochs"] == 20.0
    assert meta["lr"] == 6.0


def test_held_out_images_are_not_trained_on():
    x = torch.arange(50000)
    train = SimpleNamespace(images=x, labels=x)
    test = SimpleNamespace(images=None, labels=None)
    split_loader(train, test)
    assert len(train.images) == 45000
    assert len(test.images) == 5000
    assert not set(train.images.tolist()) & set(test.images.tolist())
    assert torch.equal(train.images, train.labels)
    assert torch.equal(test.images, test.labels)
