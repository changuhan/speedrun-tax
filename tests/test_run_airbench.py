from speedrun_tax.airbench_runs import run_seeds
from speedrun_tax.checkpoint import load_checkpoint
from speedrun_tax.models.airbench import make_net
from speedrun_tax.results import read_rows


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
