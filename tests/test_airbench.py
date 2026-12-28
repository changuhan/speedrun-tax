import torch

from speedrun_tax.checkpoint import load_checkpoint, save_checkpoint
from speedrun_tax.models.airbench import make_net


def test_output_shape_and_parameter_count():
    net = make_net()
    assert net(torch.randn(4, 3, 32, 32)).shape == (4, 10)
    assert sum(p.numel() for p in net.parameters()) == 1_972_792


def test_save_and_load_give_identical_logits(tmp_path):
    x = torch.randn(4, 3, 32, 32)
    a = make_net().eval()
    b = make_net().eval()
    assert not torch.equal(a(x), b(x))

    save_checkpoint(a, tmp_path / "a.pt", {"arch": "airbench94"})
    load_checkpoint(b, tmp_path / "a.pt")
    assert torch.equal(a(x), b(x))
