import torch
from torch import nn

from speedrun_tax.models.airbench import make_net, whitening_off


def one_step(net):
    """One training step on random images. Returns the first conv's weight before and after."""
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))
    optimizer = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=0.1)
    before = net[0].weight.detach().clone()

    net.train()

    optimizer.zero_grad()
    logits = net(x)
    loss = nn.functional.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()

    return before, net[0].weight.detach()


def test_only_c_moves_its_first_conv():
    before, after = one_step(make_net())
    assert torch.equal(before, after)
    before, after = one_step(whitening_off(make_net()))
    assert not torch.equal(before, after)


def test_c_does_not_start_as_identity():
    a = make_net()[0].weight[:3]
    c = whitening_off(make_net())[0].weight[:3]
    assert not torch.equal(a, c)
