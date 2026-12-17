import math

import torch
import torch.nn.functional as F

from speedrun_tax.models.conv import SimpleConv


def test_output_shape():
    model = SimpleConv(base=8)
    assert model(torch.randn(4, 3, 32, 32)).shape == (4, 10)


def test_parameter_count():
    # check these two numbers by hand before you run the test (Box 2's calculation, applied to every layer)
    for base, expected in [(32, 60_362), (16, 25_578)]:
        n = sum(p.numel() for p in SimpleConv(base=base).parameters())
        assert n == expected, f"base={base}: {n} parameters, expected {expected}"


def test_initial_loss_is_near_ln10():
    torch.manual_seed(0)
    model = SimpleConv(base=32)
    x, y = torch.randn(512, 3, 32, 32), torch.randint(0, 10, (512,))
    loss = F.cross_entropy(model(x), y)
    assert abs(loss.item() - math.log(10)) < 0.1
