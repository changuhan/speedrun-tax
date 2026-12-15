import math

import torch
import torch.nn.functional as F

from speedrun_tax.models.mlp import MLP


def test_output_shape():
    model = MLP(hidden_dim=32)
    assert model(torch.randn(4, 3, 32, 32)).shape == (4, 10)

def test_parameter_count():
    model = MLP(hidden_dim=256)
    assert sum(p.numel() for p in model.parameters()) == 3072 * 256 + 256 + 256 * 10 + 10

def test_initial_loss_is_near_ln10():
    torch.manual_seed(0)
    model = MLP()
    x, y = torch.randn(512, 3, 32, 32), torch.randint(0, 10, (512,))
    loss = F.cross_entropy(model(x), y)
    assert abs(loss.item() - math.log(10)) < 0.1
