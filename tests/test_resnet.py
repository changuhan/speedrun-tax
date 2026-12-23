import torch

from speedrun_tax.models.resnet import BasicBlock


def test_stride_2_block_halves_the_image():
    block = BasicBlock(64, 128, stride=2)
    assert block(torch.randn(2, 64, 32, 32)).shape == (2, 128, 16, 16)

def test_every_layer_is_used():
    block = BasicBlock(64, 128, stride=2)
    block(torch.randn(2, 64, 32, 32)).sum().backward()
    assert all(p.grad is not None for p in block.parameters())

def test_left_path_can_subtract():
    x = torch.rand(2, 64, 32, 32) + 100
    assert (BasicBlock(64, 64)(x) < x).any()
