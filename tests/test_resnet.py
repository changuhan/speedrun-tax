import torch

from speedrun_tax.models.resnet import BasicBlock, ResNet18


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

def test_output_shape():
    assert ResNet18()(torch.randn(4, 3, 32, 32)).shape == (4, 10)

def test_parameter_count():
    assert sum(p.numel() for p in ResNet18().parameters()) == 11_173_962

def test_last_stage_shape():
    assert ResNet18().blocks(torch.randn(1, 64, 32, 32)).shape == (1, 512, 4, 4)
