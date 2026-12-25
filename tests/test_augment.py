import torch

from speedrun_tax.data.augment import augment, crop, flip


def batch(n=8):
    return torch.randn(n, 3, 32,32, generator=torch.Generator().manual_seed(0))


def test_flip_twice_gives_the_batch_back():
    x, mask = batch(), torch.tensor([True, False] * 4)
    assert torch.equal(flip(flip(x, mask), mask), x)


def test_crop_at_4_4_gives_the_batch_back():
    x = batch()
    assert torch.equal(crop(x, torch.full((8, 2), 4)), x)

def test_same_seed_same_output():
    x = batch()
    a = augment(x, torch.Generator().manual_seed(1))
    assert torch.equal(a, augment(x, torch.Generator().manual_seed(1)))
    assert not torch.equal(a, augment(x, torch.Generator().manual_seed(2)))

def test_shape_is_unchanged():
    assert augment(batch(), torch.Generator().manual_seed(0)).shape == (8, 3, 32, 32)

def test_augment_preserves_shape():
    x = torch.randn(8, 3, 32, 32)
    g = torch.Generator().manual_seed(42)

    out = augment(x, g)

    assert out.shape == x.shape
