import pytest
import torch
import torch.nn.functional as F

from speedrun_tax.eval.noise_gain import noise_gain


def smooth_images():
    """16 random images that change slowly from pixel to pixel, like photos."""
    torch.manual_seed(0)
    return F.interpolate(torch.randn(16, 3, 4, 4), size=32, mode="bilinear")


def test_copying_the_pixels_gives_one():
    weight = torch.eye(3).reshape(3, 3, 1, 1)
    images = smooth_images()
    assert noise_gain(weight, images) == pytest.approx(1.0)


def test_bigger_weights_do_not_change_it():
    images = smooth_images()
    weight = torch.randn(24, 3, 2, 2)
    assert noise_gain(10 * weight, images) == pytest.approx(noise_gain(weight, images))


def test_difference_is_above_one_and_average_below():
    images = smooth_images()
    difference = torch.tensor([1.0, -1.0]).reshape(1, 1, 1, 2).repeat(1, 3, 1, 1)
    average = torch.tensor([0.5, 0.5]).reshape(1, 1, 1, 2).repeat(1, 3, 1, 1)
    assert noise_gain(difference, images) > 1
    assert noise_gain(average, images) < 1
