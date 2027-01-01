import torch
import torch.nn.functional as F

def noise_gain(weight: torch.Tensor, images: torch.Tensor) -> float:
    """How much the layer amplifies noise, relative to the image. 1.0 = no change."""
    raw_noise = 3
    out = F.conv2d(images, weight)

    signal = (out ** 2).mean(dim=(0, 2, 3)).sum()
    noise = (weight ** 2).sum()
    raw_signal = (images ** 2).mean(dim=(0, 2, 3)).sum()

    return ((noise / signal) / (raw_noise / raw_signal)).item()
