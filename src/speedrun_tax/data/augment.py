import torch
import torch.nn.functional as F


def flip(x, mask):
    """Mirror the images where mask is True. x: (N, C, H, W), mask: (N,) bool."""
    return torch.where(mask[:, None, None, None], x.flip(3), x)


def crop(x, offsets, pad=4):
    """Pad with zeros, then cut each image back to H x W at its own (top, left). offsets: (N, 2)."""
    h, w = x.shape[2:]
    padded = F.pad(x, pad=(pad, pad, pad, pad), mode="constant", value=0)
    out = []
    for img, (top, left) in zip(padded, offsets.tolist()):
        out.append(img[:, top:top + h, left:left + w])
    return torch.stack(out)

def augment(x, generator, pad=4):
    """Draw the offsets and the mask from generator, then crop and flip."""
    n = x.shape[0]
    offsets = torch.randint(low=0,
                            high=2 * pad + 1,
                            size=(n, 2),
                            generator=generator
                            )
    mask = torch.rand(n, generator=generator) < 0.5
    return flip(crop(x, offsets, pad), mask)



