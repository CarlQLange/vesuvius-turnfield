"""Which way the fibres run at a point, worked out from the scan: labels for a training objective."""

import torch
import torch.nn.functional as F

import here  # noqa: F401, finds the network and the pipeline
from embed import read

PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def blurred(x, width):
    r = torch.arange(-int(3 * width + 0.5), int(3 * width + 0.5) + 1, device=x.device).float()
    line = torch.exp(-(r**2) / 2 / width**2)
    line, many = line / line.sum(), x.shape[1]
    for k in range(3):
        shape, pad = [1, 1, 1], [0] * 6
        shape[k] = len(r)
        pad[2 * (2 - k)] = pad[2 * (2 - k) + 1] = len(r) // 2
        x = F.conv3d(F.pad(x, pad, mode="replicate"), line.view(1, 1, *shape).expand(many, 1, *shape), groups=many)
    return x


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def fibres(scan, at, off, fine=0.8, wide=2.0):
    """Six numbers a point, xx yy zz xy xz yz: a symmetric matrix in the view's own directions, largest along the fibres and least across them,
    nought along the way off the sheet. Its size, 0 to about 1, says how plainly they run one way. A fibre has no front or back, and neither has this.
    It turns with the view, so rotations and flips need nothing special. scan: 1, side, side, side. at: places x, y, z from -1 to 1. off: the way off the sheet, nan where unknown."""
    g = torch.stack(torch.gradient(blurred(scan.float()[None], fine)[0, 0])[::-1])  # x, y, z
    j = blurred(torch.stack([g[a] * g[b] for a, b in PAIRS])[None], wide)
    j = read(j[0], at.float())
    full = j[:, [0, 3, 4, 3, 1, 5, 4, 5, 2]].view(-1, 3, 3)
    flat = torch.eye(3, device=at.device) - off[:, :, None] * off[:, None]
    lying = flat @ full @ flat
    size = lying.diagonal(dim1=1, dim2=2).sum(1)[:, None, None]
    m = flat - 2 * lying / size.clamp(min=1e-6)
    return torch.stack([m[:, a, b] for a, b in PAIRS], 1)
