"""turnfield's network with another last step: instead of a count, a vector for every place, at half the block's resolution."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from turnfield.net import TurnField, across_sheets, profile

WIDE = 32


class Embedding(TurnField):
    def __init__(self, wide=WIDE):
        super().__init__()
        first = self.head[0].num_channels
        self.head = nn.Sequential(nn.GroupNorm(8, first), nn.SiLU(), nn.Conv3d(first, wide, 3, padding=1))
        del self.slope

    def forward(self, scan, ramp):
        with torch.autocast(scan.device.type, enabled=False):
            slope = torch.gradient(F.avg_pool3d(ramp.float(), 2)[:, 0], dim=(1, 2, 3))
            outward = torch.stack([d.mean((1, 2, 3)) for d in slope], 1)[:, :, None, None, None]
            across, plain = across_sheets(scan, outward)
            line = profile(scan, across)
        return self.body(self.stem(torch.cat([scan, ramp], 1)) + self.see(torch.cat([across, plain, line], 1))).float()


def begun_from(turnfield):
    """A copy of turnfield's trained network, all but its last step, which begins small and at random."""
    net = Embedding()
    kept = {k: v.float() for k, v in torch.load(turnfield, map_location="cpu", weights_only=True).items() if not k.startswith(("head.2", "slope"))}
    missing, extra = net.load_state_dict(kept, strict=False)
    assert not extra and all(k.startswith("head.2") for k in missing), (missing, extra)
    return net


def read(field, at):
    """The field (c, z, y, x) at places x, y, z from -1 to 1: (n, c)."""
    return F.grid_sample(field[None], at[None, None, None], align_corners=False, padding_mode="border")[0, :, 0, 0].T


def lap_means(v, lap, laps):
    """One vector for each of these laps."""
    which = torch.searchsorted(laps, lap)
    total = torch.zeros(len(laps), v.shape[1], device=v.device, dtype=v.dtype).index_add_(0, which, v)
    return total / torch.bincount(which, minlength=len(laps)).clamp(min=1)[:, None]
