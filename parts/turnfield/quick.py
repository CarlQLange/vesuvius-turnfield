"""The network again, for reading only: the same weights and the same answers, in less time on a graphics card.

By "Make scroll reading faster and cheaper". The sums don't change, only how they're done:

- blurs are small matrices along each axis, and the lap map's repeats are found for every multiple at once;
- planes of all the blocks lie in one stack with the channels last, which cards convolve faster;
- normalising stays in the short number format, with only its totals in full. It also takes in the constant of the
  convolution before it, which saves a pass over the block.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .net import REACH, add_up, edges_of, lap_steps


def gaussian(n, width, reach, carried_on, device):
    """A blur along n places as an n by n matrix. Beyond the ends lies the last value carried on, or nothing."""
    t = torch.arange(-reach, reach + 1, device=device)
    line = torch.exp(-(t.float() ** 2) / (2 * width**2))
    at = torch.arange(n, device=device)[:, None] + t
    share = (line / line.sum()).expand(n, -1)
    if not carried_on:
        share = share * ((at >= 0) & (at < n))
    return torch.zeros(n, n, device=device).scatter_add_(1, at.clamp(0, n - 1), share)


def along_all(matrix, x):
    """The same matrix along z, y and x of (..., z, y, x)."""
    x = matrix @ (x @ matrix.T)
    *front, z, y, w = x.shape
    return (matrix @ x.flatten(-2)).reshape(*front, len(matrix), y, w)


def turned_back(count, lap):
    """The lap map (..., 2, z, y, x) turned back by a count: real where the two agree."""
    a = 2 * math.pi * count
    cos, sin, (c, s) = a.cos(), a.sin(), lap.unbind(-4)
    return torch.stack([c * cos + s * sin, s * cos - c * sin], -4)


class Quick:
    """Reads blocks with a TurnField. `kind` is the number format of the big sums."""

    def __init__(self, net, side, multiples, kind):
        self.net, self.kind, self.deepest = net, kind, None  # deepest: given the deepest layer of every lot of blocks, if anyone wants it
        device, n = next(net.parameters()).device, side // 2
        self.multiples = torch.tensor(multiples, device=device).float()[:, None, None, None]
        self.fine, self.wide = gaussian(n, 0.7, 3, True, device), gaussian(n, 2.5, 8, True, device)
        self.over_lap = gaussian(n, 1.5, 4, False, device).reshape(n // 4, 4, n).mean(1)
        self.over_repeats = gaussian(n // 4, 2.0, 6, False, device)
        self.weights = {m: self.laid_out(m) for m in net.modules() if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d, nn.GroupNorm))}

    def laid_out(self, m):
        weight, bias = m.weight.data, m.bias.data
        if isinstance(m, nn.GroupNorm):
            return weight.float(), bias.float()
        if isinstance(m, nn.Conv3d):
            return weight.to(self.kind, memory_format=torch.channels_last_3d), bias.to(self.kind)
        # doubling as a flat convolution to eight times the channels, dealt out afterwards
        a, b = weight.shape[:2]
        flat = weight.permute(1, 2, 3, 4, 0).reshape(b, 2, 4, a).permute(1, 0, 2, 3).reshape(8 * b, a, 1, 1)
        return flat.to(self.kind), bias.repeat_interleave(4).repeat(2).to(self.kind)

    # Below, x is (blocks * z, channels, y, x) and b is the number of blocks.

    def stack(self, x):
        return x.to(self.kind).transpose(1, 2).flatten(0, 1).contiguous(memory_format=torch.channels_last)

    @staticmethod
    def unstack(x, b):
        return x.unflatten(0, (b, -1)).transpose(1, 2)

    def conv(self, m, x, b, constant=True):
        weight, bias = self.weights[m]
        solid = x.permute(0, 2, 3, 1).unflatten(0, (b, -1)).permute(0, 4, 1, 2, 3)
        y = F.conv3d(solid, weight, bias if constant else None, stride=m.stride, padding=m.padding)
        return y.permute(0, 2, 3, 4, 1).flatten(0, 1).permute(0, 3, 1, 2)

    def lift(self, m, x):
        y = F.conv2d(x, *self.weights[m]).permute(0, 2, 3, 1)
        n, h, w, c = y.shape
        y = y.reshape(n, h, w, 2, c // 8, 2, 2).permute(0, 3, 1, 5, 2, 6, 4)
        return y.reshape(2 * n, 2 * h, 2 * w, c // 8).permute(0, 3, 1, 2)

    def normal(self, m, x, b, owed=None):
        """Group normalising, then SiLU. `owed` is a constant for each channel that x still lacks."""
        weight, bias = self.weights[m]
        c, groups = x.shape[1], m.num_groups
        blocks = x.unflatten(0, (b, -1))
        owed = torch.zeros_like(bias) if owed is None else owed.float()
        mean = blocks.mean((1, 3, 4), dtype=torch.float32)
        square = torch.linalg.vector_norm(blocks, dim=(1, 3, 4), dtype=torch.float32) ** 2 / (blocks[0].numel() / c)
        square, mean = square + 2 * owed * mean + owed**2, mean + owed
        of_group = lambda v: v.view(b, groups, -1).mean(-1, keepdim=True)
        spread = lambda v: v.expand(b, groups, c // groups).reshape(b, c)
        middle = of_group(mean)
        scale = spread(1 / torch.sqrt(of_group(square) - middle**2 + m.eps)) * weight
        shift = bias + (owed - spread(middle)) * scale
        each = lambda v: v.to(x.dtype).repeat_interleave(len(x) // b, 0)[:, :, None, None]
        return F.silu(torch.addcmul(each(shift), x, each(scale)), inplace=True)

    def residual(self, m, x, b):
        y = self.conv(m.c1, self.normal(m.n1, x, b), b, constant=False)
        y = self.conv(m.c2, self.normal(m.n2, y, b, owed=self.weights[m.c1][1]), b)
        return y.add_(x if isinstance(m.skip, nn.Identity) else self.conv(m.skip, x, b))

    def body(self, seen, shape):
        net, b, silu = self.net, len(seen), lambda x: F.silu(x, inplace=True)
        x = self.conv(net.stem[2], silu(self.conv(net.stem[0], self.stack(seen), b)), b)
        y = silu(self.conv(net.see[0], self.stack(shape), b))
        x = x + self.conv(net.see[4], silu(self.conv(net.see[2], y, b)), b)
        kept = []
        for down, join in zip(net.down, [*net.join, None]):
            for m in down:
                x = self.residual(m, x, b)
            if join:
                kept.append(x)
                x = self.conv(join, x, b)
        with torch.autocast(x.device.type, self.kind, enabled=self.kind != torch.float32):
            x = net.mid(self.unstack(x, b).contiguous())
        if self.deepest:
            self.deepest(x)
        x = self.stack(x)
        for up, lift in reversed(list(zip(net.up, net.lift))):
            x = torch.cat([self.lift(lift, x), kept.pop()], 1)
            for m in up:
                x = self.residual(m, x, b)
        return self.unstack(self.conv(net.head[2], self.normal(net.head[0], x, b), b), b).float()

    def across_sheets(self, scan, outward):
        """As in net.py."""
        x = along_all(self.fine, F.avg_pool3d(scan, 2)[:, 0])
        g = torch.gradient(x, dim=(1, 2, 3))
        J = along_all(self.wide, torch.stack([g[a] * g[b] for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], 1))
        J = J / (J[:, :3].sum(1, keepdim=True) + 1e-6)
        z, y, x_ = J[:, [0, 3, 4]], J[:, [3, 1, 5]], J[:, [4, 5, 2]]
        start = v = (outward / outward.norm(dim=1, keepdim=True)).expand(-1, -1, *x.shape[1:])
        for _ in range(12):
            v = 1e-4 * start + z * v[:, :1] + y * v[:, 1:2] + x_ * v[:, 2:]
            size = v.norm(dim=1, keepdim=True)
            v = v / size
        return v * torch.sign((v * start).sum(1, keepdim=True) + 1e-6), size

    def profile(self, scan, across):
        """As in net.py."""
        size = torch.tensor(scan.shape[2:], device=scan.device).float()[:, None, None, None]
        places = [torch.arange(n, device=scan.device).float() * 2 + 0.5 for n in across.shape[2:]]
        base = torch.stack(torch.meshgrid(*places, indexing="ij"), 0)[None]
        last = lambda v: v.permute(0, 2, 3, 4, 1).flip(-1).contiguous()
        start, step = last((base + 0.5) * 2 / size - 1), last(across * 2 / size)
        at = (torch.add(start, step, alpha=t) for t in range(-REACH, REACH + 1))
        return torch.cat([F.grid_sample(scan, a, align_corners=False, padding_mode="border") for a in at], 1)

    def repeats(self, turn, lap):
        """How strongly the lap map repeats at each multiple of the count."""
        fit = (F.avg_pool3d(turned_back(self.multiples * t, l[None]), 4) for t, l in zip(turn, lap))
        return torch.stack([(along_all(self.over_repeats, f) ** 2).sum(1).mean((1, 2, 3)) for f in fit])

    def counted(self, out, outward, across):
        """The body's numbers as a count and a lap map. As in net.py."""
        pace = self.net.slope * outward.norm(dim=1) * torch.exp(out[:, 5].clamp(-3, 3))
        lap = out[:, 9:11] / (1 + (out[:, 9:11] ** 2).sum(1, keepdim=True)).sqrt()
        guessed = edges_of(pace[:, None] * across + 0.1 * out[:, 6:9])
        steps = [trust * seen + (1 - trust) * guess for seen, trust, guess in zip(*lap_steps(lap), guessed)]
        turn = add_up(steps) + out[:, 0]
        a, (c, s) = 2 * math.pi * turn, lap.unbind(1)
        ahead = torch.atan2((s * a.cos() - c * a.sin()).mean((1, 2, 3)), (c * a.cos() + s * a.sin()).mean((1, 2, 3)) + 1e-9)
        return turn + (ahead / (2 * math.pi))[:, None, None, None], lap

    @torch.no_grad()
    def __call__(self, scan, ramp):
        """For blocks about zero mean and how far outward each voxel lies: turn, lap map, doubts (every 8 voxels) and repeats."""
        scan = scan.float()
        slope = torch.gradient(F.avg_pool3d(ramp.float(), 2)[:, 0], dim=(1, 2, 3))
        outward = torch.stack([d.mean((1, 2, 3)) for d in slope], 1)[:, :, None, None, None]
        across, plain = self.across_sheets(scan, outward)
        out = self.body(torch.cat([scan, ramp], 1), torch.cat([across, plain, self.profile(scan, across)], 1))
        turn, lap = self.counted(out, outward, across)
        turn = turn - turn.mean((1, 2, 3), keepdim=True)
        small = lambda v: F.avg_pool3d(v, 4)
        return small(turn[:, None])[:, 0], along_all(self.over_lap, turned_back(turn, lap)), small((out[:, 2:5] - 2).clamp(-7, 3)), self.repeats(turn, lap)
