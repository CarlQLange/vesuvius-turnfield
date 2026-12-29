"""Reads a block of scan and says, up to a constant, which turn every place in it is on, and how sure it is."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

REACH = 16


class Residual(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, a), nn.Conv3d(a, b, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, b), nn.Conv3d(b, b, 3, padding=1)
        self.skip = nn.Conv3d(a, b, 1) if a != b else nn.Identity()
        nn.init.zeros_(self.c2.weight)

    def forward(self, x):
        return self.skip(x) + self.c2(F.silu(self.n2(self.c1(F.silu(self.n1(x))))))


class Attend(nn.Module):
    """Lets far corners of the block compare notes, so a count can go round a fused place."""

    def __init__(self, c, heads=6):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.qkv, self.out = nn.Linear(c, 3 * c), nn.Linear(c, c)
        self.mlp = nn.Sequential(nn.Linear(c, 3 * c), nn.SiLU(), nn.Linear(3 * c, c))
        self.pos = nn.Linear(3, c)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.mlp[2].weight)

    def forward(self, x):
        b, c, *grid = x.shape
        lines = [torch.linspace(-1, 1, n, device=x.device) for n in grid]
        where = torch.stack(torch.meshgrid(*lines, indexing="ij"), -1).reshape(1, -1, 3)
        t = x.flatten(2).transpose(1, 2)
        q, k, v = self.qkv(self.n1(t + self.pos(where.to(t.dtype)))).reshape(b, -1, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        t = t + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, -1, c))
        return (t + self.mlp(self.n2(t))).transpose(1, 2).reshape(b, c, *grid)


def neighbours(x, axis):
    """Every place but the last along an axis of (z, y, x), and the one after it."""
    n = x.shape[axis - 3] - 1
    return x.narrow(axis - 3, 0, n), x.narrow(axis - 3, 1, n)


def edges_of(field):
    """A vector field (b, 3, z, y, x) as steps between neighbours, one array for each axis."""
    return [sum(reversed(neighbours(field[:, a], a))) / 2 for a in range(3)]


def cosines(n, device):
    """Rows of the cosine transform of length n, and the eigenvalues of its second difference."""
    k = torch.arange(n, device=device).float()
    rows = torch.cos(math.pi * (k[None] + 0.5) * k[:, None] / n) * (2 / n) ** 0.5
    rows[0] /= 2**0.5
    return rows, 2 - 2 * torch.cos(math.pi * k / n)


def add_up(steps):
    """The field whose steps come nearest to these, over the whole block at once."""
    size = (steps[0].shape[1] + 1, *steps[0].shape[2:])
    rows, values = zip(*(cosines(n, steps[0].device) for n in size))
    out = 0
    for axis, step in enumerate(steps, 1):
        zero = torch.zeros_like(step.narrow(axis, 0, 1))
        out = out + torch.diff(torch.cat([zero, step, zero], axis), dim=axis)
    whole = values[0][:, None, None] + values[1][None, :, None] + values[2][None, None]
    whole[0, 0, 0] = 1
    waves = torch.einsum("bzyx,iz,jy,kx->bijk", out, *rows)
    return -torch.einsum("bijk,iz,jy,kx->bzyx", waves / whole, *rows)


def lap_steps(lap):
    """Steps of the turn from where in its lap each place lies (cosine and sine, short where unsure), and the trust in each."""
    steps, trust = [], []
    for axis in range(3):
        p, q = neighbours(lap, axis)
        y, x = q[:, 1] * p[:, 0] - q[:, 0] * p[:, 1], (q * p).sum(1)
        none = y * y + x * x < 1e-6
        steps.append(torch.atan2(torch.where(none, 0.0, y), torch.where(none, 1.0, x)) / (2 * math.pi))
        trust.append((p * p).sum(1).clamp(min=1e-6).sqrt() * (q * q).sum(1).clamp(min=1e-6).sqrt())
    return steps, trust


def soft(x, width):
    """Gaussian, with the edge carried on beyond itself."""
    r = math.ceil(3 * width)
    t = torch.arange(-r, r + 1, device=x.device).float()
    line, c = torch.exp(-(t**2) / 2 / width**2), x.shape[1]
    line = line / line.sum()
    for axis in range(3):
        shape, pad = [1, 1, 1, 1, 1], [0] * 6
        shape[axis + 2] = -1
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode="replicate"), line.view(shape).expand(c, *(-1,) * 4), groups=c)
    return x


@torch.no_grad()
def across_sheets(scan, outward):
    """From the scan alone, at half resolution: the direction in which brightness changes most, facing outward, and how plainly."""
    x = soft(F.avg_pool3d(scan.float(), 2), 0.7)
    g = torch.stack(torch.gradient(x[:, 0], dim=(1, 2, 3)), 1)
    J = soft(torch.stack([g[:, a] * g[:, b] for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], 1), 2.5)
    zz, yy, xx, zy, zx, yx = (J / (J[:, :3].sum(1, keepdim=True) + 1e-6)).unbind(1)
    start = v = outward.expand(-1, -1, *x.shape[2:]) / outward.norm(dim=1, keepdim=True)
    for _ in range(12):
        a, b, c = v.unbind(1)
        v = torch.stack([zz * a + zy * b + zx * c, zy * a + yy * b + yx * c, zx * a + yx * b + xx * c], 1) + 1e-4 * start
        size = v.norm(dim=1, keepdim=True)
        v = v / size
    return v * torch.sign((v * start).sum(1, keepdim=True) + 1e-6), size


@torch.no_grad()
def profile(scan, across):
    """The scan along the line across the sheets at every place: the same picture whichever way the sheet faces."""
    size = torch.tensor(scan.shape[2:], device=scan.device).float()
    places = [torch.arange(n, device=scan.device).float() * 2 + 0.5 for n in across.shape[2:]]
    base = torch.stack(torch.meshgrid(*places, indexing="ij"), 0)[None]
    at = lambda t: ((base + t * across + 0.5) * 2 / size[None, :, None, None, None] - 1).permute(0, 2, 3, 4, 1).flip(-1)
    return torch.cat([F.grid_sample(scan.float(), at(t), align_corners=False, padding_mode="border") for t in range(-REACH, REACH + 1)], 1)


class TurnField(nn.Module):
    def __init__(self, widths=(48, 96, 192, 384), depth=(2, 2, 3, 2), attention=4):
        super().__init__()
        self.lap = None
        first = widths[0]
        self.stem = nn.Sequential(nn.Conv3d(2, 24, 3, padding=1), nn.SiLU(), nn.Conv3d(24, first, 4, stride=2, padding=1))
        self.see = nn.Sequential(nn.Conv3d(4 + 2 * REACH + 1, 96, 1), nn.SiLU(), nn.Conv3d(96, 96, 1), nn.SiLU(), nn.Conv3d(96, first, 3, padding=1))
        self.down = nn.ModuleList(nn.Sequential(*(Residual(c, c) for _ in range(d))) for c, d in zip(widths, depth))
        pairs = list(zip(widths, widths[1:]))
        self.join = nn.ModuleList(nn.Conv3d(a, b, 2, stride=2) for a, b in pairs)
        self.lift = nn.ModuleList(nn.ConvTranspose3d(b, a, 2, stride=2) for a, b in pairs)
        self.up = nn.ModuleList(nn.Sequential(Residual(2 * a, a), Residual(a, a)) for a, _ in pairs)
        self.mid = nn.Sequential(*(Attend(widths[-1]) for _ in range(attention)))
        self.head = nn.Sequential(nn.GroupNorm(8, first), nn.SiLU(), nn.Conv3d(first, 11, 3, padding=1))
        self.slope = nn.Parameter(torch.tensor(5.5))
        nn.init.zeros_(self.head[2].weight)

    def body(self, x):
        kept = []
        for down, join in zip(self.down, self.join):
            x = down(x)
            kept.append(x)
            x = join(x)
        x = self.mid(self.down[-1](x))
        for up, lift, skip in reversed(list(zip(self.up, self.lift, kept))):
            x = up(torch.cat([lift(x), skip], 1))
        return self.head(x)

    def forward(self, scan, ramp):
        """scan (b, 1, z, y, x) about zero mean; ramp: how far outward, over 80 voxels.

        Gives, at half resolution, the turn, the log of its spread, and the log of three doubts:
        for every 10 voxels travelled; for every 10 outward, turns missed; the same, turns invented.
        """
        kind = scan.device.type
        with torch.autocast(kind, enabled=False):
            slope = torch.gradient(F.avg_pool3d(ramp.float(), 2)[:, 0], dim=(1, 2, 3))
            outward = torch.stack([d.mean((1, 2, 3)) for d in slope], 1)[:, :, None, None, None]
            across, plain = across_sheets(scan, outward)
            line = profile(scan, across)
        out = self.body(self.stem(torch.cat([scan, ramp], 1)) + self.see(torch.cat([across, plain, line], 1))).float()
        with torch.autocast(kind, enabled=False):
            pace = self.slope * outward.norm(dim=1) * torch.exp(out[:, 5].clamp(-3, 3))
            self.lap = lap = out[:, 9:11] / (1 + (out[:, 9:11] ** 2).sum(1, keepdim=True)).sqrt()
            counted = edges_of(pace[:, None] * across + 0.1 * out[:, 6:9])
            steps = [trust * seen + (1 - trust) * guess for seen, trust, guess in zip(*lap_steps(lap), counted)]
            turn = add_up(steps) + out[:, 0]
            a, (c, s) = 2 * math.pi * turn, lap.unbind(1)
            ahead = torch.atan2((s * a.cos() - c * a.sin()).mean((1, 2, 3)), (c * a.cos() + s * a.sin()).mean((1, 2, 3)) + 1e-9)
            turn = turn + (ahead / (2 * math.pi))[:, None, None, None]  # sheets sit at whole numbers
        return turn, (out[:, 1] - 1).clamp(-2.5, 3), (out[:, 2:5] - 2).clamp(-7, 3)
