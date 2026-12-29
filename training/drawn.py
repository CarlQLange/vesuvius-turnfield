"""Drawing as something the numbers must hold: which papyrus of a lap its page runs along. The page is the innermost ply of the lap.

Labels need no patches and no hand's choice of ply, only traced laps and the scan. Between lap k's tracing and lap k + 1's, where one stretch of air is
clearly the widest, that air is the gap, so the papyrus straight after it is lap k + 1's inner face. From there outward: up to PAGE deep is the page,
from PLY on is another ply or the sheet's back, and between the two isn't asked. Depths are shares of the lap spacing there, so they hold at any zoom. Papyrus past the tracing is asked too, for that's where loose
plies lie, up to the next clear air, half the way to lap k + 2's tracing, or PAST of a spacing, whichever comes first. Pressed places with no clear air give no labels.

A place is a disc of one lap, REACH voxels in radius. Its papyrus goes to a small transformer all at once. In half the places the lap's number
is made wrong over part of the disc, as a count goes wrong, so that the numbers must tell what the lap's number can't."""

import torch
import torch.nn as nn
import torch.nn.functional as F

import here  # noqa: F401, finds the network and the pipeline
from embed import read
from faces import CLEAR, STEP, TWICE, outward, runs
from joined import halfway, softer

PAGE, PLY, PAST, REACH = 0.3, 0.42, 0.6, 55.0  # depths as shares of the way from one lap to the next there; the last in voxels
LEAST = 15  # answers of each kind a block needs
ASKED, OTHERS = 224, 64  # points of the lap, and of the laps beside it, in one place
YES, NO, UNKNOWN = 1, 0, -1


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def labelled(scan, ramp, at, lap, many=3000, most=70.0):
    """scan and ramp (1, z, y, x), at (n, 3) x, y, z from -1 to 1, lap (n,). Gives papyrus points (m, 3) in voxels from the middle, their laps, and
    whether each is on its lap's page: YES, NO or UNKNOWN."""
    none = at[:0], lap[:0], lap[:0]
    if len(at) < 100:
        return none
    side, out = scan.shape[-1], outward(ramp)
    every = at * side / 2
    pick = torch.randperm(len(at), device=at.device)[:many]
    x, mine = every[pick], lap[pick]
    far = torch.cdist(x, every)
    d, j = torch.where(lap[None] == mine[:, None] + 1, far, torch.inf).min(1)
    ok = d < most
    x, mine, y, d = x[ok], mine[ok], every[j[ok]], d[ok]
    if len(x) < 20:
        return none
    way = (y - x) / d[:, None]
    ok = way @ out > 0.7  # a slanting line would say more depth than there is
    x, mine, y, d, way = x[ok], mine[ok], y[ok], d[ok], way[ok]
    if len(x) < 20:
        return none
    beyond = torch.where(lap[None] == mine[:, None] + 2, torch.cdist(y, every), torch.inf).min(1).values / 2
    end = d + torch.minimum(beyond, PAST * d)
    t = torch.arange(0, most * (1 + PAST), STEP, device=at.device)
    line = x[:, None] + way[:, None] * t[None, :, None]
    within = (line.abs() < side / 2 - 1).all(2)
    grey, half = softer(scan.float(), 0.7), halfway(scan)
    air = (read(grey, (line * 2 / side).reshape(-1, 3))[:, 0].view(len(x), -1) < half) & within
    between = t[None] <= d[:, None]
    size = runs(air & between) * STEP
    widest = size.max(1).values
    rest = torch.where(size == widest[:, None], 0.0, size).max(1).values
    same = (size == widest[:, None]) & (size > 0)
    first = same.float().argmax(1)
    last = same.shape[1] - 1 - same.flip(1).float().argmax(1)
    good = (widest >= CLEAR) & (widest >= TWICE * rest) & ((last - first + 1) * STEP == widest) & (first > 0) & (t[last] < d)
    stop = (runs(air) * STEP >= CLEAR) & ~between  # the next clear air past the tracing
    open_ = (stop.cumsum(1) == 0) & (t[None] <= end[:, None])
    after = torch.arange(len(t), device=at.device)[None] > last[:, None]
    some = after & open_ & within & ~air & good[:, None] & (torch.rand_like(size) < 0.25)
    row, k = torch.nonzero(some, as_tuple=True)
    deep = (t[k] - t[last[row]]) / d[row]
    page = torch.where(deep <= PAGE, YES, torch.where(deep >= PLY, NO, UNKNOWN))
    return line[row, k], mine[row] + 1, page


def smooth(u, v, d, scale=REACH, rounds=4):
    """A gently bent surface through points, those off it let go; gives how far each lies off it."""
    a = torch.stack([torch.ones_like(u), u / scale, v / scale, (u / scale) ** 2, u * v / scale**2, (v / scale) ** 2], 1).double()
    w, held, d = torch.ones_like(d).double(), torch.diag(a.new_tensor([0, 0, 0, 1, 1, 1])) * len(d) * 0.02 + 1e-6 * torch.eye(6, device=d.device, dtype=torch.double), d.double()
    for _ in range(rounds):
        c = torch.linalg.solve((a * w[:, None]).T @ a + held, (a * w[:, None]).T @ d)
        w = 1 / (1 + ((d - a @ c) / 3) ** 2)
    return (d - a @ c).float()


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def places(scan, ramp, at, lap, many=8):
    """Up to `many` places in a block. Gives points (p, n, 3) from -1 to 1, where they lie in the place (p, n, 3): two ways along the sheet and how far off
    a smooth surface; what each is (p, n), 0 asked, 1 of another lap, -1 empty; and the answer (p, n). None if there's too little to ask."""
    x, k, page = labelled(scan, ramp, at, lap)
    if (page == YES).sum() < LEAST or (page == NO).sum() < LEAST:
        return None
    side, out = scan.shape[-1], outward(ramp)
    one = F.normalize(torch.linalg.cross(out, out.new_tensor([0.0, 0.0, 1.0]) if out[2].abs() < 0.9 else out.new_tensor([1.0, 0.0, 0.0])), dim=0)
    frame, found = torch.stack([one, torch.linalg.cross(out, one), out]), []
    heart = x[torch.nonzero(page == NO)[:, 0]]  # places with more than one ply: elsewhere there's nothing to choose
    for c, L in ((heart[i], k[torch.nonzero(page == NO)[i, 0]]) for i in torch.randint(len(heart), (3 * many,)).tolist()):
        if len(found) == many:
            break
        q = (x - c) @ frame.T
        near = torch.nonzero((q[:, :2].norm(dim=1) < REACH) & (q[:, 2].abs() < 45))[:, 0]
        q, name = q[near], k[near].clone()
        if torch.rand(()) < 0.5:  # the count slips over part of the place: a neighbour's papyrus carries this lap's number, or some of this lap's carries a neighbour's
            side_ = q @ F.normalize(torch.randn(3, device=q.device), dim=0) > torch.rand((), device=q.device) * 60 - 30
            other = L + (1 if torch.rand(()) < 0.5 else -1)
            name = torch.where(side_ & (name == other), L, name) if torch.rand(()) < 0.7 else torch.where(side_ & (name == L), other, name)
        asked = name == L
        if asked.sum() < 30:
            continue
        true = torch.where(k[near] == L, page[near], NO)  # a neighbour's papyrus is never this lap's page
        if min((true[asked] == q_).sum() for q_ in (YES, NO)) < 5:
            continue
        rows = [v[torch.randperm(len(v), device=v.device)[:n]] for v, n in ((torch.nonzero(asked)[:, 0], ASKED), (torch.nonzero(~asked)[:, 0], OTHERS))]
        plane = q[rows[0], 2]
        base = smooth(q[rows[0], 0], q[rows[0], 1], plane)
        r = torch.cat(rows)
        lift = q[r].clone()
        if len(rows[1]):  # the neighbours' heights off the same surface: by the nearest asked point along the sheet
            beside = torch.cdist(q[rows[1], :2], q[rows[0], :2]).argmin(1)
            lift[len(rows[0]) :, 2] = q[rows[1], 2] - (plane - base)[beside]
        lift[: len(rows[0]), 2] = base
        n, full = len(r), ASKED + OTHERS
        kind = torch.full((full,), -1, device=x.device)
        kind[: len(rows[0])], kind[len(rows[0]) : n] = 0, 1
        answer = torch.full((full,), UNKNOWN, device=x.device)
        answer[: len(rows[0])] = true[rows[0]]
        found.append((F.pad(x[near[r]] * 2 / side, (0, 0, 0, full - n)), F.pad(lift, (0, 0, 0, full - n)), kind, answer))
    return tuple(torch.stack(v) for v in zip(*found)) if found else None


class Drawn(nn.Module):
    """For each point of a place, whether the lap's page runs along it, all points seen together. 250,000 weights."""

    def __init__(self, long=128, wide=96, deep=3):
        super().__init__()
        self.kind = nn.Embedding(3, wide)
        self.said = nn.Sequential(nn.LayerNorm(long, elementwise_affine=False), nn.Linear(long, wide))
        self.where = nn.Sequential(nn.Linear(21, wide), nn.SiLU(), nn.Linear(wide, wide))
        layer = nn.TransformerEncoderLayer(wide, 4, 2 * wide, 0.0, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, deep, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(wide), nn.Linear(wide, 1))

    def forward(self, numbers, where, kind):
        """numbers (p, n, 128), where (p, n, 3) in voxels, kind (p, n). Gives (p, n), above nought for the page."""
        q = where / where.new_tensor([60.0, 60.0, 10.0])
        w = torch.cat([q] + [f(q * k) for k in (1.5, 4, 10) for f in (torch.sin, torch.cos)], -1)
        return self.out(self.body(self.kind(kind + 1) + self.said(numbers) + self.where(w), src_key_padding_mask=kind < 0))[..., 0]


def said(head, field, got):
    points, where, kind, _ = got
    return head(read(field, points.flatten(0, 1)).view(*points.shape[:2], -1).float(), where, kind).float()


def loss(head, fields, scans, ramps, points):
    """The same call as faces.loss. Page and not page weigh alike. None where no block has places to ask about."""
    losses = []
    for field, scan, ramp, (at, lap) in zip(fields, scans, ramps, points):
        got = places(scan, ramp, at, lap)
        if got is None:
            continue
        with torch.autocast(field.device.type, enabled=False):
            guess = said(head, field.float(), got)
        losses.append(sum(F.binary_cross_entropy_with_logits(guess[got[3] == q], guess.new_full(((got[3] == q).sum(),), q)) for q in (YES, NO)) / 2)
    return sum(losses) / len(losses) if losses else None


@torch.no_grad()
def right(describe, head, kept):
    """On blocks kept from the training: the share of page points and of others told right, and what the best single cut by height alone gets (`ruler`)."""
    say, true, high = [], [], []
    for scans, ramps, points in kept:
        for scan, ramp, (at, lap) in zip(scans, ramps, points):
            torch.manual_seed(0)
            got = places(scan, ramp, at, lap)
            if got is not None:
                on = got[3] != UNKNOWN
                say.append(said(head, describe(scan, ramp)[None][0].float(), got)[on] > 0), true.append(got[3][on]), high.append(got[1][..., 2][on])
    if not say:
        return {}
    say, true, high = torch.cat(say), torch.cat(true), torch.cat(high)
    half = lambda s: float((s[true == YES].float().mean() + (~s[true == NO]).float().mean()) / 2)
    return dict(page=round(float(say[true == YES].float().mean()), 4), other=round(float((~say[true == NO]).float().mean()), 4), both=round(half(say), 4), ruler=round(max(half(high < c) for c in range(-12, 13)), 4), asked=len(true))
