"""Carrying a page on, as something the 128 numbers must hold. Part of one traced page is shown and the rest hidden. Of many places further along, on the
page itself, on the laps beside it and on the sheet's other face, the network says which carry the page on.

Two sorts of question, half and half: which places lie on the same face of the same sheet, asked where air shows both faces, and which lie in the same
sheet at any depth, asked in pressed papyrus too."""

import torch
import torch.nn as nn
import torch.nn.functional as F

import here  # noqa: F401, finds the network and the pipeline
from embed import read
from faces import labelled, outward

KNOWN, OFFERED = 24, 48  # places shown of the page so far, and places to choose from


class Onward(nn.Module):
    """How well each offered place carries on the page shown. Every place is its 128 numbers and where it lies from the page's edge: outward, onward and
    sideways, so it's the same whichever way a roll is turned. Each offered place is judged by itself, as a drawing meets them."""

    def __init__(self, long=128, wide=64):
        super().__init__()
        self.place = nn.Sequential(nn.Linear(long + 4, wide), nn.SiLU(), nn.Linear(wide, wide))
        self.ask, self.key = nn.Linear(wide, wide), nn.Linear(wide, wide)
        self.say = nn.Sequential(nn.Linear(4 * wide + 4, wide), nn.SiLU(), nn.Linear(wide, 1))

    def forward(self, known, at, offered, to, face):
        """known (q, k, 128) at (q, k, 3), offered (q, m, 128) at to (q, m, 3), both in voxels from the edge; face (q,) one where the face is asked. Gives (q, m)."""
        sort = face[:, None, None].float()
        placed = lambda v, x: self.place(torch.cat([v, x / 20, sort.expand(-1, v.shape[1], 1)], 2))
        shown, new = placed(known, at), placed(offered, to)
        near = (self.ask(new) @ self.key(shown).transpose(1, 2) / shown.shape[2] ** 0.5).softmax(2)
        got, slope = near @ shown, near @ at
        return self.say(torch.cat([new, got, new * got, (new - got).abs(), (to - slope) / 20, sort.expand(-1, new.shape[1], 1)], 2))[..., 0]


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def questions(scan, ramp, at, lap, many=96):
    """Pages with their further part hidden. Gives places (n, 3) from -1 to 1, then for each question which are shown (q, KNOWN) and offered (q, OFFERED),
    where those lie from the page's edge, which offered ones are right, and whether the face is asked. None where there's nothing to ask."""
    side, way = scan.shape[-1], outward(ramp)
    x, k, face = labelled(scan, at, lap)
    traced = torch.randperm(len(at), device=at.device)[:3000]
    inside = torch.randperm(len(x), device=x.device)[:2000]
    pools = [(torch.cat([at[traced] * side / 2, x[inside]]), torch.cat([lap[traced], k[inside]]), 0), (x[face >= 0], face[face >= 0], 1)]
    places, asked, n = [], [], 0
    for x, name, sort in pools:
        if len(x) < 200:
            continue
        start = torch.randint(len(x), (4 * many,), device=x.device)
        d = torch.cdist(x[start], x)
        alike = name[start][:, None] == name[None]
        far = torch.rand(len(start), 1, device=x.device) * 32 + 12  # how far on the page is asked for, drawn alike from 12 to 44 voxels
        fit = torch.where(alike, (d - far).abs(), torch.inf)
        off, goal = fit.min(1)
        go = x[goal] - x[start]
        on = F.normalize(go - (go @ way)[:, None] * way, dim=1)
        axes = torch.stack([way.expand_as(on), on, torch.linalg.cross(way.expand_as(on), on)], 2)
        put = (x[None] - x[start][:, None]) @ axes  # outward, onward, sideways
        shown = alike & (put[..., 1] <= 0) & (d < 28)
        ball = (torch.cdist(x[goal], x) < 20) & (put[..., 1] > 6)
        right, wrong = ball & alike, ball & ~alike
        ok = (off < 4) & (shown.sum(1) >= 6) & (right.sum(1) >= 3) & (wrong.sum(1) >= 6)
        rows = torch.nonzero(ok)[:many, 0]
        if not len(rows):
            continue
        shown, right, wrong, put = shown[rows], right[rows], wrong[rows], put[rows]
        some = lambda mask, m: torch.multinomial(mask.float(), m, replacement=True)
        known = some(shown, KNOWN)
        offered = torch.cat([some(right, OFFERED // 4), some(wrong, OFFERED - OFFERED // 4)], 1)
        true = torch.zeros_like(offered, dtype=torch.bool)
        true[:, : OFFERED // 4] = True
        lie = lambda pick: put.gather(1, pick[..., None].expand(-1, -1, 3))
        places.append(x * 2 / side)
        asked.append((known + n, offered + n, lie(known), lie(offered), true, torch.full((len(rows),), sort, device=x.device)))
        n += len(x)
    return (torch.cat(places), *(torch.cat(v) for v in zip(*asked))) if asked else None


def answers(head, field, asked):
    places, known, offered, at, to, true, face = asked
    numbers = read(field, places)
    return head(numbers[known], at, numbers[offered], to, face).float()


def loss(head, fields, scans, ramps, points):
    """The chance given to the right places, of all that were offered, and beside it a plain yes or no on each, so that a score means the same on every page."""
    losses = []
    for field, scan, ramp, (at, lap) in zip(fields, scans, ramps, points):
        asked = questions(scan, ramp, at, lap) if len(at) >= 200 else None
        if asked is None:
            continue
        said, true, face = answers(head, field, asked), asked[5], asked[6]
        choice = said.logsumexp(1) - said.masked_fill(~true, -torch.inf).logsumexp(1)
        plain = F.binary_cross_entropy_with_logits(said, true.float(), reduction="none")
        each = choice + (plain[true].view(len(said), -1).mean(1) + plain[~true].view(len(said), -1).mean(1)) / 2
        losses += [each[face == q].mean() for q in (0, 1) if (face == q).any()]
    return sum(losses) / len(losses) if losses else None


def flat(at, to):
    """What laying a flat sheet through the shown places gives: how far off it each offered place lies, the less the better."""
    ones = lambda x: torch.cat([x[..., 1:], torch.ones_like(x[..., :1])], 2)
    a = ones(at)
    keep = torch.eye(3, device=at.device) * torch.tensor([20.0, 20.0, 0.01], device=at.device)  # hold it level where the places shown don't settle it
    slope = torch.linalg.solve(a.transpose(1, 2) @ a + keep, a.transpose(1, 2) @ at[..., :1])
    return -(to[..., 0] - (ones(to) @ slope)[..., 0]).abs()


@torch.no_grad()
def right(describe, head, places):
    """On places kept from the training: how often the place it likes best is on the page, and of a right and a wrong place how often it prefers the right one.
    `flat` is the same for a flat sheet laid through the part shown. describe(scan, ramp) gives a block's numbers."""
    rows = []
    for scans, ramps, points in places:
        for scan, ramp, (at, lap) in zip(scans, ramps, points):
            torch.manual_seed(0)  # the same questions at every look
            asked = questions(scan, ramp, at, lap) if len(at) >= 200 else None
            if asked is None:
                continue
            true = asked[5]
            for name, said in (("network", answers(head, describe(scan, ramp), asked)), ("flat", flat(asked[3], asked[4]))):
                best = true.gather(1, said.argmax(1, keepdim=True))[:, 0].float()
                r, w = said[true].view(len(said), -1, 1), said[~true].view(len(said), 1, -1)
                rows += [(name, "face" if f else "sheet", a, b) for f, a, b in zip(asked[6].tolist(), best.tolist(), (r > w).float().mean((1, 2)).tolist())]
    out = {}
    for sort in ("sheet", "face"):
        for name in ("network", "flat"):
            some = [r[2:] for r in rows if r[:2] == (name, sort)]
            if some:
                best, pair = (sum(v) / len(some) for v in zip(*some))
                out[f"{sort}, {name}"] = dict(best=round(best, 4), pairs=round(pair, 4), asked=len(some))
    return out
