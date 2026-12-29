"""Same sheet or the next one, inside one block: the lesson and the test for a network that gives every point of papyrus some numbers.

Two points 4 to 40 voxels apart lie on one traced lap or on two. A ruler that only knows which way is off the sheet gets most such pairs right:
is b level with a? So half of the lesson, and the mark that matters, is on hard pairs, where the ruler says the same of both kinds. There
a same-sheet pair is as far off level as a next-sheet pair, because the sheet bends or the two are pressed together.

The numbers only have to hold inside the block: a sheet's looks don't last long enough to name it further away."""

import numpy as np
import torch
import torch.nn.functional as F

import here  # noqa: F401, finds the network and the pipeline
import train  # noqa: F401, sets the path for the next two
from embed import read
from fibres import fibres
from views import view, view_at

FAR, WIDE, LEVEL = 40, 4, 2  # how far apart a pair may be, and the width of a step of distance and of a step off level, in voxels
TIGHT = 10.0  # voxels between laps under which they count as close


def softer(x, width):
    """x (n, z, y, x) blurred by a bell of this width in voxels."""
    t = torch.arange(-round(3 * width), round(3 * width) + 1, device=x.device, dtype=x.dtype)
    bell = torch.exp(-(t**2) / 2 / width**2)
    bell, x = (bell / bell.sum()).view(1, 1, -1, 1, 1), x[:, None]
    for k in range(3):
        side = [1, 1, 1, 1, 1]
        side[2 + k] = -1
        pad = [0, 0, 0]
        pad[k] = len(t) // 2
        x = F.conv3d(F.pad(x, [p for q in pad[::-1] for p in (q, q)], mode="replicate"), bell.view(side))
    return x[:, 0]


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def off_the_sheet(scan, at):
    """The way off the sheet (x, y, z) at places x, y, z from -1 to 1, by the scan (z, y, x) alone: where its brightness changes most."""
    slopes = torch.stack(torch.gradient(softer(scan.float()[None], 1.8)[0])[::-1])
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    seen = read(softer(F.avg_pool3d(torch.stack([slopes[i] * slopes[j] for i, j in pairs]), 2), 2), at)
    return torch.linalg.eigh(seen[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3).cpu())[1][:, :, 2].to(at.device)


def off_level(scan, at):
    """The ruler: how far off level each pair is, in voxels, by the way off the sheet at either end, whichever says more."""
    off, place = off_the_sheet(scan, at), at * scan.shape[-1] / 2
    along = ((off * place).sum(1)[:, None] - off @ place.T).abs()
    return torch.maximum(along, along.T)


def kinds(scan, at, lap):
    """For every pair: which count, whether on one lap, its step of distance, and its step of distance and off level together."""
    far, level = torch.cdist(at, at) * scan.shape[-1] / 2, off_level(scan, at)
    step = (far / WIDE).long().clamp(max=FAR // WIDE)
    both = step * (FAR // LEVEL + 1) + (level / LEVEL).long().clamp(max=FAR // LEVEL)
    return (far >= WIDE) & (far < FAR), lap[:, None] == lap[None], step, both, level


def evened(cell, same, least=10):
    """A weight for each pair, so that both kinds count alike in every cell. Cells without some of each count for nothing."""
    if not len(cell):
        return torch.zeros(0, device=cell.device)
    kind = cell * 2 + same
    size = torch.bincount(kind, minlength=2 * int(cell.max()) + 2).float()
    pairs = size.view(-1, 2)
    worth = torch.where(pairs.min(1).values > least, pairs.min(1).values.sqrt(), 0.0)
    return (worth[:, None] / pairs.clamp(min=1)).flatten()[kind]


def lesson(field, scans, points, sharp, edge, many=1200):
    """The loss for a few blocks. sharp and edge: how a distance between two points' numbers turns into a chance that they're on one sheet."""
    losses = []
    for f, scan, (at, lap) in zip(field.float(), scans, points):
        if len(at) < 100:
            continue
        some = torch.randperm(len(at), device=at.device)[:many]
        at, lap = at[some], lap[some]
        counts, same, step, both, _ = kinds(scan[0], at, lap)
        same = same[counts]
        v, (a, b) = read(f, at), torch.nonzero(counts, as_tuple=True)
        wrong = F.binary_cross_entropy_with_logits(edge - sharp * ((v[a] - v[b]) ** 2).sum(1).add(1e-6).sqrt(), same.float(), reduction="none")
        for cell in (step, both):
            weight = evened(cell[counts], same)
            if weight.any():
                losses.append((wrong * weight).sum() / weight.sum())
    return sum(losses) / len(losses) if losses else None


def clear(scan, here, there, least=3.0):
    """Whether a straight line between two places crosses air at least this many voxels wide. Places x, y, z from -1 to 1, scan (1, z, y, x)."""
    n = 48
    t = torch.linspace(0, 1, n, device=here.device)[None, :, None]
    air = read(softer(scan.float(), 0.7), (here[:, None] * (1 - t) + there[:, None] * t).reshape(-1, 3))[:, 0].view(len(here), n) < halfway(scan)
    run, longest = torch.zeros(len(here), device=here.device), torch.zeros(len(here), device=here.device)
    for a in air.unbind(1):
        run = (run + 1) * a
        longest = torch.maximum(longest, run)
    return longest * torch.linalg.vector_norm(there - here, dim=1) * scan.shape[-1] / 2 / (n - 1) >= least


def counted(turns, points, scans=None, air=1.0, far=110, most=3, many=1200, tight=1.0):
    """How far the count between two traced points is from the laps between them, whatever the distance and the laps weighing alike.
    air: how many times as much a pair on neighbouring laps counts where clear air parts them.
    tight: how many times as much a pair counts whose laps lie under TIGHT voxels apart as shown, where a count that leans on distance falls short."""
    losses = []
    for i, (turn, (at, lap)) in enumerate(zip(turns, points)):
        if len(at) < 100:
            continue
        some = torch.randperm(len(at), device=at.device)[:many]
        at, lap = at[some], lap[some].float()
        apart, gap = lap[None] - lap[:, None], torch.cdist(at, at) * turn.shape[-1]
        a, b = torch.nonzero((gap >= WIDE) & (gap < far) & (apart >= 0) & (apart <= most), as_tuple=True)
        if len(a) < 100:
            continue
        said, true = read(turn[None], at)[:, 0], apart[a, b]
        cell = (gap[a, b] / 12).long() * (most + 1) + true.long()
        size = torch.bincount(cell).float()
        weight = torch.where(size > 10, 1 / size.clamp(min=1).sqrt(), 0.0)[cell]
        if tight != 1:
            weight = weight * torch.where((true > 0) & (gap[a, b] < TIGHT * true), tight, 1.0)
        if air != 1:
            next_ = torch.nonzero(true == 1)[:, 0]
            next_ = next_[gap[a, b][next_] < 40]
            next_ = next_[torch.randperm(len(next_), device=at.device)[:8000]]
            if len(next_):
                with torch.no_grad():
                    weight[next_[clear(scans[i], at[a[next_]], at[b[next_]])]] *= air
        losses.append((F.smooth_l1_loss(said[b] - said[a], true, beta=0.25, reduction="none") * weight).sum() / weight.sum().clamp(min=1e-6))
    return sum(losses) / len(losses) if losses else None


def paced(turns, points, many=1200):
    """How far the pace of the count over a whole block is from the true one, as a ratio. Any two points, near or far."""
    losses = []
    for turn, (at, lap) in zip(turns, points):
        if len(at) < 100:
            continue
        a, b = torch.randint(len(at), (2, 6 * many), device=at.device)
        said, true = read(turn[None], at)[:, 0], (lap[b] - lap[a]).float()
        if true.abs().max() >= 1:
            ratio = ((said[b] - said[a]) * true).sum() / (true**2).sum()
            losses.append(F.smooth_l1_loss(ratio.clamp(min=0.05).log(), ratio.new_zeros(()), beta=0.2))
    return sum(losses) / len(losses) if losses else None


def halfway(scan):
    """The grey between air and papyrus: where a line cuts the greys into the two most unlike halves."""
    grey = scan[(scan > -1.99) & (scan < 6)].float()
    many = torch.histc(grey, 200, -2, 6)
    middle = torch.linspace(-2, 6, 201, device=scan.device)[1:] - 0.02
    below, total = many.cumsum(0), (many * middle).cumsum(0)
    above = below[-1] - below
    return middle[(below * above * (total / below.clamp(min=1) - (total[-1] - total) / above.clamp(min=1)) ** 2).argmax()]


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def airs(scan, ramp, many=4000, most=16, leasts=(1.5, 4.0)):
    """For some places in papyrus, straight across the sheet, outward and then inward: voxels to the first air, and how wide that air is, both as shares
    of `most`. The width is nan where no air comes within reach. Asked once of any air, cracks inside a sheet included, and once of clear air alone, as no
    one width tells a crack from a gap. scan (1, z, y, x)."""
    from turnfield.net import across_sheets

    side, half = scan.shape[-1], halfway(scan)
    r = ramp[0].float()
    way = 80 * torch.stack([r[1, 0, 0] - r[0, 0, 0], r[0, 1, 0] - r[0, 0, 0], r[0, 0, 1] - r[0, 0, 0]])[None, :, None, None, None]
    x = torch.rand(3 * many, 3, device=scan.device) * 1.9 - 0.95
    grey = softer(scan.float(), 0.7)
    x = x[read(grey, x)[:, 0] > half][:many]
    if len(x) < 100:
        return x[:0], torch.zeros(0, 4 * len(leasts), device=x.device)
    off = F.normalize(read(across_sheets(scan[None].float(), way)[0][0].float(), x), dim=1).flip(1)  # x, y, z
    t = torch.arange(0.5, 2 * most + 0.5, 0.5, device=x.device)
    told = []
    for least, turn in ((l, w) for l in leasts for w in (1, -1)):
        line = x[:, None] + turn * t[None, :, None] * off[:, None] * 2 / side
        air = (read(grey, line.reshape(-1, 3))[:, 0].view(len(x), -1) < half).float()
        inside = (line.abs() < 1).all(2)
        need = int(least / 0.5)
        starts = F.avg_pool1d(F.pad(air, (0, need - 1))[:, None], need, 1)[:, 0] > 0.99
        near = starts[:, : 2 * most]
        first = torch.where(near.any(1), near.float().argmax(1), 2 * most)
        after = torch.arange(len(t), device=x.device)[None] >= first[:, None]
        wide = ((air > 0) | ~after).long().cumprod(1).sum(1) - first
        known = inside.gather(1, (first + wide).clamp(max=len(t) - 1)[:, None])[:, 0]
        far = (first * 0.5 / most).clamp(max=1)
        wide = torch.where(near.any(1), (wide * 0.5 / most).clamp(max=1), torch.nan)
        told += [torch.where(known, far, torch.nan), torch.where(known, wide, torch.nan)]
    return x, torch.stack(told, 1)


def grain(x, width=1.5):
    """What is left of a scan (b, 1, z, y, x) without its smooth part: texture of about two to six voxels."""
    return x - softer(x[:, 0].float(), width)[:, None]


def shares(said, true, on):
    """The share of the ups and downs that is missed, 1 for a flat guess: of plain grey, and of the grain alone."""
    missed = lambda a, b: ((a - b)[on] ** 2).mean() / b[on].var().clamp(min=1e-3)
    return missed(said, true), missed(grain(said), grain(true))


@torch.no_grad()
def bend(across, width=2.0):
    """How much the sheet bends at each point, in turns of the direction across it for every 40 voxels: above 0 where it closes round the inside."""
    along = [torch.gradient(across[:, k].float(), dim=k + 1)[0] for k in range(3)]
    return (softer(sum(along), width) * 20).clamp(-3, 3)[:, None]


@torch.no_grad()
def by_face(line, half):
    """How much each look along the line across the sheet matters: most round the nearest face, from about 4 outside it to 8 inside. line (b, 33, z, y, x),
    half (b,) the grey between air and papyrus. Nothing where the point itself lies in air."""
    solid = line.float() > half.view(-1, 1, 1, 1, 1)
    edge = solid[:, 1:] != solid[:, :-1]  # between look k and look k + 1
    k = torch.arange(33, device=line.device).view(1, 33, 1, 1, 1)
    far = torch.where(edge, (k[:, 1:] - 16.5).abs(), 99.0)
    near, where = far.min(1, keepdim=True)
    outward = where >= 16
    inside = torch.where(outward, where + 0.5 - k, k - where - 0.5)  # voxels inside the sheet from that face
    weight = 0.15 + 0.85 * ((inside > -4) & (inside < 8))
    return torch.where(near < 90, weight, 0.15) * solid[:, 16:17]


def given_back(said, bent, line, across, scans):
    """How far the line across the sheet, and the bend, read out of the numbers are from the true ones, as a share of a flat guess."""
    w = by_face(line, torch.stack([halfway(s) for s in scans]))
    line = line.float().clamp(-3, 4)
    level = (line * w).sum() / w.sum().clamp(min=1)
    lost = (((said - line) ** 2) * w).sum() / (((line - level) ** 2) * w).sum().clamp(min=1e-3)
    on, true = w[:, 16:17] > 0, bend(across)
    return lost, F.smooth_l1_loss(bent[on], true[on], beta=0.25)


def told(turns, points, pairs, apart, trust, beta=0.25):
    """How far the count between two places is from what a better teacher than turnfield's network alone says lies between them, each pair weighed by
    the teacher's chance of being right. points: for each block the places in view and their rows in the teacher's list."""
    wrong, weight = [], []
    pairs, apart, trust = (t.to(turns.device) for t in (pairs, apart, trust))
    for turn, (at, row) in zip(turns, points):
        if len(at) < 2:
            continue
        where = torch.full((int(pairs.max()) + 1 if len(pairs) else 1,), -1, device=at.device)
        row, seen = row[row < len(where)], row < len(where)
        where[row] = torch.arange(len(at), device=at.device)[seen]
        a, b = where[pairs].T
        ok = (a >= 0) & (b >= 0)
        said = read(turn[None], at)[:, 0]
        wrong.append(F.smooth_l1_loss(said[b[ok]] - said[a[ok]], apart[ok], beta=beta, reduction="none").clamp(max=3))
        weight.append(trust[ok])
    if sum(map(len, wrong)) < 50:
        return None
    wrong, weight = torch.cat(wrong), torch.cat(weight)
    return (wrong * weight).sum() / weight.sum().clamp(min=1e-3)


def aired(said, scans, ramps):
    """How far what the numbers say of the air on each side of a sheet is from what the scan shows."""
    losses = []
    for s, scan, ramp in zip(said, scans, ramps):
        x, true = airs(scan, ramp)
        if len(x):
            got, ok = read(s, x), true.isfinite()
            losses += [F.smooth_l1_loss(got[:, k][ok[:, k]], true[:, k][ok[:, k]], beta=0.1) for k in range(true.shape[1]) if ok[:, k].sum() >= 20]
    return sum(losses) / len(losses) if losses else None


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def facts(scan, ramp, at, lap, more=False, many=1200, wide=16, most=60):
    """For some traced points: the way off the sheet as the tracing has it, how far along it the next lap lies, and how long the run of papyrus
    through it is, in voxels of this view, and how far it leans from the way outward. nan where that can't be told. Places x, y, z from -1 to 1.
    more: also how far the next lap inward lies, and which way the fibres run."""
    if len(at) < 100:
        return at[:0], torch.zeros(0, 12 if more else 5, device=at.device)
    side = scan.shape[-1]
    some = torch.randperm(len(at), device=at.device)[:many]
    here, every, mine = at[some] * side / 2, at * side / 2, lap[some]
    far = torch.cdist(here, every)
    d, j = torch.where(mine[:, None] == lap[None], far, torch.inf).topk(min(12, len(at)), largest=False)
    w = (d < wide).float()[..., None]
    near = torch.nan_to_num(every[j]) - (every[j] * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)
    size, line = (t.to(at.device) for t in torch.linalg.eigh((near * w).transpose(1, 2).bmm(near).cpu()))
    slope = ramp.float()
    way = F.normalize(torch.stack([slope[0, 0, 1] - slope[0, 0, 0], slope[0, 1, 0] - slope[0, 0, 0], slope[1, 0, 0] - slope[0, 0, 0]]), dim=0)
    off = line[:, :, 0] * torch.where(line[:, :, 0] @ way < 0, -1.0, 1.0)[:, None]
    flat = (w.sum((1, 2)) >= 8) & (size[:, 0] < 0.1 * size[:, 1])

    def gap(way):
        d, j = torch.where(lap[None] == mine[:, None] + way, far, torch.inf).min(1)
        along = ((every[j] - here) * off).sum(1) * way
        return torch.where(flat & (d < most) & (along > 2) & (along > 0.8 * d), along, torch.nan)[:, None]

    reach = 20
    t = torch.arange(-reach, reach + 0.5, 0.5, device=at.device)
    grey = read(softer(scan.float()[None], 0.7), ((here[:, None] + t[None, :, None] * off[:, None]) * 2 / side).reshape(-1, 3))[:, 0].view(len(here), -1)
    solid, middle = grey > halfway(scan), len(t) // 2
    run = lambda on: on.long().cumprod(1).sum(1) * 0.5
    thick = run(solid[:, middle + 3 :]) + run(solid[:, : middle - 2].flip(1)) + 2.5
    inside = solid[:, middle - 2 : middle + 3].any(1) & flat & (thick < 2 * reach - 4)
    lean = torch.where(flat[:, None], off - (off @ way)[:, None] * way, torch.nan)
    told = [gap(1), torch.where(inside, thick, torch.nan)[:, None], lean]
    if more:
        told += [gap(-1), torch.where(flat[:, None], fibres(scan[None], at[some], off), torch.nan)]
    return at[some], torch.cat(told, 1)


def known(said, rate, sizes, truths):
    """How far the facts read out of the numbers are from the true ones, and how far the count's own pace at each point is from one turn a gap."""
    wrong, paces = [], []
    for s, r, (at, true) in zip(said, rate, truths):
        if not len(at):
            continue
        true, got = true / torch.tensor(sizes, device=true.device), read(s, at)
        for some in (slice(0, 1), slice(1, 2), slice(2, 5), slice(5, 6), slice(6, 12))[: 5 if len(sizes) > 5 else 3]:
            ok = true[:, some].isfinite().all(1)
            if ok.sum() >= 20:
                wrong.append(F.smooth_l1_loss(got[ok][:, some], true[ok][:, some], beta=0.25))
        ok = true[:, 0].isfinite()
        if ok.sum() >= 20:
            off = (read(r.float(), at[ok])[:, 0].clamp(min=1e-4) * true[ok, 0] * sizes[0]).log()
            paces.append(F.smooth_l1_loss(off, torch.zeros_like(off), beta=0.2))
    zero = said.sum() * 0
    return sum(wrong, zero) / max(len(wrong), 1), sum(paces, zero) / max(len(paces), 1)


def on_the_way(rate, across, a, b, looks=16):
    """Turns from place a to place b by the spacing of the sheets alone: one turn for each spacing gone straight across them. rate (1, z, y, x) in turns a
    voxel, across (3, z, y, x), places x, y, z from -1 to 1."""
    t = (torch.arange(looks, device=a.device) + 0.5)[None, :, None] / looks
    x = (a[:, None] * (1 - t) + b[:, None] * t).reshape(-1, 3)
    go = ((b - a) * rate.shape[-1]).flip(1)  # a cell is two voxels, so half a block is as many voxels as it has cells
    pace = read(rate.float(), x) * read(across.float(), x)
    return (pace.view(len(a), looks, 3).mean(1) * go).sum(1)


def no_worse(turns, olds, points, better=None, far=60.0, many=6000, sure=0.8):
    """Keeps what an earlier network got right. Of pairs of places whose turns apart are known, traced or told surely by a teacher, those the earlier one
    rounds right are asked again, and only being further off than it was counts against the new one: getting closer is free."""
    losses = []
    for turn, old, (at, row) in zip(turns, olds, points):
        if len(at) < 100:
            continue
        if better is None:
            a, b = torch.randint(len(at), (2, 20 * many), device=at.device)
            true = (row[b] - row[a]).float()
        else:
            pairs, apart, trust = (t.to(at.device) for t in better)
            where = torch.full((int(max(pairs.max(), row.max())) + 1,), -1, device=at.device)
            where[row] = torch.arange(len(at), device=at.device)
            a, b = where[pairs].T
            ok = (a >= 0) & (b >= 0) & (trust > sure) & ((apart - apart.round()).abs() < 0.2)
            a, b, true = a[ok], b[ok], apart[ok].round().float()
        d = torch.linalg.vector_norm(at[b] - at[a], dim=1) * turn.shape[-1]
        some = torch.nonzero((d < far) & (d > 3) & (true.abs() <= 3))[:many, 0]
        if len(some) < 100:
            continue
        a, b, true = a[some], b[some], true[some]
        with torch.no_grad():
            was = read(old[None], at)[:, 0]
            was = (was[b] - was[a] - true).abs()
        said = read(turn[None], at)[:, 0]
        now = (said[b] - said[a] - true).abs()
        right = was < 0.5
        if right.sum() >= 50:
            losses.append((now - was).clamp(min=0)[right].mean())
    return sum(losses) / len(losses) if losses else None


def doubted(doubt, across, a, b, looks=16):
    """How far off the count from place a to place b is likely to be, in turns: the doubt met on the way straight across the sheets, and a little for any
    way at all. The chance that the count, rounded, is right is about 1 - exp(-.5 / this). doubt (1, z, y, x), the rest as in on_the_way."""
    t = (torch.arange(looks, device=a.device) + 0.5)[None, :, None] / looks
    x = (a[:, None] * (1 - t) + b[:, None] * t).reshape(-1, 3)
    go = ((b - a) * doubt.shape[-1]).flip(1)
    over = (read(across.float(), x).view(len(a), looks, 3) * go[:, None]).sum(2).abs() + 0.1 * go.norm(dim=1)[:, None]
    return 0.05 + (read(doubt.float(), x).view(len(a), looks) * over).mean(1)


def owned_up(turns, doubts, across, points, far=60.0, many=8000):
    """How badly the stated doubt fits how far off the count is, between traced places up to three laps apart. The count is held still, so this can't pull
    on it: only the doubt learns, and the numbers it's read from."""
    losses = []
    for turn, doubt, way, (at, lap) in zip(turns, doubts, across, points):
        if len(at) < 100:
            continue
        a, b = torch.randint(len(at), (2, 40 * many), device=at.device)
        apart, d = lap[b] - lap[a], torch.linalg.vector_norm(at[b] - at[a], dim=1) * turn.shape[-1]
        ok = (apart >= 0) & (apart <= 3) & (d < far) & (d > 3)
        some = torch.cat([torch.nonzero(ok & (apart == k))[: many // 4, 0] for k in range(4)])
        if len(some) < 100:
            continue
        a, b, apart = a[some], b[some], apart[some].float()
        with torch.no_grad():
            said = read(turn[None], at)[:, 0]
            off = (said[b] - said[a] - apart).abs().clamp(max=2)
        size = doubted(doubt, way, at[a], at[b])
        losses.append((off / size + size.log()).mean())
    return sum(losses) / len(losses) if losses else None


@torch.no_grad()
def doubt_right(net, lessons, device, many=6000):
    """Of pairs of neighbouring laps and of places on one lap: how well the stated doubt tells a count that rounds right from one that doesn't, .5 for not
    at all and 1 for always, and beside it how well plain distance does. And the chance it states, against how often it's right."""
    rows = {}
    for group, one in lessons:
        scans, ramps, points = view(one, device)
        for k, (at, lap) in enumerate(points):
            if len(at) < 100:
                continue
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                net(scans[k : k + 1], ramps[k : k + 1])
            a, b = torch.randint(len(at), (2, 20 * many), generator=torch.Generator().manual_seed(len(at))).to(device)
            apart, d = lap[b] - lap[a], torch.linalg.vector_norm(at[b] - at[a], dim=1) * scans.shape[-1] / 2
            some = torch.nonzero((apart >= 0) & (apart <= 1) & (d < 60) & (d > 3))[:many, 0]
            if not len(some):
                continue
            a, b, turn = a[some], b[some], read(net.turn[:1].float(), at)[:, 0]
            off = doubted(net.doubt[0], net.across[0], at[a], at[b])
            rows.setdefault(group, []).append(torch.stack([((turn[b] - turn[a]).round() == apart[some]).float(), off, d[some]], 1).cpu())
    out = {}
    for group, some in sorted(rows.items()):
        hit, off, d = torch.cat(some).unbind(1)

        def tells(v):
            rank = v.argsort().argsort().float()
            good, n = hit > 0, float(hit.sum())
            return float((rank[~good].mean() - rank[good].mean()) / len(v) + 0.5) if 0 < n < len(v) else None

        out[group] = dict(doubt=tells(off), distance=tells(d), said=float((1 - torch.exp(-0.5 / off)).mean()), right=float(hit.mean()))
    return {g: {k: v and round(v, 3) for k, v in m.items()} for g, m in out.items()}


def spaced(rates, across, points, better=None, far=60.0, many=8000):
    """How far the count by the spacing of the sheets alone is from the true one, for places one to three laps apart, whichever scroll they're on: by
    traced laps, or by a better teacher's pairs where it's sure. better: its pairs, turns apart and trust, with points as their rows, as in told()."""
    losses = []
    for rate, way, (at, lap) in zip(rates, across, points):
        if len(at) < 100:
            continue
        if better is None:
            a, b = torch.randint(len(at), (2, 40 * many), device=at.device)
            apart = (lap[b] - lap[a]).float()
        else:
            pairs, apart, trust = (t.to(at.device) for t in better)
            where = torch.full((max(int(pairs.max()), int(lap.max())) + 1,), -1, device=at.device)
            where[lap] = torch.arange(len(at), device=at.device)
            a, b = where[pairs].T
            ok = (a >= 0) & (b >= 0) & (trust > 0.8)
            a, b, apart = a[ok], b[ok], apart[ok].float()
        d = torch.linalg.vector_norm(at[b] - at[a], dim=1) * rate.shape[-1]
        ok = torch.nonzero((apart.abs() > 0.7) & (apart.abs() < 3.3) & (d < far))[:, 0]
        ok = ok[torch.randperm(len(ok), device=ok.device)[:many]]
        if len(ok) < 50:
            continue
        said = on_the_way(rate, way, at[a[ok]], at[b[ok]])
        losses.append(F.smooth_l1_loss(said, apart[ok], beta=0.25, reduction="none").clamp(max=3).mean())
    return sum(losses) / len(losses) if losses else None


@torch.no_grad()
def between(places, at, lap, side, most=45.0, close=1.5):
    """Where places lie between the traced laps, in laps: 5.5 is halfway from lap 5 to lap 6. nan where the two nearest laps aren't neighbours
    on opposite sides. Places and traced points x, y, z from -1 to 1 in a view `side` voxels wide."""
    laps, x, q = torch.unique(lap), places * side / 2, at * side / 2
    if len(laps) < 2:
        return torch.full((len(places),), torch.nan, device=at.device)
    far, there = [], []
    for k in laps:
        mine = q[lap == k]
        d, j = torch.cdist(x, mine).min(1)
        far.append(d)
        there.append(mine[j] - x)
    (d1, d2), order = torch.stack(far).topk(2, dim=0, largest=False)
    one, two = torch.stack(there)[order, torch.arange(len(x), device=x.device)]
    k1, k2 = laps[order].float()
    good = (d2 < most) & ((k1 - k2).abs() == 1) & ((one * two).sum(1) < -0.5 * d1 * d2)
    said = torch.where(good, (k1 * d2 + k2 * d1) / (d1 + d2), torch.nan)
    return torch.where(~good & (d1 < close), k1, said)


def in_between(turns, scans, every, traced, many=4000):
    """How far the count between any two places of a block is from the true one, pressed papyrus and air alike, by how far each lies between its
    two laps. Places by the untraced side of a sheet are left out: those are known to be on the sheet itself, and counted() asks for them."""
    losses = []
    for turn, scan, (at, _), (own, lap) in zip(turns, scans, every, traced):
        if len(own) < 100:
            continue
        side = scan.shape[-1]
        x = torch.rand(many, 3, device=own.device) * 1.94 - 0.97
        x = x[read(scan.float(), x)[:, 0] > -1.9]  # not where there's no scan
        place, sides = between(x, own, lap, side), at[len(own) :]
        if len(sides):
            place = torch.where(torch.cdist(x, sides).min(1).values * side / 2 < 5, torch.nan, place)
        x, place = x[ok := place.isfinite()], place[ok]
        if len(x) < 100:
            continue
        a, b = torch.randint(len(x), (2, 24000), device=x.device)
        near = torch.linalg.vector_norm(x[a] - x[b], dim=1) * side / 2 < 40
        true, said = place[b] - place[a], read(turn[None], x)[:, 0]
        wrong = F.smooth_l1_loss(said[b] - said[a], true, beta=0.25, reduction="none").clamp(max=3)
        losses.append(0.5 * wrong.mean() + 0.5 * (wrong * near).sum() / near.sum().clamp(min=1))
    return sum(losses) / len(losses) if losses else None


def as_told(turns, theirs, scans, sure=None):
    """How far the count is from turnfield's over all the papyrus, traced or not, each block up to a constant.
    sure: how much to believe it at each point, nought or more; only how points compare within a block matters."""
    on = F.avg_pool3d(scans, 2)[:, 0] > -0.5
    sure = torch.ones_like(theirs) if sure is None else sure
    gap = [((a - b)[o], w[o]) for a, b, w, o in zip(turns, theirs, sure, on) if o.sum() > 1000]
    off = lambda g: F.smooth_l1_loss(g - g.detach().median(), torch.zeros_like(g), beta=0.25, reduction="none")
    return sum((off(g) * w).sum() / w.sum().clamp(min=1e-3) for g, w in gap) / max(len(gap), 1)


def in_lap(laps, theirs, known=None):
    """How far our map of where in its lap each point lies is from turnfield's, papyrus and air alike, as the air between two sheets is where
    the count goes up. Both are arrows of length 0 (can't tell) to 1, so being unsure where turnfield is unsure costs nothing.
    known: 1 where traced sheets say it better, which are left out."""
    wrong = ((laps - theirs) ** 2).sum(1)
    return wrong.mean() if known is None else (wrong * (1 - known)).sum() / (1 - known).sum().clamp(min=1)


@torch.no_grad()
def triples(scan, at, lap, seed, most=1500):
    """For the test: a point, one on its own lap, and one on another. `easy`: the other is just as far away. `hard`: and just as far off level."""
    where = torch.randperm(len(at), generator=torch.Generator().manual_seed(0))[:600].to(at.device)
    counts, same, *cells, _ = kinds(scan[0], at[where], lap[where])
    rng, out = np.random.default_rng(seed), {}
    a, b = (t.cpu().numpy() for t in torch.nonzero(counts, as_tuple=True))
    own = same[counts].cpu().numpy()
    for name, cell in zip(("easy", "hard"), cells):
        key = a * 1000 + cell[counts].cpu().numpy()  # the point and the cell: what the two others must have in common
        order = rng.permutation(len(key))
        mine, others = order[own[order]], order[~own[order]]
        k, i, j = np.intersect1d(key[mine], key[others], return_indices=True)
        keep = rng.permutation(len(k))[:most]
        i, j = mine[i[keep]], others[j[keep]]
        out[name] = tuple(where[torch.from_numpy(x).to(where.device)] for x in (a[i], b[i], b[j]))
    return out


def distance(v, i, j):
    return (v[i] - v[j]).norm(dim=1)


def angle(v, i, j):
    """For numbers that weren't taught to be compared by distance: the angle between them, their mean taken off."""
    v = v - v.mean(0)
    return 1 - F.cosine_similarity(v[i], v[j], dim=1)


def by_count(turn, i, j):
    return (turn[i] - turn[j]).abs()[:, 0]


@torch.no_grad()
def turns_right(describe, lessons, device, most=3, far=60.0, many=6000, net=None):
    """How often the count between two traced points, rounded, is the number of laps between them: for 0 to 3 laps, and for neighbours whether clear air
    parts them or not. ratio: laps counted for every true one. The same pairs at every look.
    net: also the ratio where the way between leans on the map of where in its lap a place lies, and where on the pace; and how sure that map is on papyrus. describe as in Test, giving the turn at each point."""
    out = {}
    for group, one in lessons:
        scans, ramps, points = view(one, device)
        for k, (scan, (at, lap)) in enumerate(zip(scans, points)):
            said = describe(scans[k : k + 1], ramps[k : k + 1], points[k : k + 1])[0]
            if len(at) < 100:
                continue
            g = torch.Generator().manual_seed(len(at))
            a, b = torch.randint(len(at), (2, 40 * many), generator=g).to(device)
            apart, d = lap[b] - lap[a], torch.linalg.vector_norm(at[b] - at[a], dim=1) * scan.shape[-1] / 2
            ok = (apart >= 0) & (apart <= most) & (d < far) & (d > 3)
            a, b, apart = a[ok], b[ok], apart[ok]
            keep = torch.cat([torch.nonzero(apart == k)[: many // 4, 0] for k in range(most + 1)])
            a, b, apart = a[keep], b[keep], apart[keep]
            if not len(a):
                continue
            gap = (said[b] - said[a])[:, 0].float()
            hit, air = gap.round() == apart, clear(scan, at[a], at[b])
            marks = {f"{k} apart": apart == k for k in range(most + 1)} | {"1 apart, clear air": (apart == 1) & air, "1 apart, pressed": (apart == 1) & ~air}
            mine = out.setdefault(group, {})
            for name, on in marks.items():
                r, n = mine.get(name, (0, 0))
                mine[name] = r + int(hit[on].sum()), n + int(on.sum())
            t, s = mine.get("ratio", (0.0, 0.0))
            mine["ratio"] = t + float(gap[apart > 0].sum()), s + float(apart[apart > 0].sum())
            if net is not None:
                sure = net.lap.float().norm(dim=1)
                on = F.avg_pool3d(scan[None].float(), 2)[0, 0] > halfway(scan)
                t, s = mine.get("sureness", (0.0, 0.0))
                mine["sureness"] = t + float(sure[0][on].mean()), s + 1
                alone, one = on_the_way(net.rate[0], net.across[0], at[a], at[b]), apart == 1
                for name, r, n in (("ratio by spacing alone", float(alone[apart > 0].sum()), float(apart[apart > 0].sum())), ("1 apart by spacing alone", int((alone[one].round() == 1).sum()), int(one.sum()))):
                    t, s = mine.get(name, (0.0, 0.0))
                    mine[name] = t + r, s + n
                way = torch.linspace(0, 1, 12, device=at.device)[None, :, None]
                lean = read(sure, (at[a][:, None] * (1 - way) + at[b][:, None] * way).reshape(-1, 3))[:, 0].view(len(a), -1).mean(1)
                for name, on in (("ratio by map", (lean > 0.4) & (apart > 0)), ("ratio by pace", (lean < 0.2) & (apart > 0))):
                    t, s = mine.get(name, (0.0, 0.0))
                    mine[name] = t + float(gap[on].sum()), s + float(apart[on].sum())
                    t, s = mine.get(name.replace("ratio", "share"), (0, 0))
                    mine[name.replace("ratio", "share")] = t + int(on.sum()), s + int((apart > 0).sum())
    return {g: {k: round(r / n, 4) for k, (r, n) in m.items() if n} for g, m in sorted(out.items())}


@torch.no_grad()
def by_spacing(net, lessons, device, edges=(0, 10, 12, 15, 20, 30, 60), size=1.0, many=3000):
    """Turns counted for two true laps, by how far apart the laps lie: 2 everywhere if distance is no guide. Pairs looking nearly straight across the sheets."""
    out = {}
    for group, one in lessons:
        scans, ramps, points = view_at(one, device, size)
        for scan, ramp, (at, lap) in zip(scans, ramps, points):
            if len(at) < 100:
                continue
            a, b = torch.randint(len(at), (2, 400000), generator=torch.Generator().manual_seed(len(at))).to(device)
            go = (at[b] - at[a]) * scan.shape[-1] / 2
            d = torch.linalg.vector_norm(go, dim=1)
            r = ramp[0]
            way = F.normalize(torch.stack([r[0, 0, 1] - r[0, 0, 0], r[0, 1, 0] - r[0, 0, 0], r[1, 0, 0] - r[0, 0, 0]]).float(), dim=0)
            ok = (lap[b] - lap[a] == 2) & (d < 2 * edges[-1]) & (go @ way > 0.8 * d)
            a, b, d = a[ok], b[ok], d[ok]
            if len(a) < 20:
                continue
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                net(scan[None], ramp[None])
            said = (read(net.turn[:1].float(), at[b]) - read(net.turn[:1].float(), at[a]))[:, 0]
            for low, high in zip(edges, edges[1:]):
                on = torch.nonzero((d / 2 >= low) & (d / 2 < high))[:many, 0]
                if len(on) >= 20:
                    s, n = out.setdefault(group, {}).get(f"{low}-{high}", (0.0, 0))
                    out[group][f"{low}-{high}"] = s + float(said[on].mean()), n + 1
    return {g: {k: dict(turns=round(s / n, 3), blocks=n) for k, (s, n) in m.items()} for g, m in sorted(out.items())}


def alike(rate, first, link, by):
    """How far the spacing read from a second view of the same papyrus, drawn at another size, is from the first view's times how much the size changed, both
    in logarithms. rate (1, 1, z, y, x) of each, in turns a voxel; link and by as in views.twice(). It teaches nothing about how wide the spacing is, only
    that it has to grow with what's shown."""
    grid = F.affine_grid(link[None], rate.shape, align_corners=False)
    want = F.grid_sample(first.float().log(), grid, align_corners=False, padding_mode="border") + by
    inside = (grid.abs() < 0.9).all(-1)[:, None] & (F.affine_grid(torch.eye(3, 4, device=rate.device)[None], rate.shape, align_corners=False).abs() < 0.9).all(-1)[:, None]
    return F.smooth_l1_loss(rate.float().log()[inside], want[inside], beta=0.1) if inside.sum() > 500 else None


@torch.no_grad()
def spacing_followed(net, lessons, device, facts=None, sizes=(1.0, 1.4, 2.0), places=8, many=6000):
    """Whether the spacing the count goes by, one over net.rate, follows the true one. Each place is shown at its own size and enlarged, so the truth is known to grow as much.
    slope: of the reported spacing against the true, both in logarithms, in the middle block: 1 is right, 0 says the same wherever it looks.
    at each size: the middle spacing, true and reported, in voxels a turn. facts: that part of the training, for the slope of its own answer too."""
    seen, taken = {}, {}
    for group, one in lessons:
        taken[group] = taken.get(group, 0) + 1
        if taken[group] > places:
            continue
        for size in sizes:
            for n, (scan, ramp, (at, lap)) in enumerate(zip(*view_at(one, device, size))):
                if len(at) < 100:
                    continue
                with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                    field = net(scan[None], ramp[None])
                g = torch.Generator().manual_seed(len(at))
                a, b = torch.randint(len(at), (2, 20 * many), generator=g).to(device)
                apart = lap[b] - lap[a]
                ok = torch.nonzero((apart >= 1) & (apart <= 3) & (torch.linalg.vector_norm(at[b] - at[a], dim=1) * scan.shape[-1] / 2 < 40 * size))[:many, 0]
                if len(ok) < 50:
                    continue
                a, b, apart = at[a[ok]], at[b[ok]], apart[ok]
                rate, across = net.rate[0], net.across[0]
                gone = on_the_way(torch.ones_like(rate), across, a, b)
                fine = gone > 2
                if fine.sum() < 50:
                    continue
                true, told = (gone / apart)[fine].median(), 1 / read(rate, a[fine])[:, 0].median()
                other = read(facts.measured(field)[0, :1], a[fine])[:, 0].median() if facts is not None else told
                seen.setdefault(group, []).append((size, float(true), float(told), float(other), 2 * taken[group] + n))
    out = {}
    for group, rows in sorted(seen.items()):
        size, true, told, other, block = (torch.tensor(c) for c in zip(*rows))
        def slope(v):  # block by block, from its smallest to its largest showing, and then the middle one, so a block or two of nonsense can't decide it
            grows = [float((v[on][-1] / v[on][0].clamp(min=0.1)).clamp(min=0.01).log() / (size[on][-1] / size[on][0]).log()) for k in block.unique() if len(size[on := block == k].unique()) > 1]
            return round(float(np.median(grows)), 3) if grows else None
        out[group] = dict(slope=slope(told), blocks=len(block.unique())) | (dict(facts=slope(other)) if facts is not None else {}) | {f"at {s}": [round(float(v[size == s].median()), 1) for v in (true, told)] for s in sizes if (size == s).any()}
    return out


class Test:
    """How often a point on one's own lap looks nearer than a point on another lap. Half is guessing. The triples are drawn once and kept."""

    def __init__(self, lessons, device):
        self.lessons, self.device, self.drawn = lessons, device, {}

    @torch.no_grad()
    def __call__(self, describe, parts=None, apart=distance):
        """describe: scans, ramps, points -> a list of vectors for each block's points. parts: slices of them to mark by themselves."""
        parts = parts or {"all": slice(None)}
        tally = {p: {} for p in parts}
        for n, (group, one) in enumerate(self.lessons):
            scans, ramps, points = view(one, self.device)
            if n not in self.drawn:
                self.drawn[n] = [triples(s, *p, n) for s, p in zip(scans, points)]
            for v, drawn in zip(describe(scans, ramps, points), self.drawn[n]):
                for part, columns in parts.items():
                    for kind, (a, own, other) in drawn.items():
                        x, y = (apart(v[:, columns].float(), a, b) for b in (own, other))
                        kept = tally[part].setdefault(group, dict(easy=[0.0, 0], hard=[0.0, 0]))[kind]
                        kept[0] += float((x < y).sum() + 0.5 * (x == y).sum())
                        kept[1] += len(x)
        return {p: {g: {k: round(r / n, 4) for k, (r, n) in t.items() if n} | dict(asked=t["hard"][1]) for g, t in sorted(m.items())} for p, m in tally.items()}
