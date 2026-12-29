"""Air gaps as something the 128 numbers must hold. For two places in papyrus: whether they're on one sheet with nothing between, on one sheet though air
lies between (a crack inside it, or a bend), or on neighbouring sheets with a gap between; and, on papyrus-air faces, whether both are on the same face. The labels come from traced laps and the scan alone.

Between lap k's tracing and lap k+1's there is one gap. Where one stretch of air on the way is clearly the widest, that is the gap: what comes before it
is lap k, what comes after is lap k+1, and any other air there is a crack. A face is one side of one sheet where it meets a gap: the outer side of lap k
is face 2k + 1, the inner side of lap k + 1 is face 2k + 2."""

import torch
import torch.nn as nn
import torch.nn.functional as F

import here  # noqa: F401, finds the network and the pipeline
from embed import read
from joined import halfway, softer
from points import MIDDLE, on_from_middle

STEP = 0.5  # voxels between looks along a line
NOTHING, CRACK, GAP = 0, 1, 2  # one sheet and no air between, one sheet though air lies between, the next sheet
CLEAR, TWICE = 4.0, 2.0  # a gap to learn from is at least this wide, and this many times as wide as the next widest air on the way


def runs(air):
    """For each line of looks (n, t): how long the run of air is that each look belongs to, in looks, nought in papyrus."""
    n, t = air.shape
    edge = torch.ones(n, t, dtype=torch.bool, device=air.device)
    edge[:, 1:] = air[:, 1:] != air[:, :-1]
    name = edge.flatten().cumsum(0) - 1
    return (torch.bincount(name)[name].view(n, t)) * air


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def labelled(scan, at, lap, many=3000, most=70.0):
    """Places between neighbouring traced laps whose lap is plain, and those on a face. scan (1, z, y, x), places x, y, z from -1 to 1.
    Gives places (n, 3) in voxels from the middle, laps (n,), and faces (n,), -1 off any face."""
    side, none = scan.shape[-1], (at[:0], lap[:0], lap[:0])
    if len(at) < 100:
        return none
    pick = torch.randperm(len(at), device=at.device)[:many]
    x, mine, every = at[pick] * side / 2, lap[pick], at * side / 2
    d, j = torch.where(lap[None] == mine[:, None] + 1, torch.cdist(x, every), torch.inf).min(1)
    ok = d < most
    x, mine, y, d = x[ok], mine[ok], every[j[ok]], d[ok]
    if len(x) < 20:
        return none
    grey, half = softer(scan.float(), 0.7), halfway(scan)
    t = torch.arange(0, most, STEP, device=at.device)
    line = x[:, None] + (y - x)[:, None] / d[:, None, None] * t[None, :, None]
    on = t[None] <= d[:, None]
    air = (read(grey, (line * 2 / side).reshape(-1, 3))[:, 0].view(len(x), -1) < half) & on
    size = runs(air) * STEP
    widest, middle = size.max(1)
    rest = torch.where(size == widest[:, None], 0.0, size).max(1).values
    same = (size == widest[:, None]) & air  # two runs as wide as each other: the first and last looks lie further apart than one run does
    first = same.float().argmax(1)
    last = same.shape[1] - 1 - same.flip(1).float().argmax(1)
    good = (widest >= CLEAR) & (widest >= TWICE * rest) & ((last - first + 1) * STEP == widest) & (first > 0) & (t[last] < d)
    looks = torch.arange(len(t), device=at.device)[None]
    before, after = looks < first[:, None], looks > last[:, None]
    solid = ~air & on & good[:, None]
    some = solid & (torch.rand_like(size) < 0.12)  # one place in every four voxels or so
    row, k = torch.nonzero(some, as_tuple=True)
    places, laps, faces = [line[row, k]], [mine[row] + after[row, k]], [torch.full_like(row, -1)]
    rows = torch.nonzero(good)[:, 0]
    for k, further, name in ((first[rows] - 2, 0, 1), (last[rows] + 2, 1, 2)):  # a voxel into the papyrus from the gap
        fits = (k >= 0) & (k < len(t)) & (t[k.clamp(0, len(t) - 1)] <= d[rows])
        fits &= solid[rows, k.clamp(0, len(t) - 1)]
        r, k = rows[fits], k[fits]
        places.append(line[r, k])
        laps.append(mine[r] + further)
        faces.append(2 * mine[r] + name)
    return torch.cat(places), torch.cat(laps), torch.cat(faces)


@torch.no_grad()
@torch.autocast("cuda", enabled=False)
def between(scan, a, b, looks=56):
    """The widest air on the straight line from each place to the other, in voxels, less their own last voxel. Places in voxels from the middle."""
    grey, half, far = softer(scan.float(), 0.7), halfway(scan), torch.linalg.vector_norm(b - a, dim=1)
    t = torch.linspace(0, 1, looks, device=a.device)[None, :, None]
    air = read(grey, ((a[:, None] * (1 - t) + b[:, None] * t) * 2 / scan.shape[-1]).reshape(-1, 3))[:, 0].view(len(a), looks) < half
    return runs(air).max(1).values * far / (looks - 1)


@torch.no_grad()
def asked(scan, ramp, at, lap, far=40.0, many=4000):
    """Pairs of places to ask about, a (n, 3) and b, from -1 to 1. kind: NOTHING, CRACK or GAP, -1 where it isn't asked. same: whether both are on
    one face, -1 where it isn't asked. Every distance, and every distance outward, is drawn alike as far as there are pairs enough, so that a ruler doesn't have most of the answers."""
    side = scan.shape[-1]
    x, k, face = labelled(scan, at, lap)
    out = (x[:0], x[:0], k[:0], k[:0])
    if len(x) < 100:
        return out
    pick = torch.randperm(len(x), device=x.device)[:5000]
    x, k, face = x[pick], k[pick], face[pick]
    d = torch.cdist(x, x)
    d.fill_diagonal_(torch.inf)
    apart = (k[None] - k[:, None]).abs()
    way = outward(ramp)
    both = (face[None] >= 0) & (face[:, None] >= 0)
    near = torch.triu((d < far) & (d > 3))

    def drawn(on, n):
        """n of these pairs, spread evenly over the distances."""
        i, j = torch.nonzero(on, as_tuple=True)
        if not len(i):
            return i, j
        if len(i) > 2**20:
            v = torch.randint(len(i), (2**20,), device=i.device)
            i, j = i[v], j[v]
        out = ((x[j] - x[i]) @ way).abs()
        w = 1 / torch.bincount(c := (d[i, j] / 8).long() * 16 + (out / 3).long().clamp(max=15))[c].float()
        v = torch.multinomial(w, min(n, len(i)))
        return i[v], j[v]

    shuffled = torch.rand(len(x), len(x), device=x.device) < 0.5  # so that no pair always starts from the inner place
    a, b = (torch.cat(v) for v in zip(drawn(near & (apart == 0) & ~both, 3 * many), drawn(near & (apart == 1) & ~both, many)))
    swap = shuffled[a, b]
    a, b = torch.where(swap, b, a), torch.where(swap, a, b)
    air, one = between(scan, x[a], x[b]), apart[a, b] == 1
    kind = torch.full_like(a, -1)
    kind[~one & (air < 1)], kind[~one & (air >= 1.5)], kind[one & (air >= 3)] = NOTHING, CRACK, GAP
    keep = torch.cat([v[torch.randperm(len(v), device=v.device)[: many // 2]] for q in (NOTHING, CRACK, GAP) for v in [torch.nonzero(kind == q)[:, 0]]])
    a, b, kind = a[keep], b[keep], kind[keep]
    alike = face[None] == face[:, None]
    e, f = (torch.cat(v) for v in zip(drawn(near & both & alike, many // 2), drawn(near & both & ~alike, many // 2)))
    swap = shuffled[e, f]
    e, f = torch.where(swap, f, e), torch.where(swap, e, f)
    none = torch.full_like(kind, -1)
    return x[torch.cat([a, e])] * 2 / side, x[torch.cat([b, f])] * 2 / side, torch.cat([kind, torch.full_like(e, -1)]), torch.cat([none, alike[e, f].long()])


def in_own_lap(laps, scans, points):
    """How far the map of where in its lap each place lies is from what traced sheets and the air between them say, and where they say it, on the map's grid.
    A sheet, however thick, spans the same stretch of a lap: its inner face at nought, its outer face at .3 of a turn, all else in it somewhere between."""
    losses, told = [], torch.zeros_like(laps[:, 0])
    for b, (arrow, scan, (at, lap)) in enumerate(zip(laps, scans, points)):
        x, _, face = labelled(scan, at, lap)
        if len(x) < 100:
            continue
        here = x * 2 / scan.shape[-1]
        got = read(arrow, here).float()
        with torch.no_grad():
            on = on_from_middle(*got.T).clamp(-MIDDLE, MIDDLE)
            on = torch.where(face < 0, on, torch.where(face % 2 == 0, -MIDDLE, MIDDLE)) + MIDDLE
            true = torch.stack([(2 * torch.pi * on).cos(), (2 * torch.pi * on).sin()], 1)
            z, y, x = (((here.flip(1) + 1) / 2 * told.shape[-1]).long().clamp(0, told.shape[-1] - 1)).T
            told[b, z, y, x] = 1
        wrong = ((got - true) ** 2).sum(1)
        losses.append(sum(wrong[m].mean() for m in (face < 0, (face >= 0) & (face % 2 == 0), (face >= 0) & (face % 2 == 1)) if m.any()) / 3)
    return (sum(losses) / len(losses) if losses else None), F.max_pool3d(told[:, None], 3, 1, 1)[:, 0]


@torch.no_grad()
def facing_right(describe, places, far=40.0, most=2000):
    """How often two faces that look straight at each other get the right number of turns between them, rounded: the two faces of one sheet (0), and the two
    sides of a gap (1). `count`: the count's own difference. `lap`: with where in its lap each lies taken off first, as a solver that knows laps does."""
    hits = {}
    for scans, ramps, points in places:
        for scan, ramp, (at, lap) in zip(scans, ramps, points):
            torch.manual_seed(0)  # the same pairs at every look
            x, _, face = labelled(scan, at, lap)
            x, face = x[face >= 0], face[face >= 0]
            if len(x) < 50:
                continue
            turn, phase = describe(scan, ramp)
            here = x * 2 / scan.shape[-1]
            count, (c, s) = read(turn, here)[:, 0], read(phase, here).T
            sheet = count - on_from_middle(c, s)
            go = x[None] - x[:, None]
            d, out = go.norm(dim=-1), go @ outward(ramp)
            near = (d > 3) & (d < far) & (out > 0.8 * d) & (face[None] == face[:, None] + 1)
            for name, odd, true in (("one sheet", 0, 0), ("across a gap", 1, 1)):
                i, j = torch.nonzero(near & (face[:, None] % 2 == odd), as_tuple=True)
                pick = torch.randperm(len(i), device=i.device)[:most]
                i, j = i[pick], j[pick]
                old = hits.get(name, (0, 0, 0))
                hits[name] = old[0] + int(((count[j] - count[i]).round() == true).sum()), old[1] + int(((sheet[j] - sheet[i]).round() == true).sum()), old[2] + len(i)
    return {k: dict(count=round(a / n, 4), lap=round(b / n, 4), asked=n) for k, (a, b, n) in hits.items() if n}


class Between(nn.Module):
    """From two places' numbers and the step between them: what lies between (three answers), and whether they share a face. The step is given as voxels
    outward and sideways, so it's the same whichever way a roll is turned. Swapping the two places gives the same answer."""

    def __init__(self, long=128, wide=96):
        super().__init__()
        self.each = nn.Linear(long, wide)
        self.net = nn.Sequential(nn.Linear(3 * wide + 3, wide), nn.SiLU(), nn.Linear(wide, wide), nn.SiLU(), nn.Linear(wide, 4))

    def one(self, u, v, step):
        return self.net(torch.cat([u + v, v - u, u * v, step], 1))

    def forward(self, a, b, step):
        """a, b (n, 128), step (n, 2) outward and sideways, in voxels from a to b. Gives (n, 4)."""
        u, v = F.silu(self.each(a)), F.silu(self.each(b))
        out, off = step[:, :1] / 20, step[:, 1:] / 20
        far = (out**2 + off**2).sqrt()
        return self.one(u, v, torch.cat([out, off, far], 1)) + self.one(v, u, torch.cat([-out, off, far], 1))


def outward(ramp):
    r = ramp[0].float()
    return F.normalize(torch.stack([r[0, 0, 1] - r[0, 0, 0], r[0, 1, 0] - r[0, 0, 0], r[1, 0, 0] - r[0, 0, 0]]), dim=0)


def step(a, b, ramp):
    """From a to b, voxels outward and sideways. Places x, y, z from -1 to 1, ramp (1, z, y, x)."""
    go = (b - a) * ramp.shape[-1] / 2
    out = go @ outward(ramp)
    return torch.stack([out, ((go**2).sum(1) - out**2).clamp(min=0).sqrt()], 1)


@torch.no_grad()
def answered(scan, ramp, at, row, better, sure=0.8, far=40.0, many=4000):
    """The same questions from a teacher's own answers, where nobody has traced. better: its pairs, turns apart, trust, and tie, 2 the next sheet across
    air, 3 one sheet with air between, else 0 or 1; and for each place the face it's on at its inner and outer side, or -1. A crack from it counts only
    where the places are close and well apart outward: otherwise it's mostly a bend."""
    (pairs, apart, trust, tie, face), n = (t.to(at.device) for t in better), scan.shape[-1]
    where = torch.full((len(face),), -1, device=at.device)
    where[row] = torch.arange(len(at), device=at.device)
    x, found = at * n / 2, []
    ok = (trust > sure) & (where[pairs] >= 0).all(1)
    ok |= (tie > 1) & (where[pairs] >= 0).all(1)
    a, b = where[pairs[ok]].T
    apart, tie, d = apart[ok].abs(), tie[ok], torch.linalg.vector_norm(x[a] - x[b], dim=1)
    if (near := d < far).any():
        a, b, apart, tie, d = a[near], b[near], apart[near], tie[near], d[near]
        air, kind, off = between(scan, x[a], x[b]), torch.full_like(a, -1), ((x[b] - x[a]) @ outward(ramp)).abs()
        kind[(tie < 2) & (apart < 0.3) & (air < 1)], kind[(tie == 3) & (d < 20) & (off >= 5) & (air >= 1)], kind[(tie == 2) & (air >= 2)] = NOTHING, CRACK, GAP
        for q in (NOTHING, CRACK, GAP):
            v = torch.nonzero(kind == q)[:, 0]
            v = v[torch.randperm(len(v), device=v.device)[: many // 2]]
            found.append((a[v], b[v], kind[v], torch.full_like(v, -1)))
    mine = torch.nonzero((face[row] >= 0).sum(1) == 1)[:, 0]  # beside air on one side alone, so which face is meant is plain
    if len(mine) > 100:
        mine = mine[torch.randperm(len(mine), device=mine.device)[:3000]]
        f, out = face[row[mine]].max(1).values, face[row[mine], 1] >= 0
        close = torch.triu((d := torch.cdist(x[mine], x[mine])) < far) & (d > 3)
        alike, facing = (f[None] == f[:, None]) & (out[None] == out[:, None]), out[None] != out[:, None]
        for on, q in ((close & alike, 1), (close & facing, 0)):
            i, j = torch.nonzero(on, as_tuple=True)
            v = torch.randperm(len(i), device=i.device)[: many // 2]
            found.append((mine[i[v]], mine[j[v]], torch.full_like(v, -1), torch.full_like(v, q)))
    if not found:
        return at[:0], at[:0], row[:0], row[:0]
    a, b, kind, same = (torch.cat(v) for v in zip(*found))
    return at[a], at[b], kind, same


def loss(head, fields, scans, ramps, points, better=None):
    """Both questions, every answer weighing alike."""
    losses = []
    for field, scan, ramp, (at, lap) in zip(fields, scans, ramps, points):
        a, b, kind, same = asked(scan, ramp, at, lap) if better is None else answered(scan, ramp, at, lap, better)
        if not len(a):
            continue
        said = head(read(field, a), read(field, b), step(a, b, ramp)).float()
        for got, true, answers in ((said[:, :3], kind, 3), (torch.stack([torch.zeros_like(said[:, 3]), said[:, 3]], 1), same, 2)):
            wrong = [F.cross_entropy(got[true == q], true[true == q]) for q in range(answers) if (true == q).sum() >= 20]
            if len(wrong) > 1:
                losses.append(sum(wrong) / len(wrong))
    return sum(losses) / len(losses) if losses else None


@torch.no_grad()
def right(describe, head, places):
    """The share right of each answer, on places kept from the training: describe(scan, ramp) gives a block's numbers (128, z, y, x). `ruler`: what
    the best single distance outward to split at gets, between one sheet with air in it and the next sheet; `air` is the network's on those pairs."""
    hits, outs = {}, []
    for scans, ramps, points in places:
        for scan, ramp, (at, lap) in zip(scans, ramps, points):
            torch.manual_seed(0)  # the same pairs at every look
            a, b, kind, same = asked(scan, ramp, at, lap)
            if not len(a):
                continue
            field = describe(scan, ramp)
            go = step(a, b, ramp)
            said = head(read(field, a), read(field, b), go).float()
            for name, got, true, q in [(n, said[:, :3].argmax(1), kind, q) for n, q in (("nothing", 0), ("crack", 1), ("gap", 2))] + [("crack within 16 voxels", said[:, :3].argmax(1), torch.where(go.norm(dim=1) < 16, kind, -1), 1)] + [("same face", (said[:, 3] > 0).long(), same, 1), ("other face", (said[:, 3] > 0).long(), same, 0)]:
                on = true == q
                if name in ("crack", "gap"):
                    outs.append(torch.stack([go[on, 0].abs(), torch.full_like(go[on, 0], q - 1), (said[on, 2] > said[on, 1]).float()], 1))
                old = hits.get(name, (0, 0))
                hits[name] = old[0] + int((got[on] == q).sum()), old[1] + int(on.sum())
    told = {k: dict(right=round(r / n, 4), asked=n) for k, (r, n) in hits.items() if n}
    if outs and all((torch.cat(outs)[:, 1] == q).any() for q in (0, 1)):
        out, true, got = torch.cat(outs).T
        half = lambda say: float(((say[true == 1]).float().mean() + (1 - say[true == 0].float()).mean()) / 2)
        told |= dict(air=round(half(got), 4), ruler=round(max(half(out > cut) for cut in range(2, 30)), 4))
    return told
