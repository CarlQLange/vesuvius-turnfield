"""Which patches each lap's page runs along, by a small network that was taught it. Between the count and the drawing; pages.py --plies-by calls it.

A sheet's plies come apart in crushed papyrus and share a lap. The page is the innermost, but a count that's wrong in places muddles which that is.
The network looks at every patch of a lap within 55 voxels at once, their embeddings and how they lie, with some of the laps beside them, and says how likely the
page runs along each. Runs on the card if there is one."""
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

REACH, CELL, ASKED, OTHERS, DEEP = 55.0, 72.0, 224, 64, 45.0
EDGE = 75.0  # how far past its own patches a tile looks
WIDE = 12.0  # a column through a lap in which one ply at least is kept
NONE = -9999


class Drawn(nn.Module):
    """For each patch of a place, whether the lap's page runs along it, all of them seen together. 250,000 weights. The same as training/drawing.py's."""

    def __init__(self, long=128, wide=96, deep=3):
        super().__init__()
        self.kind = nn.Embedding(3, wide)
        self.said = nn.Sequential(nn.LayerNorm(long, elementwise_affine=False), nn.Linear(long, wide))
        self.where = nn.Sequential(nn.Linear(21, wide), nn.SiLU(), nn.Linear(wide, wide))
        layer = nn.TransformerEncoderLayer(wide, 4, 2 * wide, 0.0, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, deep, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(wide), nn.Linear(wide, 1))

    def forward(self, numbers, where, kind):
        q = where / where.new_tensor([60.0, 60.0, 10.0])
        w = torch.cat([q] + [f(q * k) for k in (1.5, 4, 10) for f in (torch.sin, torch.cos)], -1)
        return self.out(self.body(self.kind(kind + 1) + self.said(numbers) + self.where(w), src_key_padding_mask=kind < 0))[..., 0]


def loaded(path, device):
    head = Drawn().to(device)
    head.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu", weights_only=True)["head"].items()})
    return head.eval()


def bent(u, v, d, w0, rounds=4):
    """How far each point of each place, (p, n), lies off a gently bent surface through them, those far off it let go."""
    a = torch.stack([torch.ones_like(u), u, v, u * u, u * v, v * v], -1)
    held = torch.diag(a.new_tensor([0, 0, 0, 1, 1, 1.0]))[None] * w0.sum(1)[:, None, None] * 0.02 + 1e-3 * torch.eye(6, device=u.device)[None]
    w = w0
    for _ in range(rounds):
        aw = a * w[..., None]
        c = torch.linalg.solve(aw.transpose(1, 2) @ a + held, (aw * d[..., None]).sum(1))
        w = w0 / (1 + ((d - (a * c[:, None]).sum(-1)) / 3) ** 2)
    return d - (a * c[:, None]).sum(-1)


def ranked(group, groups):
    """Each member's rank in its group, and the size of every group."""
    order = torch.argsort(group, stable=True)
    size = torch.bincount(group, minlength=groups)
    rank = torch.empty_like(group)
    rank[order] = torch.arange(len(group), device=group.device) - torch.repeat_interleave(size.cumsum(0) - size, size)
    return rank, size


def arranged(x, out, lap, at):
    """The places round some patches: which patches, (p, 288), the lap's own first; where each lies; its kind; where before the bend was taken off; which slots are filled; how far apart they are along the sheet."""
    dev = x.device
    near = torch.cdist(x[at], x) < 72.0
    own = near & (lap[None] == lap[at, None])
    way = nn.functional.normalize(own.float() @ out, dim=1)
    up = torch.where(way[:, 2:].abs() < 0.9, way.new_tensor([[0, 0, 1.0]]), way.new_tensor([[1.0, 0, 0]]))
    one = nn.functional.normalize(torch.linalg.cross(way, up, dim=1), dim=1)
    two = torch.linalg.cross(way, one, dim=1)
    p, j = torch.nonzero(near, as_tuple=True)
    q = x[j] - x[at][p]
    q = torch.stack([(q * one[p]).sum(1), (q * two[p]).sum(1), (q * way[p]).sum(1)], 1)
    ok = torch.nonzero((q[:, :2].norm(dim=1) < REACH) & (q[:, 2].abs() < DEEP))[:, 0]
    ok = ok[torch.randperm(len(ok), device=dev)]
    p, j, q = p[ok], j[ok], q[ok]
    same = lap[j] == lap[at][p]
    # every patch of the lap is asked: a crowded place is split into several, dealt out at random
    rank, size = ranked(p[same], len(at))
    parts = ((size + ASKED - 1) // ASKED).clamp(min=1)
    first, many = parts.cumsum(0) - parts, int(parts.sum())
    put, slot = first[p[same]] + rank % parts[p[same]], rank // parts[p[same]]
    row, place = torch.full((many, ASKED + OTHERS), -1, device=dev), torch.zeros(many, ASKED + OTHERS, 3, device=dev)
    row[put, slot], place[put, slot] = j[same], q[same]
    rank, _ = ranked(p[~same], len(at))
    fits = rank < OTHERS
    others, theirs = torch.full((len(at), OTHERS), -1, device=dev), torch.zeros(len(at), OTHERS, 3, device=dev)
    others[p[~same][fits], rank[fits]], theirs[p[~same][fits], rank[fits]] = j[~same][fits], q[~same][fits]
    of = torch.repeat_interleave(torch.arange(len(at), device=dev), parts)
    row[:, ASKED:], place[:, ASKED:] = others[of], theirs[of]
    full = (row[:, :ASKED] >= 0).sum(1) >= 20
    row, place = row[full], place[full]
    if not len(row):
        return None
    have, a = row >= 0, slice(0, ASKED)
    off = bent(place[:, a, 0] / REACH, place[:, a, 1] / REACH, place[:, a, 2], have[:, a].float())
    flat = torch.cdist(place[..., :2], place[:, a, :2]) + (~have[:, a])[:, None] * 1e6
    where = place.clone()
    where[:, a, 2] = off
    where[:, ASKED:, 2] = place[:, ASKED:, 2] - torch.gather(place[:, a, 2] - off, 1, flat[:, ASKED:].argmin(2))
    kind = torch.where(have, 0, -1)
    kind[:, ASKED:] = torch.where(have[:, ASKED:], 1, -1)
    return row, where * have[..., None], kind, place, have, flat


@torch.no_grad()
def asked(head, x, out, lap, numbers, mine):
    """How sure the network is of each patch x (m, 3), looking out along `out`, on `lap`, with its embedding: the sum of what it says in every place with
    its middle in `mine`, and what to divide by."""
    lot = 256 if x.device.type == "cpu" else 1024
    total, times = torch.zeros(len(x), device=x.device), torch.zeros(len(x), device=x.device)
    rows = torch.nonzero(mine)[:, 0]
    if len(rows) < 30:
        return total, times
    cell = ((x[rows] - x.min(0).values) / CELL).long()
    _, which, many = torch.unique(torch.cat([lap[rows, None], cell], 1), dim=0, return_inverse=True, return_counts=True)
    middle = torch.zeros(len(many), 3, device=x.device).index_add_(0, which, x[rows]) / many[:, None]
    order = torch.argsort((x[rows] - middle[which]).norm(dim=1), stable=True)
    order = order[torch.argsort(which[order], stable=True)]
    at = rows[order[many.cumsum(0) - many]]  # the nearest to the middle of each
    own = slice(0, ASKED)
    for lo in range(0, len(at), lot):
        got = arranged(x, out, lap, at[lo : lo + lot])
        if got is None:
            continue
        row, where, kind, place, have, flat = got
        with torch.autocast(x.device.type, torch.bfloat16, enabled=x.device.type == "cuda"):
            say = head(numbers[row.clamp(min=0)], where, kind)[:, own].float().sigmoid()
        say = torch.where(have[:, own], say, 0.0)
        top = torch.where(flat[:, own] < WIDE, say[:, None, :], 0.0).max(2).values
        say = torch.where((top < 0.5) & (say >= 0.9 * top), 0.5 + say / 2, say)
        w = torch.exp(-(place[:, own, :2] ** 2).sum(2) / 2 / 30**2) * have[:, own]
        total.index_add_(0, row[:, own].clamp(min=0).flatten(), (say * w).flatten())
        times.index_add_(0, row[:, own].clamp(min=0).flatten(), w.flatten())
    return total, times


@torch.no_grad()
def mended(x, out, lap, sure, mine):
    """So no place of a lap is left without a page: in a column through it the likeliest ply is kept, however unsure, or the one nobody
    could be asked about if nothing else is there. Answers for `mine`."""
    sure = torch.nan_to_num(sure, nan=0.02)
    rows = torch.nonzero(mine)[:, 0]
    rows = rows[torch.argsort(lap[rows], stable=True)]
    answer = sure.clone()
    for part in rows.split(256 if x.device.type == "cpu" else 2048):
        near = (lap >= lap[part[0]]) & (lap <= lap[part[-1]]) & (x > x[part].min(0).values - DEEP).all(1) & (x < x[part].max(0).values + DEEP).all(1)
        k = torch.nonzero(near)[:, 0]
        far = x[k][None] - x[part][:, None]
        square, high = (far * far).sum(2), torch.einsum("pkc,pc->pk", far, out[part])
        beside = (square < DEEP**2) & (square - high * high < WIDE**2) & (lap[k][None] == lap[part][:, None])
        top = torch.where(beside, sure[k][None], 0.0).max(1).values
        answer[part] = torch.where((top < 0.5) & (sure[part] >= 0.9 * top), 0.501 + sure[part] / 2, sure[part])
    return answer


def ahead(pool, work, many, at_once):
    """work(0), work(1) and so on, a few made ready before they're wanted."""
    waiting = deque()
    for k in range(many):
        waiting.append(pool.submit(work, k))
        if len(waiting) > at_once:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


def plies(box, turns, numbers, head, winding, layers=(1,), threads=4, blind=False):
    """For every patch, as whole.npy has them, how sure it is that its lap's page runs along it: over .5 for the page."""
    from field import Field

    began = time.time()
    clock = lambda what: print(f"{time.time() - began:6.1f} s  {what}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head, field, whole = loaded(head, device), Field.of(turns, winding), np.load(turns / "whole.npy", mmap_mode="r")
    files = sorted(f for f in (box / "patches").glob("[0-9]*.npz") if (box / "links" / f.name).exists())

    def patches(file):
        with np.load(file) as f:
            at, out, angle, layer = f["at"].astype("f4"), f["out"] / np.float32(127), f["angle"], f["layer"]
        with np.load(box / "links" / file.name) as f:
            code = int(f["a"][0]) >> 20 if len(f["a"]) else -1
        return at, out, angle, np.flatnonzero(np.isin(layer, layers)), code

    tiles, first = [], 0
    with ThreadPoolExecutor(threads) as pool:
        for at, out, angle, kept, code in pool.map(patches, files):
            if field is None:
                lap = np.array(whole[first : first + len(at)])[kept].astype("i4")
            else:
                said = field.drift(at[kept], angle[kept]) if len(kept) else np.zeros(0)
                lap = np.where(np.isfinite(said), np.rint(np.nan_to_num(said)), NONE).astype("i4")
            row = np.full(len(at), -1, "i4")
            row[kept] = np.arange(len(kept), dtype="i4")
            tiles.append(dict(first=first, at=at[kept], out=out[kept], lap=lap, kept=kept, row=row, has=np.zeros(len(kept), bool), code=code, numbers=np.zeros((len(kept), 128), "i1")))
            first += len(at)
        clock(f"{len(files)} tiles, {sum(len(t['at']) for t in tiles):,} patches to choose from")
        of = {t["code"]: t for t in tiles if t["code"] >= 0}
        scale = None

        def said_of(file):
            with np.load(file) as f:
                return f["patch"], f["numbers"][:, :128], np.broadcast_to(f["times"], f["numbers"].shape[1:])[:128].astype("f4")

        for name, numbers_, times in pool.map(said_of, sorted(numbers.glob("[0-9]*.npz"))):
            if not len(name):
                continue
            scale = times if scale is None else scale
            code, inside = name >> 20, name & (1 << 20) - 1
            order = np.argsort(code, kind="stable")
            for some in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
                tile = of.get(int(code[some[0]]))
                if tile is None:
                    continue
                row = tile["row"][inside[some]]
                new = row >= 0
                row, some = row[new], some[new]
                fresh = ~tile["has"][row]
                got = numbers_[some[fresh]]
                tile["numbers"][row[fresh]] = got if np.array_equal(times, scale) else np.clip(np.rint(got * (times / scale)), -127, 127)
                tile["has"][row[fresh]] = True
    if scale is None:
        raise ValueError(f"no embeddings in {numbers}")
    clock(f"embeddings for {np.mean(np.concatenate([t['has'] for t in tiles])):.1%} of them")
    scale = torch.from_numpy(np.array(scale)).to(device) * (not blind)
    some = [t for t in tiles if len(t["at"])]
    low, high = (np.array([getattr(t["at"], end)(0) for t in some]) for end in ("min", "max"))

    def around(k, edge, names, known=True):
        """The patches of tile k and those within `edge` of it. known: only those with an embedding."""
        parts, mine, whose = [], [], []
        for i in np.flatnonzero((low < high[k] + edge).all(1) & (high > low[k] - edge).all(1)):
            t = some[i]
            keep = np.flatnonzero(((t["at"] > low[k] - edge) & (t["at"] < high[k] + edge)).all(1) & (t["lap"] > NONE) & (t["has"] | (not known)))
            parts.append([t[name][keep] for name in names])
            mine.append(np.full(len(keep), i == k))
            whose.append((t, keep))
        return whose, np.concatenate(mine), [np.concatenate(v) for v in zip(*parts)]

    give = lambda v: torch.from_numpy(v).to(device)
    torch.manual_seed(0)
    for t in some:
        t["sum"], t["times"] = np.zeros(len(t["at"]), "f4"), np.zeros(len(t["at"]), "f4")
    answer = np.zeros(first, "f4")
    with ThreadPoolExecutor(min(threads, 8)) as pool:
        for k, (whose, mine, (x, out, lap, said)) in enumerate(ahead(pool, lambda k: around(k, EDGE, ("at", "out", "lap", "numbers")), len(some), 12), 1):
            sums, times = (v.cpu().numpy() for v in asked(head, give(x), give(out), give(lap), give(said).float() * scale, give(mine)))
            start = 0
            for t, keep in whose:
                t["sum"][keep] += sums[start : start + len(keep)]
                t["times"][keep] += times[start : start + len(keep)]
                start += len(keep)
            if k % 100 == 0:
                clock(f"pages found in {k} of {len(some)} tiles")
        clock("pages found")
        for t in some:
            t["sure"] = np.where(t["times"] > 0, t["sum"] / np.maximum(t["times"], 1e-9), np.nan).astype("f4")
        for t, (whose, mine, (x, out, lap, sure)) in zip(some, ahead(pool, lambda k: around(k, DEEP + 1, ("at", "out", "lap", "sure"), known=False), len(some), 12)):
            here = next(keep for other, keep in whose if other is t)
            if len(here):
                mine = give(mine)
                answer[t["first"] + t["kept"][here]] = mended(give(x), give(out), give(lap), give(sure), mine)[mine].cpu().numpy()
    clock(f"the page runs along {(answer > 0.5).sum() / max(1, sum(len(t['at']) for t in tiles)):.0%} of them")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return answer
