"""Lessons for the embedding: two blocks of papyrus a gap apart, and points on every traced lap in both, numbered alike.

    python lessons.py out/lessons --workers 12 [--limit 8] [--room 25]

A lesson is one npz: blocks (2, 176, 176, 176) at 9.6 um, way (2, 3) outward across the sheets, at (n, 3) places z, y, x in a
block, block (n) which one, lap (n) which lap (outward, the same in both), aside: from the heights no network learns from.
Each block sits at a random depth of its own, so how deep a lap lies in its block says nothing about which lap it is.
Finished lessons are skipped, so the same command carries on after a stop. Scroll 1's are for judging only."""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import here  # noqa: F401, finds the network and the pipeline
import labels
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

UM, WIDE = 9.6, 176
GAPS_MM = (0.3, 0.5, 1, 1.5, 2, 3, 4, 6, 8)
SPOTS = {("PHerc0172", 0): 3600, ("PHerc0139", 0): 1400, ("PHerc0139", 2): 1000, ("PHerc0139", 1): 600, ("PHercParis4", 0): 500}
KEPT_ASIDE = {"PHerc0172": (10200, 12200), "PHerc0139": (6900, 8600)}  # voxels of the first scan
SHUT = [(10600, 13200), (8260, 9540)]  # Scroll 1, voxels of 9.6 um, with room to spare
SCROLL_1 = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2"
_open = {}


def opened(scroll, which):
    from turnfield.scan import Scan

    if (scroll, which) not in _open:
        _open.clear()
        if scroll == "PHercParis4":
            d = np.load("scroll1.npz")
            _open[scroll, which] = [(d[f"P{i}"], d[f"T{i}"], 0, i) for i in range(3)], d["A"], Scan(SCROLL_1, workers=12), 9.6
        else:
            v = labels.SCROLLS[scroll][which]
            um = float(v["vol"].split("-")[1].replace("um", "")) / v["scale"]
            _open[scroll, which] = *labels.grids(scroll, which), Scan(f"{scroll}/volumes/{v['vol']}", workers=12), um
    return _open[scroll, which]


def contour(P, T, z):
    """A traced mesh cut at one height: places (z, y, x) by column, and their angle."""
    Z = P[..., 2]
    a = (Z[:-1] - z) * (Z[1:] - z) <= 0
    r, c, ok = a.argmax(0), np.arange(Z.shape[1]), a.any(0)
    f = (z - Z[r, c]) / np.where(Z[r + 1, c] == Z[r, c], 1, Z[r + 1, c] - Z[r, c])
    q = P[r, c] * (1 - f[:, None]) + P[r + 1, c] * f[:, None]
    q[~ok] = np.nan
    return np.c_[np.full(len(q), z), q[:, 1], q[:, 0]], np.where(ok, T[r, c], np.nan)


def numbered(G, A, centre, half, near=None):
    """Points of every traced lap in a box (z, y, x), their lap, and the angle its middle lies at. near: that angle in the other box."""
    q = labels.points(G, centre[::-1] - half, centre[::-1] + half)
    if q is None:
        return None
    P, N, T, w, g = q
    t0 = labels.angle(centre[None, ::-1], A)[0]
    if near is not None:
        t0 += np.round(near - t0)
    loc = labels.angle(P, A)
    loc = t0 + (loc - t0 + 0.5) % 1 - 0.5
    lap = np.round(T - loc).astype(int)
    return (P[:, ::-1], w - lap, w, lap, t0) if abs(T - loc - lap).max() < 0.02 else None


def clear_of_others(P, n, near=3.0):
    """Points that no other lap's tracing runs into."""
    keep = np.ones(len(P), bool)
    trees = {k: cKDTree(P[n == k]) for k in np.unique(n)}
    for k in trees:
        mine = np.flatnonzero(n == k)
        for other in (k - 1, k + 1):
            if other in trees:
                keep[mine[trees[other].query(P[mine], distance_upper_bound=near)[0] < near]] = False
    return keep


def spot(scroll, which, seed):
    """Two boxes and the laps in them, before any scan is read. A few words where the spot won't do."""
    G, A, scan, um = opened(scroll, which)
    u, rng = UM / um, np.random.default_rng([11, seed, which, sum(map(ord, scroll))])
    P, T, _, group = G[rng.integers(len(G))]
    same = [m for m in G if m[3] == group]
    r, c = np.nonzero(np.isfinite(T))
    i = rng.integers(len(r))
    z, gap = float(P[r[i], c[i], 2]), rng.choice(GAPS_MM) * 1000 / UM
    up, along = [(1, 0), (0, 1), (1, 1)][rng.choice(3, p=(0.5, 0.3, 0.2))]
    apart = (WIDE + gap) * u
    levels = [z, z + up * apart]
    first = np.array(levels) * um / (7.91 if scroll == "PHerc0172" else 9.362)
    low, high = KEPT_ASIDE.get(scroll, (0, 0))
    aside = bool(low + 130 <= first.min() and first.max() < high - 130)
    if not aside and first.max() > low - 130 and first.min() < high + 130 and high:
        return "at the edge of the heights kept aside"
    if scroll == "PHercParis4" and any(min(levels) - 120 < b and max(levels) + 120 > a for a, b in SHUT):
        return "shut"
    boxes, angle = [], None
    for side, level in enumerate(levels):
        p, t = contour(P, T, level)
        if side == 0:
            k = c[i]
        else:
            d = np.nan_to_num(abs(t - T[r[i], c[i]]), nan=np.inf)
            k = d.argmin()
            if not d[k] < 0.02:
                return "no lap above"
            if along:
                far = np.linalg.norm(p[:, 1:] - boxes[0][1][1:], axis=1)
                way = rng.choice([-1, 1])
                on = np.flatnonzero((far > apart * (1 if not up else 0.3)) & (np.sign(t - t[k]) == way) & (abs(t - t[k]) < 0.45))
                if not len(on):
                    return "the lap ends"
                k = on[abs(on - k).argmin()]
        if not np.isfinite(p[k]).all():
            return "no lap there"
        out = p[k, 1:] - [np.interp(level, A[:, 0], A[:, 2]), np.interp(level, A[:, 0], A[:, 1])]
        out = np.r_[0, out / (np.linalg.norm(out) + 1e-9)]
        centre = np.round(p[k] + out * rng.uniform(-55, 55) * u)
        got = numbered(same, A, centre, WIDE / 2 * u, angle)
        if got is None:
            return "laps can't be numbered"
        at, lap, wrap, cut, angle = got
        if scroll == "PHerc0172" and len(np.unique(cut)) > 1:
            return "where wraps are cut"  # nobody says which way they carry on there
        boxes.append((side, centre, at, lap, out))
    outward = np.polyfit((boxes[0][2] - boxes[0][1]) @ boxes[0][4], boxes[0][3], 1)[0] if len(np.unique(boxes[0][3])) > 1 else 0
    return boxes, (1 if outward > 0 else -1), aside, gap * UM / 1000, scan, u, A


def lesson(scroll, which, seed, folder):
    from features import facing

    got = spot(scroll, which, seed)
    if isinstance(got, str):
        return got
    boxes, sign, aside, gap, scan, u, A = got
    rng, blocks, ways, rows = np.random.default_rng(seed), [], [], []
    for side, centre, at, lap, _ in boxes:
        half = int(np.ceil(WIDE / 2 * u)) + 2
        raw = scan.box(centre.astype(int) - half, centre.astype(int) + half)
        if (raw > 0).mean() < 0.35:
            return "mostly empty"
        line = (np.arange(WIDE) + 0.5 - WIDE / 2) * u + half
        block = raw[2:-2, 2:-2, 2:-2] if raw.shape[0] - 4 == WIDE else resampled(raw, line)
        middle = SimpleNamespace(middle=lambda z: (np.interp(z, A[:, 0], A[:, 2]), np.interp(z, A[:, 0], A[:, 1])))
        inner = np.ascontiguousarray(block[8:-8, 8:-8, 8:-8])
        ways.append(facing([inner], centre[None].astype(float), middle)[0])
        ok = clear_of_others(at, lap)
        at, lap = (at[ok] - centre) / u + WIDE / 2, sign * lap[ok]
        inside = ((at > 1) & (at < WIDE - 2)).all(1)
        at, lap = at[inside], lap[inside]
        cell = np.clip(at.round().astype(int), 1, WIDE - 2)  # tracings run on through torn places: only where there is papyrus
        near = np.max([block[tuple((cell + d).T)] for d in np.array([[0, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 2], [0, 0, -2]]).clip(-1, 1)], 0)
        solid = near > 0.6 * np.median(inner[inner > 0])
        at, lap = at[solid], lap[solid]
        for k in np.unique(lap):
            some = np.flatnonzero(lap == k)
            if len(some) >= 150:
                some = rng.choice(some, min(len(some), 700), False)
                rows.append((at[some], np.full(len(some), side), np.full(len(some), k)))
        blocks.append(block)
    if not rows:
        return "too few laps"
    at, block, lap = map(np.concatenate, zip(*rows))
    if len(np.intersect1d(lap[block == 0], lap[block == 1])) < 3:
        return "too few laps in both"
    for b in (0, 1):
        depth = [((at[(block == b) & (lap == k)] - WIDE / 2) @ ways[b]).mean() for k in np.unique(lap[block == b])]
        if np.mean(np.diff(depth) > 0) < 0.8:
            return "laps out of order"
    path = folder / f"{scroll}_{which}_{seed:05d}.npz"
    part = path.with_suffix(".part")
    with open(part, "wb") as f:
        np.savez_compressed(f, blocks=np.stack(blocks), way=np.array(ways, "f4"), at=at.astype("f4"), block=block.astype("u1"), lap=(lap - lap.min()).astype("i2"), aside=aside, gap=gap)
    os.replace(part, path)
    return len(np.intersect1d(lap[block == 0], lap[block == 1])), path.stat().st_size


def resampled(raw, line):
    out = raw.astype("f4")
    for axis in range(3):  # between neighbours, one axis at a time
        low = np.floor(line).astype(int)
        shape = [1, 1, 1]
        shape[axis] = -1
        f = (line - low).astype("f4").reshape(shape)
        out = out.take(low, axis) * (1 - f) + out.take(low + 1, axis) * f
    return np.rint(out).astype("u1")


def one(job):
    scroll, which, seed, folder = job
    name = f"{scroll}_{which}_{seed:05d}"
    path, missed = folder / f"{name}.npz", folder / "missed" / name
    if path.exists():
        return name, 0, path.stat().st_size
    if missed.exists():
        return name, "no use", 0
    got = lesson(*job)
    if isinstance(got, str):
        missed.touch()
        return name, got, 0
    return name, *got


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("folder", type=Path)
    ask.add_argument("--workers", type=int, default=12)
    ask.add_argument("--limit", type=int, default=0, help="only the first so many spots of each scan")
    ask.add_argument("--room", type=float, default=25, help="stop at so many GB")
    ask = ask.parse_args()
    for spot in [s for s in SPOTS if s[0] not in labels.SCROLLS and not Path("scroll1.npz").exists()]:  # Scroll 1 needs its own file of laps
        del SPOTS[spot]
    (ask.folder / "missed").mkdir(parents=True, exist_ok=True)
    for scroll, which in SPOTS:
        if scroll in labels.SCROLLS:
            labels.grids(scroll, which)
            print(scroll, which, "tracings ready", flush=True)
    # in slices of the seeds, all scans side by side, so training can begin on the first of them
    jobs = sorted(((s, w, i, ask.folder) for (s, w), n in SPOTS.items() for i in range(ask.limit or n)), key=lambda j: (j[2] * 40 // SPOTS[j[:2]], j[:2], j[2]))
    begun = told = time.time()
    done = laid = size = 0
    with ProcessPoolExecutor(ask.workers, get_context("spawn")) as pool:
        for start in range(0, len(jobs), 200):
            for f in as_completed([pool.submit(one, j) for j in jobs[start : start + 200]]):
                name, said, much = f.result()
                done, laid, size = done + 1, laid + (much > 0), size + much / 1e9
                if ask.limit or time.time() - told > 15:
                    told = time.time()
                    print(f"{done}/{len(jobs)} spots, {laid} lessons, {size:.1f} GB, {(told - begun) / done * (len(jobs) - done) / 60:.0f} min left: {name} {said}", flush=True)
            if size > ask.room or (ask.folder / "STOP").exists():
                break
    (ask.folder / "DONE").touch()
    print(f"finished: {laid} lessons, {size:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
