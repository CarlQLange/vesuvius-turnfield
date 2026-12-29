"""Gives every traced point its turn from the count.

The count says which lap an 8-voxel cell is on, and the point's own angle then fixes the place on it.
A point's number is its whole turn less its angle, so it runs on smoothly round the roll."""

from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label, map_coordinates

from ..scan import Scan
from . import points

CELL = 8
SURE = 0.6  # the share of a piece that has to agree on its turn


def counted(turns, lo, places, far=1.6):
    """The count at places (x y z), from the eight lattice places round each that belong with the nearest one."""
    top = np.array(turns.shape) - 1
    g = (places[:, ::-1] - lo) / CELL - 0.5
    inside = ((g > -0.5) & (g < np.array(turns.shape) - 0.5)).all(1)
    g = g[inside]
    corner = np.floor(g).astype(int)
    part = (g - corner).astype("f4")
    nearest = turns[tuple(np.clip(np.rint(g).astype(int), 0, top).T)]
    heaviest, most, corners = np.full(len(g), np.nan, "f4"), np.zeros(len(g), "f4"), []
    for offset in np.ndindex(2, 2, 2):
        value = turns[tuple(np.clip(corner + offset, 0, top).T)]
        weight = np.prod(np.where(offset, part, 1 - part), 1)
        corners.append((value, weight))
        better = np.isfinite(value) & (weight > most)
        heaviest[better], most[better] = value[better], weight[better]
    nearest = np.where(np.isfinite(nearest), nearest, heaviest)
    total, weights = np.zeros(len(g), "f4"), np.zeros(len(g), "f4")
    for value, weight in corners:
        good = np.isfinite(value) & (np.abs(value - nearest) < far)
        total[good] += value[good] * weight[good]
        weights[good] += weight[good]
    out = np.full(len(places), np.nan, "f4")
    out[inside] = np.where(weights > 0.2, total / np.maximum(weights, 1e-6), nearest)
    return out


def voted(count, angle, piece, start):
    """One whole turn for each traced piece: a piece is one skin, so its points shouldn't disagree.

    Returns every point's number, and the share of its piece that agrees with the turn chosen."""
    pieces, i = np.unique(piece, return_inverse=True)
    n = len(pieces)
    middle = np.angle(np.bincount(i, np.cos(2 * np.pi * angle), n) + 1j * np.bincount(i, np.sin(2 * np.pi * angle), n)) / 2 / np.pi
    unwound = middle[i] + (angle - middle[i] + 0.5) % 1 - 0.5
    whole = count + unwound - start
    known = np.isfinite(whole)
    order = np.lexsort((np.where(known, whole, 1e9), i))
    knowns = np.bincount(i, known, n).astype(int)
    first = np.r_[0, np.cumsum(np.bincount(i, minlength=n))[:-1]]
    median = np.full(n, np.nan)
    median[knowns > 0] = whole[order][(first + knowns // 2)[knowns > 0]]
    chosen = np.round(median)
    agree = np.bincount(i, known & (np.abs(whole - chosen[i]) < 0.5), n) / np.maximum(knowns, 1)
    return chosen[i] - unwound, agree[i]


def round_the_roll(scroll, xyz):
    """How far round the roll each point lies, as a share of a turn, falling as the count rises."""
    y, x = scroll.roll.middle(xyz[:, 2])
    angle = np.arctan2(xyz[:, 1] - y, xyz[:, 0] - x) / 2 / np.pi
    return angle if scroll.roll.winding == -1 else (0.5 - angle + 0.5) % 1 - 0.5


def whole_turns_at(scroll, count, lo, traced, every=50):
    """How far the count is from a whole number where the angle is nothing, from a sample of every slab.

    One damaged slab shouldn't set it for the roll."""
    total = 0
    for name in scroll.slabs:
        xyz = np.load(Path(traced) / f"{name}.npz")["xyz"][::every]
        here = counted(count, lo, xyz)
        total += np.exp(2j * np.pi * (here + round_the_roll(scroll, xyz))[np.isfinite(here)]).sum()
    return float(np.angle(total) / 2 / np.pi)


def lowest_corner(scroll):
    return np.min([part.lo for part in scroll.roll.cuts or [scroll.roll]], 0)


def beginning(scroll, turns, traced):
    """What `number` needs to know of the whole roll: how far its count is from whole turns."""
    return whole_turns_at(scroll, np.load(turns) - scroll.offset, lowest_corner(scroll), traced)


def number(scroll, turns, traced, out, start, name):
    """Writes a slab's points in order of turn, as NAME.npz (xyz on the working side, s).

    Slabs overlap, and each keeps its points up to the middle of what it shares with the next.
    Points of pieces that sit between two whole turns are dropped, not guessed."""
    slabs, lo = list(scroll.slabs.items()), lowest_corner(scroll)
    n = list(scroll.slabs).index(name)
    low, high = scroll.slabs[name]
    xyz, piece = (np.load(Path(traced) / f"{name}.npz")[key] for key in ("xyz", "c"))
    first, last = (int((z - lo[0]) // CELL) for z in (xyz[:, 2].min(), xyz[:, 2].max())) if len(xyz) else (0, 0)
    first = max(first - 2, 0)
    count = np.load(turns, mmap_mode="r")[first : last + 4] - scroll.offset
    turn, agree = voted(counted(count, lo + (first * CELL, 0, 0), xyz), round_the_roll(scroll, xyz), piece, start)
    bottom = low[0] + 4 if n == 0 else (slabs[n - 1][1][1][0] + low[0]) / 2
    top = high[0] - 4 if n == len(slabs) - 1 else (high[0] + slabs[n + 1][1][0][0]) / 2
    between = (xyz[:, 2] >= bottom) & (xyz[:, 2] < top)
    keep = np.flatnonzero(between & np.isfinite(turn) & (agree > SURE))
    keep = keep[np.argsort(turn[keep])]
    np.savez(Path(out) / f"{name}.npz", xyz=scroll.mirror(xyz[keep]), s=turn[keep].astype("f4"))
    print(f"slab {name}: {len(keep) / between.sum():.1%} of {between.sum()} points numbered", flush=True)


def without_rim(scroll, numbered, out, name):
    """A slab's numbered points less the container's wall, which a masked scan keeps as a bright strip along its edge."""
    slab = np.load(Path(numbered) / f"{name}.npz")
    xyz, turn = slab["xyz"], slab["s"]
    if scroll.rim:
        scan = Scan(scroll.coarser)
        low, high = int((xyz[:, 2].min() - 1.5) // 4), min(int(xyz[:, 2].max() // 4) + 2, scan.shape[0])
        solid = scan.box((low, 0, 0), (high, *scan.shape[1:]))
        from_outside = np.empty(solid.shape, "f4")
        for i, plane in enumerate(solid):
            empty, _ = label(plane == 0)
            outside = np.unique(np.r_[empty[0], empty[-1], empty[:, 0], empty[:, -1]])
            from_outside[i] = distance_transform_edt(~np.isin(empty, outside[outside > 0])) * 4
        at = ((scroll.mirror(xyz) - 1.5) / 4)[:, ::-1].T.copy()
        at[0] -= low
        keep = map_coordinates(from_outside, at, order=1, mode="nearest") >= scroll.rim
        xyz, turn = xyz[keep], turn[keep]
    points.save(out, name, xyz, turn)
