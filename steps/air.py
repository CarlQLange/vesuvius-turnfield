"""The air beside the sheets, for the solver. follow.airgaps (turnfield 1.0) follows where papyrus meets air and gives long pieces, each one side of one sheet.
Every patch a piece runs through is tied to that piece, which becomes one more unknown in the solve: where a piece runs on, its patches stay on one lap.
From the scan alone, with no network and no key."""
from pathlib import Path

import numpy as np

NEAR, OFF, MOST = 8, 2.5, 4  # voxels from a piece's point to a patch, and off its sheet; patches looked at for each point
WEIGHT = 1500  # what a point is worth in the solve: a firm link between patches costs about as much


def folder_of(source):
    source = Path(source)
    return source / "sheets" if (source / "sheets").is_dir() else source


def files(source):
    return sorted(folder_of(source).glob("*.npz"), key=lambda f: int(f.stem))


def lacking(source, lo, hi):
    """Heights a roll's slabs should start at and don't."""
    have = {int(f.stem) for f in files(source)}
    step = min(np.diff(sorted(have)), default=224)
    want = set(range(min(have), max(have) + 1, step)) if step else have
    return sorted(want - have) + ([f"nothing below {min(have)}"] if min(have) > lo + step else []) + ([f"nothing above {max(have)}"] if max(have) + 2 * step < hi else [])


def tie(out, file, there):
    """One slab's pieces and the patches they run through: patch number, piece, the patch's whole turn beyond the piece's, points."""
    import whole

    whole.paths()
    import loop
    from scipy.spatial import cKDTree

    _, roll, _ = whole.about()
    file, side = Path(file), loop.SIDE
    with np.load(file) as f:
        at, piece, turn = f["at"].astype("f4"), np.unique(f["face"], return_inverse=True)[1], f["turn"]
    order = np.argsort(at[:, 0])
    at, piece, turn = at[order], piece[order], turn[order]
    rows = []
    for t in there:
        lo, hi = t * side - NEAR, (t + 1) * side + NEAR
        i = np.arange(*np.searchsorted(at[:, 0], (lo[0], hi[0])))
        i = i[((at[i, 1:] >= lo[1:]) & (at[i, 1:] < hi[1:])).all(1)]
        if not len(i):
            continue
        with np.load(out / "patches" / loop.named(t)) as d:
            place, facing, angle = d["at"], d["out"] / 127.0, d["angle"]
        if not len(place):
            continue
        far, p = cKDTree(place).query(at[i], k=MOST, distance_upper_bound=NEAR)
        r, c = np.nonzero(np.isfinite(far))
        p, i = p[r, c], i[r]
        on = abs(((at[i] - place[p]) * facing[p]).sum(1)) < OFF
        p, i = p[on], i[on]
        rows.append(np.c_[loop.number(t) + p, piece[i], np.rint(roll.winding * (turn[i] - angle[p]))].astype("i8"))
    rows = np.concatenate(rows or [np.zeros((0, 3), "i8")])
    order = np.lexsort(rows.T[::-1])
    rows = rows[order]
    first = np.flatnonzero(np.r_[True, (rows[1:] != rows[:-1]).any(1)]) if len(rows) else np.zeros(0, int)
    many = np.diff(np.r_[first, len(rows)])
    loop.small(out / "air" / file.name, patch=rows[first, 0], piece=rows[first, 1].astype("i4"), k=rows[first, 2].astype("i2"), points=many.astype("i4"), pieces=piece.max(initial=-1) + 1)


def links(out, source, where, firsts, middles, n):
    """The ties as links between the solve's groups and the pieces, which are numbered from n. where(patch numbers) gives groups and turns beyond them. Also the pieces' middles."""
    from smaller import together

    parts, centre = [], []
    for file in files(source):
        with np.load(out / "air" / file.name) as f:
            patch, piece, k, points, pieces = f["patch"], f["piece"].astype("i8"), f["k"].astype("i8"), f["points"].astype("f8"), int(f["pieces"])
        group, beyond = where(patch)
        cost = points * WEIGHT
        q, p, turn, up, down = together(piece + n, group.astype("i8"), k - beyond, cost, cost)
        parts.append((q, p, turn, up, down))
        many = np.maximum(np.bincount(piece, points, pieces), 1)
        centre.append(np.stack([np.bincount(piece, points * middles[group, axis], pieces) / many for axis in range(3)], 1))
        n += pieces
    return [np.concatenate(v) for v in zip(*parts)], np.concatenate(centre).astype("f4")
