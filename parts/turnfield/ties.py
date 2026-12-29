"""Follow the sheets across bad patches, and let neighbours vote on how many whole turns the count should change."""

from dataclasses import replace

import numba as nb
import numpy as np

from .directions import CELL as WAY_CELL
from .lattice import CELL
from .steady import answer

SEEDS, LENGTH, STRIDE, SPACING, LAYERS = 400_000, 200.0, 4.0, 3.0, 64
NEAR_WHOLE, AGREE, VOTERS, WEIGHT = 0.25, 0.8, 5, 30.0
HEIGHT, WIDTH = 6, 64  # of a neighbourhood: lattice planes, and voxels along the sheet


@nb.njit(parallel=True, fastmath=True)
def follow(seeds, ways, lo, middle, length, stride):
    """Move five places in a row across the sheets along them. Gives where the third ends up (y, x) and the angle passed."""
    out = np.full((len(seeds), 3), np.nan)
    for i in nb.prange(len(seeds)):
        z, y0, x0 = seeds[i]
        height = min(max(int(z), 0), len(middle) - 1)
        cy, cx = middle[height, 0], middle[height, 1]
        layer = ways[int((z - lo[0]) / WAY_CELL)]

        def way(y, x):
            b, c = int((y - lo[1]) / WAY_CELL), int((x - lo[2]) / WAY_CELL)
            if b < 0 or c < 0 or b >= layer.shape[0] or c >= layer.shape[1] or abs(layer[b, c, 0]) > 0.8:
                return 0.0, 0.0
            p, q = layer[b, c, 1], layer[b, c, 2]
            size = np.sqrt(p * p + q * q) + 1e-9
            return p / size, q / size

        ry, rx = y0 - cy, x0 - cx
        ny, nx = way(y0, x0)
        if ny == 0 and nx == 0:
            r = np.sqrt(ry * ry + rx * rx)
            ny, nx = ry / r, rx / r
        if ny * ry + nx * rx < 0:
            ny, nx = -ny, -nx
        at, heading, seen = np.zeros((5, 2)), np.zeros((5, 2)), np.zeros((5, 2))
        for j in range(5):
            at[j] = y0 + (j - 2) * SPACING * ny, x0 + (j - 2) * SPACING * nx
            heading[j] = ny, nx
        before, passed = np.arctan2(ry, rx), 0.0
        for _ in range(int(np.ceil(length / abs(stride)))):
            for j in range(5):
                a, b = way(at[j, 0], at[j, 1])
                hy, hx = heading[j]
                if a * hy + b * hx < 0:
                    a, b = -a, -b
                if a == 0 and b == 0:
                    seen[j] = 0.3 * hy, 0.3 * hx
                elif a * hy + b * hx < 0.5:
                    seen[j] = 0.1 * hy, 0.1 * hx
                else:
                    seen[j] = a, b
            for j in range(5):
                a = b = 0.0
                for m in range(max(0, j - 1), min(5, j + 2)):
                    a += seen[m, 0]
                    b += seen[m, 1]
                size = np.sqrt(a * a + b * b) + 1e-9
                heading[j] = a / size, b / size
                at[j, 0] += stride * heading[j, 1]
                at[j, 1] -= stride * heading[j, 0]
            now = np.arctan2(at[2, 0] - cy, at[2, 1] - cx)
            passed += (now - before + np.pi) % (2 * np.pi) - np.pi
            before = now
        out[i] = at[2, 0], at[2, 1], passed
    return out


def followed(at, file, lo, middle, stride):
    """`follow`, from the bottom of the scroll up, with only a few layers of its directions in memory at once."""
    out, layer = np.empty((len(at), 3)), ((at[:, 0] - lo[0]) / WAY_CELL).astype(int)
    for a in range(layer.min(initial=0), layer.max(initial=-1) + 1, LAYERS):
        here = np.flatnonzero((layer >= a) & (layer < a + LAYERS))
        if len(here):
            ways = np.array(np.load(file, mmap_mode="r")[a : a + LAYERS])  # opened every time, as what's been read of an open one counts as ours
            out[here] = follow(at[here], ways, lo + (a * WAY_CELL, 0, 0), middle, LENGTH, stride)
    return out


def walks(roll, graph, file, seed=0):
    """From many places on the lattice, both ways round: start, end and turns passed."""
    lo = graph.lo.astype(float)
    hi = lo + np.array(np.load(file, mmap_mode="r").shape[:3]) * WAY_CELL
    inside = graph.piece >= 0
    for axis, size in enumerate(inside.shape):
        at = (np.arange(size) + 0.5) * CELL + lo[axis]
        inside &= ((at > lo[axis] + 8) & (at < hi[axis] - 8)).reshape([-1 if a == axis else 1 for a in range(3)])
    inside = np.flatnonzero(inside)
    some = np.random.default_rng(seed).choice(len(inside), min(SEEDS, len(inside)), replace=False)
    places = np.stack(np.unravel_index(inside[some], graph.piece.shape), 1)
    del inside
    at = (places + 0.5) * CELL + lo
    middle = np.stack(roll.middle(np.arange(int(max(roll.axis[:, 0].max(), hi[0])) + 1)), 1)
    for stride in (STRIDE, -STRIDE):
        end = followed(at, file, lo, middle, stride)
        stop = np.c_[at[:, 0], end[:, :2]]
        cell = np.floor((stop - lo) / CELL).astype(int)
        good = ((cell >= 0) & (cell < graph.piece.shape)).all(1)
        good[good] = graph.piece[tuple(cell[good].T)] >= 0
        yield places[good], cell[good], at[good], stop[good], end[good, 2] / (2 * np.pi)


def neighbourhoods(roll, places, at, turn):
    """One number for walks that start close together on one lap."""
    angle = np.mod(roll.angle(*at.T), 1)
    cy, cx = roll.middle(np.floor(at[:, 0]))
    far = np.hypot(at[:, 1] - cy, at[:, 2] - cx)
    lap = np.floor(np.nan_to_num(turn - roll.winding * angle) + 0.5).astype(int)
    lap -= lap.min()
    mean = np.bincount(lap, far) / np.maximum(np.bincount(lap), 1)
    parts = np.maximum(mean[lap] * 2 * np.pi // WIDTH, 6)
    return (lap * 1_000_000) + (angle * parts).astype(int) * 1000 + places[:, 0] // HEIGHT


def tied(roll, graph, x, file, seed=0):
    """The graph with a step added for every walk whose neighbourhood agrees on the change it asks for. file: the directions, as directions.py leaves them."""
    turns, extra = graph.turns(x), []
    for places, cells, at, stop, passed in walks(roll, graph, file, seed):
        start = answer(turns, graph.lo, at)
        raw = answer(turns, graph.lo, stop) - start - roll.winding * passed
        good = np.isfinite(raw) & (np.abs(raw - np.round(raw)) < NEAR_WHOLE)
        jump = np.round(raw[good]).astype(int)
        group = np.unique(neighbourhoods(roll, places, at, start)[good], return_inverse=True)[1]
        votes = np.zeros((group.max() + 1, 7))
        np.add.at(votes, (group, np.clip(jump, -3, 3) + 3), 1)
        voters, share = votes.sum(1)[group], (votes.max(1) / votes.sum(1))[group]
        a, b = tuple(places[good].T), tuple(cells[good].T)
        k = np.round(turns[b] - turns[a] - jump - (graph.base[b] - graph.base[a])).astype(int)
        p, q = graph.piece[a], graph.piece[b]
        use = (votes.argmax(1)[group] == np.clip(jump, -3, 3) + 3) & (share >= AGREE) & (voters >= VOTERS) & (p != q)
        cost = WEIGHT * graph.usual * 10 / np.minimum(voters, 10) * (share - 0.6) / 0.4
        extra.append((p[use], q[use], k[use], np.tile(cost[use], (2, 1))))
    p, q, k, cost = (np.concatenate(v, -1) for v in zip(*extra))
    flip = p > q
    p, q, k = np.where(flip, q, p), np.where(flip, p, q), np.where(flip, -k, k)
    return replace(graph, a=np.r_[graph.a, p], b=np.r_[graph.b, q], k=np.r_[graph.k, k.astype("i4")], cost=np.c_[graph.cost, cost])
