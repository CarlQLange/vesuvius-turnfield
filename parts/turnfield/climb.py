"""Pieces renumbered so that neighbours sit together in memory, which makes the solver's work on a whole scroll much quicker."""

import numpy as np

from .solver import DEAREST, LOT, in_c, in_order, priced


def spread(v):
    """The bits of v three apart."""
    v = v.astype("u8")
    for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        v = (v | v << np.uint64(shift)) & np.uint64(mask)
    return v


def curve(at):
    """A number for every place, near for places near each other. Dropping its last 3k bits gives the cube of side 2^k it's in."""
    z, y, x = (spread(c) for c in at.T)
    return z << np.uint64(2) | y << np.uint64(1) | x


def middles(piece):
    """Whole-number middle of every piece."""
    n = int(piece.max()) + 1
    many, total = np.zeros(n, "i4"), np.zeros((3, n))
    for z in range(0, len(piece), 32):
        i, j, k = np.nonzero(piece[z : z + 32] >= 0)
        of = piece[z : z + 32][i, j, k]
        np.add.at(many, of, 1)
        for sums, place in zip(total, (i + z, j, k)):
            np.add.at(sums, of, place.astype("f8"))
    return np.stack([sums / many for sums in total], 1).astype("i4")


def tidied(new, steps):
    """Every step from the lower to the higher new number, in order. steps: a list of five arrays of i4, which is emptied, as there's no room for them twice."""
    p, q, k, up, down = steps
    for i in range(0, len(p), LOT):
        s = slice(i, i + LOT)
        a, b = new[p[s]], new[q[s]]
        flip = a > b
        p[s], q[s], k[s], up[s], down[s] = np.where(flip, b, a), np.where(flip, a, b), np.where(flip, -k[s], k[s]), np.where(flip, down[s], up[s]), np.where(flip, up[s], down[s])
    order = in_order(p, q, k)
    del p, q, k, up, down
    return [steps.pop(0)[order] for _ in range(5)]


def along_curve(n, steps, start, at, near, keep, say, far=None):
    """The whole graph, given a place `at` for every piece. near is no longer used: the solver finds its own way in. steps is emptied."""
    order = np.argsort(curve(at), kind="stable")
    new = np.empty(n, "i4")
    new[order] = np.arange(n, dtype="i4")
    shrink = max(1.0, *(v.max() / DEAREST for v in steps[3:]))
    steps[3:] = [priced(v, shrink) for v in steps[3:]]
    steps = tidied(new, steps)
    del new
    x = np.asarray(start, "i4")[order]
    del at, start
    out = np.empty(n, "i8")
    out[order] = in_c(n, *steps, x, keep, say, far=far)
    return out
