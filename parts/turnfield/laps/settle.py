"""Settles a sheet by the slope of the papyrus layers, as rock layers are flattened in seismic surveys.

The change in depth follows the layers' slope read from the scan, and is tied softly to the traced points,
so steps between patches go and the sheet can't drift off to a neighbour. It never uses how bright a layer is."""

import numba as nb
import numpy as np

from .grey import tiles
from .plate import Grids, fast, padded


def through(grey, sheet, normal, on, half):
    """The scan along the normal at every node, from `half` voxels under the sheet to `half` over it."""
    out = np.zeros(on.shape + (2 * half + 1,), "f4")
    for tile in tiles(on.shape):
        use = on[tile]
        if use.any():
            out[tile][use] = grey.through(sheet[tile][use], normal[tile][use], -half, half)
    return out


@nb.njit(fastmath=True, cache=True)
def blurred(field, weights):
    """The field blurred along its three axes in turn, mirrored at the edges. weights: the middle one and those to one side of it."""
    n, m, deep = field.shape
    reach = len(weights) - 1
    inside = lambda i, size: min(max(-i - 1 if i < 0 else 2 * size - 1 - i if i >= size else i, 0), size - 1)
    out, row = np.empty_like(field), np.empty((m, deep), np.float32)
    for i in range(n):
        to = out[i]
        for j in range(m):
            for k in range(deep):
                to[j, k] = weights[0] * field[i, j, k]
        for r in range(1, reach + 1):
            a, b, w = field[inside(i - r, n)], field[inside(i + r, n)], weights[r]
            for j in range(m):
                for k in range(deep):
                    to[j, k] += w * (a[j, k] + b[j, k])
    line = np.empty(deep + 2 * reach, np.float32)
    for i in range(n):
        there = out[i]
        for j in range(m):
            to = row[j]
            for k in range(deep):
                to[k] = weights[0] * there[j, k]
            for r in range(1, reach + 1):
                a, b, w = there[inside(j - r, m)], there[inside(j + r, m)], weights[r]
                for k in range(deep):
                    to[k] += w * (a[k] + b[k])
        for j in range(m):
            for k in range(-reach, deep + reach):
                line[k + reach] = row[j, inside(k, deep)]
            to = there[j]
            for k in range(deep):
                to[k] = weights[0] * line[k + reach]
            for r in range(1, reach + 1):
                a, b, w = line[reach - r : reach - r + deep], line[reach + r : reach + r + deep], weights[r]
                for k in range(deep):
                    to[k] += w * (a[k] + b[k])
    return out


def bell(spread):
    """Half of a Gaussian, from its middle out to four times its spread."""
    weights = np.exp(-0.5 * (np.arange(int(4 * spread + 0.5) + 1) / spread) ** 2)
    return (weights / (2 * weights.sum() - weights[0])).astype("f4")


@nb.njit(fastmath=True, cache=True)
def products(soft, on):
    """How the grey changes along the page's two directions and through it, multiplied together in pairs: ss, uu, vv, us, vs."""
    n, m, deep = soft.shape
    out = np.zeros((5, n, m, deep), np.float32)
    for i in range(n):
        a, b = max(i - 1, 0), min(i + 1, n - 1)
        for j in range(m):
            if not on[i, j]:
                continue
            c, d = max(j - 1, 0), min(j + 1, m - 1)
            du, dv = np.float32(1 / max(b - a, 1)), np.float32(1 / max(d - c, 1))
            for k in range(deep):
                e, f = max(k - 1, 0), min(k + 1, deep - 1)
                u, v, s = (soft[b, j, k] - soft[a, j, k]) * du, (soft[i, d, k] - soft[i, c, k]) * dv, (soft[i, j, f] - soft[i, j, e]) / np.float32(f - e)
                out[0, i, j, k], out[1, i, j, k], out[2, i, j, k], out[3, i, j, k], out[4, i, j, k] = s * s, u * u, v * v, u * s, v * s
    return out


@nb.njit(fastmath=True, cache=True)
def leaning(pooled, least):
    """From the pooled products, the rise per node along both directions and how firm it is."""
    ss, uu, vv, us, vs = pooled
    out = np.empty((3,) + ss.shape, np.float32)
    for i in range(ss.shape[0]):
        for j in range(ss.shape[1]):
            for k in range(ss.shape[2]):
                e = ss[i, j, k] + least
                p, q = us[i, j, k] / e, vs[i, j, k] / e
                left = max(uu[i, j, k] + vv[i, j, k] - us[i, j, k] * p - vs[i, j, k] * q, np.float32(0))
                out[0, i, j, k], out[1, i, j, k], out[2, i, j, k] = -p, -q, ss[i, j, k] / (ss[i, j, k] + 4 * left + np.float32(1e-6))
    return out


def slopes(scan, on, spread=2.0):
    """The layers' rise per node along both directions of the page, and how firmly they're laid (0 to 1), at every depth."""
    pooled = products(blurred(scan - scan.mean(-1, keepdims=True), bell(1.0)), on)
    for each in pooled:
        each[:] = blurred(each, bell(spread))
    return leaning(pooled, np.float32(1e-3 * float(pooled[0].mean()) + 1e-6))


@fast
def at_depth(fields, depth, on, half):
    """The slopes and their firmness at each node's own depth."""
    n, m = depth.shape
    out = np.zeros((3, n, m), np.float32)
    for i in range(n):
        for j in range(m):
            if on[i, j]:
                k = min(max(depth[i, j], np.float32(-half)), np.float32(half)) + half
                a = min(int(k), 2 * half - 1)
                f = np.float32(k - a)
                for c in range(3):
                    out[c, i, j] = fields[c, i, j, a] * (1 - f) + fields[c, i, j, a + 1] * f
    return out


@fast
def asked(P, Q, C, tied, depth, hold, most, A, h):
    """What the depths have to answer: each step should match the layers' slope there, weighed by how firm it is, and each traced node is held to nought."""
    n, m = P.shape
    A[:] = 0
    h[:] = 0
    for i in range(n):
        for j in range(m):
            a, b = i + 2, j + 2
            e = depth[i, j] / most
            A[0, a, b] += (tied[i, j] / hold**2) / (1 + e * e) + np.float32(1e-7)
            if i < n - 1:
                w, r = min(C[i, j], C[i + 1, j]) + np.float32(1e-3), (P[i, j] + P[i + 1, j]) / 2
                A[0, a, b] += w; A[0, a + 1, b] += w; A[4, a, b] -= w
                h[a, b] -= w * r; h[a + 1, b] += w * r
            if j < m - 1:
                w, r = min(C[i, j], C[i, j + 1]) + np.float32(1e-3), (Q[i, j] + Q[i, j + 1]) / 2
                A[0, a, b] += w; A[0, a, b + 1] += w; A[1, a, b] -= w
                h[a, b] -= w * r; h[a, b + 1] += w * r


def settled(grey, sheet, normal, on, tied, hold=60.0, half=20, rounds=5, most=10.0, near=0.003):
    """How far each node should move along its normal.

    hold: how far, in nodes, slopes are trusted before the traced depth takes over. tied: the nodes that were traced."""
    fields = slopes(through(grey, sheet, normal, on, half), on)
    n, m = on.shape
    grids, x, A, h = Grids(n, m, smoothing=2), padded(n, m), padded(n, m, 7), padded(n, m)
    depth = x[2:-2, 2:-2]
    for _ in range(rounds):
        P, Q, C = at_depth(fields, depth, on, half)
        asked(P, Q, C, tied, depth, np.float32(hold), np.float32(most), A, h)
        grids.matrix(A)
        grids.solve(h, x, near)
    return depth.astype(float)
