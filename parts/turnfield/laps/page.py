"""Lays a sheet flat with as little stretch as can be, and draws it again on an even grid of the flat page.

The grid's own spacing is all that's looked at: how long each side of a cell is on the sheet, and the angle between them.
Every triangle is turned to fit and the places are moved to suit all of them, over and over: first on coarse grids, whose cells are as
long as the sheet that runs through them, then on the full one."""

import numpy as np
from scipy.ndimage import gaussian_filter

from .plate import Grids, dot, fast, finer, padded, taken

TORN = 0.6  # stretch past which a place of the sheet isn't believed


@fast
def cells(sheet):
    """Each cell's two sides on the sheet and the cosine between them. sheet: n x m x 3."""
    n, m = sheet.shape[:2]
    out = np.empty((3, n - 1, m - 1), np.float32)
    for i in range(n - 1):
        for j in range(m - 1):
            aa = bb = ab = 0.0
            for c in range(3):
                p = (sheet[i + 1, j, c] - sheet[i, j, c] + sheet[i + 1, j + 1, c] - sheet[i, j + 1, c]) / 2
                q = (sheet[i, j + 1, c] - sheet[i, j, c] + sheet[i + 1, j + 1, c] - sheet[i + 1, j, c]) / 2
                aa += p * p; bb += q * q; ab += p * q
            a, b = max(np.sqrt(aa), 1e-3), max(np.sqrt(bb), 1e-3)
            out[0, i, j], out[1, i, j], out[2, i, j] = a, b, min(max(ab / (a * b), -0.95), 0.95)
    return out


@fast
def wider(fine):
    """Cells of twice the size: as long as the two they span, and as slanted as the four in them."""
    n, m = fine.shape[1:]
    N, M = (n + 1) // 2, (m + 1) // 2
    out = np.empty((3, N, M), np.float32)
    for I in range(N):
        for J in range(M):
            i, j, k, l = 2 * I, 2 * J, min(2 * I + 1, n - 1), min(2 * J + 1, m - 1)
            for c, by in ((0, 0.5), (1, 0.5), (2, 0.25)):
                out[c, I, J] = by * (fine[c, i, j] + fine[c, i, l] + fine[c, k, j] + fine[c, k, l])
    return out


@fast
def shapes(cell):
    """The two triangles of each cell laid flat: the second and third corner from the first, and the weight of each side."""
    n, m = cell.shape[1:]
    out = np.empty((n, m, 2, 7), np.float32)
    for i in range(n):
        for j in range(m):
            a, b, c = cell[0, i, j], cell[1, i, j], cell[2, i, j]
            x, y = b * c, b * np.sqrt(1 - c * c)  # the side along j, where the one along i is (a, 0)
            for t in range(2):
                px, py, qx, qy = (a, np.float32(0), a + x, y) if t == 0 else (a + x, y, x, y)
                area = abs(px * qy - py * qx)
                cot0, cot1, cot2 = px * qx + py * qy, px * (px - qx) + py * (py - qy), qx * (qx - px) + qy * (qy - py)
                held = lambda cot: min(max(cot / max(area, 1e-9), 0.02), 20) / 2
                w = out[i, j, t]
                w[0], w[1], w[2], w[3], w[4], w[5], w[6] = px, py, qx, qy, held(cot2), held(cot0), held(cot1)  # sides first-second, second-third, third-first
    return out


@fast
def tied(shape):
    """The matrix that ties neighbours together, with the first corner held where it is."""
    n, m = shape.shape[0] + 1, shape.shape[1] + 1
    A = np.zeros((7, n + 4, m + 4), np.float32)
    for i in range(n - 1):
        for j in range(m - 1):
            a, b = i + 2, j + 2
            w, v = shape[i, j, 0, 4:], shape[i, j, 1, 4:]
            down, slant, along, low, far = w[0], w[2] + v[0], v[2], w[1], v[1]  # 00-10, 00-11, 00-01, 10-11, 01-11
            A[4, a, b] -= down; A[5, a, b] -= slant; A[1, a, b] -= along; A[1, a + 1, b] -= low; A[4, a, b + 1] -= far
            A[0, a, b] += down + slant + along
            A[0, a + 1, b] += down + low
            A[0, a, b + 1] += along + far
            A[0, a + 1, b + 1] += slant + low + far
    A[0, 2, 2] += 1
    return A


@fast
def pulls(shape, u, v, f, g):
    """What would move each node to where its triangles, each turned to fit the places u, v, want it: less what holds it now. Returns the misfit."""
    n, m = shape.shape[:2]
    f[:] = 0
    g[:] = 0
    total = 0.0
    for i in range(n):
        a = i + 2
        for j in range(m):
            b = j + 2
            for t in range(2):
                k, l, p, q = (a + 1, b, a + 1, b + 1) if t == 0 else (a + 1, b + 1, a, b + 1)
                s = shape[i, j, t]
                px, py, qx, qy, w0, w1, w2 = s[0], s[1], s[2], s[3], s[4], s[5], s[6]
                Px, Py, Qx, Qy = u[k, l] - u[a, b], v[k, l] - v[a, b], u[p, q] - u[a, b], v[p, q] - v[a, b]
                rx, ry, Rx, Ry = qx - px, qy - py, Qx - Px, Qy - Py
                c = w0 * (px * Px + py * Py) + w1 * (rx * Rx + ry * Ry) + w2 * (qx * Qx + qy * Qy)
                d = w0 * (px * Py - py * Px) + w1 * (rx * Ry - ry * Rx) + w2 * (qx * Qy - qy * Qx)
                e = 1 / max(np.sqrt(c * c + d * d), np.float32(1e-9))
                c *= e
                d *= e
                x0, y0 = w0 * (c * px - d * py - Px), w0 * (d * px + c * py - Py)
                x1, y1 = w1 * (c * rx - d * ry - Rx), w1 * (d * rx + c * ry - Ry)
                x2, y2 = w2 * (c * qx - d * qy - Qx), w2 * (d * qx + c * qy - Qy)
                total += x0 * x0 / w0 + y0 * y0 / w0 + x1 * x1 / w1 + y1 * y1 / w1 + x2 * x2 / w2 + y2 * y2 / w2
                f[k, l] += x0 - x1; g[k, l] += y0 - y1
                f[p, q] += x1 + x2; g[p, q] += y1 + y2
                f[a, b] -= x0 + x2; g[a, b] -= y0 + y2
    return total


def settle(shape, u, v, rounds, near, say=None):
    """Moves the places (u, v) until every triangle is as near its own shape as the others let it be.

    The pull on each node, eased through the grids, says which way to go. Each step also keeps some of the last, and goes as far as is sure to help."""
    n, m = shape.shape[0] + 1, shape.shape[1] + 1
    grids = Grids(n, m, smoothing=2)
    grids.matrix(tied(shape))
    z, b = grids.at[0][:2]
    f, g, p, q, w = (padded(n, m) for _ in range(5))
    last_f, last_g, old = f.copy(), g.copy(), 0.0
    for k in range(rounds):
        misfit = pulls(shape, u, v, f, g)
        ways = []
        for pull in (f, g):
            b[:] = pull
            grids.cycle()
            ways.append(z.copy())
        now = dot(f, ways[0]) + dot(g, ways[1])
        keep = max(0.0, (now - dot(last_f, ways[0]) - dot(last_g, ways[1])) / old) if k else 0.0
        old = now
        last_f[:], last_g[:] = f, g
        gain = across = 0.0
        for way, step, pull in zip(ways, (p, q), (f, g)):
            step *= np.float32(keep)
            step += way
            w[:] = 0
            taken(grids.A[0], step, w, False)
            gain, across = gain + dot(step, pull), across - dot(step, w)
        go = np.float32(gain / max(across, 1e-12))
        u += go * p
        v += go * q
        if say is not None:
            say.append((misfit, float(go) * max(abs(p).max(), abs(q).max())))
        if go * max(abs(p).max(), abs(q).max()) < near:
            break
    return u, v


def flattened(cell, rounds=(60, 12, 6), near=0.02, say=None):
    """The flat place of every node of a grid with these cells."""
    levels = [cell]
    while len(levels) < len(rounds) and min(levels[-1].shape[1:]) > 12:
        levels.append(wider(levels[-1]))
    n, m = (size + 1 for size in levels[-1].shape[1:])
    u, v = padded(n, m), padded(n, m)
    u[2:-2, 2:-2] = np.r_[0, np.cumsum(np.median(levels[-1][0], 1))][:, None]
    v[2:-2, 2:-2] = np.r_[0, np.cumsum(np.median(levels[-1][1], 0))][None]
    for level, most in zip(levels[::-1], rounds[len(rounds) - len(levels):]):
        size = [s + 1 for s in level.shape[1:]]
        if u.shape != (size[0] + 4, size[1] + 4):
            u, v = (finer(t, 0, 0, *size) for t in (u, v))
        told = None if say is None else []
        settle(shapes(level), u, v, most, near, told)
        if say is not None:
            say.append(told)
    return np.stack([u[2:-2, 2:-2], v[2:-2, 2:-2]], -1).astype(float)


def laid_out(sheet):
    """Flat places of the sheet's nodes, each node's stretch, and where the sheet is torn or folded over."""
    n, m = sheet.shape[:2]
    sheet = gaussian_filter(sheet, (1.0, 1.0, 0), mode="nearest")
    flat = flattened(cells(sheet))
    a, b = np.diff(sheet, axis=0)[:, :-1], np.diff(sheet, axis=1)[:-1]
    p, q = np.diff(flat, axis=0)[:, :-1], np.diff(flat, axis=1)[:-1]
    length = np.linalg.norm(a, axis=-1)
    h = (b * a).sum(-1) / length
    y = np.maximum(np.sqrt(np.maximum((b * b).sum(-1) - h * h, 0)), 1e-9)
    F0 = p / length[..., None]
    F1 = (q - h[..., None] * F0) / y[..., None]
    whole, det = (F0**2).sum(-1) + (F1**2).sum(-1), F0[..., 0] * F1[..., 1] - F0[..., 1] * F1[..., 0]
    plus, less = np.sqrt(np.maximum(whole + 2 * det, 0)), np.sqrt(np.maximum(whole - 2 * det, 0))
    most, least = (plus + less) / 2, abs(plus - less) / 2
    stretch, torn = np.zeros((n, m)), np.zeros((n, m), bool)
    stretch[:-1, :-1] = np.maximum(most, 1 / np.maximum(least, 1e-9)) - 1
    torn[:-1, :-1] = (stretch[:-1, :-1] > TORN) | (det * np.sign(np.median(det)) < 0)
    return flat, stretch, torn


def upright(flat):
    """The page turned so that height runs up the rows and the winding runs along them."""
    n, m = flat.shape[:2]
    centred = flat.reshape(-1, 2) - flat.reshape(-1, 2).mean(0)
    up = (flat[:, -1] - flat[:, 0]).mean(0)
    up /= np.linalg.norm(up)
    side = np.array([up[1], -up[0]])
    side *= np.sign(side @ (flat[-1] - flat[0]).mean(0))
    return np.stack([centred @ side, centred @ up], -1).reshape(n, m, 2)


@fast
def filled(values, last, x, y, rows, columns):
    """Values on the sheet's grid drawn at whole places (row, column) of a page, given where each node lies on it. Not a number elsewhere.

    Where the page would have two, the one with less in its value `last` is kept."""
    n, m, deep = values.shape
    out = np.full((rows, columns, deep), np.nan, np.float32)
    for i in range(n - 1):
        for j in range(m - 1):
            for t in range(2):
                k, l, p, q = (i + 1, j, i + 1, j + 1) if t == 0 else (i + 1, j + 1, i, j + 1)
                ax, ay = x[i, j], y[i, j]
                bx, by, cx, cy = x[k, l] - ax, y[k, l] - ay, x[p, q] - ax, y[p, q] - ay
                area = bx * cy - by * cx
                if abs(area) < 1e-9:
                    continue
                low, high = max(int(np.ceil(ay + min(by, cy, 0.0) - 1e-6)), 0), min(int(np.floor(ay + max(by, cy, 0.0) + 1e-6)), rows - 1)
                left, right = max(int(np.ceil(ax + min(bx, cx, 0.0) - 1e-6)), 0), min(int(np.floor(ax + max(bx, cx, 0.0) + 1e-6)), columns - 1)
                for r in range(low, high + 1):
                    for c in range(left, right + 1):
                        dx, dy = c - ax, r - ay
                        u, v = (dx * cy - dy * cx) / area, (bx * dy - by * dx) / area
                        if u < -1e-6 or v < -1e-6 or u + v > 1 + 1e-6:
                            continue
                        w = 1 - u - v
                        far = w * values[i, j, last] + u * values[k, l, last] + v * values[p, q, last]
                        if out[r, c, last] <= far:
                            continue
                        for d in range(deep):
                            out[r, c, d] = w * values[i, j, d] + u * values[k, l, d] + v * values[p, q, d]
    return out


def on_the_page(values, flat, step, last=3):
    """Values on the sheet's grid (n x m x any) drawn at even places of the flat page, `step` apart. Not a number off the sheet."""
    lo, hi = flat.min((0, 1)), flat.max((0, 1))
    columns, rows = (len(np.arange(a, b, step)) for a, b in zip(lo, hi))
    x, y = np.moveaxis((flat - lo) / step, -1, 0)
    return filled(np.ascontiguousarray(values, float), last, np.ascontiguousarray(x), np.ascontiguousarray(y), rows, columns)
