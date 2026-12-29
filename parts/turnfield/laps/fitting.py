"""One smooth sheet through the numbered points of a lap, measured from a sheet that's nearly right."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter

from .plate import fast, fitted


def bands(m, band, shared):
    """(start, end, weight) covering 0 to m. Weights ramp over what neighbours share, and add to one."""
    if m <= band:
        return [(0, m, np.ones(m))]
    k = int(np.ceil((m - shared) / (band - shared)))
    starts = np.round(np.linspace(0, m - band, k)).astype(int)
    out = []
    for i, a in enumerate(starts):
        x, weight = np.arange(a, a + band), np.ones(band)
        if i:
            weight = np.minimum(weight, (x - a + 0.5) / (starts[i - 1] + band - a))
        if i < k - 1:
            weight = np.minimum(weight, (a + band - x - 0.5) / (a + band - starts[i + 1]))
        out.append((a, a + band, weight.clip(1e-3, 1)))
    return out


@fast
def placed(base, normal, points, a, b, reach):
    """Each point's place on the grid `base` and how far off it lies along the normal there, looking from the place (a, b) it was thought to be at.

    From there it goes to whichever node nearby is nearer, until none is. Not a number for a point over `reach` from the sheet, or past its edge."""
    n, m = base.shape[:2]
    A, B, off = np.empty(len(points)), np.empty(len(points)), np.empty(len(points))
    for p in range(len(points)):
        x, y, z = points[p]
        i, j = min(max(int(a[p] + 0.5), 0), n - 1), min(max(int(b[p] + 0.5), 0), m - 1)
        A[p] = B[p] = off[p] = np.nan
        best, size = (base[i, j, 0] - x) ** 2 + (base[i, j, 1] - y) ** 2 + (base[i, j, 2] - z) ** 2, 4
        while size:
            to_i, to_j = i, j
            for k in range(max(i - size, 0), min(i + size, n - 1) + 1, size):
                for l in range(max(j - size, 0), min(j + size, m - 1) + 1, size):
                    far = (base[k, l, 0] - x) ** 2 + (base[k, l, 1] - y) ** 2 + (base[k, l, 2] - z) ** 2
                    if far < best:
                        best, to_i, to_j = far, k, l
            if to_i == i and to_j == j:
                size //= 2
            i, j = to_i, to_j
        if best > (reach + 10) ** 2:
            continue
        i0, i1, j0, j1 = max(i - 1, 0), min(i + 1, n - 1), max(j - 1, 0), min(j + 1, m - 1)
        uu = vv = uv = pu = pv = 0.0
        for c, at in ((0, x), (1, y), (2, z)):
            u, v, d = (base[i1, j, c] - base[i0, j, c]) / (i1 - i0), (base[i, j1, c] - base[i, j0, c]) / (j1 - j0), at - base[i, j, c]
            uu += u * u; vv += v * v; uv += u * v; pu += d * u; pv += d * v
        q = uu * vv - uv * uv
        s, t = i + (pu * vv - pv * uv) / q, j + (pv * uu - pu * uv) / q
        if not (0 <= s <= n - 1 and 0 <= t <= m - 1):
            continue
        k, l = min(int(s), n - 2), min(int(t), m - 2)
        f, g = s - k, t - l
        w0, w1, w2, w3, high = (1 - f) * (1 - g), (1 - f) * g, f * (1 - g), f * g, 0.0
        for c, at in ((0, x), (1, y), (2, z)):
            here = w0 * base[k, l, c] + w1 * base[k, l + 1, c] + w2 * base[k + 1, l, c] + w3 * base[k + 1, l + 1, c]
            high += (at - here) * (w0 * normal[k, l, c] + w1 * normal[k, l + 1, c] + w2 * normal[k + 1, l, c] + w3 * normal[k + 1, l + 1, c])
        A[p], B[p] = s, t
        if abs(high) < reach:
            off[p] = high
    return A, B, off


def refitted(sheet, points, a, b, stiff, skip=None, step=10.0, reach=30.0, soften=(1, 0.5)):
    """Fits again, measuring each point from the sheet itself and not from the axis, so steep places count like any other.

    a, b: about where each point is on the sheet given, in grid units. Returns the sheet on a grid even in arc length,
    the place of each point on it, how far each lies from the new sheet, and which were near enough to count."""
    soft = gaussian_filter(sheet, (*soften, 0), mode="nearest")
    arc = np.r_[0, np.cumsum(np.median(np.linalg.norm(np.diff(soft, axis=0), axis=-1), 1))]
    n, m = int(arc[-1] / step) + 1, sheet.shape[1]
    places, before = np.linspace(0, arc[-1], n), np.arange(len(arc))
    nodes = np.meshgrid(np.interp(places, arc, before), np.arange(m), indexing="ij")
    base = np.stack([map_coordinates(soft[..., c], nodes, order=1) for c in range(3)], -1)
    base = gaussian_filter(base, (*soften, 0), mode="nearest")
    normal = np.cross(np.gradient(base, axis=0), np.gradient(base, axis=1))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    a = np.interp(np.nan_to_num(a, nan=0.0), before, arc) / arc[-1] * (n - 1)
    a, b, height = placed(base, normal, points, a, b, reach)
    near = np.isfinite(height)
    use = near if skip is None else near & ~skip
    lift = fitted(a[use], b[use], height[use], n, m, stiff)
    on = np.isfinite(a)
    off = np.full(len(points), np.nan)
    off[on] = map_coordinates(lift, [a[on], b[on]], order=1, mode="nearest") - height[on]
    return base + lift[..., None] * normal, a, b, off, near


def innermost(depth, a, b, n, m, tile=2, deep=24, bin=2, enough=0.1, ply=4.0):
    """Which points lie on the innermost ply of a sheet whose plies have come apart, the one that was written on.

    depth: how far inwards of the sheet each point lies, not a number where it doesn't count. A ply holds at least `enough`
    of the points that the fullest one there does, counted over three tiles each way."""
    use = np.flatnonzero(np.abs(depth) < deep)
    size, bins = (n // tile + 1, m // tile + 1), 2 * deep // bin
    i, j, k = (a[use] / tile).astype(int), (b[use] / tile).astype(int), ((depth[use] + deep) / bin).astype(int).clip(0, bins - 1)
    count = np.bincount(np.ravel_multi_index((i, j, k), (*size, bins)), minlength=size[0] * size[1] * bins).reshape(*size, bins).astype("f4")
    count = uniform_filter(count, 3, mode="constant")
    held = count >= enough * count.max(2, keepdims=True)
    first = bins - 1 - held[..., ::-1].argmax(2)
    behind = np.clip(first[..., None] - np.arange(4), 0, bins - 1)
    best = first - np.take_along_axis(count, behind, 2).argmax(2)
    middle = (best + 0.5) * bin - deep
    out = np.zeros(len(depth), bool)
    out[use] = np.abs(depth[use] - middle[i, j]) < ply
    return out
