"""Papyrus points on the graphics card: the same sums as `layers` in patches.py and trace.cpp, so nearly the same points.

It rounds differently, so a point in ten thousand or so moves. Never mix its patches with links, labels or numbers made from the processor's.
Written in NVIDIA Warp (pip install warp-lang), which compiles these for the card the first time they run and needs no compiler."""
import math

import numpy as np
import warp as wp

wp.config.quiet = True
OFF, LEAST = 0.18, 0.12  # as in laps/tracing.py
BY = 3  # voxels from a traced point that count as traced
nine, pair, six = wp.types.vector(9, wp.float32), wp.vec2f, wp.types.vector(6, wp.float32)


def bell(sigma, slope=False):
    k = np.arange(-4, 5)
    g = np.exp(-0.5 * (k / sigma) ** 2)
    g /= g.sum()
    return nine(*(k * g / (k * k * g).sum() if slope else g))


@wp.func
def grey(scan: wp.array3d(dtype=wp.uint8), z: int, y: int, x: int, air: float):
    v = scan[wp.clamp(z, 0, scan.shape[0] - 1), y, x]
    return wp.where(v == wp.uint8(0), air, float(v))


@wp.kernel(enable_backward=False)
def sloped_z(scan: wp.array3d(dtype=wp.uint8), air: float, g: nine, d: nine, out: wp.array3d(dtype=pair)):
    z, y, x = wp.tid()
    a, b = float(0.0), float(0.0)
    for i in range(9):
        v = grey(scan, z + i - 4, y, x, air)
        a += g[i] * v
        b += d[i] * v
    out[z, y, x] = pair(a, b)


@wp.kernel(enable_backward=False)
def sloped_y(got: wp.array3d(dtype=pair), g: nine, d: nine, out: wp.array3d(dtype=wp.vec3f)):
    z, y, x = wp.tid()
    a, b, c = float(0.0), float(0.0), float(0.0)
    for i in range(9):
        v = got[z, wp.clamp(y + i - 4, 0, got.shape[1] - 1), x]
        a += g[i] * v[1]
        b += d[i] * v[0]
        c += g[i] * v[0]
    out[z, y, x] = wp.vec3f(a, b, c)


@wp.func
def slope(got: wp.array3d(dtype=wp.vec3f), z: int, y: int, x: int, g: nine, d: nine):
    a, b, c = float(0.0), float(0.0), float(0.0)
    for i in range(9):
        v = got[z, y, wp.clamp(x + i - 4, 0, got.shape[2] - 1)]
        a += g[i] * v[0]
        b += g[i] * v[1]
        c += d[i] * v[2]
    return wp.vec3f(a, b, c)


@wp.kernel(enable_backward=False)
def tensors(scan: wp.array3d(dtype=wp.uint8), got: wp.array3d(dtype=wp.vec3f), g: nine, d: nine, out: wp.array3d(dtype=six)):
    """Products of the slopes, over a cell of 4 voxels a side."""
    cz, cy, cx = wp.tid()
    s = six()
    for i in range(64):
        z, y, x = 4 * cz + i // 16, 4 * cy + i // 4 % 4, 4 * cx + i % 4
        if scan[z, y, x] != wp.uint8(0):
            v = slope(got, z, y, x, g, d)
            s += six(v[0] * v[0], v[1] * v[1], v[2] * v[2], v[0] * v[1], v[0] * v[2], v[1] * v[2])
    out[cz, cy, cx] = s / 64.0


@wp.kernel(enable_backward=False)
def smooth(x: wp.array3d(dtype=six), w: wp.array(dtype=float), axis: int, out: wp.array3d(dtype=six)):
    """Mirrored at the ends."""
    a, b, c = wp.tid()
    at = wp.vec3i(a, b, c)
    r, n, s = w.shape[0] // 2, x.shape[axis], six()
    for i in range(w.shape[0]):
        k = at[axis] + i - r
        while k < 0 or k >= n:
            k = wp.where(k < 0, -k - 1, 2 * n - 1 - k)
        there = wp.vec3i(a, b, c)
        there[axis] = k
        s += w[i] * x[there[0], there[1], there[2]]
    out[a, b, c] = s


@wp.kernel(enable_backward=False)
def faced(J: wp.array3d(dtype=six), out: wp.array3d(dtype=wp.vec3f)):
    z, y, x = wp.tid()
    j = J[z, y, x]
    if j[0] + j[1] + j[2] < 1.0:
        out[z, y, x] = wp.vec3f(0.0, 0.0, 1.0)
        return
    a = 0.5 * wp.atan2(2.0 * j[5], j[2] - j[1])
    u = wp.vec3f(0.02, wp.sin(a), wp.cos(a))
    for r in range(12):
        v = wp.vec3f(j[0] * u[0] + j[3] * u[1] + j[4] * u[2], j[3] * u[0] + j[1] * u[1] + j[5] * u[2], j[4] * u[0] + j[5] * u[1] + j[2] * u[2])
        u = v / (wp.length(v) + 1e-20)
    out[z, y, x] = u


@wp.func
def cell(n: wp.array3d(dtype=wp.vec3f), z: int, y: int, x: int):
    return n[wp.min(z // 4, n.shape[0] - 1), wp.min(y // 4, n.shape[1] - 1), wp.min(x // 4, n.shape[2] - 1)]


@wp.func
def up(m: wp.vec3f):
    s = 1.0 / wp.sqrt(1.0 - m[0] * m[0] + 1e-6)
    return wp.vec3f((1.0 - m[0] * m[0]) * s, -m[0] * m[1] * s, -m[0] * m[2] * s)


@wp.func
def around(m: wp.vec3f):
    a = up(m)
    return wp.vec3f(0.0, m[2] * a[0] - m[0] * a[2], m[0] * a[1] - m[1] * a[0])


@wp.kernel(enable_backward=False)
def energies(scan: wp.array3d(dtype=wp.uint8), got: wp.array3d(dtype=wp.vec3f), n: wp.array3d(dtype=wp.vec3f), floor: int, g: nine, d: nine, out: wp.array3d(dtype=pair)):
    """How much the grey changes up the sheet, and round it, at every papyrus voxel."""
    z, y, x = wp.tid()
    if int(scan[z, y, x]) <= floor:
        out[z, y, x] = pair(0.0, 0.0)
        return
    v, m = slope(got, z, y, x, g, d), cell(n, z, y, x)
    a, b = wp.dot(v, up(m)), wp.dot(v, around(m))
    out[z, y, x] = pair(a * a, b * b)


@wp.func
def pooled(e: wp.array3d(dtype=pair), way: wp.vec3f, w: nine, z: int, y: int, x: int):
    """Along the sheet, 12 voxels each way, every third voxel."""
    s = pair(0.0, 0.0)
    for i in range(9):
        t = 3.0 * float(i - 4)
        s += w[i] * e[wp.clamp(z + int(wp.rint(t * way[0])), 0, e.shape[0] - 1), wp.clamp(y + int(wp.rint(t * way[1])), 0, e.shape[1] - 1), wp.clamp(x + int(wp.rint(t * way[2])), 0, e.shape[2] - 1)]
    return s


@wp.kernel(enable_backward=False)
def pooled_up(scan: wp.array3d(dtype=wp.uint8), e: wp.array3d(dtype=pair), n: wp.array3d(dtype=wp.vec3f), floor: int, w: nine, out: wp.array3d(dtype=pair)):
    z, y, x = wp.tid()
    out[z, y, x] = pair(0.0, 0.0)
    if int(scan[z, y, x]) > floor:
        out[z, y, x] = pooled(e, up(cell(n, z, y, x)), w, z, y, x)


@wp.kernel(enable_backward=False)
def running(scan: wp.array3d(dtype=wp.uint8), e: wp.array3d(dtype=pair), n: wp.array3d(dtype=wp.vec3f), floor: int, w: nine, out: wp.array3d(dtype=wp.int8)):
    """Which way the fibres run: 127 round the roll, -127 up it."""
    z, y, x = wp.tid()
    out[z, y, x] = wp.int8(0)
    if int(scan[z, y, x]) > floor:
        s = pooled(e, around(cell(n, z, y, x)), w, z, y, x)
        out[z, y, x] = wp.int8(wp.rint(127.0 * (s[0] - s[1]) / (s[0] + s[1] + 1e-3)))


@wp.kernel(enable_backward=False)
def blur_z(q: wp.array3d(dtype=wp.int8), g: nine, out: wp.array3d(dtype=pair)):
    """The map itself, and where it says anything, side by side: one pass serves both layers of fibres."""
    z, y, x = wp.tid()
    s = pair(0.0, 0.0)
    for i in range(9):
        v = int(q[wp.clamp(z + i - 4, 0, q.shape[0] - 1), y, x])
        s += g[i] * pair(float(v) / 127.0, wp.where(v != 0, 1.0, 0.0))
    out[z, y, x] = s


@wp.kernel(enable_backward=False)
def blur_y(q: wp.array3d(dtype=pair), g: nine, out: wp.array3d(dtype=pair)):
    z, y, x = wp.tid()
    s = pair(0.0, 0.0)
    for i in range(9):
        s += g[i] * q[z, wp.clamp(y + i - 4, 0, q.shape[1] - 1), x]
    out[z, y, x] = s


@wp.kernel(enable_backward=False)
def blur_x(q: wp.array3d(dtype=pair), g: nine, off: float, out: wp.array3d(dtype=pair)):
    """Strength of the layer that runs round, and of the one that runs up."""
    z, y, x = wp.tid()
    s = pair(0.0, 0.0)
    for i in range(9):
        s += g[i] * q[z, y, wp.clamp(x + i - 4, 0, q.shape[2] - 1)]
    out[z, y, x] = pair(off * s[1] + s[0], off * s[1] - s[0])


@wp.func
def between(f: wp.array3d(dtype=pair), z: int, y: int, x: int, p: wp.vec3f, which: int):
    low = wp.vec3f(wp.floor(p[0]), wp.floor(p[1]), wp.floor(p[2]))
    r, a, b, c = p - low, z + int(low[0]), y + int(low[1]), x + int(low[2])
    s = float(0.0)
    for i in range(8):
        u, v, w = i // 4, i // 2 % 2, i % 2
        s += wp.where(u == 1, r[0], 1.0 - r[0]) * wp.where(v == 1, r[1], 1.0 - r[1]) * wp.where(w == 1, r[2], 1.0 - r[2]) * f[a + u, b + v, c + w][which]
    return s


@wp.kernel(enable_backward=False)
def crests(f: wp.array3d(dtype=pair), n: wp.array3d(dtype=wp.vec3f), which: int, least: float, writing: int, best: wp.array(dtype=float), points: wp.array2d(dtype=float)):
    """The crest of a map of strength, at most a point for each cell of 4 voxels and side. Run twice: the first finds how strong the best is, the second writes it down."""
    cz, cy, cx = wp.tid()
    Z, Y, X = f.shape[0], f.shape[1], f.shape[2]
    m = cell(n, 4 * cz, 4 * cy, 4 * cx)
    top = pair(-1.0, -1.0)
    for i in range(64):
        z, y, x = 4 * cz + i // 16, 4 * cy + i // 4 % 4, 4 * cx + i % 4
        if z < 2 or z >= Z - 2 or y < 3 or y >= Y - 3 or x < 3 or x >= X - 3:
            continue
        here = f[z, y, x][which]
        if here < least:
            continue
        half = wp.where((float((z + 2) % 4) - 1.5) * m[0] + (float(y % 4) - 1.5) * m[1] + (float(x % 4) - 1.5) * m[2] > 0.0, 1, 0)
        if here <= top[half]:
            continue
        before = between(f, z, y, x, -1.5 * m, which)
        if before > here:
            continue
        after = between(f, z, y, x, 1.5 * m, which)
        if after > here:
            continue
        bend = before + after - 2.0 * here
        o = wp.where(bend > -1e-6, 0.0, 0.5 * (before - after) / bend * 1.5)
        if wp.abs(o) > 0.8:
            continue
        top[half] = here
        depth = float(z) + o * m[0]
        layer = wp.clamp(int(wp.floor(depth / 4.0)), z // 32 * 8, z // 32 * 8 + 7)  # a point may lie a layer away from its voxel
        slot = ((layer * n.shape[1] + cy) * n.shape[2] + cx) * 2 + half
        if writing == 0:
            wp.atomic_max(best, slot, here)
        elif best[slot] == here:
            points[slot, 0] = float(x) + o * m[2]
            points[slot, 1] = float(y) + o * m[1]
            points[slot, 2] = depth
            points[slot, 3] = m[2]
            points[slot, 4] = m[1]
            points[slot, 5] = m[0]
            points[slot, 6] = here


@wp.kernel(enable_backward=False)
def papyrus_left(scan: wp.array3d(dtype=wp.uint8), floor: int, out: wp.array3d(dtype=wp.int8)):
    z, y, x = wp.tid()
    out[z, y, x] = wp.where(int(scan[z, y, x]) > floor, wp.int8(127), wp.int8(0))


@wp.kernel(enable_backward=False)
def taken(points: wp.array2d(dtype=float), best: wp.array(dtype=float), by: int, out: wp.array3d(dtype=wp.int8)):
    i, a, b = wp.tid()
    if best[i] < 0.0:
        return
    z, y = int(wp.rint(points[i, 2])) + a - by, int(wp.rint(points[i, 1])) + b - by
    x = int(wp.rint(points[i, 0]))
    if z < 0 or y < 0 or z >= out.shape[0] or y >= out.shape[1]:
        return
    for k in range(wp.max(x - by, 0), wp.min(x + by + 1, out.shape[2])):
        out[z, y, k] = wp.int8(0)


class Card:
    """Keeps its memory between tiles of one size."""

    def __init__(self, device="cuda:0"):
        wp.init()
        self.device, self.kept, self.shape = device, {}, None

    def room(self, name, shape, dtype):
        key = (name, dtype)
        size = math.prod(shape)
        flat = self.kept.get(key)
        if flat is None or flat.size < size:
            flat = self.kept[key] = wp.empty(size, dtype=dtype, device=self.device)
        return flat[:size].reshape(shape)

    def run(self, kernel, dim, takes, gives):
        wp.launch(kernel, dim=dim, inputs=[*takes, *gives], device=self.device)

    def sloped(self, scan, air, sigma):
        g, d, shape = bell(sigma), bell(sigma, True), scan.shape
        one, two = self.room("two", shape, pair), self.room("three", shape, wp.vec3f)
        self.run(sloped_z, shape, [scan, air, g, d], [one])
        self.run(sloped_y, shape, [one, g, d], [two])
        return two, g, d

    def crest(self, f, n, which):
        cells = n.shape
        slots = math.prod(cells) * 2
        best, points = self.room(f"best{which}", (slots,), wp.float32), self.room(f"points{which}", (slots, 7), wp.float32)
        best.fill_(-1.0)
        for writing in (0, 1):
            self.run(crests, cells, [f, n, which, LEAST, writing], [best, points])
        return points, best

    def layers(self, scan, air, papyrus):
        """Points of the three kinds, as patches.layers gives them."""
        floor, shape = round(air + (papyrus - air) / 3), scan.shape
        if not (scan > floor).any():
            return [np.zeros((0, 7), "f4")] * 3
        cells = tuple(n // 4 for n in shape)
        scan = wp.array(np.ascontiguousarray(scan), dtype=wp.uint8, device=self.device)
        got, g, d = self.sloped(scan, air, 1.2)
        J, other, n = self.room("J", cells, six), self.room("K", cells, six), self.room("n", cells, wp.vec3f)
        self.run(tensors, cells, [scan, got, g, d], [J])
        for axis, sigma in enumerate((1.5, 0.8, 0.8)):
            r = int(3 * sigma + 0.5)
            w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
            self.run(smooth, cells, [J, wp.array(w / w.sum(), dtype=float, device=self.device), axis], [other])
            J, other = other, J
        self.run(faced, cells, [J], [n])
        got, g, d = self.sloped(scan, air, 0.8)
        one, two, q = self.room("one", shape, pair), self.room("two", shape, pair), self.room("q", shape, wp.int8)
        self.run(energies, shape, [scan, got, n, floor, g, d], [one])
        w = nine(*np.exp(-2 * (3.0 * np.arange(-4, 5)) ** 2 / 144))
        self.run(pooled_up, shape, [scan, one, n, floor, w], [two])
        self.run(running, shape, [scan, two, n, floor, w], [q])
        f = self.blurred(q)
        found = [self.crest(f, n, which) for which in (0, 1)]
        self.run(papyrus_left, shape, [scan, floor], [q])
        for points, best in found:
            self.run(taken, (len(best), 2 * BY + 1, 2 * BY + 1), [points, best, BY], [q])
        given = [self.given(*v) for v in found]
        return [*given, self.given(*self.crest(self.blurred(q), n, 0))]

    def blurred(self, q):
        one, two, g = self.room("one", q.shape, pair), self.room("two", q.shape, pair), bell(1.2)
        self.run(blur_z, q.shape, [q, g], [one])
        self.run(blur_y, q.shape, [one, g], [two])
        self.run(blur_x, q.shape, [two, g, OFF], [one])
        return one

    def given(self, points, best):
        """The slots that hold a point, back in ordinary memory."""
        import torch

        wp.synchronize_device(self.device)  # torch has a queue of its own on the card, and wouldn't wait for this one
        on = (wp.to_torch(best) >= 0).nonzero()[:, 0]
        return wp.to_torch(points).index_select(0, on).cpu().numpy() if len(on) else np.zeros((0, 7), "f4")
