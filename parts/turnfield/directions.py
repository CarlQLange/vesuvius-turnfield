"""Which way is across the sheets, every 4 voxels, from how brightness changes. No network."""

import os
import numba as nb
import numpy as np
from scipy.ndimage import gaussian_filter

from .scan import Scan

CELL, TILE, R, LOT, MARGIN = 4, 64, 4, 128, 32
WIDE = TILE + 2 * R
WIDTH, SMOOTH = 1.2, (1.5, 0.8, 0.8)


def air_in(planes):
    """About how bright the air between sheets is."""
    return float(np.percentile(planes[planes > 0][::1000], 20)) if planes.any() else 0.0


def lines():
    """A Gaussian and its derivative, 9 voxels long."""
    t = np.arange(-R, R + 1)
    g = np.exp(-(t**2) / (2 * WIDTH**2))
    g /= g.sum()
    return g.astype("f4"), (t * g / (t * t * g).sum()).astype("f4")


@nb.njit(fastmath=True)
def along(a, line, axis):
    """Correlate with a line, along one axis, losing R at both ends of it."""
    size = list(a.shape)
    size[axis] -= 2 * R
    out = np.zeros((size[0], size[1], size[2]), np.float32)
    dz, dy, dx = int(axis == 0), int(axis == 1), int(axis == 2)
    for i in range(2 * R + 1):
        w = line[i]
        for z in range(size[0]):
            for y in range(size[1]):
                for x in range(size[2]):
                    out[z, y, x] += w * a[z + i * dz, y + i * dy, x + i * dx]
    return out


@nb.njit(parallel=True, fastmath=True)
def products(scan, air, g, d):
    """Products of the slopes, summed over papyrus in every cell: zz, yy, xx, zy, zx, yx. Emptiness is filled with air."""
    Z, Y, X = scan.shape
    out = np.zeros((6, Z // CELL, Y // CELL, X // CELL), np.float32)
    tiles = [(z, y, x) for z in range(0, Z, TILE) for y in range(0, Y, TILE) for x in range(0, X, TILE)]
    for n in nb.prange(len(tiles)):
        tz, ty, tx = tiles[n]
        a = np.full((WIDE, WIDE, WIDE), np.float32(air))
        some = False
        for z in range(WIDE):
            zz = min(max(tz + z - R, 0), Z - 1)
            for y in range(max(R - ty, 0), min(WIDE, Y - ty + R)):
                left, right = max(R - tx, 0), min(WIDE, X - tx + R)
                row, into = scan[zz, ty + y - R, tx + left - R : tx + right - R], a[z, y, left:right]
                most = 0
                for x in range(len(row)):
                    into[x] = row[x] if row[x] else np.float32(air)
                    most |= row[x]
                some |= most > 0
        if not some:
            continue
        flat, steep = along(a, g, 0), along(a, d, 0)
        dz, dy, dx = along(along(steep, g, 1), g, 2), along(along(flat, d, 1), g, 2), along(along(flat, g, 1), d, 2)
        wide = min(TILE, X // CELL * CELL - tx)
        sums = np.empty((6, wide), np.float32)
        for z in range(min(TILE, Z // CELL * CELL - tz)):
            for y in range(min(TILE, Y // CELL * CELL - ty)):
                on = scan[tz + z, ty + y, tx : tx + wide]
                p, q, r = dz[z, y], dy[z, y], dx[z, y]
                for x in range(wide):
                    m = np.float32(1 / CELL**3) if on[x] else np.float32(0)
                    a0, b0, c0 = p[x], q[x], r[x]
                    sums[0, x], sums[1, x], sums[2, x] = m * a0 * a0, m * b0 * b0, m * c0 * c0
                    sums[3, x], sums[4, x], sums[5, x] = m * a0 * b0, m * a0 * c0, m * b0 * c0
                for i in range(6):
                    cells = out[i, (tz + z) // CELL, (ty + y) // CELL]
                    for x in range(0, wide, CELL):
                        cells[(tx + x) // CELL] += sums[i, x] + sums[i, x + 1] + sums[i, x + 2] + sums[i, x + 3]
    return out


@nb.njit(parallel=True, fastmath=True)
def strongest(J):
    """The main direction of each cell; (0, 0, 1) where there is nothing to go by."""
    _, Z, Y, X = J.shape
    out = np.zeros((Z, Y, X, 3), np.float32)
    for z in nb.prange(Z):
        for y in range(Y):
            for x in range(X):
                zz, yy, xx, zy, zx, yx = J[:, z, y, x]
                if zz + yy + xx < 1:
                    out[z, y, x, 2] = 1
                    continue
                t = 0.5 * np.arctan2(2 * yx, xx - yy)
                a, b, c = 0.02, np.sin(t), np.cos(t)
                for _ in range(12):
                    p, q, r = zz * a + zy * b + zx * c, zy * a + yy * b + yx * c, zx * a + yx * b + xx * c
                    size = np.sqrt(p * p + q * q + r * r) + 1e-20
                    a, b, c = p / size, q / size, r / size
                out[z, y, x] = a, b, c
    return out


def lots(roll):
    return range(roll.lo[0], roll.hi[0], LOT)


def directions(roll, path, say=print):
    """Written to disk as it goes, since a whole roll's worth is large. Returns it opened from there."""
    if not path.exists():
        part = path.with_suffix(".part")
        put(roll, blank(roll, part), lots(roll), say)
        part.replace(path)
    return np.load(path, mmap_mode="r")


def blank(roll, path):
    """A file with room for a whole roll's directions, for several processes to fill. Whichever comes first makes it."""
    if not path.exists():
        fresh = path.with_name(f"{path.name}.{os.getpid()}")
        np.lib.format.open_memmap(fresh, "w+", "f4", tuple(((np.array(roll.hi) - roll.lo) // CELL).tolist()) + (3,)).flush()
        try:
            (os.rename if os.name == "nt" else os.link)(fresh, path)  # both refuse if another process has just made it
        except FileExistsError:
            pass
        fresh.unlink(missing_ok=True)
    return path


def put(roll, path, starts, say=print):
    """Works out the directions from each of these heights up and writes them where they belong in the file."""
    scan, lo, hi = Scan(roll.scan), np.array(roll.lo), np.array(roll.hi)
    out = np.lib.format.open_memmap(path, "r+")
    for a in starts:
        b, start = min(a + LOT, hi[0]), max(a - MARGIN, 0)
        planes = scan.box((start, *lo[1:]), (b + MARGIN, *hi[1:]))
        J = np.stack([gaussian_filter(j, SMOOTH, truncate=3) for j in products(planes, air_in(planes), *lines())])
        first = (a - start) // CELL
        out[(a - lo[0]) // CELL : (b - lo[0]) // CELL] = strongest(J)[first : first + (b - a) // CELL]
        say(f"sheet directions, planes {a} to {b}", flush=True)
    out.flush()
