"""The last step: every place settles with its neighbours along the sheet."""

import itertools

import numba as nb
import numpy as np

from .lattice import CELL

ROUNDS, REACH, LEVEL, SPREAD = 3, 2, 0.5, 1.5
DEEP, BESIDE = 64, 8  # planes settled at once, and how far beyond them has a say in one round: 1 for a step, 5 for the blur and REACH


def bell(sigma=1.2):
    """scipy's gaussian_filter1d, from the middle out."""
    reach = int(4 * sigma + 0.5)
    w = np.exp(-0.5 / sigma**2 * np.arange(-reach, reach + 1) ** 2)
    return (w / w.sum())[reach:]


@nb.njit(inline="always")
def mirrored(i, n):
    while i < 0 or i >= n:
        i = -1 - i if i < 0 else 2 * n - 1 - i
    return i


@nb.njit(parallel=True, cache=True)
def blurred(a, w, on):
    """scipy's gaussian_filter to the last bit, where `on` says it's wanted. Rows with nothing in reach are passed over."""
    (Z, Y, X), R = a.shape, len(w) - 1
    deep, out, wide = np.zeros_like(a), np.zeros_like(a), np.empty(a.shape[:2], np.bool_)
    full = np.empty(a.shape[:2], np.bool_)
    for z in nb.prange(Z):
        for y in range(Y):
            full[z, y] = np.any(a[z, y] != 0)
    for z in nb.prange(Z):
        line = np.empty(X)
        for y in range(Y):
            some = False
            for r in range(-R, R + 1):
                some |= full[mirrored(z + r, Z), y]
            wide[z, y] = some
            if not wide[z, y]:
                continue
            line[:] = a[z, y] * w[0]
            for r in range(R, 0, -1):
                p, q, share = a[mirrored(z - r, Z), y], a[mirrored(z + r, Z), y], w[r]
                for x in range(X):
                    line[x] += (np.float64(p[x]) + np.float64(q[x])) * share
            deep[z, y] = line
    for z in nb.prange(Z):
        line, long = np.empty(X), np.empty(X + 2 * R)
        for y in range(Y):
            if not np.any(on[z, y]):
                continue
            line[:] = deep[z, y] * w[0]
            for r in range(R, 0, -1):
                i, j, share = mirrored(y - r, Y), mirrored(y + r, Y), w[r]
                p, q = deep[z, i], deep[z, j]
                if wide[z, i] and wide[z, j]:
                    for x in range(X):
                        line[x] += (np.float64(p[x]) + np.float64(q[x])) * share
                elif wide[z, i] or wide[z, j]:
                    p = p if wide[z, i] else q
                    for x in range(X):
                        line[x] += np.float64(p[x]) * share
            for x in range(X):
                long[R + x] = np.float32(line[x])
            for r in range(1, R + 1):
                long[R - r], long[R + X - 1 + r] = long[R + mirrored(-r, X)], long[R + mirrored(X - 1 + r, X)]
            for x in range(X):
                if on[z, y, x]:
                    s = long[R + x] * w[0]
                    for r in range(R, 0, -1):
                        s += (long[R + x - r] + long[R + x + r]) * w[r]
                    out[z, y, x] = s
    return out


@nb.njit(parallel=True, cache=True)
def steps(turns, dz, dy, dx):
    """At every place, the differences of less than 1.5 turns to its neighbours before and after, added up, and how many."""
    Z, Y, X = turns.shape
    total, count = np.zeros((Z, Y, X), np.float32), np.zeros((Z, Y, X), np.float32)
    for z in nb.prange(Z):
        for y in range(Y):
            for x in range(X):
                here = turns[z, y, x]
                if x + dx < X and y + dy < Y and z + dz < Z:
                    step = turns[z + dz, y + dy, x + dx] - here
                    if abs(step) < 1.5:
                        total[z, y, x] += step
                        count[z, y, x] += 1
                if x >= dx and y >= dy and z >= dz:
                    step = here - turns[z - dz, y - dy, x - dx]
                    if abs(step) < 1.5:
                        total[z, y, x] += step
                        count[z, y, x] += 1
    return total, count


@nb.njit(parallel=True, cache=True)
def shared(total, count, on, out):
    for z in nb.prange(len(out)):
        for y in range(out.shape[1]):
            for x in range(out.shape[2]):
                if on[z, y, x]:
                    out[z, y, x] = total[z, y, x] / max(count[z, y, x], np.float32(1e-3))


def slope(turns):
    """From differences between neighbours of less than 1.5 turns, blurred. Only where there's a turn, and 0 elsewhere."""
    out, w, on = np.zeros((3, *turns.shape), "f4"), bell(), np.isfinite(turns)
    for axis in range(3):
        shared(*(blurred(v, w, on) for v in steps(turns, *(int(axis == a) for a in range(3)))), on, out[axis])
    return out


@nb.njit(parallel=True, cache=True, error_model="numpy")
def settled(turns, slope, offsets, near):
    """One round: every place becomes the mean of itself and what its neighbours on the same sheet say it should be. A row at a time, so that the processor does eight places at once."""
    f, (Z, Y, X) = np.float32, turns.shape
    out = np.full(turns.shape, f(np.nan), f)
    offsets, near, sharp = offsets.astype(np.int64), near.astype(f), f(0.5 / LEVEL**2)
    for z in nb.prange(Z):
        total, weight, steep = np.empty(X, f), np.empty(X, f), np.empty(X, f)
        for y in range(Y):
            here = turns[z, y]
            if np.all(np.isnan(here)):
                continue
            gz, gy, gx = slope[0, z, y], slope[1, z, y], slope[2, z, y]
            for x in range(X):
                total[x], weight[x] = f(0), f(1)
                steep[x] = f(1) / (np.sqrt(gz[x] * gz[x] + gy[x] * gy[x] + gx[x] * gx[x]) + f(1e-4))
            for n in range(len(offsets)):
                dz, dy, dx = offsets[n]
                if not (0 <= z + dz < Z and 0 <= y + dy < Y):
                    continue
                beside, fz, fy, fx, share = turns[z + dz, y + dy], f(dz), f(dy), f(dx), near[n]
                low, high = max(0, -dx), min(X, X - dx)
                other = beside[low + dx : high + dx]
                h, tz, ty, tx, st, tt, ww = here[low:high], gz[low:high], gy[low:high], gx[low:high], steep[low:high], total[low:high], weight[low:high]
                for x in range(high - low):
                    rise = tz[x] * fz + ty[x] * fy + tx[x] * fx
                    off = other[x] - rise - h[x]
                    v = rise * st[x]
                    v = v * v * sharp * f(1 / 32)  # exp(-v) as a 32nd of the way, squared five times
                    e = f(1) - v * (f(1) - v * f(1 / 2) * (f(1) - v * f(1 / 3) * (f(1) - v * f(1 / 4) * (f(1) - v * f(1 / 5) * (f(1) - v * f(1 / 6))))))
                    e *= e
                    e *= e
                    e *= e
                    e *= e
                    e *= e
                    say = share * e if abs(off) < f(1) else f(0)  # nothing there: nothing said
                    tt[x] += say * off if abs(off) < f(1) else f(0)
                    ww[x] += say
            for x in range(X):
                out[z, y, x] = here[x] + total[x] / weight[x]
    return out


def steady(turns, far=lambda done, of: None):
    turns = turns.astype("f4")
    offsets = np.array([o for o in itertools.product(range(-REACH, REACH + 1), repeat=3) if any(o)])
    near = np.exp(-0.5 * (offsets**2).sum(1) / SPREAD**2)
    for n in range(ROUNDS):
        after = np.empty_like(turns)
        for a in range(0, len(turns), DEEP):
            low = max(a - BESIDE, 0)
            part = turns[low : a + DEEP + BESIDE]
            after[a : a + DEEP] = settled(part, slope(part), offsets, near)[a - low : a - low + DEEP]
            far(n * len(turns) + min(a + DEEP, len(turns)), ROUNDS * len(turns))
        turns = after
    return turns


def answer(turns, lo, at, far=1.6):
    """The turn at places (z, y, x), from the eight lattice places round each that belong with the nearest one."""
    return answers(np.asarray(turns), (np.asarray(at) - lo) / CELL - 0.5, far)


@nb.njit(parallel=True, cache=True)
def answers(turns, places, far):
    size, out = turns.shape, np.empty(len(places))
    for n in nb.prange(len(places)):
        z, y, x = places[n]
        i, j, k = int(np.floor(z)), int(np.floor(y)), int(np.floor(x))
        nearest = turns[min(max(int(np.floor(z + 0.5)), 0), size[0] - 1), min(max(int(np.floor(y + 0.5)), 0), size[1] - 1), min(max(int(np.floor(x + 0.5)), 0), size[2] - 1)]
        out[n] = nearest
        if not np.isfinite(nearest):
            continue
        total = weight = 0.0
        for a in range(2):
            for b in range(2):
                for c in range(2):
                    p, q, r = i + a, j + b, k + c
                    if 0 <= p < size[0] and 0 <= q < size[1] and 0 <= r < size[2] and abs(turns[p, q, r] - nearest) < far:
                        w = (z - i if a else 1 - (z - i)) * (y - j if b else 1 - (y - j)) * (x - k if c else 1 - (x - k))
                        total += w * turns[p, q, r]
                        weight += w
        if weight > 0.2:
            out[n] = total / weight
    return out
