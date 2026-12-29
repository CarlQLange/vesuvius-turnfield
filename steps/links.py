"""The links between patches, a tile at a time: pairs beside each other along a sheet, and pairs facing each other with nothing in between.

A tile needs its own points and those of the tiles round it. What it finds goes to whichever tile owns the pair's first patch, so tiles can be
worked in any order and side by side, and `merged` adds up what they found."""
import numba as nb
import numpy as np

FAR, BESIDE = 45, 3  # voxels
STEP, TOUCH = 1.5, 1.2  # how far a look goes at a time, and how near a point has to be to be met
CELL = 3
ALIKE = np.float32(0.7)
fast = nb.njit(nogil=True, cache=True)


@fast
def sorted_in(place, of, out, lo, size):
    """Points put in order of the cell they're in: where each cell begins, their places, patches, directions and which they were. In `near`, cells with a point beside them."""
    n = len(place)
    cell, starts = np.empty(n, np.int64), np.zeros(size[0] * size[1] * size[2] + 1, np.int32)
    near = np.zeros((size[0], size[1], size[2]), np.uint8)
    for p in range(n):
        i, j, k = int((place[p, 0] - lo[0]) / CELL), int((place[p, 1] - lo[1]) / CELL), int((place[p, 2] - lo[2]) / CELL)
        cell[p] = (i * size[1] + j) * size[2] + k
        starts[cell[p] + 1] += 1
        if near[i, j, k] < 2:
            near[i, j, k] = 2
            for u in range(max(i - 1, 0), min(i + 2, size[0])):
                for v in range(max(j - 1, 0), min(j + 2, size[1])):
                    for w in range(max(k - 1, 0), min(k + 2, size[2])):
                        near[u, v, w] = max(near[u, v, w], 1)
    starts = np.cumsum(starts).astype(np.int32)
    to, held, whose, which = starts.copy(), np.empty((n, 6), np.float32), np.empty(n, np.int64), np.empty(n, np.int64)
    for p in range(n):
        s = to[cell[p]]
        to[cell[p]] += 1
        for c in range(3):
            held[s, c], held[s, 3 + c] = place[p, c], out[p, c]
        whose[s], which[s] = of[p], p
    return starts, held, whose, which, near


@fast
def noted(table, count, a, b, kind):
    """Counts a pair of patches in an open table of a, b, kind and how many."""
    a, b = min(a, b), max(a, b)
    mask = len(table) - 1
    k = ((a * 0x9E3779B1) ^ (b * 0x85EBCA77)) & mask
    while table[k, 3] and (table[k, 0] != a or table[k, 1] != b):
        k = (k + 1) & mask
    count += table[k, 3] == 0
    table[k, 0], table[k, 1] = a, b
    table[k, 2] |= kind
    table[k, 3] += 1
    return count


@fast
def roomier(table):
    out = np.zeros((2 * len(table), 4), np.int64)
    mask = len(out) - 1
    for row in table:
        if row[3]:
            k = ((row[0] * 0x9E3779B1) ^ (row[1] * 0x85EBCA77)) & mask
            while out[k, 3]:
                k = (k + 1) & mask
            out[k] = row
    return out


@fast
def found(place, of, out, first, last, lo, size):
    """What the points first to last see: rows of a, b, kind, how many. Points come in the order of their tiles, and a pair is the business of the first of the two."""
    starts, held, whose, which, near = sorted_in(place, of, out, lo, size)
    table, count = np.zeros((1 << 18, 4), np.int64), 0
    for s in range(len(held)):
        p = which[s]
        if p < first or p >= last:
            continue
        if 2 * count > len(table):
            table = roomier(table)
        me, x, y, z, nx, ny, nz = whose[s], held[s, 0], held[s, 1], held[s, 2], held[s, 3], held[s, 4], held[s, 5]
        i, j, k = int((x - lo[0]) / CELL), int((y - lo[1]) / CELL), int((z - lo[2]) / CELL)
        for u in range(max(i - 1, 0), min(i + 2, size[0])):
            for v in range(max(j - 1, 0), min(j + 2, size[1])):
                row = (u * size[1] + v) * size[2]
                for t in range(starts[row + max(k - 1, 0)], starts[row + min(k + 2, size[2])]):
                    if whose[t] == me or which[t] <= p:
                        continue
                    dx, dy, dz = np.float64(held[t, 0]) - np.float64(x), np.float64(held[t, 1]) - np.float64(y), np.float64(held[t, 2]) - np.float64(z)
                    if dx * dx + dy * dy + dz * dz > BESIDE * BESIDE:
                        continue
                    ex, ey, ez = held[t, 0] - x, held[t, 1] - y, held[t, 2] - z
                    if nx * held[t, 3] + ny * held[t, 4] + nz * held[t, 5] > ALIKE and abs(ex * nx + ey * ny + ez * nz) < 1.5:
                        count = noted(table, count, me, whose[t], 1)
        mx, my, mz = np.float32(STEP) * nx, np.float32(STEP) * ny, np.float32(STEP) * nz
        X, Y, Z = x, y, z
        for _ in range(int(FAR / STEP)):
            X, Y, Z = X + mx, Y + my, Z + mz
            i, j, k = int(np.floor((X - lo[0]) / CELL)), int(np.floor((Y - lo[1]) / CELL)), int(np.floor((Z - lo[2]) / CELL))
            if i < 0 or j < 0 or k < 0 or i >= size[0] or j >= size[1] or k >= size[2]:
                break
            if not near[i, j, k]:
                continue
            gx, gy, gz = X - x, Y - y, Z - z
            if not np.sqrt(gx * gx + gy * gy + gz * gz) > 4:
                continue
            best, met = TOUCH * TOUCH, -1
            i0, i1 = max(int((X - TOUCH - lo[0]) / CELL), 0), min(int((X + TOUCH - lo[0]) / CELL), size[0] - 1)
            j0, j1 = max(int((Y - TOUCH - lo[1]) / CELL), 0), min(int((Y + TOUCH - lo[1]) / CELL), size[1] - 1)
            k0, k1 = max(int((Z - TOUCH - lo[2]) / CELL), 0), min(int((Z + TOUCH - lo[2]) / CELL), size[2] - 1)
            for u in range(i0, i1 + 1):
                for v in range(j0, j1 + 1):
                    row = (u * size[1] + v) * size[2]
                    for t in range(starts[row + k0], starts[row + k1 + 1]):
                        dx, dy, dz = np.float64(held[t, 0]) - np.float64(X), np.float64(held[t, 1]) - np.float64(Y), np.float64(held[t, 2]) - np.float64(Z)
                        d = dx * dx + dy * dy + dz * dz
                        if d < best:
                            best, met = d, whose[t]
            if met >= 0 and met != me:
                count = noted(table, count, me, met, 2)
                break
    return table[table[:, 3] > 0]


def seen(tile, side, patches):
    """What one tile's points see. patches: for the tile and each round it that there is, in the order of their numbers: (tile, place, out, of),
    with `of` the patches' own numbers and out as whole numbers of 127ths."""
    lo, hi = np.array(tile) * side - FAR - 4, (np.array(tile) + 1) * side + FAR + 4
    places, facing, owners, first = [], [], [], None
    before = 0
    for where, place, out, of in patches:
        mine = tuple(where) == tuple(tile)
        keep = slice(None) if mine else ((place > lo) & (place < hi)).all(1)
        places.append(place[keep]), facing.append(out[keep]), owners.append(of[keep])
        if mine:
            first = before
            last = before + len(places[-1])
        before += len(places[-1])
    if first is None or first == last:
        return np.zeros((0, 4), np.int64)
    place, out, of = np.concatenate(places), np.concatenate(facing).astype("f4") / 127, np.concatenate(owners).astype("i8")
    return found(place, of, out, first, last, lo.astype("f4"), ((hi - lo) // CELL + 2).astype("i8"))


def merged(rows):
    """Everything found about the pairs one tile owns, each pair once: a, b, kind, many."""
    rows = np.concatenate([np.zeros((0, 4), np.int64), *rows])
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    at = np.flatnonzero(np.r_[len(rows) > 0, (rows[1:, :2] != rows[:-1, :2]).any(1)][: len(rows)])
    kind, many = (add.reduceat(rows[:, c], at) if len(at) else rows[:, c] for add, c in ((np.bitwise_or, 2), (np.add, 3)))
    return dict(a=rows[at, 0], b=rows[at, 1], kind=kind.astype("u1"), many=np.minimum(many, 65535).astype("u2"))
