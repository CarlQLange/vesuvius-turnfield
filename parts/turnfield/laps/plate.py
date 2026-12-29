"""A thin plate through scattered values on a grid, solved by multigrid: every node is worked on at several grid sizes at once, so the time grows with the number of nodes and no more.

A matrix here is seven images: what each node has to do with itself and with the nodes (0, 1), (0, 2), (1, -1), (1, 0), (1, 1) and (2, 0) from it.
Images have a border of two noughts on each side, so that no loop has to look where the edge is."""

import numba as nb
import numpy as np

OFF = ((0, 0), (0, 1), (0, 2), (1, -1), (1, 0), (1, 1), (2, 0))
SMALL = 400  # nodes of a grid small enough to answer outright
fast = nb.njit(cache=True, fastmath=True, boundscheck=False)


def padded(n, m, *more):
    return np.zeros((*more, n + 4, m + 4), np.float32)


@fast
def bending(n, m, a, b, hair):
    """The matrix of squared second differences along both ways of an n x m grid, weighed by the stiffness along each."""
    S = np.zeros((7, n + 4, m + 4), np.float32)
    aa, bb, ab = a * a, b * b, 1.96 * a * b
    for i in range(2, n + 2):
        for j in range(2, m + 2):
            S[0, i, j] += hair
            if i < n:
                S[0, i, j] += aa; S[0, i + 1, j] += 4 * aa; S[0, i + 2, j] += aa
                S[4, i, j] -= 2 * aa; S[4, i + 1, j] -= 2 * aa; S[6, i, j] += aa
            if j < m:
                S[0, i, j] += bb; S[0, i, j + 1] += 4 * bb; S[0, i, j + 2] += bb
                S[1, i, j] -= 2 * bb; S[1, i, j + 1] -= 2 * bb; S[2, i, j] += bb
            if i < n + 1 and j < m + 1:
                S[0, i, j] += ab; S[0, i + 1, j] += ab; S[0, i, j + 1] += ab; S[0, i + 1, j + 1] += ab
                S[1, i, j] -= ab; S[1, i + 1, j] -= ab; S[4, i, j] -= ab; S[4, i, j + 1] -= ab
                S[5, i, j] += ab; S[3, i, j + 1] += ab
    return S


@fast
def gathered(D, n, m, N, M):
    """The matrix of the points on a grid of twice the spacing. Points tie a node only to those next to it, and still do there.

    First along each row, then from row to row. A row's nodes meet their own row (`own`) and the next (`next`): before, level and after."""
    half, part = np.float32(0.5), np.float32(0.25)
    own, next = np.zeros((2, n + 6, M + 4), np.float32), np.zeros((3, n + 6, M + 4), np.float32)
    for i in range(2, n + 2):
        c, r = D[0, i], D[1, i]
        C, R = own[0, i], own[1, i]
        for J in range(2, M + 2):
            j = 2 * J - 2
            after = j + 1 < m + 4
            C[J] = (c[j] if j < m + 4 else 0) + (r[j] if j < m + 4 else 0) + r[j - 1] + part * (c[j - 1] + (c[j + 1] if after else 0))
            R[J] = half * (r[j] + r[j + 1]) + part * c[j + 1] if after else 0
        l, c, r = D[3, i], D[4, i], D[5, i]
        L, C, R = next[0, i], next[1, i], next[2, i]
        for J in range(2, M + 2):
            j = 2 * J - 2
            if j + 1 < m + 4:
                C[J] = c[j] + half * (l[j] + r[j] + r[j - 1] + l[j + 1]) + part * (c[j - 1] + c[j + 1])
                R[J] = half * (r[j] + r[j + 1]) + part * c[j + 1]
                L[J] = half * (l[j] + l[j - 1]) + part * c[j - 1]
            elif j < m + 4:
                C[J] = c[j] + half * (l[j] + r[j] + r[j - 1]) + part * c[j - 1]
                L[J] = half * (l[j] + l[j - 1]) + part * c[j - 1]
    A = np.zeros((7, N + 4, M + 4), np.float32)
    for I in range(2, N + 2):
        i = 2 * I - 2
        if i > n + 3:
            continue
        for J in range(2, M + 2):
            A[0, I, J] = own[0, i, J] + next[1, i, J] + next[1, i - 1, J] + part * (own[0, i - 1, J] + own[0, i + 1, J])
            A[1, I, J] = own[1, i, J] + half * (next[2, i, J] + next[0, i, J + 1] + next[2, i - 1, J] + next[0, i - 1, J + 1]) + part * (own[1, i - 1, J] + own[1, i + 1, J])
            A[3, I, J] = half * (next[0, i, J] + next[0, i + 1, J]) + part * own[1, i + 1, J - 1]
            A[4, I, J] = half * (next[1, i, J] + next[1, i + 1, J]) + part * own[0, i + 1, J]
            A[5, I, J] = half * (next[2, i, J] + next[2, i + 1, J]) + part * own[1, i + 1, J]
    return A


@fast
def taken(A, x, r, wide=True):
    """r -= A x. Not wide: A ties nodes only to the eight round them."""
    n, m = x.shape[0] - 4, x.shape[1] - 4
    for i in range(2, n + 2):
        to = r[i]
        o, u, uu, d, dd = x[i], x[i - 1], x[i - 2], x[i + 1], x[i + 2]
        a0, a1, a2, a3, a4, a5, a6 = A[0, i], A[1, i], A[2, i], A[3, i], A[4, i], A[5, i], A[6, i]
        b3, b4, b5, b6 = A[3, i - 1], A[4, i - 1], A[5, i - 1], A[6, i - 2]
        if wide:
            for j in range(2, m + 2):
                to[j] -= (a0[j] * o[j] + a1[j] * o[j + 1] + a1[j - 1] * o[j - 1] + a2[j] * o[j + 2] + a2[j - 2] * o[j - 2]
                          + a3[j] * d[j - 1] + a4[j] * d[j] + a5[j] * d[j + 1] + a6[j] * dd[j]
                          + b3[j + 1] * u[j + 1] + b4[j] * u[j] + b5[j - 1] * u[j - 1] + b6[j] * uu[j])
        else:
            for j in range(2, m + 2):
                to[j] -= (a0[j] * o[j] + a1[j] * o[j + 1] + a1[j - 1] * o[j - 1] + a3[j] * d[j - 1] + a4[j] * d[j] + a5[j] * d[j + 1]
                          + b3[j + 1] * u[j + 1] + b4[j] * u[j] + b5[j - 1] * u[j - 1])


def times(A, x, y, wide=True):
    """y = -A x"""
    y[:] = 0
    taken(A, x, y, wide)


@fast
def dot(a, b):
    s = 0.0
    for i in range(2, a.shape[0] - 2):
        p, q = a[i], b[i]
        t = np.float32(0)
        for j in range(2, a.shape[1] - 2):
            t += p[j] * q[j]
        s += t
    return s


@fast
def under(A, D):
    """One over an upper bound of each row, which keeps the smoothing below from running away."""
    n, m = D.shape[0] - 4, D.shape[1] - 4
    for i in range(2, n + 2):
        for j in range(2, m + 2):
            D[i, j] = 1 / A[0, i, j]


@fast
def widest(A, D):
    """At most how far A times D stretches anything."""
    n, m, top = D.shape[0] - 4, D.shape[1] - 4, np.float32(0)
    for i in range(2, n + 2):
        for j in range(2, m + 2):
            s = (A[0, i, j] + abs(A[1, i, j]) + abs(A[1, i, j - 1]) + abs(A[2, i, j]) + abs(A[2, i, j - 2]) + abs(A[3, i, j]) + abs(A[4, i, j]) + abs(A[5, i, j]) + abs(A[6, i, j])
                 + abs(A[3, i - 1, j + 1]) + abs(A[4, i - 1, j]) + abs(A[5, i - 1, j - 1]) + abs(A[6, i - 2, j]))
            top = max(top, s * D[i, j])
    return top


@fast
def smooth(A, D, b, x, r, d, top, rounds, fresh, wide=True):
    """Takes the sharp part of the error out of x (Chebyshev, over the upper part of what A does). Leaves what's left over in r."""
    n, m = x.shape[0] - 4, x.shape[1] - 4
    if fresh:
        r[2:n + 2, 2:m + 2] = b[2:n + 2, 2:m + 2]
    else:
        r[2:n + 2, 2:m + 2] = b[2:n + 2, 2:m + 2]
        taken(A, x, r, wide)
    middle, half = np.float32(top * 0.55), np.float32(top * 0.45)
    s = middle / half
    rho = 1 / s
    for k in range(rounds):
        if k == 0:
            e, f = np.float32(0), 1 / middle
        else:
            new = 1 / (2 * s - rho)
            e, f = new * rho, 2 * new / half
            rho = new
        for i in range(2, n + 2):
            p, q, c, y = d[i], r[i], D[i], x[i]
            for j in range(2, m + 2):
                p[j] = e * p[j] + f * c[j] * q[j]
                y[j] += p[j]
        taken(A, d, r, wide)


@fast
def down(r, b):
    """What's left over, gathered on the coarser grid."""
    n, m = r.shape[0] - 4, r.shape[1] - 4
    h = np.float32(0.5)
    for I in range(2, b.shape[0] - 2):
        i = 2 * (I - 2) + 2
        for J in range(2, b.shape[1] - 2):
            b[I, J] = 0
        for k, w in ((i - 1, h), (i, np.float32(1)), (i + 1, h)):
            if k < 2 or k > n + 1:
                continue
            row, to = r[k], b[I]
            for J in range(2, b.shape[1] - 2):
                j = 2 * J - 2
                left = row[j - 1] if j > 2 else np.float32(0)
                to[J] += w * ((row[j] if j < m + 2 else np.float32(0)) + h * (left + (row[j + 1] if j + 1 < m + 2 else np.float32(0))))


@fast
def up(e, x):
    """A correction from the coarser grid, added."""
    n, m = x.shape[0] - 4, x.shape[1] - 4
    h = np.float32(0.5)
    for i in range(n):
        p, q, to = e[(i >> 1) + 2], e[((i + 1) >> 1) + 2], x[i + 2]
        for J in range((m + 1) // 2):
            to[2 * J + 2] += h * (p[J + 2] + q[J + 2])
        for J in range(m // 2):
            to[2 * J + 3] += h * h * (p[J + 2] + q[J + 2] + p[J + 3] + q[J + 3])


@fast
def outright(A, n, m):
    """The coarsest grid's matrix, factored whole."""
    F = np.zeros((n * m, n * m))
    di, dj = (0, 0, 0, 1, 1, 1, 2), (0, 1, 2, -1, 0, 1, 0)
    for i in range(n):
        for j in range(m):
            for k in range(7):
                p, q = i + di[k], j + dj[k]
                if p < n and 0 <= q < m:
                    F[i * m + j, p * m + q] = F[p * m + q, i * m + j] = A[k, i + 2, j + 2]
    return np.linalg.inv(F).astype(np.float32)


class Grids:
    """One n x m matrix on grids of ever wider spacing. `matrix` sets it and `solve` answers it."""

    def __init__(self, n, m, smoothing=3, wide=False):
        self.sizes, self.smoothing, self.wide = [(n, m)], smoothing, wide
        while n * m > SMALL:
            n, m = n // 2 + 1, m // 2 + 1  # a long thin grid ends two nodes wide
            self.sizes.append((n, m))
        self.at = [[padded(n, m) for _ in range(5)] for n, m in self.sizes]  # x, b, r, d, D

    def stiff(self, k):
        return 0

    def matrix(self, held):
        self.A, self.top = [], []
        for k, (n, m) in enumerate(self.sizes):
            if k:
                held = gathered(held, *self.sizes[k - 1], n, m)
                if not self.wide:
                    held[0, 2:-2, 2:-2] += held[0, 2:-2, 2:-2] == 0  # nodes past the finer grid's edge
            A, D = held + self.stiff(k), self.at[k][4]
            under(A, D)
            self.A.append(A)
            self.top.append(widest(A, D))
        self.last = outright(self.A[-1], *self.sizes[-1])

    def cycle(self, k=0):
        """One pass down through the coarser grids and back, from b to x."""
        x, b, r, d, D = self.at[k]
        x[:] = 0
        if k == len(self.sizes) - 1:
            n, m = self.sizes[k]
            x[2:-2, 2:-2] = (self.last @ b[2:-2, 2:-2].ravel()).reshape(n, m)
            return
        smooth(self.A[k], D, b, x, r, d, self.top[k], self.smoothing, True, self.wide)
        down(r, self.at[k + 1][1])
        self.cycle(k + 1)
        up(self.at[k + 1][0], x)
        smooth(self.A[k], D, b, x, r, d, self.top[k], self.smoothing, False, self.wide)

    def solve(self, h, x, near, most=30):
        """Improves x until it would move by `near` or less, taken over all nodes. Conjugate gradients, each step helped by a cycle. Returns the steps taken."""
        A, (z, b, *_) = self.A[0], self.at[0]
        r, p, q = h.copy(), np.zeros_like(x), np.zeros_like(x)
        taken(A, x, r, self.wide)
        enough, old = near**2 * self.sizes[0][0] * self.sizes[0][1], 0.0
        for k in range(most):
            b[:] = r
            self.cycle()
            now = dot(r, z)
            if now <= enough:
                x += z
                return k + 1
            p = z + np.float32(now / old if k else 0) * p
            old = now
            times(A, p, q, self.wide)
            go = np.float32(now / -dot(p, q))
            x += go * p
            r += go * q
        return most


class Plate(Grids):
    """A thin plate held by the points `matrix` is given."""

    def __init__(self, n, m, stiff, hair=1e-7):
        super().__init__(n, m, wide=True)
        a, b = stiff
        self.bends = [bending(n, m, np.float32(a / 2**k), np.float32(b / 2**k), np.float32(hair * 4**k)) for k, (n, m) in enumerate(self.sizes)]

    def stiff(self, k):
        return self.bends[k]


@fast
def by_cell(a, b, value, n, m, middle):
    """Points put in order of the cell of the grid they're in, and where each cell's begin."""
    cell, starts = np.empty(len(a), np.int32), np.zeros((n - 1) * (m - 1) + 1, np.int64)
    for p in range(len(a)):
        i, j = min(max(int(a[p]), 0), n - 2), min(max(int(b[p]), 0), m - 2)
        cell[p] = i * (m - 1) + j
        starts[cell[p] + 1] += 1
    starts = np.cumsum(starts)
    to, held = starts.copy(), np.empty((3, len(a)), np.float32)
    for p in range(len(a)):
        k = to[cell[p]]
        to[cell[p]] += 1
        i = cell[p] // (m - 1)
        held[0, k], held[1, k], held[2, k] = a[p] - i, b[p] - (cell[p] - i * (m - 1)), value[p] - middle
    return starts, held


@fast
def weighed(starts, held, x, scale, n, m):
    """The points' matrix and right side, each point counting less the further it lies off the sheet x. A scale of nought counts them all."""
    D, h = np.zeros((7, n + 4, m + 4), np.float32), np.zeros((n + 4, m + 4), np.float32)
    one = np.float32(1)
    less = one / scale if scale > 0 else np.float32(0)
    for i in range(n - 1):
        for j in range(m - 1):
            first, last = starts[i * (m - 1) + j], starts[i * (m - 1) + j + 1]
            if first == last:
                continue
            a, b = i + 2, j + 2
            x0, x1, x2, x3 = x[a, b], x[a, b + 1], x[a + 1, b], x[a + 1, b + 1]
            xs, xt, xst = x2 - x0, x1 - x0, x3 - x2 - x1 + x0
            S, T, R = held[0, first:last], held[1, first:last], held[2, first:last]
            m00 = m10 = m01 = m20 = m02 = m11 = m21 = m12 = m22 = r0 = rs = rt = rst = np.float32(0)
            for p in range(last - first):
                s, t, r = S[p], T[p], R[p]
                e = (x0 + s * xs + t * xt + s * t * xst - r) * less
                w = one / (one + e * e)
                w *= w
                ws, wt, st = w * s, w * t, s * t
                m00 += w; m10 += ws; m01 += wt; m20 += ws * s; m02 += wt * t; m11 += w * st
                m21 += ws * st; m12 += wt * st; m22 += w * st * st
                r0 += w * r; rs += ws * r; rt += wt * r; rst += w * st * r
            # corners are 1-s-t+st, t-st, s-st and st, so every product of two comes out of the sums above
            D[0, a, b] += m00 - 2 * m10 - 2 * m01 + m20 + m02 + 4 * m11 - 2 * m21 - 2 * m12 + m22
            D[0, a, b + 1] += m02 - 2 * m12 + m22
            D[0, a + 1, b] += m20 - 2 * m21 + m22
            D[0, a + 1, b + 1] += m22
            D[1, a, b] += m01 - 2 * m11 - m02 + 2 * m12 + m21 - m22
            D[1, a + 1, b] += m21 - m22
            D[4, a, b] += m10 - m20 - 2 * m11 + 2 * m21 + m12 - m22
            D[4, a, b + 1] += m12 - m22
            D[5, a, b] += m11 - m21 - m12 + m22
            D[3, a, b + 1] += m11 - m21 - m12 + m22
            h[a, b] += r0 - rs - rt + rst
            h[a, b + 1] += rt - rst
            h[a + 1, b] += rs - rst
            h[a + 1, b + 1] += rst
    return D, h


def scales(width, start=40.0, by=0.6, rounds=12):
    return [0.0] + [max(width, start * by**t) for t in range(1, rounds)]


def finer(x, n, m, N, M):
    """A coarse grid's sheet on the grid of half its spacing."""
    out = padded(N, M)
    up(x, out)
    return out


def fitted(a, b, value, n, m, stiff, width=3.0, steps=None, near=0.05, coarse=((0, 3), (1, 5), (2, 12)), say=None):
    """A smooth n x m grid through values at places (a, b) in grid units. A point far off the sheet loses its say.

    How far off counts as far shrinks from round to round. The first rounds, which only find the way, are on coarser grids.
    coarse: how many halvings, up to which round. near: how close to settled each round is brought, in the units of the values."""
    steps = steps or scales(width)
    middle = float(np.median(value[:: max(1, len(value) // 100000)]))
    x, first = None, 0
    for halvings, last in sorted(((2 - k, last) for k, last in coarse), reverse=True):
        q = 2**halvings
        N, M = (int(np.ceil((size - 1) / q)) + 1 for size in (n, m))
        if halvings and min(N, M) < 8:
            continue
        points, plate = by_cell(a / q, b / q, value, N, M, middle), Plate(N, M, [s / q for s in stiff], 1e-7 * 4**halvings)
        if x is None:
            x = padded(N, M)
        while x.shape != (N + 4, M + 4):
            sizes = [(int(np.ceil((n - 1) / g)) + 1, int(np.ceil((m - 1) / g)) + 1) for g in (4, 2, 1)]
            k = [(s + 4, t + 4) for s, t in sizes].index(x.shape)
            x = finer(x, *sizes[k], *sizes[k + 1])
        for t in range(first, last):
            held, h = weighed(*points, x, np.float32(steps[t]), N, M)
            plate.matrix(held)
            k = plate.solve(h, x, near)
            if say is not None:
                say.append(k)
        first = last
    return x[2:-2, 2:-2].astype(float) + middle
