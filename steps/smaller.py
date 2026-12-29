"""Makes a count smaller before it's solved: firmly tied patches become one group, the firmest first, up to so many patches a group.

The solver's work grows with patches and links. Firm pairs would hardly ever be pulled apart, so little is lost. A tile can do this by itself, for its own links."""
import numba
import numpy as np


@numba.njit(cache=True)
def firm(p, q, k, up, down):
    """Links sorted by pair, then k. Each pair's likeliest turns, and how much a turn either way would cost."""
    i, m, n = 0, len(p), 0
    pairs, turns, price = np.empty((2, m), np.int64), np.empty(m, np.int64), np.empty(m)
    while i < m:
        j, over, under = i, 0.0, 0.0
        while j < m and p[j] == p[i] and q[j] == q[i]:
            under += down[j]
            j += 1
        before = under  # the price a turn below the lowest k
        for s in range(i, j):
            over += up[s]
            under -= down[s]
            if over > under:
                pairs[0, n], pairs[1, n], turns[n], price[n] = p[i], q[i], k[s], min(over - under, before)
                n += 1
                break
            before = under - over
        i = j
    return pairs[0, :n], pairs[1, :n], turns[:n], price[:n]


@numba.njit(cache=True)
def tied(n, a, b, turns, size, most):
    """Joins pairs in the order given unless the group would get too big. Each patch's root, and its turns beyond the root's."""
    root, beyond = np.arange(n), np.zeros(n, np.int64)

    def find(v):
        top, far = v, 0
        while root[top] != top:
            far += beyond[top]
            top = root[top]
        while root[v] != top:
            root[v], beyond[v], v, far = top, far, root[v], far - beyond[v]
        return top

    for i in range(len(a)):
        u, v = find(a[i]), find(b[i])
        if u != v and size[u] + size[v] <= most:
            step = beyond[a[i]] + turns[i] - beyond[b[i]]  # how far v lies beyond u
            if size[u] < size[v]:
                u, v, step = v, u, -step
            root[v], beyond[v] = u, step
            size[u] += size[v]
    for v in range(n):
        find(v)
    return root, beyond


def together(p, q, k, up, down):
    """The same links with each pair written once for every k, the lower number first."""
    swap = p > q
    p, q, k, up, down = np.where(swap, q, p), np.where(swap, p, q), np.where(swap, -k, k), np.where(swap, down, up), np.where(swap, up, down)
    order = np.lexsort((k, q, p))
    p, q, k, up, down = (v[order] for v in (p, q, k, up, down))
    first = np.flatnonzero(np.r_[True, (p[1:] != p[:-1]) | (q[1:] != q[:-1]) | (k[1:] != k[:-1])]) if len(p) else np.zeros(0, int)
    return p[first], q[first], k[first], *((np.add.reduceat(v.astype("f8"), first) if len(first) else v.astype("f8")) for v in (up, down))


def smaller(n, p, q, k, up, down, most=30, least=1500):
    """Groups of patches and the links between them. Returns each patch's group, its turns beyond the group's, and p, q, k, up, down."""
    links = together(p, q, k, up, down)
    a, b, turns, price = firm(*links)
    order = np.argsort(-price)[: int((price >= least).sum())]
    root, beyond = tied(n, a[order], b[order], turns[order], np.ones(n, "i8"), most)
    group = np.unique(root, return_inverse=True)[1]
    p, q, k, up, down = links
    k = k - beyond[q] + beyond[p]
    on = group[p] != group[q]
    return group, beyond, together(group[p][on], group[q][on], k[on], up[on], down[on])
