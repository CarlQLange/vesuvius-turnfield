"""Whole numbers for pieces joined by priced steps, at the least total price.

Each round finds the set of pieces that should all move by one, by a minimum cut. When no set helps, either way,
nothing better exists: the price is convex in every step.
"""

import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree

from .native import WATCH, library, turn_solver

DEAREST, LOT = 999_999, 1 << 22
EVERY = 30  # seconds between savings and lines


def price(over, up, down):
    return up * np.maximum(over, 0) + down * np.maximum(-over, 0)


def disagreement(x, p, q, k, up, down):
    """The price of an answer, a lot of steps at a time."""
    lots = (slice(i, i + LOT) for i in range(0, len(p), LOT))
    return sum(price(x[q[s]].astype("i8") - x[p[s]] - k[s], up[s], down[s]).sum() for s in lots)


def priced(v, shrink):
    """Prices as the solver takes them."""
    if shrink == 1 and v.dtype == "i4" and v.min(initial=1) >= 1:
        return v
    return np.clip(np.rint(v / shrink), 1, DEAREST).astype("i4")


def best_move(n, p, q, over, up, down, by):
    """The pieces to move together, and what it saves."""
    from ortools.graph.python import max_flow  # only needed where the C solver is missing

    now = price(over, up, down)
    ahead, behind = price(over + by, up, down) - now, price(over - by, up, down) - now
    pull = np.bincount(q, ahead, n) - np.bincount(p, ahead, n)
    pull, tie = np.rint(pull).astype("i8"), (ahead + behind).astype("i8")
    gains, costs, live = np.flatnonzero(pull < 0), np.flatnonzero(pull > 0), tie > 0
    if not len(gains):
        return None, 0
    flow, source, sink = max_flow.SimpleMaxFlow(), n, n + 1
    flow.add_arcs_with_capacity(
        np.r_[p[live], np.full(len(gains), source), costs].astype("i4"),
        np.r_[q[live], gains, np.full(len(costs), sink)].astype("i4"),
        np.r_[tie[live], -pull[gains], pull[costs]],
    )
    if flow.solve(source, sink) != flow.OPTIMAL:
        raise RuntimeError("the cut failed")
    chosen = np.zeros(n + 2, bool)
    chosen[flow.get_source_side_min_cut()] = True
    return chosen[:n], -int(pull[gains].sum()) - flow.optimal_flow()


def solve(n, p, q, k, up, down, start, keep=None, say=None, at=None, near=False):
    """x with x[q] - x[p] near k; up is the price of every turn above it, down of every turn below.

    keep: a file the answer so far goes to every minute; a later call with the same file carries on from there. say: told
    how far it is, as often. at: a place for each, so that neighbours can be put together in memory, which is several times
    quicker. near: start is close to the answer already."""
    if not len(p):
        return np.array(start, "i8")
    if not turn_solver():
        return in_python(n, p, q, k, up, down, start)
    if at is not None:
        return solve_and_drop(n, [np.array(v, "i4") for v in (p, q, k)] + [np.array(v) for v in (up, down)], start, keep, say, at, near)
    return in_c(n, p, q, k, up, down, start, keep, say)


def solve_and_drop(n, steps, start, keep, say, at, near, far=None):
    """`solve` for a whole scroll. steps: a list of p, q, k, up and down, which is emptied, so that the solver needn't share the memory with them.

    far: told how much is done, and of how much."""
    from .climb import along_curve

    if not len(steps[0]):
        return np.array(start, "i8")
    if not turn_solver():
        return in_python(n, *steps, start)
    return along_curve(n, steps, start, at, near, keep, say, far)


class Watch:
    """Keeps the answer so far and says how far the solver is, at most every EVERY seconds."""

    def __init__(self, keep, say, far=None):
        self.keep, self.say, self.far, self.begun = keep and Path(keep), say, far, time.time()
        self.kept = self.begun

    def carried(self, start):
        """The answer to start from: an earlier run's, if it left any."""
        if self.keep and self.keep.exists():
            with np.load(self.keep) as saved:
                x = saved["x"]
            if len(x) == len(start):
                self.say and self.say("carrying on from the count so far")
                return x
        return np.array(start, "i4")

    def saved(self, x):
        """What to add to the line: nothing, or why a stop now would lose the work since the last saving."""
        half = self.keep.with_name(f"part-{self.keep.name}")
        try:
            np.savez(half, x=x)
            half.replace(self.keep)
        except OSError as problem:
            return f". COULDN'T SAVE THE COUNT SO FAR: {problem}"
        return ""

    def __call__(self, x, count, done):
        self.far and self.far(done, 1)
        if time.time() - self.kept < EVERY:
            return
        trouble = self.saved(np.ctypeslib.as_array(x, (count,))) if self.keep else ""
        self.say and self.say(f"solving, {time.time() - self.begun:.0f} s: {done:.0%} of the pieces settled, small parts first{trouble}")
        self.kept = time.time()


def alone():
    """Calls to the solver from this thread keep to one thread, where several are made side by side."""
    library().turns_threads(1)


def least(n, p, q, k, up, down, x, told=WATCH()):
    """The compiled solver, from x. Prices are brought down to what it takes."""
    if not len(p):
        return np.array(x, "i4")
    x, shrink = np.array(x, "i4"), max(1.0, up.max() / DEAREST, down.max() / DEAREST)
    prices = (priced(v, shrink) for v in (up, down))
    if turn_solver()(n, len(p), *(np.ascontiguousarray(v, "i4") for v in (p, q, k, *prices)), x, told) < 0:
        raise RuntimeError("the solver failed")
    return x


def in_c(n, p, q, k, up, down, start, keep=None, say=None, far=None):
    watch = Watch(keep, say, far)
    x = least(n, p, q, k, up, down, watch.carried(start), WATCH(watch))
    if watch.keep:
        watch.keep.unlink(missing_ok=True)
    return x.astype("i8")


def in_python(n, p, q, k, up, down, start):
    x, up, down = np.array(start, "i8"), np.rint(up).astype("i8"), np.rint(down).astype("i8")
    by, stuck = 1, set()
    while len(stuck) < 2:
        chosen, saved = best_move(n, p, q, x[q] - x[p] - k, up, down, by)
        if saved > 0:
            x[chosen] += by
            stuck.discard(-by)
        else:
            stuck.add(by)
            by = -by
    return x


def in_order(p, q, k):
    """The order of steps by p, then q, then k. As one number each where they fit, which sorts ten times sooner."""
    low, wide = (int(k.min()), int(np.ptp(k)) + 1) if len(k) else (0, 1)
    if max(wide, 2).bit_length() + 2 * int(max(p.max(initial=0), q.max(initial=0))).bit_length() > 62:
        return np.lexsort((k, q, p))
    bits = int(q.max(initial=0)).bit_length()
    key = p.astype("i8")
    key <<= bits
    key |= q
    key *= wide
    key += k
    key -= low
    return np.argsort(key)


def groups(n, p, q):
    return connected_components(coo_matrix((np.ones(len(p), "i1"), (p, q)), (n, n)), directed=False)[1]


def along_strongest(n, p, q, k, trust, group):
    """Steps added up from one root in every group, along its strongest tree."""
    roots = np.unique(group, return_index=True)[1]
    tree = minimum_spanning_tree(coo_matrix((1 / trust, (p, q)), (n, n)).tocsr()).tocoo()
    a, b = np.r_[tree.row, np.full(len(roots), n)], np.r_[tree.col, roots]
    graph = coo_matrix((np.ones(len(a), "f4"), (a, b)), (n + 1, n + 1)).tocsr()
    parent = breadth_first_order(graph, n, directed=False)[1][:n].astype("i8")
    each = np.arange(n)
    parent = np.where(parent == n, each, parent)
    key = p.astype("i8") * n + q
    order = np.argsort(key)
    child = parent != each
    a, b = parent[child], each[child]
    found = order[np.searchsorted(key[order], np.minimum(a, b) * n + np.maximum(a, b))]
    x = np.zeros(n, "i8")
    x[child] = np.where(a < b, 1, -1) * k[found]
    while (parent != parent[parent]).any():
        x += x[parent]
        parent = parent[parent]
    return x
